"""Clinical CTG features from a prepared 60-minute window, and the computerized FIGO-style rule (baseline B0).

All features are deterministic per-record computations. Signal-loss measures are deliberately NOT model
features: they drive the abstention gate only, so the model cannot learn "noisy trace => acidemia".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import FS
from .signal import Window, _runs, detect_contractions, estimate_baseline

EVENT_BPM = 15.0  # FIGO: >15 bpm from baseline
EVENT_MIN_S = 15.0  # lasting >15 s
LATE_LAG_S = 20.0  # nadir more than 20 s after contraction peak
GRADUAL_S = 30.0  # onset-to-nadir >= 30 s is gradual (late/early), < 30 s abrupt (variable)
PROLONGED_S = 180.0  # FIGO prolonged deceleration > 3 min


@dataclass
class Event:
    kind: str  # "decel" | "accel"
    start: int
    stop: int
    nadir: int  # extreme point (nadir for decel, peak for accel)
    depth: float  # bpm from baseline (positive number)
    duration_s: float
    area: float  # bpm*s between baseline and FHR
    onset_to_nadir_s: float
    uc_peak: int | None = None
    lag_s: float | None = None
    late: bool = False
    prolonged: bool = False


@dataclass
class Analysis:
    window: Window
    baseline: np.ndarray
    events: list[Event] = field(default_factory=list)
    contractions: list[int] = field(default_factory=list)
    features: dict = field(default_factory=dict)


def _detect_events(fhr: np.ndarray, base: np.ndarray, sign: int) -> list[Event]:
    dev = sign * (fhr - base)  # positive = away from baseline in the event direction
    out = []
    # Candidate region: >5 bpm away from baseline (event boundaries), broken by long missing gaps.
    cand = np.nan_to_num(dev, nan=-np.inf) > 5.0
    for a, b in _runs(cand):
        seg = dev[a:b]
        if (seg >= EVENT_BPM).sum() / FS < EVENT_MIN_S:
            continue
        n = a + int(np.nanargmax(seg))
        out.append(Event(
            kind="decel" if sign < 0 else "accel",
            start=a, stop=b, nadir=n,
            depth=float(np.nanmax(seg)),
            duration_s=(b - a) / FS,
            area=float(np.nansum(seg) / FS),
            onset_to_nadir_s=(n - a) / FS,
        ))
    return out


def _link_contractions(decels: list[Event], peaks: list[int]) -> None:
    """Associate each deceleration with the closest contraction peak (peak within 60 s before onset to nadir)."""
    if not peaks:
        return
    p = np.asarray(peaks)
    for d in decels:
        ok = p[(p >= d.start - 60 * FS) & (p <= d.nadir + 30 * FS)]
        if len(ok):
            pk = int(ok[np.argmin(np.abs(ok - d.nadir))])
            d.uc_peak = pk
            d.lag_s = (d.nadir - pk) / FS
            d.late = d.lag_s > LATE_LAG_S and d.onset_to_nadir_s >= GRADUAL_S
        d.prolonged = d.duration_s > PROLONGED_S


def _variability(fhr: np.ndarray, valid: np.ndarray, event_mask: np.ndarray) -> dict:
    """Per-minute amplitude (max-min) on baseline segments, and Dawes-style STV on 3.75-s epochs."""
    spm = int(60 * FS)
    amps = []
    for i in range(0, len(fhr) - spm + 1, spm):
        sl = slice(i, i + spm)
        use = valid[sl] & ~event_mask[sl]
        if use.mean() >= 0.5:
            v = fhr[sl][use]
            # Robust bandwidth (5th-95th percentile) so single-sample spikes do not count as variability.
            amps.append(float(np.percentile(v, 95) - np.percentile(v, 5)))
    amps = np.asarray(amps)
    ep = int(3.75 * FS)
    n_ep = len(fhr) // ep
    means = []
    for i in range(n_ep):
        sl = slice(i * ep, (i + 1) * ep)
        use = valid[sl] & ~event_mask[sl]
        means.append(fhr[sl][use].mean() if use.mean() >= 0.5 else np.nan)
    means = np.asarray(means)
    d = np.abs(np.diff(means))
    return {
        "ltv_amp_median": float(np.median(amps)) if len(amps) else np.nan,
        "reduced_var_frac": float((amps < 5).mean()) if len(amps) else np.nan,
        "increased_var_frac": float((amps > 25).mean()) if len(amps) else np.nan,
        "stv_ms_equiv": float(np.nanmean(d)) if np.isfinite(d).any() else np.nan,  # bpm per epoch
        "evaluable_minutes": int(len(amps)),
    }


def analyse(win: Window) -> Analysis:
    fhr = win.fhr
    base = estimate_baseline(fhr)
    decels = _detect_events(fhr, base, -1)
    accels = _detect_events(fhr, base, +1)
    peaks = detect_contractions(win.uc)
    _link_contractions(decels, peaks)

    event_mask = np.zeros(len(fhr), bool)
    for e in decels + accels:
        event_mask[e.start:e.stop] = True

    valid_hours = max(win.valid.mean(), 1e-3) * len(fhr) / FS / 3600  # hours of real signal
    n = len(fhr)
    half = n // 2
    q = n // 4
    f = {}
    f["baseline_mean"] = float(np.nanmean(base))
    f["baseline_last15"] = float(np.nanmean(base[-q:]))
    f["baseline_change"] = float(np.nanmean(base[-q:]) - np.nanmean(base[:q]))
    # FIGO reads baseline over ~10-min segments; a 60-min mean hides tachycardia followed by bradycardia.
    seg = int(10 * 60 * FS)
    seg_base = [np.nanmean(base[i:i + seg]) for i in range(0, n - seg + 1, seg)
                if win.valid[i:i + seg].mean() >= 0.3]
    f["baseline_min10"] = float(min(seg_base)) if seg_base else f["baseline_mean"]
    f["baseline_max10"] = float(max(seg_base)) if seg_base else f["baseline_mean"]
    f["tachy_frac"] = float(np.nanmean(base > 160))
    f["brady_frac"] = float(np.nanmean(base < 110))
    f["fhr_p5"] = float(np.nanpercentile(fhr, 5)) if np.isfinite(fhr).any() else np.nan
    f["fhr_sd"] = float(np.nanstd(fhr))
    f["below100_frac"] = float(np.nanmean(fhr < 100)) if np.isfinite(fhr).any() else np.nan
    f.update(_variability(fhr, win.valid, event_mask))

    f["accels_per_h"] = len(accels) / valid_hours
    f["decels_per_h"] = len(decels) / valid_hours
    f["decel_area_per_h"] = sum(d.area for d in decels) / valid_hours
    late_half = [d for d in decels if d.nadir >= half]
    late_valid_h = max(win.valid[half:].mean(), 1e-3) * (n - half) / FS / 3600
    f["decel_area_last30_per_h"] = sum(d.area for d in late_half) / late_valid_h
    f["decel_max_depth"] = max((d.depth for d in decels), default=0.0)
    f["decel_mean_depth"] = float(np.mean([d.depth for d in decels])) if decels else 0.0
    f["decel_mean_dur_s"] = float(np.mean([d.duration_s for d in decels])) if decels else 0.0
    f["decel_longest_s"] = max((d.duration_s for d in decels), default=0.0)
    f["n_prolonged"] = sum(d.prolonged for d in decels)
    f["n_late"] = sum(d.late for d in decels)
    f["n_contractions"] = len(peaks)
    f["contr_per_10min"] = len(peaks) / (n / FS / 600)
    linked = [d for d in decels if d.uc_peak is not None]
    f["decel_contr_ratio"] = (len({d.uc_peak for d in linked}) / len(peaks)) if peaks else np.nan
    f["late_contr_ratio"] = (len({d.uc_peak for d in linked if d.late}) / len(peaks)) if peaks else np.nan
    lags = [d.lag_s for d in linked]
    f["decel_mean_lag_s"] = float(np.mean(lags)) if lags else np.nan

    # Signal quality (gate only, never a model feature)
    f["fhr_loss"] = win.fhr_loss
    f["uc_loss"] = win.uc_loss
    f["longest_gap_s"] = win.longest_gap_s

    # FIGO-style rule
    lp = sorted(d.nadir for d in decels if d.late or d.prolonged)
    f["late_prolonged_span_min"] = (lp[-1] - lp[0]) / FS / 60 if len(lp) >= 2 else 0.0
    f["figo_class"] = figo_classify(f)

    return Analysis(window=win, baseline=base, events=decels + accels, contractions=peaks, features=f)


# Features that only describe signal quality / bookkeeping; never fed to a model.
NON_MODEL = {"fhr_loss", "uc_loss", "longest_gap_s", "evaluable_minutes", "figo_class"}

# The small, FIGO-derived feature set for baseline B1.
FIGO_FEATURES = ["baseline_min10", "baseline_max10", "ltv_amp_median", "reduced_var_frac", "decels_per_h",
                 "n_prolonged", "late_contr_ratio"]


def figo_classify(f: dict) -> int:
    """Computerized approximation of FIGO 2015 intrapartum CTG classification on the 60-min window.

    0 = normal, 1 = suspicious, 2 = pathological. See README "B0" for the exact criteria and how they
    approximate the visual guideline (e.g. 'repetitive' = decelerations with >= 50% of contractions).
    """
    def g(k, default=np.nan):
        v = f.get(k, default)
        return default if v is None or (isinstance(v, float) and np.isnan(v)) else v

    repetitive_any = (g("decel_contr_ratio", 0) >= 0.5 and g("n_contractions", 0) >= 3) or \
                     (g("n_contractions", 0) < 3 and g("decels_per_h", 0) >= 12)
    repetitive_late_prol = (g("n_late", 0) + g("n_prolonged", 0) >= 3 and
                            g("late_prolonged_span_min", 0) > 30)
    reduced_var_long = g("reduced_var_frac", 0) >= 50 / 60
    pathological = (
        g("baseline_min10", 130) < 100
        or reduced_var_long
        or g("increased_var_frac", 0) > 0.5
        or repetitive_late_prol
        or g("decel_longest_s", 0) > 300
    )
    if pathological:
        return 2
    normal = (g("baseline_min10", 130) >= 110 and g("baseline_max10", 130) <= 160
              and 5 <= g("ltv_amp_median", 10) <= 25
              and not repetitive_any)
    return 0 if normal else 1


def model_feature_names(df_columns) -> list[str]:
    return [c for c in df_columns if c not in NON_MODEL and c != "late_prolonged_span_min"]
