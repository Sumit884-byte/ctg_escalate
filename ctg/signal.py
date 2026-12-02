"""FHR / UC preprocessing: window extraction, artifact handling, signal-loss measurement, baseline estimation.

Every step here is a deterministic per-record transform (nothing is fitted on data), so it can be
applied to development and held-out records alike without leakage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from .data import FS

WINDOW_MIN = 60
FHR_MIN, FHR_MAX = 50.0, 210.0  # physiologically plausible range (bpm)
SPIKE_BPM = 25.0  # deviation from 15-s running median treated as an artifact
MAX_INTERP_S = 15.0  # gaps up to this length are linearly interpolated; longer gaps stay missing


@dataclass
class Window:
    fhr_raw: np.ndarray  # raw FHR in the window, NaN where no signal
    fhr: np.ndarray  # cleaned FHR, short gaps interpolated, long gaps NaN
    uc: np.ndarray  # UC, NaN where missing
    valid: np.ndarray  # bool, True where FHR is a real (non-interpolated, non-artifact) sample
    fhr_loss: float  # fraction of the window with no usable FHR (before interpolation)
    uc_loss: float
    longest_gap_s: float


def last_window(x: np.ndarray, minutes: int = WINDOW_MIN) -> np.ndarray:
    n = int(minutes * 60 * FS)
    w = x[-n:].astype(float)
    if len(w) < n:  # pad the front with missing so every window has the same length
        w = np.concatenate([np.full(n - len(w), np.nan), w])
    return w


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start/stop (exclusive) indices of runs of True."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def clean_fhr(fhr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (cleaned FHR with NaN for missing, valid-sample mask)."""
    x = fhr.astype(float).copy()
    x[(x <= 0) | (x < FHR_MIN) | (x > FHR_MAX)] = np.nan
    # Spike removal: compare against a 15-s running median computed on the available samples.
    k = int(15 * FS) | 1
    filled = x.copy()
    if np.isnan(filled).all():
        return x, ~np.isnan(x)
    idx = np.arange(len(x))
    ok = ~np.isnan(x)
    filled[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    med = median_filter(filled, size=k, mode="nearest")
    x[np.abs(x - med) > SPIKE_BPM] = np.nan
    valid = ~np.isnan(x)
    # Interpolate short gaps only.
    out = x.copy()
    if valid.sum() >= 2:
        interp = np.interp(idx, idx[valid], x[valid])
        for a, b in _runs(~valid):
            if (b - a) / FS <= MAX_INTERP_S and a > 0 and b < len(x):
                out[a:b] = interp[a:b]
    return out, valid


def prepare_window(fhr: np.ndarray, uc: np.ndarray, minutes: int = WINDOW_MIN) -> Window:
    fw, uw = last_window(fhr, minutes), last_window(uc, minutes)
    fhr_clean, valid = clean_fhr(fw)
    uc_clean = uw.copy()
    uc_clean[(uc_clean <= 0) | np.isnan(uc_clean)] = np.nan  # 0 is "no signal" in CTU-UHB
    gaps = [(b - a) / FS for a, b in _runs(~valid)]
    raw = fw.copy()
    raw[(raw <= 0)] = np.nan
    return Window(
        fhr_raw=raw,
        fhr=fhr_clean,
        uc=uc_clean,
        valid=valid,
        fhr_loss=float(1 - valid.mean()),
        uc_loss=float(np.isnan(uc_clean).mean()),
        longest_gap_s=float(max(gaps) if gaps else 0.0),
    )


def estimate_baseline(fhr: np.ndarray, n_iter: int = 4) -> np.ndarray:
    """Slowly varying FHR baseline.

    Iterative approach in the spirit of Mantel et al. (1990): smooth with a long (5-min) moving average,
    then exclude samples more than 10 bpm away (accelerations/decelerations) and repeat with a
    tighter tolerance. Missing samples are ignored. Returns an array the length of `fhr`.
    """
    x = fhr.copy()
    ok = ~np.isnan(x)
    if ok.sum() < FS * 60:  # under 1 minute of signal: fall back to the median
        return np.full_like(x, np.nanmedian(x) if ok.any() else np.nan)
    w = int(5 * 60 * FS)
    tol = [20.0, 15.0, 10.0, 10.0][:n_iter]
    keep = ok.copy()
    base = np.full_like(x, np.nanmedian(x))
    for t in tol:
        num = uniform_filter1d(np.where(keep, x, 0.0), w, mode="nearest")
        den = uniform_filter1d(keep.astype(float), w, mode="nearest")
        new = np.where(den > 0.05, num / np.maximum(den, 1e-9), np.nan)
        # fill holes where too little signal fed the average
        if np.isnan(new).any():
            idx = np.arange(len(new))
            good = ~np.isnan(new)
            new = np.interp(idx, idx[good], new[good]) if good.any() else base
        base = new
        keep = ok & (np.abs(x - base) <= t)
    return base


def detect_contractions(uc: np.ndarray) -> list[int]:
    """Indices of contraction peaks: smoothed UC peaks at least 60 s apart, with 10+ units prominence."""
    from scipy.signal import find_peaks

    if np.isnan(uc).mean() > 0.8:
        return []
    x = uc.copy()
    idx = np.arange(len(x))
    ok = ~np.isnan(x)
    x[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    xs = uniform_filter1d(x, int(20 * FS), mode="nearest")
    peaks, _ = find_peaks(xs, distance=int(60 * FS), prominence=10, width=int(30 * FS))
    # Drop peaks that sit in a long missing stretch (interpolated, not measured)
    peaks = [p for p in peaks if ok[max(0, p - int(15 * FS)):p + int(15 * FS)].mean() > 0.5]
    return peaks
