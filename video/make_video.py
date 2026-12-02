"""Render the 170-second narrated CTG-Escalate demo video.

  python video/make_video.py                    # -> video/ctg_escalate_demo.mp4 (Kokoro neural voice af_heart)
  python video/make_video.py --preview DIR      # stills of every scene, no audio
  python video/make_video.py --voice am_michael # another Kokoro voice

Every number and trace shown comes from the frozen pipeline outputs (results/holdout/results.json, the frozen
model and the CTU-UHB signals). The rendering engine is video/narrated_video.py: matplotlib frames styled with
Inter / JetBrains Mono / Font Awesome, eased entrance animations and scene crossfades, narration by the
open-weights Kokoro TTS model, captions burned in, muxed with ffmpeg.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "video"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402
from narrated_video import (S, Scene, appear, badge, code_box, count, font, heading, icon, main,  # noqa: E402
                            panel, picon, pill, ptxt, stat_tile, style_axes, theme, txt)

from ctg.data import FS, load_signals  # noqa: E402
from ctg.features import analyse  # noqa: E402
from ctg.signal import prepare_window  # noqa: E402

TARGET_S = 170.0
OUT = ROOT / "video" / "ctg_escalate_demo.mp4"
T = theme
SLATE = "#475569"

R = json.loads((ROOT / "results" / "holdout" / "results.json").read_text())
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
with open(ROOT / "models" / "models.pkl", "rb") as fh:
    MODEL = pickle.load(fh)["ctg_escalate"]
FEATS = pd.read_csv(ROOT / "data" / "features.csv", dtype={"record": str}).set_index("record")
THR = CFG["escalate_if_probability_above"]
GATE = CFG["abstain_if_fhr_loss_above"]


def rec(rid):
    a = analyse(prepare_window(*load_signals(rid)))
    p = float(MODEL.predict_proba(FEATS.loc[[rid]])[0])
    return a, p, float(FEATS.loc[rid, "ph"])


A2011, A2008, A2009 = rec("2011"), rec("2008"), rec("2009")

RJ = json.loads((ROOT / "results" / "jnu" / "results.json").read_text())
RB = json.loads((ROOT / "results" / "benchmark" / "results.json").read_text())
_ci = ROOT / "data" / "ctg_corpus" / "index.csv"
if _ci.exists():
    _ix = pd.read_csv(_ci, usecols=["source", "duration_min"])
    CORPUS = {"n": len(_ix), "hours": _ix.groupby("source").duration_min.sum().div(60).to_dict()}
else:  # values from scripts/build_corpus.py output, for clones without the 600 MB corpus
    CORPUS = {"n": 21456, "hours": {"CTU-UHB": 682.3, "JNU-CTG": 10384.5, "FHRMA": 234.0}}


# --------------------------------------------------------------------------------------------- components
def trace_panel(fig, a, rect, progress=1.0, layers=("raw", "clean", "base", "events", "uc", "loss"), title="",
                highlight_gap=None, k=None):
    """CTG trace (FHR above, contractions below) inside a white card."""
    pnl = panel(fig, rect, k=k)
    if pnl is None:
        return
    x0, y0, w0, h0 = rect
    if title:
        ptxt(pnl, 0.035, 0.94, title, 15, "semibold", T.MUTED)
    ix, iw = x0 + w0 * 0.085, w0 * 0.88
    ax1 = fig.add_axes([ix, y0 + h0 * 0.40, iw, h0 * 0.47])
    ax2 = fig.add_axes([ix, y0 + h0 * 0.10, iw, h0 * 0.22], sharex=ax1)
    w = a.window
    n = len(w.fhr)
    t = np.arange(n) / FS / 60 - n / FS / 60
    kk = max(2, int(n * progress))
    ax1.axhspan(110, 160, color=T.GREEN, alpha=0.07, lw=0)
    ax1.text(-59.3, 156, "normal range", fontproperties=font("medium", 11), color=T.GREEN, va="top", alpha=0.8)
    if "events" in layers:
        for e in a.events:
            if e.start < kk:
                c = (T.RED if (e.late or e.prolonged) else "#f87171") if e.kind == "decel" else "#34d399"
                ax1.axvspan(t[e.start], t[min(e.stop, kk - 1)], color=c, alpha=0.20, lw=0)
    if "raw" in layers:
        ax1.plot(t[:kk], w.fhr_raw[:kk], color="#cbd5e1", lw=0.8)
    if "clean" in layers:
        ax1.plot(t[:kk], w.fhr[:kk], color=T.NAVY, lw=1.1)
    if "base" in layers:
        ax1.plot(t[:kk], a.baseline[:kk], color=T.AMBER, lw=3, solid_capstyle="round")
    if "loss" in layers:
        m = ~w.valid.copy()
        m[kk:] = False
        ax1.fill_between(t, 50, 60, where=m, color=SLATE, alpha=0.85, step="mid", lw=0)
    if highlight_gap is not None:
        g0, g1 = highlight_gap
        ax1.axvspan(g0, g1, color=T.AMBER, alpha=0.14, lw=0)
        ax1.text((g0 + g1) / 2, 203, "17 min with no signal", ha="center", va="top", color=T.AMBER,
                 fontproperties=font("bold", 17))
    if "uc" in layers:
        ax2.fill_between(t[:kk], 0, np.nan_to_num(w.uc[:kk]), color=T.PURPLE, alpha=0.18, lw=0)
        ax2.plot(t[:kk], w.uc[:kk], color=T.PURPLE, lw=0.9)
        for p in a.contractions:
            if p < kk:
                ax2.axvline(t[p], color=T.PURPLE, alpha=0.35, lw=1, ls=(0, (2, 2)))
    ax1.set_xlim(t[0], 0.5)
    ax1.set_ylim(50, 210)
    ax2.set_ylim(0, 110)
    ax1.set_yticks([60, 100, 140, 180])
    ax2.set_yticks([0, 50, 100])
    for ax, lab in ((ax1, "FHR  bpm"), (ax2, "UC")):
        style_axes(ax)
        ax.set_ylabel(lab, fontproperties=font("semibold", 13), color=T.MUTED)
    ax2.set_xlabel("minutes before delivery", fontproperties=font("medium", 13), color=T.MUTED)
    for lab in ax1.get_xticklabels():
        lab.set_visible(False)


def gauge(ax, y, value, mark, color, label, mark_label, k_alpha=1.0, x0=0.07, x1=0.93):
    """Horizontal 0-100% bar in panel coordinates with a threshold tick."""
    ax.add_patch(FancyBboxPatch((x0, y - 0.025), x1 - x0, 0.05, boxstyle="round,pad=0,rounding_size=0.025",
                                fc="#e2e8f0", ec="none", transform=ax.transAxes, mutation_aspect=0.3))
    ax.add_patch(FancyBboxPatch((x0, y - 0.025), (x1 - x0) * value, 0.05, boxstyle="round,pad=0,rounding_size=0.025",
                                fc=color, ec="none", transform=ax.transAxes, mutation_aspect=0.3, alpha=k_alpha))
    mx = x0 + (x1 - x0) * mark
    ax.plot([mx, mx], [y - 0.05, y + 0.05], color=T.INK, lw=2.5, transform=ax.transAxes)
    ptxt(ax, x0, y + 0.085, label, 16, "semibold", T.MUTED)
    ptxt(ax, x1, y + 0.085, f"{value:.0%}", 20, "bold", color, ha="right")
    ptxt(ax, mx, y - 0.095, mark_label, 14, "medium", T.INK, ha="center")


def decision_panel(fig, rect, kind, k=0):
    c, ic, title, sub = {"escalate": (T.RED, "warning", "Escalate", "for senior review"),
                         "abstain": (T.AMBER, "plug", "Check transducer", "signal inadequate · no score")}[kind]
    ax = panel(fig, rect, k=k, accent=c)
    if ax is None:
        return None
    badge(ax, 0.13, 0.80, 0.11, c, ic, 24)
    ptxt(ax, 0.25, 0.835, title, 27, "bold", c)
    ptxt(ax, 0.25, 0.735, sub, 15, "medium", T.MUTED)
    return ax


def truth_panel(fig, rect, ph, verdict, verdict_color, verdict_icon, k):
    ax = panel(fig, rect, k=k, accent=T.NAVY)
    if ax is None:
        return
    ptxt(ax, 0.08, 0.78, "TRUE OUTCOME", 13, "bold", T.MUTED)
    ptxt(ax, 0.08, 0.52, f"cord pH {ph:.2f}", 30, "extrabold", T.INK)
    acid = ph < 7.15
    ptxt(ax, 0.92, 0.52, "acidemic" if acid else "normal", 16, "bold", T.RED if acid else T.GREEN, ha="right",
         bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.8", fc=to_rgba(T.RED if acid else T.GREEN, 0.10),
                   ec="none"))
    picon(ax, 0.10, 0.22, verdict_icon, 18, verdict_color)
    ptxt(ax, 0.17, 0.22, verdict, 17, "semibold", verdict_color)


def step_list(fig, x, y0, labels, active, dy=0.085):
    for j, lab in enumerate(labels):
        y = y0 - j * dy
        done = j <= active
        c = T.BLUE if done else "#cbd5e1"
        fig.add_artist(Circle((x, y), 0.016, transform=fig.transFigure, fc=c if done else T.WHITE, ec=c, lw=2,
                              ))
        fig.text(x, y, str(j + 1), fontproperties=font("bold", 15), color=T.WHITE if done else "#94a3b8",
                 ha="center", va="center", transform=fig.transFigure)
        fig.text(x + 0.028, y, lab, fontproperties=font("bold" if j == active else "medium", 19),
                 color=T.INK if done else "#94a3b8", va="center")


# --------------------------------------------------------------------------------------------- scenes
WHY = [("#f87171", "baby", "babies a year die during labour\n(intrapartum stillbirths, 2023)",
        "UNICEF / UN IGME stillbirth estimates, 2023"),
       ("#fbbf24", "user-doctor", "overall agreement when 9 expert\nobstetricians read the same 634 traces",
        "Hruban et al., J Eval Clin Pract 2015 (CTU-UHB)"),
       ("#93c5fd", "scale", "caesarean rate with continuous CTG\nvs listening, while seizures halve",
        "Alfirevic et al., Cochrane review CD006066, 2013")]


def sc_why(fig, i, f):
    from narrated_video import bg
    bg(fig, "dark")
    heading(fig, "Why it matters", "Reading the fetal heart in labour is high-stakes and hard", dark=True)
    vals = [f"{round(count(0, 900000), -3):,.0f}".join(["~", ""]), f"{count(1, 48):.0f}%", f"{count(2, 1.6):.1f}×"]
    for j, (c, ic, lab, src) in enumerate(WHY):
        stat_tile(fig, (0.06 + j * 0.305, 0.26, 0.275, 0.48), vals[j], lab, src, c, ic, k=j, dark=True)
    txt(fig, 0.5, 0.165, "Miss the warning and a baby is harmed.   Over-call it and a mother is.", 26, "bold",
        T.WHITE, ha="center", k=3)


def sc_title(fig, i, f):
    from narrated_video import bg
    bg(fig, "dark")
    icon(fig, 0.5, 0.75, "heart-pulse", 54, "#f87171", k=0)
    txt(fig, 0.5, 0.57, "CTG-Escalate", 112, "extrabold", T.WHITE, ha="center", k=0, delay=0.05)
    txt(fig, 0.5, 0.485, "A second reader for intrapartum fetal monitoring", 30, "medium", T.DARK_MUTED, ha="center",
        k=0, delay=0.15)
    for j, (lab, c, ic) in enumerate([("Escalate", "#f87171", "warning"), ("Continue", "#34d399", "circle-check"),
                                      ("Check transducer", "#fbbf24", "plug")]):
        pill(fig, 0.33 + j * 0.17, 0.375, lab, c, ic, 19, k=0, delay=0.3 + 0.1 * j, ha="center", dark=True)
    pill(fig, 0.5, 0.22, "Research prototype · not a medical device", "#fbbf24", "flask", 17, k=0, delay=0.6,
         ha="center", dark=True)


def sc_problem(fig, i, f):
    heading(fig, "The task", "One decision from the last hour of the trace")
    for j, (ic, head, body) in enumerate([
            ("wave", "Input", "the last 60 minutes of fetal heart rate and contractions before delivery"),
            ("user-nurse", "Role", "a second reader for the midwife, never the decision-maker")]):
        y = 0.70 - j * 0.075
        icon(fig, 0.075, y, ic, 22, T.BLUE, k=0, delay=0.1 * j)
        txt(fig, 0.10, y, head, 22, "bold", T.INK, va="center", k=0, delay=0.1 * j)
        txt(fig, 0.17, y, body, 22, "regular", T.MUTED, va="center", k=0, delay=0.1 * j)
    for j, (c, ic, title, body) in enumerate([(T.RED, "warning", "Escalate", "for senior review"),
                                              (T.GREEN, "circle-check", "Continue", "routine monitoring"),
                                              (T.AMBER, "plug", "Check transducer", "signal too poor to score")]):
        ax = panel(fig, (0.06 + j * 0.305, 0.17, 0.275, 0.33), k=0, delay=0.35 + 0.15 * j, accent=c)
        if ax is not None:
            badge(ax, 0.5, 0.66, 0.15, c, ic, 34)
            ptxt(ax, 0.5, 0.33, title, 27, "bold", c, ha="center")
            ptxt(ax, 0.5, 0.17, body, 17, "medium", T.MUTED, ha="center")


def sc_data(fig, i, f):
    heading(fig, "Data & discipline", "Open data. Held-out set locked before any modelling.")
    ax = panel(fig, (0.06, 0.53, 0.88, 0.20), k=0)
    if ax is not None:
        badge(ax, 0.05, 0.5, 0.30, T.BLUE, "database", 28)
        ptxt(ax, 0.10, 0.66, "CTU-UHB intrapartum CTG database", 25, "bold")
        ptxt(ax, 0.10, 0.36, "PhysioNet · open access · ODC-BY 1.0 · one Czech hospital, 2010–2012", 17, "medium",
             T.MUTED)
        for j, (big, small) in enumerate([("552", "labours"), ("4 Hz", "FHR + UC"), ("100%", "with cord pH")]):
            ptxt(ax, 0.66 + j * 0.12, 0.60, big, 30, "extrabold", T.NAVY, ha="center")
            ptxt(ax, 0.66 + j * 0.12, 0.30, small, 14, "medium", T.MUTED, ha="center")
    p = appear(1)
    if p > 0:
        y, h = 0.375, 0.075
        fig.add_artist(FancyBboxPatch((0.06, y), 0.88 * 386 / 552 * p, h, boxstyle="round,pad=0,rounding_size=0.012",
                                      fc=T.NAVY, ec="none", transform=fig.transFigure, mutation_aspect=1.8))
        fig.add_artist(FancyBboxPatch((0.06 + 0.88 * 386 / 552 + 0.004, y), (0.88 * 166 / 552 - 0.004) * p, h,
                                      boxstyle="round,pad=0,rounding_size=0.012", fc="#1e293b", ec="none",
                                      transform=fig.transFigure, mutation_aspect=1.8))
        txt(fig, 0.06 + 0.88 * 386 / 552 / 2, y + h / 2, "Development · 386 · every choice made here", 20, "semibold",
            T.WHITE, ha="center", va="center", k=1, delay=0.2)
        icon(fig, 0.06 + 0.88 * 386 / 552 + 0.03, y + h / 2, "lock", 20, "#fbbf24", k=1, delay=0.3)
        txt(fig, 0.06 + 0.88 * 386 / 552 + 0.05, y + h / 2, "Held out · 166", 20, "semibold", T.WHITE, va="center",
            k=1, delay=0.3)
        txt(fig, 0.06, 0.33, "sha256  144842a89a80cc200c73ff94b7ec86102f846a1a5b00e5f709c23eb9b7cc23f6", 14, "mono",
            T.MUTED, va="center", k=1, delay=0.4)
    if appear(2) > 0:
        p2 = appear(2, dur=0.9)
        fig.add_artist(Rectangle((0.12, 0.215), 0.76 * p2, 0.004, color="#cbd5e1", transform=fig.transFigure))
        for j, (x, tm, lab, ic) in enumerate([(0.12, "18:10", "split locked", "lock"),
                                              (0.50, "18:15", "models + thresholds frozen", "filter"),
                                              (0.88, "18:16", "held-out set scored once", "check")]):
            q = appear(2, delay=0.25 * j)
            if q <= 0:
                continue
            fig.add_artist(Circle((x, 0.217), 0.022, transform=fig.transFigure, fc=T.BLUE, ec=T.WHITE, lw=3,
                                  alpha=q))
            icon(fig, x, 0.217, ic, 16, T.WHITE, k=2, delay=0.25 * j)
            txt(fig, x, 0.262, tm, 20, "bold", T.INK, ha="center", k=2, delay=0.25 * j)
            txt(fig, x, 0.16, lab, 17, "medium", T.MUTED, ha="center", k=2, delay=0.25 * j)


PIPE_STEPS = [("raw",), ("raw", "clean", "loss"), ("raw", "clean", "loss", "base"),
              ("raw", "clean", "loss", "base", "events", "uc")]
PIPE_LABELS = ["Raw fetal heart rate", "Remove dropouts & spikes", "Estimate the baseline",
               "Decelerations + contractions"]


def sc_pipeline(fig, i, f):
    heading(fig, "How it works", "From raw trace to 29 clinical features")
    step = min(3, int(f * 4.6))
    prog = min(1.0, f * 4.6) if step == 0 else 1.0
    trace_panel(fig, A2011[0], (0.05, 0.13, 0.65, 0.64), progress=prog, layers=PIPE_STEPS[step],
                title="HELD-OUT RECORD 2011 · LAST 60 MINUTES")
    step_list(fig, 0.745, 0.70, PIPE_LABELS, step)
    if f > 0.78:
        ax = panel(fig, (0.725, 0.15, 0.235, 0.17), k=None, accent=T.BLUE)
        badge(ax, 0.17, 0.5, 0.30, T.BLUE, "brain", 24)
        ptxt(ax, 0.33, 0.62, "29 features →", 17, "medium", T.MUTED)
        ptxt(ax, 0.33, 0.36, "calibrated logistic\nregression", 18, "bold", T.INK, linespacing=1.2)


def sc_case_escalate(fig, i, f):
    heading(fig, "Replay · held-out labour", "Record 2011")
    pill(fig, 0.255, 0.835, "never used for training or tuning", T.BLUE, "eye", 15)
    a, p, ph = A2011
    trace_panel(fig, a, (0.05, 0.13, 0.62, 0.64))
    ax = decision_panel(fig, (0.69, 0.43, 0.27, 0.34), "escalate", k=0)
    if ax is not None:
        gauge(ax, 0.42, count(0, p), THR, T.RED, "risk of acidemia", f"threshold {THR:.0%}")
        if i >= 1:
            ptxt(ax, 0.07, 0.12, "driver: baseline falls to ~71 bpm", 15, "semibold", T.INK)
    truth_panel(fig, (0.69, 0.13, 0.27, 0.26), ph, "correct escalation", T.GREEN, "circle-check", k=2)


def sc_case_abstain(fig, i, f):
    heading(fig, "Replay · held-out labour", "Record 2008")
    pill(fig, 0.255, 0.835, "never used for training or tuning", T.BLUE, "eye", 15)
    a, p, ph = A2008
    trace_panel(fig, a, (0.05, 0.13, 0.62, 0.64))
    ax = decision_panel(fig, (0.69, 0.43, 0.27, 0.34), "abstain", k=0)
    if ax is not None:
        loss = a.features["fhr_loss"]
        gauge(ax, 0.42, count(0, loss), GATE, T.AMBER, "signal missing", f"gate {GATE:.0%}")
        if i >= 1:
            ptxt(ax, 0.07, 0.12, "no score, no guess: fix the signal", 15, "semibold", T.INK)
    truth_panel(fig, (0.69, 0.13, 0.27, 0.26), ph, "routed to a human", T.BLUE, "user-nurse", k=2)


def sc_results(fig, i, f):
    heading(fig, "Held-out results", "166 recordings · 32 acidemic (pH < 7.15) · scored once")
    d = R["discrimination_all"]
    rows = [("CTG-Escalate", "CTG_Escalate", T.NAVY, 0), ("FIGO rule (B0)", "B0_figo_rule", T.RED, 0),
            ("LR · 7 FIGO features (B1)", "B1_logreg_figo", T.AMBER, 2),
            ("Gradient boosting (B2)", "B2_gbm_full", T.PURPLE, 2)]
    pl = panel(fig, (0.05, 0.13, 0.44, 0.65), k=0)
    if pl is not None:
        ptxt(pl, 0.05, 0.93, "AUROC · 95% bootstrap CI", 16, "bold", T.MUTED)
        ax = fig.add_axes([0.05 + 0.44 * 0.40, 0.13 + 0.65 * 0.22, 0.44 * 0.55, 0.65 * 0.64])
        for j, (lab, key, c, kk) in enumerate(rows):
            q = appear(kk)
            if q <= 0:
                continue
            v = d[key]["auroc"]
            yy = len(rows) - 1 - j
            lo, hi, pt = v["lo"], v["lo"] + (v["hi"] - v["lo"]) * q, v["point"]
            ax.plot([lo, hi], [yy, yy], color=c, lw=6, solid_capstyle="round", alpha=0.35)
            ax.plot(pt, yy, "o", ms=17, color=c, mec=T.WHITE, mew=3, alpha=q)
            ax.text(v["hi"] + 0.015, yy, f"{pt:.3f}", va="center", color=c, fontproperties=font("bold", 18),
                    alpha=q)
            fig.text(0.05 + 0.44 * 0.38, 0.13 + 0.65 * (0.22 + 0.64 * (yy + 0.5) / len(rows)), lab, ha="right",
                     va="center", color=c, fontproperties=font("semibold", 16), alpha=q)
        ax.axvline(0.5, color="#cbd5e1", lw=1.5, ls=(0, (3, 3)))
        ax.set_xlim(0.45, 0.95)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks([])
        style_axes(ax)
        ax.spines["left"].set_visible(False)
        diff = R["paired_auroc_difference_all"]["CTG_Escalate_minus_B0_figo_rule"]
        ptxt(pl, 0.05, 0.08, f"vs FIGO rule  {diff['point']:+.3f}   (95% CI {diff['lo']:+.3f} to {diff['hi']:+.3f})",
             16, "bold", T.NAVY)
    pr = panel(fig, (0.52, 0.13, 0.43, 0.65), k=1)
    if pr is not None:
        pol, b0 = R["ctg_escalate_policy"], R["b0_policy_all"]
        sev_e = int(R["secondary_pH_lt_7.05"]["ctg_escalate_missed"].split()[0])
        sev_b = int(R["secondary_pH_lt_7.05"]["b0_missed"].split()[0])
        groups = [("Missed acidemic\nbirths / 100", pol["missed_acidemic_per_100"], b0["missed_acidemic_per_100"], 1),
                  ("Missed severe\n(pH < 7.05, of 13)", sev_e, sev_b, 1),
                  ("Escalations\n/ 100", pol["escalate_per_100"], b0["escalate_per_100"], 2)]
        ptxt(pr, 0.05, 0.93, "IN CLINICAL UNITS", 16, "bold", T.MUTED)
        ptxt(pr, 0.55, 0.93, "■", 16, "bold", T.NAVY)
        ptxt(pr, 0.585, 0.93, "CTG-Escalate", 15, "semibold", T.INK)
        ptxt(pr, 0.80, 0.93, "■", 16, "bold", T.RED)
        ptxt(pr, 0.835, 0.93, "FIGO", 15, "semibold", T.INK)
        ax = fig.add_axes([0.52 + 0.43 * 0.08, 0.13 + 0.65 * 0.20, 0.43 * 0.86, 0.65 * 0.64])
        for j, (lab, e, b, kk) in enumerate(groups):
            q = appear(kk, dur=0.7)
            if q <= 0:
                continue
            for dx, v, c in ((-0.2, e, T.NAVY), (0.2, b, T.RED)):
                hgt = v * q
                ax.add_patch(FancyBboxPatch((j + dx - 0.17, 0), 0.34, max(hgt, 0.01),
                                            boxstyle="round,pad=0,rounding_size=0.08", fc=c, ec="none",
                                            mutation_aspect=10))
                ax.text(j + dx, hgt + 0.5, f"{v:g}", ha="center", color=c, fontproperties=font("bold", 19), alpha=q)
            ax.text(j, -1.2, lab, ha="center", va="top", color=T.INK, fontproperties=font("medium", 14),
                    linespacing=1.3)
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylim(0, 21)
        ax.set_xticks([])
        style_axes(ax)
        ax.spines["bottom"].set_color("#cbd5e1")


HONEST = [(0, 0.0, "Did not beat B1, a logistic regression on 7 FIGO features (0.728)"),
          (1, 0.0, "Gradient boosting, rejected in development, scored higher on held-out data (0.788)"),
          (1, 0.6, "Confidence intervals overlap: the model ranking is inconclusive"),
          (2, 0.0, "The signal gate did not improve accuracy: the traces it set aside scored fine")]


def sc_honest(fig, i, f):
    if i < 3:
        heading(fig, "What did not work", "Reported, not hidden")
        for j, (kk, dl, t) in enumerate(HONEST):
            ax = panel(fig, (0.06, 0.62 - j * 0.135, 0.88, 0.105), k=kk, delay=dl, accent="#f87171")
            if ax is not None:
                picon(ax, 0.04, 0.5, "circle-xmark", 24, T.RED)
                ptxt(ax, 0.075, 0.5, t, 23, "medium", T.INK)
        return
    heading(fig, "A baby it missed", "Record 2009 · cord pH 6.96 · risk 19% (threshold 29%)", k=3)
    a, p, ph = A2009
    trace_panel(fig, a, (0.05, 0.13, 0.65, 0.64), highlight_gap=(-17.2, 0.4), k=3)
    ax = panel(fig, (0.72, 0.36, 0.24, 0.41), k=3, delay=0.2, accent=T.AMBER)
    if ax is not None:
        ptxt(ax, 0.09, 0.90, "WHY IT FAILED", 14, "bold", T.AMBER)
        for j, (ic, t) in enumerate([("heart-pulse", "tachycardia 173–182 bpm"),
                                     ("wave", "repeated deep decelerations"),
                                     ("signal", "weak contraction signal"),
                                     ("clock", "final 17 min blank, yet\ntotal loss 31% < 45% gate")]):
            picon(ax, 0.13, 0.72 - j * 0.17, ic, 17, T.AMBER)
            ptxt(ax, 0.23, 0.72 - j * 0.17, t, 15.5, "medium", T.INK, linespacing=1.25)
    ax = panel(fig, (0.72, 0.13, 0.24, 0.19), k=4, accent=T.BLUE)
    if ax is not None:
        badge(ax, 0.15, 0.5, 0.30, T.BLUE, "wrench", 22)
        ptxt(ax, 0.30, 0.64, "FIX FIRST", 13, "bold", T.MUTED)
        ptxt(ax, 0.30, 0.38, "gate on trailing gaps", 19, "bold", T.INK)


def sc_harms(fig, i, f):
    heading(fig, "Who could be harmed", "Limits, stated plainly")
    rows = [(T.RED, "baby", "Misses about half of acidemic births (15 of 32)", "'Continue' is never reassurance."),
            (T.AMBER, "bell", "57% of escalations were false alarms", "Unnecessary intervention and alarm fatigue."),
            (SLATE, "hospital", "One hospital · 2010–2012 · cord pH is a surrogate · retrospective",
             "Performance anywhere else is unknown.")]
    for j, (c, ic, head, sub) in enumerate(rows):
        ax = panel(fig, (0.06, 0.58 - j * 0.185, 0.88, 0.15), k=j, accent=c)
        if ax is not None:
            badge(ax, 0.055, 0.5, 0.33, c, ic, 26)
            ptxt(ax, 0.11, 0.63, head, 24, "bold", T.INK)
            ptxt(ax, 0.11, 0.32, sub, 18, "medium", T.MUTED)


def sc_scale(fig, i, f):
    heading(fig, "Scaling up", "A 12,606-pregnancy test, then every open CTG merged")
    e1 = RJ["E1_lr_features_predict_expert_label_holdout"]["auroc"]
    h = RJ["E3_retrained"]["holdout"]
    tiles = [(T.BLUE, "hospital", f"{count(0, 12606):,.0f}", "pregnancies · JNU-CTG, China\nrecorded 1–2 weeks before birth",
              "Zenodo 10.5281/zenodo.21800730 · CC BY 4.0"),
             (T.GREEN, "user-doctor", f"{count(1, e1['point']):.2f}", "AUROC: our features predict\nthe experts' FIGO reading",
              f"held out, n = {RJ['E1_lr_features_predict_expert_label_holdout']['n']:,}"),
             (T.RED, "baby", f"{count(2, h['auroc']['CTG_Escalate_JNU']['point']):.2f}",
              "AUROC for birth asphyxia:\nchance, experts too (0.53)", f"held out, {h['asphyxia']} asphyxia cases")]
    for j, (c, ic, v, lab, src) in enumerate(tiles):
        stat_tile(fig, (0.06 + j * 0.305, 0.37, 0.275, 0.40), v, lab, src, c, ic, k=j)
    q = appear(3, dur=0.9)
    if q > 0:
        hrs = CORPUS["hours"]
        tot = sum(hrs.values())
        txt(fig, 0.06, 0.305, f"MERGED OPEN CORPUS  ·  {CORPUS['n']:,} recordings  ·  {count(3, tot):,.0f} hours",
            17, "bold", T.MUTED, k=3)
        x = 0.06
        for src, c in (("JNU-CTG", T.BLUE), ("CTU-UHB", T.NAVY), ("FHRMA", T.PURPLE)):
            w = 0.88 * hrs.get(src, 0) / tot * q
            fig.add_artist(Rectangle((x, 0.18), max(w - 0.003, 0.001), 0.07, color=c, transform=fig.transFigure))
            if src == "JNU-CTG":
                txt(fig, x + 0.02, 0.215, f"JNU-CTG · {hrs[src]:,.0f} h · antepartum", 18, "semibold", T.WHITE,
                    va="center", k=3, delay=0.4)
            x += w
        txt(fig, 0.94, 0.145, f"CTU-UHB {hrs.get('CTU-UHB', 0):,.0f} h  ·  FHRMA {hrs.get('FHRMA', 0):,.0f} h   →   "
            "for self-supervised pretraining; labels kept separate", 15, "medium", T.MUTED, ha="right", k=3,
            delay=0.5)


BENCH_ROWS = [("CTG-Escalate (ours)", "CTG_Escalate (ours, frozen)", T.NAVY, 0),
              ("1-D ResNet", "M2_ResNet1D", T.BLUE, 1), ("Multimodal CNN", "M1_MCNN", T.BLUE, 1),
              ("PatchTST + pretraining", "M4_PatchTST_pretrained", T.PURPLE, 2),
              ("PatchTST from scratch", "M3_PatchTST_scratch", "#a78bfa", 2)]


def sc_benchmark(fig, i, f):
    heading(fig, "Head-to-head", "Four published deep models · same data · scored once")
    pl = panel(fig, (0.05, 0.13, 0.58, 0.65), k=0)
    if pl is not None:
        ptxt(pl, 0.04, 0.93, "HELD-OUT AUROC · 95% BOOTSTRAP CI", 16, "bold", T.MUTED)
        ax = fig.add_axes([0.05 + 0.58 * 0.37, 0.13 + 0.65 * 0.12, 0.58 * 0.58, 0.65 * 0.74])
        n = len(BENCH_ROWS)
        for j, (lab, key, c, kk) in enumerate(BENCH_ROWS):
            q = appear(kk, delay=0.15 * (j % 2))
            if q <= 0:
                continue
            v = RB["holdout"][key]["auroc"]
            yy = n - 1 - j
            ax.plot([v["lo"], v["lo"] + (v["hi"] - v["lo"]) * q], [yy, yy], color=c, lw=6, solid_capstyle="round",
                    alpha=0.35)
            ax.plot(v["point"], yy, "o", ms=17, color=c, mec=T.WHITE, mew=3, alpha=q)
            ax.text(v["hi"] + 0.012, yy, f"{v['point']:.3f}", va="center", color=c, fontproperties=font("bold", 18),
                    alpha=q)
            fig.text(0.05 + 0.58 * 0.35, 0.13 + 0.65 * (0.12 + 0.74 * (yy + 0.5) / n), lab, ha="right", va="center",
                     color=c, fontproperties=font("bold" if j == 0 else "semibold", 17), alpha=q)
        ours = RB["holdout"]["CTG_Escalate (ours, frozen)"]["auroc"]["point"]
        ax.axvline(ours, color=T.NAVY, lw=1.5, ls=(0, (3, 3)), alpha=0.5)
        ax.set_xlim(0.5, 0.92)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_yticks([])
        style_axes(ax)
        ax.spines["left"].set_visible(False)
    deep = [k for k in RB["holdout"] if k.startswith("M")]
    wins = sum(RB["holdout"][k]["minus_ctg_escalate"]["lo"] > 0 for k in deep)
    gain = RB["holdout"]["M4_PatchTST_pretrained"]["auroc"]["point"] - RB["holdout"]["M3_PatchTST_scratch"]["auroc"]["point"]
    stat_tile(fig, (0.66, 0.46, 0.29, 0.32), f"{wins} of {len(deep)}", "deep models beat CTG-Escalate",
              "paired bootstrap: every CI spans zero", T.GREEN, "scale", k=1)
    stat_tile(fig, (0.66, 0.13, 0.29, 0.30), f"+{count(2, gain):.2f}", "AUROC from masked pretraining\non ~8,000 open hours",
              "within noise · leak-free, held-out never seen", T.PURPLE, "brain", k=2)


def sc_close(fig, i, f):
    from narrated_video import bg
    bg(fig, "dark")
    txt(fig, 0.5, 0.80, "Open  ·  reproducible  ·  honest", 46, "bold", T.WHITE, ha="center", k=0)
    code_box(fig, ["$ bash scripts/download_data.sh", "$ python evaluate.py --split holdout"],
             rect=(0.24, 0.47, 0.52, 0.22), k=0)
    txt(fig, 0.5, 0.41, "regenerates every number in this video · frozen models verified by SHA-256", 20, "medium",
        T.DARK_MUTED, ha="center", k=0, delay=0.3)
    icon(fig, 0.5, 0.30, "heart-pulse", 34, "#f87171", k=1)
    txt(fig, 0.5, 0.205, "CTG-Escalate", 60, "extrabold", T.WHITE, ha="center", k=1, delay=0.05)
    txt(fig, 0.5, 0.15, "Research prototype · not a medical device · data: CTU-UHB (PhysioNet, ODC-BY)", 16,
        "regular", T.DARK_MUTED, ha="center", k=1, delay=0.2)


SCENES = [
    Scene("why", [
        S("Every year, nearly 900,000 babies die during labour.",
          "Every year, nearly nine hundred thousand babies die during labour."),
        S("The fetal heart trace is read by eye: nine expert obstetricians agreed on under half of the same traces.",
          "Traces are read by eye, and nine expert obstetricians agreed on less than half of them."),
        S("Continuous monitoring halves newborn seizures, but raises caesarean rates by about 60%.",
          "Continuous monitoring halves newborn seizures, but raises caesarean rates by about sixty percent."),
        S("Miss the warning and a baby is harmed. Over-call it and a mother is.")], sc_why),
    Scene("title", [S("CTG-Escalate is a second reader for that trace: a research prototype, not a medical device.",
                      "C T G Escalate is a second reader. A research prototype, not a medical device.")], sc_title),
    Scene("problem", [
        S("It makes one decision from the last hour: escalate, continue, or check the transducer.",
          "It makes one decision from the last hour: escalate, continue, or check the transducer.")], sc_problem),
    Scene("data", [
        S("It uses the open CTU-UHB database: 552 labours from one Czech hospital, each with cord pH.",
          "It uses the open C T U, U H B database: five hundred fifty-two labours, each with cord P H."),
        S("Before writing any model code, 30% of records were locked away and their hash recorded.",
          "First, thirty percent were locked away, their hash recorded."),
        S("Every choice was made on the other 386. The held-out set was scored once.",
          "Every choice was made on the rest. The held-out set was scored once.")], sc_data),
    Scene("pipeline", [
        S("Here is a held-out labour.", "Here is a held-out labour."),
        S("The pipeline removes dropouts and spikes, estimates the baseline heart rate,",
          "The pipeline removes dropouts and spikes, estimates the baseline heart rate,"),
        S("detects decelerations and links them to contractions.",
          "detects decelerations, and links them to contractions."),
        S("Twenty-nine clinical features feed a calibrated logistic regression.")], sc_pipeline, anim=True),
    Scene("case_escalate", [
        S("For this baby, the system says escalate, with a 46% risk of acidemia.",
          "For this baby: escalate, with a forty-six percent risk of acidemia."),
        S("It is driven by a baseline falling to about 71 beats per minute.",
          "Driven by a baseline falling to about seventy-one."),
        S("The cord pH was 7.01: acidemic. A correct escalation.",
          "The cord P H was seven point zero one. Acidemic. A correct escalation.")], sc_case_escalate),
    Scene("case_abstain", [
        S("This trace is 52% blank.", "This trace is fifty-two percent blank."),
        S("Instead of guessing, it asks staff to check the transducer."),
        S("The baby was acidemic, so routing it to a human was right.", "The baby was acidemic: routing to a human was right.")], sc_case_abstain),
    Scene("results", [
        S("On 166 held-out labours, AUROC was 0.74, against 0.64 for a computerized FIGO rule.",
          "On held-out labours, A U ROC was zero point seven four, versus zero point six four for a FIGO rule."),
        S("Per 100 labours it missed 9 acidemic births where the rule missed 14; for severe cases, 3 of 13 vs 8.",
          "Per hundred labours it missed nine acidemic births, versus fourteen. Severe: three versus eight."),
        S("The cost: 18 alerts per 100, against 14.",
          "The cost: eighteen alerts per hundred, against fourteen."),
        ],
        sc_results),
    Scene("honest", [
        S("A simple logistic regression on FIGO features did just as well,"),
        S("and gradient boosting, rejected in development, scored higher on held-out data.",
          "and gradient boosting, rejected in development, scored higher."),
        S("The signal gate did not improve accuracy."),
        S("Here is a baby it missed: pH 6.96, with repeated deep decelerations.",
          "A baby it missed: P H six point nine six, with repeated deep decelerations."),
        S("The last 17 minutes had no signal, yet total loss stayed under the gate: fix that first.",
          "Its last seventeen minutes were blank, yet it passed the gate. That's the first fix.")],
        sc_honest),
    Scene("harms", [
        S("It still misses about half of acidemic births, so 'continue' is never reassurance.",
          "It still misses about half of acidemic births, so continue is never reassurance."),
        S("More than half of its escalations were false alarms."),
        S("It is one hospital, a surrogate outcome, and retrospective.")], sc_harms),
    Scene("scale", [
        S("Then a bigger test: 12,606 pregnancies in China.",
          "Then a bigger test: twelve thousand six hundred pregnancies in China."),
        S("Our features predicted the experts' reading there: AUROC 0.84.",
          "Our features predicted the experts' reading there: A U ROC zero point eight four."),
        S("But traces from weeks before birth could not predict asphyxia."),
        S("And every open CTG dataset, merged: over 11,000 hours.",
          "And every open C T G dataset, merged: eleven thousand hours.")], sc_scale),
    Scene("benchmark", [
        S("Last, four published deep models, trained and scored on the same split.",
          "Last, four published deep models, trained and scored on the same split."),
        S("None beat CTG-Escalate; the best, a 1-D ResNet, reached 0.73.",
          "None beat C T G Escalate; the best reached zero point seven three."),
        S("Pretraining on the merged corpus added just 0.03: within noise.",
          "Pretraining on the merged corpus added just zero point zero three.")], sc_benchmark),
    Scene("close", [
        S("Everything is open: one command re-scores the frozen model and regenerates every number shown.",
          "Everything is open. One command regenerates every number."),
        S("CTG-Escalate.", "C T G Escalate.")], sc_close),
]



if __name__ == "__main__":
    main(SCENES, out=OUT, target_s=TARGET_S, voice="af_heart")
