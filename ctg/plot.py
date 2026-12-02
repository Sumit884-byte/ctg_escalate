"""CTG trace plotting (used for sanity checks, error analysis and the demo app)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import FS  # noqa: E402
from .features import Analysis  # noqa: E402


def plot_analysis(a: Analysis, title: str = "", ax_pair=None):
    w = a.window
    t = np.arange(len(w.fhr)) / FS / 60 - len(w.fhr) / FS / 60  # minutes before end of recording
    if ax_pair is None:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5.2), sharex=True,
                                       gridspec_kw={"height_ratios": [2.2, 1]})
    else:
        ax1, ax2 = ax_pair
        fig = ax1.figure
    ax1.axhspan(110, 160, color="#2e7d32", alpha=0.06, lw=0)
    ax1.plot(t, w.fhr_raw, color="#bbbbbb", lw=0.6, label="raw FHR")
    ax1.plot(t, w.fhr, color="#1f3b73", lw=0.8, label="cleaned FHR")
    ax1.plot(t, a.baseline, color="#e08a00", lw=1.6, label="estimated baseline")
    for e in a.events:
        if e.kind == "decel":
            c = "#c62828" if (e.late or e.prolonged) else "#ef9a9a"
            ax1.axvspan(t[e.start], t[min(e.stop, len(t) - 1)], color=c, alpha=0.25, lw=0)
        else:
            ax1.axvspan(t[e.start], t[min(e.stop, len(t) - 1)], color="#66bb6a", alpha=0.18, lw=0)
    missing = ~w.valid
    if missing.any():
        ax1.fill_between(t, 50, 60, where=missing, color="#555555", alpha=0.6, step="mid",
                         label="signal loss")
    ax1.set_ylim(50, 210)
    ax1.set_ylabel("FHR (bpm)")
    ax1.legend(loc="upper left", fontsize=7, ncol=4, frameon=False)
    ax1.set_title(title, fontsize=10, loc="left")
    ax1.grid(alpha=0.2)
    ax2.plot(t, w.uc, color="#6a1b9a", lw=0.8)
    for p in a.contractions:
        ax2.axvline(t[p], color="#6a1b9a", alpha=0.35, lw=0.8)
    ax2.set_ylabel("UC")
    ax2.set_xlabel("minutes before end of recording (red = late/prolonged decel, pink = other decel, green = accel)")
    ax2.set_ylim(0, 110)
    ax2.grid(alpha=0.2)
    fig.tight_layout()
    return fig
