"""Plot every held-out false negative and every abstained trace, with the features that drove the score.

Reads results/holdout/predictions.csv (written by evaluate.py). Changes no numbers.
Writes figures to results/holdout/cases/ and a table to results/holdout/error_cases.md.
"""
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ctg.data import ROOT, load_signals  # noqa: E402
from ctg.features import analyse  # noqa: E402
from ctg.plot import plot_analysis  # noqa: E402
from ctg.signal import prepare_window  # noqa: E402

OUT = ROOT / "results" / "holdout"


def main():
    pred = pd.read_csv(OUT / "predictions.csv", dtype={"record": str})
    feats = pd.read_csv(ROOT / "data" / "features.csv", dtype={"record": str}).set_index("record")
    with open(ROOT / "models" / "models.pkl", "rb") as fh:
        model = pickle.load(fh)["ctg_escalate"]
    (OUT / "cases").mkdir(exist_ok=True)
    fn = pred[(pred.y == 1) & (pred.decision == "continue")].sort_values("ph")
    ab = pred[pred.decision == "abstain"].sort_values("ph")
    rows = []
    for kind, sub in [("false negative", fn), ("abstained", ab)]:
        for _, r in sub.iterrows():
            f = feats.loc[r.record]
            drv = model.drivers(feats.loc[[r.record]])[0]
            a = analyse(prepare_window(*load_signals(r.record)))
            fig = plot_analysis(a, f"{r.record}  {kind}  pH {r.ph}  p={r.p_ctg_escalate:.2f}  "
                                   f"FIGO class {r.figo_class}  signal loss {r.fhr_loss:.0%}")
            fig.savefig(OUT / "cases" / f"{kind.replace(' ', '_')}_{r.record}.png", dpi=90)
            plt.close(fig)
            rows.append({
                "record": r.record, "kind": kind, "pH": r.ph, "p": round(r.p_ctg_escalate, 3),
                "FIGO": int(r.figo_class), "signal loss": f"{r.fhr_loss:.0%}",
                "baseline min/max (10-min)": f"{f.baseline_min10:.0f}/{f.baseline_max10:.0f}",
                "decels/h": round(f.decels_per_h, 1), "decel area last 30 min /h": int(f.decel_area_last30_per_h),
                "STV": round(f.stv_ms_equiv, 2),
                "top LR drivers (+ raises risk)": ", ".join(f"{k} {v:+.2f}" for k, v in drv),
            })
    t = pd.DataFrame(rows)
    (OUT / "error_cases.md").write_text(t.to_markdown(index=False))
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
