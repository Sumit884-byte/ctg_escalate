"""CTG-Escalate demo: replay held-out CTU-UHB records through the frozen system.

  python app.py            # http://127.0.0.1:7860

Research prototype, not a medical device. Every record offered here is from the locked held-out set,
so nothing shown was used to fit or tune the system.
"""
from __future__ import annotations

import json
import os
import pickle

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr  # noqa: E402
import matplotlib

matplotlib.use("Agg")
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from ctg.data import ROOT, load_clinical, load_signals  # noqa: E402
from ctg.features import analyse  # noqa: E402
from ctg.plot import plot_analysis  # noqa: E402
from ctg.signal import prepare_window  # noqa: E402

CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
with open(ROOT / "models" / "models.pkl", "rb") as fh:
    MODEL = pickle.load(fh)["ctg_escalate"]
CLIN = load_clinical()
HOLD = (ROOT / "splits" / "holdout_ids.txt").read_text().split()
RES = json.loads((ROOT / "results" / "holdout" / "results.json").read_text())

FRIENDLY = {
    "baseline_mean": "mean baseline FHR", "baseline_last15": "baseline in last 15 min",
    "baseline_change": "baseline drift over the hour", "baseline_min10": "lowest 10-min baseline",
    "baseline_max10": "highest 10-min baseline", "tachy_frac": "time with tachycardic baseline",
    "brady_frac": "time with bradycardic baseline", "fhr_p5": "5th-percentile FHR", "fhr_sd": "FHR spread",
    "below100_frac": "time with FHR < 100", "ltv_amp_median": "variability amplitude",
    "reduced_var_frac": "minutes with reduced variability", "increased_var_frac": "minutes with increased variability",
    "stv_ms_equiv": "short-term variability", "accels_per_h": "accelerations per hour",
    "decels_per_h": "decelerations per hour", "decel_area_per_h": "deceleration area",
    "decel_area_last30_per_h": "deceleration area, last 30 min", "decel_max_depth": "deepest deceleration",
    "decel_mean_depth": "mean deceleration depth", "decel_mean_dur_s": "mean deceleration duration",
    "decel_longest_s": "longest deceleration", "n_prolonged": "prolonged decelerations",
    "n_late": "late-type decelerations", "n_contractions": "contractions",
    "contr_per_10min": "contractions per 10 min", "decel_contr_ratio": "share of contractions with a deceleration",
    "late_contr_ratio": "share of contractions with a late deceleration",
    "decel_mean_lag_s": "deceleration lag after contraction peak",
}
FIGO_NAME = {0: "normal", 1: "suspicious", 2: "pathological"}

pred = pd.read_csv(ROOT / "results" / "holdout" / "predictions.csv", dtype={"record": str}).set_index("record")


def _choices():
    out = []
    for r in HOLD:
        d = pred.loc[r, "decision"]
        tag = {"escalate": "escalate", "continue": "continue", "abstain": "check transducer"}[d]
        out.append((f"record {r}  ·  system said: {tag}", r))
    return out


def run(rid: str):
    if not rid:
        return None, "", "", ""
    fhr, uc = load_signals(rid)
    a = analyse(prepare_window(fhr, uc))
    f = a.features
    X = pd.DataFrame([f], index=[rid])
    p = float(MODEL.predict_proba(X)[0])
    loss = f["fhr_loss"]
    fig = plot_analysis(a, f"CTU-UHB record {rid} · last 60 minutes before delivery")
    if loss > CFG["abstain_if_fhr_loss_above"]:
        decision = (f"## ⚠️ Signal inadequate: check transducer\n"
                    f"**{loss:.0%}** of the last hour has no usable fetal heart rate "
                    f"(gate: > {CFG['abstain_if_fhr_loss_above']:.0%}). The system does not score this trace. "
                    f"Fix the signal or review the trace manually.")
    elif p > CFG["escalate_if_probability_above"]:
        decision = (f"## 🔴 Escalate for senior review\nEstimated risk of umbilical artery pH < 7.15: **{p:.0%}** "
                    f"(escalation threshold {CFG['escalate_if_probability_above']:.0%}). Signal loss {loss:.0%}.")
    else:
        decision = (f"## 🟢 Continue routine monitoring\nEstimated risk of umbilical artery pH < 7.15: **{p:.0%}** "
                    f"(escalation threshold {CFG['escalate_if_probability_above']:.0%}). Signal loss {loss:.0%}. "
                    f"This is not reassurance: the system misses about half of acidemic births at this threshold.")
    lines = []
    if loss <= CFG["abstain_if_fhr_loss_above"]:  # no risk drivers for a trace the system declined to score
        lines.append("**What pushed the risk up** (logistic-regression contributions, standardized):")
        for k, v in MODEL.drivers(X)[0]:
            if v > 0:
                lines.append(f"- {FRIENDLY.get(k, k)}: {v:+.2f}")
        lines.append("")
    lines.append(
        f"**Trace summary:** longest signal gap {f['longest_gap_s'] / 60:.1f} min · "
        f"baseline {f['baseline_min10']:.0f}–{f['baseline_max10']:.0f} bpm (10-min segments) · "
        f"variability {f['ltv_amp_median']:.0f} bpm · {f['decels_per_h']:.1f} decelerations/h "
        f"({f['n_late']} late-type, {f['n_prolonged']} prolonged) · {f['n_contractions']} contractions detected · "
        f"computerized FIGO class: **{FIGO_NAME[f['figo_class']]}**")
    return fig, decision, "\n".join(lines), ""


def reveal(rid: str):
    if not rid:
        return ""
    ph = CLIN.loc[rid, "ph"]
    d = pred.loc[rid, "decision"]
    acid = ph < 7.15
    if d == "abstain":
        verdict = "The trace was routed to a human (no score)."
    elif acid and d == "escalate":
        verdict = "✅ Correct escalation."
    elif acid:
        verdict = "❌ **Missed**: acidemic birth called 'continue'. This is the error that matters most."
    elif d == "escalate":
        verdict = "False alarm (unnecessary escalation)."
    else:
        verdict = "✅ Correctly not escalated."
    mode = "caesarean" if CLIN.loc[rid, "caesarean"] else "vaginal"
    return f"### Outcome: umbilical artery pH **{ph:.2f}** ({'acidemic' if acid else 'not acidemic'}, {mode} delivery)\n{verdict}"


def eval_md():
    d = RES["discrimination_all"]
    pol, b0 = RES["ctg_escalate_policy"], RES["b0_policy_all"]
    diff = RES["paired_auroc_difference_all"]["CTG_Escalate_minus_B0_figo_rule"]
    row = lambda k, name: (f"| {name} | {d[k]['auroc']['point']:.3f} ({d[k]['auroc']['lo']:.2f}–{d[k]['auroc']['hi']:.2f}) "  # noqa: E731
                           f"| {d[k]['auprc']['point']:.3f} |")
    return "\n".join([
        f"### Locked held-out set: {RES['n']} recordings, {RES['positives_pH_lt_7.15']} with pH < 7.15 (scored once)",
        "| Method | AUROC (95% CI) | AUPRC |", "|---|---|---|",
        row("CTG_Escalate", "**CTG-Escalate** (calibrated LR, 29 features)"),
        row("B0_figo_rule", "B0: computerized FIGO rule"),
        row("B1_logreg_figo", "B1: LR on 7 FIGO features"),
        row("B2_gbm_full", "B2: gradient boosting, 29 features"),
        "",
        f"CTG-Escalate − FIGO rule AUROC: **{diff['point']:+.3f}** (95% CI {diff['lo']:+.3f} to {diff['hi']:+.3f}).",
        "",
        "| Per 100 labours | CTG-Escalate | FIGO rule |", "|---|---|---|",
        f"| Escalations | {pol['escalate_per_100']} | {b0['escalate_per_100']} |",
        f"| 'Check transducer' | {pol['check_transducer_per_100']} | — |",
        f"| Missed acidemic births | {pol['missed_acidemic_per_100']} ({pol['missed_acidemic']}) | "
        f"{b0['missed_acidemic_per_100']} ({b0['missed_acidemic']}) |",
        "",
        "CTG-Escalate did **not** beat B1 or B2 on held-out data; confidence intervals overlap. "
        "See README › Evaluation.",
    ])


with gr.Blocks(title="CTG-Escalate") as demo:
    gr.Markdown("# CTG-Escalate\nSecond-reader triage for intrapartum CTG: **escalate**, **continue**, or "
                "**check transducer**. *Research prototype on retrospective data from one Czech hospital "
                "(2010–2012). Not a medical device. Not for clinical use.*")
    with gr.Tab("Replay a held-out labour"):
        with gr.Row():
            rec = gr.Dropdown(choices=_choices(), label="Held-out record (never used for training or tuning)",
                              value="2011", scale=4)
            go = gr.Button("Analyse", variant="primary", scale=1)
        plot = gr.Plot(label="FHR and contractions")
        with gr.Row():
            dec = gr.Markdown()
            why = gr.Markdown()
        rv = gr.Button("Reveal outcome (umbilical artery pH)")
        out = gr.Markdown()
        go.click(run, rec, [plot, dec, why, out])
        rec.change(run, rec, [plot, dec, why, out])
        rv.click(reveal, rec, out)
        demo.load(run, rec, [plot, dec, why, out])
    with gr.Tab("Evaluation"):
        gr.Markdown(eval_md())
        gr.Image(str(ROOT / "results" / "holdout" / "roc_calibration.png"), show_label=False)

if __name__ == "__main__":
    demo.launch()
