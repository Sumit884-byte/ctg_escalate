"""JNU-CTG experiments (pre-registered in external/jnu/README.md before running).

E1  Pipeline vs experts: computerized FIGO rule (ctg/features.py, unchanged) vs the two senior obstetricians'
    FIGO label, all 12,606 pregnancies; plus an LR on our 29 features trained on dev, scored on holdout.
E2  External validation, no retraining: frozen CTU-UHB CTG-Escalate model -> neonatal asphyxia.
E3  Retrain the same pipeline on JNU dev (5x3 repeated stratified CV), select by dev-CV AUROC, score the locked
    holdout once against: expert FIGO label, computerized FIGO rule (B0), LR on 7 FIGO features (B1).

  python external/jnu/run.py            # refuses a second holdout run unless --rerun-reason is given
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ctg.features import FIGO_FEATURES  # noqa: E402
from ctg.metrics import auprc, auroc, bootstrap_ci, confusion, paired_auroc_diff, sens_at_spec  # noqa: E402
from ctg.models import make_gbm, make_lr  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = ROOT / "results" / "jnu"
LOG = OUT / "holdout_runs.log"
SEED = 20261204


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun-reason")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    hold_sha = hashlib.sha256((HERE / "splits" / "holdout_records.txt").read_bytes()).hexdigest()
    assert hold_sha == (HERE / "splits" / "holdout_records.sha256").read_text().split()[0], "holdout list changed"
    if LOG.exists() and LOG.read_text().strip() and not args.rerun_reason:
        sys.exit(f"JNU holdout already scored; see {LOG}. Pass --rerun-reason to re-run (it is logged).")

    df = pd.read_csv(ROOT / "data" / "jnu_features.csv", dtype={"record_id": str}).set_index("record_id")
    dev_ids = (HERE / "splits" / "dev_records.txt").read_text().split()
    hold_ids = (HERE / "splits" / "holdout_records.txt").read_text().split()
    with open(ROOT / "models" / "models.pkl", "rb") as fh:
        M = pickle.load(fh)
    feats = M["features"]
    import yaml
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    R = {"dataset": "JNU-CTG v1.0.0 (Zenodo 10.5281/zenodo.21800730, CC BY 4.0)",
         "unit": "one recording (first listed) per pregnancy; 30-minute antepartum window",
         "holdout_sha256": hold_sha}

    # ---------------- E1: pipeline vs experts (expert FIGO label: 0 normal, 1 abnormal)
    exp = df["figo_label"].astype(int).values
    rule_abn = (df["figo_class"].values >= 1).astype(int)
    c = confusion(exp, rule_abn)
    R["E1_rule_vs_expert_all"] = {
        "n": int(len(df)), "expert_abnormal_rate": float(exp.mean()), "rule_abnormal_rate": float(rule_abn.mean()),
        "agreement": float((exp == rule_abn).mean()), "cohen_kappa": float(cohen_kappa_score(exp, rule_abn)),
        "rule_sensitivity_for_expert_abnormal": c["sensitivity"], "rule_specificity": c["specificity"],
        "rule_class_counts": {int(k): int(v) for k, v in df["figo_class"].value_counts().sort_index().items()}}
    dev, hold = df.loc[dev_ids], df.loc[hold_ids]
    lr_exp = make_lr(C=0.1).fit(dev[feats], dev["figo_label"].astype(int))
    p_exp = lr_exp.predict_proba(hold[feats])[:, 1]
    R["E1_lr_features_predict_expert_label_holdout"] = {
        "n": int(len(hold)), "auroc": bootstrap_ci(hold["figo_label"].astype(int).values, p_exp, auroc, seed=SEED),
        "auroc_rule_class": auroc(hold["figo_label"].astype(int).values, hold["figo_class"].values)}

    # outcome analyses: drop the 38 pregnancies with no recorded asphyxia outcome
    dev = dev[dev["neonatal_asphyxia"].notna()]
    hold = hold[hold["neonatal_asphyxia"].notna()]
    yd, yh = dev["neonatal_asphyxia"].astype(int).values, hold["neonatal_asphyxia"].astype(int).values
    a1 = pd.to_numeric(hold["apgar_1min"], errors="coerce")  # one "/" and one "90" in the data -> missing
    a1[(a1 < 0) | (a1 > 10)] = np.nan
    ok2 = a1.notna().values
    yh2 = (a1[ok2] <= 7).astype(int).values

    # ---------------- E2: frozen CTU-UHB model, no retraining
    allo = df[df["neonatal_asphyxia"].notna()]
    ya = allo["neonatal_asphyxia"].astype(int).values
    p_frozen_all = M["ctg_escalate"].predict_proba(allo)
    p_frozen_h = M["ctg_escalate"].predict_proba(hold)
    gate = cfg["abstain_if_fhr_loss_above"]
    thr = cfg["escalate_if_probability_above"]
    ans = allo["fhr_loss"].values <= gate
    R["E2_frozen_ctu_model"] = {
        "n_all": int(len(allo)), "asphyxia_all": int(ya.sum()),
        "auroc_all": bootstrap_ci(ya, p_frozen_all, auroc, seed=SEED),
        "auroc_holdout": bootstrap_ci(yh, p_frozen_h, auroc, seed=SEED),
        "b0_rule_auroc_all": auroc(ya, allo["figo_class"].values),
        "expert_figo_auroc_all": auroc(ya, allo["figo_label"].values),
        "frozen_policy_all": {"check_transducer_per_1000": round(1000 * (~ans).mean(), 1),
                              "escalate_per_1000": round(1000 * (ans & (p_frozen_all > thr)).mean(), 1),
                              "answered_confusion": confusion(ya[ans], p_frozen_all[ans] > thr)},
        "mean_predicted_risk": float(p_frozen_all.mean()), "observed_rate": float(ya.mean())}

    # ---------------- E3: retrain on JNU dev
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    oof = {k: np.zeros((3, len(dev))) for k in ["B1_logreg_figo", "LR_full", "GBM_full"]}
    for i, (tr, te) in enumerate(cv.split(dev, yd)):
        r = i // 5
        Xtr, Xte = dev.iloc[tr], dev.iloc[te]
        oof["B1_logreg_figo"][r, te] = make_lr(C=1.0).fit(Xtr[FIGO_FEATURES], yd[tr]).predict_proba(
            Xte[FIGO_FEATURES])[:, 1]
        oof["LR_full"][r, te] = make_lr(C=0.1).fit(Xtr[feats], yd[tr]).predict_proba(Xte[feats])[:, 1]
        oof["GBM_full"][r, te] = make_gbm(SEED + i).fit(Xtr[feats], yd[tr]).predict_proba(Xte[feats])[:, 1]
    cv_rep = {k: {"auroc_mean": float(np.mean([auroc(yd, v[r]) for r in range(3)])),
                  "auroc_sd": float(np.std([auroc(yd, v[r]) for r in range(3)]))} for k, v in oof.items()}
    cv_rep["expert_figo_label"] = {"auroc": auroc(yd, dev["figo_label"].values)}
    cv_rep["B0_figo_rule"] = {"auroc": auroc(yd, dev["figo_class"].values)}
    chosen = max(["LR_full", "GBM_full"], key=lambda k: cv_rep[k]["auroc_mean"])
    # operating point: match the experts' FIGO 'abnormal' specificity on dev, out-of-fold
    exp_spec_dev = confusion(yd, dev["figo_label"].values == 1)["specificity"]
    _, thr_jnu = sens_at_spec(yd, oof[chosen].mean(axis=0), exp_spec_dev)

    final = {"B1_logreg_figo": make_lr(C=1.0).fit(dev[FIGO_FEATURES], yd),
             "LR_full": make_lr(C=0.1).fit(dev[feats], yd), "GBM_full": make_gbm(SEED).fit(dev[feats], yd)}
    s = {"CTG_Escalate_JNU": final[chosen].predict_proba(hold[feats])[:, 1],
         "B1_logreg_figo": final["B1_logreg_figo"].predict_proba(hold[FIGO_FEATURES])[:, 1],
         ("GBM_full" if chosen == "LR_full" else "LR_full"):
             final["GBM_full" if chosen == "LR_full" else "LR_full"].predict_proba(hold[feats])[:, 1],
         "expert_figo_label": hold["figo_label"].values.astype(float),
         "B0_figo_rule": hold["figo_class"].values.astype(float),
         "frozen_CTU_model": p_frozen_h}
    alert = s["CTG_Escalate_JNU"] > thr_jnu
    exp_alert = hold["figo_label"].values == 1
    n = len(hold)
    R["E3_retrained"] = {
        "dev": {"n": int(len(dev)), "asphyxia": int(yd.sum()), "cv": cv_rep, "chosen": chosen,
                "threshold_rule": "match expert-FIGO 'abnormal' specificity on dev, out-of-fold",
                "expert_specificity_dev": exp_spec_dev, "threshold": float(thr_jnu)},
        "holdout": {"n": int(n), "asphyxia": int(yh.sum()), "apgar1_le7": int(yh2.sum()),
                    "auroc": {k: bootstrap_ci(yh, v, auroc, seed=SEED) for k, v in s.items()},
                    "auprc": {k: auprc(yh, v) for k, v in s.items()},
                    "auroc_secondary_apgar1_le7": {k: auroc(yh2, v[ok2]) for k, v in s.items()},
                    "paired_vs_expert": paired_auroc_diff(yh, s["CTG_Escalate_JNU"], s["expert_figo_label"], seed=SEED),
                    "paired_vs_b0": paired_auroc_diff(yh, s["CTG_Escalate_JNU"], s["B0_figo_rule"], seed=SEED),
                    "policy_per_1000": {
                        "model_alerts": round(1000 * alert.mean(), 1),
                        "model_missed_asphyxia": f"{int((~alert & (yh == 1)).sum())} of {int(yh.sum())}",
                        "model": confusion(yh, alert),
                        "expert_abnormal_alerts": round(1000 * exp_alert.mean(), 1),
                        "expert_missed_asphyxia": f"{int((~exp_alert & (yh == 1)).sum())} of {int(yh.sum())}",
                        "expert": confusion(yh, exp_alert)}}}
    (OUT / "results.json").write_text(json.dumps(R, indent=2, default=float))
    with open(LOG, "a") as fh:
        fh.write(json.dumps({"utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                             "rerun_reason": args.rerun_reason, "holdout_sha256": hold_sha}) + "\n")
    print(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    main()
