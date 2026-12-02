"""v2 candidate search on the 386 DEVELOPMENT labours only. Never reads the held-out signals or labels.

The frozen v1 model (models/models.pkl, config.yaml) and its held-out score are not touched. The held-out set was
already scored once, so nothing here can be judged on it; results are development CV only.

Protocol (same folds as develop.py: RepeatedStratifiedKFold 5x5, seed 20261204):
  - every hyperparameter is chosen INSIDE the training part of each outer fold (nested CV), so the outer score
    is an honest estimate of the whole recipe;
  - the CNN early-stops on an inner 20% of the training fold, never on the outer test fold;
  - metric: mean over the 5 repeats of pooled out-of-fold AUROC (as config.yaml), plus mean per-fold AUROC.

  python improve/explore_dev.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmark"))

from ctg.data import load_signals  # noqa: E402
from ctg.features import model_feature_names  # noqa: E402
from ctg.metrics import auroc  # noqa: E402
from ctg.signal import prepare_window  # noqa: E402

SEED = 20261204
OUT = ROOT / "results" / "improve"
FS = 4


def load_dev():
    df = pd.read_csv(ROOT / "data" / "features.csv", dtype={"record": str}).set_index("record")
    dev = (ROOT / "splits" / "dev_ids.txt").read_text().split()
    hold = set((ROOT / "splits" / "holdout_ids.txt").read_text().split())
    assert not hold.intersection(dev)
    return df.loc[dev]


def trailing_loss(ids, minutes):
    out = {m: [] for m in minutes}
    for rid in ids:
        v = prepare_window(*load_signals(rid)).valid
        for m in minutes:
            out[m].append(1 - v[-m * 60 * FS:].mean())
    return {m: np.array(v) for m, v in out.items()}


# ------------------------------------------------------------------ candidates: fit(Xtr, ytr) -> predict(Xte)
INNER = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)


def lr_fixed(C):
    return lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 LogisticRegression(C=C, max_iter=5000))


def lr_nested(penalty="l2"):
    def mk():
        kw = dict(solver="saga", l1_ratio=0.5) if penalty == "elasticnet" else {}
        base = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(penalty=penalty, max_iter=10000, **kw))
        return GridSearchCV(base, {"logisticregression__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]},
                            scoring="roc_auc", cv=INNER)
    return mk


def spline_lr_nested():
    base = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         SplineTransformer(n_knots=4, degree=2, extrapolation="linear"),
                         LogisticRegression(max_iter=5000))
    return lambda: GridSearchCV(base, {"logisticregression__C": [0.001, 0.003, 0.01, 0.03, 0.1]},
                                scoring="roc_auc", cv=INNER)


def gbm_nested():
    base = HistGradientBoostingClassifier(learning_rate=0.03, max_iter=300, l2_regularization=1.0,
                                          random_state=SEED)
    return lambda: GridSearchCV(base, {"max_depth": [2, 3], "min_samples_leaf": [20, 40]}, scoring="roc_auc",
                                cv=INNER)


SKLEARN = {"v1_LR_C0.1 (frozen recipe)": lr_fixed(0.1), "LR_L2_nested_C": lr_nested("l2"),
           "LR_elasticnet_nested_C": lr_nested("elasticnet"), "spline_LR_nested_C": spline_lr_nested(),
           "GBM_nested": gbm_nested()}


def cnn_scores(X_sig, y, tr, te, fold_seed):
    """MCNN from the benchmark, early-stopped on an inner 20% of the training fold only."""
    import torch
    from run import fit as bench_fit, predict as bench_predict
    itr, iva = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=fold_seed)
    torch.manual_seed(fold_seed)
    m, kind, _, _ = bench_fit("M1_MCNN", X_sig[itr], y[itr], X_sig[iva], y[iva], np.random.default_rng(fold_seed),
                              40)
    return bench_predict(m, kind, X_sig[te])


def main():
    d = load_dev()
    y = d["y_primary"].values.astype(int)
    feats = model_feature_names(d.columns.drop(["ph", "y_primary", "y_secondary", "caesarean"]))
    print(f"dev n={len(d)} positives={y.sum()} features={len(feats)}", flush=True)
    X = d[feats]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    splits = list(cv.split(X, y))

    from common import ctu_arrays
    X_sig = ctu_arrays(list(d.index))

    names = list(SKLEARN) + ["MCNN (inner early stop)", "v1_LR + MCNN rank-average"]
    oof = {k: np.zeros((5, len(d))) for k in names}
    fold_auc = {k: [] for k in names}
    t0 = time.time()
    for i, (tr, te) in enumerate(splits):
        r = i // 5
        for k, mk in SKLEARN.items():
            m = mk().fit(X.iloc[tr], y[tr])
            oof[k][r, te] = m.predict_proba(X.iloc[te])[:, 1]
        oof["MCNN (inner early stop)"][r, te] = cnn_scores(X_sig, y.astype(np.float32), tr, te, SEED + i)
        a = rankdata(oof["v1_LR_C0.1 (frozen recipe)"][r, te]) / len(te)
        b = rankdata(oof["MCNN (inner early stop)"][r, te]) / len(te)
        oof["v1_LR + MCNN rank-average"][r, te] = (a + b) / 2
        for k in names:
            fold_auc[k].append(auroc(y[te], oof[k][r, te]))
        print(f"fold {i + 1}/25  {time.time() - t0:.0f}s  " +
              "  ".join(f"{k.split()[0]}={fold_auc[k][-1]:.3f}" for k in names), flush=True)

    rep = {k: [auroc(y, oof[k][r]) for r in range(5)] for k in names}
    base = "v1_LR_C0.1 (frozen recipe)"
    res = {}
    for k in names:
        diff = np.array(fold_auc[k]) - np.array(fold_auc[base])
        res[k] = {"pooled_auroc_mean": float(np.mean(rep[k])), "pooled_auroc_sd": float(np.std(rep[k])),
                  "per_fold_auroc_mean": float(np.mean(fold_auc[k])),
                  "minus_v1_per_fold_mean": float(diff.mean()),
                  "folds_better_than_v1": int((diff > 0).sum())}

    # Gate check (the "fix first" from the v1 miss): does adding a trailing-gap rule help answered-trace AUROC?
    tl = trailing_loss(list(d.index), [10, 20])
    p = oof[base].mean(0)
    loss = d["fhr_loss"].values
    gate = {}
    for name, ans in {"v1 gate (total loss <= 0.45)": loss <= 0.45,
                      "+ last 10 min loss <= 0.5": (loss <= 0.45) & (tl[10] <= 0.5),
                      "+ last 20 min loss <= 0.5": (loss <= 0.45) & (tl[20] <= 0.5)}.items():
        gate[name] = {"abstain_rate": float(1 - ans.mean()), "auroc_answered": auroc(y[ans], p[ans]),
                      "acidemic_abstained": int(y[~ans].sum())}

    OUT.mkdir(parents=True, exist_ok=True)
    report = {"scope": "development set only (386 labours, 73 acidemic); held-out untouched",
              "cv": "RepeatedStratifiedKFold 5x5 seed 20261204, nested inner 5-fold for hyperparameters",
              "candidates": res, "gate": gate}
    (OUT / "dev_cv.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
