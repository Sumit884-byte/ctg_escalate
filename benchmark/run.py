"""Head-to-head benchmark (pre-registered in benchmark/README.md).

  python benchmark/run.py --smoke      # 2 folds x 2 epochs on development data only; never touches the held-out set
  python benchmark/run.py              # full run: 5-fold CV on dev, then the held-out set scored once (logged)
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold

from common import (FS, ROOT, SEED, SEG, SHIFT_MIN, WIN, MCNN, PatchTST, ResNet1D, ctu_arrays, ctu_labels, segment,
                    to_1hz, windows)

sys.path.insert(0, str(ROOT))
from ctg.metrics import auprc, auroc, bootstrap_ci, paired_auroc_diff  # noqa: E402

OUT = ROOT / "results" / "benchmark"
LOG = OUT / "holdout_runs.log"
PRE = ROOT / "models" / "patchtst_pretrained.pt"
MODELS = {"M1_MCNN": ("cnn", MCNN), "M2_ResNet1D": ("cnn", ResNet1D), "M3_PatchTST_scratch": ("patch", PatchTST),
          "M4_PatchTST_pretrained": ("patch_pt", PatchTST)}
MAX_EP, PATIENCE, BS_CNN, BS_PATCH, WIN_PER_REC = 40, 8, 32, 64, 8
SHIFT = SHIFT_MIN * 60 * FS
DEV = torch.accelerator.current_accelerator() or torch.device("cpu")


def make(name):
    kind, cls = MODELS[name]
    m = cls()
    if kind == "patch_pt":
        m.load_state_dict(torch.load(PRE, map_location="cpu"))
    return kind, m.to(DEV)


@torch.no_grad()
def predict(m, kind, X):
    m.eval()
    seg = segment(X, 0)
    if kind == "cnn":
        return torch.sigmoid(m(torch.from_numpy(to_1hz(seg)).to(DEV))).cpu().numpy()
    w = windows(seg)  # (n, k, 2, WIN)
    p = torch.sigmoid(m(torch.from_numpy(w.reshape(-1, 2, WIN)).to(DEV))).cpu().numpy()
    return p.reshape(w.shape[0], w.shape[1]).mean(1)


def fit(name, Xtr, ytr, Xva, yva, rng, max_ep):
    kind, m = make(name)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4 if kind == "patch_pt" else 1e-3, weight_decay=1e-2)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - ytr).sum() / ytr.sum()).to(DEV))
    best, best_auc, bad = None, -1.0, 0
    for ep in range(max_ep):
        m.train()
        if kind == "cnn":
            order = rng.permutation(len(Xtr))
            for b in range(0, len(order), BS_CNN):
                ii = order[b:b + BS_CNN]
                x = np.stack([segment(Xtr[i], int(rng.integers(0, SHIFT + 1))) for i in ii])
                opt.zero_grad()
                lossf(m(torch.from_numpy(to_1hz(x)).to(DEV)), torch.from_numpy(ytr[ii]).to(DEV)).backward()
                opt.step()
        else:
            items = [(i, int(rng.integers(0, SHIFT + 1)), int(rng.integers(0, SEG - WIN + 1)))
                     for i in range(len(Xtr)) for _ in range(WIN_PER_REC)]
            order = rng.permutation(len(items))
            for b in range(0, len(order), BS_PATCH):
                sel = [items[j] for j in order[b:b + BS_PATCH]]
                x = np.stack([segment(Xtr[i], sh)[:, s:s + WIN] for i, sh, s in sel])
                y = np.array([ytr[i] for i, _, _ in sel], np.float32)
                opt.zero_grad()
                lossf(m(torch.from_numpy(x).to(DEV)), torch.from_numpy(y).to(DEV)).backward()
                opt.step()
        a = auroc(yva, predict(m, kind, Xva))
        if a > best_auc:
            best, best_auc, bad = copy.deepcopy(m.state_dict()), a, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    m.load_state_dict(best)
    return m, kind, best_auc, ep + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rerun-reason")
    a = ap.parse_args()
    torch.manual_seed(SEED)
    sp = ROOT / "splits"
    hold_sha = hashlib.sha256((sp / "holdout_ids.txt").read_bytes()).hexdigest()
    assert hold_sha == (sp / "holdout_ids.sha256").read_text().split()[0], "holdout list changed"
    if not a.smoke and LOG.exists() and LOG.read_text().strip() and not a.rerun_reason:
        sys.exit(f"benchmark held-out set already scored; see {LOG}")
    dev = (sp / "dev_ids.txt").read_text().split()
    Xd, yd = ctu_arrays(dev), ctu_labels(dev)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xd, yd))
    n_folds, max_ep = (2, 2) if a.smoke else (5, MAX_EP)
    oof, fold_models, info = {}, {}, {}
    for name in MODELS:
        rng = np.random.default_rng(SEED)
        torch.manual_seed(SEED)
        oof[name], fold_models[name], info[name] = np.full(len(dev), np.nan), [], []
        for k, (tr, va) in enumerate(folds[:n_folds]):
            m, kind, best, eps = fit(name, Xd[tr], yd[tr], Xd[va], yd[va], rng, max_ep)
            oof[name][va] = predict(m, kind, Xd[va])
            fold_models[name].append((m, kind))
            info[name].append({"fold": k, "val_auroc": round(best, 3), "epochs": eps})
            print(name, info[name][-1], flush=True)
    ok = ~np.isnan(oof["M1_MCNN"])
    dev_cv = {n: auroc(yd[ok], oof[n][ok]) for n in MODELS}
    print("dev CV AUROC (out-of-fold):", {k: round(v, 3) for k, v in dev_cv.items()})
    if a.smoke:
        return

    # ---------------- held-out set, scored once
    pred = pd.read_csv(ROOT / "results" / "holdout" / "predictions.csv", dtype={"record": str})
    hold = pred["record"].tolist()
    assert sorted(hold) == sorted((sp / "holdout_ids.txt").read_text().split())
    Xh, yh = ctu_arrays(hold), ctu_labels(hold)
    assert (yh == pred["y"].values).all()
    S = {"CTG_Escalate (ours, frozen)": pred["p_ctg_escalate"].values,
         "B0 FIGO rule": pred["figo_class"].values.astype(float),
         "B1 LR 7 FIGO features": pred["p_b1"].values, "B2 GBM 29 features": pred["p_b2"].values}
    for n in MODELS:
        S[n] = np.mean([predict(m, kind, Xh) for m, kind in fold_models[n]], axis=0)
        pred[f"p_{n}"] = S[n]
    ref = S["CTG_Escalate (ours, frozen)"]
    R = {"protocol": "benchmark/README.md", "holdout_sha256": hold_sha, "n": len(yh), "positives": int(yh.sum()),
         "dev_cv_auroc_oof": dev_cv, "folds": info,
         "holdout": {n: {"auroc": bootstrap_ci(yh, s, auroc, seed=SEED), "auprc": auprc(yh, s),
                         "minus_ctg_escalate": None if s is ref else paired_auroc_diff(yh, s, ref, seed=SEED)}
                     for n, s in S.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(R, indent=2, default=float))
    pred.to_csv(OUT / "predictions.csv", index=False)
    with open(LOG, "a") as fh:
        fh.write(json.dumps({"utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                             "rerun_reason": a.rerun_reason, "holdout_sha256": hold_sha,
                             "pretrained_sha256": hashlib.sha256(PRE.read_bytes()).hexdigest()}) + "\n")
    for n, r in R["holdout"].items():
        v = r["auroc"]
        d = r["minus_ctg_escalate"]
        print(f"{n:30s} AUROC {v['point']:.3f} ({v['lo']:.3f}-{v['hi']:.3f})"
              + (f"  vs ours {d['point']:+.3f} ({d['lo']:+.3f} to {d['hi']:+.3f})" if d else ""))


if __name__ == "__main__":
    main()
