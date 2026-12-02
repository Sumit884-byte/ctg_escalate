"""M4 pretraining: channel-asymmetric masked autoencoding (Fridman & Ben Shachar 2026) on the merged corpus.

Only recordings with pretrain_ok == True (no CTU-UHB or JNU-CTG held-out trace) are sampled. Windows are 1,800
samples (7.5 min at 4 Hz) with < 30% FHR missing; FHR patches are masked, UC never; MSE on masked FHR only.

  python benchmark/pretrain.py [--steps 4000]
"""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from common import ROOT, SEED, WIN, PatchTST, asym_mask, prep

CORPUS = ROOT / "data" / "ctg_corpus"
OUT = ROOT / "models" / "patchtst_pretrained.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    idx = pd.read_csv(CORPUS / "index.csv", low_memory=False)
    idx = idx[idx.pretrain_ok & (idx.n_samples >= WIN)].reset_index(drop=True)
    assert not idx.split.str.contains("holdout").any()
    F = np.load(CORPUS / "fhr_x4.npy", mmap_mode="r")
    U = np.load(CORPUS / "uc_x4.npy", mmap_mode="r")
    w = (idx.n_samples - WIN + 1).to_numpy(float)
    w /= w.sum()  # sample windows uniformly over pretraining hours

    def batch(n):
        xs = []
        while len(xs) < n:
            r = idx.iloc[rng.choice(len(idx), p=w)]
            s = int(r.offset + rng.integers(0, r.n_samples - WIN + 1))
            f = F[s:s + WIN] / 4.0
            if (f == 0).mean() > 0.3:
                continue
            xs.append(prep(np.where(f == 0, np.nan, f), U[s:s + WIN] / 4.0))
        return torch.from_numpy(np.stack(xs))

    m = PatchTST()
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    log = []
    for step in range(1, a.steps + 1):
        x = batch(a.batch)
        pt = m.patches(x).clone()  # (B, 2, N, P)
        mask = torch.from_numpy(asym_mask(len(x), rng))
        target = pt[:, 0][mask]
        pt[:, 0][mask] = 0.0  # zero masked FHR patches; UC untouched
        loss = ((m.recon(m.encode(pt))[mask] - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            log.append({"step": step, "mse": float(loss)})
            print(log[-1], flush=True)
    torch.save(m.state_dict(), OUT)
    h = hashlib.sha256(OUT.read_bytes()).hexdigest()
    (ROOT / "results" / "benchmark").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "benchmark" / "pretrain_log.json").write_text(json.dumps(
        {"steps": a.steps, "batch": a.batch, "windows_seen": a.steps * a.batch, "corpus_records": len(idx),
         "sha256": h, "log": log}, indent=1))
    print("saved", OUT, h[:16])


if __name__ == "__main__":
    main()
