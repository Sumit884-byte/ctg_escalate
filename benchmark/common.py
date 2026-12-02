"""Shared data preparation and network definitions for the head-to-head benchmark (see benchmark/README.md)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ctg.data import load_clinical, load_signals  # noqa: E402

FS = 4
SEG_MIN, SHIFT_MIN = 60, 5  # model sees the last 60 min; training shifts the window end by up to 5 min
SEG = SEG_MIN * 60 * FS
BUF = (SEG_MIN + SHIFT_MIN) * 60 * FS
WIN, PATCH, STRIDE = 1800, 48, 24  # PatchTST context (7.5 min at 4 Hz), patch length, stride
SEED = 20261204


# ------------------------------------------------------------------------------------------ preprocessing
def prep(fhr: np.ndarray, uc: np.ndarray) -> np.ndarray:
    """CTGDL / Fridman recipe. Returns float32 (2, n): FHR/160 and UC/100, both in about [0, 1]."""
    f = np.asarray(fhr, float).copy()
    f[(f < 50) | (f > 210) | ~np.isfinite(f)] = np.nan
    ok = np.isfinite(f)
    if ok.sum() >= 2:
        idx = np.arange(len(f))
        f = np.interp(idx, idx[ok], f[ok])  # edges take nearest value
    else:
        f = np.full(len(f), 140.0)
    u = np.nan_to_num(np.asarray(uc, float), nan=0.0)
    return np.stack([np.clip(f, 50, 210) / 160.0, np.clip(u, 0, 100) / 100.0]).astype(np.float32)


def ctu_arrays(ids: list[str]) -> np.ndarray:
    """(n, 2, BUF): last 65 min of each recording (left-padded with missing) after prep()."""
    out = np.zeros((len(ids), 2, BUF), np.float32)
    for j, rid in enumerate(ids):
        f, u = load_signals(rid)
        f, u = f[-BUF:], u[-BUF:]
        pad = BUF - len(f)
        f = np.concatenate([np.full(pad, np.nan), f])
        u = np.concatenate([np.zeros(pad), np.nan_to_num(u)])
        out[j] = prep(f, u)
    return out


def ctu_labels(ids: list[str]) -> np.ndarray:
    c = load_clinical()
    return (c.loc[ids, "ph"].values < 7.15).astype(np.float32)


def segment(x: np.ndarray, shift: int = 0) -> np.ndarray:
    """60-min segment ending `shift` samples before delivery. x: (..., 2, BUF)."""
    end = BUF - shift
    return x[..., end - SEG:end]


def to_1hz(x: np.ndarray) -> np.ndarray:
    return x.reshape(*x.shape[:-1], -1, FS).mean(-1)


def windows(seg: np.ndarray, stride: int = 900) -> np.ndarray:
    """(n, 2, SEG) -> (n, n_win, 2, WIN) with the last window ending at delivery."""
    starts = list(range(seg.shape[-1] - WIN, -1, -stride))[::-1]
    return np.stack([seg[..., s:s + WIN] for s in starts], axis=1)


# ------------------------------------------------------------------------------------------ networks
class MCNN(nn.Module):
    """Multimodal CNN after Petrozziello et al. 2019: separate conv stacks for FHR and UC, fused by a dense head."""

    def __init__(self, width=(16, 32, 64, 64, 128), p=0.3):
        super().__init__()

        def branch():
            layers, c = [], 1
            for w in width:
                layers += [nn.Conv1d(c, w, 5, padding=2), nn.BatchNorm1d(w), nn.ReLU(), nn.MaxPool1d(2)]
                c = w
            return nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.fhr, self.uc = branch(), branch()
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(2 * width[-1], 1))

    def forward(self, x):  # x (B, 2, L)
        return self.head(torch.cat([self.fhr(x[:, :1]), self.uc(x[:, 1:])], 1)).squeeze(1)


class _ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(cin, cout, 8, padding="same"), nn.BatchNorm1d(cout), nn.ReLU(),
            nn.Conv1d(cout, cout, 5, padding="same"), nn.BatchNorm1d(cout), nn.ReLU(),
            nn.Conv1d(cout, cout, 3, padding="same"), nn.BatchNorm1d(cout))
        self.skip = nn.Sequential(nn.Conv1d(cin, cout, 1), nn.BatchNorm1d(cout))

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


class ResNet1D(nn.Module):
    """Wang et al. 2017 time-series ResNet (64/128/128), FHR only."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(_ResBlock(1, 64), _ResBlock(64, 128), _ResBlock(128, 128),
                                 nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x[:, :1]).squeeze(1)


N_PATCH = (WIN - PATCH) // STRIDE + 1


class PatchTST(nn.Module):
    """Channel-independent PatchTST backbone (shared across FHR and UC). PatchTST defaults where the paper is silent."""

    def __init__(self, d=128, heads=8, layers=3, ff=256, p=0.2):
        super().__init__()
        self.embed = nn.Linear(PATCH, d)
        self.pos = nn.Parameter(torch.randn(1, N_PATCH, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, p, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.drop = nn.Dropout(p)
        self.recon = nn.Linear(2 * d, PATCH)  # pretraining head: FHR patch from paired FHR+UC tokens
        self.cls = nn.Sequential(nn.Flatten(), nn.Dropout(p), nn.Linear(2 * N_PATCH * d, 1))
        self.d = d

    @staticmethod
    def patches(x):  # (B, 2, WIN) -> (B, 2, N_PATCH, PATCH)
        return x.unfold(-1, PATCH, STRIDE)

    def encode(self, pt):  # (B, 2, N, P) -> (B, N, 2d)
        B = pt.shape[0]
        z = self.enc(self.drop(self.embed(pt.reshape(B * 2, N_PATCH, PATCH)) + self.pos))
        return z.reshape(B, 2, N_PATCH, self.d).permute(0, 2, 1, 3).reshape(B, N_PATCH, 2 * self.d)

    def forward(self, x):  # classification logit per window
        return self.cls(self.encode(self.patches(x))).squeeze(1)


def asym_mask(n_batch: int, rng: np.random.Generator, ratio=0.4) -> np.ndarray:
    """Masked FHR patch positions: groups of >= 2 contiguous patches, never first or last, about `ratio` of the rest."""
    m = np.zeros((n_batch, N_PATCH), bool)
    target = int(round(ratio * (N_PATCH - 2)))
    for b in range(n_batch):
        while m[b].sum() < target:
            ln = rng.integers(2, 5)
            s = rng.integers(1, N_PATCH - 1 - ln + 1)
            m[b, s:s + ln] = True
    return m
