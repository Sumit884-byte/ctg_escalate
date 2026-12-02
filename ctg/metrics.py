"""Evaluation metrics with bootstrap confidence intervals, reported in clinical units."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _safe(fn, y, s):
    return float(fn(y, s)) if len(np.unique(y)) == 2 else float("nan")


def auroc(y, s):
    return _safe(roc_auc_score, y, s)


def auprc(y, s):
    return _safe(average_precision_score, y, s)


def bootstrap_ci(y, s, fn, n=1000, seed=0, alpha=0.05):
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(fn(y[i], s[i]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": fn(y, s), "lo": float(lo), "hi": float(hi)}


def paired_auroc_diff(y, s_a, s_b, n=1000, seed=0):
    """Bootstrap CI for AUROC(a) - AUROC(b) on the same records."""
    y, s_a, s_b = map(np.asarray, (y, s_a, s_b))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            d.append(roc_auc_score(y[i], s_a[i]) - roc_auc_score(y[i], s_b[i]))
    d = np.asarray(d)
    return {"point": auroc(y, s_a) - auroc(y, s_b), "lo": float(np.percentile(d, 2.5)),
            "hi": float(np.percentile(d, 97.5)), "p_le_0": float((d <= 0).mean())}


def confusion(y, alert):
    y, alert = np.asarray(y).astype(bool), np.asarray(alert).astype(bool)
    tp, fn = int((y & alert).sum()), int((y & ~alert).sum())
    fp, tn = int((~y & alert).sum()), int((~y & ~alert).sum())
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "ppv": tp / max(tp + fp, 1)}


def sens_at_spec(y, s, target_spec):
    """Highest sensitivity achievable with specificity >= target_spec."""
    y, s = np.asarray(y), np.asarray(s)
    neg = np.sort(s[y == 0])
    if len(neg) == 0:
        return float("nan"), float("nan")
    k = int(np.ceil(target_spec * len(neg)))
    thr = neg[k - 1] if k >= 1 else -np.inf
    # alert when score > thr
    return float((s[y == 1] > thr).mean()), float(thr)


def ece(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)
