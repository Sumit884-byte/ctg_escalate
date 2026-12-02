"""Model definitions. Hyperparameters are fixed a priori (no tuning) to keep the small dev set honest."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_lr(C: float = 1.0):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, max_iter=2000))


def make_gbm(seed: int):
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                          min_samples_leaf=20, l2_regularization=1.0,
                                          random_state=seed)


class Ensemble:
    """CTG-Escalate scorer. mode="mean": mean of full-feature L2 logistic regression and gradient boosting
    probabilities; mode="lr": the logistic regression alone. Either is followed by a Platt (logistic)
    calibrator fitted on out-of-fold dev scores. The mode is chosen on dev CV (see develop.py)."""

    def __init__(self, features: list[str], seed: int, mode: str = "mean"):
        self.features = features
        self.mode = mode
        self.lr = make_lr(C=0.1)
        self.gbm = make_gbm(seed)
        self.calibrator = None

    def fit(self, X, y):
        Xf = X[self.features]
        self.lr.fit(Xf, y)
        self.gbm.fit(Xf, y)
        return self

    def raw_score(self, X) -> np.ndarray:
        Xf = X[self.features]
        p_lr = self.lr.predict_proba(Xf)[:, 1]
        if self.mode == "lr":
            return p_lr
        return 0.5 * (p_lr + self.gbm.predict_proba(Xf)[:, 1])

    def predict_proba(self, X) -> np.ndarray:
        s = self.raw_score(X)
        return self.calibrator.predict_proba(_logit(s)[:, None])[:, 1] if self.calibrator else s

    def drivers(self, X, top: int = 3) -> list[list[tuple[str, float]]]:
        """Per-record top contributions from the logistic-regression half (standardized coef x value)."""
        imp, sc, lr = self.lr.steps[0][1], self.lr.steps[1][1], self.lr.steps[2][1]
        z = sc.transform(imp.transform(X[self.features]))
        contrib = z * lr.coef_[0]
        out = []
        for row in contrib:
            order = np.argsort(-row)[:top]
            out.append([(self.features[i], float(row[i])) for i in order])
        return out


def fit_calibrator(raw_scores: np.ndarray, y: np.ndarray) -> LogisticRegression:
    return LogisticRegression(C=1e6, max_iter=1000).fit(_logit(raw_scores)[:, None], y)


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))
