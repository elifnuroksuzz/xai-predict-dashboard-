"""A small, interpretable classifier and its exact per-feature explanation.

The model is a logistic regression on standardised features. For a linear
log-odds model the Shapley value of feature i, with the training mean as the
reference, has a closed form:

    phi_i = w_i * (z_i - mean(z_i)) = w_i * z_i      (z is standardised, so mean 0)

so the log-odds splits exactly into base_value + sum(phi_i).
"""

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

FEATURES = [
    "mean radius",
    "mean texture",
    "mean smoothness",
    "mean concave points",
    "worst area",
    "worst concavity",
]


@dataclass
class Explanation:
    probability: float
    label: str
    base_value: float
    log_odds: float
    contributions: dict


class ExplainableModel:
    def __init__(self):
        data = load_breast_cancer()
        idx = [list(data.feature_names).index(f) for f in FEATURES]
        X = data.data[:, idx]
        self.y = data.target                      # 1 = benign, 0 = malignant
        self.classes = list(data.target_names)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.lo, self.hi = X.min(axis=0), X.max(axis=0)
        Z = (X - self.mean) / self.std
        self.clf = LogisticRegression(max_iter=1000).fit(Z, self.y)
        self.w = self.clf.coef_[0]
        self.b = float(self.clf.intercept_[0])
        self.train_accuracy = float(self.clf.score(Z, self.y))

    def feature_info(self):
        return [
            {"name": n, "min": float(lo), "max": float(hi), "mean": float(m)}
            for n, lo, hi, m in zip(FEATURES, self.lo, self.hi, self.mean)
        ]

    def explain(self, values) -> Explanation:
        x = np.asarray(values, dtype=float)
        z = (x - self.mean) / self.std
        phi = self.w * z
        log_odds = self.b + phi.sum()
        p = 1.0 / (1.0 + np.exp(-log_odds))
        return Explanation(
            probability=float(p),
            label=self.classes[int(p >= 0.5)],
            base_value=self.b,
            log_odds=float(log_odds),
            contributions={n: float(c) for n, c in zip(FEATURES, phi)},
        )
