from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def fit_logistic_pd(df: pd.DataFrame, features: list[str], target: str = "dpd_90_plus") -> dict:
    """Transparent L2-regularized logistic PD baseline with standardized feature reason codes."""
    X_raw = df[features].to_numpy(dtype=float)
    mean = X_raw.mean(axis=0)
    std = np.where(X_raw.std(axis=0) > 0, X_raw.std(axis=0), 1.0)
    X = (X_raw - mean) / std
    X_b = np.column_stack([np.ones(len(X)), X])
    y = df[target].to_numpy(dtype=float)

    def loss(w: np.ndarray) -> float:
        z = np.clip(X_b @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        return float(-np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9)) + 0.05 * np.sum(w[1:] ** 2))

    res = minimize(loss, np.zeros(X_b.shape[1]), method="BFGS")
    w = res.x
    probs = 1.0 / (1.0 + np.exp(-np.clip(X_b @ w, -30, 30)))
    brier = float(np.mean((probs - y) ** 2))
    return {
        "weights": {f: round(float(coef), 4) for f, coef in zip(features, w[1:])},
        "brier_score": round(brier, 4),
        "mean_pd": round(float(probs.mean()), 4),
    }
