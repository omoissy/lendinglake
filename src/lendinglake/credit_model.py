from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def holdout_split(
    df: pd.DataFrame,
    test_size: float = 0.3,
    seed: int = 0,
    time_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train and held-out test sets.

    With ``time_col`` the latest ``test_size`` share of rows (by that column) is held out, so the model
    is scored on later loans than it was fit on. Without it the split is random with a fixed seed.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    n_test = max(1, round(len(df) * test_size))
    if n_test >= len(df):
        raise ValueError("Not enough rows to hold out a test set")
    if time_col is not None:
        ordered = df.sort_values(time_col, kind="stable")
        return ordered.iloc[:-n_test], ordered.iloc[-n_test:]
    order = np.random.default_rng(seed).permutation(len(df))
    return df.iloc[order[n_test:]], df.iloc[order[:n_test]]


def _brier(probs: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((probs - y) ** 2))


def fit_logistic_pd(
    df: pd.DataFrame,
    features: list[str],
    target: str = "dpd_90_plus",
    test_df: pd.DataFrame | None = None,
) -> dict:
    """Transparent L2-regularized logistic PD baseline with standardized feature reason codes.

    The model is fit on ``df``. ``brier_score_in_sample`` is measured on ``df`` itself. When ``test_df``
    is given, the model (with the training standardization) is also scored on it:
    ``brier_score_holdout`` is the out-of-sample Brier score and ``brier_score_holdout_baseline`` is the
    Brier score of always predicting the training default rate, for comparison.
    """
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

    def predict(frame: pd.DataFrame) -> np.ndarray:
        Xf = (frame[features].to_numpy(dtype=float) - mean) / std
        Xf_b = np.column_stack([np.ones(len(Xf)), Xf])
        return 1.0 / (1.0 + np.exp(-np.clip(Xf_b @ w, -30, 30)))

    probs = predict(df)
    out = {
        "weights": {f: round(float(coef), 4) for f, coef in zip(features, w[1:], strict=True)},
        "n_train": len(df),
        "brier_score_in_sample": round(_brier(probs, y), 4),
        "mean_pd": round(float(probs.mean()), 4),
    }
    if test_df is not None:
        y_test = test_df[target].to_numpy(dtype=float)
        out["n_test"] = len(test_df)
        out["brier_score_holdout"] = round(_brier(predict(test_df), y_test), 4)
        out["brier_score_holdout_baseline"] = round(_brier(np.full(len(y_test), y.mean()), y_test), 4)
    return out
