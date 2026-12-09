"""Feature engineering. Stateless row-wise transforms, so nothing is fitted on any split
and the same code runs in training, the API and the Streamlit app.

Features
- V1..V28: the PCA components as published.
- log_amount = log1p(Amount): amounts are heavily right-skewed (EDA section 3).
- hour = floor(Time / 3600) % 24, plus hour_sin / hour_cos so a linear model sees hour 23
  next to hour 0. Night hours have far higher fraud rates (EDA section 2).
- time_index (rank of Time) is computed for ordering and time-series CV only. It is NOT
  a model feature: at test time it lies outside the training range, so a model could only
  extrapolate a trend from it, which is how drift sneaks into a score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RAW_FEATURES, V_COLS

ENGINEERED = ["log_amount", "hour", "hour_sin", "hour_cos"]
MODEL_FEATURES = [*V_COLS, *ENGINEERED]


def hour_of_day(time_seconds) -> np.ndarray:
    return (np.floor(np.asarray(time_seconds, dtype=float) / 3600) % 24).astype(int)


def log_amount(amount) -> np.ndarray:
    a = np.asarray(amount, dtype=float)
    if (a < 0).any():
        raise ValueError("Amount must be non-negative")
    return np.log1p(a)


def time_index(df: pd.DataFrame) -> pd.Series:
    """Ordinal position in time (0 = earliest). Used for ordering / CV folds only."""
    return df["Time"].rank(method="first").astype(int) - 1


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Map the 30 raw inputs (Time, V1..V28, Amount) to the model's feature frame."""
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise KeyError(f"missing raw columns: {missing}")
    out = df[V_COLS].astype(float).copy()
    out["log_amount"] = log_amount(df["Amount"])
    hour = hour_of_day(df["Time"])
    out["hour"] = hour
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return out[MODEL_FEATURES]
