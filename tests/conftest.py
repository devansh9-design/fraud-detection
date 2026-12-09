"""Small synthetic fixtures: CI never downloads the real dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud.config import RAW_FEATURES, V_COLS


def make_raw(n: int = 3000, fraud_rate: float = 0.05, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=V_COLS)
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_800, n)).round())
    y = (rng.uniform(size=n) < fraud_rate).astype(int)
    df.loc[y == 1, "V14"] -= 4  # learnable signal
    df.loc[y == 1, "V4"] += 2
    df["Amount"] = rng.lognormal(3, 1.2, n).round(2)
    df["Class"] = y
    return df


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return make_raw()


@pytest.fixture(scope="session")
def tiny_model(raw_df):
    from lightgbm import LGBMClassifier

    from fraud.features import build_features
    from fraud.model import FraudModel, fit_calibrator

    X, y = build_features(raw_df), raw_df["Class"].to_numpy()
    est = LGBMClassifier(n_estimators=20, num_leaves=7, random_state=0, verbose=-1).fit(X, y)
    cal = fit_calibrator(est.predict_proba(X)[:, 1], y, "isotonic")
    return FraudModel(est, cal, threshold=0.3, metadata={
        "model_version": "test-fixture", "base_model": "lightgbm", "calibration": "isotonic",
        "review_cost_eur": 5.0, "training_date": "2026-01-01",
        "validation_metrics": {"pr_auc": 0.9},
    })


@pytest.fixture(scope="session")
def tiny_model_path(tiny_model, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    tiny_model.save(path)
    return path


@pytest.fixture
def one_tx(raw_df) -> dict:
    return {k: float(raw_df.iloc[0][k]) for k in RAW_FEATURES}
