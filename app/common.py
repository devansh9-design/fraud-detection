"""Shared loaders for the Streamlit pages."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraud.model import FraudModel  # noqa: E402

MODEL_PATH = ROOT / "models" / "model.joblib"
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "reports" / "figures"


@st.cache_resource
def load_model() -> FraudModel:
    m = FraudModel.load(MODEL_PATH)
    m.explainer()
    return m


@st.cache_data
def load_demo() -> pd.DataFrame:
    return pd.read_csv(ROOT / "app" / "demo_transactions.csv")


@st.cache_data
def load_json(name: str) -> dict:
    p = ARTIFACTS / name
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data
def load_test_scores() -> pd.DataFrame | None:
    p = ARTIFACTS / "test_scores.parquet"
    return pd.read_parquet(p) if p.exists() else None
