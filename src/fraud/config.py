"""Central configuration: paths, seed, split fractions, cost assumptions."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
RAW_CSV = DATA_RAW / "creditcard.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"  # small, committed JSON outputs of logged runs
MLRUNS_DIR = ROOT / "mlruns"

SEED = 42

# Chronological split by `Time` (fractions of rows, ordered by time).
TRAIN_FRAC = 0.60
VALID_FRAC = 0.20  # test = remaining 0.20, touched once in final_evaluation.py

# Cost assumptions (EUR). Missed fraud costs the transaction Amount.
REVIEW_COST = float(os.environ.get("FRAUD_REVIEW_COST", 5.0))
DAILY_REVIEW_CAPACITY = 100  # precision@k

EXPECTED_ROWS = 284_807
EXPECTED_FRAUD = 492

V_COLS = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time", *V_COLS, "Amount"]  # the 30 inputs the API validates
TARGET = "Class"


def mlflow_uri() -> str:
    """Local SQLite tracking store (MLflow 3 retired the plain-file backend)."""
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(MLRUNS_DIR / 'mlflow.db').as_posix()}"


def mlflow_artifact_uri() -> str:
    return (MLRUNS_DIR / "artifacts").as_uri()
