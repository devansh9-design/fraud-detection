"""FastAPI scoring service.

POST /score       one transaction (30 validated inputs) -> probability, decision, top-5 SHAP reasons
GET  /health      liveness + whether the model is loaded
GET  /model-info  version, threshold, training date, validation metrics

The model is loaded once at startup (lifespan). Path: env FRAUD_MODEL_PATH,
default models/model.joblib.
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, create_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraud.config import RAW_FEATURES, V_COLS  # noqa: E402
from fraud.model import FraudModel  # noqa: E402

DEFAULT_MODEL = ROOT / "models" / "model.joblib"


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


Transaction = create_model(
    "Transaction",
    __base__=_Base,
    Time=(float, Field(..., ge=0, description="Seconds since the first transaction in the dataset")),
    **{v: (float, Field(..., ge=-100, le=100, description=f"PCA component {v}")) for v in V_COLS},
    Amount=(float, Field(..., ge=0, le=1_000_000, description="Transaction amount in EUR")),
)


class Reason(BaseModel):
    feature: str
    value: float
    shap: float = Field(description="Contribution to the log-odds of fraud (uncalibrated model)")
    direction: Literal["raises risk", "lowers risk"]


class ScoreResponse(BaseModel):
    fraud_probability: float
    decision: Literal["review", "approve"]
    flagged: bool
    threshold: float
    top_reasons: list[Reason]
    model_version: str


STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.environ.get("FRAUD_MODEL_PATH", DEFAULT_MODEL))
    model = FraudModel.load(path)
    model.explainer()  # build the SHAP explainer once, not per request
    STATE["model"] = model
    STATE["path"] = str(path)
    yield
    STATE.clear()


app = FastAPI(title="Fraud scoring API", version="1.0.0", lifespan=lifespan)


def get_model() -> FraudModel:
    model = STATE.get("model")
    if model is None:
        raise HTTPException(503, "model not loaded")
    return model


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "model" in STATE}


@app.get("/model-info")
def model_info() -> dict:
    m = get_model()
    md = m.metadata
    return {
        "model_version": md.get("model_version", "unknown"),
        "base_model": md.get("base_model"),
        "calibration": md.get("calibration"),
        "threshold": m.threshold,
        "review_cost_eur": md.get("review_cost_eur"),
        "training_date": md.get("training_date"),
        "validation_metrics": md.get("validation_metrics", {}),
        "inputs": RAW_FEATURES,
    }


@app.post("/score", response_model=ScoreResponse)
def score(tx: Transaction) -> ScoreResponse:  # type: ignore[valid-type]
    m = get_model()
    row = pd.DataFrame([tx.model_dump()])[RAW_FEATURES]
    p = float(m.predict_proba(row)[0])
    flagged = p >= m.threshold
    return ScoreResponse(
        fraud_probability=p,
        decision="review" if flagged else "approve",
        flagged=flagged,
        threshold=m.threshold,
        top_reasons=[Reason(**r) for r in m.top_reasons(row, k=5)[0]],
        model_version=m.metadata.get("model_version", "unknown"),
    )
