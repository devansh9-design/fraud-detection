"""FastAPI scoring service.

POST /score       one transaction (30 validated inputs) -> probability, decision, top-5 SHAP reasons
GET  /health      liveness + whether the model is loaded
GET  /model-info  version, threshold, training date, validation metrics

The model is loaded once at startup (lifespan). Path: env FRAUD_MODEL_PATH,
default models/model.joblib.
"""

from __future__ import annotations

import csv
import io
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from api import history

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
    Time=(
        float,
        Field(..., ge=0, description="Seconds since the first transaction in the dataset"),
    ),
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
    history.initialize()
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


def parse_batch(content: bytes) -> pd.DataFrame:
    try:
        reader = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        if len(header) != len(RAW_FEATURES) or set(header) != set(RAW_FEATURES):
            raise HTTPException(
                422,
                "Use exactly Time, V1 through V28 and Amount. Download the sample for the layout.",
            )
        rows = []
        for number, values in enumerate(reader, start=2):
            if len(rows) >= 1000:
                raise HTTPException(413, "Upload up to 1,000 transactions.")
            if len(header) != len(values):
                raise HTTPException(422, f"Row {number} must contain 30 values.")
            try:
                rows.append(
                    Transaction.model_validate(dict(zip(header, values, strict=True))).model_dump()
                )
            except ValidationError as exc:
                error = exc.errors()[0]
                raise HTTPException(
                    422, f"Row {number}, {error['loc'][0]}: {error['msg']}"
                ) from None
    except (UnicodeDecodeError, csv.Error):
        raise HTTPException(422, "Use a valid UTF-8 CSV file.") from None
    if not rows:
        raise HTTPException(422, "Include at least one data row.")
    return pd.DataFrame(rows, columns=RAW_FEATURES)


def score_batch(frame: pd.DataFrame):
    model = get_model()
    scores = model.predict_proba(frame)
    explanations = model.top_reasons(frame, k=5)
    return {
        "threshold": model.threshold,
        "model_version": model.metadata.get("model_version", "unknown"),
        "rows": [
            {
                "row": i + 1,
                "amount": float(frame.iloc[i]["Amount"]),
                "probability": float(p),
                "decision": "review" if p >= model.threshold else "approve",
                "reasons": explanations[i],
            }
            for i, p in enumerate(scores)
        ],
    }


@app.post(
    "/batch",
    openapi_extra={
        "requestBody": {"required": True, "content": {"text/csv": {"schema": {"type": "string"}}}}
    },
)
async def batch(request: Request, response: Response, remember: bool = False):
    """Score 1–1,000 rows of UTF-8 CSV. Row numbers exclude the header."""
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "text/csv":
        raise HTTPException(415, "Send the file as text/csv.")
    content = bytearray()
    async for part in request.stream():
        if len(content) + len(part) > 1_000_000:
            raise HTTPException(413, "CSV exceeds 1 MB.")
        content.extend(part)
    frame = await run_in_threadpool(parse_batch, bytes(content))
    result = await run_in_threadpool(score_batch, frame)
    response.headers["Cache-Control"] = "no-store"
    if remember:
        await run_in_threadpool(history.save, request, response, result)
    return result


@app.get("/sample.csv")
def sample_csv():
    frame = pd.read_csv(ROOT / "app" / "demo_transactions.csv")[RAW_FEATURES]
    return Response(
        frame.to_csv(index=False),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="sample.csv"'},
    )


app.get("/history")(history.read)
app.delete("/history")(history.clear)
app.mount("/", StaticFiles(directory=ROOT / "api" / "static", html=True), name="dashboard")
