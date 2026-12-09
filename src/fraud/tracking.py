"""MLflow helpers: local file store, git commit tag, fixed seed recorded on every run."""

from __future__ import annotations

import os
import subprocess
from contextlib import contextmanager

from .config import ROOT, SEED, mlflow_artifact_uri, mlflow_uri

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
EXPERIMENT = "fraud-detection"


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "src", "scripts"],
                                        cwd=ROOT, text=True).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


@contextmanager
def run(name: str, stage: str, params: dict | None = None):
    import mlflow

    mlflow.set_tracking_uri(mlflow_uri())
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=mlflow_artifact_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name) as r:
        mlflow.set_tags({"stage": stage, "git_commit": git_commit(), "seed": SEED})
        if params:
            mlflow.log_params(params)
        yield r


def log_metrics(metrics: dict, prefix: str = "") -> None:
    import math

    import mlflow

    clean = {f"{prefix}{k}": float(v) for k, v in metrics.items()
             if isinstance(v, (int, float)) and not math.isnan(float(v))}
    mlflow.log_metrics(clean)
