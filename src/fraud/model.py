"""The deployable model: raw 30 inputs -> features -> LightGBM -> calibrator -> decision.

One object holds everything the API and the Streamlit app need, so they cannot drift
apart from training: the feature code, the booster, the probability calibrator, the
cost-based threshold and the metadata shown by /model-info.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import RAW_FEATURES
from .features import MODEL_FEATURES, build_features


@dataclass
class FraudModel:
    estimator: object  # fitted LGBMClassifier (or any sklearn classifier on MODEL_FEATURES)
    calibrator: object | None = None  # fitted IsotonicRegression / LogisticRegression (Platt)
    threshold: float = 0.5
    metadata: dict = field(default_factory=dict)
    _explainer: object = field(default=None, repr=False, compare=False)

    # ---- scoring -------------------------------------------------------------------
    def raw_score(self, raw: pd.DataFrame) -> np.ndarray:
        X = build_features(raw)
        return self.estimator.predict_proba(X)[:, 1]

    def predict_proba(self, raw: pd.DataFrame) -> np.ndarray:
        s = self.raw_score(raw)
        return calibrate(self.calibrator, s)

    def decide(self, raw: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(raw) >= self.threshold

    # ---- explanations ----------------------------------------------------------------
    def explainer(self):
        if self._explainer is None:
            import shap

            self._explainer = shap.TreeExplainer(self.estimator)
        return self._explainer

    def shap_values(self, raw: pd.DataFrame) -> tuple[np.ndarray, float, pd.DataFrame]:
        """SHAP values in log-odds space of the uncalibrated model.
        Returns (values [n, n_features], base_value, feature frame)."""
        X = build_features(raw)
        exp = self.explainer()
        sv = exp.shap_values(X)
        if isinstance(sv, list):  # older shap: one array per class
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[..., 1]
        base = exp.expected_value
        base = float(np.ravel(base)[-1])
        return sv, base, X

    def top_reasons(self, raw: pd.DataFrame, k: int = 5) -> list[list[dict]]:
        sv, _, X = self.shap_values(raw)
        out = []
        for i in range(len(X)):
            order = np.argsort(-np.abs(sv[i]))[:k]
            out.append([
                {
                    "feature": MODEL_FEATURES[j],
                    "value": float(X.iloc[i, j]),
                    "shap": float(sv[i, j]),
                    "direction": "raises risk" if sv[i, j] > 0 else "lowers risk",
                }
                for j in order
            ])
        return out

    # ---- persistence -------------------------------------------------------------------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        explainer, self._explainer = self._explainer, None
        try:
            joblib.dump(self, path, compress=3)
        finally:
            self._explainer = explainer

    @staticmethod
    def load(path: Path) -> FraudModel:
        obj = joblib.load(path)
        if not isinstance(obj, FraudModel):
            raise TypeError(f"{path} does not contain a FraudModel")
        return obj

    @staticmethod
    def input_columns() -> list[str]:
        return list(RAW_FEATURES)


def calibrate(calibrator, scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if calibrator is None:
        return scores
    if hasattr(calibrator, "predict_proba"):  # Platt: logistic regression on the logit
        return calibrator.predict_proba(_logit(scores).reshape(-1, 1))[:, 1]
    return np.clip(calibrator.predict(scores), 0.0, 1.0)


def fit_calibrator(scores, y, method: str = "isotonic"):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    scores, y = np.asarray(scores, dtype=float), np.asarray(y)
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(scores, y)
    if method == "platt":
        return LogisticRegression(C=1e6).fit(_logit(scores).reshape(-1, 1), y)
    raise ValueError(method)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))
