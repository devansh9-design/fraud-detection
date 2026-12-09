from pathlib import Path

import numpy as np
import pytest

from fraud.config import RAW_FEATURES
from fraud.model import FraudModel

ROOT = Path(__file__).resolve().parents[1]
REAL_MODEL = ROOT / "models" / "model.joblib"


def test_fixture_model_roundtrip(tiny_model, tiny_model_path, raw_df):
    loaded = FraudModel.load(tiny_model_path)
    a = tiny_model.predict_proba(raw_df.head(50))
    b = loaded.predict_proba(raw_df.head(50))
    assert np.allclose(a, b)


def test_shap_reasons_sum_to_logit(tiny_model, raw_df):
    sv, base, _ = tiny_model.shap_values(raw_df.head(3))
    raw = tiny_model.raw_score(raw_df.head(3))
    assert np.allclose(base + sv.sum(1), np.log(raw / (1 - raw)), atol=1e-4)


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="no committed model artifact")
def test_committed_model_loads_and_scores_one_row(raw_df):
    m = FraudModel.load(REAL_MODEL)
    row = raw_df[RAW_FEATURES].head(1)
    p = m.predict_proba(row)
    assert p.shape == (1,) and 0 <= p[0] <= 1
    assert 0 < m.threshold < 1
    assert len(m.top_reasons(row)[0]) == 5
    assert REAL_MODEL.stat().st_size < 10e6
