import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tiny_model_path, monkeypatch):
    monkeypatch.setenv("FRAUD_MODEL_PATH", str(tiny_model_path))
    from api.main import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["model_version"] == "test-fixture"
    assert info["threshold"] == 0.3
    assert len(info["inputs"]) == 30
    assert "pr_auc" in info["validation_metrics"]


def test_score_returns_probability_decision_and_five_reasons(client, one_tx):
    r = client.post("/score", json=one_tx)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert body["decision"] in {"review", "approve"}
    assert body["flagged"] == (body["fraud_probability"] >= body["threshold"])
    assert len(body["top_reasons"]) == 5
    assert {"feature", "value", "shap", "direction"} <= set(body["top_reasons"][0])


def test_strong_fraud_pattern_scores_higher(client, one_tx):
    normal = client.post("/score", json=one_tx).json()["fraud_probability"]
    fraudy = {**one_tx, "V14": one_tx["V14"] - 6, "V4": one_tx["V4"] + 3}
    assert client.post("/score", json=fraudy).json()["fraud_probability"] > normal


@pytest.mark.parametrize("mutate", [
    lambda d: d.pop("V17"),                    # missing input
    lambda d: d.update(Amount=-5),             # negative amount
    lambda d: d.update(Time=-1),               # negative time
    lambda d: d.update(V3="abc"),              # wrong type
    lambda d: d.update(unexpected=1.0),        # unknown field
    lambda d: d.update(V1=1e9),                # out of range
])
def test_score_validation_errors(client, one_tx, mutate):
    mutate(one_tx)
    assert client.post("/score", json=one_tx).status_code == 422
