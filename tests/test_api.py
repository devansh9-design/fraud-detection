import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tiny_model_path, monkeypatch):
    monkeypatch.delenv("FRAUD_DATABASE_URL", raising=False)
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


def test_dashboard_and_sample(client):
    assert "Transaction review" in client.get("/").text
    assert client.get("/dashboard.js").status_code == 200
    sample = client.get("/sample.csv").text
    assert sample.splitlines()[0].split(",") == client.get("/model-info").json()["inputs"]
    assert "Class" not in sample


def send_csv(client, text, path="/batch"):
    return client.post(path, content=text, headers={"Content-Type": "text/csv"})


def test_batch_matches_single(client, one_tx):
    columns = list(reversed(one_tx))
    row = ",".join(str(one_tx[c]) for c in columns)
    response = send_csv(client, "\ufeff" + ",".join(columns) + "\n" + row + "\n" + row)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    single = client.post("/score", json=one_tx).json()
    result = response.json()
    assert result["threshold"] == single["threshold"]
    assert [r["row"] for r in result["rows"]] == [1, 2]
    for r in result["rows"]:
        assert r["probability"] == pytest.approx(single["fraud_probability"])
        assert r["decision"] == single["decision"]
        assert r["reasons"] == single["top_reasons"]


@pytest.mark.parametrize("bad", ["", "nan", "inf", "-1", "1000001", "invalid"])
def test_batch_rejects_invalid_amount(client, bad):
    header, first, *_ = client.get("/sample.csv").text.splitlines()
    invalid = first.rsplit(",", 1)[0] + "," + bad
    response = send_csv(client, "\n".join([header, first, invalid]))
    assert response.status_code == 422
    assert "Row 3, Amount" in response.json()["detail"]


def test_batch_limits_and_schema(client):
    header, row, *_ = client.get("/sample.csv").text.splitlines()
    assert client.post("/batch", json={}).status_code == 415
    assert send_csv(client, header).status_code == 422
    assert send_csv(client, b"\xff").status_code == 422
    assert send_csv(client, header + "\n1,2,3").status_code == 422
    assert send_csv(client, header.replace("V2,", "V1,") + "\n" + row).status_code == 422
    assert send_csv(client, header + ",Class\n" + row + ",0").status_code == 422
    assert send_csv(client, "a" * 1_000_001).status_code == 413
    assert send_csv(client, header + ("\n" + row) * 1001).status_code == 413


def test_history_disabled(client, monkeypatch):
    monkeypatch.delenv("FRAUD_DATABASE_URL", raising=False)
    assert client.get("/history").json() == {"enabled": False, "batches": []}
    csv = "\n".join(client.get("/sample.csv").text.splitlines()[:2])
    assert send_csv(client, csv, "/batch?remember=true").status_code == 409
    assert not client.cookies


def test_postgres_history(tiny_model_path, monkeypatch):
    import os

    from api.main import app

    database = os.getenv("FRAUD_TEST_DATABASE_URL")
    if not database:
        pytest.skip("Set FRAUD_TEST_DATABASE_URL to a disposable PostgreSQL database")
    monkeypatch.setenv("FRAUD_DATABASE_URL", database)
    monkeypatch.setenv("FRAUD_MODEL_PATH", str(tiny_model_path))
    with TestClient(app, base_url="https://testserver") as browser:
        csv = "\n".join(browser.get("/sample.csv").text.splitlines()[:3])
        scored = send_csv(browser, csv, "/batch?remember=true").json()
        saved = browser.cookies
    with TestClient(app, base_url="https://testserver") as browser:
        assert browser.get("/history").json()["batches"] == []
        browser.cookies.update(saved)
        batches = browser.get("/history").json()["batches"]
        assert len(batches) == 1
        assert batches[0]["probabilities"] == [r["probability"] for r in scored["rows"]]
        assert set(batches[0]) == {"probabilities", "threshold", "model_version", "created"}
        assert browser.delete("/history").status_code == 200
        browser.cookies.update(saved)
        assert browser.get("/history").json()["batches"] == []
