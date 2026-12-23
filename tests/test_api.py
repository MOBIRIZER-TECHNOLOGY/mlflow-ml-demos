"""API tests use a small model trained on the spot, so they do not depend
on MLflow or on a previous training run."""

import importlib
import json

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression

from hpm import config, data

GOOD = {"median_income": 8.3, "house_age": 41, "avg_rooms": 6.98, "avg_bedrooms": 1.02,
        "population": 322, "avg_occupancy": 2.56, "latitude": 37.88, "longitude": -122.23}


@pytest.fixture
def client(tmp_path, monkeypatch):
    df = data.load().sample(2000, random_state=0)
    model = LinearRegression().fit(df[config.FEATURES], df[config.TARGET])
    joblib.dump(model, tmp_path / "model.joblib")
    (tmp_path / "metadata.json").write_text(json.dumps({"version": "7", "algorithm": "test"}))
    monkeypatch.setenv("HPM_MODEL_DIR", str(tmp_path))
    from hpm import api
    importlib.reload(api)  # pick up the env var
    with TestClient(api.app) as c:  # "with" runs the lifespan, which loads the model
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": "7",
                                            "algorithm": "test"}


def test_predict_returns_one_price_per_house(client):
    r = client.post("/predict", json={"houses": [GOOD, {**GOOD, "median_income": 2.0}]})
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "7"
    rich, poor = (p["price_usd"] for p in body["predictions"])
    assert 0 < poor < rich <= 500_000  # higher income -> higher price, within the cap


@pytest.mark.parametrize("bad", [
    {**GOOD, "latitude": 340},         # out of range
    {**GOOD, "median_income": -1},     # negative
    {k: v for k, v in GOOD.items() if k != "house_age"},  # missing field
    {**GOOD, "zip_code": "94704"},     # unknown field
])
def test_bad_input_is_rejected(client, bad):
    assert client.post("/predict", json={"houses": [bad]}).status_code == 422


def test_empty_and_oversized_batches_are_rejected(client):
    assert client.post("/predict", json={"houses": []}).status_code == 422
    assert client.post("/predict", json={"houses": [GOOD] * 1001}).status_code == 422


def test_no_model_gives_503(tmp_path, monkeypatch):
    monkeypatch.setenv("HPM_MODEL_DIR", str(tmp_path / "empty"))
    from hpm import api
    importlib.reload(api)
    with TestClient(api.app) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json={"houses": [GOOD]}).status_code == 503
