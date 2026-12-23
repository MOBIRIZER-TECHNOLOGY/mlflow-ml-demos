"""API tests run against the committed champions in models/."""

import json

import pytest
from fastapi.testclient import TestClient

from mldemo.api import app

HOUSE = {"median_income": 8.3, "house_age": 41, "avg_rooms": 6.98, "avg_bedrooms": 1.02,
         "population": 322, "avg_occupancy": 2.56, "latitude": 37.88, "longitude": -122.23}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:      # "with" runs start-up, which loads the models
        yield c


def test_health_lists_all_four(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and len(body["models"]) == 4


def test_page_and_models(client):
    assert "Machine learning demos" in client.get("/").text
    assert set(client.get("/models").json()) == {"regression", "classification",
                                                 "clustering", "reinforcement"}


def test_house_requests_are_logged(client, tmp_path, monkeypatch):
    from mldemo import api
    monkeypatch.setattr(api, "LOG_DIR", tmp_path)
    client.post("/predict/house", json=HOUSE)
    line = json.loads((tmp_path / "requests.jsonl").read_text().splitlines()[0])
    assert line["features"]["median_income"] == 8.3 and line["prediction"] > 0


def test_request_log_rotates(client, tmp_path, monkeypatch):
    from mldemo import api
    monkeypatch.setattr(api, "LOG_DIR", tmp_path)
    monkeypatch.setattr(api, "LOG_MAX_BYTES", 300)        # tiny limit to force a rotation
    for _ in range(4):
        client.post("/predict/house", json=HOUSE)
    assert (tmp_path / "requests.jsonl.1").exists()
    assert (tmp_path / "requests.jsonl").stat().st_size <= 300 + 400


def test_house_price(client):
    rich = client.post("/predict/house", json=HOUSE).json()["price_usd"]
    poor = client.post("/predict/house", json={**HOUSE, "median_income": 2}).json()["price_usd"]
    assert 0 < poor < rich <= 500_000


@pytest.mark.parametrize("bad", [{**HOUSE, "latitude": 340}, {**HOUSE, "zip": 1},
                                 {k: v for k, v in HOUSE.items() if k != "house_age"}])
def test_bad_house_rejected(client, bad):
    assert client.post("/predict/house", json=bad).status_code == 422


def test_tumour_and_wine_on_real_rows(client):
    for task, path, key in [("tumour", "/predict/tumour", "prediction"),
                            ("wine", "/predict/wine", "cluster")]:
        ex = client.get(f"/examples/{task}?seed=3").json()
        r = client.post(path, json={"features": ex["features"]})
        assert r.status_code == 200 and key in r.json()
    assert client.post("/predict/tumour", json={"features": {"mean radius": 1}}).status_code == 422


def test_rl_episode_without_slips_reaches_goal(client):
    r = client.post("/rl/episode", json={"seed": 1, "slippery": False}).json()
    assert r["reached_goal"] and r["path"][-1] == [4, 4]
