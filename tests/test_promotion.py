"""Evals and promote-only-if-better."""

import json

from mldemo import config, reinforcement, tracking, unsupervised


def test_floors():
    good = {"test_recall": 0.97, "test_roc_auc": 0.99}
    assert tracking.check_floors("classification", good) == []
    assert tracking.check_floors("classification", {**good, "test_recall": 0.80})


def test_is_better_respects_direction_and_margin():
    champ = {"metrics": {"test_rmse": 0.50}}
    assert tracking.is_better("regression", {"test_rmse": 0.45}, champ)[0]      # lower is better
    assert not tracking.is_better("regression", {"test_rmse": 0.499}, champ)[0]  # gain too small
    assert not tracking.is_better("regression", {"test_rmse": 0.60}, champ)[0]
    assert tracking.is_better("regression", {"test_rmse": 9.9}, None)[0]        # first model


def test_promote_then_keep(sandbox):
    tracking.setup()
    first = unsupervised.train_clustering()
    assert first["promoted"] and not first["floors_failed"]
    assert first["metrics"]["k"] == 3
    saved = json.loads(config.CHAMPIONS.read_text())
    assert saved["clustering"]["algorithm"] == "kmeans_k3"

    second = unsupervised.train_clustering()     # same data, same seed: not better
    assert not second["promoted"] and "kept current champion" in second["message"]


def test_failed_eval_never_promotes(sandbox, monkeypatch):
    tracking.setup()
    monkeypatch.setitem(config.TASKS["reinforcement"], "floors", {"success_rate": 1.01})
    res = reinforcement.train_reinforcement()
    assert not res["promoted"] and res["message"].startswith("eval failed")
    assert not config.CHAMPIONS.exists()
