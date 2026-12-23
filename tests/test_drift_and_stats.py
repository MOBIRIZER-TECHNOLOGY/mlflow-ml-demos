import numpy as np
from sklearn.model_selection import train_test_split

from mldemo import config, datasets, drift, evaluation


def split():
    X, _, _ = datasets.housing()
    return train_test_split(X, test_size=config.TEST_SIZE, random_state=config.SEED)


def test_no_drift_on_held_out_rows():
    train, test = split()
    assert drift.check(train, test)["action"] == "none"


def test_income_shift_is_an_alert_and_region_move_a_retrain():
    train, test = split()
    shifted = test.assign(median_income=test["median_income"] * 1.3)
    assert drift.check(train, shifted) == {"drifted": {"median_income": 0.223}, "action": "investigate"}
    assert drift.check(train, test[test["latitude"] < 34.5])["action"] == "retrain"


def test_compare_classifiers_spots_a_real_gain_and_a_tie():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    good = np.where(rng.random(400) < 0.95, y, 1 - y)
    weak = np.where(rng.random(400) < 0.75, y, 1 - y)
    real = evaluation.compare_classifiers(y, good, weak, runs=300)
    assert real["mcnemar_p"] < 0.01 and real["f1_diff_ci_low"] > 0
    tie = evaluation.compare_classifiers(y, good, good, runs=300)
    assert tie["mcnemar_p"] == 1.0
