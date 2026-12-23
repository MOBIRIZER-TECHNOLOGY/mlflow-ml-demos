import numpy as np

from mldemo import drift, evaluation


def test_no_drift_on_held_out_rows():
    ref, test = drift.reference()
    assert drift.check(ref, test)["action"] == "none"


def test_income_shift_is_an_alert_and_region_move_a_retrain(tmp_path):
    ref, test = drift.reference()
    alert = drift.check(ref, drift.shifted(test, "income_up"), tmp_path / "r.html")
    assert list(alert["drifted"]) == ["median_income"] and alert["action"] == "investigate"
    assert (tmp_path / "r.html").stat().st_size > 10_000          # the HTML report page
    assert drift.check(ref, drift.shifted(test, "move_south"))["action"] == "retrain"


def test_small_batches_get_no_verdict():
    ref, test = drift.reference()
    out = drift.check(ref, test.head(100))
    assert out["action"].startswith("wait")      # noise alone flags columns at this size


def test_compare_classifiers_spots_a_real_gain_and_a_tie():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    good = np.where(rng.random(400) < 0.95, y, 1 - y)
    weak = np.where(rng.random(400) < 0.75, y, 1 - y)
    real = evaluation.compare_classifiers(y, good, weak, runs=300)
    assert real["mcnemar_p"] < 0.01 and real["f1_diff_ci_low"] > 0
    tie = evaluation.compare_classifiers(y, good, good, runs=300)
    assert tie["mcnemar_p"] == 1.0
