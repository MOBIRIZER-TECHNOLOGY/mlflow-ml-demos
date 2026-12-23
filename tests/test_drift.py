from hpm import data, drift


def split():
    X_train, X_test, _, _ = data.split(data.load())
    return X_train, X_test


def test_no_drift_on_held_out_rows():
    X_train, X_test = split()
    report = drift.check(X_train, drift.simulate("none", X_test))
    assert report["action"] == "none"


def test_income_shift_is_flagged_on_that_feature_only():
    X_train, X_test = split()
    report = drift.check(X_train, drift.simulate("income_shift", X_test))
    flagged = [r["feature"] for r in report["features"] if r["drifted"]]
    assert flagged == ["median_income"]
    assert report["action"] == "investigate"   # one feature: alert, not retrain


def test_region_move_recommends_retraining():
    X_train, X_test = split()
    report = drift.check(X_train, drift.simulate("new_region", X_test))
    assert report["drifted_features"] > 2
    assert report["action"] == "retrain"
