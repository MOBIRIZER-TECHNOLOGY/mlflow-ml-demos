from hpm import config, registry, train


def test_weak_model_is_not_registered(tmp_mlflow):
    out = train.run(only={"ridge"})
    assert out["chosen"] == "ridge"
    assert not out["passed"]                 # R2 about 0.61 < 0.75
    assert registry.current() is None        # nothing promoted


def test_good_model_becomes_champion_then_rollback(tmp_mlflow):
    first = train.run(only={"hist_gradient_boosting"})
    assert first["passed"] and first["version"] == "1"
    second = train.run(only={"hist_gradient_boosting"})  # same model: no regression
    assert second["passed"] and second["version"] == "2"
    assert str(registry.current(config.PREVIOUS).version) == "1"

    registry.rollback()
    assert str(registry.current().version) == "1"
    assert str(registry.current(config.PREVIOUS).version) == "2"
