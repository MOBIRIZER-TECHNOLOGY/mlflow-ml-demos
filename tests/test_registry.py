from hpm import registry

BASE = {"rmse": 1.15, "r2": 0.0}


def test_gate_passes_good_model_without_champion():
    passed, reasons = registry.check_gate({"rmse": 0.46, "r2": 0.84}, BASE)
    assert passed
    assert any("no current champion" in r for r in reasons)


def test_gate_fails_low_r2():
    passed, _ = registry.check_gate({"rmse": 0.72, "r2": 0.61}, BASE)
    assert not passed


def test_gate_fails_regression_against_champion():
    # 0.48 is more than 2% worse than a 0.46 champion.
    passed, reasons = registry.check_gate({"rmse": 0.48, "r2": 0.82}, BASE, champion_rmse=0.46)
    assert not passed
    assert "False" in reasons[-1]


def test_gate_allows_small_noise_against_champion():
    passed, _ = registry.check_gate({"rmse": 0.465, "r2": 0.83}, BASE, champion_rmse=0.46)
    assert passed
