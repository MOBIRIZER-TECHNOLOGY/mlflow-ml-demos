import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import pytest

from mldemo import config


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Throwaway MLflow store and models/ folder, so tests never touch the real ones."""
    monkeypatch.setattr(config, "TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setattr(config, "ARTIFACT_ROOT", (tmp_path / "mlruns").as_uri())
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "CHAMPIONS", tmp_path / "models" / "champions.json")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    yield tmp_path
    mlflow.set_tracking_uri(None)
