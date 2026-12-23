import os

import mlflow
import pytest

from hpm import config

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


@pytest.fixture
def tmp_mlflow(tmp_path, monkeypatch):
    """A throwaway MLflow store, so tests never touch the real registry."""
    monkeypatch.setattr(config, "TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setattr(config, "ARTIFACT_ROOT", (tmp_path / "mlruns").as_uri())
    mlflow.set_tracking_uri(config.TRACKING_URI)
    yield tmp_path
    mlflow.set_tracking_uri(None)
