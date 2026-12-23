"""Paths, names and limits shared by every demo."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"          # current champions, committed to git
CHAMPIONS = MODELS_DIR / "champions.json"
REPORTS_DIR = ROOT / "reports"

# MLflow: local SQLite store (the model registry needs a database).
# Free, no server, no account.
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
ARTIFACT_ROOT = (ROOT / "mlruns").as_uri()
EXPERIMENT = "ml-demos"

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# One entry per demo: the metric that decides promotion, its direction,
# the smallest gain worth a new version, and the eval floors that fail CI.
TASKS = {
    "regression": {
        "registered_model": "house-price-regressor",
        "metric": "test_rmse", "higher_is_better": False, "min_gain": 0.005,
        "floors": {"test_r2": 0.55},             # linear regression alone reaches ~0.58
    },
    "classification": {
        "registered_model": "tumour-classifier",
        "metric": "test_f1", "higher_is_better": True, "min_gain": 0.005,
        "floors": {"test_recall": 0.92, "test_roc_auc": 0.97},  # margin: one more missed cancer must not fail CI by chance
    },
    "clustering": {
        "registered_model": "wine-clusterer",
        "metric": "silhouette", "higher_is_better": True, "min_gain": 0.005,
        "floors": {"silhouette": 0.25, "stability_ari": 0.9},
    },
    "reinforcement": {
        "registered_model": "gridworld-agent",
        "metric": "avg_reward", "higher_is_better": True, "min_gain": 0.1,
        "floors": {"success_rate": 0.85},
    },
}
