"""One place for paths, names and thresholds, so every step agrees."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "california_housing.csv"
MODEL_DIR = ROOT / "model"          # exported champion, used by the API
REPORTS_DIR = ROOT / "reports"      # plots and drift reports

# MLflow: a local SQLite store. The model registry needs a database,
# and this keeps the demo free: no server, no account, no API key.
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
ARTIFACT_ROOT = (ROOT / "mlruns").as_uri()
EXPERIMENT = "house-price"
REGISTERED_MODEL = "house-price"
CHAMPION = "champion"   # alias the API serves (stages are deprecated)
PREVIOUS = "previous"   # alias kept for one-step rollback

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

FEATURES = [
    "median_income",   # block median income, in $10,000s
    "house_age",       # median house age, years
    "avg_rooms",       # rooms per household
    "avg_bedrooms",    # bedrooms per household
    "population",      # people in the block group
    "avg_occupancy",   # people per household
    "latitude",
    "longitude",
]
TARGET = "median_house_value"  # in $100,000s, capped at 5.0 in the source

# Quality gate: a model is registered only if it clears all of these.
MIN_TEST_R2 = 0.75            # absolute floor on held-out rows
MIN_GAIN_OVER_BASELINE = 0.30  # RMSE must be at least 30% below the mean-price baseline
MAX_RMSE_REGRESSION = 0.02     # may not be >2% worse than the current champion

# Drift: flag a feature when the KS test is both significant and large.
DRIFT_P_VALUE = 0.01
DRIFT_MIN_STATISTIC = 0.10
DRIFT_MAX_FEATURES = 2         # more drifted features than this -> retrain advice
