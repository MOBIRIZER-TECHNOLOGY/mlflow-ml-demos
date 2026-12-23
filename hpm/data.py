"""Load, check and split the California Housing data.

Source: 1990 U.S. Census, one row per block group (20,640 rows).
Pace & Barry (1997), distributed via StatLib and scikit-learn.
Census data is public domain; see data/README.md.
"""

import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split

from hpm import config

# scikit-learn names -> readable snake_case names used everywhere else.
RENAME = {
    "MedInc": "median_income",
    "HouseAge": "house_age",
    "AveRooms": "avg_rooms",
    "AveBedrms": "avg_bedrooms",
    "Population": "population",
    "AveOccup": "avg_occupancy",
    "Latitude": "latitude",
    "Longitude": "longitude",
    "MedHouseVal": "median_house_value",
}


def download(path=config.DATA_CSV):
    """Fetch the data once and save it as a CSV committed to the repo."""
    from sklearn.datasets import fetch_california_housing

    raw = fetch_california_housing(as_frame=True, data_home=path.parent / "raw")
    df = raw.frame.rename(columns=RENAME)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")  # same bytes on every OS
    return path


def validate(df):
    """Fail fast on bad data instead of training a bad model quietly."""
    expected = config.FEATURES + [config.TARGET]
    missing = set(expected) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if df[expected].isna().any().any():
        raise ValueError("data has missing values")
    if len(df) < 1000:
        raise ValueError(f"only {len(df)} rows; expected the full dataset")
    checks = {
        "median_income": (0, 20),
        "house_age": (0, 100),
        "latitude": (32, 42.5),
        "longitude": (-125, -114),
        "median_house_value": (0, 5.1),
    }
    for col, (lo, hi) in checks.items():
        if not df[col].between(lo, hi).all():
            raise ValueError(f"{col} outside [{lo}, {hi}]")
    return df[expected]


def load(path=config.DATA_CSV):
    if not path.exists():
        download(path)
    return validate(pd.read_csv(path))


def file_hash(path=config.DATA_CSV):
    """Short content hash, logged with every run for data lineage."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def split(df):
    """80/20 split with a fixed seed, so every run sees the same test rows."""
    X, y = df[config.FEATURES], df[config.TARGET]
    return train_test_split(X, y, test_size=config.TEST_SIZE, random_state=config.SEED)


if __name__ == "__main__":
    df = load()
    X_train, X_test, y_train, y_test = split(df)
    print(f"rows={len(df)} train={len(X_train)} test={len(X_test)} hash={file_hash()}")
    print(df.describe().round(2).T)
