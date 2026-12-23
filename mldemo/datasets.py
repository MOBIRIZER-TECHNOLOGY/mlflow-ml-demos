"""The three small datasets, plus the basic cleaning every demo runs first.

- California Housing (regression): 20,640 rows, 1990 U.S. Census, public domain.
  Committed as data/california_housing.csv.
- Breast Cancer Wisconsin (classification): 569 rows, ships inside scikit-learn.
  UCI, CC BY 4.0.
- Wine (clustering): 178 rows, ships inside scikit-learn. UCI, CC BY 4.0.
"""

import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine

from mldemo import config

HOUSING_FEATURES = ["median_income", "house_age", "avg_rooms", "avg_bedrooms",
                    "population", "avg_occupancy", "latitude", "longitude"]
HOUSING_TARGET = "median_house_value"      # $100,000s, capped at 5.0

# Rules a row must meet. They come from domain knowledge, not from the
# data itself, so applying them before the split cannot leak test data.
HOUSING_RULES = {
    "median_income": (0, 20), "house_age": (0, 100), "avg_rooms": (0, 200),
    "avg_bedrooms": (0, 50), "population": (1, 50_000), "avg_occupancy": (0, 2_000),
    "latitude": (32, 42.5), "longitude": (-125, -114), "median_house_value": (0, 5.1),
}


def clean(df, rules, required):
    """Basic cleaning with a report, so nothing is dropped silently.

    1. Missing columns -> error (the pipeline cannot guess them).
    2. Text in number columns -> NaN.
    3. Exact duplicate rows -> dropped.
    4. Rows with a missing target or a value outside its rule -> dropped.
    Missing *feature* values are kept: the model pipeline fills them with
    the training median (SimpleImputer), fitted on training rows only.
    """
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    df = df[required].apply(pd.to_numeric, errors="coerce")
    report = {"rows_in": len(df), "missing_values": int(df.isna().sum().sum())}

    df = df.drop_duplicates()
    report["duplicates_dropped"] = report["rows_in"] - len(df)

    ok = pd.Series(True, index=df.index)
    for col, (lo, hi) in rules.items():
        ok &= df[col].between(lo, hi) | (df[col].isna() & (col != required[-1]))
    report["out_of_range_dropped"] = int((~ok).sum())
    df = df[ok]
    report["rows_out"] = len(df)
    if len(df) < 0.9 * report["rows_in"]:
        raise ValueError(f"cleaning dropped over 10% of rows: {report}")
    return df, report


def housing():
    raw = pd.read_csv(config.DATA_DIR / "california_housing.csv")
    df, report = clean(raw, HOUSING_RULES, [*HOUSING_FEATURES, HOUSING_TARGET])
    return df[HOUSING_FEATURES], df[HOUSING_TARGET], report


def tumours():
    """Target 1 = malignant. scikit-learn codes malignant as 0, so flip it:
    the positive class should be the one we must not miss."""
    d = load_breast_cancer(as_frame=True)
    return d.data, (1 - d.target).rename("malignant")


def wine():
    d = load_wine(as_frame=True)
    return d.data, d.target  # labels are hidden from training, used only to check clusters
