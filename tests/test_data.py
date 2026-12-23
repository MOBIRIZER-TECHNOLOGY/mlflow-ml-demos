"""Validation tests: the data is what we expect, and cleaning does its job."""

import numpy as np
import pandas as pd
import pytest

from mldemo import datasets as ds

COLS = [*ds.HOUSING_FEATURES, ds.HOUSING_TARGET]


def test_housing_loads_clean():
    X, y, report = ds.housing()
    assert len(X) == 20640 and list(X.columns) == ds.HOUSING_FEATURES
    assert report["duplicates_dropped"] == 0 and report["out_of_range_dropped"] == 0
    assert y.between(0, 5.1).all()


def test_tumour_positive_class_is_malignant():
    X, y = ds.tumours()
    assert X.shape == (569, 30)
    assert y.sum() == 212          # 212 malignant, 357 benign


def dirty():
    X, y, _ = ds.housing()
    df = pd.concat([X, y], axis=1).head(200).copy()
    df = pd.concat([df, df.head(5)])                  # 5 duplicate rows
    df.loc[df.index[10], "latitude"] = 99             # impossible value
    df["house_age"] = df["house_age"].astype(object)
    df.loc[df.index[20], "house_age"] = "unknown"     # text in a number column
    df.loc[df.index[30], "avg_rooms"] = np.nan        # missing feature
    return df


def test_cleaning_report():
    clean, report = ds.clean(dirty(), ds.HOUSING_RULES, COLS)
    assert report["duplicates_dropped"] == 5
    assert report["out_of_range_dropped"] == 1
    assert report["missing_values"] == 2              # the text and the NaN
    assert clean["house_age"].dtype.kind == "f"
    assert clean["avg_rooms"].isna().sum() == 1       # kept: the model imputes it


def test_cleaning_rejects_missing_column():
    with pytest.raises(ValueError, match="missing columns"):
        ds.clean(dirty().drop(columns="latitude"), ds.HOUSING_RULES, COLS)


def test_cleaning_refuses_to_drop_too_much():
    df = dirty()
    df["latitude"] = 99
    with pytest.raises(ValueError, match="over 10%"):
        ds.clean(df, ds.HOUSING_RULES, COLS)
