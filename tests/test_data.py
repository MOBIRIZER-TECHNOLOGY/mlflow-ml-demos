import pytest

from hpm import config, data


def test_load_has_expected_shape():
    df = data.load()
    assert len(df) == 20640
    assert list(df.columns) == config.FEATURES + [config.TARGET]


def test_split_is_reproducible_and_disjoint():
    df = data.load()
    a = data.split(df)
    b = data.split(df)
    assert a[1].index.equals(b[1].index)          # same test rows every time
    assert not set(a[0].index) & set(a[1].index)  # no row in both train and test
    assert len(a[1]) == pytest.approx(0.2 * len(df), abs=1)


def test_validate_rejects_missing_values():
    df = data.load().head(2000).copy()
    df.loc[df.index[0], "median_income"] = None
    with pytest.raises(ValueError, match="missing values"):
        data.validate(df)


def test_validate_rejects_out_of_range():
    df = data.load().head(2000).copy()
    df.loc[df.index[0], "latitude"] = 99
    with pytest.raises(ValueError, match="latitude"):
        data.validate(df)
