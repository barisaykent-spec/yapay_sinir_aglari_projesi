import numpy as np
import pandas as pd
import pytest

from ysa.data import (
    CAT_COLS, NUM_COLS, download_data, holdout_split, load_raw, prepare, save_split,
)


@pytest.fixture(scope="module")
def raw():
    return load_raw(download_data())


@pytest.fixture(scope="module")
def prepared(raw):
    return prepare(raw)


def test_raw_shape(raw):
    assert raw.shape == (4119, 21)


def test_prepare_drops_duration_and_maps_target(prepared):
    X, y, rep = prepared
    assert "duration" not in X.columns and "y" not in X.columns
    assert set(np.unique(y)) == {0, 1}
    assert rep["n_raw"] == 4119
    assert rep["n_duplicates_removed"] == 19
    assert rep["n_final"] == len(X) == len(y) == 4100


def test_prepare_pdays_and_unknown(prepared, raw):
    X, _, _ = prepared
    assert X["pdays_never"].sum() == X["pdays"].isna().sum() > 0
    assert X["pdays"].dropna().max() < 999
    assert "unknown" in set(X["default"])
    assert X[CAT_COLS].isna().sum().sum() == 0


def test_prepare_keeps_original_index(prepared, raw):
    X, y, _ = prepared
    assert X.index.isin(raw.index).all()
    assert (y.index == X.index).all()


def test_columns_partition(prepared):
    X, _, _ = prepared
    assert sorted(NUM_COLS + CAT_COLS) == sorted(X.columns)
    assert len(CAT_COLS) == 10


def test_holdout_split(prepared):
    X, y, _ = prepared
    dev, test = holdout_split(X, y, seed=31085)
    assert len(set(dev) & set(test)) == 0
    assert len(dev) + len(test) == len(X)
    assert abs(len(test) - 0.2 * len(X)) <= 1
    assert abs(y.loc[dev].mean() - y.loc[test].mean()) < 0.005
    dev2, test2 = holdout_split(X, y, seed=31085)
    assert (dev == dev2).all() and (test == test2).all()


def test_save_split(prepared, tmp_path):
    X, y, _ = prepared
    dev, test = holdout_split(X, y, seed=31085)
    p = tmp_path / "dataset_split.csv"
    save_split(dev, test, y, p)
    df = pd.read_csv(p)
    assert list(df.columns) == ["orig_index", "partition", "y"]
    assert (df.partition == "test").sum() == len(test)
    summ = pd.read_csv(tmp_path / "dataset_split_summary.csv")
    assert set(summ.partition) == {"development", "test", "all"}
