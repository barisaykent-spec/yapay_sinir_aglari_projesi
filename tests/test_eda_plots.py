import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from tests_helpers import toy_frame
from ysa import eda, plots
from ysa.data import CAT_COLS, NUM_COLS


@pytest.fixture
def xy():
    X, y = toy_frame(300, seed=1)
    return X, pd.Series(y, index=X.index)


def test_numeric_summary_columns(xy):
    X, _ = xy
    s = eda.numeric_summary(X)
    assert list(s.columns) == ["n", "mean", "median", "sd", "q1", "q3", "iqr", "min", "max"]
    assert set(s.index) == set(NUM_COLS)
    a = X["age"]
    assert s.loc["age", "iqr"] == pytest.approx(a.quantile(.75) - a.quantile(.25))
    assert s.loc["pdays", "n"] == X["pdays"].notna().sum()


def test_class_table(xy):
    _, y = xy
    t = eda.class_table(y)
    assert t["n"].sum() == len(y)
    assert t["pct"].sum() == pytest.approx(100)


def test_special_codes(xy):
    X, _ = xy
    t = eda.special_codes_table(X)
    assert t.loc[t.column == "default", "n_unknown"].item() == (X["default"] == "unknown").sum()
    assert t.loc[t.column == "pdays", "n_999"].item() == X["pdays_never"].sum()


def test_iqr_outliers(xy):
    X, _ = xy
    X = X.copy()
    X.loc[X.index[0], "age"] = 1e6
    t = eda.iqr_outliers(X)
    assert t.loc["age", "n_outliers"] >= 1


def test_class_compare_and_dictionary(xy):
    X, y = xy
    c = eda.numeric_by_class(X, y)
    assert set(c.columns) >= {"mean_y0", "mean_y1", "median_y0", "median_y1"}
    r = eda.categorical_positive_rate(X, y, "job")
    assert r["n"].sum() == len(X)
    d = eda.data_dictionary()
    assert set(d.column) == set(NUM_COLS + CAT_COLS) - {"pdays_never"} | {"duration", "y"}


def test_plots_write_files(xy, tmp_path):
    X, y = xy
    plots.class_distribution(y, tmp_path / "a.png")
    plots.numeric_hist_box(X, ["age", "campaign"], tmp_path / "b.png")
    plots.categorical_bars(X, ["job", "default"], tmp_path / "c.png")
    plots.correlation_matrix(X, tmp_path / "d.png")
    h = pd.DataFrame({"epoch": [1, 2, 3], "train_loss": [.7, .6, .5],
                      "monitor_loss": [.7, .65, .66], "lr": [1e-3, 1e-3, 5e-4]})
    plots.history_curves({"x": h}, tmp_path / "e.png", best_epochs={"x": 2})
    plots.confusion_matrices({"MLP": (5, 1, 2, 3), "LogReg": (4, 2, 1, 4)}, tmp_path / "f.png")
    yy = np.array([0, 1, 0, 1, 1, 0])
    plots.roc_pr_curves(yy, {"MLP": np.linspace(0, 1, 6), "LogReg": np.r_[.1, .9, .2, .8, .4, .3]},
                        tmp_path / "g.png")
    plots.architecture_diagram(57, (32,), 1891, tmp_path / "h.png")
    plots.nested_cv_flow(tmp_path / "i.png")
    inner = pd.DataFrame({"outer_fold": [1, 1, 2, 2], "candidate": ["M1", "M2"] * 2,
                          "ap": [.4, .45, .42, .41]})
    outer = pd.DataFrame({"outer_fold": [1, 2] * 2, "method": ["manual"] * 2 + ["random"] * 2,
                          "ap": [.4, .42, .43, .41]})
    plots.search_comparison(inner, inner.assign(candidate=["R1", "R2"] * 2), outer, tmp_path / "j.png")
    for f in "abcdefghij":
        assert (tmp_path / f"{f}.png").stat().st_size > 1000
