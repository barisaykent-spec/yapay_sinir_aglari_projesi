import numpy as np
import pandas as pd
import pytest

from ysa.metrics import bootstrap_ci, compute_metrics, mean_sd


def test_compute_metrics_by_hand():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.6, 0.2, 0.7, 0.4, 0.3, 0.1, 0.05])
    m = compute_metrics(y, p)
    # eşik 0.5: tp=2, fn=1, fp=1, tn=4
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 4)
    assert m["specificity"] == pytest.approx(4 / 5)
    assert m["sensitivity"] == pytest.approx(2 / 3)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 4 / 5) / 2)
    # AP = sum (R_n - R_{n-1}) P_n : sıralama 0.9(+),0.7(-),0.6(+),0.4,0.3,0.2(+)
    assert m["ap"] == pytest.approx((1 / 3) * 1 + (1 / 3) * (2 / 3) + (1 / 3) * (3 / 6))
    assert set(m) == {"ap", "roc_auc", "accuracy", "precision", "sensitivity", "specificity",
                      "f1", "balanced_accuracy", "tn", "fp", "fn", "tp"}


def test_threshold_is_inclusive_at_half():
    m = compute_metrics(np.array([1, 0]), np.array([0.5, 0.49]))
    assert m["tp"] == 1 and m["tn"] == 1


def test_bootstrap_both_classes():
    rng = np.random.default_rng(0)
    y = np.zeros(30, dtype=int)
    y[0] = 1
    p = rng.random(30)
    seen = []
    df = bootstrap_ci(y, p, n_boot=200, seed=5, _record=seen)
    assert set(df.columns) == {"metric", "estimate", "ci_low", "ci_high", "n_valid", "n_skipped"}
    assert (df.n_skipped > 0).all()
    assert (df.n_valid == 200).all()
    assert len(seen) == 200 and all(len(np.unique(s)) == 2 for s in seen)
    assert (df.ci_low <= df.ci_high).all()


def test_bootstrap_deterministic():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 100)
    p = rng.random(100)
    a = bootstrap_ci(y, p, n_boot=100, seed=3)
    b = bootstrap_ci(y, p, n_boot=100, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.metric) == ["roc_auc", "ap", "f1"]


def test_mean_sd_sample_sd():
    df = pd.DataFrame({"ap": [0.1, 0.2, 0.3], "f1": [1.0, 1.0, 1.0]})
    out = mean_sd(df, ["ap", "f1"])
    assert out.loc["ap", "mean"] == pytest.approx(0.2)
    assert out.loc["ap", "sd"] == pytest.approx(0.1)
    assert out.loc["f1", "sd"] == 0.0
