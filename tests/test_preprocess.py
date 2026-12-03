import numpy as np
import pandas as pd
import pytest

from ysa.data import CAT_COLS, NUM_COLS
from ysa.preprocess import PercentileClipper, build_preprocessor


def _frame(n, rng, extreme=False, new_cat=False):
    d = {c: rng.normal(10, 2, n) for c in NUM_COLS}
    d["pdays"] = np.where(rng.random(n) < 0.9, np.nan, rng.integers(0, 20, n))
    d["pdays_never"] = np.isnan(d["pdays"]).astype(int)
    for c in CAT_COLS:
        d[c] = rng.choice(["a", "b", "unknown"], n)
    df = pd.DataFrame(d)[NUM_COLS + CAT_COLS]
    if extreme:
        for c in NUM_COLS:
            df[c] = df[c] * 1000 + 1e6
    if new_cat:
        for c in CAT_COLS:
            df[c] = "never_seen"
    return df


@pytest.fixture
def ab():
    rng = np.random.default_rng(0)
    return _frame(300, rng), _frame(50, rng, extreme=True)


def _steps(pre):
    num = pre.named_transformers_["num"]
    return num


def test_fit_only_statistics(ab):
    A, B = ab
    pre = build_preprocessor("standard", clip=True).fit(A)
    num = _steps(pre)
    mean_before = num.named_steps["scaler"].mean_.copy()
    lo, hi = num.named_steps["clip"].lower_.copy(), num.named_steps["clip"].upper_.copy()
    pre.transform(B)
    np.testing.assert_array_equal(num.named_steps["scaler"].mean_, mean_before)
    np.testing.assert_array_equal(num.named_steps["clip"].lower_, lo)
    np.testing.assert_array_equal(num.named_steps["clip"].upper_, hi)
    # A'dan bağımsız olarak hesaplanan istatistiklerle aynı mı?
    A_num = A[NUM_COLS].copy()
    A_num = A_num.fillna(A_num.median())
    np.testing.assert_allclose(lo, np.nanpercentile(A_num, 1, axis=0))
    np.testing.assert_allclose(hi, np.nanpercentile(A_num, 99, axis=0))
    clipped = A_num.clip(lo, hi, axis=1)
    np.testing.assert_allclose(mean_before, clipped.mean().to_numpy())


def test_unseen_category(ab):
    A, _ = ab
    rng = np.random.default_rng(1)
    B = _frame(5, rng, new_cat=True)
    pre = build_preprocessor("minmax", clip=False).fit(A)
    out = pre.transform(B)
    n_num = len(NUM_COLS)
    assert out.shape[1] > n_num
    np.testing.assert_array_equal(out[:, n_num:], 0.0)


def test_clip_bounds(ab):
    A, B = ab
    pre = build_preprocessor("robust", clip=True).fit(A)
    num = _steps(pre)
    lo = num.named_steps["clip"].lower_.reshape(1, -1)
    hi = num.named_steps["clip"].upper_.reshape(1, -1)
    scaler = num.named_steps["scaler"]
    lo_s, hi_s = scaler.transform(lo), scaler.transform(hi)
    out = pre.transform(B)[:, : len(NUM_COLS)]
    assert np.all(out >= lo_s - 1e-9) and np.all(out <= hi_s + 1e-9)
    # A'nın 99. yüzdeliğinin çok üstündeki B değerleri tam üst sınıra iner
    # (NaN hücreler medyanla doldurulduğu için hariç)
    mask = B[NUM_COLS].notna().to_numpy()
    np.testing.assert_allclose(out[mask], np.broadcast_to(hi_s, out.shape)[mask])


def test_clipper_standalone():
    X = np.arange(101, dtype=float).reshape(-1, 1)
    c = PercentileClipper(0.01, 0.99).fit(X)
    assert c.lower_[0] == pytest.approx(1.0) and c.upper_[0] == pytest.approx(99.0)
    np.testing.assert_array_equal(c.transform(np.array([[-5.0], [500.0]])), [[1.0], [99.0]])
