"""Testler için sentetik veri (gerçek sütun adlarıyla)."""
import numpy as np
import pandas as pd

from ysa.data import CAT_COLS, NUM_COLS


def toy_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    d = {c: rng.normal(0, 1, n) for c in NUM_COLS}
    d["pdays"] = np.where(rng.random(n) < 0.9, np.nan, rng.integers(0, 20, n))
    d["pdays_never"] = np.isnan(d["pdays"]).astype(int)
    for c in CAT_COLS:
        d[c] = rng.choice(["a", "b", "unknown"], n)
    X = pd.DataFrame(d)[NUM_COLS + CAT_COLS]
    logit = 1.5 * X["age"] - X["euribor3m"] + (X["job"] == "a") - 1.5
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int).to_numpy()
    return X, y
