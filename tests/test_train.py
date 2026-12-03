import numpy as np
import pandas as pd
import pytest

from ysa.data import CAT_COLS, NUM_COLS
from ysa.model import MLP, count_params
from ysa.train import FittedMLP, TrainConfig, fit_mlp, predict_proba


def _toy(n=400, seed=0):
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


CFG = TrainConfig(name="t", optimizer="adamw", lr=1e-2, weight_decay=1e-4, hidden=(16,))


def test_param_count():
    assert count_params(MLP(10, (32,), "relu", 0.0)) == 10 * 32 + 32 + 32 + 1 == 385
    assert count_params(MLP(10, (64, 32), "tanh", 0.2)) == 10 * 64 + 64 + 64 * 32 + 32 + 32 + 1


def test_forward_shape():
    import torch
    out = MLP(5, (8,), "relu", 0.0)(torch.zeros(7, 5))
    assert out.shape == (7,)


def test_deterministic():
    X, y = _toy()
    a = fit_mlp(X, y, CFG, seed=1, monitor_seed=2, max_epochs=5)
    b = fit_mlp(X, y, CFG, seed=1, monitor_seed=2, max_epochs=5)
    assert isinstance(a, FittedMLP)
    np.testing.assert_allclose(predict_proba(a, X), predict_proba(b, X))
    c = fit_mlp(X, y, CFG, seed=99, monitor_seed=2, max_epochs=5)
    assert not np.allclose(predict_proba(a, X), predict_proba(c, X))


def test_early_stopping_restores_best():
    X, y = _toy()
    f = fit_mlp(X, y, CFG, seed=1, monitor_seed=2, max_epochs=60)
    h = f.history
    assert list(h.columns[:4]) == ["epoch", "train_loss", "monitor_loss", "lr"]
    assert f.best_epoch == int(h.monitor_loss.idxmin()) + 1
    assert f.stop_epoch == len(h) <= 60
    if f.stop_epoch < 60:
        assert f.stop_epoch - f.best_epoch == 15
    # geri yüklenen ağırlıklar en iyi epoch'un izleme kaybını yeniden üretir
    assert f.monitor_loss_restored == pytest.approx(h.monitor_loss.min(), rel=1e-5)
    p = predict_proba(f, X)
    assert p.shape == (len(X),) and np.all((p >= 0) & (p <= 1))
    assert f.n_params == count_params(f.model)


def test_scheduler_off():
    X, y = _toy()
    cfg = TrainConfig(**{**CFG.to_dict(), "scheduler": False, "lr": 0.5})
    f = fit_mlp(X, y, cfg, seed=1, monitor_seed=2, max_epochs=30)
    assert f.history.lr.nunique() == 1


def test_scheduler_on_reduces_lr():
    X, y = _toy()
    cfg = TrainConfig(**{**CFG.to_dict(), "lr": 0.5})
    f = fit_mlp(X, y, cfg, seed=1, monitor_seed=2, max_epochs=60)
    assert f.history.lr.min() < 0.5


def test_config_roundtrip():
    d = CFG.to_dict()
    assert d["hidden"] == [16]
    assert TrainConfig.from_dict(d) == CFG


def test_monitor_rows_do_not_fit_preprocessor():
    X, y = _toy()
    f = fit_mlp(X, y, CFG, seed=1, monitor_seed=2, max_epochs=2)
    fit_idx = f.fit_index
    assert len(fit_idx) == len(X) - round(0.15 * len(X)) or abs(len(fit_idx) - 0.85 * len(X)) <= 1
    scaler = f.preprocessor.named_transformers_["num"].named_steps["scaler"]
    Xf = X.loc[fit_idx, NUM_COLS]
    expected_mean = Xf.fillna(Xf.median()).mean().to_numpy()
    np.testing.assert_allclose(scaler.mean_, expected_mean)
