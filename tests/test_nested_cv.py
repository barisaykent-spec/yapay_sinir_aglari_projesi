import numpy as np
import pandas as pd
import pytest

from ysa.baselines import make_dummy, make_logreg
from ysa.config import derive_seeds
from ysa.data import download_data, load_raw, prepare
from ysa.nested_cv import (
    final_selection, inner_search, run_nested_cv, select_best, summarize_inner,
)
from ysa.search import MANUAL_CONFIGS, sample_random_configs

SEEDS = derive_seeds(31084)


@pytest.fixture(scope="module")
def small():
    X, y, _ = prepare(load_raw(download_data()))
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(X), 600, replace=False))
    return X.iloc[idx], y.iloc[idx].to_numpy()


@pytest.fixture(scope="module")
def cands():
    m = {k: MANUAL_CONFIGS[k] for k in ("M1", "M3")}
    r = dict(list(sample_random_configs(SEEDS["random_search"]).items())[:2])
    return m, r


@pytest.fixture(scope="module")
def nested(small, cands, tmp_path_factory):
    X, y = small
    hdir = tmp_path_factory.mktemp("hist")
    out = run_nested_cv(X, y, *cands, SEEDS, max_epochs=2, return_indices=True, history_dir=hdir)
    return out, hdir


def test_smoke_nested_cv_shapes(nested):
    out, hdir = nested
    assert len(out["manual_search_results"]) == 3 * 3 * 2
    assert len(out["random_search_results"]) == 3 * 3 * 2
    assert len(out["outer_cv_results"]) == 3 * 4
    oc = out["outer_cv_results"]
    assert set(oc.method) == {"manual", "random", "dummy", "logreg"}
    assert set(out["manual_search_results"].candidate) == {"M1", "M3"}
    assert set(out["random_search_results"].candidate) == {"R1", "R2"}
    for col in ["outer_fold", "candidate", "inner_fold", "ap", "best_epoch", "stop_epoch",
                "train_time_s", "n_params", "warnings", "optimizer", "lr"]:
        assert col in out["manual_search_results"].columns
    for col in ["outer_fold", "method", "selected_candidate", "ap", "roc_auc", "f1",
                "sensitivity", "specificity", "balanced_accuracy", "train_time_s"]:
        assert col in oc.columns
    # her (dış kat) için seçilen aday, o katın iç özetinin en iyisi
    for k, g in out["manual_search_results"].groupby("outer_fold"):
        sel = oc[(oc.outer_fold == k) & (oc.method == "manual")].selected_candidate.item()
        assert sel == select_best(summarize_inner(g))
    assert len(list(hdir.glob("*.csv"))) == 3 * 3 * 4 + 3 * 2


def test_no_leakage_between_outer_eval_and_fit(nested, small):
    out, _ = nested
    X, _ = small
    idx = out["indices"]
    assert len(idx) > 0
    evals = {}
    for rec in idx:
        if rec["stage"] == "outer_eval":
            evals[rec["outer_fold"]] = set(rec["eval_idx"])
    assert len(evals) == 3
    assert set().union(*evals.values()) == set(X.index)
    for rec in idx:
        if rec["stage"] in ("inner", "outer_refit"):
            ev = evals[rec["outer_fold"]]
            assert ev.isdisjoint(rec["fit_idx"]) and ev.isdisjoint(rec["monitor_idx"])
        if rec["stage"] == "inner":
            val = set(rec["val_idx"])
            assert val.isdisjoint(rec["fit_idx"]) and val.isdisjoint(rec["monitor_idx"])


def test_same_inner_folds_for_both_searches(nested):
    out, _ = nested
    inner = [r for r in out["indices"] if r["stage"] == "inner"]
    by = {}
    for r in inner:
        by.setdefault((r["outer_fold"], r["inner_fold"]), set()).add(tuple(sorted(r["val_idx"])))
    assert all(len(v) == 1 for v in by.values())


def test_select_best_tie_is_deterministic():
    # Eşit AP: süre (duvar saati, gürültülü) KULLANILMAZ; önce az parametre, sonra liste sırası.
    s = pd.DataFrame({"candidate": ["A", "B", "C", "D"], "ap_mean": [0.4, 0.5, 0.5, 0.5],
                      "ap_sd": [0, 0, 0, 0], "time_mean": [1.0, 3.0, 2.0, 0.1],
                      "best_epoch_mean": [1, 1, 1, 1], "n_params": [10, 100, 100, 500]})
    assert select_best(s) == "B"
    assert select_best(s.assign(time_mean=[1.0, 0.1, 9.0, 0.1])) == "B"
    assert select_best(s.assign(n_params=[10, 200, 100, 500])) == "C"


def test_baselines_fit(small):
    X, y = small
    d = make_dummy().fit(X, y)
    assert np.allclose(d.predict_proba(X)[:, 1], y.mean())
    lr = make_logreg().fit(X, y)
    assert lr.predict_proba(X).shape == (len(X), 2)


def test_final_selection(small, cands):
    X, y = small
    fs = final_selection(X, y, *cands, SEEDS, max_epochs=2)
    assert len(fs["inner_results"]) == 3 * 4
    assert fs["manual_winner"] in ("M1", "M3") and fs["random_winner"] in ("R1", "R2")
    assert fs["final_method"] in ("manual", "random")
    assert fs["final_candidate"] == (fs["manual_winner"] if fs["final_method"] == "manual"
                                     else fs["random_winner"])


def test_nonfinite_candidate_does_not_crash_search(small, cands, monkeypatch):
    """Epoch 1'de kaybı NaN olan aday tüm koşuyu düşürmemeli: AP = NaN, uyarı kaydı, seçilmez."""
    import torch

    import ysa.nested_cv as ncv
    real_fit = ncv.fit_mlp

    def fit_nan_for_m3(X, y, cfg, **kw):
        f = real_fit(X, y, cfg, **kw)
        if cfg.name == "M3":
            with torch.no_grad():
                for p in f.model.parameters():
                    p.fill_(float("nan"))
            f.warnings.append("epoch 1: kayıp sonlu değil")
        return f

    monkeypatch.setattr(ncv, "fit_mlp", fit_nan_for_m3)
    X, y = small
    m, _ = cands
    res = inner_search(X, y, m, SEEDS, max_epochs=2)
    bad = res[res.candidate == "M3"]
    assert bad.ap.isna().all()
    assert bad.warnings.str.contains("tahmin olasılıkları sonlu değil").all()
    assert select_best(summarize_inner(res)) == "M1"
