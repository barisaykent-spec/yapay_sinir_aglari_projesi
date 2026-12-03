import subprocess

import numpy as np
import pandas as pd
import pytest

from ysa.baselines import make_logreg
from ysa.final import assert_committed, evaluate_locked, train_final, write_locked_predictions
from ysa.search import MANUAL_CONFIGS
from tests_helpers import toy_frame


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README").write_text("x")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "init")
    return tmp_path


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    X, y = toy_frame(500, seed=3)
    dev, test = X.iloc[:400], X.iloc[400:]
    out = tmp_path_factory.mktemp("models")
    models = train_final(dev, y[:400], MANUAL_CONFIGS["M1"], [1, 2, 3], monitor_seed=5,
                         max_epochs=3, out_dir=out)
    lr = make_logreg().fit(dev, y[:400])
    return models, lr, test, pd.Series(y[400:], index=test.index), out


def test_train_final_saves_states(trained):
    models, _, test, _, out = trained
    assert len(models) == 3
    for s in (1, 2, 3):
        assert (out / f"seed_{s}.pt").exists()
        assert (out / f"preprocessor_seed_{s}.joblib").exists()
    from ysa.train import predict_proba
    p = [predict_proba(m, test) for m in models]
    assert not np.allclose(p[0], p[1])


def test_locked_has_no_label(trained, tmp_path):
    models, lr, test, _, _ = trained
    path = tmp_path / "test_predictions_locked.csv"
    write_locked_predictions(models, test, test.index.to_numpy(), path, seeds=[1, 2, 3], logreg=lr)
    df = pd.read_csv(path)
    assert "y" not in df.columns and not any(c.lower() in ("y", "label", "target") for c in df.columns)
    assert list(df.columns) == ["orig_index", "proba_seed_1", "pred_seed_1", "proba_seed_2",
                                "pred_seed_2", "proba_seed_3", "pred_seed_3",
                                "proba_logreg", "pred_logreg"]
    assert (df.pred_seed_1 == (df.proba_seed_1 >= 0.5).astype(int)).all()
    assert len(df) == len(test)


def test_assert_committed_raises_on_uncommitted(repo):
    f = repo / "locked.csv"
    f.write_text("a\n1\n")
    with pytest.raises(RuntimeError):
        assert_committed(f)  # izlenmiyor
    _git(repo, "add", "locked.csv")
    with pytest.raises(RuntimeError):
        assert_committed(f)  # stage'de ama commit yok
    _git(repo, "commit", "-qm", "lock")
    h = assert_committed(f)
    assert h == _git(repo, "rev-parse", "HEAD").strip()
    f.write_text("a\n2\n")
    with pytest.raises(RuntimeError):
        assert_committed(f)  # commit sonrası değiştirilmiş


def test_evaluate_locked_requires_commit_then_works(trained, repo):
    models, lr, test, y_test, _ = trained
    path = repo / "test_predictions_locked.csv"
    write_locked_predictions(models, test, test.index.to_numpy(), path, seeds=[1, 2, 3], logreg=lr)
    with pytest.raises(RuntimeError):
        evaluate_locked(path, y_test, seeds=[1, 2, 3], primary_seed=1, out_dir=repo / "res")
    _git(repo, "add", path.name)
    _git(repo, "commit", "-qm", "lock")
    metrics, stab = evaluate_locked(path, y_test.sample(frac=1, random_state=0), seeds=[1, 2, 3],
                                    primary_seed=1, out_dir=repo / "res")
    assert (repo / "res" / "test_metrics.csv").exists()
    assert (repo / "res" / "seed_stability_results.csv").exists()
    assert set(metrics.model) == {"mlp_seed_1", "logreg"}
    assert list(stab.seed.astype(str)) == ["1", "2", "3", "mean", "sd"]
    assert metrics.lock_commit.nunique() == 1
    raw = (repo / "res" / "seed_stability_results.csv").read_text().splitlines()
    header = raw[0].split(",")
    for line in raw[1:4]:  # seed satırlarında karışıklık matrisi sayıları tamsayı yazılmalı
        cells = dict(zip(header, line.split(",")))
        for c in ("tn", "fp", "fn", "tp"):
            assert cells[c].isdigit(), (c, cells[c])


def test_assert_committed_outside_git_gives_clear_error(tmp_path):
    p = tmp_path / "test_predictions_locked.csv"
    p.write_text("orig_index,proba_seed_1\n1,0.5\n")
    with pytest.raises(RuntimeError, match="git"):
        assert_committed(p)


def test_notebook03_never_overwrites_existing_lock():
    import json
    from pathlib import Path
    nb = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / "03_final_test.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "if not LOCKED.exists():" in src
    assert "if not HP.exists():" in src
