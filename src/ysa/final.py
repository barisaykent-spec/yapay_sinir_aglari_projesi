"""Nihai eğitim, etiketsiz kilitli test tahminleri ve test değerlendirmesi (Ödev Bölüm 12–13).

Sıra: train_final → write_locked_predictions → (ayrı git commit + push)
→ evaluate_locked. evaluate_locked, kilitli dosya git'te commit'lenmemiş ya da
commit'ten sonra değiştirilmişse çalışmaz.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .config import PATHS, TRAINING
from .metrics import compute_metrics
from .train import FittedMLP, TrainConfig, fit_mlp, predict_proba


def train_final(X_dev: pd.DataFrame, y_dev, cfg: TrainConfig, init_seeds: list[int],
                monitor_seed: int, max_epochs: int = TRAINING["max_epochs"],
                out_dir: Path = PATHS.results / "final_models") -> list[FittedMLP]:
    """Seçilen konfigürasyonu her başlangıç seed'iyle tüm geliştirme kümesinde eğitir
    (%15 izleme `monitor_seed` ile ayrılır) ve durumları test etiketlerine dokunmadan kaydeder."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = []
    for s in init_seeds:
        f = fit_mlp(X_dev, np.asarray(y_dev), cfg, seed=s, monitor_seed=monitor_seed,
                    max_epochs=max_epochs)
        torch.save(f.model.state_dict(), out_dir / f"seed_{s}.pt")
        joblib.dump(f.preprocessor, out_dir / f"preprocessor_seed_{s}.joblib")
        f.history.to_csv(out_dir / f"history_seed_{s}.csv", index=False)
        models.append(f)
    return models


def write_locked_predictions(models: list[FittedMLP], X_test: pd.DataFrame, test_idx,
                             path: Path, seeds: list[int], logreg=None,
                             threshold: float = TRAINING["threshold"]) -> pd.DataFrame:
    """Etiket sütunu İÇERMEYEN test tahmin dosyası."""
    assert len(models) == len(seeds)
    X_test = X_test.loc[np.asarray(test_idx)]
    df = pd.DataFrame({"orig_index": X_test.index.to_numpy()})
    for s, m in zip(seeds, models):
        p = predict_proba(m, X_test)
        df[f"proba_seed_{s}"] = p
        df[f"pred_seed_{s}"] = (p >= threshold).astype(int)
    if logreg is not None:
        p = logreg.predict_proba(X_test)[:, 1]
        df["proba_logreg"] = p
        df["pred_logreg"] = (p >= threshold).astype(int)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def _git(path: Path, *args) -> str:
    return subprocess.run(["git", *args], cwd=path.parent, capture_output=True, text=True,
                          check=True).stdout.strip()


def assert_committed(path: Path) -> str:
    """Dosya git'te commit'lenmiş ve o hâliyle değişmemişse son commit hash'ini döndürür."""
    path = Path(path).resolve()
    if not path.exists():
        raise RuntimeError(f"{path} bulunamadı")
    try:
        h = _git(path, "log", "-1", "--format=%H", "--", path.name)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise RuntimeError(f"{path.parent} bir git deposu değil (ör. zip indirmesi); kilit commit'i "
                           "doğrulanamadığı için test metrikleri hesaplanamaz. Depoyu git clone ile alın.") from e
    if not h:
        raise RuntimeError(f"{path.name} henüz commit'lenmemiş; test metrikleri hesaplanamaz")
    if _git(path, "status", "--porcelain", "--", path.name):
        raise RuntimeError(f"{path.name} commit'ten sonra değiştirilmiş; test metrikleri hesaplanamaz")
    return h


def evaluate_locked(locked_path: Path, y_test: pd.Series, seeds: list[int], primary_seed: int,
                    out_dir: Path = PATHS.results) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kilitli tahminleri test etiketleriyle değerlendirir.

    test_metrics.csv: birincil MLP seed'i ve LogReg (eşik 0.50).
    seed_stability_results.csv: üç seed ayrı ayrı + betimsel ortalama ve örnek SD.
    """
    commit = assert_committed(locked_path)
    locked = pd.read_csv(locked_path)
    y = y_test.loc[locked["orig_index"]].to_numpy().astype(int)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [{"model": f"mlp_seed_{primary_seed}", **compute_metrics(y, locked[f"proba_seed_{primary_seed}"])}]
    if "proba_logreg" in locked:
        rows.append({"model": "logreg", **compute_metrics(y, locked["proba_logreg"])})
    metrics = pd.DataFrame(rows)
    metrics["n_test"] = len(y)
    metrics["lock_commit"] = commit
    metrics.to_csv(out_dir / "test_metrics.csv", index=False)

    per = pd.DataFrame([{"seed": s, "primary": s == primary_seed,
                         **compute_metrics(y, locked[f"proba_seed_{s}"])} for s in seeds])
    num = per.drop(columns=["seed", "primary"])
    # Sayım sütunları object tutulur: seed satırları tamsayı (717), özet satırları ondalık kalır.
    obj = {c: object for c in ("seed", "tn", "fp", "fn", "tp")}
    summary = pd.DataFrame([{"seed": "mean", **num.mean()}, {"seed": "sd", **num.std(ddof=1)}])
    stab = pd.concat([per.astype(obj), summary.astype(obj)], ignore_index=True)
    stab.to_csv(out_dir / "seed_stability_results.csv", index=False)
    return metrics, stab
