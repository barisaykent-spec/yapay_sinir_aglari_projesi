"""Performans metrikleri, bootstrap güven aralıkları ve ortalama ± SD özeti.

AP = sklearn average_precision_score (adım fonksiyonu). Trapez PR-AUC ile aynı
adla sunulmaz (Ödev Bölüm 11).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from .config import TRAINING


def compute_metrics(y, proba, threshold: float = TRAINING["threshold"]) -> dict:
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = recall_score(y, pred, zero_division=0)
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "ap": average_precision_score(y, proba),
        "roc_auc": roc_auc_score(y, proba),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "sensitivity": sens,
        "specificity": spec,
        "f1": f1_score(y, pred, zero_division=0),
        "balanced_accuracy": (sens + spec) / 2,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def _metric(name, y, proba, threshold):
    if name == "roc_auc":
        return roc_auc_score(y, proba)
    if name == "ap":
        return average_precision_score(y, proba)
    return compute_metrics(y, proba, threshold)[name]


def bootstrap_ci(y, proba, n_boot: int = 1000, seed: int = 0,
                 metrics=("roc_auc", "ap", "f1"), threshold: float = TRAINING["threshold"],
                 _record: list | None = None) -> pd.DataFrame:
    """Yüzdelik bootstrap (%2.5–97.5). Tek sınıflı yeniden örnekler atlanır ve
    yerine yenisi çekilir; böylece n_valid == n_boot, atlananlar n_skipped'te sayılır."""
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)
    samples, skipped = [], 0
    while len(samples) < n_boot:
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            skipped += 1
            if skipped > 100 * n_boot:
                raise RuntimeError("iki sınıflı bootstrap örneği bulunamıyor")
            continue
        samples.append(idx)
        if _record is not None:
            _record.append(y[idx])
    rows = []
    for m in metrics:
        vals = np.array([_metric(m, y[i], proba[i], threshold) for i in samples])
        rows.append({"metric": m, "estimate": _metric(m, y, proba, threshold),
                     "ci_low": float(np.percentile(vals, 2.5)),
                     "ci_high": float(np.percentile(vals, 97.5)),
                     "n_valid": len(vals), "n_skipped": skipped})
    return pd.DataFrame(rows)


def mean_sd(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Sütun başına ortalama ve örnek standart sapması (ddof=1)."""
    return pd.DataFrame({"mean": df[cols].mean(), "sd": df[cols].std(ddof=1)})
