"""Seed politikası, eğitim sabitleri ve dosya yolları.

Temel seed = öğrenci numarasının son beş hanesi + 2026 (Ödev Bölüm 3).
Alt seed'ler sabit ofsetlerle deterministik olarak türetilir.
"""
from __future__ import annotations

import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np

STUDENT_DIGITS = 29058
BASE_SEED = STUDENT_DIGITS + 2026

_OFFSETS = {
    "split": 1,
    "outer_cv": 2,
    "inner_cv": 3,
    "random_search": 4,
    "monitor": 5,
    "bootstrap": 6,
}


def derive_seeds(base: int) -> dict:
    """Temel seed'den tüm alt seed'leri üretir (aynı girdi -> aynı çıktı)."""
    seeds: dict = {"python": base, "numpy": base, "torch": base}
    seeds.update({name: base + off for name, off in _OFFSETS.items()})
    seeds["final_init"] = [base, base + 7, base + 8]
    return seeds


SEEDS = derive_seeds(BASE_SEED)


def set_global_seed(seed: int) -> None:
    """Python, NumPy ve PyTorch üreteçlerini sabitler; deterministik algoritmaları açar."""
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


TRAINING = dict(
    max_epochs=150,
    es_patience=15,
    monitor_frac=0.15,
    sched_factor=0.5,
    sched_patience=5,
    min_lr=1e-5,
    threshold=0.5,
    n_splits=3,
)

_ROOT = Path(__file__).resolve().parents[2]
PATHS = SimpleNamespace(
    root=_ROOT,
    data=_ROOT / "data",
    results=_ROOT / "results",
    figures=_ROOT / "figures",
    configs=_ROOT / "configs",
)
