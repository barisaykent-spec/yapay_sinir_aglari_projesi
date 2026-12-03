"""Aday konfigürasyonları: zorunlu manuel M1–M6 ve tekrarlanabilir Random Search R1–R6.

Ödev Bölüm 9–10. Adaylar nested CV başlamadan JSON olarak kaydedilir:
    python -m ysa.search
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import loguniform
from sklearn.model_selection import ParameterSampler

from .config import PATHS, SEEDS, TRAINING
from .train import TrainConfig

M1 = TrainConfig(name="M1", optimizer="adamw", lr=1e-3, weight_decay=1e-4, hidden=(32,),
                 activation="relu", dropout=0.0, batch_size=64, scaler="standard",
                 clip=False, scheduler=True, momentum=0.9)

MANUAL_CONFIGS: dict[str, TrainConfig] = {
    "M1": M1,
    "M2": replace(M1, name="M2", optimizer="adam"),
    "M3": replace(M1, name="M3", optimizer="sgd"),
    "M4": replace(M1, name="M4", scaler="minmax"),
    "M5": replace(M1, name="M5", hidden=(64, 32)),
    "M6": replace(M1, name="M6", scheduler=False),
}

SEARCH_SPACE = {
    "optimizer": ["sgd", "adam", "adamw"],
    "candidates_per_optimizer": 2,
    "hidden": [[16], [32], [64], [64, 32], [128, 64]],
    "activation": ["relu", "tanh"],
    "lr_range": {"sgd": [1e-3, 1e-1], "adam": [1e-4, 1e-2], "adamw": [1e-4, 1e-2]},
    "lr_scale": "log",
    "weight_decay": [0.0, 1e-5, 1e-4, 1e-3],
    "batch_size": [32, 64, 128],
    "scaler": ["standard", "minmax", "robust"],
    "dropout": [0.0, 0.2],
    "clip": [False, True],
}

OPTIMIZER_ORDER = ["sgd", "sgd", "adam", "adam", "adamw", "adamw"]


def sample_random_configs(seed: int) -> dict[str, TrainConfig]:
    """Her optimizer için tam 2 aday; LR log-uniform, diğerleri ParameterSampler ile."""
    rng = np.random.RandomState(seed)
    grid = {k: SEARCH_SPACE[k] for k in
            ["hidden", "activation", "weight_decay", "batch_size", "scaler", "dropout", "clip"]}
    sampled = list(ParameterSampler(grid, n_iter=len(OPTIMIZER_ORDER), random_state=rng))
    out = {}
    for i, (opt, params) in enumerate(zip(OPTIMIZER_ORDER, sampled), start=1):
        lo, hi = SEARCH_SPACE["lr_range"][opt]
        lr = float(loguniform(lo, hi).rvs(random_state=rng))
        out[f"R{i}"] = TrainConfig(name=f"R{i}", optimizer=opt, lr=lr, scheduler=True,
                                   momentum=0.9, **params)
    return out


def save_configs(configs: dict[str, TrainConfig], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: c.to_dict() for k, c in configs.items()}, indent=2,
                               ensure_ascii=False) + "\n")


def load_configs(path: Path) -> dict[str, TrainConfig]:
    return {k: TrainConfig.from_dict(v) for k, v in json.loads(Path(path).read_text()).items()}


def main() -> None:
    save_configs(MANUAL_CONFIGS, PATHS.configs / "manual_configs.json")
    save_configs(sample_random_configs(SEEDS["random_search"]), PATHS.configs / "random_configs.json")
    (PATHS.configs / "search_space.json").write_text(json.dumps(SEARCH_SPACE, indent=2) + "\n")
    (PATHS.configs / "training.json").write_text(json.dumps(
        {**TRAINING, "selection_metric": "average_precision_score",
         "monitor_metric": "BCEWithLogitsLoss (mode=min)", "seeds": SEEDS}, indent=2) + "\n")


if __name__ == "__main__":
    main()
