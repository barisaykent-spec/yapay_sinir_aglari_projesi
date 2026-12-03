"""Tek bir MLP eğitimi: izleme ayrımı → fit alt kümesinde ön işleme → eğitim.

Veri görevleri (Ödev Şekil 2):
- fit alt kümesi: ön işleme istatistikleri + ağırlık güncellemesi
- izleme alt kümesi (%15, stratified): erken durdurma ve ReduceLROnPlateau, BCE ile
Aday seçimi için kullanılan iç doğrulama katı bu fonksiyona hiç verilmez.
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from torch import nn

from .config import TRAINING, set_global_seed
from .model import MLP, count_params
from .preprocess import build_preprocessor


@dataclass
class TrainConfig:
    name: str
    optimizer: Literal["sgd", "adam", "adamw"]
    lr: float
    weight_decay: float
    hidden: tuple[int, ...]
    activation: Literal["relu", "tanh"] = "relu"
    dropout: float = 0.0
    batch_size: int = 64
    scaler: Literal["standard", "minmax", "robust"] = "standard"
    clip: bool = False
    scheduler: bool = True
    momentum: float = 0.9

    def __post_init__(self):
        self.hidden = tuple(int(h) for h in self.hidden)
        self.lr = float(self.lr)
        self.weight_decay = float(self.weight_decay)
        self.dropout = float(self.dropout)
        self.batch_size = int(self.batch_size)
        self.clip = bool(self.clip)
        self.scheduler = bool(self.scheduler)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        return cls(**d)


@dataclass
class FittedMLP:
    preprocessor: ColumnTransformer
    model: MLP
    history: pd.DataFrame
    best_epoch: int
    stop_epoch: int
    train_time_s: float
    n_params: int
    warnings: list[str] = field(default_factory=list)
    fit_index: np.ndarray | None = None
    monitor_index: np.ndarray | None = None
    monitor_loss_restored: float = float("nan")
    config: TrainConfig | None = None


def _make_optimizer(cfg: TrainConfig, params):
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum,
                               weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(cfg.optimizer)


def _to_tensor(a) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a, dtype=np.float32))


def fit_mlp(X: pd.DataFrame, y: np.ndarray, cfg: TrainConfig, seed: int,
            monitor_seed: int, max_epochs: int = TRAINING["max_epochs"]) -> FittedMLP:
    y = np.asarray(y).astype(int)
    pos = np.arange(len(X))
    fit_pos, mon_pos = train_test_split(pos, test_size=TRAINING["monitor_frac"],
                                        stratify=y, random_state=monitor_seed)
    fit_pos, mon_pos = np.sort(fit_pos), np.sort(mon_pos)
    X_fit, X_mon = X.iloc[fit_pos], X.iloc[mon_pos]

    pre = build_preprocessor(cfg.scaler, cfg.clip).fit(X_fit)  # yalnız fit alt kümesi
    Xf, Xm = _to_tensor(pre.transform(X_fit)), _to_tensor(pre.transform(X_mon))
    yf, ym = _to_tensor(y[fit_pos]), _to_tensor(y[mon_pos])

    set_global_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = MLP(Xf.shape[1], cfg.hidden, cfg.activation, cfg.dropout)
    opt = _make_optimizer(cfg, model.parameters())
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=TRAINING["sched_factor"],
        patience=TRAINING["sched_patience"], min_lr=TRAINING["min_lr"])
        if cfg.scheduler else None)
    loss_fn = nn.BCEWithLogitsLoss()

    rows, warns = [], []
    best_loss, best_epoch, best_state, since_best = np.inf, 0, None, 0
    t0 = time.perf_counter()
    n = len(Xf)
    for epoch in range(1, max_epochs + 1):
        lr_now = opt.param_groups[0]["lr"]
        model.train()
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xf[idx]), yf[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        train_loss = total / n
        model.eval()
        with torch.no_grad():
            mon_loss = loss_fn(model(Xm), ym).item()
        rows.append((epoch, train_loss, mon_loss, lr_now))
        if not (np.isfinite(train_loss) and np.isfinite(mon_loss)):
            warns.append(f"epoch {epoch}: kayıp sonlu değil (train={train_loss}, monitor={mon_loss}); eğitim durduruldu")
            break
        if sched is not None:
            sched.step(mon_loss)
        if mon_loss < best_loss:
            best_loss, best_epoch, since_best = mon_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            since_best += 1
            if since_best >= TRAINING["es_patience"]:
                break
    train_time = time.perf_counter() - t0
    stop_epoch = len(rows)
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        warns.append("hiçbir epoch'ta sonlu izleme kaybı yok")
    if stop_epoch == max_epochs and best_epoch > max_epochs - TRAINING["es_patience"]:
        warns.append(f"erken durdurma tetiklenmedi (en iyi epoch {best_epoch}/{max_epochs}); yakınsama tamamlanmamış olabilir")
    model.eval()
    with torch.no_grad():
        restored = loss_fn(model(Xm), ym).item()
    history = pd.DataFrame(rows, columns=["epoch", "train_loss", "monitor_loss", "lr"])
    return FittedMLP(pre, model, history, best_epoch, stop_epoch, train_time,
                     count_params(model), warns, X.index[fit_pos].to_numpy(),
                     X.index[mon_pos].to_numpy(), restored, cfg)


def predict_proba(fitted: FittedMLP, X: pd.DataFrame) -> np.ndarray:
    fitted.model.eval()
    with torch.no_grad():
        logits = fitted.model(_to_tensor(fitted.preprocessor.transform(X)))
    return torch.sigmoid(logits).numpy().astype(float)
