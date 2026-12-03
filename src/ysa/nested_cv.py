"""3×3 nested CV: iki ayrı arama (manuel, otomatik) + referans modeller (Ödev Bölüm 5, 11, 12.1).

- Dış ve iç katlar StratifiedKFold(3, shuffle=True) ile, sabit seed'lerle kurulur;
  manuel ve otomatik arama aynı iç katları kullanır.
- İç doğrulama katında yalnız AP hesaplanır (aday seçimi).
- Seçilen aday dış eğitim kümesinde yeniden eğitilir; dış değerlendirme kümesi
  yalnızca bir kez, performans ölçmek için kullanılır.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from .baselines import make_dummy, make_logreg
from .config import TRAINING
from .metrics import compute_metrics
from .train import TrainConfig, fit_mlp, predict_proba


def _skf(seed: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=TRAINING["n_splits"], shuffle=True, random_state=seed)


def _save_history(fitted, history_dir, name):
    if history_dir is not None:
        Path(history_dir).mkdir(parents=True, exist_ok=True)
        fitted.history.to_csv(Path(history_dir) / f"{name}.csv", index=False)


def inner_search(X: pd.DataFrame, y: np.ndarray, configs: dict[str, TrainConfig], seeds: dict,
                 max_epochs: int = TRAINING["max_epochs"], tag: str = "inner",
                 history_dir: Path | None = None, _indices: list | None = None,
                 _outer_fold=None) -> pd.DataFrame:
    """Her aday × her iç kat için bir eğitim; satır = (aday, iç kat)."""
    y = np.asarray(y).astype(int)
    rows = []
    for k, (tr, va) in enumerate(_skf(seeds["inner_cv"]).split(X, y), start=1):
        X_tr, y_tr, X_va, y_va = X.iloc[tr], y[tr], X.iloc[va], y[va]
        for name, cfg in configs.items():
            f = fit_mlp(X_tr, y_tr, cfg, seed=seeds["torch"], monitor_seed=seeds["monitor"],
                        max_epochs=max_epochs)
            proba = predict_proba(f, X_va)
            warns = list(f.warnings)
            if np.isfinite(proba).all():
                ap = average_precision_score(y_va, proba)
            else:  # ıraksayan eğitim koşuyu düşürmez; aday AP = NaN ile seçim dışı kalır
                ap = float("nan")
                warns.append("tahmin olasılıkları sonlu değil; AP = NaN")
            _save_history(f, history_dir, f"{tag}_{name}_f{k}")
            rows.append({"candidate": name, "inner_fold": k, "ap": ap,
                         "best_epoch": f.best_epoch, "stop_epoch": f.stop_epoch,
                         "train_time_s": f.train_time_s, "n_params": f.n_params,
                         "warnings": " | ".join(warns), **cfg.to_dict()})
            if _indices is not None:
                _indices.append({"outer_fold": _outer_fold, "stage": "inner", "candidate": name,
                                 "inner_fold": k, "fit_idx": f.fit_index,
                                 "monitor_idx": f.monitor_index, "val_idx": X_va.index.to_numpy()})
    df = pd.DataFrame(rows)
    df["hidden"] = df["hidden"].map(lambda h: str(tuple(h)))
    return df.drop(columns=["name"])


def summarize_inner(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("candidate", sort=False)
    return pd.DataFrame({
        "candidate": list(g.groups),
        "ap_mean": g["ap"].agg(lambda a: a.mean(skipna=False)).to_numpy(),  # tek NaN kat → NaN
        "ap_sd": g["ap"].std(ddof=1).to_numpy(),
        "time_mean": g["train_time_s"].mean().to_numpy(),
        "best_epoch_mean": g["best_epoch"].mean().to_numpy(),
        "n_params": g["n_params"].mean().to_numpy(),
    })


def select_best(summary: pd.DataFrame) -> str:
    """En yüksek iç CV ortalama AP. Eşitlikte daha az parametre, sonra aday listesindeki sıra.
    AP'si NaN olan (ıraksayan) adaylar en sona düşer.

    Eğitim süresi eşitlik bozucu olarak kullanılmaz: duvar saati ölçümü koşudan koşuya
    değişir ve seçimi tekrarlanamaz yapar (ör. M1 ile M6 aynı ağırlıkları üretebilir).
    """
    s = summary.reset_index(drop=True).assign(_order=lambda d: range(len(d)))
    s = s.sort_values(["ap_mean", "n_params", "_order"], ascending=[False, True, True], kind="stable")
    return str(s.iloc[0]["candidate"])


def _eval_row(outer_fold, method, cand, y_ev, proba, t, extra=None):
    return {"outer_fold": outer_fold, "method": method, "selected_candidate": cand,
            **compute_metrics(y_ev, proba), "train_time_s": t, **(extra or {})}


def run_nested_cv(X_dev: pd.DataFrame, y_dev, manual: dict[str, TrainConfig],
                  auto: dict[str, TrainConfig], seeds: dict,
                  max_epochs: int = TRAINING["max_epochs"], return_indices: bool = False,
                  history_dir: Path | None = None) -> dict:
    y_dev = np.asarray(y_dev).astype(int)
    man_rows, rnd_rows, outer_rows, indices = [], [], [], []
    for o, (tr, ev) in enumerate(_skf(seeds["outer_cv"]).split(X_dev, y_dev), start=1):
        X_tr, y_tr, X_ev, y_ev = X_dev.iloc[tr], y_dev[tr], X_dev.iloc[ev], y_dev[ev]
        indices.append({"outer_fold": o, "stage": "outer_eval", "eval_idx": X_ev.index.to_numpy()})
        base = {"n_outer_train": len(tr), "n_outer_eval": len(ev)}
        for method, configs, store in (("manual", manual, man_rows), ("random", auto, rnd_rows)):
            res = inner_search(X_tr, y_tr, configs, seeds, max_epochs,
                               tag=f"outer{o}_inner", history_dir=history_dir,
                               _indices=indices, _outer_fold=o)
            res.insert(0, "outer_fold", o)
            store.append(res)
            best = select_best(summarize_inner(res))
            f = fit_mlp(X_tr, y_tr, configs[best], seed=seeds["torch"],
                        monitor_seed=seeds["monitor"], max_epochs=max_epochs)
            _save_history(f, history_dir, f"outer{o}_refit_{method}_{best}")
            indices.append({"outer_fold": o, "stage": "outer_refit", "candidate": best,
                            "fit_idx": f.fit_index, "monitor_idx": f.monitor_index})
            outer_rows.append(_eval_row(o, method, best, y_ev, predict_proba(f, X_ev),
                                        f.train_time_s, {**base, "best_epoch": f.best_epoch,
                                                         "stop_epoch": f.stop_epoch,
                                                         "n_params": f.n_params,
                                                         "warnings": " | ".join(f.warnings)}))
        for method, make in (("dummy", make_dummy), ("logreg", make_logreg)):
            t0 = time.perf_counter()
            m = make().fit(X_tr, y_tr)
            t = time.perf_counter() - t0
            outer_rows.append(_eval_row(o, method, method, y_ev, m.predict_proba(X_ev)[:, 1], t, base))
    out = {
        "manual_search_results": pd.concat(man_rows, ignore_index=True),
        "random_search_results": pd.concat(rnd_rows, ignore_index=True),
        "outer_cv_results": pd.DataFrame(outer_rows),
    }
    if return_indices:
        out["indices"] = indices
    return out


def final_selection(X_dev: pd.DataFrame, y_dev, manual: dict[str, TrainConfig],
                    auto: dict[str, TrainConfig], seeds: dict,
                    max_epochs: int = TRAINING["max_epochs"],
                    history_dir: Path | None = None) -> dict:
    """Tüm geliştirme kümesinde 3 iç kat × 12 aday; her aramanın kazananı ve nihai yöntem."""
    inner = inner_search(X_dev, y_dev, {**manual, **auto}, seeds, max_epochs,
                         tag="final_inner", history_dir=history_dir)
    inner.insert(0, "search", inner.candidate.map(lambda c: "manual" if c in manual else "random"))
    summary = summarize_inner(inner)
    summary.insert(0, "search", summary.candidate.map(lambda c: "manual" if c in manual else "random"))
    man_s, rnd_s = summary[summary.search == "manual"], summary[summary.search == "random"]
    mw, rw = select_best(man_s), select_best(rnd_s)
    final = select_best(summary[summary.candidate.isin([mw, rw])])
    method = "manual" if final == mw else "random"
    return {"inner_results": inner, "summary": summary, "manual_winner": mw,
            "random_winner": rw, "final_method": method, "final_candidate": final,
            "final_config": {**manual, **auto}[final]}
