"""Veri indirme, hazırlama ve %80/%20 stratified bölme (Ödev Bölüm 2–3)."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import PATHS

UCI_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
CSV_NAME = "bank-additional.csv"

CAT_COLS = ["job", "marital", "education", "default", "housing", "loan",
            "contact", "month", "day_of_week", "poutcome"]
NUM_COLS = ["age", "campaign", "pdays", "previous", "emp.var.rate",
            "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
            "pdays_never"]


def download_data(dest: Path = PATHS.data) -> Path:
    """Resmî UCI arşivinden bank-additional.csv'yi indirir (varsa tekrar indirmez)."""
    dest = Path(dest)
    target = dest / CSV_NAME
    if target.exists():
        return target
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(UCI_URL) as r:
        outer = zipfile.ZipFile(io.BytesIO(r.read()))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip")))
    target.write_bytes(inner.read(f"bank-additional/{CSV_NAME}"))
    return target


def load_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";")


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Hedeften bağımsız, satır bazlı hazırlık.

    - duration çıkarılır (görüşmeden önce bilinmez).
    - y: yes -> 1, no -> 0.
    - duration çıkarıldıktan sonra birebir aynı satırlar (özellik + y) ilk kayıt
      tutularak silinir; aynı kaydın hem eğitim hem testte olmasını önler.
    - pdays == 999 -> pdays_never = 1 ve pdays = NaN (NaN kat içinde medyanla doldurulur).
    - 'unknown' kategorileri ayrı kategori olarak korunur.
    """
    n_raw = len(df)
    d = df.drop(columns=["duration"])
    d = d[~d.duplicated(keep="first")].copy()
    y = d.pop("y").map({"yes": 1, "no": 0}).astype(int)
    d["pdays_never"] = (d["pdays"] == 999).astype(int)
    d["pdays"] = d["pdays"].where(d["pdays"] != 999, np.nan).astype(float)
    X = d[NUM_COLS + CAT_COLS]
    report = {
        "n_raw": n_raw,
        "n_duplicates_removed": n_raw - len(X),
        "n_final": len(X),
        "pos_rate": float(y.mean()),
    }
    return X, y, report


def holdout_split(X: pd.DataFrame, y: pd.Series, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Stratified %80 geliştirme / %20 test; orijinal satır indekslerini döndürür."""
    dev, test = train_test_split(X.index.to_numpy(), test_size=0.2,
                                 stratify=y.to_numpy(), random_state=seed)
    return np.sort(dev), np.sort(test)


def save_split(dev_idx, test_idx, y: pd.Series, path: Path) -> None:
    """dataset_split.csv ve dataset_split_summary.csv dosyalarını yazar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.concat([
        pd.DataFrame({"orig_index": dev_idx, "partition": "development"}),
        pd.DataFrame({"orig_index": test_idx, "partition": "test"}),
    ]).sort_values("orig_index")
    rows["y"] = y.loc[rows["orig_index"]].to_numpy()
    rows.to_csv(path, index=False)
    summ = [{"partition": "all", "n": len(rows), "n_pos": int(rows.y.sum()),
             "pos_rate": rows.y.mean()}]
    for part, g in rows.groupby("partition"):
        summ.append({"partition": part, "n": len(g), "n_pos": int(g.y.sum()),
                     "pos_rate": g.y.mean()})
    pd.DataFrame(summ).to_csv(path.parent / "dataset_split_summary.csv", index=False)


def load_split(seed: int, save_path: Path | None = None) -> SimpleNamespace:
    """İndir → hazırla → stratified böl. save_path varsa: yoksa yazar, varsa aynı
    bölünmeyi verdiğini doğrular (notebook'lar arası tutarlılık)."""
    X, y, report = prepare(load_raw(download_data()))
    dev_idx, test_idx = holdout_split(X, y, seed)
    if save_path is not None:
        save_path = Path(save_path)
        if save_path.exists():
            saved = pd.read_csv(save_path)
            if not (np.array_equal(np.sort(saved.loc[saved.partition == "development", "orig_index"]), dev_idx)
                    and np.array_equal(np.sort(saved.loc[saved.partition == "test", "orig_index"]), test_idx)):
                raise RuntimeError(f"{save_path} mevcut bölünmeyle uyuşmuyor")
        else:
            save_split(dev_idx, test_idx, y, save_path)
    return SimpleNamespace(X=X, y=y, report=report, dev_idx=dev_idx, test_idx=test_idx,
                           X_dev=X.loc[dev_idx], y_dev=y.loc[dev_idx])
