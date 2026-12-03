"""Keşifsel veri analizi tabloları (Ödev Bölüm 4). Yalnızca geliştirme kümesiyle çağrılır."""
from __future__ import annotations

import pandas as pd

from .data import CAT_COLS, NUM_COLS

_DICT = [
    ("age", "sayısal", "müşteri", "Yaş"),
    ("job", "kategorik", "müşteri", "Meslek türü"),
    ("marital", "kategorik", "müşteri", "Medeni durum"),
    ("education", "kategorik", "müşteri", "Eğitim düzeyi"),
    ("default", "kategorik", "müşteri", "Temerrüde düşmüş kredisi var mı?"),
    ("housing", "kategorik", "müşteri", "Konut kredisi var mı?"),
    ("loan", "kategorik", "müşteri", "Bireysel kredisi var mı?"),
    ("contact", "kategorik", "son temas", "İletişim türü (cellular/telephone)"),
    ("month", "kategorik", "son temas", "Son temasın ayı"),
    ("day_of_week", "kategorik", "son temas", "Son temasın haftanın günü"),
    ("duration", "sayısal", "son temas", "Son görüşme süresi (sn) — görüşmeden önce bilinmez, ÇIKARILDI"),
    ("campaign", "sayısal", "kampanya", "Bu kampanyada bu müşteriyle yapılan temas sayısı (son temas dahil)"),
    ("pdays", "sayısal", "kampanya", "Önceki kampanyadaki son temastan bu yana geçen gün (999 = hiç temas yok)"),
    ("previous", "sayısal", "kampanya", "Bu kampanyadan önce yapılan temas sayısı"),
    ("poutcome", "kategorik", "kampanya", "Önceki kampanyanın sonucu"),
    ("emp.var.rate", "sayısal", "makroekonomik", "İstihdam değişim oranı (çeyreklik)"),
    ("cons.price.idx", "sayısal", "makroekonomik", "Tüketici fiyat endeksi (aylık)"),
    ("cons.conf.idx", "sayısal", "makroekonomik", "Tüketici güven endeksi (aylık)"),
    ("euribor3m", "sayısal", "makroekonomik", "3 aylık Euribor faizi (günlük)"),
    ("nr.employed", "sayısal", "makroekonomik", "Çalışan sayısı (çeyreklik)"),
    ("y", "ikili hedef", "hedef", "Müşteri vadeli mevduat açtı mı? (yes=1, no=0)"),
]


def data_dictionary() -> pd.DataFrame:
    return pd.DataFrame(_DICT, columns=["column", "type", "group", "description"])


def dtype_table(X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"column": X.columns, "dtype": X.dtypes.astype(str).to_numpy(),
                         "n_unique": X.nunique(dropna=True).to_numpy(),
                         "n_missing": X.isna().sum().to_numpy()})


def class_table(y: pd.Series) -> pd.DataFrame:
    c = y.value_counts().sort_index()
    return pd.DataFrame({"class": c.index, "n": c.to_numpy(), "pct": 100 * c.to_numpy() / c.sum()})


def special_codes_table(X: pd.DataFrame) -> pd.DataFrame:
    """Kategoriklerde 'unknown' sayısı; pdays için 999 (pdays_never) sayısı."""
    rows = [{"column": c, "n_unknown": int((X[c] == "unknown").sum()),
             "pct_unknown": 100 * float((X[c] == "unknown").mean()), "n_999": 0}
            for c in CAT_COLS]
    rows.append({"column": "pdays", "n_unknown": 0, "pct_unknown": 0.0,
                 "n_999": int(X["pdays_never"].sum())})
    t = pd.DataFrame(rows)
    t["pct_999"] = 100 * t["n_999"] / len(X)
    return t


def numeric_summary(X: pd.DataFrame, cols=NUM_COLS) -> pd.DataFrame:
    """pdays için 999 kodu NaN olduğundan istatistikler yalnızca gerçek gün değerleri üzerindedir."""
    d = X[list(cols)].astype(float)
    q1, q3 = d.quantile(0.25), d.quantile(0.75)
    return pd.DataFrame({"n": d.notna().sum(), "mean": d.mean(), "median": d.median(),
                         "sd": d.std(ddof=1), "q1": q1, "q3": q3, "iqr": q3 - q1,
                         "min": d.min(), "max": d.max()})


def categorical_freq(X: pd.DataFrame, cols=CAT_COLS) -> pd.DataFrame:
    rows = []
    for c in cols:
        vc = X[c].value_counts()
        for level, n in vc.items():
            rows.append({"column": c, "level": level, "n": int(n), "pct": 100 * n / len(X)})
    return pd.DataFrame(rows)


def numeric_by_class(X: pd.DataFrame, y: pd.Series, cols=NUM_COLS) -> pd.DataFrame:
    d = X[list(cols)].astype(float)
    g0, g1 = d[y.to_numpy() == 0], d[y.to_numpy() == 1]
    return pd.DataFrame({"mean_y0": g0.mean(), "mean_y1": g1.mean(),
                         "median_y0": g0.median(), "median_y1": g1.median(),
                         "sd_y0": g0.std(ddof=1), "sd_y1": g1.std(ddof=1)})


def categorical_positive_rate(X: pd.DataFrame, y: pd.Series, col: str) -> pd.DataFrame:
    g = pd.DataFrame({"level": X[col].to_numpy(), "y": y.to_numpy()}).groupby("level")["y"]
    return pd.DataFrame({"n": g.size(), "pos_rate": g.mean()}).sort_values("n", ascending=False)


def iqr_outliers(X: pd.DataFrame, cols=NUM_COLS, k: float = 1.5) -> pd.DataFrame:
    """Q1 − 1.5·IQR / Q3 + 1.5·IQR dışındaki değerleri işaretler (silmez)."""
    d = X[list(cols)].astype(float)
    q1, q3 = d.quantile(0.25), d.quantile(0.75)
    lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    flags = d.lt(lo) | d.gt(hi)
    return pd.DataFrame({"lower_fence": lo, "upper_fence": hi, "n_outliers": flags.sum(),
                         "pct_outliers": 100 * flags.sum() / d.notna().sum(),
                         "p01": d.quantile(0.01), "p99": d.quantile(0.99)})
