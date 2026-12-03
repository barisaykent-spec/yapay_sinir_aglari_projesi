"""Kat-içi ön işleme (Ödev Bölüm 6).

Bütün istatistikler (medyan, kategori sözlüğü, kırpma eşikleri, scaler
parametreleri) yalnızca `fit` çağrısına verilen alt kümeden öğrenilir.
Bu modüldeki dönüştürücüler hiçbir zaman dışarıda fit edilip başka bir
fonksiyona aktarılmaz; `train.fit_mlp` her eğitimde yenisini kurar.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

from .data import CAT_COLS, NUM_COLS

SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Fit alt kümesinde öğrenilen alt/üst yüzdeliklere göre sütun bazlı kırpma."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.nanpercentile(X, 100 * self.lower, axis=0)
        self.upper_ = np.nanpercentile(X, 100 * self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_preprocessor(scaler: Literal["standard", "minmax", "robust"] = "standard",
                       clip: bool = False) -> ColumnTransformer:
    """Sayısal: medyan → (kırpma) → scaler; kategorik: en sık → one-hot.

    'unknown' gerçek bir kategori değeri olarak kalır; most_frequent yalnızca
    gerçek NaN'ler için devrededir. Eğitimde görülmeyen kategori sıfır vektör olur.
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if clip:
        num_steps.append(("clip", PercentileClipper(0.01, 0.99)))
    num_steps.append(("scaler", SCALERS[scaler]()))
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", Pipeline(num_steps), NUM_COLS), ("cat", cat, CAT_COLS)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
