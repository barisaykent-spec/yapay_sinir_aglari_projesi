"""Referans modeller (Ödev Bölüm 7). Ön işleme Pipeline içinde, yalnız eğitim kümesinde fit edilir."""
from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .preprocess import build_preprocessor


def make_dummy() -> Pipeline:
    """Sınıf oranını olasılık olarak veren önceden sabitlenmiş strateji (prior)."""
    return Pipeline([("pre", build_preprocessor("standard", clip=False)),
                     ("clf", DummyClassifier(strategy="prior"))])


def make_logreg() -> Pipeline:
    """Sabit kural: StandardScaler + one-hot (unknown ayrı kategori), kırpma yok, C=1."""
    return Pipeline([("pre", build_preprocessor("standard", clip=False)),
                     ("clf", LogisticRegression(C=1.0, max_iter=2000))])
