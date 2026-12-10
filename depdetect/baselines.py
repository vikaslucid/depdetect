"""Simple, transparent baseline models.

A paper should show that a complicated model beats these before it claims
anything. Three baselines:

* majority  : always predicts the most common class (the accuracy floor).
* keyword   : predicts positive if the text contains a mood-related keyword
              stem. A diagnostic: if this scores high, the dataset's label
              is mostly keyword leakage (the label was probably built from
              the same words), not a harder signal.
* tfidf_lr  : TF-IDF word features + logistic regression.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

DEFAULT_KEYWORDS = ("depress", "hopeless", "worthless", "empty", "sad", "lonely")


class KeywordBaseline(BaseEstimator, ClassifierMixin):
    """Predicts 1 when any keyword stem appears in the text. No training."""

    def __init__(self, keywords=DEFAULT_KEYWORDS):
        self.keywords = keywords

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X):
        """Number of keyword matches; usable as a ranking score for AUC."""
        return np.array([sum(k in str(t).lower() for k in self.keywords) for t in X], dtype=float)

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def make_tfidf_lr(seed: int = 0) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000,
                                      sublinear_tf=True, strip_accents="unicode")),
            ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000,
                                       solver="liblinear", random_state=seed)),
        ]
    )


def get_model(name: str, seed: int = 0):
    """Return a fresh, untrained model by name."""
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "keyword":
        return KeywordBaseline()
    if name == "tfidf_lr":
        return make_tfidf_lr(seed)
    if name == "minilm_lr":
        from .embeddings import make_minilm_lr  # lazy: needs sentence-transformers
        return make_minilm_lr(seed)
    if name == "finetuned":
        from .finetune import make_finetuned  # lazy: needs torch and transformers
        return make_finetuned(seed)
    raise ValueError(f"Unknown model '{name}'. Choose from: majority, keyword, tfidf_lr, minilm_lr, finetuned.")


# minilm_lr and finetuned are deliberately not listed here: they need a model download, so they are opt-in.
MODEL_NAMES = ("majority", "keyword", "tfidf_lr")


def positive_scores(model, X) -> np.ndarray:
    """Return a continuous score for the positive class, or hard predictions."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.shape[1] == 2:
            return proba[:, 1]
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=float)
    return np.asarray(model.predict(X), dtype=float)
