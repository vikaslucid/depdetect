"""Shortcut checks: is a model learning the topic, or an accident of the data?

A high score on a depression dataset can come from shortcuts that have nothing
to do with depression. This module measures three of them:

1. Length: does one class simply write longer or shorter texts?
2. Words: which words predict each class? (Subreddit names, moderator phrases
   and boilerplate show up here immediately.)
3. Near-duplicates: reworded copies of the same post. The exact-duplicate
   check misses these, and if copies sit on both sides of a split the test
   score is inflated.

Outputs are counts, scores and common words only, never post text.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .schema import LABEL, TEXT


def _word_counts(df: pd.DataFrame) -> pd.Series:
    return df[TEXT].str.split().str.len().fillna(0)


def length_report(df: pd.DataFrame) -> dict:
    """Word-count summary for each class, plus the share of very short texts."""
    words = _word_counts(df)
    out: dict = {}
    for label in (0, 1):
        w = words[df[LABEL] == label]
        out[f"label_{label}"] = {
            "n": int(len(w)),
            "median_words": float(w.median()) if len(w) else 0.0,
            "mean_words": round(float(w.mean()), 2) if len(w) else 0.0,
            "p90_words": float(w.quantile(0.9)) if len(w) else 0.0,
            "share_under_5_words": round(float((w < 5).mean()), 4) if len(w) else 0.0,
        }
    return out


def length_only_auc(train: pd.DataFrame, test: pd.DataFrame) -> float:
    """ROC AUC of a model that sees ONLY the log word count.

    About 0.5 means length tells nothing. Far from 0.5 (in either direction)
    means length alone separates the classes, which is a shortcut.
    """
    def feats(d: pd.DataFrame) -> np.ndarray:
        return np.log1p(_word_counts(d).values).reshape(-1, 1)

    clf = LogisticRegression(max_iter=1000).fit(feats(train), train[LABEL].values)
    score = clf.predict_proba(feats(test))[:, 1]
    return float(roc_auc_score(test[LABEL].values, score))


def top_predictive_words(train: pd.DataFrame, k: int = 15, min_df: int = 20) -> dict:
    """The words a linear model finds most predictive for each class.

    `min_df` keeps only words that occur in at least that many texts, so rare
    names or personal details never appear in the output.
    """
    vec = TfidfVectorizer(min_df=min_df, strip_accents="unicode", sublinear_tf=True)
    X = vec.fit_transform(train[TEXT])
    if X.shape[1] == 0:
        return {"positive_class": [], "negative_class": [], "vocabulary_size": 0}
    clf = LogisticRegression(max_iter=1000, solver="liblinear", class_weight="balanced")
    clf.fit(X, train[LABEL].values)
    words = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    k = min(k, len(words))
    return {
        "positive_class": words[order[-k:]][::-1].tolist(),
        "negative_class": words[order[:k]].tolist(),
        "vocabulary_size": int(len(words)),
    }


def near_duplicate_leakage(train: pd.DataFrame, test: pd.DataFrame,
                           threshold: float = 0.9, chunk: int = 500) -> dict:
    """How many test texts have a near-copy in the training set?

    Uses TF-IDF cosine similarity. A high share means the test score is
    inflated, because the model has effectively seen those posts.
    """
    # Fit the similarity vocabulary on train AND test texts (no labels used), so
    # words that appear only in a test text still count. Fitting on train alone
    # would ignore them and make unlike texts look like copies.
    vec = TfidfVectorizer(sublinear_tf=True, strip_accents="unicode")
    vec.fit(pd.concat([train[TEXT], test[TEXT]], ignore_index=True))
    Xtr = vec.transform(train[TEXT])
    Xte = vec.transform(test[TEXT])
    n = Xte.shape[0]
    max_sim = np.zeros(n)
    nearest_label = np.full(n, -1)
    train_labels = train[LABEL].values
    for start in range(0, n, chunk):
        block = (Xte[start:start + chunk] @ Xtr.T).toarray()
        if block.shape[1] == 0:
            continue
        idx = block.argmax(axis=1)
        max_sim[start:start + chunk] = block[np.arange(block.shape[0]), idx]
        nearest_label[start:start + chunk] = train_labels[idx]
    flagged = max_sim >= threshold
    n_flagged = int(flagged.sum())
    same = int((nearest_label[flagged] == test[LABEL].values[flagged]).sum()) if n_flagged else 0
    return {
        "threshold": threshold,
        "test_rows": int(n),
        "test_rows_with_near_duplicate_in_train": n_flagged,
        "share": round(n_flagged / n, 4) if n else 0.0,
        "flagged_rows_where_copy_has_same_label": same,
    }


def near_duplicate_rows_within(df: pd.DataFrame, threshold: float = 0.9, chunk: int = 500) -> dict:
    """How many rows have a near-copy somewhere else in the same dataset?"""
    vec = TfidfVectorizer(sublinear_tf=True, strip_accents="unicode")
    X = vec.fit_transform(df[TEXT])
    n = X.shape[0]
    has_copy = np.zeros(n, dtype=bool)
    for start in range(0, n, chunk):
        block = (X[start:start + chunk] @ X.T).toarray()
        rows = np.arange(block.shape[0])
        block[rows, start + rows] = 0.0  # ignore a text's similarity to itself
        has_copy[start:start + chunk] = block.max(axis=1) >= threshold
    return {"threshold": threshold, "rows": int(n), "rows_with_near_duplicate": int(has_copy.sum()),
            "share": round(float(has_copy.mean()), 4) if n else 0.0}


def run_shortcut_checks(train: pd.DataFrame, test: pd.DataFrame, full: pd.DataFrame,
                        threshold: float = 0.9) -> dict:
    """Run all checks and return one dict for the report."""
    return {
        "length_by_class": length_report(full),
        "length_only_auc_on_test": round(length_only_auc(train, test), 4),
        "top_predictive_words": top_predictive_words(train),
        "near_duplicates_within_dataset": near_duplicate_rows_within(full, threshold),
        "near_duplicate_leakage_train_to_test": near_duplicate_leakage(train, test, threshold),
    }
