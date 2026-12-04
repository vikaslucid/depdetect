"""Metrics, confidence intervals, and within/cross-dataset experiments.

Two experiments:
* within-dataset : train and test on one dataset (leakage-safe split).
* cross-dataset  : train on dataset A, test on dataset B. Texts of B that also
                   occur in A are removed first, so the test is honest.
The gap between the two is the generalisation problem that reviewers care about.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
)

from .baselines import get_model, positive_scores
from .cleaning import add_key
from .schema import KEY, LABEL, TEXT
from .splits import group_split


def compute_metrics(y_true, y_pred, y_score=None) -> dict:
    """Standard binary metrics for the positive class."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    both = len(set(y_true.tolist())) == 2
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": np.nan,
        "pr_auc": np.nan,
    }
    if y_score is not None and both:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    return {k: float(v) for k, v in out.items()}


def bootstrap_f1_ci(y_true, y_pred, n_boot: int = 300, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap confidence interval for F1."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(f1_score(y_true[idx], y_pred[idx], zero_division=0))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def fit_and_evaluate(model_name: str, train: pd.DataFrame, test: pd.DataFrame, seed: int = 0) -> dict:
    """Train on `train`, evaluate on `test`, return a flat dict of results."""
    model = get_model(model_name, seed)
    model.fit(train[TEXT].tolist(), train[LABEL].values)
    X_test = test[TEXT].tolist()
    pred = model.predict(X_test)
    score = positive_scores(model, X_test)
    res = compute_metrics(test[LABEL].values, pred, score)
    lo, hi = bootstrap_f1_ci(test[LABEL].values, pred, seed=seed)
    res.update({"f1_ci_low": lo, "f1_ci_high": hi, "n_train": len(train), "n_test": len(test)})
    return res


def run_within(datasets: dict[str, pd.DataFrame], model_names, test_size=0.2, seed=0) -> pd.DataFrame:
    rows = []
    for name, df in datasets.items():
        train, test = group_split(df, test_size=test_size, seed=seed)
        for m in model_names:
            rows.append({"dataset": name, "model": m, **fit_and_evaluate(m, train, test, seed)})
    return pd.DataFrame(rows)


def run_cross(datasets: dict[str, pd.DataFrame], model_names, seed=0) -> pd.DataFrame:
    rows = []
    for a, train in datasets.items():
        train = add_key(train) if KEY not in train.columns else train
        train_keys = set(train[KEY])
        for b, test in datasets.items():
            if a == b:
                continue
            test = add_key(test) if KEY not in test.columns else test
            kept = test[~test[KEY].isin(train_keys)]
            removed = len(test) - len(kept)
            if kept[LABEL].nunique() < 2 or train[LABEL].nunique() < 2:
                continue
            for m in model_names:
                rows.append({
                    "train_on": a, "test_on": b, "model": m,
                    "test_rows_removed_as_overlap": removed,
                    **fit_and_evaluate(m, train, kept.reset_index(drop=True), seed),
                })
    return pd.DataFrame(rows)
