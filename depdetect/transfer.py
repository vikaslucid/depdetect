"""Cross-dataset transfer: does a score on dataset A survive on dataset B?

Dataset B should be built differently from A (different platform window,
labelling method or annotators). Conditions, repeated over several seeds:

* source_full -> target            train on all of A, test on B (rows of B that also occur in A are removed first)
* source_length_matched -> target  same, but A is length-matched first (see controls.py)
* target_within                    train and test inside B with a leakage-safe split (reference ceiling)
* target_full -> source            the reverse direction
Fixed references on B: majority and keyword baselines, and a length-only model.

Outputs are rates and scores only; no text is stored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .baselines import get_model, positive_scores
from .cleaning import add_key
from .controls import length_matched
from .evaluation import compute_metrics, fit_and_evaluate
from .schema import KEY, LABEL, TEXT
from .shortcuts import length_only_auc
from .splits import group_split

METRIC_COLS = ["f1", "balanced_accuracy", "roc_auc", "precision", "recall", "pred_positive_rate", "test_positive_rate"]


def _result(condition: str, seed, res: dict, test: pd.DataFrame, pred_rate: float) -> dict:
    return {"condition": condition, "seed": seed, "n_train": res.get("n_train"), "n_test": len(test),
            "f1": res["f1"], "balanced_accuracy": res["balanced_accuracy"], "roc_auc": res["roc_auc"],
            "precision": res["precision"], "recall": res["recall"],
            "pred_positive_rate": pred_rate, "test_positive_rate": float(test[LABEL].mean())}


def _eval(condition, seed, train, test, model_name):
    model = get_model(model_name, seed)
    model.fit(train[TEXT].tolist(), train[LABEL].values)
    X = test[TEXT].tolist()
    pred = np.asarray(model.predict(X))
    res = compute_metrics(test[LABEL].values, pred, positive_scores(model, X))
    res["n_train"] = len(train)
    return _result(condition, seed, res, test, float(pred.mean()))


def remove_overlap(source: pd.DataFrame, target: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop target rows whose normalised text also occurs in the source."""
    source = add_key(source) if KEY not in source.columns else source
    target = add_key(target) if KEY not in target.columns else target
    kept = target[~target[KEY].isin(set(source[KEY]))].reset_index(drop=True)
    return kept, len(target) - len(kept)


def run_transfer(source: pd.DataFrame, target: pd.DataFrame, seeds=(0, 1, 2, 3, 4),
                 model_name: str = "tfidf_lr", n_bins: int = 10):
    """Return (per_run, summary, info). All inputs must already be cleaned."""
    tgt, removed = remove_overlap(source, target)
    src, _ = remove_overlap(target, source)
    if tgt[LABEL].nunique() < 2 or source[LABEL].nunique() < 2:
        raise ValueError("Both datasets need both classes after cleaning.")
    rows = []
    for seed in seeds:
        rows.append(_eval("source_full -> target", seed, source, tgt, model_name))
        matched = length_matched(source, n_bins=n_bins, seed=seed)
        if matched[LABEL].nunique() == 2 and len(matched) >= 40:
            rows.append(_eval("source_length_matched -> target", seed, matched, tgt, model_name))
        tr, te = group_split(tgt, seed=seed)
        rows.append(_eval("target_within (reference)", seed, tr, te, model_name))
        rows.append(_eval("target_full -> source", seed, tgt, src, model_name))
    for ref in ("majority", "keyword"):
        res = fit_and_evaluate(ref, source, tgt, seed=0)
        model = get_model(ref).fit(source[TEXT].tolist(), source[LABEL].values)
        rate = float(np.asarray(model.predict(tgt[TEXT].tolist())).mean())
        rows.append(_result(f"baseline_{ref} on target", 0, res, tgt, rate))
    per_run = pd.DataFrame(rows)

    summary = (per_run.groupby("condition", sort=False)[METRIC_COLS]
               .agg(["mean", "std"]).round(3))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    info = {
        "source_rows": len(source), "target_rows": len(target), "target_rows_after_overlap_removal": len(tgt),
        "target_rows_removed_as_overlap": removed,
        "source_positive_rate": round(float(source[LABEL].mean()), 3),
        "target_positive_rate": round(float(tgt[LABEL].mean()), 3),
        "length_only_auc_source_to_target": round(length_only_auc(source, tgt), 3),
        "length_only_auc_within_target": round(length_only_auc(*group_split(tgt, seed=0)), 3),
    }
    return per_run, summary, info
