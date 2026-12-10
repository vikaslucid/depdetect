"""Per-symptom view of a transfer result on ReDSM5.

ReDSM5 marks each post for nine DSM-5 depressive symptoms (status 1 = present).
The post-level label only says "at least one symptom present". This module asks a
finer question: does a model trained on another corpus rank posts that show a
given symptom above the posts with no present symptom?

Inputs are scores from a model and the post-level labels. Outputs are counts and
AUC values only: no text and no post identifiers leave this module.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SPECIAL_CASE = "SPECIAL_CASE"


def symptom_flags(annotations: pd.DataFrame) -> pd.DataFrame:
    """Return one row per post_id and one boolean column per DSM-5 symptom (True = marked present).

    SPECIAL_CASE is not a DSM-5 symptom and gets no column. Posts without any
    status-1 row get all-False flags. The index is post_id.
    """
    missing = [c for c in ("post_id", "DSM5_symptom", "status") if c not in annotations.columns]
    if missing:
        raise KeyError(f"The annotations file is missing columns {missing}.")
    bad = set(annotations["status"].dropna().unique()) - {0, 1}
    if bad or annotations["status"].isna().any():
        raise ValueError("Unexpected status values (expected only 0 and 1, no blanks).")
    dsm5 = annotations[annotations["DSM5_symptom"] != SPECIAL_CASE]
    symptoms = sorted(dsm5["DSM5_symptom"].unique())
    present = dsm5[dsm5["status"] == 1]
    flags = pd.DataFrame(False, index=pd.Index(sorted(annotations["post_id"].unique()), name="post_id"),
                         columns=symptoms)
    for sym, ids in present.groupby("DSM5_symptom")["post_id"]:
        flags.loc[list(ids), sym] = True
    return flags


def _auc(y_true: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, score))


def symptom_table(scores, pred, label, flags: pd.DataFrame, min_n: int = 10,
                  n_boot: int = 300, seed: int = 0) -> pd.DataFrame:
    """Per-symptom scores against the negative posts.

    scores   model scores for the positive class (higher = more depression-like)
    pred     the model's 0/1 decisions at its default threshold
    label    post-level label (1 = at least one DSM-5 symptom present)
    flags    boolean frame, one row per post in the same order, one column per symptom

    For each symptom: n_present (posts with the symptom), auc_vs_negatives (AUC of
    those posts against all negative posts, with a bootstrap 95% interval),
    and detected_rate (share of those posts the model calls positive). The first
    row, "any_symptom", is the overall post-level result. Symptoms with fewer than
    min_n posts get no AUC.
    """
    scores = np.asarray(scores, dtype=float)
    pred = np.asarray(pred, dtype=int)
    label = np.asarray(label, dtype=int)
    if not (len(scores) == len(pred) == len(label) == len(flags)):
        raise ValueError("scores, pred, label and flags must have the same length.")
    rng = np.random.default_rng(seed)
    neg = label == 0
    rows = []
    groups = [("any_symptom", label == 1)] + [(s, flags[s].to_numpy(bool) & (label == 1)) for s in flags.columns]
    for name, mask in groups:
        n_present = int(mask.sum())
        keep = mask | neg
        row = {"symptom": name, "n_present": n_present, "n_negative": int(neg.sum()),
               "detected_rate": round(float(pred[mask].mean()), 3) if n_present else float("nan"),
               "auc_vs_negatives": float("nan"), "auc_ci_low": float("nan"), "auc_ci_high": float("nan")}
        if n_present >= min_n and neg.sum() >= min_n:
            y, s = mask[keep].astype(int), scores[keep]
            row["auc_vs_negatives"] = round(_auc(y, s), 3)
            boots = []
            for _ in range(n_boot):
                idx = rng.integers(0, len(y), len(y))
                a = _auc(y[idx], s[idx])
                if not np.isnan(a):
                    boots.append(a)
            if boots:
                row["auc_ci_low"], row["auc_ci_high"] = (round(float(v), 3) for v in np.percentile(boots, [2.5, 97.5]))
        rows.append(row)
    return pd.DataFrame(rows)
