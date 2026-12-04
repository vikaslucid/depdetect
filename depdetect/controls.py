"""Controlled experiments: how much of a score is a shortcut?

The shortcut checks (shortcuts.py) *measure* possible shortcuts. This module
*removes* them and re-runs the same model, so the drop in score is the
evidence. Conditions:

1. original            : the dataset as it is.
2. length_matched      : keep only texts whose length distribution is the same
                         in both classes (equal numbers per length bin).
   size_matched_random : a random, class-balanced sample of the same size as 2.
                         Compare 2 with this: the gap is the effect of length
                         alone, with training-set size held equal.
3. artefacts_removed   : delete web/markup tokens ("quot", "com", "twitter"...).
4. matched_and_stripped: 2 and 3 together.
5. top_k_words_removed : delete the 2k words most predictive of the label (found
                         on the training part only, then removed from train AND
                         test). A drop shows the model depends on a few words.

If the score barely changes, the model is not relying on that shortcut. If it
collapses, the headline score was measuring the shortcut, not the condition.

Note: the artefact list below was written after reading a shortcut report, so
condition 3 is informed by the data. Condition 5 is not (it is data-driven).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .cleaning import add_key
from .evaluation import fit_and_evaluate
from .schema import KEY, LABEL, TEXT
from .shortcuts import length_only_auc, top_predictive_words
from .splits import group_split

# Web and markup leftovers: HTML escapes, URL pieces, a platform name.
ARTEFACT_TOKENS = ("quot", "amp", "lt", "gt", "nbsp", "http", "https", "www", "com", "org", "co", "twitter")


def mask_tokens(df: pd.DataFrame, tokens) -> pd.DataFrame:
    """Return a copy with whole-word, case-insensitive matches of `tokens` removed."""
    out = df.copy()
    tokens = [t for t in tokens if t]
    if not tokens:
        return out
    pattern = r"\b(?:" + "|".join(re.escape(t) for t in tokens) + r")\b"
    out[TEXT] = out[TEXT].str.replace(pattern, " ", flags=re.IGNORECASE, regex=True)
    out[TEXT] = out[TEXT].str.replace(r"\s+", " ", regex=True).str.strip()
    return out


def length_matched(df: pd.DataFrame, n_bins: int = 10, seed: int = 0) -> pd.DataFrame:
    """Down-sample so both classes have the same number of texts in every length bin."""
    words = df[TEXT].str.split().str.len().fillna(0)
    bins = pd.qcut(words.rank(method="first"), n_bins, labels=False)
    rng = np.random.default_rng(seed)
    keep = []
    for b in sorted(bins.unique()):
        idx = df.index[bins == b]
        pos = [i for i in idx if df.at[i, LABEL] == 1]
        neg = [i for i in idx if df.at[i, LABEL] == 0]
        n = min(len(pos), len(neg))
        if n == 0:
            continue
        keep += list(rng.choice(pos, n, replace=False)) + list(rng.choice(neg, n, replace=False))
    return df.loc[sorted(keep)].reset_index(drop=True)


def _row(condition: str, train: pd.DataFrame, test: pd.DataFrame, model_name: str, seed: int) -> dict:
    res = fit_and_evaluate(model_name, train, test, seed)
    both = pd.concat([train, test])
    return {
        "condition": condition,
        "n_total": len(both),
        "positive_rate": round(float(both[LABEL].mean()), 3),
        "f1": res["f1"], "f1_ci_low": res["f1_ci_low"], "f1_ci_high": res["f1_ci_high"],
        "roc_auc": res["roc_auc"],
        "length_only_auc": length_only_auc(train, test),
    }


def run_controls(df: pd.DataFrame, seed: int = 0, model_name: str = "tfidf_lr", ks=(10, 25, 50),
                 n_bins: int = 10, min_df: int = 20, tokens=ARTEFACT_TOKENS) -> pd.DataFrame:
    """Run all conditions on one cleaned dataset and return one row per condition."""
    df = add_key(df) if KEY not in df.columns else df
    rows = []

    train0, test0 = group_split(df, seed=seed)
    rows.append(_row("original", train0, test0, model_name, seed))

    matched = length_matched(df, n_bins, seed)
    if matched[LABEL].nunique() == 2 and len(matched) >= 40:
        tr, te = group_split(matched, seed=seed)
        rows.append(_row("length_matched", tr, te, model_name, seed))

    if matched[LABEL].nunique() == 2 and len(matched) >= 40:
        # Same size and class balance as the length-matched set, but chosen at
        # random. Separates "less training data" from "length removed".
        per_class = min(len(matched) // 2, int(df[LABEL].value_counts().min()))
        rand = df.groupby(LABEL, group_keys=False).sample(n=per_class, random_state=seed).reset_index(drop=True)
        tr, te = group_split(rand, seed=seed)
        rows.append(_row("size_matched_random", tr, te, model_name, seed))

    stripped = mask_tokens(df, tokens)
    tr, te = group_split(stripped, seed=seed)
    rows.append(_row("artefacts_removed", tr, te, model_name, seed))

    if matched[LABEL].nunique() == 2 and len(matched) >= 40:
        both = mask_tokens(matched, tokens)
        tr, te = group_split(both, seed=seed)
        rows.append(_row("matched_and_stripped", tr, te, model_name, seed))

    for k in ks:
        words = top_predictive_words(train0, k=k, min_df=min_df)
        drop = words["positive_class"] + words["negative_class"]
        name = f"top_{k}_per_class_words_removed"
        try:
            rows.append(_row(name, mask_tokens(train0, drop), mask_tokens(test0, drop), model_name, seed))
        except ValueError:
            # Removing the words left no vocabulary: nothing is left to learn from.
            rows.append({"condition": name, "n_total": len(df), "positive_rate": round(float(df[LABEL].mean()), 3),
                         "f1": float("nan"), "f1_ci_low": float("nan"), "f1_ci_high": float("nan"),
                         "roc_auc": float("nan"), "length_only_auc": float("nan")})
    return pd.DataFrame(rows)


def run_controls_multiseed(df: pd.DataFrame, seeds=(0, 1, 2, 3, 4), **kwargs):
    """Repeat `run_controls` over several seeds (the seed changes the split and the sampling).

    Returns (per_seed, summary). `summary` has, for each condition, the mean and
    standard deviation of F1 and of the change in F1 against the original
    condition *of the same seed* (a paired difference), so a 2-3 point gap can
    be judged against run-to-run noise.
    """
    frames = []
    for seed in seeds:
        t = run_controls(df, seed=seed, **kwargs)
        t["seed"] = seed
        frames.append(t)
    per_seed = pd.concat(frames, ignore_index=True)
    base = per_seed[per_seed["condition"] == "original"].set_index("seed")["f1"]
    per_seed["f1_change_vs_original"] = per_seed["f1"] - per_seed["seed"].map(base)
    summary = per_seed.groupby("condition", sort=False).agg(
        n_seeds=("seed", "nunique"),
        n_total=("n_total", "mean"),
        f1_mean=("f1", "mean"),
        f1_sd=("f1", "std"),
        change_mean=("f1_change_vs_original", "mean"),
        change_sd=("f1_change_vs_original", "std"),
        roc_auc_mean=("roc_auc", "mean"),
        length_only_auc_mean=("length_only_auc", "mean"),
    ).reset_index()
    return per_seed, summary
