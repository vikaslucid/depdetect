"""Text normalisation and de-duplication.

Why this matters: many public depression datasets on Hugging Face are copies
of Kaggle uploads, and copies often contain repeated posts. If the same post
lands in both the training and the test set, the reported accuracy is inflated.
This module finds those repeats so they can be removed or at least counted.
"""

from __future__ import annotations

import re

import pandas as pd

from .schema import KEY, LABEL, TEXT

_WS = re.compile(r"\s+")
_URL = re.compile(r"https?://\S+|www\.\S+")
_PUNCT = re.compile(r"[^\w\s]")


def normalise_text(text) -> str:
    """Canonical form used ONLY to detect duplicates (never fed to a model)."""
    if not isinstance(text, str):
        return ""
    t = text.lower()
    t = _URL.sub(" ", t)
    t = _PUNCT.sub(" ", t)
    return _WS.sub(" ", t).strip()


def add_key(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with the KEY column (normalised text) added."""
    out = df.copy()
    out[KEY] = out[TEXT].map(normalise_text)
    return out


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove empty rows, conflicting duplicates and exact duplicates.

    * Empty text rows are dropped.
    * A text that appears with BOTH labels is label noise, so every copy of it
      is dropped (we cannot know which label is right).
    * Remaining exact duplicates keep their first occurrence only.

    Returns the cleaned frame and a dict of counts for the report.
    """
    df = add_key(df) if KEY not in df.columns else df.copy()
    stats: dict = {"rows_in": int(len(df))}

    empty = df[KEY] == ""
    stats["dropped_empty"] = int(empty.sum())
    df = df[~empty]

    label_counts = df.groupby(KEY)[LABEL].nunique()
    conflict_keys = set(label_counts[label_counts > 1].index)
    conflict_mask = df[KEY].isin(conflict_keys)
    stats["conflicting_texts"] = len(conflict_keys)
    stats["dropped_conflicting_rows"] = int(conflict_mask.sum())
    df = df[~conflict_mask]

    before = len(df)
    df = df.drop_duplicates(subset=KEY, keep="first")
    stats["dropped_duplicates"] = int(before - len(df))
    stats["rows_out"] = int(len(df))
    return df.reset_index(drop=True), stats
