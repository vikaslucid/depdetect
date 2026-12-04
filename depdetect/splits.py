"""Leakage-aware train/test splitting.

Rule: rows that belong together must never be split apart.
* If the dataset has a user id, all posts by one user stay on the same side,
  because a model can otherwise recognise a person's writing style.
* If there is no user id, rows with identical text share a group. After
  de-duplication this is equivalent to a random split, so near-duplicates
  (reworded copies) can still remain. This is a limitation to state in a paper.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .cleaning import add_key
from .schema import KEY, LABEL, USER


def _groups(df: pd.DataFrame):
    if USER in df.columns and df[USER].notna().all():
        return df[USER].astype(str).values
    return df[KEY].values


def assert_no_group_overlap(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Raise if any group appears on both sides of a split."""
    shared = set(_groups(train)) & set(_groups(test))
    if shared:
        raise AssertionError(f"{len(shared)} groups appear in both train and test")


def group_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 0, max_tries: int = 25):
    """Split into (train, test) with no shared groups and both classes on each side."""
    df = add_key(df) if KEY not in df.columns else df
    groups = _groups(df)
    for attempt in range(max_tries):
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed + attempt)
        tr, te = next(splitter.split(df, df[LABEL], groups))
        train, test = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
        if train[LABEL].nunique() == 2 and test[LABEL].nunique() == 2:
            assert_no_group_overlap(train, test)
            return train, test
    raise ValueError("Could not build a split with both classes on each side; the dataset may be too small or too imbalanced.")
