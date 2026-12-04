"""Artificial data for testing the CODE only.

These sentences are invented templates. They carry no real information about
anyone and must never be used to report results. They let the pipeline be
tested without network access and without touching sensitive data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import LABEL, ORIG_SPLIT, SOURCE, TEXT, USER

_POS = ["feeling low and tired", "nothing feels worth doing", "cannot sleep and feel empty", "everything seems heavy"]
_NEG = ["enjoyed the football match", "cooked pasta for dinner", "finished the assignment early", "walked in the park today"]
_NEUTRAL = ["today", "this week", "again", "with friends", "at home", "after class"]
_POS_ALT = ["so sad lately", "lost all interest", "worn out every day", "hopeless about exams"]
_NEG_ALT = ["great trip to the hills", "watched a good film", "practised guitar", "baked a cake"]


def make_synthetic(n: int = 400, seed: int = 0, positive_rate: float = 0.4, duplicate_rate: float = 0.05,
                   alt_vocab: bool = False, with_users: bool = False, name: str = "synthetic") -> pd.DataFrame:
    """Create an artificial dataset in the standard schema.

    * alt_vocab=True uses different words, to simulate a second dataset whose
      vocabulary differs from the first (cross-dataset shift).
    * duplicate_rate injects exact copies, to test the audit and cleaning.
    * one deliberately conflicting pair (same text, both labels) is injected.
    """
    rng = np.random.default_rng(seed)
    pos_pool, neg_pool = (_POS_ALT, _NEG_ALT) if alt_vocab else (_POS, _NEG)
    texts, labels = [], []
    for i in range(n):
        label = int(rng.random() < positive_rate)
        base = rng.choice(pos_pool if label else neg_pool)
        extra = " ".join(rng.choice(_NEUTRAL, size=2, replace=False))
        texts.append(f"{base} {extra} {i}")
        labels.append(label)
    n_dup = int(n * duplicate_rate)
    for j in range(n_dup):
        texts.append(texts[j])
        labels.append(labels[j])
    texts += ["identical sentence with two labels"] * 2
    labels += [0, 1]
    m = len(texts)
    df = pd.DataFrame({TEXT: texts, LABEL: labels, SOURCE: name})
    df[USER] = [f"u{k % 60}" for k in range(m)] if with_users else pd.NA
    split = rng.choice(["train", "test"], size=m, p=[0.8, 0.2])
    df[ORIG_SPLIT] = split
    return df
