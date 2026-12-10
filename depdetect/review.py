"""Helpers for the qualitative check (reading a few of the model's mistakes).

Kept in the package, not in the scripts, so the category list and the selection rule are
tested and shared by the picking script and the summary script. Contains no data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import LABEL

CATEGORIES = {
    "A": "about someone else (friend, partner, family member)",
    "B": "own low mood or stress that reads as ordinary sadness, not a DSM-5 symptom",
    "C": "another mental-health topic (anxiety, ADHD, trauma, addiction, ...)",
    "D": "advice or information request, or general discussion about depression",
    "E": "everyday content with no distress",
    "F": "looks like a missed positive (the negative label seems too strict or wrong)",
    "G": "cannot tell",
}


def select_false_positives(target: pd.DataFrame, pred: np.ndarray, n: int, seed: int) -> pd.DataFrame:
    """Negative-labelled rows predicted positive; a reproducible random sample of at most n."""
    fp = target[(target[LABEL].values == 0) & (pred == 1)]
    return fp.sample(n=min(n, len(fp)), random_state=seed) if len(fp) else fp


def summarise_tally(tally: pd.DataFrame) -> pd.DataFrame:
    """Count the category letters in a filled tally sheet (columns: item, category)."""
    cats = tally["category"].fillna("").astype(str).str.strip().str.upper()
    unknown = sorted(set(cats[cats != ""]) - set(CATEGORIES))
    if unknown:
        raise ValueError(f"Unknown category letters: {unknown}. Use only {sorted(CATEGORIES)}.")
    counts = cats[cats != ""].value_counts()
    out = pd.DataFrame({"category": list(CATEGORIES), "meaning": list(CATEGORIES.values())})
    out["count"] = out["category"].map(counts).fillna(0).astype(int)
    out["share"] = (out["count"] / max(int(counts.sum()), 1)).round(2)
    return out


def agreement(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Agreement between two filled tally sheets (columns item, category).

    Only items rated by both raters count. Returns the number of items compared, exact
    agreements, percent agreement and Cohen's kappa (chance-corrected; 1 = perfect,
    0 = no better than chance), plus the item numbers where the raters differ.
    """
    def clean(df):
        s = df.set_index("item")["category"].fillna("").astype(str).str.strip().str.upper()
        return s[s != ""]

    ra, rb = clean(a), clean(b)
    unknown = [c for c in set(ra) | set(rb) if c not in CATEGORIES]
    if unknown:
        raise ValueError(f"Unknown category letters: {sorted(unknown)}. Use only {sorted(CATEGORIES)}.")
    items = sorted(set(ra.index) & set(rb.index))
    if not items:
        raise ValueError("No items rated by both raters.")
    x, y = ra.loc[items], rb.loc[items]
    n = len(items)
    agree = int((x == y).sum())
    po = agree / n
    pe = sum((x == c).mean() * (y == c).mean() for c in CATEGORIES)
    kappa = float("nan") if pe >= 1 else (po - pe) / (1 - pe)
    return {"n": n, "agree": agree, "percent": round(po, 3), "kappa": round(kappa, 2),
            "differ_items": [int(i) for i in items if x.loc[i] != y.loc[i]]}
