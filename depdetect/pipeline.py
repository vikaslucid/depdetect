"""Glue between configuration, loading and cleaning, shared by both scripts."""

from __future__ import annotations

import pandas as pd

from .cleaning import deduplicate
from .loading import load_dataset_from_config
from .synthetic import make_synthetic


def load_all(cfgs: list[dict]) -> dict[str, pd.DataFrame]:
    """Load every enabled dataset (raw: duplicates still present)."""
    return {cfg["name"]: load_dataset_from_config(cfg) for cfg in cfgs}


def synthetic_datasets() -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Two artificial datasets with different vocabularies, for a code-only demo."""
    dfs = {
        "synthA": make_synthetic(n=500, seed=1, name="synthA"),
        "synthB": make_synthetic(n=500, seed=2, alt_vocab=True, name="synthB"),
    }
    cfgs = [{"name": n, "original_source": "artificial", "license_note": "none (artificial)"} for n in dfs]
    return dfs, cfgs


def clean_all(dfs: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """De-duplicate each dataset; return cleaned frames and cleaning statistics."""
    cleaned, stats = {}, {}
    for name, df in dfs.items():
        cleaned[name], stats[name] = deduplicate(df)
    return cleaned, stats
