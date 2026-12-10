"""Load a dataset (Hugging Face or local CSV) into the standard schema.

The important safety feature is `map_labels`: every raw label value must be
listed in the config as positive or negative. If the dataset contains a value
we did not expect, the code stops instead of silently mislabelling rows.
"""

from __future__ import annotations

import pandas as pd

from .schema import LABEL, ORIG_SPLIT, SOURCE, TEXT, USER


class LabelMappingError(ValueError):
    """Raised when raw labels cannot be mapped to 0/1 unambiguously."""


def map_labels(values, positive, negative) -> list[int]:
    """Map raw label values to 1 (positive) or 0 (negative), strictly."""
    pos, neg = set(positive), set(negative)
    overlap = pos & neg
    if overlap:
        raise LabelMappingError(f"Values listed as both positive and negative: {sorted(map(str, overlap))}")
    out: list[int] = []
    unknown = set()
    for v in values:
        if v in pos:
            out.append(1)
        elif v in neg:
            out.append(0)
        else:
            unknown.add(v)
            out.append(-1)
    if unknown:
        raise LabelMappingError(
            f"Unmapped label values {sorted(map(str, unknown))}. "
            "Add them to positive_values or negative_values in the config."
        )
    return out


def standardise(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Convert a raw DataFrame into the standard columns using the config."""
    text_col, label_col = cfg["text_column"], cfg["label_column"]
    missing = [c for c in (text_col, label_col) if c not in raw.columns]
    if missing:
        raise KeyError(
            f"Columns {missing} not found in dataset '{cfg['name']}'. "
            f"Available columns: {list(raw.columns)}. Run scripts/inspect_dataset.py and fix the config."
        )
    excluded = set(cfg.get("exclude_values", []) or [])
    if excluded:  # rows whose label is deliberately left out (for example a borderline class)
        raw = raw[~raw[label_col].isin(excluded)]
    raw = raw.reset_index(drop=True)
    out = pd.DataFrame(
        {
            TEXT: raw[text_col].fillna("").astype(str),
            LABEL: map_labels(raw[label_col].tolist(), cfg["positive_values"], cfg["negative_values"]),
            SOURCE: cfg["name"],
        }
    )
    user_col = cfg.get("user_column")
    out[USER] = raw[user_col].astype(str) if user_col else pd.NA
    out[ORIG_SPLIT] = raw[ORIG_SPLIT] if ORIG_SPLIT in raw.columns else "all"
    return out


def load_hf(cfg: dict) -> pd.DataFrame:
    """Download a Hugging Face dataset and concatenate its splits.

    The original split name is kept so the audit can check whether the
    dataset's own train and test splits overlap.
    """
    from datasets import load_dataset  # imported lazily: tests do not need it

    ds = load_dataset(cfg["hf_id"], cfg.get("hf_config"))
    frames = []
    for split_name, split in ds.items():
        frame = split.to_pandas()
        frame[ORIG_SPLIT] = split_name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def load_csv(cfg: dict) -> pd.DataFrame:
    """Load a local CSV (for example a questionnaire dataset you downloaded)."""
    frame = pd.read_csv(cfg["path"])
    if ORIG_SPLIT not in frame.columns:
        frame[ORIG_SPLIT] = "all"
    return frame


def load_dataset_from_config(cfg: dict) -> pd.DataFrame:
    """Load and standardise one dataset described by a config entry."""
    source = cfg["source"]
    if source == "hf":
        raw = load_hf(cfg)
    elif source == "csv":
        raw = load_csv(cfg)
    elif source == "redsm5":
        from .redsm5 import load_redsm5  # gated local files: posts + annotations -> one label per post
        raw = load_redsm5(cfg)
    else:
        raise ValueError(f"Unknown source '{source}' for dataset '{cfg['name']}' (use 'hf', 'csv' or 'redsm5').")
    return standardise(raw, cfg)
