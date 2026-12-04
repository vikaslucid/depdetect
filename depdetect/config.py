"""Read and validate the dataset configuration file (YAML)."""

from __future__ import annotations

import yaml

_REQUIRED = ("name", "source", "text_column", "label_column", "positive_values", "negative_values")


def load_config(path: str) -> list[dict]:
    """Return the list of ENABLED dataset entries, validated.

    A dataset whose schema has not been checked yet should stay `enabled: false`.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    entries = data.get("datasets", [])
    enabled = []
    for entry in entries:
        if not entry.get("enabled", False):
            continue
        missing = [k for k in _REQUIRED if k not in entry]
        if missing:
            raise ValueError(f"Dataset '{entry.get('name', '?')}' is missing config keys: {missing}")
        if entry["source"] == "hf" and "hf_id" not in entry:
            raise ValueError(f"Dataset '{entry['name']}' has source 'hf' but no hf_id.")
        if entry["source"] == "csv" and "path" not in entry:
            raise ValueError(f"Dataset '{entry['name']}' has source 'csv' but no path.")
        enabled.append(entry)
    return enabled
