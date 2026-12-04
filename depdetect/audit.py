"""Dataset audit: the checks that should come BEFORE any model is trained.

For each dataset it reports size, class balance, duplicates, conflicting
labels, text length, overlap between the dataset's own train/test splits,
and provenance flags (is the original source and licence recorded?).
It can also measure how many texts two datasets share.
"""

from __future__ import annotations

import json
import os

import pandas as pd

from .cleaning import add_key
from .schema import KEY, LABEL, ORIG_SPLIT, TEXT, USER


def audit_dataset(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    """Return a dict of audit numbers and warnings for one dataset."""
    cfg = cfg or {}
    df = add_key(df)
    n = int(len(df))
    pos = int((df[LABEL] == 1).sum())
    nonempty = df[df[KEY] != ""]

    n_empty = n - int(len(nonempty))
    dup_extra = int(nonempty.duplicated(subset=KEY, keep="first").sum())
    labels_per_text = nonempty.groupby(KEY)[LABEL].nunique()
    conflicting = int((labels_per_text > 1).sum())
    words = nonempty[TEXT].str.split().str.len()

    res: dict = {
        "rows": n,
        "positive": pos,
        "negative": n - pos,
        "positive_rate": round(pos / n, 4) if n else 0.0,
        "empty_texts": n_empty,
        "duplicate_extra_rows": dup_extra,
        "duplicate_rate": round(dup_extra / n, 4) if n else 0.0,
        "conflicting_label_texts": conflicting,
        "median_words": float(words.median()) if len(words) else 0.0,
        "p95_words": float(words.quantile(0.95)) if len(words) else 0.0,
        "texts_under_5_words": int((words < 5).sum()),
    }

    if ORIG_SPLIT in df.columns and df[ORIG_SPLIT].nunique() > 1:
        sets = {s: set(g[KEY]) - {""} for s, g in df.groupby(ORIG_SPLIT)}
        names = sorted(sets)
        overlaps = {}
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                overlaps[f"{a} & {b}"] = len(sets[a] & sets[b])
        res["original_split_overlap"] = overlaps

    if USER in df.columns and df[USER].notna().any():
        res["distinct_users"] = int(df[USER].nunique())

    flags = []
    if not cfg.get("original_source"):
        flags.append("original source not recorded: trace this dataset to where it came from")
    lic = str(cfg.get("license_note", "")).strip().lower()
    if lic in ("", "unknown"):
        flags.append("licence unknown: check the ORIGINAL source's terms before publishing")
    res["review_flags"] = flags

    warnings = []
    if res["duplicate_rate"] > 0.01:
        warnings.append(f"{res['duplicate_rate']:.1%} duplicate rows: risk of train/test leakage")
    if conflicting:
        warnings.append(f"{conflicting} texts appear with both labels: label noise")
    if n and not 0.2 <= res["positive_rate"] <= 0.8:
        warnings.append(f"class imbalance: positive rate {res['positive_rate']:.1%}")
    if n and res["texts_under_5_words"] / n > 0.05:
        warnings.append("more than 5% of texts are under 5 words")
    overlaps = res.get("original_split_overlap", {})
    if any(v > 0 for v in overlaps.values()):
        warnings.append(f"the dataset's own splits share texts: {overlaps}")
    res["warnings"] = warnings
    return res


def cross_dataset_overlap(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Matrix of how many normalised texts each pair of datasets shares."""
    keysets = {name: set(add_key(df)[KEY]) - {""} for name, df in dfs.items()}
    names = list(dfs)
    matrix = pd.DataFrame(0, index=names, columns=names, dtype=int)
    for a in names:
        for b in names:
            matrix.loc[a, b] = len(keysets[a] & keysets[b])
    return matrix


def render_markdown(results: dict[str, dict], overlap: pd.DataFrame | None = None) -> str:
    """Human-readable audit report (contains counts only, no post text)."""
    lines = ["# Dataset audit report", ""]
    for name, res in results.items():
        lines += [f"## {name}", ""]
        for key in (
            "rows", "positive", "negative", "positive_rate", "empty_texts",
            "duplicate_extra_rows", "duplicate_rate", "conflicting_label_texts",
            "median_words", "p95_words", "texts_under_5_words",
        ):
            lines.append(f"- {key}: {res[key]}")
        if "distinct_users" in res:
            lines.append(f"- distinct_users: {res['distinct_users']}")
        if "original_split_overlap" in res:
            lines.append(f"- original_split_overlap: {res['original_split_overlap']}")
        lines.append("")
        if res["warnings"]:
            lines.append("**Warnings**")
            lines += [f"- {w}" for w in res["warnings"]]
            lines.append("")
        if res["review_flags"]:
            lines.append("**Needs human review**")
            lines += [f"- {f}" for f in res["review_flags"]]
            lines.append("")
    if overlap is not None and len(overlap) > 1:
        lines += ["## Texts shared between datasets", "", overlap.to_markdown(), ""]
    return "\n".join(lines)


def write_reports(results: dict[str, dict], overlap: pd.DataFrame | None, outdir: str) -> None:
    """Write audit.json and audit.md into outdir."""
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "audit.json"), "w", encoding="utf-8") as f:
        payload = {"datasets": results}
        if overlap is not None:
            payload["cross_dataset_overlap"] = overlap.to_dict()
        json.dump(payload, f, indent=2)
    with open(os.path.join(outdir, "audit.md"), "w", encoding="utf-8") as f:
        f.write(render_markdown(results, overlap))
