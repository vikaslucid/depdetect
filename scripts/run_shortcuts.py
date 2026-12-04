"""Step 3: shortcut checks (length, predictive words, near-duplicates).

Run after run_audit.py. Usage:
    python scripts/run_shortcuts.py --out outputs
    python scripts/run_shortcuts.py --synthetic --out outputs_demo   # code test

Writes shortcuts.json and shortcuts.md (numbers and common words only).
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from depdetect.config import load_config  # noqa: E402
from depdetect.pipeline import clean_all, load_all, synthetic_datasets  # noqa: E402
from depdetect.shortcuts import run_shortcut_checks  # noqa: E402
from depdetect.splits import group_split  # noqa: E402


def to_markdown(results: dict) -> str:
    lines = ["# Shortcut checks", ""]
    for name, r in results.items():
        lines += [f"## {name}", ""]
        for label in ("label_0", "label_1"):
            s = r["length_by_class"][label]
            lines.append(f"- length, {label}: median {s['median_words']} words, mean {s['mean_words']}, "
                         f"p90 {s['p90_words']}, under 5 words: {s['share_under_5_words']:.1%}")
        lines.append(f"- length-only AUC on test: {r['length_only_auc_on_test']} (0.5 = length tells nothing)")
        w = r["top_predictive_words"]
        lines.append(f"- top words for POSITIVE class: {', '.join(w['positive_class'])}")
        lines.append(f"- top words for NEGATIVE class: {', '.join(w['negative_class'])}")
        d = r["near_duplicates_within_dataset"]
        lines.append(f"- near-duplicates within dataset (cosine >= {d['threshold']}): "
                     f"{d['rows_with_near_duplicate']} of {d['rows']} rows ({d['share']:.1%})")
        t = r["near_duplicate_leakage_train_to_test"]
        lines.append(f"- test rows with a near-copy in train: {t['test_rows_with_near_duplicate_in_train']} "
                     f"of {t['test_rows']} ({t['share']:.1%}); copy has same label in "
                     f"{t['flagged_rows_where_copy_has_same_label']} of them")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.9, help="cosine similarity for 'near-duplicate'")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.synthetic:
        dfs, _ = synthetic_datasets()
    else:
        cfgs = load_config(args.config)
        if not cfgs:
            sys.exit("No datasets are enabled in the config.")
        dfs = load_all(cfgs)

    cleaned, _ = clean_all(dfs)
    results = {}
    for name, df in cleaned.items():
        train, test = group_split(df, test_size=args.test_size, seed=args.seed)
        results[name] = run_shortcut_checks(train, test, df, args.threshold)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "shortcuts.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    md = to_markdown(results)
    with open(os.path.join(args.out, "shortcuts.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"\nWritten to {args.out}/shortcuts.md and shortcuts.json")


if __name__ == "__main__":
    main()
