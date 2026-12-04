"""Step 2: clean the data, then run baselines within and across datasets.

Usage:
    python scripts/run_baselines.py --config configs/datasets.yaml --out outputs
    python scripts/run_baselines.py --synthetic --out outputs_demo   # code test, no network
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from depdetect.baselines import MODEL_NAMES  # noqa: E402
from depdetect.config import load_config  # noqa: E402
from depdetect.evaluation import run_cross, run_within  # noqa: E402
from depdetect.pipeline import clean_all, load_all, synthetic_datasets  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--synthetic", action="store_true", help="use artificial data (tests the code only)")
    ap.add_argument("--models", nargs="+", default=list(MODEL_NAMES))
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

    cleaned, stats = clean_all(dfs)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "cleaning_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    within = run_within(cleaned, args.models, test_size=args.test_size, seed=args.seed)
    within.to_csv(os.path.join(args.out, "results_within.csv"), index=False)
    cross = run_cross(cleaned, args.models, seed=args.seed)
    cross.to_csv(os.path.join(args.out, "results_cross.csv"), index=False)

    cols = ["dataset", "model", "f1", "f1_ci_low", "f1_ci_high", "balanced_accuracy", "roc_auc"]
    print("\nWITHIN-dataset (leakage-safe split):")
    print(within[cols].round(3).to_string(index=False))
    if len(cross):
        cols = ["train_on", "test_on", "model", "f1", "balanced_accuracy", "roc_auc", "test_rows_removed_as_overlap"]
        print("\nCROSS-dataset (train on A, test on B):")
        print(cross[cols].round(3).to_string(index=False))
    print(f"\nResults written to {args.out}/")


if __name__ == "__main__":
    main()
