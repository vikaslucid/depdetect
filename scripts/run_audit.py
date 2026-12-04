"""Step 1: audit the datasets. Run this BEFORE training anything.

Usage:
    python scripts/run_audit.py --config configs/datasets.yaml --out outputs
    python scripts/run_audit.py --synthetic --out outputs_demo     # code test, no network
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from depdetect.audit import audit_dataset, cross_dataset_overlap, write_reports  # noqa: E402
from depdetect.config import load_config  # noqa: E402
from depdetect.pipeline import load_all, synthetic_datasets  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--synthetic", action="store_true", help="use artificial data (tests the code only)")
    args = ap.parse_args()

    if args.synthetic:
        dfs, cfgs = synthetic_datasets()
    else:
        cfgs = load_config(args.config)
        if not cfgs:
            sys.exit("No datasets are enabled in the config. Set `enabled: true` after checking each schema.")
        dfs = load_all(cfgs)

    cfg_by_name = {c["name"]: c for c in cfgs}
    results = {name: audit_dataset(df, cfg_by_name.get(name)) for name, df in dfs.items()}
    overlap = cross_dataset_overlap(dfs)
    write_reports(results, overlap, args.out)
    print(f"Audit written to {args.out}/audit.md and audit.json")
    for name, res in results.items():
        print(f"- {name}: {res['rows']} rows, {len(res['warnings'])} warnings, {len(res['review_flags'])} review flags")


if __name__ == "__main__":
    main()
