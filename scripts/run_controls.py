"""Step 4: controlled experiments (remove the shortcuts, re-run the model).

Run after run_shortcuts.py. Usage:
    python scripts/run_controls.py --out outputs
    python scripts/run_controls.py --synthetic --out outputs_demo   # code test

Writes controls.csv and controls.md (numbers only, no post text).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd  # noqa: E402

from depdetect.config import load_config  # noqa: E402
from depdetect.controls import run_controls, run_controls_multiseed  # noqa: E402
from depdetect.pipeline import clean_all, load_all, synthetic_datasets  # noqa: E402


def to_markdown(results: dict) -> str:
    lines = ["# Controlled experiments", "",
             "Same model, same split rule; only the named shortcut is removed.", ""]
    for name, tbl in results.items():
        lines += [f"## {name}", "", tbl.round(3).to_markdown(index=False), ""]
        base = float(tbl.loc[tbl.condition == "original", "f1"].iloc[0])
        for _, r in tbl.iterrows():
            if r.condition != "original":
                lines.append(f"- {r.condition}: " + ("F1 n/a (no vocabulary left), " if pd.isna(r.f1) else f"F1 {r.f1:.3f} ({r.f1 - base:+.3f} vs original), ") +
                             f"{int(r.n_total)} rows")
        lines.append("")
    return "\n".join(lines)


def run_multiseed(cleaned: dict, args) -> None:
    seeds = tuple(range(args.seed, args.seed + args.n_seeds))
    lines = ["# Controlled experiments over several seeds", "",
             f"Seeds: {list(seeds)}. Mean and standard deviation (sd) across seeds. "
             "'change' is F1 minus the original condition's F1 for the same seed.", ""]
    all_rows = []
    for name, d in cleaned.items():
        per_seed, summary = run_controls_multiseed(d, seeds=seeds, min_df=args.min_df)
        all_rows.append(per_seed.assign(dataset=name))
        lines += [f"## {name}", "", summary.round(3).to_markdown(index=False), ""]
    os.makedirs(args.out, exist_ok=True)
    pd.concat(all_rows).to_csv(os.path.join(args.out, "controls_multiseed.csv"), index=False)
    md = "\n".join(lines)
    with open(os.path.join(args.out, "controls_multiseed.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"\nWritten to {args.out}/controls_multiseed.md and controls_multiseed.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-df", type=int, default=20)
    ap.add_argument("--n-seeds", type=int, default=1,
                    help="repeat over this many seeds and report mean and standard deviation (e.g. 5)")
    args = ap.parse_args()

    if args.synthetic:
        dfs, _ = synthetic_datasets()
    else:
        cfgs = load_config(args.config)
        if not cfgs:
            sys.exit("No datasets are enabled in the config.")
        dfs = load_all(cfgs)

    cleaned, _ = clean_all(dfs)
    if args.n_seeds > 1:
        run_multiseed(cleaned, args)
        return
    results = {n: run_controls(d, seed=args.seed, min_df=args.min_df) for n, d in cleaned.items()}

    os.makedirs(args.out, exist_ok=True)
    pd.concat([t.assign(dataset=n) for n, t in results.items()]).to_csv(
        os.path.join(args.out, "controls.csv"), index=False)
    md = to_markdown(results)
    with open(os.path.join(args.out, "controls.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"\nWritten to {args.out}/controls.md and controls.csv")


if __name__ == "__main__":
    main()
