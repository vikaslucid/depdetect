"""Look at a Hugging Face dataset's structure BEFORE writing its config entry.

Usage:
    python scripts/inspect_dataset.py --hf-id mrjunos/depression-reddit-cleaned

Prints split names, column names, row counts and the distinct values of
low-cardinality columns (so you can see the label values). It prints only a
few short, truncated sample rows. These come from real people's posts: do not
copy them into papers, slides or screenshots.
"""

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-id", required=True)
    ap.add_argument("--hf-config", default=None)
    ap.add_argument("--rows", type=int, default=2)
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset(args.hf_id, args.hf_config)
    for split_name, split in ds.items():
        print(f"\n[{split_name}] rows={len(split)} columns={split.column_names}")
        df = split.to_pandas()
        for col in df.columns:
            if df[col].nunique(dropna=False) <= 10:
                print(f"  values of '{col}': {sorted(map(str, df[col].dropna().unique()))}")
        for _, row in df.head(args.rows).iterrows():
            print("  sample:", {k: str(v)[:80] for k, v in row.items()})
    print("\nNext: copy the column names and label values into configs/datasets.yaml.")


if __name__ == "__main__":
    main()
