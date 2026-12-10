"""Qualitative check, step 2: count the categories in the filled tally sheet. Prints counts only.

Usage:
    py -3.14 scripts\\summarise_review.py --tally review\\tally.csv
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd  # noqa: E402

from depdetect.review import summarise_tally  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tally", default="review/tally.csv")
    args = ap.parse_args()
    tally = pd.read_csv(args.tally)
    missing = int((tally["category"].fillna("").astype(str).str.strip() == "").sum())
    if missing:
        print(f"Note: {missing} of {len(tally)} items still have no category.")
    print(summarise_tally(tally).to_markdown(index=False))


if __name__ == "__main__":
    main()
