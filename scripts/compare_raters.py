"""Qualitative check: agreement between two raters' tally sheets. Prints numbers only.

Usage:
    py -3.14 scripts\\compare_raters.py --a review60\\author_tally.csv --b review60\\second_rater_tally.csv
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd  # noqa: E402

from depdetect.review import agreement  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="first rater's tally.csv (columns: item, category)")
    ap.add_argument("--b", required=True, help="second rater's tally.csv")
    args = ap.parse_args()
    res = agreement(pd.read_csv(args.a), pd.read_csv(args.b))
    print(f"items rated by both: {res['n']}")
    print(f"exact agreement: {res['agree']}/{res['n']} = {res['percent']:.0%}")
    print(f"Cohen's kappa: {res['kappa']}")
    print(f"items where the raters differ: {res['differ_items']}")


if __name__ == "__main__":
    main()
