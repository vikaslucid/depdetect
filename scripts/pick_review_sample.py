"""Qualitative check, step 1: pick negative-labelled target posts that the transferred model calls positive.

Why: the transfer tests show the model's decisions on ReDSM5 are weak. Reading a few of the
posts it gets wrong, and sorting them into content categories, shows WHY (other people's
distress, ordinary sadness, other mental-health topics, label noise...).

Privacy: this script is meant for gated data. It writes the sampled post texts ONLY to a local
file (review/review_sample.txt) for the researcher to read in a text editor. Nothing is printed
to the terminal except counts. review/ is git-ignored. Do not paste or screenshot the texts.
It also writes an empty tally sheet (review/tally.csv) with no text in it.

Usage:
    py -3.14 scripts\\pick_review_sample.py --source reddit_cleaned_hugginglearners --target redsm5 --model minilm_lr --n 20 --seed 0
    py -3.14 scripts\\pick_review_sample.py --synthetic --model tfidf_lr --out review_demo     # code test, artificial data
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from depdetect.baselines import get_model  # noqa: E402
from depdetect.config import load_config  # noqa: E402
from depdetect.loading import load_dataset_from_config  # noqa: E402
from depdetect.pipeline import clean_all, synthetic_datasets  # noqa: E402
from depdetect.schema import LABEL, TEXT  # noqa: E402
from depdetect.review import CATEGORIES, select_false_positives  # noqa: E402
from depdetect.transfer import remove_overlap  # noqa: E402

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument("--source", default=None)
    ap.add_argument("--target", default=None)
    ap.add_argument("--model", default="minilm_lr", choices=["tfidf_lr", "minilm_lr"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="review")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    if args.synthetic:
        dfs, _ = synthetic_datasets()
        src_name, tgt_name = "synthA", "synthB"
    else:
        cfgs = {c["name"]: c for c in load_config(args.config)}
        names = list(cfgs)
        src_name = args.source or names[0]
        tgt_name = args.target or next(n for n in names if n != src_name)
        dfs = {n: load_dataset_from_config(cfgs[n]) for n in (src_name, tgt_name)}
    cleaned, _ = clean_all(dfs)
    source = cleaned[src_name]
    target, _ = remove_overlap(source, cleaned[tgt_name])

    model = get_model(args.model, args.seed)
    model.fit(source[TEXT].tolist(), source[LABEL].values)
    pred = np.asarray(model.predict(target[TEXT].tolist()))
    n_neg = int((target[LABEL] == 0).sum())
    n_fp = int(((target[LABEL] == 0) & (pred == 1)).sum())
    sample = select_false_positives(target, pred, args.n, args.seed).reset_index(drop=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "review_sample.txt"), "w", encoding="utf-8") as f:
        f.write("REVIEW SAMPLE - read here only. Do not copy, paste, screenshot or upload.\n")
        f.write("For each item pick ONE category letter and write it in tally.csv.\n\n")
        for code, desc in CATEGORIES.items():
            f.write(f"  {code} = {desc}\n")
        f.write("\n" + "=" * 70 + "\n")
        for i, text in enumerate(sample[TEXT], start=1):
            f.write(f"\n--- item {i} ---\n{text}\n")
    pd.DataFrame({"item": range(1, len(sample) + 1), "category": ""}).to_csv(
        os.path.join(args.out, "tally.csv"), index=False)

    print(f"model: {args.model}; source: {src_name}; target: {tgt_name}")
    print(f"target posts: {len(target)}; negative-labelled: {n_neg}; "
          f"negative-labelled but predicted positive: {n_fp} ({n_fp / max(n_neg, 1):.1%} of negatives)")
    print(f"sampled {len(sample)} of them (seed {args.seed}).")
    print(f"Open {os.path.join(args.out, 'review_sample.txt')} in Notepad, read it, and fill "
          f"{os.path.join(args.out, 'tally.csv')} with one letter per item.")


if __name__ == "__main__":
    main()
