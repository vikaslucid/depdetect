"""Step 5: platform probe (score ordinary tweets with a model trained on the dataset).

Usage:
    python scripts/run_probe.py --n-tweets 5000 --out outputs
    python scripts/run_probe.py --tweets-csv my_tweets.csv --text-column text --out outputs
    python scripts/run_probe.py --synthetic --out outputs_demo      # code test, no network

Writes probe.csv and probe.md (rates only; no tweet text is stored).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd  # noqa: E402

from depdetect.config import load_config  # noqa: E402
from depdetect.pipeline import clean_all, load_all, synthetic_datasets  # noqa: E402
from depdetect.probe import load_tweets_csv, load_tweets_hf, probe_model  # noqa: E402
from depdetect.synthetic import make_synthetic  # noqa: E402


# Label names as documented on the TweetEval dataset page.
KNOWN_GROUP_NAMES = {
    ("cardiffnlp/tweet_eval", "emotion"): {0: "anger", 1: "joy", 2: "optimism", 3: "sadness"},
    ("cardiffnlp/tweet_eval", "sentiment"): {0: "negative", 1: "neutral", 2: "positive"},
}


def parse_names(text):
    """Turn '0=anger,1=joy' into {0: 'anger', 1: 'joy'}; None if empty."""
    if not text:
        return None
    return {int(k): v.strip() for k, v in (item.split("=", 1) for item in text.split(","))}


def to_markdown(results: dict, note: str) -> str:
    lines = ["# Platform probe", "", note, ""]
    for name, tbl in results.items():
        lines += [f"## trained on {name}", "", tbl.to_markdown(index=False), ""]
    lines += ["Reading: a low share of tweets called 'depression' fits the platform explanation but does not prove it "
              "(most tweets are not about depression). Compare the groups and the two training variants: if emotionally "
              "negative tweets are flagged no more than positive ones, the model is not responding to sad content.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--hf-id", default="cardiffnlp/tweet_eval")
    ap.add_argument("--hf-config", default="emotion", help="e.g. emotion (anger, joy, optimism, sadness) or sentiment")
    ap.add_argument("--n-tweets", type=int, default=5000)
    ap.add_argument("--tweets-csv", default=None, help="use a local .csv or .parquet file instead of streaming from Hugging Face")
    ap.add_argument("--text-column", default="text")
    ap.add_argument("--group-column", default="label",
                    help="column used to split the tweets into groups")
    ap.add_argument("--group-names", default=None,
                    help='readable names for raw group values, e.g. "0=anger,1=joy,2=optimism,3=sadness"')
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.synthetic:
        dfs, _ = synthetic_datasets()
        probe = make_synthetic(n=400, seed=99)[["text"]].reset_index(drop=True)
        probe["group"] = ["a" if i % 2 == 0 else "b" for i in range(len(probe))]
        note = "SYNTHETIC demo: artificial sentences, tests the code only."
    else:
        cfgs = load_config(args.config)
        if not cfgs:
            sys.exit("No datasets are enabled in the config.")
        dfs = load_all(cfgs)
        if args.tweets_csv:
            probe = load_tweets_csv(args.tweets_csv, args.text_column, args.group_column, args.n_tweets, args.seed)
            src = args.tweets_csv
        else:
            names = parse_names(args.group_names) or KNOWN_GROUP_NAMES.get((args.hf_id, args.hf_config))
            probe = load_tweets_hf(args.hf_id, args.hf_config, args.n_tweets, args.seed, args.text_column,
                                   args.group_column, names)
            src = f"{args.hf_id} ({args.hf_config})"
        note = (f"Probe corpus: {src}, {len(probe)} randomly sampled rows. Groups are the corpus's own labels. "
                "Only rates are stored; no tweet text. Use of the tweets must follow Twitter's terms and the corpus licence.")

    cleaned, _ = clean_all(dfs)
    results = {n: probe_model(d, probe, seed=args.seed) for n, d in cleaned.items()}

    os.makedirs(args.out, exist_ok=True)
    pd.concat([t.assign(dataset=n) for n, t in results.items()]).to_csv(os.path.join(args.out, "probe.csv"), index=False)
    md = to_markdown(results, note)
    with open(os.path.join(args.out, "probe.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"\nWritten to {args.out}/probe.md and probe.csv")


if __name__ == "__main__":
    main()
