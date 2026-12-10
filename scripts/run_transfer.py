"""Step 6: cross-dataset transfer (train on one dataset, test on a differently built one).

Usage:
    python scripts/run_transfer.py --source reddit_cleaned_hugginglearners --target depseverity_siyangliu --n-seeds 5 --out outputs
    python scripts/run_transfer.py --target depseverity_siyangliu --target-exclude-values mild   # moderate/severe vs minimum only
    python scripts/run_transfer.py --source reddit_cleaned_hugginglearners --target redsm5 --model minilm_lr --out outputs_redsm5_minilm   # frozen embeddings instead of TF-IDF
    python scripts/run_transfer.py --synthetic --out outputs_demo                               # code test, no network
    python scripts/run_transfer.py --target redsm5 --clean-target-like-source                  # robustness: clean the target's text like the source set

Both datasets must be enabled in the config. Writes transfer.md, transfer.csv and transfer_runs.csv (scores only).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from depdetect.config import load_config  # noqa: E402
from depdetect.loading import load_dataset_from_config  # noqa: E402
from depdetect.pipeline import clean_all, synthetic_datasets  # noqa: E402
from depdetect.probe import clean_like_dataset  # noqa: E402
from depdetect.schema import TEXT  # noqa: E402
from depdetect.transfer import run_transfer  # noqa: E402


def to_markdown(summary, info, src, tgt) -> str:
    lines = [f"# Cross-dataset transfer: {src} -> {tgt}", "",
             "Dataset facts (after cleaning):", ""]
    lines += [f"- {k}: {v}" for k, v in info.items()]
    lines += ["", "Scores are mean and standard deviation over seeds. The reference rows are the ceiling "
              "(trained inside the target) and the floor (majority and keyword baselines).", "",
              summary[["condition", "f1_mean", "f1_std", "balanced_accuracy_mean", "roc_auc_mean",
                       "pred_positive_rate_mean", "test_positive_rate_mean"]].to_markdown(index=False), "",
              "Reading: compare 'source_full -> target' with 'target_within' (the gap is the transfer loss) and with the "
              "keyword baseline (a score near it means little beyond keywords transfers). Check pred_positive_rate against "
              "test_positive_rate: a model that calls almost everything positive can have a high F1 by prevalence alone, "
              "so also read balanced accuracy and ROC AUC.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--source", default=None, help="dataset name to train on (default: first enabled)")
    ap.add_argument("--target", default=None, help="dataset name to test on (default: second enabled)")
    ap.add_argument("--target-exclude-values", nargs="*", default=None,
                    help="raw target label values to drop, e.g. mild (they are removed from the positive class too)")
    ap.add_argument("--clean-target-like-source", action="store_true",
                    help="lower-case the target's text and strip URLs and punctuation, as the Kaggle source set was "
                         "cleaned (robustness check for a preprocessing mismatch; an approximation of that cleaning)")
    ap.add_argument("--model", default="tfidf_lr", choices=["tfidf_lr", "minilm_lr"],
                    help="tfidf_lr (default) or minilm_lr (frozen all-MiniLM-L6-v2 embeddings + logistic regression)")
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    if args.synthetic:
        dfs, _ = synthetic_datasets()
        src_name, tgt_name = "synthA", "synthB"
    else:
        cfgs = {c["name"]: c for c in load_config(args.config)}
        if len(cfgs) < 2:
            sys.exit("Enable at least two datasets in the config (the source and the target).")
        names = list(cfgs)
        src_name = args.source or names[0]
        tgt_name = args.target or next(n for n in names if n != src_name)
        for n in (src_name, tgt_name):
            if n not in cfgs:
                sys.exit(f"Dataset '{n}' is not enabled in the config. Enabled: {names}")
        tgt_cfg = dict(cfgs[tgt_name])
        if args.target_exclude_values:
            excl = set(args.target_exclude_values)
            tgt_cfg["exclude_values"] = sorted(excl)
            tgt_cfg["positive_values"] = [v for v in tgt_cfg["positive_values"] if v not in excl]
        dfs = {src_name: load_dataset_from_config(cfgs[src_name]), tgt_name: load_dataset_from_config(tgt_cfg)}
        if args.clean_target_like_source:
            dfs[tgt_name][TEXT] = dfs[tgt_name][TEXT].map(clean_like_dataset)

    cleaned, _ = clean_all(dfs)
    seeds = tuple(range(args.n_seeds))
    per_run, summary, info = run_transfer(cleaned[src_name], cleaned[tgt_name], seeds=seeds, model_name=args.model)

    os.makedirs(args.out, exist_ok=True)
    per_run.to_csv(os.path.join(args.out, "transfer_runs.csv"), index=False)
    summary.to_csv(os.path.join(args.out, "transfer.csv"), index=False)
    tgt_label = tgt_name + (" (text cleaned like the source set)" if args.clean_target_like_source else "")
    tgt_label += f" [model: {args.model}]"
    md = to_markdown(summary, info, src_name, tgt_label)
    with open(os.path.join(args.out, "transfer.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"\nWritten to {args.out}/transfer.md, transfer.csv and transfer_runs.csv")


if __name__ == "__main__":
    main()
