"""Per-symptom transfer: which DSM-5 symptoms does a model trained on another corpus detect in ReDSM5?

Usage (run on the machine that holds the gated ReDSM5 files; nothing is uploaded):
    python scripts/run_symptom_transfer.py --source reddit_cleaned_hugginglearners --model minilm_lr --out outputs_symptoms_minilm
    python scripts/run_symptom_transfer.py --source reddit_cleaned_hugginglearners --model tfidf_lr --out outputs_symptoms_tfidf
    python scripts/run_symptom_transfer.py --source reddit_cleaned_hugginglearners --model finetuned --checkpoint-dir outputs_finetune/checkpoints --out outputs_symptoms_finetuned

With --checkpoint-dir the fine-tuned models (one folder per seed, made by run_finetune.py in Colab from PUBLIC data)
are loaded and only score the posts here; nothing is trained on ReDSM5 and no ReDSM5 text leaves this machine.

The model is trained on the whole source corpus and scores every ReDSM5 post (after the same cleaning and
overlap removal as run_transfer.py). For each symptom the output gives the number of posts with that symptom,
the AUC of those posts against the negative posts (95% bootstrap interval) and the share the model calls
positive. Writes symptoms.csv and symptoms.md: counts and scores only, no text and no post ids.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from depdetect.baselines import get_model, positive_scores  # noqa: E402
from depdetect.cleaning import deduplicate  # noqa: E402
from depdetect.config import load_config  # noqa: E402
from depdetect.loading import load_dataset_from_config  # noqa: E402
from depdetect.redsm5 import load_redsm5  # noqa: E402
from depdetect.schema import LABEL, ORIG_SPLIT, SOURCE, TEXT  # noqa: E402
from depdetect.symptoms import symptom_flags, symptom_table  # noqa: E402
from depdetect.transfer import remove_overlap  # noqa: E402


def build_target(cfg: dict, exclude_ambiguous: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the standard-table target (with post_id) and the symptom flags aligned to it."""
    posts = load_redsm5(cfg)                                    # post_id, text, label_raw
    if exclude_ambiguous:
        posts = posts[posts["label_raw"] != "ambiguous"]
    target = pd.DataFrame({
        "post_id": posts["post_id"].values,
        TEXT: posts["text"].fillna("").astype(str).values,
        LABEL: (posts["label_raw"] == "positive").astype(int).values,
        SOURCE: cfg["name"],
        ORIG_SPLIT: "all",
    })
    annotations = pd.read_csv(cfg["annotations_path"])
    flags = symptom_flags(annotations)
    return target, flags


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument("--out", default="outputs_symptoms")
    ap.add_argument("--source", required=True, help="dataset name to train on")
    ap.add_argument("--target", default="redsm5")
    ap.add_argument("--model", default="tfidf_lr", choices=["tfidf_lr", "minilm_lr", "finetuned"])
    ap.add_argument("--checkpoint-dir", default=None,
                    help="folder with seed_<k> checkpoints from run_finetune.py (model finetuned only)")
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--min-n", type=int, default=10, help="smallest symptom group that gets an AUC")
    ap.add_argument("--exclude-ambiguous", action="store_true",
                    help="drop the posts with no annotation rows or only SPECIAL_CASE (strict rule)")
    args = ap.parse_args()

    cfgs = {c["name"]: c for c in load_config(args.config)}
    for n in (args.source, args.target):
        if n not in cfgs:
            sys.exit(f"Dataset '{n}' is not enabled in the config. Enabled: {list(cfgs)}")

    source, _ = deduplicate(load_dataset_from_config(cfgs[args.source]))
    target, flags = build_target(cfgs[args.target], args.exclude_ambiguous)
    target, _ = deduplicate(target)
    target, removed = remove_overlap(source, target)
    flags = flags.reindex(target["post_id"]).fillna(False).astype(bool).reset_index(drop=True)
    target = target.reset_index(drop=True)

    if args.checkpoint_dir and args.model != "finetuned":
        sys.exit("--checkpoint-dir only applies to --model finetuned")
    if args.model == "finetuned" and not args.checkpoint_dir:
        sys.exit("--model finetuned needs --checkpoint-dir (train it first with run_finetune.py)")
    seeds = list(range(args.n_seeds))
    if args.checkpoint_dir:
        seeds = [k for k in seeds if os.path.isdir(os.path.join(args.checkpoint_dir, f"seed_{k}"))]
        if not seeds:
            sys.exit(f"No seed_<k> folders found in {args.checkpoint_dir}")
        from depdetect.finetune import FineTunedClassifier  # noqa: E402
    tables = []
    neg_rates = []
    for seed in seeds:
        if args.checkpoint_dir:
            model = FineTunedClassifier.load(os.path.join(args.checkpoint_dir, f"seed_{seed}"))
        else:
            model = get_model(args.model, seed)
            model.fit(source[TEXT].tolist(), source[LABEL].values)
        print(f'[seed {seed}] model ready, scoring {len(target)} posts (twice: decisions and scores)...', flush=True)
        X = target[TEXT].tolist()
        pred = np.asarray(model.predict(X))
        scores = positive_scores(model, X)
        neg_rates.append(float(pred[target[LABEL].values == 0].mean()))
        tables.append(symptom_table(scores, pred, target[LABEL].values, flags, min_n=args.min_n, seed=seed))
        print(f'[seed {seed}] done', flush=True)
        del model
        import gc; gc.collect()
    keys = ["symptom", "n_present", "n_negative"]
    stacked = pd.concat(tables)
    summary = stacked.groupby(keys, sort=False).mean(numeric_only=True).round(3).reset_index()

    os.makedirs(args.out, exist_ok=True)
    summary.to_csv(os.path.join(args.out, "symptoms.csv"), index=False)
    md = "\n".join([
        f"# Per-symptom transfer: {args.source} -> {args.target} [model: {args.model}]", "",
        f"Target posts after cleaning and overlap removal: {len(target)} ({removed} removed as overlap); "
        f"mean over {len(seeds)} seeds.", "",
        "auc_vs_negatives: posts with the symptom against negative posts (0.5 = no ranking signal). "
        "detected_rate: share of those posts the model calls positive at its default threshold. "
        "A symptom with a small n_present has a wide interval.", "",
        summary.to_markdown(index=False), "",
        f"Share of the {int((target[LABEL].values == 0).sum())} negative posts that the model calls positive "
        f"(false-positive rate; mean over {len(seeds)} seeds): {np.mean(neg_rates):.3f}", ""])
    with open(os.path.join(args.out, "symptoms.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"\nWritten to {args.out}/symptoms.md and symptoms.csv")


if __name__ == "__main__":
    main()
