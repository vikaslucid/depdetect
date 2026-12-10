"""Fine-tune a transformer on the public Reddit corpus and score it on public data (run this in Colab or on a GPU).

Usage:
    python scripts/run_finetune.py --source reddit_cleaned_hugginglearners --target depseverity_siyangliu --out outputs_finetune
    python scripts/run_finetune.py --source reddit_cleaned_hugginglearners --target depseverity_siyangliu --length-matched --out outputs_finetune_lm
    python scripts/run_finetune.py ... --smoke        # 1 epoch on 300 rows, 1 seed: checks the setup in about a minute

For each seed the script trains one model on 80% of the source corpus (leakage-safe split), scores it on the
other 20% and on the target corpus, and saves a checkpoint (weights only) to <out>/checkpoints/seed_<k>.
The checkpoints hold the weights learned from PUBLIC data only. Copy them to the laptop and score the gated
ReDSM5 data there with scripts/run_symptom_transfer.py --checkpoint-dir (nothing from ReDSM5 is used here).
Writes finetune.md, finetune.csv and finetune_runs.csv: scores and rates only, no text.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from depdetect.cleaning import deduplicate  # noqa: E402
from depdetect.config import load_config  # noqa: E402
from depdetect.finetune import DEFAULT_MODEL_ID, FineTunedClassifier, run_finetune_experiment  # noqa: E402
from depdetect.loading import load_dataset_from_config  # noqa: E402
from depdetect.schema import LABEL  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument("--out", default="outputs_finetune")
    ap.add_argument("--source", required=True)
    ap.add_argument("--target", required=True, help="a PUBLIC target dataset, e.g. depseverity_siyangliu")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--length-matched", action="store_true", help="train on a length-matched subset (shortcut control)")
    ap.add_argument("--no-save", action="store_true", help="do not write checkpoints")
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the setup")
    args = ap.parse_args()
    if args.target == "redsm5":
        sys.exit("ReDSM5 is gated: score it only on the laptop with run_symptom_transfer.py --checkpoint-dir.")

    cfgs = {c["name"]: c for c in load_config(args.config)}
    for n in (args.source, args.target):
        if n not in cfgs:
            sys.exit(f"Dataset '{n}' is not enabled in the config. Enabled: {list(cfgs)}")
    source, _ = deduplicate(load_dataset_from_config(cfgs[args.source]))
    target, _ = deduplicate(load_dataset_from_config(cfgs[args.target]))
    epochs, seeds = args.epochs, tuple(range(args.n_seeds))
    if args.smoke:
        source = source.groupby(LABEL, group_keys=False).sample(150, random_state=0).reset_index(drop=True)
        target = target.groupby(LABEL, group_keys=False).sample(100, random_state=0).reset_index(drop=True)
        epochs, seeds = 1, (0,)

    def make(seed):
        return FineTunedClassifier(model_id=args.model_id, epochs=epochs, lr=args.lr, batch_size=args.batch_size,
                                   max_length=args.max_length, seed=seed)

    ckpt = None if args.no_save else os.path.join(args.out, "checkpoints")
    per_run, summary, info = run_finetune_experiment(source, target, make, seeds=seeds,
                                                     length_match=args.length_matched, ckpt_dir=ckpt)
    os.makedirs(args.out, exist_ok=True)
    per_run.to_csv(os.path.join(args.out, "finetune_runs.csv"), index=False)
    summary.to_csv(os.path.join(args.out, "finetune.csv"), index=False)
    md = "\n".join([
        f"# Fine-tuned {args.model_id}: {args.source} -> {args.target}"
        + (" [length-matched training]" if args.length_matched else "") + (" [SMOKE RUN]" if args.smoke else ""), "",
        f"Epochs {epochs}, learning rate {args.lr}, batch size {args.batch_size}, max length {args.max_length}, "
        f"seeds {list(seeds)}. Target rows after overlap removal: {info['target_rows']} "
        f"({info['target_rows_removed_as_overlap']} removed).", "",
        summary.to_markdown(index=False), "",
        "Each seed trains once on 80% of the source corpus (leakage-safe split). 'source_test (within)' is the "
        "held-out 20%; 'source_train_part -> target' is transfer to the other corpus. Compare with the TF-IDF and "
        "frozen-MiniLM rows (which were trained on the whole source corpus): read AUC and predicted-positive rate "
        "as well as F1.", ""])
    with open(os.path.join(args.out, "finetune.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"\nWritten to {args.out}/finetune.md, finetune.csv and finetune_runs.csv"
          + ("" if args.no_save else f"; checkpoints in {ckpt}"))


if __name__ == "__main__":
    main()
