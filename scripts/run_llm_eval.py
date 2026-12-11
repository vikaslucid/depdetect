"""Zero-shot prompted LLM baseline: score a target corpus with a chat model and report the usual metrics.

Usage:
  # public target, Colab GPU (Hugging Face model; PUBLIC data only):
  python scripts/run_llm_eval.py --backend hf --model-id <hf-model-id> --target depseverity_siyangliu --out outputs_llm
  # public target, local GGUF file on the laptop:
  python scripts/run_llm_eval.py --backend llamacpp --gguf-path C:\\models\\model.gguf --target depseverity_siyangliu --out outputs_llm_local
  # gated ReDSM5, LAPTOP ONLY (local model file; refuses to run in Colab):
  python scripts/run_llm_eval.py --backend llamacpp --gguf-path C:\\models\\model.gguf --target redsm5 --out outputs_llm_redsm5
  # quick check of the setup (60 posts, first prompt only):
  python scripts/run_llm_eval.py ... --smoke

The model is NOT trained. Three fixed prompts (depdetect/llm.py) are scored on the same cleaned target rows the other
models use (same de-duplication and overlap removal against --source). Writes llm.csv and llm.md (numbers only) and,
for ReDSM5, one per-symptom table per prompt. A partial file with per-post numbers (no text, no ids) lets a stopped run
resume; it lives in <out>/partial, which must stay git-ignored (the outputs_* folders are).
"""

import argparse
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from depdetect.cleaning import deduplicate  # noqa: E402
from depdetect.config import load_config  # noqa: E402
from depdetect.llm import (DEFAULT_MAX_CHARS, PROMPTS, HFBackend, LlamaCppBackend, LLMScorer,  # noqa: E402
                           run_llm_experiment, running_in_colab)
from depdetect.loading import load_dataset_from_config  # noqa: E402
from depdetect.schema import LABEL, TEXT  # noqa: E402
from depdetect.symptoms import symptom_table  # noqa: E402
from depdetect.transfer import remove_overlap  # noqa: E402


def _load_build_target():
    """Reuse the ReDSM5 target builder from run_symptom_transfer.py (scripts are not a package)."""
    path = os.path.join(os.path.dirname(__file__), "run_symptom_transfer.py")
    spec = importlib.util.spec_from_file_location("run_symptom_transfer", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_target


def make_backend(args):
    if args.backend == "hf":
        if not args.model_id:
            sys.exit("--backend hf needs --model-id.")
        kw = {"enable_thinking": False} if args.no_thinking else None
        return HFBackend(args.model_id, chat_template_kwargs=kw)
    if not args.gguf_path:
        sys.exit("--backend llamacpp needs --gguf-path.")
    return LlamaCppBackend(args.gguf_path, n_ctx=args.n_ctx, n_threads=args.threads)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument("--out", default="outputs_llm")
    ap.add_argument("--source", default="reddit_cleaned_hugginglearners",
                    help="corpus used only to remove target rows that also occur in it (same rule as the other models)")
    ap.add_argument("--target", required=True, help="dataset name, e.g. depseverity_siyangliu or redsm5")
    ap.add_argument("--backend", choices=["hf", "llamacpp"], required=True)
    ap.add_argument("--model-id", default=None, help="Hugging Face model id (backend hf)")
    ap.add_argument("--gguf-path", default=None, help="path to a local .gguf file (backend llamacpp)")
    ap.add_argument("--no-thinking", action="store_true", help="pass enable_thinking=False to the chat template")
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS), choices=list(PROMPTS))
    ap.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-ctx", type=int, default=1536)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--min-n", type=int, default=10)
    ap.add_argument("--exclude-ambiguous", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="60 posts and the first prompt only: checks the setup")
    args = ap.parse_args()

    gated = args.target == "redsm5"
    if gated and running_in_colab():
        sys.exit("ReDSM5 is gated: it must never be used in Colab or any cloud runtime. Run this on the laptop.")

    cfgs = {c["name"]: c for c in load_config(args.config)}
    for n in (args.source, args.target):
        if n not in cfgs:
            sys.exit(f"Dataset '{n}' is not enabled in the config. Enabled: {list(cfgs)}")
    source, _ = deduplicate(load_dataset_from_config(cfgs[args.source]))
    flags = None
    if gated:
        target, flags = _load_build_target()(cfgs[args.target], args.exclude_ambiguous)
        target, _ = deduplicate(target)
        target, removed = remove_overlap(source, target)
        flags = flags.reindex(target["post_id"]).fillna(False).astype(bool).reset_index(drop=True)
        target = target.reset_index(drop=True)
    else:
        target, _ = deduplicate(load_dataset_from_config(cfgs[args.target]))
        target, removed = remove_overlap(source, target)
        target = target.reset_index(drop=True)

    prompts = args.prompts
    if args.smoke:
        idx = np.sort(np.random.default_rng(0).choice(len(target), size=min(60, len(target)), replace=False))
        target = target.iloc[idx].reset_index(drop=True)
        if flags is not None:
            flags = flags.iloc[idx].reset_index(drop=True)
        prompts = prompts[:1]

    backend = make_backend(args)
    partial_dir = os.path.join(args.out, "partial" + ("_smoke" if args.smoke else ""))
    table = run_llm_experiment({args.target: target}, backend, prompt_keys=prompts, max_chars=args.max_chars,
                               batch_size=args.batch_size, partial_dir=partial_dir)
    os.makedirs(args.out, exist_ok=True)
    table.round(3).to_csv(os.path.join(args.out, "llm.csv"), index=False)

    sym_md = []
    if gated:
        for key in prompts:
            scorer = LLMScorer(backend, key, max_chars=args.max_chars, batch_size=args.batch_size)
            res = scorer.score_texts(target[TEXT].tolist(),
                                     partial_path=os.path.join(partial_dir, f"partial_{args.target}_{key}.npz"),
                                     log=lambda *_: None)   # read back from the partial file written above
            pred = (res["score"] >= 0.5).astype(int)
            st = symptom_table(res["score"], pred, target[LABEL].values, flags, min_n=args.min_n, seed=0)
            st.round(3).to_csv(os.path.join(args.out, f"llm_symptoms_{key}.csv"), index=False)
            neg_rate = float(pred[target[LABEL].values == 0].mean())
            sym_md += [f"## Per-symptom ({key})", "", st.round(3).to_markdown(index=False), "",
                       f"Share of the {int((target[LABEL].values == 0).sum())} negative posts called positive: "
                       f"{neg_rate:.3f}", ""]

    md = "\n".join([
        f"# Zero-shot LLM baseline -> {args.target}" + (" [SMOKE RUN]" if args.smoke else ""), "",
        f"Backend {args.backend}; model {args.model_id or os.path.basename(args.gguf_path or '')}; "
        f"max {args.max_chars} characters per post; target rows after overlap removal: {len(target)} "
        f"({removed} removed). No training; answers are deterministic for a given model file, so there are no seeds.",
        "", table.round(3).to_markdown(index=False), "",
        "pred_positive_rate vs true_positive_rate shows over-flagging. unclear_rate is the share of posts where the "
        "model put less than half its probability on Yes/No. roc_auc uses p(Yes)/(p(Yes)+p(No)) as the score.", "",
        *sym_md])
    with open(os.path.join(args.out, "llm.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"\nWritten to {args.out}/llm.md and llm.csv")


if __name__ == "__main__":
    main()
