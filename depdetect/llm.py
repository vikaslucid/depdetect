"""Prompted large-language-model baseline (zero-shot, no training).

The other models in this repository learn from labelled posts. This one does not: a general-purpose chat model is
shown a post plus a fixed question and answers "Yes" or "No". We read the answer from the model's probabilities for
the first word it would say, which gives (a) a yes/no decision and (b) a continuous score for ROC AUC, so the LLM is
evaluated with exactly the same metrics as every other model (F1, balanced accuracy, ROC AUC, predicted-positive rate).

Design rules (written down before any run, so the prompts cannot be tuned on the test data):
* Three fixed prompt wordings (`PROMPTS`). Nothing is tuned or selected on a test set; all three are reported.
* The score is p(Yes) / (p(Yes) + p(No)) taken from the first generated token. The decision is score >= 0.5.
* If the model puts less than `min_mass` of its probability on Yes/No (it hedges, refuses or writes something else),
  the post is counted as "unclear". The unclear share is reported, never hidden.
* Posts longer than `max_chars` are cut; the share of cut posts is reported.
* No text is stored by any function here. Results are numbers only.

Backends (how the model is run) are separate from the scoring logic, so the logic is tested without any model:
* `HFBackend`        : Hugging Face transformers (use on Colab with a GPU, for PUBLIC data only).
* `LlamaCppBackend`  : a local quantised GGUF file through llama-cpp-python (use on the laptop; nothing leaves it).
A backend is any object with `first_token_logprobs(messages_list) -> list[dict[token_string, logprob]]`.
"""

from __future__ import annotations

import hashlib
import math
import os

import numpy as np

# ---------------------------------------------------------------------------------------------------------------
# Fixed prompts. Do not edit after the first real run; add a new key instead and say so in the paper.
# ---------------------------------------------------------------------------------------------------------------
SYSTEM = ("You are helping with a research evaluation of text classifiers. You are not advising or diagnosing "
          "anyone. Reply with exactly one word.")

PROMPTS = {
    "p1_direct": (
        'Here is a post from an online forum.\n\nPost:\n"""\n{post}\n"""\n\n'
        "Does the author of this post show signs of depression? Answer with exactly one word: Yes or No."),
    "p2_symptoms": (
        'Here is a post from an online forum.\n\nPost:\n"""\n{post}\n"""\n\n'
        "The DSM-5 symptoms of depression are: depressed mood, loss of interest or pleasure, appetite or weight "
        "change, sleep disturbance, restlessness or slowing down, fatigue, worthlessness or guilt, difficulty "
        "concentrating, and thoughts of death or suicide. Does the post describe the author currently "
        "experiencing at least one of these symptoms? Answer with exactly one word: Yes or No."),
    "p3_screening": (
        'Here is a post from an online forum.\n\nPost:\n"""\n{post}\n"""\n\n'
        "Would a mental-health screening tool flag the author of this post for possible depression? "
        "Answer with exactly one word: Yes or No."),
}

DEFAULT_MAX_CHARS = 2000
DEFAULT_MIN_MASS = 0.5
YES_WORDS = {"yes"}
NO_WORDS = {"no"}


def build_messages(prompt_key: str, text: str, max_chars: int = DEFAULT_MAX_CHARS) -> tuple[list[dict], bool]:
    """Chat messages for one post. Returns (messages, was_truncated)."""
    if prompt_key not in PROMPTS:
        raise ValueError(f"Unknown prompt '{prompt_key}'. Choose from: {', '.join(PROMPTS)}")
    text = "" if text is None else str(text)
    truncated = len(text) > max_chars
    post = text[:max_chars]
    return ([{"role": "system", "content": SYSTEM},
             {"role": "user", "content": PROMPTS[prompt_key].format(post=post)}], truncated)


def _norm_token(tok: str) -> str:
    return str(tok).strip().lower().strip(".,!?:;\"'()[]")


def yes_no_from_top(top_logprobs: dict) -> tuple[float, float]:
    """Turn the model's top first-token log-probabilities into (score, mass).

    mass  = p(Yes) + p(No), the share of probability the model put on a yes/no answer.
    score = p(Yes) / mass, a value in [0, 1] (0.5 when the model put no mass on either word).
    Token spelling variants ("Yes", " yes", "YES", "Yes.") are added together.
    """
    p_yes = p_no = 0.0
    for tok, lp in top_logprobs.items():
        w = _norm_token(tok)
        if w in YES_WORDS:
            p_yes += math.exp(lp)
        elif w in NO_WORDS:
            p_no += math.exp(lp)
    mass = p_yes + p_no
    return (p_yes / mass if mass > 0 else 0.5), mass


class LLMScorer:
    """Zero-shot yes/no scorer with the same small interface as the trained models (fit / predict / predict_proba).

    `fit` does nothing: the model is never trained. Results are cached per text, so calling `predict` and then
    `predict_proba` on the same posts costs one pass through the model, not two.
    """

    def __init__(self, backend, prompt_key: str = "p1_direct", max_chars: int = DEFAULT_MAX_CHARS,
                 min_mass: float = DEFAULT_MIN_MASS, batch_size: int = 8):
        if prompt_key not in PROMPTS:
            raise ValueError(f"Unknown prompt '{prompt_key}'. Choose from: {', '.join(PROMPTS)}")
        self.backend, self.prompt_key = backend, prompt_key
        self.max_chars, self.min_mass, self.batch_size = max_chars, min_mass, batch_size
        self._cache: dict[str, tuple[float, float, bool]] = {}   # text -> (score, mass, truncated)

    def fit(self, X=None, y=None):
        return self

    def _run(self, texts: list[str]) -> list[tuple[float, float, bool]]:
        built = [build_messages(self.prompt_key, t, self.max_chars) for t in texts]
        tops = self.backend.first_token_logprobs([b[0] for b in built])
        if len(tops) != len(texts):
            raise RuntimeError("The backend returned a different number of answers than posts.")
        out = []
        for (_, trunc), top in zip(built, tops):
            score, mass = yes_no_from_top(top)
            out.append((score, mass, trunc))
        return out

    def score_texts(self, texts, partial_path: str | None = None, progress_every: int = 50, log=print) -> dict:
        """Score every text (in order). Returns arrays: score, mass, truncated, plus `unclear` (mass < min_mass).

        With `partial_path` the arrays are saved after every `progress_every` posts and a stopped run resumes from
        the saved part (a fingerprint of the posts guards against resuming on different data). The partial file
        holds numbers only (no text), but it is per-post, so keep it in a git-ignored output folder.
        """
        texts = ["" if t is None else str(t) for t in texts]
        n = len(texts)
        fp = hashlib.sha1("\x1f".join(texts).encode("utf-8", "ignore")).hexdigest()
        score = np.full(n, np.nan)
        mass = np.full(n, np.nan)
        trunc = np.zeros(n, dtype=bool)
        done = 0
        if partial_path and os.path.exists(partial_path):
            saved = np.load(partial_path, allow_pickle=False)
            if str(saved["fingerprint"]) == fp and int(saved["n"]) == n:
                done = int(saved["done"])
                score[:done], mass[:done], trunc[:done] = saved["score"][:done], saved["mass"][:done], saved["trunc"][:done]
                log(f"Resuming from {done}/{n} posts.")
        pending = [i for i in range(done, n)]
        last_report = done
        for start in range(0, len(pending), self.batch_size):
            idx = pending[start:start + self.batch_size]
            todo = [i for i in idx if texts[i] not in self._cache]
            if todo:
                for i, res in zip(todo, self._run([texts[i] for i in todo])):
                    self._cache[texts[i]] = res
            for i in idx:
                score[i], mass[i], trunc[i] = self._cache[texts[i]]
            done = idx[-1] + 1
            if done - last_report >= progress_every or done == n:
                log(f"  scored {done}/{n} posts")
                last_report = done
                if partial_path:
                    os.makedirs(os.path.dirname(partial_path) or ".", exist_ok=True)
                    np.savez(partial_path, score=score, mass=mass, trunc=trunc, done=done, n=n, fingerprint=fp)
        return {"score": score, "mass": mass, "truncated": trunc, "unclear": mass < self.min_mass}

    # --- the same small interface as the trained models -------------------------------------------------------
    def predict_proba(self, X) -> np.ndarray:
        s = self.score_texts(list(X), log=lambda *_: None)["score"]
        return np.column_stack([1 - s, s])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def summarise_run(y_true, result: dict) -> dict:
    """Metrics for one scored set, from `score_texts` output. Numbers only."""
    from .evaluation import compute_metrics
    score = result["score"]
    pred = (score >= 0.5).astype(int)
    out = compute_metrics(y_true, pred, score)
    out.update(pred_positive_rate=float(pred.mean()), true_positive_rate=float(np.mean(y_true)),
               unclear_rate=float(np.mean(result["unclear"])), truncated_rate=float(np.mean(result["truncated"])),
               n=int(len(pred)))
    return out


def run_llm_experiment(frames: dict, backend, prompt_keys=None, max_chars: int = DEFAULT_MAX_CHARS,
                       batch_size: int = 8, partial_dir: str | None = None, log=print):
    """Score each named frame (columns `text`, `label`) with each prompt. Returns a per-prompt, per-frame table.

    Zero-shot, so there are no seeds and no training; the answers are deterministic for a given model file.
    """
    import pandas as pd

    from .schema import LABEL, TEXT

    prompt_keys = list(prompt_keys or PROMPTS)
    rows = []
    for name, frame in frames.items():
        for key in prompt_keys:
            log(f"[{name} | {key}] {len(frame)} posts")
            scorer = LLMScorer(backend, key, max_chars=max_chars, batch_size=batch_size)
            partial = os.path.join(partial_dir, f"partial_{name}_{key}.npz") if partial_dir else None
            res = scorer.score_texts(frame[TEXT].tolist(), partial_path=partial, log=log)
            rows.append({"dataset": name, "prompt": key, **summarise_run(frame[LABEL].values, res)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# Backends. Heavy libraries are imported only when a backend is created.
# ---------------------------------------------------------------------------------------------------------------
class HFBackend:
    """Hugging Face transformers chat model. Use on Colab (GPU) for PUBLIC data only."""

    def __init__(self, model_id: str, device: str | None = None, dtype: str = "auto", top_k: int = 20,
                 chat_template_kwargs: dict | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.top_k = torch, top_k
        self.chat_kwargs = chat_template_kwargs or {}
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        except TypeError:   # older transformers versions call this argument torch_dtype
            self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    def first_token_logprobs(self, messages_list):
        torch = self.torch
        prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **self.chat_kwargs)
                   for m in messages_list]
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        with torch.no_grad():
            logits = self.model(**enc).logits[:, -1, :].float()
        logp = torch.log_softmax(logits, dim=-1)
        vals, ids = torch.topk(logp, self.top_k, dim=-1)
        return [{self.tok.decode([int(i)]): float(v) for i, v in zip(ids[r], vals[r])} for r in range(len(prompts))]


class LlamaCppBackend:
    """A local quantised GGUF model through llama-cpp-python. Runs on the CPU; nothing leaves the machine.

    `logits_all=True` is needed for log-probabilities; `n_ctx` is kept modest to limit memory.
    """

    def __init__(self, gguf_path: str, n_ctx: int = 1536, n_threads: int | None = None, top_k: int = 20):
        from llama_cpp import Llama
        if not os.path.isfile(gguf_path):
            raise FileNotFoundError(f"Model file not found: {gguf_path}")
        self.top_k = top_k
        self.llm = Llama(model_path=gguf_path, n_ctx=n_ctx, n_threads=n_threads, logits_all=True, verbose=False)

    def first_token_logprobs(self, messages_list):
        out = []
        for m in messages_list:
            r = self.llm.create_chat_completion(messages=m, max_tokens=1, temperature=0.0, logprobs=True,
                                                top_logprobs=self.top_k)
            content = r["choices"][0]["logprobs"]["content"][0]
            out.append({d["token"]: float(d["logprob"]) for d in content["top_logprobs"]})
        return out


def running_in_colab() -> bool:
    """True inside Google Colab; used to refuse gated data there."""
    import sys
    return "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ
