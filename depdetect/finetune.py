"""Fine-tuned transformer classifier (the 'finetuned' model).

Unlike 'minilm_lr' (frozen encoder, only a logistic regression is trained), this model updates
ALL the weights of a small pre-trained transformer on the labelled posts. It answers one question:
does end-to-end fine-tuning change the shortcut and transfer picture?

Design choices:
* It follows the same small interface as the scikit-learn models (fit, predict, predict_proba), so
  the existing transfer and symptom scripts can use it unchanged.
* torch and transformers are imported lazily, so the rest of the package and its tests run on a
  machine without them.
* The tokenizer and the network are injectable (`tokenizer=`, `network=`). The unit tests pass a
  tiny network and a word-hashing tokenizer, so no model is downloaded.
* A plain PyTorch loop is used instead of the transformers Trainer, so a library upgrade cannot
  silently change the training behaviour.
* Checkpoints hold weights only (`save`/`load`). The weights are trained on public data, so they can
  move between Colab and a laptop; the gated ReDSM5 text never has to leave the laptop.
"""

from __future__ import annotations

import json
import os
import random

import numpy as np

DEFAULT_MODEL_ID = "distilroberta-base"


def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover - depends on the user's machine
        raise ImportError("The fine-tuned model needs torch: py -3.14 -m pip install torch") from e
    return torch


def _set_seed(seed: int) -> None:
    torch = _torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_pretrained(model_id: str, max_length: int):
    """Download (or load from cache) the tokenizer and a 2-class network."""
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as e:  # pragma: no cover - depends on the user's machine
        raise ImportError("The fine-tuned model needs transformers: py -3.14 -m pip install transformers") from e
    tok = AutoTokenizer.from_pretrained(model_id)
    net = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2)

    def tokenize(texts):
        return tok(list(texts), truncation=True, max_length=max_length, padding=True, return_tensors="pt")

    return tokenize, net


class FineTunedClassifier:
    """Binary text classifier that fine-tunes a transformer end to end.

    `tokenizer(list_of_texts)` must return a dict with `input_ids` and `attention_mask` tensors.
    `network(input_ids=..., attention_mask=...)` must return an object with a `.logits` tensor of shape (batch, 2).
    """

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, epochs: int = 3, lr: float = 2e-5,
                 batch_size: int = 16, max_length: int = 256, seed: int = 0, warmup_frac: float = 0.1,
                 weight_decay: float = 0.01, tokenizer=None, network=None, device: str | None = None):
        self.model_id = model_id
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.max_length = max_length
        self.seed = seed
        self.warmup_frac = warmup_frac
        self.weight_decay = weight_decay
        self._tokenize = tokenizer
        self._net = network
        self._device = device
        self.classes_ = np.array([0, 1])
        self.train_losses_: list[float] = []

    # ------------------------------------------------------------------ helpers
    def _ensure_net(self):
        if self._net is None or self._tokenize is None:
            self._tokenize, self._net = _build_pretrained(self.model_id, self.max_length)
        torch = _torch()
        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._net.to(self._device)

    def _batches(self, n: int, order=None):
        idx = list(range(n)) if order is None else list(order)
        for i in range(0, n, self.batch_size):
            yield idx[i:i + self.batch_size]

    # ------------------------------------------------------------------ training
    def fit(self, X, y):
        torch = _torch()
        _set_seed(self.seed)
        self._ensure_net()
        texts = [str(t) for t in X]
        labels = np.asarray(y, dtype=int)
        if len(texts) != len(labels) or len(texts) == 0:
            raise ValueError("X and y must be non-empty and of equal length")
        net, device = self._net, self._device
        net.train()
        steps_per_epoch = -(-len(texts) // self.batch_size)
        total = max(1, steps_per_epoch * self.epochs)
        warm = max(1, int(self.warmup_frac * total))
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
        groups = [
            {"params": [p for n, p in net.named_parameters() if not any(k in n for k in no_decay)],
             "weight_decay": self.weight_decay},
            {"params": [p for n, p in net.named_parameters() if any(k in n for k in no_decay)],
             "weight_decay": 0.0},
        ]
        opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=self.lr)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
        use_amp = device == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        rng = np.random.default_rng(self.seed)
        self.train_losses_ = []
        for _ in range(self.epochs):
            order = rng.permutation(len(texts))
            running = []
            for b in self._batches(len(texts), order):
                enc = {k: v.to(device) for k, v in self._tokenize([texts[i] for i in b]).items()
                       if k in ("input_ids", "attention_mask")}
                target = torch.as_tensor(labels[b], dtype=torch.long, device=device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    logits = net(**enc).logits
                    loss = torch.nn.functional.cross_entropy(logits.float(), target)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                running.append(float(loss.detach().cpu()))
            self.train_losses_.append(float(np.mean(running)))
        net.eval()
        return self

    # ------------------------------------------------------------------ inference
    def predict_proba(self, X) -> np.ndarray:
        torch = _torch()
        if self._net is None:
            raise RuntimeError("Model is not trained or loaded yet")
        self._ensure_net()
        net, device = self._net, self._device
        net.eval()
        texts = [str(t) for t in X]
        out = []
        with torch.no_grad():
            for b in self._batches(len(texts)):
                enc = {k: v.to(device) for k, v in self._tokenize([texts[i] for i in b]).items()
                       if k in ("input_ids", "attention_mask")}
                logits = net(**enc).logits.float()
                out.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, 2))

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    # ------------------------------------------------------------------ checkpoints
    def save(self, path: str, half: bool = True) -> None:
        """Write weights (optionally in float16 to halve the file) and the settings needed to reload."""
        torch = _torch()
        os.makedirs(path, exist_ok=True)
        state = {k: (v.half() if half and v.is_floating_point() else v).cpu()
                 for k, v in self._net.state_dict().items()}
        torch.save(state, os.path.join(path, "weights.pt"))
        meta = {"model_id": self.model_id, "max_length": self.max_length, "seed": self.seed,
                "epochs": self.epochs, "lr": self.lr, "batch_size": self.batch_size, "half": half}
        with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, path: str, tokenizer=None, network=None, device: str | None = None) -> "FineTunedClassifier":
        """Rebuild the base network, then load the saved weights (cast back to float32)."""
        torch = _torch()
        with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        obj = cls(model_id=meta["model_id"], epochs=meta["epochs"], lr=meta["lr"], batch_size=meta["batch_size"],
                  max_length=meta["max_length"], seed=meta["seed"], tokenizer=tokenizer, network=network,
                  device=device)
        obj._ensure_net()
        state = torch.load(os.path.join(path, "weights.pt"), map_location="cpu")
        current = obj._net.state_dict()
        state = {k: (v.float() if k in current and current[k].is_floating_point() else v) for k, v in state.items()}
        obj._net.load_state_dict(state)
        obj._net.eval()
        return obj


def make_finetuned(seed: int = 0, **kwargs) -> FineTunedClassifier:
    return FineTunedClassifier(seed=seed, **kwargs)


def run_finetune_experiment(source, target, make_model, seeds=(0, 1, 2, 3, 4), length_match: bool = False,
                            ckpt_dir: str | None = None, n_bins: int = 10):
    """Train one model per seed on the source corpus and score it on public data.

    For each seed: a leakage-safe split of the source (80% train, 20% test); optionally the training part is
    length-matched first (the shortcut control); the model is trained once; it is then scored on
    (a) the held-out part of the source (within-dataset) and (b) the target corpus, after rows of the target
    that also occur in the source are removed (transfer). One checkpoint per seed is saved if `ckpt_dir` is given.
    Inputs must already be cleaned. Only rates and scores are returned; no text is stored.
    `make_model(seed)` returns an untrained model with fit / predict / predict_proba.
    """
    import pandas as pd

    from .baselines import positive_scores
    from .controls import length_matched
    from .evaluation import compute_metrics
    from .schema import LABEL, TEXT
    from .splits import group_split
    from .transfer import remove_overlap

    tgt, removed = remove_overlap(source, target)
    rows = []
    for seed in seeds:
        train, test = group_split(source, seed=seed)
        if length_match:
            train = length_matched(train, n_bins=n_bins, seed=seed)
        model = make_model(seed)
        model.fit(train[TEXT].tolist(), train[LABEL].values)
        for name, frame in (("source_test (within)", test), ("source_train_part -> target", tgt)):
            X = frame[TEXT].tolist()
            pred = np.asarray(model.predict(X))
            res = compute_metrics(frame[LABEL].values, pred, positive_scores(model, X))
            rows.append({"condition": ("length_matched: " if length_match else "") + name, "seed": seed,
                         "n_train": len(train), "n_test": len(frame), "f1": res["f1"],
                         "balanced_accuracy": res["balanced_accuracy"], "roc_auc": res["roc_auc"],
                         "pred_positive_rate": float(pred.mean()), "test_positive_rate": float(frame[LABEL].mean())})
        if ckpt_dir and hasattr(model, "save"):
            model.save(os.path.join(ckpt_dir, f"seed_{seed}"))
    per_run = pd.DataFrame(rows)
    cols = ["f1", "balanced_accuracy", "roc_auc", "pred_positive_rate", "test_positive_rate"]
    summary = per_run.groupby("condition", sort=False)[cols].agg(["mean", "std"]).round(3)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    return per_run, summary.reset_index(), {"target_rows_removed_as_overlap": removed, "target_rows": len(tgt)}
