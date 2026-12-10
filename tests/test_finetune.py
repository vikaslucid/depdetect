"""Tests for the fine-tuned transformer wrapper. A tiny network and a word-hashing tokenizer stand in for the
real model, so nothing is downloaded and all data here is invented."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from depdetect.baselines import get_model, positive_scores  # noqa: E402
from depdetect.finetune import FineTunedClassifier  # noqa: E402

VOCAB = 64


def fake_tokenizer(texts):
    """Hash each word to an id; pad to the longest text in the batch (0 = padding)."""
    rows = [[(sum(map(ord, w)) % (VOCAB - 1)) + 1 for w in str(t).lower().split()][:12] or [1] for t in texts]
    width = max(len(r) for r in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    mask = torch.zeros(len(rows), width, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r)
        mask[i, :len(r)] = 1
    return {"input_ids": ids, "attention_mask": mask}


class TinyNet(torch.nn.Module):
    """Mean of word embeddings -> 2 logits. Same call signature as a Hugging Face classification model."""

    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(VOCAB, 16, padding_idx=0)
        self.out = torch.nn.Linear(16, 2)

    def forward(self, input_ids, attention_mask):
        m = attention_mask.unsqueeze(-1).float()
        pooled = (self.emb(input_ids) * m).sum(1) / m.sum(1).clamp(min=1)
        return SimpleNamespace(logits=self.out(pooled))


def toy_data():
    X = ["so sad and empty today", "feel hopeless and sad", "sad lonely night", "empty and worthless sad",
         "lovely walk in the park", "nice dinner with friends", "good game last night", "fun trip to the beach"] * 6
    y = [1, 1, 1, 1, 0, 0, 0, 0] * 6
    return X, np.array(y)


def make(seed=0, **kw):
    return FineTunedClassifier(epochs=15, lr=5e-3, batch_size=8, seed=seed, tokenizer=fake_tokenizer,
                               network=TinyNet(), device="cpu", **kw)


def test_learns_a_separable_toy_task():
    X, y = toy_data()
    m = make().fit(X, y)
    assert m.predict(["so sad and hopeless", "nice walk with friends"]).tolist() == [1, 0]
    assert m.train_losses_[-1] < m.train_losses_[0]


def test_probabilities_are_valid_and_scores_are_the_positive_column():
    X, y = toy_data()
    m = make().fit(X, y)
    p = m.predict_proba(X[:5])
    assert p.shape == (5, 2) and np.allclose(p.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(positive_scores(m, X[:5]), p[:, 1])


def test_same_seed_gives_same_result():
    """Two runs with the same seed and the same starting weights give the same predictions,
    whatever random state the process was in before fit() was called."""
    X, y = toy_data()
    torch.manual_seed(5)
    net_a = TinyNet()
    torch.manual_seed(5)
    net_b = TinyNet()
    kw = dict(epochs=5, lr=5e-3, batch_size=8, seed=3, tokenizer=fake_tokenizer, device="cpu")
    torch.manual_seed(123)
    a = FineTunedClassifier(network=net_a, **kw).fit(X, y).predict_proba(X[:6])
    torch.manual_seed(999)
    b = FineTunedClassifier(network=net_b, **kw).fit(X, y).predict_proba(X[:6])
    assert np.allclose(a, b, atol=1e-6)


def test_checkpoint_round_trip(tmp_path):
    X, y = toy_data()
    m = make().fit(X, y)
    m.save(str(tmp_path / "seed_0"), half=True)
    meta = json.load(open(tmp_path / "seed_0" / "meta.json", encoding="utf-8"))
    assert meta["model_id"] == m.model_id and meta["half"] is True
    assert os.path.exists(tmp_path / "seed_0" / "weights.pt")
    loaded = FineTunedClassifier.load(str(tmp_path / "seed_0"), tokenizer=fake_tokenizer, network=TinyNet(), device="cpu")
    # float16 storage changes scores only slightly and must not flip the toy predictions
    assert np.allclose(m.predict_proba(X[:8]), loaded.predict_proba(X[:8]), atol=0.02)
    assert m.predict(X).tolist() == loaded.predict(X).tolist()


def test_rejects_bad_inputs_and_untrained_prediction():
    with pytest.raises(ValueError):
        make().fit(["a", "b"], [1])
    with pytest.raises(RuntimeError):
        FineTunedClassifier(tokenizer=fake_tokenizer).predict_proba(["x"])


def test_registered_under_the_name_finetuned():
    m = get_model("finetuned", seed=2)
    assert isinstance(m, FineTunedClassifier) and m.seed == 2


def test_experiment_runs_end_to_end_on_invented_data(tmp_path):
    from depdetect.cleaning import deduplicate
    from depdetect.finetune import run_finetune_experiment
    from depdetect.pipeline import synthetic_datasets

    dfs, _ = synthetic_datasets()
    src, _ = deduplicate(dfs["synthA"])
    tgt, _ = deduplicate(dfs["synthB"])

    def make_model(seed):
        torch.manual_seed(seed)
        return FineTunedClassifier(epochs=3, lr=5e-3, batch_size=16, seed=seed, tokenizer=fake_tokenizer,
                                   network=TinyNet(), device="cpu")

    per_run, summary, info = run_finetune_experiment(src, tgt, make_model, seeds=(0, 1), ckpt_dir=str(tmp_path))
    assert set(per_run["condition"]) == {"source_test (within)", "source_train_part -> target"}
    assert len(per_run) == 4 and per_run["f1"].between(0, 1).all()
    assert (tmp_path / "seed_0" / "weights.pt").exists() and (tmp_path / "seed_1" / "meta.json").exists()
    assert "f1_mean" in summary.columns and info["target_rows"] > 0
