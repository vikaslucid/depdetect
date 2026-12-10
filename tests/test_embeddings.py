import numpy as np
import pandas as pd

from depdetect.embeddings import EmbeddingTransformer, make_minilm_lr
from depdetect.schema import LABEL, TEXT
from depdetect.transfer import run_transfer


def fake_encoder_factory():
    calls = []

    def encode(texts):
        calls.append(list(texts))
        # toy 3-d "embedding" with comparable scales: vowels/10, length/10, 5 if the word 'sad' appears
        return np.array([[sum(c in "aeiou" for c in t) / 10, len(t) / 10, 5.0 * ("sad" in t)] for t in texts], dtype=float)

    return encode, calls


def test_transformer_caches_each_text_once():
    enc, calls = fake_encoder_factory()
    tr = EmbeddingTransformer(encoder=enc)
    a = tr.transform(["i am sad", "fine day", "i am sad"])
    b = tr.transform(["fine day", "new text"])
    assert a.shape == (3, 3) and b.shape == (2, 3)
    assert sorted(t for c in calls for t in c) == ["fine day", "i am sad", "new text"]  # no repeats


def test_pipeline_learns_a_separable_toy_task():
    enc, _ = fake_encoder_factory()
    pipe = make_minilm_lr(seed=0, encoder=enc)
    X = ["so sad today", "sad and tired", "sad again", "lovely walk", "nice dinner", "good game"] * 5
    y = [1, 1, 1, 0, 0, 0] * 5
    pipe.fit(X, y)
    assert pipe.predict(["very sad", "nice lunch"]).tolist() == [1, 0]


def test_transfer_runs_with_the_embedding_model(monkeypatch):
    enc, _ = fake_encoder_factory()
    import depdetect.embeddings as emb
    monkeypatch.setattr(emb, "_SHARED", EmbeddingTransformer(encoder=enc))
    rng = np.random.default_rng(0)
    def make(n, pos_word):
        rows = []
        for i in range(n):
            pos = i % 2 == 0
            rows.append(("%s %s %d" % (pos_word if pos else "plain", "word" * int(rng.integers(1, 5)), i), int(pos)))
        return pd.DataFrame(rows, columns=[TEXT, LABEL])
    src, tgt = make(120, "sad"), make(80, "sad")
    tgt[TEXT] = tgt[TEXT] + " extra"
    per_run, summary, info = run_transfer(src, tgt, seeds=(0, 1), model_name="minilm_lr")
    assert "source_full -> target" in summary["condition"].tolist()
    assert per_run["roc_auc"].between(0, 1).all()
