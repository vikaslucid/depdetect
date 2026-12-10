"""Frozen sentence-embedding model + logistic regression (the 'minilm_lr' model).

A pre-trained encoder (all-MiniLM-L6-v2) turns each text into a 384-number vector.
The encoder is never trained here ("frozen"); only a logistic regression on top is.
It answers one question: does a stronger text representation than TF-IDF change the
shortcut and transfer picture?

Design choices:
* The encoder is imported lazily, so the rest of the package and the tests run
  without torch or sentence-transformers installed.
* Embeddings are cached in memory by text, so the five seeds of a transfer run
  encode each text once (about 9,000 texts, a few minutes on a CPU), not five times.
* The encoder is injectable (`encoder=` a function list[str] -> array), which is how
  the unit tests run with no model download.
* Nothing is written to disk: the cache lives only in the running process, so no
  text or embedding of the gated ReDSM5 data is stored anywhere.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


def _default_encoder(model_id: str = MODEL_ID, batch_size: int = 64):
    """Build a function that encodes a list of texts with a sentence-transformers model."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:  # pragma: no cover - depends on the user's machine
        raise ImportError(
            "minilm_lr needs sentence-transformers: py -3.14 -m pip install sentence-transformers"
        ) from e
    model = SentenceTransformer(model_id, device="cpu")

    def encode(texts):
        return model.encode(list(texts), batch_size=batch_size, show_progress_bar=False,
                            convert_to_numpy=True, normalize_embeddings=True)

    return encode


class EmbeddingTransformer(BaseEstimator, TransformerMixin):
    """Turns texts into embedding vectors; stateless (nothing is learned), with a text cache."""

    def __init__(self, encoder=None, model_id: str = MODEL_ID):
        self.encoder = encoder
        self.model_id = model_id

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        texts = [str(t) for t in X]
        # Cache and lazily built encoder are kept in the instance's __dict__, not as
        # constructor parameters, so sklearn cloning never copies the loaded model.
        cache = self.__dict__.setdefault("_cache", {})
        missing = [t for t in dict.fromkeys(texts) if t not in cache]
        if missing:
            enc = self.encoder
            if enc is None:
                enc = self.__dict__.setdefault("_enc", _default_encoder(self.model_id))
            vecs = np.asarray(enc(missing), dtype=np.float32)
            for t, v in zip(missing, vecs):
                cache[t] = v
        return np.vstack([cache[t] for t in texts])


# One shared transformer per process: every get_model("minilm_lr") call reuses the
# same loaded encoder and cache, so seeds and conditions never re-encode a text.
_SHARED: EmbeddingTransformer | None = None


def make_minilm_lr(seed: int = 0, encoder=None) -> Pipeline:
    global _SHARED
    if encoder is not None:
        emb = EmbeddingTransformer(encoder=encoder)
    else:
        if _SHARED is None:
            _SHARED = EmbeddingTransformer()
        emb = _SHARED
    return Pipeline([
        ("embed", emb),
        ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed)),
    ])
