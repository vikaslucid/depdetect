"""Platform probe: does the model call ordinary tweets "depression"?

If a dataset's negative class is made of tweets and its positive class of forum
posts, a model can score well by recognising the platform. This probe tests that
directly: train on the dataset, then score a sample of ordinary tweets from a
different, unrelated corpus (for example TweetEval) and report only RATES.

Reading the result:
* A very low share of tweets predicted "depression" is what the platform idea
  predicts, but it is NOT proof: tweets are also short, informal and mostly not
  about depression, so a genuinely good detector would also say "no" to most.
* The more useful signal is the split by tweet group (e.g. emotionally negative
  tweets versus positive ones) and the comparison of the two training variants.
  If sad tweets are NOT flagged any more than happy tweets, the model is not
  responding to sad content, which supports the style explanation.

No tweet text is stored or printed; outputs are counts and rates only.
"""

from __future__ import annotations

import io
import json
import re
import urllib.request

import numpy as np
import pandas as pd

from .baselines import get_model, positive_scores
from .controls import length_matched
from .schema import LABEL, TEXT

_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


def clean_like_dataset(text: str) -> str:
    """Rough match to the Kaggle set's cleaning: lower case, no URLs or punctuation.

    The original cleaning also changed numbers and word endings, which this does
    not copy, so a small preprocessing mismatch remains and must be stated.
    """
    t = _URL.sub(" ", str(text).lower())
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


_FALLBACK_HELP = (
    "Could not get the tweets from Hugging Face. Download a parquet or csv file by hand (on the dataset's "
    "'Files and versions' tab) and pass it with --tweets-csv <file> (a .csv or .parquet file), adding "
    "--group-column <column> to split the tweets by a label column."
)


def _http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "depdetect-research"})
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - fixed https hosts
        return resp.read()


def load_tweets_hf(hf_id: str = "cardiffnlp/tweet_eval", config: str = "emotion", n: int = 5000, seed: int = 0,
                   text_column: str = "text", group_column: str | None = "label",
                   group_names: dict | None = None, splits=("train", "validation", "test"),
                   _fetch=_http_get) -> pd.DataFrame:
    """Download a labelled tweet corpus as parquet through Hugging Face's dataset server.

    This avoids dataset loading scripts (which current `datasets` versions refuse)
    by asking the server for the auto-converted parquet files, then reads them
    with pandas. Returns a random sample of at most n rows; `group_names` maps raw
    label values to readable names.
    """
    try:
        listing = json.loads(_fetch(f"https://datasets-server.huggingface.co/parquet?dataset={hf_id}"))
        files = listing.get("parquet_files") or listing.get("parquet") or []
        configs = sorted({f["config"] for f in files})
        if config not in configs:
            raise ValueError(f"config '{config}' not found for {hf_id}; available: {configs}")
        frames = [pd.read_parquet(io.BytesIO(_fetch(f["url"])))
                  for f in files if f["config"] == config and f["split"] in splits]
        if not frames:
            raise ValueError(f"no parquet files for config '{config}' in splits {list(splits)}")
    except Exception as exc:  # noqa: BLE001 - give one clear message
        raise RuntimeError(_FALLBACK_HELP + f" Error: {type(exc).__name__}: {str(exc)[:200]}") from exc
    df = pd.concat(frames, ignore_index=True)
    if len(df) > n:
        df = df.sample(n=n, random_state=seed).reset_index(drop=True)
    out = pd.DataFrame({TEXT: df[text_column].astype(str).values})
    if group_column and group_column in df.columns:
        names = group_names or {}
        out["group"] = [names.get(v, str(v)) for v in df[group_column].tolist()]
    return out


def load_tweets_csv(path: str, text_column: str = "text", group_column: str | None = None,
                    n: int | None = None, seed: int = 0) -> pd.DataFrame:
    """Read tweets from a local .csv or .parquet file (a random sample of n rows if given)."""
    if path.lower().endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, encoding="latin-1")
    if n and len(df) > n:
        df = df.sample(n=n, random_state=seed)
    out = pd.DataFrame({TEXT: df[text_column].astype(str).values})
    if group_column and group_column in df.columns:
        out["group"] = df[group_column].astype(str).values
    return out


def probe_model(train: pd.DataFrame, probe: pd.DataFrame, model_name: str = "tfidf_lr",
                seed: int = 0, n_bins: int = 10) -> pd.DataFrame:
    """Train on `train` (two variants) and report positive-prediction rates on `probe`."""
    probe = probe.copy()
    probe[TEXT] = probe[TEXT].map(clean_like_dataset)
    probe = probe[probe[TEXT].str.len() > 0].reset_index(drop=True)
    variants = {"train_full": train}
    matched = length_matched(train, n_bins=n_bins, seed=seed)
    if matched[LABEL].nunique() == 2 and len(matched) >= 40:
        variants["train_length_matched"] = matched

    rows = []
    for name, tr in variants.items():
        model = get_model(model_name, seed)
        model.fit(tr[TEXT].tolist(), tr[LABEL].values)
        X = probe[TEXT].tolist()
        pred = np.asarray(model.predict(X))
        score = positive_scores(model, X)
        groups = [("all", np.ones(len(probe), dtype=bool))]
        if "group" in probe.columns:
            groups += [(f"group={g}", (probe["group"] == g).values) for g in sorted(probe["group"].unique())]
        for gname, mask in groups:
            if mask.sum() == 0:
                continue
            rows.append({
                "train_variant": name, "n_train": len(tr), "probe_group": gname, "n_probe": int(mask.sum()),
                "share_predicted_depression": round(float(pred[mask].mean()), 4),
                "mean_score": round(float(np.mean(score[mask])), 4),
            })
    return pd.DataFrame(rows)
