import io
import json

import pandas as pd
import pytest

from depdetect.cleaning import deduplicate
from depdetect.probe import clean_like_dataset, load_tweets_csv, probe_model
from depdetect.schema import LABEL, TEXT
from depdetect.synthetic import make_synthetic


def test_clean_like_dataset_lowercases_and_strips_urls_and_punctuation():
    out = clean_like_dataset("Hello @User!! See http://x.co/abc  NOW, ok?")
    assert out == "hello user see now ok"


def test_probe_rates_follow_the_content_the_model_learned():
    train, _ = deduplicate(make_synthetic(n=600, seed=3))
    other = make_synthetic(n=600, seed=77)
    probe = pd.concat([
        other[other[LABEL] == 1][[TEXT]].assign(group="mood"),
        other[other[LABEL] == 0][[TEXT]].assign(group="mundane"),
    ], ignore_index=True)
    res = probe_model(train, probe, seed=0)
    full = res[res.train_variant == "train_full"].set_index("probe_group")
    assert full.loc["group=mood", "share_predicted_depression"] > 0.8
    assert full.loc["group=mundane", "share_predicted_depression"] < 0.2
    assert set(res.train_variant) >= {"train_full"}


def test_probe_reports_rates_only_no_text():
    train, _ = deduplicate(make_synthetic(n=300, seed=4))
    probe = make_synthetic(n=60, seed=5)[[TEXT]]
    res = probe_model(train, probe)
    assert TEXT not in res.columns
    assert res["share_predicted_depression"].between(0, 1).all()


def test_load_tweets_csv_reads_text_and_group(tmp_path):
    p = tmp_path / "t.csv"
    pd.DataFrame({"text": ["a b c", "d e f", "g h i"], "sentiment": [0, 4, 0]}).to_csv(p, index=False)
    df = load_tweets_csv(str(p), "text", "sentiment")
    assert list(df.columns) == [TEXT, "group"] and len(df) == 3


def test_load_tweets_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    p = tmp_path / "t.parquet"
    pd.DataFrame({"text": ["a b", "c d", "e f", "g h"], "sentiment": [0, 4, 0, 4]}).to_parquet(p)
    df = load_tweets_csv(str(p), "text", "sentiment", n=3, seed=0)
    assert len(df) == 3 and set(df.columns) == {TEXT, "group"}


def _fake_server(config_to_rows):
    """A fake HTTP fetcher that mimics the Hugging Face dataset server and parquet files."""
    files, blobs = [], {}
    for config, splits in config_to_rows.items():
        for split, rows in splits.items():
            url = f"https://example.org/{config}/{split}.parquet"
            buf = io.BytesIO()
            pd.DataFrame(rows).to_parquet(buf)
            blobs[url] = buf.getvalue()
            files.append({"dataset": "d/x", "config": config, "split": split, "url": url})
    listing = json.dumps({"parquet_files": files}).encode()

    def fetch(url):
        if url.startswith("https://datasets-server.huggingface.co/parquet"):
            return listing
        return blobs[url]
    return fetch


def test_load_tweets_hf_reads_parquet_through_the_dataset_server():
    pytest.importorskip("pyarrow")
    rows = lambda k: [{"text": f"tweet {i}", "label": i % 4} for i in range(k)]  # noqa: E731
    fetch = _fake_server({"emotion": {"train": rows(40), "test": rows(20)}, "sentiment": {"train": rows(10)}})
    from depdetect.probe import load_tweets_hf
    df = load_tweets_hf("d/x", "emotion", n=30, seed=0, group_names={0: "anger", 1: "joy", 2: "optimism", 3: "sadness"},
                        _fetch=fetch)
    assert len(df) == 30 and set(df["group"]) <= {"anger", "joy", "optimism", "sadness"}
    assert list(df.columns) == [TEXT, "group"]


def test_load_tweets_hf_unknown_config_lists_the_available_ones():
    pytest.importorskip("pyarrow")
    fetch = _fake_server({"emotion": {"train": [{"text": "a", "label": 0}]}})
    from depdetect.probe import load_tweets_hf
    with pytest.raises(RuntimeError) as err:
        load_tweets_hf("d/x", "nonsense", _fetch=fetch)
    assert "emotion" in str(err.value) and "--tweets-csv" in str(err.value)


def test_load_tweets_hf_network_failure_gives_the_manual_fallback():
    def broken(url):
        raise OSError("no network")
    from depdetect.probe import load_tweets_hf
    with pytest.raises(RuntimeError) as err:
        load_tweets_hf(_fetch=broken)
    assert "--tweets-csv" in str(err.value) and "no network" in str(err.value)
