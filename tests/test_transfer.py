import pandas as pd

from depdetect.loading import standardise
from depdetect.pipeline import clean_all, synthetic_datasets
from depdetect.schema import LABEL, TEXT
from depdetect.transfer import remove_overlap, run_transfer


def test_exclude_values_drops_rows_before_mapping():
    raw = pd.DataFrame({"text": list("abcd"), "label": ["minimum", "mild", "moderate", "severe"]})
    cfg = {"name": "t", "text_column": "text", "label_column": "label", "positive_values": ["moderate", "severe"],
           "negative_values": ["minimum"], "exclude_values": ["mild"]}
    out = standardise(raw, cfg)
    assert out[TEXT].tolist() == ["a", "c", "d"] and out[LABEL].tolist() == [0, 1, 1]


def test_unlisted_label_still_raises_without_exclusion():
    raw = pd.DataFrame({"text": ["a", "b"], "label": ["minimum", "mild"]})
    cfg = {"name": "t", "text_column": "text", "label_column": "label", "positive_values": ["severe"],
           "negative_values": ["minimum"]}
    try:
        standardise(raw, cfg)
        assert False
    except ValueError:
        pass


def test_remove_overlap_removes_shared_texts_only():
    a = pd.DataFrame({TEXT: ["same text", "only a"], LABEL: [1, 0]})
    b = pd.DataFrame({TEXT: ["Same  text!", "only b"], LABEL: [0, 1]})
    kept, removed = remove_overlap(a, b)
    assert removed == 1 and kept[TEXT].tolist() == ["only b"]


def test_run_transfer_shapes_and_no_text_in_output():
    dfs, _ = synthetic_datasets()
    cleaned, _ = clean_all(dfs)
    per_run, summary, info = run_transfer(cleaned["synthA"], cleaned["synthB"], seeds=(0, 1))
    conds = set(per_run["condition"])
    assert {"source_full -> target", "target_within (reference)", "target_full -> source",
            "baseline_majority on target", "baseline_keyword on target"} <= conds
    assert 0.0 <= per_run["f1"].min() and per_run["f1"].max() <= 1.0
    assert "length_only_auc_within_target" in info
    texts = set(cleaned["synthA"][TEXT]) | set(cleaned["synthB"][TEXT])
    flat = " ".join(list(map(str, per_run.values.ravel().tolist())) + list(map(str, summary.values.ravel().tolist())))
    assert not any(t in flat for t in list(texts)[:50])
