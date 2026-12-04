import pandas as pd

from depdetect.cleaning import deduplicate
from depdetect.schema import LABEL, TEXT
from depdetect.shortcuts import (
    length_only_auc, length_report, near_duplicate_leakage,
    near_duplicate_rows_within, run_shortcut_checks, top_predictive_words,
)
from depdetect.splits import group_split
from depdetect.synthetic import make_synthetic


def _length_confounded(n=200):
    short = [f"short text number {i}" for i in range(n)]
    long = [("a much longer text " + " ".join(f"w{j}" for j in range(40)) + f" {i}") for i in range(n)]
    return pd.DataFrame({TEXT: short + long, LABEL: [0] * n + [1] * n})


def test_length_report_and_auc_detect_length_shortcut():
    df = _length_confounded()
    rep = length_report(df)
    assert rep["label_1"]["median_words"] > rep["label_0"]["median_words"]
    train, test = group_split(df, seed=0)
    assert length_only_auc(train, test) > 0.95


def test_length_auc_near_chance_when_lengths_match():
    df, _ = deduplicate(make_synthetic(n=600, seed=5))
    train, test = group_split(df, seed=5)
    assert 0.3 < length_only_auc(train, test) < 0.7


def test_top_words_find_class_words():
    df, _ = deduplicate(make_synthetic(n=600, seed=2))
    train, _test = group_split(df, seed=2)
    words = top_predictive_words(train, k=10, min_df=5)
    pos_vocab = {"low", "tired", "worth", "sleep", "empty", "heavy", "feel", "feeling", "seems"}
    neg_vocab = {"football", "match", "pasta", "dinner", "assignment", "walked", "park", "cooked", "finished"}
    assert pos_vocab & set(words["positive_class"])
    assert neg_vocab & set(words["negative_class"])


def test_near_duplicate_leakage_detects_reworded_copy():
    base = "the quick brown fox jumps over the lazy dog near the quiet river bank"
    fillers = [f"filler sentence {i} about topic{i} and subject{i} with detail{i} words{i}" for i in range(20)]
    train = pd.DataFrame({TEXT: [base] + fillers, LABEL: [1] + [0] * 20})
    test = pd.DataFrame({TEXT: [base + " today", "completely unrelated zebra sentence xylophone"], LABEL: [1, 0]})
    res = near_duplicate_leakage(train, test, threshold=0.9)
    assert res["test_rows_with_near_duplicate_in_train"] == 1
    assert res["flagged_rows_where_copy_has_same_label"] == 1


def test_near_duplicates_within_ignores_self():
    unique = pd.DataFrame({TEXT: [f"unique sentence {i} topic{i} subject{i} detail{i}" for i in range(20)],
                           LABEL: [0] * 20})
    assert near_duplicate_rows_within(unique, threshold=0.9)["rows_with_near_duplicate"] == 0
    pair = pd.concat([unique, pd.DataFrame({TEXT: ["unique sentence 3 topic3 subject3 detail3 extra"], LABEL: [0]})],
                     ignore_index=True)
    assert near_duplicate_rows_within(pair, threshold=0.8)["rows_with_near_duplicate"] >= 2


def test_run_shortcut_checks_returns_all_sections():
    df, _ = deduplicate(make_synthetic(n=400, seed=7))
    train, test = group_split(df, seed=7)
    res = run_shortcut_checks(train, test, df)
    assert set(res) == {"length_by_class", "length_only_auc_on_test", "top_predictive_words",
                        "near_duplicates_within_dataset", "near_duplicate_leakage_train_to_test"}


def test_leakage_and_within_checks_agree_on_unique_tokens():
    """Regression: texts that differ only by a unique token must not count as near-copies."""
    df, _ = deduplicate(make_synthetic(n=1000, seed=11, duplicate_rate=0.0))
    train, test = group_split(df, seed=1)
    within = near_duplicate_rows_within(df, threshold=0.9)["rows_with_near_duplicate"]
    leak = near_duplicate_leakage(train, test, threshold=0.9)["test_rows_with_near_duplicate_in_train"]
    assert within == 0 and leak == 0
