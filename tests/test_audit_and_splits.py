import pandas as pd
import pytest

from depdetect.audit import audit_dataset, cross_dataset_overlap
from depdetect.cleaning import deduplicate
from depdetect.schema import LABEL, TEXT, USER
from depdetect.splits import assert_no_group_overlap, group_split
from depdetect.synthetic import make_synthetic


def test_audit_counts_duplicates_and_conflicts():
    df = make_synthetic(n=200, seed=0, duplicate_rate=0.1)
    res = audit_dataset(df, {"original_source": "x", "license_note": "mit"})
    assert res["duplicate_extra_rows"] >= 20
    assert res["conflicting_label_texts"] == 1
    assert res["review_flags"] == []
    assert any("duplicate" in w for w in res["warnings"])


def test_audit_flags_missing_provenance():
    df = make_synthetic(n=50, seed=0)
    res = audit_dataset(df, {})
    assert len(res["review_flags"]) == 2


def test_audit_detects_split_overlap():
    df = pd.DataFrame({TEXT: ["same text", "same text", "other"], LABEL: [1, 1, 0],
                       "orig_split": ["train", "test", "test"]})
    res = audit_dataset(df)
    assert res["original_split_overlap"]["test & train"] == 1


def test_cross_dataset_overlap_matrix():
    a = pd.DataFrame({TEXT: ["one", "two"], LABEL: [0, 1]})
    b = pd.DataFrame({TEXT: ["Two!", "three"], LABEL: [1, 0]})
    m = cross_dataset_overlap({"a": a, "b": b})
    assert m.loc["a", "b"] == 1 and m.loc["a", "a"] == 2


def test_split_no_leakage_without_users():
    df, _ = deduplicate(make_synthetic(n=300, seed=1))
    train, test = group_split(df, seed=1)
    assert_no_group_overlap(train, test)
    assert not set(train[TEXT]) & set(test[TEXT])


def test_split_keeps_users_together():
    df, _ = deduplicate(make_synthetic(n=300, seed=1, with_users=True))
    train, test = group_split(df, seed=1)
    assert not set(train[USER]) & set(test[USER])


def test_assert_no_group_overlap_raises():
    df, _ = deduplicate(make_synthetic(n=100, seed=1, with_users=True))
    with pytest.raises(AssertionError):
        assert_no_group_overlap(df, df)
