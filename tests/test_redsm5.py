"""Tests for the ReDSM5 loader. All data here is invented; the real files are never used."""

import pandas as pd
import pytest

from depdetect.loading import load_dataset_from_config
from depdetect.redsm5 import derive_post_labels
from depdetect.schema import LABEL


def _frames():
    posts = pd.DataFrame({"post_id": [f"p{i}" for i in range(1, 7)],
                          "text": [f"invented post number {i}" for i in range(1, 7)]})
    annotations = pd.DataFrame({
        "post_id": ["p1", "p2", "p3", "p5", "p5", "p6", "p6"],
        "DSM5_symptom": ["FATIGUE", "SLEEP_ISSUES", "SPECIAL_CASE", "ANHEDONIA", "SPECIAL_CASE",
                         "FATIGUE", "SPECIAL_CASE"],
        "status": [1, 0, 1, 1, 1, 0, 1],
    })
    return posts, annotations


def test_label_rule_covers_every_case():
    posts, annotations = _frames()
    labels = dict(zip(*derive_post_labels(posts, annotations)[["post_id", "label_raw"]].values.T))
    assert labels["p1"] == "positive"      # a present DSM-5 symptom
    assert labels["p2"] == "negative"      # annotated, only absent items
    assert labels["p3"] == "ambiguous"     # only SPECIAL_CASE present
    assert labels["p4"] == "ambiguous"     # no annotation rows
    assert labels["p5"] == "positive"      # DSM-5 symptom plus SPECIAL_CASE
    assert labels["p6"] == "ambiguous"     # absent DSM-5 item plus present SPECIAL_CASE only


def test_missing_columns_raise_with_available_columns():
    posts, annotations = _frames()
    with pytest.raises(KeyError, match="Available columns"):
        derive_post_labels(posts.rename(columns={"text": "body"}), annotations)
    with pytest.raises(KeyError, match="Available columns"):
        derive_post_labels(posts, annotations.drop(columns=["status"]))


def test_unknown_post_id_duplicate_post_and_bad_status_raise():
    posts, annotations = _frames()
    extra = pd.concat([annotations, pd.DataFrame({"post_id": ["zzz"], "DSM5_symptom": ["FATIGUE"], "status": [1]})])
    with pytest.raises(ValueError, match="not in the posts file"):
        derive_post_labels(posts, extra)
    with pytest.raises(ValueError, match="duplicate"):
        derive_post_labels(pd.concat([posts, posts.iloc[:1]]), annotations)
    bad = annotations.copy()
    bad.loc[0, "status"] = 2
    with pytest.raises(ValueError, match="Unexpected status"):
        derive_post_labels(posts, bad)


def _cfg(tmp_path, exclude=None):
    posts, annotations = _frames()
    posts.to_csv(tmp_path / "posts.csv", index=False)
    annotations.to_csv(tmp_path / "annotations.csv", index=False)
    cfg = {"name": "redsm5", "source": "redsm5", "posts_path": str(tmp_path / "posts.csv"),
           "annotations_path": str(tmp_path / "annotations.csv"), "text_column": "text",
           "label_column": "label_raw", "positive_values": ["positive"],
           "negative_values": ["negative", "ambiguous"]}
    if exclude:
        cfg["exclude_values"] = exclude
    return cfg


def test_primary_rule_maps_ambiguous_to_negative(tmp_path):
    df = load_dataset_from_config(_cfg(tmp_path))
    assert len(df) == 6
    assert int(df[LABEL].sum()) == 2          # p1 and p5


def test_sensitivity_rule_drops_ambiguous_posts(tmp_path):
    df = load_dataset_from_config(_cfg(tmp_path, exclude=["ambiguous"]))
    assert len(df) == 3                       # p1, p2, p5
    assert int(df[LABEL].sum()) == 2
