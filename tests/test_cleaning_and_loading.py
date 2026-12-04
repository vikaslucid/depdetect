import pandas as pd
import pytest

from depdetect.cleaning import deduplicate, normalise_text
from depdetect.loading import LabelMappingError, map_labels, standardise
from depdetect.schema import LABEL, TEXT


def test_normalise_ignores_case_punctuation_urls():
    assert normalise_text("Hello,  WORLD! http://x.com/a") == "hello world"
    assert normalise_text(None) == ""


def test_deduplicate_removes_copies_and_conflicts():
    df = pd.DataFrame({
        TEXT: ["a b c", "A b, c!", "same", "same", "", "unique one"],
        LABEL: [1, 1, 0, 1, 0, 0],
    })
    out, stats = deduplicate(df)
    assert sorted(out[TEXT]) == ["a b c", "unique one"]
    assert stats["dropped_empty"] == 1
    assert stats["conflicting_texts"] == 1
    assert stats["dropped_conflicting_rows"] == 2
    assert stats["dropped_duplicates"] == 1


def test_map_labels_strict():
    assert map_labels(["yes", "no", "yes"], ["yes"], ["no"]) == [1, 0, 1]
    with pytest.raises(LabelMappingError):
        map_labels(["yes", "maybe"], ["yes"], ["no"])
    with pytest.raises(LabelMappingError):
        map_labels([1], [1], [1])


def test_standardise_reports_missing_columns():
    raw = pd.DataFrame({"body": ["x"], "y": [1]})
    cfg = {"name": "d", "text_column": "text", "label_column": "y",
           "positive_values": [1], "negative_values": [0]}
    with pytest.raises(KeyError):
        standardise(raw, cfg)


def test_standardise_builds_schema():
    raw = pd.DataFrame({"body": ["x", "y"], "y": [1, 0], "who": ["u1", "u2"]})
    cfg = {"name": "d", "text_column": "body", "label_column": "y", "user_column": "who",
           "positive_values": [1], "negative_values": [0]}
    out = standardise(raw, cfg)
    assert list(out["label"]) == [1, 0]
    assert list(out["user_id"]) == ["u1", "u2"]
    assert set(out["orig_split"]) == {"all"}
