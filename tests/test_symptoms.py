"""Tests for the per-symptom table. All data here is invented; the real ReDSM5 files are never used."""

import numpy as np
import pandas as pd
import pytest

from depdetect.symptoms import symptom_flags, symptom_table


def _annotations():
    return pd.DataFrame({
        "post_id": ["p1", "p1", "p2", "p3", "p3", "p4"],
        "DSM5_symptom": ["FATIGUE", "SLEEP_ISSUES", "FATIGUE", "SPECIAL_CASE", "ANHEDONIA", "FATIGUE"],
        "status": [1, 0, 1, 1, 0, 0],
    })


def test_flags_mark_only_present_dsm5_symptoms():
    flags = symptom_flags(_annotations())
    assert list(flags.columns) == ["ANHEDONIA", "FATIGUE", "SLEEP_ISSUES"]   # no SPECIAL_CASE column
    assert flags.loc["p1", "FATIGUE"] and not flags.loc["p1", "SLEEP_ISSUES"]
    assert flags.loc["p2", "FATIGUE"]
    assert not flags.loc["p3"].any()        # SPECIAL_CASE present only, and ANHEDONIA absent
    assert not flags.loc["p4"].any()


def test_flags_reject_bad_status():
    bad = _annotations()
    bad.loc[0, "status"] = 2
    with pytest.raises(ValueError):
        symptom_flags(bad)


def _scored_frame():
    # 20 negatives with low scores, 12 fatigue posts with high scores, 12 sleep posts with middling scores
    label = np.array([0] * 20 + [1] * 24)
    flags = pd.DataFrame({"FATIGUE": [False] * 20 + [True] * 12 + [False] * 12,
                          "SLEEP": [False] * 20 + [False] * 12 + [True] * 12})
    scores = np.array([0.1] * 20 + [0.9] * 12 + [0.1] * 12)
    pred = (scores > 0.5).astype(int)
    return scores, pred, label, flags


def test_table_separates_a_detected_symptom_from_a_missed_one():
    scores, pred, label, flags = _scored_frame()
    table = symptom_table(scores, pred, label, flags, n_boot=50).set_index("symptom")
    assert table.loc["FATIGUE", "auc_vs_negatives"] == 1.0
    assert table.loc["FATIGUE", "detected_rate"] == 1.0
    assert table.loc["SLEEP", "auc_vs_negatives"] == 0.5     # scored exactly like the negatives
    assert table.loc["SLEEP", "detected_rate"] == 0.0
    assert table.loc["any_symptom", "n_present"] == 24
    assert table.loc["FATIGUE", "n_negative"] == 20


def test_rare_symptom_gets_no_auc():
    scores, pred, label, flags = _scored_frame()
    flags["RARE"] = False
    flags.loc[20, "RARE"] = True
    table = symptom_table(scores, pred, label, flags, min_n=10, n_boot=20).set_index("symptom")
    assert table.loc["RARE", "n_present"] == 1
    assert np.isnan(table.loc["RARE", "auc_vs_negatives"])


def test_length_mismatch_is_rejected():
    scores, pred, label, flags = _scored_frame()
    with pytest.raises(ValueError):
        symptom_table(scores[:-1], pred, label, flags)
