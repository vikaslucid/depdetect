import numpy as np
import pandas as pd
import pytest

from depdetect.review import CATEGORIES, select_false_positives, summarise_tally
from depdetect.schema import LABEL, TEXT


def test_selects_only_negative_rows_predicted_positive():
    df = pd.DataFrame({TEXT: list("abcdef"), LABEL: [0, 0, 0, 1, 1, 0]})
    pred = np.array([1, 0, 1, 1, 0, 1])
    out = select_false_positives(df, pred, n=10, seed=0)
    assert sorted(out[TEXT]) == ["a", "c", "f"]


def test_sample_is_capped_and_reproducible():
    df = pd.DataFrame({TEXT: [str(i) for i in range(50)], LABEL: [0] * 50})
    pred = np.ones(50, dtype=int)
    a = select_false_positives(df, pred, n=20, seed=3)
    b = select_false_positives(df, pred, n=20, seed=3)
    assert len(a) == 20 and a[TEXT].tolist() == b[TEXT].tolist()


def test_no_false_positives_gives_empty_frame():
    df = pd.DataFrame({TEXT: ["a", "b"], LABEL: [0, 1]})
    assert select_false_positives(df, np.array([0, 1]), n=5, seed=0).empty


def test_summarise_counts_and_ignores_blanks_and_case():
    tally = pd.DataFrame({"item": range(1, 6), "category": ["A", "a", "B", "", None]})
    out = summarise_tally(tally).set_index("category")
    assert out.loc["A", "count"] == 2 and out.loc["B", "count"] == 1 and out["count"].sum() == 3
    assert out.loc["A", "share"] == pytest.approx(0.67, abs=0.01)
    assert set(out.index) == set(CATEGORIES)


def test_summarise_rejects_unknown_letters():
    with pytest.raises(ValueError):
        summarise_tally(pd.DataFrame({"item": [1], "category": ["Z"]}))


def test_agreement_perfect_and_partial():
    from depdetect.review import agreement
    a = pd.DataFrame({"item": [1, 2, 3, 4], "category": ["A", "B", "C", "E"]})
    same = agreement(a, a)
    assert same["agree"] == 4 and same["kappa"] == 1.0 and same["differ_items"] == []
    b = pd.DataFrame({"item": [1, 2, 3, 4], "category": ["A", "B", "E", "C"]})
    part = agreement(a, b)
    assert part["agree"] == 2 and part["percent"] == 0.5 and part["differ_items"] == [3, 4]


def test_agreement_ignores_blank_items_and_rejects_bad_letters():
    from depdetect.review import agreement
    a = pd.DataFrame({"item": [1, 2, 3], "category": ["A", "", "B"]})
    b = pd.DataFrame({"item": [1, 2, 3], "category": ["A", "C", None]})
    assert agreement(a, b)["n"] == 1
    with pytest.raises(ValueError):
        agreement(a, pd.DataFrame({"item": [1], "category": ["Z"]}))
