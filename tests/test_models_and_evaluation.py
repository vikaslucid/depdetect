import numpy as np
import pandas as pd

from depdetect.baselines import KeywordBaseline, get_model
from depdetect.cleaning import deduplicate
from depdetect.evaluation import compute_metrics, run_cross, run_within
from depdetect.schema import LABEL, TEXT
from depdetect.synthetic import make_synthetic


def test_keyword_baseline():
    m = KeywordBaseline().fit(["x"], [0])
    assert list(m.predict(["I feel so sad", "nice day"])) == [1, 0]
    assert m.decision_function(["sad and lonely"])[0] == 2


def test_compute_metrics_perfect_and_single_class():
    y = np.array([0, 1, 1, 0])
    res = compute_metrics(y, y, y.astype(float))
    assert res["f1"] == 1.0 and res["roc_auc"] == 1.0
    one = compute_metrics(np.array([1, 1]), np.array([1, 0]), np.array([0.9, 0.1]))
    assert np.isnan(one["roc_auc"])


def test_within_runs_and_beats_majority():
    cleaned, _ = deduplicate(make_synthetic(n=400, seed=3))
    res = run_within({"d": cleaned}, ["majority", "tfidf_lr"], seed=0)
    maj = res[res.model == "majority"].iloc[0]
    lr = res[res.model == "tfidf_lr"].iloc[0]
    assert maj["f1"] == 0.0
    assert lr["f1"] > 0.9  # synthetic task is easy by construction


def test_cross_dataset_shift_hurts():
    a, _ = deduplicate(make_synthetic(n=400, seed=1, name="a"))
    b, _ = deduplicate(make_synthetic(n=400, seed=2, alt_vocab=True, name="b"))
    within = run_within({"a": a}, ["tfidf_lr"], seed=0).iloc[0]["f1"]
    cross = run_cross({"a": a, "b": b}, ["tfidf_lr"], seed=0)
    ab = cross[(cross.train_on == "a") & (cross.test_on == "b")].iloc[0]
    assert ab["f1"] < within  # vocabulary shift must reduce performance


def test_cross_removes_overlapping_texts():
    a = pd.DataFrame({TEXT: [f"alpha {i}" for i in range(30)] + [f"beta {i}" for i in range(30)],
                      LABEL: [1] * 30 + [0] * 30})
    b = pd.concat([a.iloc[:10], a.iloc[30:40],
                   pd.DataFrame({TEXT: [f"gamma {i}" for i in range(10)] + [f"delta {i}" for i in range(10)],
                                 LABEL: [1] * 10 + [0] * 10})], ignore_index=True)
    res = run_cross({"a": a, "b": b}, ["majority"], seed=0)
    row = res[(res.train_on == "a") & (res.test_on == "b")].iloc[0]
    assert row["test_rows_removed_as_overlap"] == 20
    assert row["n_test"] == 20


def test_get_model_unknown():
    import pytest
    with pytest.raises(ValueError):
        get_model("nope")
