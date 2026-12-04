import numpy as np
import pandas as pd

from depdetect.controls import length_matched, mask_tokens, run_controls, run_controls_multiseed
from depdetect.schema import LABEL, TEXT
from depdetect.shortcuts import length_only_auc
from depdetect.splits import group_split

VOCAB = [f"word{i}" for i in range(300)]


def _texts(rng, lengths, prefix=""):
    return [(prefix + " " + " ".join(rng.choice(VOCAB, n))).strip() + f" id{rng.integers(10**9)}" for n in lengths]


def _length_confounded(n=600, seed=0):
    rng = np.random.default_rng(seed)
    pos = _texts(rng, rng.integers(15, 70, n))   # positives are longer
    neg = _texts(rng, rng.integers(3, 45, n))    # negatives are shorter, with overlap
    return pd.DataFrame({TEXT: pos + neg, LABEL: [1] * n + [0] * n})


def _artefact_confounded(n=500, seed=1):
    rng = np.random.default_rng(seed)
    pos = _texts(rng, rng.integers(8, 16, n))
    neg = _texts(rng, rng.integers(8, 16, n), prefix="quot twitter com")
    return pd.DataFrame({TEXT: pos + neg, LABEL: [1] * n + [0] * n})


def test_mask_tokens_is_whole_word_and_case_insensitive():
    df = pd.DataFrame({TEXT: ["Visit COM now", "common comet com."], LABEL: [0, 1]})
    out = mask_tokens(df, ["com"])
    assert out[TEXT].tolist() == ["Visit now", "common comet ."]


def test_length_matching_removes_length_shortcut():
    df = _length_confounded()
    tr, te = group_split(df, seed=0)
    before = length_only_auc(tr, te)
    m = length_matched(df, n_bins=10, seed=0)
    tr2, te2 = group_split(m, seed=0)
    after = length_only_auc(tr2, te2)
    assert before > 0.7
    assert after < before and abs(after - 0.5) < 0.15
    assert m[LABEL].mean() == 0.5          # classes balanced after matching


def test_artefact_removal_collapses_a_planted_shortcut():
    df = _artefact_confounded()
    res = run_controls(df, ks=(), min_df=5).set_index("condition")
    assert res.loc["original", "f1"] > 0.95
    assert res.loc["artefacts_removed", "f1"] < res.loc["original", "f1"] - 0.2


def test_top_words_removed_applies_to_train_and_test():
    df = _artefact_confounded()
    res = run_controls(df, ks=(5,), min_df=5).set_index("condition")
    assert "top_5_per_class_words_removed" in res.index
    assert res.loc["top_5_per_class_words_removed", "f1"] < res.loc["original", "f1"]


def test_run_controls_returns_expected_conditions():
    df = _length_confounded()
    res = run_controls(df, ks=(5,), min_df=5)
    assert {"original", "length_matched", "size_matched_random", "artefacts_removed", "matched_and_stripped"} <= set(res.condition)
    assert res[["f1", "roc_auc", "length_only_auc", "n_total"]].notna().all().all()


def test_top_words_removal_that_empties_vocabulary_does_not_crash():
    df = pd.DataFrame({TEXT: ["aa bb cc"] * 40 + ["dd ee ff"] * 40, LABEL: [1] * 40 + [0] * 40})
    df[TEXT] = [t + f" w{i}" for i, t in enumerate(df[TEXT])]
    res = run_controls(df, ks=(50,), min_df=1).set_index("condition")
    assert np.isnan(res.loc["top_50_per_class_words_removed", "f1"]) or res.loc["top_50_per_class_words_removed", "f1"] >= 0


def test_size_matched_random_has_same_size_as_length_matched():
    df = _length_confounded()
    res = run_controls(df, ks=(), min_df=5).set_index("condition")
    assert abs(res.loc["size_matched_random", "n_total"] - res.loc["length_matched", "n_total"]) <= 2
    # random sample keeps the length shortcut, matched one does not
    assert res.loc["size_matched_random", "length_only_auc"] > res.loc["length_matched", "length_only_auc"] + 0.1


def test_multiseed_summary_shapes_and_paired_change():
    df = _length_confounded()
    per_seed, summary = run_controls_multiseed(df, seeds=(0, 1, 2), ks=(), min_df=5)
    assert set(per_seed["seed"]) == {0, 1, 2}
    orig = summary.set_index("condition").loc["original"]
    assert orig["n_seeds"] == 3 and abs(orig["change_mean"]) < 1e-12
    assert {"f1_mean", "f1_sd", "change_mean", "change_sd"} <= set(summary.columns)
    # the paired change of the original condition is zero in every seed
    assert (per_seed[per_seed.condition == "original"]["f1_change_vs_original"] == 0).all()
