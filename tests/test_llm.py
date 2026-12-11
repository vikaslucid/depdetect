"""Tests for the prompted-LLM baseline. A stand-in backend answers from keywords, so no model is loaded and all
data here is invented."""

import math
import os

import numpy as np
import pandas as pd
import pytest

from depdetect import llm
from depdetect.llm import (PROMPTS, LLMScorer, build_messages, run_llm_experiment, running_in_colab,
                           summarise_run, yes_no_from_top)


class FakeBackend:
    """Says Yes for posts containing 'sad', No otherwise; hedges ('Maybe') on posts containing 'hmm'."""

    def __init__(self):
        self.calls = 0

    def first_token_logprobs(self, messages_list):
        self.calls += len(messages_list)
        out = []
        for m in messages_list:
            post = m[-1]["content"].lower()
            if "hmm" in post:
                out.append({"Maybe": math.log(0.9), "Yes": math.log(0.05), "No": math.log(0.05)})
            elif "sad" in post:
                out.append({"Yes": math.log(0.9), " yes": math.log(0.05), "No": math.log(0.04)})
            else:
                out.append({"No": math.log(0.9), "Yes": math.log(0.05)})
        return out


def frame():
    texts = ["so sad and empty", "feel sad today", "very sad night", "lovely walk", "nice dinner", "good game",
             "sad again", "fun trip"] * 5
    labels = [1, 1, 1, 0, 0, 0, 1, 0] * 5
    return pd.DataFrame({"text": texts, "label": labels})


def test_three_fixed_prompts_each_ask_for_yes_or_no_and_hold_the_post():
    assert set(PROMPTS) == {"p1_direct", "p2_symptoms", "p3_screening"}
    for key, p in PROMPTS.items():
        assert "{post}" in p and "Yes or No" in p, key


def test_build_messages_truncates_and_reports_it():
    msgs, cut = build_messages("p1_direct", "a" * 50, max_chars=10)
    assert cut is True and "a" * 11 not in msgs[-1]["content"] and "a" * 10 in msgs[-1]["content"]
    msgs, cut = build_messages("p1_direct", "short", max_chars=10)
    assert cut is False and msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    with pytest.raises(ValueError):
        build_messages("nope", "x")


def test_yes_no_from_top_adds_spelling_variants_and_normalises():
    score, mass = yes_no_from_top({"Yes": math.log(0.6), " yes": math.log(0.2), "No": math.log(0.1), "Hmm": math.log(0.1)})
    assert mass == pytest.approx(0.9)
    assert score == pytest.approx(0.8 / 0.9)
    score, mass = yes_no_from_top({"Yes.": math.log(0.5), "NO": math.log(0.5)})
    assert score == pytest.approx(0.5) and mass == pytest.approx(1.0)


def test_no_mass_on_yes_or_no_gives_neutral_score_and_zero_mass():
    score, mass = yes_no_from_top({"I": math.log(0.9)})
    assert score == 0.5 and mass == 0.0


def test_scorer_separates_the_toy_task_and_has_the_model_interface():
    df = frame()
    s = LLMScorer(FakeBackend(), "p1_direct")
    assert s.fit(df.text, df.label) is s
    proba = s.predict_proba(df.text)
    assert proba.shape == (len(df), 2) and np.allclose(proba.sum(axis=1), 1)
    pred = s.predict(df.text)
    assert (pred == df.label.values).all()


def test_results_are_cached_so_predict_then_predict_proba_costs_one_pass():
    df = frame()
    backend = FakeBackend()
    s = LLMScorer(backend, "p1_direct")
    s.predict(df.text)
    first = backend.calls
    s.predict_proba(df.text)
    assert backend.calls == first
    assert first == df.text.nunique()          # repeated texts are only scored once


def test_unclear_answers_are_counted_not_hidden():
    s = LLMScorer(FakeBackend(), "p1_direct")
    res = s.score_texts(["hmm not sure", "so sad", "nice day"], log=lambda *_: None)
    assert res["unclear"].tolist() == [True, False, False]
    assert res["score"][0] == pytest.approx(0.5)


def test_summarise_run_reports_rates_and_metrics():
    df = frame()
    res = LLMScorer(FakeBackend(), "p1_direct").score_texts(df.text.tolist(), log=lambda *_: None)
    out = summarise_run(df.label.values, res)
    assert out["f1"] == pytest.approx(1.0) and out["roc_auc"] == pytest.approx(1.0)
    assert out["pred_positive_rate"] == pytest.approx(out["true_positive_rate"])
    assert out["unclear_rate"] == 0.0 and out["truncated_rate"] == 0.0 and out["n"] == len(df)


def test_experiment_runs_every_prompt_for_every_frame_and_stores_no_text():
    df = frame()
    table = run_llm_experiment({"toy": df, "toy2": df.iloc[:16].reset_index(drop=True)}, FakeBackend(),
                               log=lambda *_: None)
    assert len(table) == 2 * len(PROMPTS)
    assert set(table["prompt"]) == set(PROMPTS) and set(table["dataset"]) == {"toy", "toy2"}
    assert not any(table[c].dtype == object and table[c].str.contains("sad").any()
                   for c in table.columns if table[c].dtype == object)


def test_a_stopped_run_resumes_from_the_partial_file(tmp_path):
    df = frame()
    path = str(tmp_path / "partial.npz")
    first = LLMScorer(FakeBackend(), "p1_direct", batch_size=4)
    full = first.score_texts(df.text.tolist(), partial_path=path, progress_every=8, log=lambda *_: None)
    # simulate a stop after 16 posts by truncating the saved progress
    saved = dict(np.load(path))
    saved["done"] = np.array(16)
    np.savez(path, **saved)
    backend = FakeBackend()
    resumed = LLMScorer(backend, "p1_direct", batch_size=4).score_texts(
        df.text.tolist(), partial_path=path, progress_every=8, log=lambda *_: None)
    assert backend.calls <= len(df) - 16 and backend.calls > 0
    assert np.allclose(resumed["score"], full["score"])


def test_resume_is_refused_for_different_data(tmp_path):
    path = str(tmp_path / "partial.npz")
    LLMScorer(FakeBackend(), "p1_direct").score_texts(["so sad", "nice"], partial_path=path, log=lambda *_: None)
    backend = FakeBackend()
    LLMScorer(backend, "p1_direct").score_texts(["other text sad", "other nice"], partial_path=path,
                                                log=lambda *_: None)
    assert backend.calls == 2                  # nothing reused: fingerprints differ


def test_backend_returning_wrong_count_is_an_error():
    class Bad:
        def first_token_logprobs(self, m):
            return []
    with pytest.raises(RuntimeError):
        LLMScorer(Bad(), "p1_direct").predict(["a", "b"])


def test_colab_detection(monkeypatch):
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("COLAB_GPU", raising=False)
    assert running_in_colab() is False
    monkeypatch.setenv("COLAB_RELEASE_TAG", "x")
    assert running_in_colab() is True


def test_llamacpp_backend_checks_the_model_file_before_loading(tmp_path, monkeypatch):
    import sys
    import types
    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=object))
    with pytest.raises(FileNotFoundError):
        llm.LlamaCppBackend(str(tmp_path / "missing.gguf"))
