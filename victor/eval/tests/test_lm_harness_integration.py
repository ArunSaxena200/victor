"""Integration tests for the lm-evaluation-harness wrapper.

Skipped automatically if `lm_eval` is not installed in the current Python
environment (see README.md for the Windows MAX_PATH install caveat this
project hit and worked around with a short-path venv).
"""

import math

import pytest

pytest.importorskip("lm_eval")

from victor.eval.dummy_model import DummyRNN
from victor.eval.lm_harness.model_wrapper import compute_perplexity
from victor.eval.lm_harness.runner import load_synthetic_recall_texts, run_lm_eval_smoke
from victor.eval.lm_harness.tokenizer import ToyWordTokenizer


def test_load_synthetic_recall_texts_nonempty():
    texts = load_synthetic_recall_texts()
    assert len(texts) >= 4
    assert all(isinstance(t, str) and t for t in texts)


def test_compute_perplexity_is_finite_and_positive():
    texts = load_synthetic_recall_texts()
    tokenizer = ToyWordTokenizer.from_texts(texts)
    model = DummyRNN(vocab_size=tokenizer.vocab_size, hidden_size=8, seed=0)
    ppl, n_tokens = compute_perplexity(model, tokenizer, texts)
    assert n_tokens > 0
    assert ppl > 0
    assert not math.isnan(ppl)


def test_run_lm_eval_smoke_returns_expected_records():
    model = DummyRNN(vocab_size=64, hidden_size=8, seed=0)
    records = run_lm_eval_smoke(
        model, model_name="dummy_rnn", architecture="dummy", seq_len=32
    )

    tasks = {r.task: r for r in records}
    assert "lm_harness:synthetic_recall" in tasks
    assert "lm_harness:perplexity" in tasks

    acc_record = tasks["lm_harness:synthetic_recall"]
    assert acc_record.metric_name == "accuracy"
    assert 0.0 <= acc_record.metric_value <= 1.0

    ppl_record = tasks["lm_harness:perplexity"]
    assert ppl_record.metric_name == "perplexity"
    assert ppl_record.metric_value > 0
