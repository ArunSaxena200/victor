"""Tests for the real-corpus RULER-style QA task.

Skipped automatically if `tiktoken` isn't installed, or if the local
extracted data files aren't present (see
victor/eval/tasks/ruler_qa/README.md to regenerate them).
"""

import pytest

pytest.importorskip("tiktoken")

from victor.eval.tasks import ruler_qa as rq

if not rq.SQUAD_PATH.exists() or not rq.HOTPOTQA_PATH.exists():
    pytest.skip("ruler_qa local data files not present", allow_module_level=True)


def test_normalize_answer_strips_punctuation_and_articles():
    assert rq.normalize_answer("The Denver Broncos.") == "denver broncos"
    assert rq.normalize_answer("a cat") == "cat"


def test_is_correct_matches_substring_after_normalization():
    assert rq.is_correct(
        "I think the answer is Denver Broncos, definitely.", "Denver Broncos"
    )
    assert not rq.is_correct("I have no idea.", "Denver Broncos")


def test_is_correct_rejects_empty_gold():
    assert not rq.is_correct("anything at all", "")


def test_generate_batch_qa1_squad_structure():
    examples = rq.generate_batch("qa_1_squad", n=3, seq_len=512, seed=0)
    assert len(examples) == 3
    for ex in examples:
        assert ex.subtask == "qa_1_squad"
        assert ex.actual_len <= ex.requested_seq_len
        assert len(ex.input_ids) == ex.actual_len
        assert ex.gold_answer


def test_generate_batch_qa2_hotpotqa_structure():
    examples = rq.generate_batch("qa_2_hotpotqa", n=3, seq_len=512, seed=0)
    assert len(examples) == 3
    for ex in examples:
        assert ex.subtask == "qa_2_hotpotqa"
        assert ex.actual_len <= ex.requested_seq_len


def test_generate_batch_unknown_subtask_raises():
    with pytest.raises(ValueError):
        rq.generate_batch("not_a_real_subtask", n=1, seq_len=512, seed=0)


def test_generate_batch_rejects_too_small_seq_len():
    with pytest.raises(ValueError):
        rq.generate_batch("qa_1_squad", n=1, seq_len=8, seed=0)


class _EchoAnswerModel:
    """A stand-in model whose logits deterministically spell out a fixed
    token sequence regardless of input -- used to prove score_batch's
    generation + scoring loop works, without depending on any model
    actually being able to answer real questions.
    """

    def __init__(self, vocab_size: int, scripted_ids: list[int]):
        self.vocab_size = vocab_size
        self.scripted_ids = scripted_ids

    def __call__(self, input_ids):
        import torch

        batch, seq_len = input_ids.shape
        logits = torch.zeros(batch, seq_len, self.vocab_size)
        # Whatever step we're on, predict the next scripted token at the
        # last position (generation always reads logits[:, -1, :]).
        step = seq_len - 1  # not exact, but scripted_ids is long enough below
        next_id = self.scripted_ids[
            min(step, len(self.scripted_ids) - 1) % len(self.scripted_ids)
        ]
        logits[:, -1, next_id] = 10.0
        return logits


def test_score_batch_runs_generation_and_scores_without_crashing():
    enc = rq._get_encoding()
    examples = rq.generate_batch("qa_1_squad", n=2, seq_len=512, seed=0, enc=enc)
    # A model that always predicts the same arbitrary token will almost
    # certainly score 0 against real answers -- this test only checks the
    # plumbing runs end-to-end and returns a valid accuracy in [0, 1].
    model = _EchoAnswerModel(vocab_size=enc.n_vocab, scripted_ids=[42])
    accuracy, n = rq.score_batch(model, examples, enc=enc, max_new_tokens=3)
    assert n == 2
    assert 0.0 <= accuracy <= 1.0
