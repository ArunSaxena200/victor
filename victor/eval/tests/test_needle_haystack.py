import pytest
import torch

from victor.eval.tasks import needle_haystack as nh


def test_generate_example_structure():
    gen = torch.Generator().manual_seed(0)
    ex = nh.generate_example(seq_len=20, vocab_size=100, generator=gen)
    assert ex.input_ids.shape == (20,)
    assert ex.input_ids[ex.needle_position].item() == nh.NEEDLE_MARKER
    assert ex.input_ids[ex.needle_position + 1].item() == ex.target_token
    assert ex.input_ids[ex.query_position].item() == nh.QUERY_MARKER
    assert ex.query_position == 19
    assert 2 <= ex.target_token < 100


def test_generate_example_rejects_too_short():
    gen = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError):
        nh.generate_example(seq_len=3, vocab_size=100, generator=gen)


def test_generate_example_rejects_tiny_vocab():
    gen = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError):
        nh.generate_example(seq_len=10, vocab_size=2, generator=gen)


def test_generate_batch_is_deterministic_given_seed():
    batch1 = nh.generate_batch(n=5, seq_len=20, vocab_size=100, seed=42)
    batch2 = nh.generate_batch(n=5, seq_len=20, vocab_size=100, seed=42)
    for e1, e2 in zip(batch1, batch2):
        assert torch.equal(e1.input_ids, e2.input_ids)
        assert e1.target_token == e2.target_token


class _FakeModel:
    """Controllable stand-in for a real SequenceModel: places a strong logit
    on the correct answer for the first `n_correct` examples, and on a
    deliberately wrong answer for the rest -- lets us assert score_batch's
    argmax/indexing logic is exactly right, independent of any real model.
    """

    def __init__(
        self, examples: list[nh.NeedleExample], n_correct: int, vocab_size: int
    ):
        self.examples = examples
        self.n_correct = n_correct
        self.vocab_size = vocab_size

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch, seq_len = input_ids.shape
        logits = torch.zeros(batch, seq_len, self.vocab_size)
        for i, ex in enumerate(self.examples):
            answer = (
                ex.target_token
                if i < self.n_correct
                else (ex.target_token + 1) % self.vocab_size
            )
            logits[i, ex.query_position, answer] = 10.0
        return logits


def test_score_batch_matches_expected_accuracy():
    vocab_size = 100
    examples = nh.generate_batch(n=4, seq_len=20, vocab_size=vocab_size, seed=1)
    model = _FakeModel(examples, n_correct=3, vocab_size=vocab_size)
    accuracy, n = nh.score_batch(model, examples)
    assert n == 4
    assert accuracy == pytest.approx(0.75)


def test_score_batch_rejects_mixed_seq_lengths():
    e1 = nh.generate_example(20, 100, torch.Generator().manual_seed(0))
    e2 = nh.generate_example(24, 100, torch.Generator().manual_seed(1))
    with pytest.raises(ValueError):
        nh.score_batch(_FakeModel([e1, e2], 2, 100), [e1, e2])


class _NeedleOracle:
    """A model that "solves" needle_haystack perfectly by reading the value
    that follows the NEEDLE_MARKER token, for any input following this
    task's generation scheme. Used to prove run_benchmark's full pipeline
    (generation -> model call -> scoring -> ResultRecord) reports 100%
    accuracy when the underlying model actually recalls correctly -- i.e.
    the harness has no off-by-one or indexing bug hiding a real signal.
    """

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch, seq_len = input_ids.shape
        logits = torch.zeros(batch, seq_len, self.vocab_size)
        for i in range(batch):
            row = input_ids[i]
            marker_pos = int(
                (row == nh.NEEDLE_MARKER).nonzero(as_tuple=True)[0][0].item()
            )
            value = int(row[marker_pos + 1].item())
            logits[i, -1, value] = 10.0
        return logits


def test_run_benchmark_oracle_achieves_perfect_recall():
    vocab_size = 100
    oracle = _NeedleOracle(vocab_size)
    records = nh.run_benchmark(
        oracle,
        "oracle",
        "test_oracle",
        seq_lengths=[16, 32, 64],
        n_samples=8,
        vocab_size=vocab_size,
        seed=0,
    )
    assert len(records) == 3
    for r in records:
        assert r.metric_name == "recall_accuracy"
        assert r.metric_value == pytest.approx(1.0)
        assert r.task == "needle_haystack"
