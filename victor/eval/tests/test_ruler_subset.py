import pytest
import torch

from victor.eval.tasks import ruler_subset as rs


def test_generate_batch_unknown_subtask_raises():
    with pytest.raises(ValueError):
        rs.generate_batch("not_a_real_subtask", 1, 32, 100, seed=0)


def test_niah_single_structure():
    ex = rs.generate_batch("niah_single", n=3, seq_len=20, vocab_size=100, seed=0)[0]
    assert ex.subtask == "niah_single"
    assert ex.query_position == ex.seq_len - 1


def test_niah_multikey_ground_truth_matches_planted_pair():
    examples = rs.generate_batch(
        "niah_multikey", n=5, seq_len=40, vocab_size=100, seed=0
    )
    for ex in examples:
        row = ex.input_ids
        queried_key = int(row[-1].item())
        assert int(row[-2].item()) == rs.QUERY_MARKER
        # The queried key must appear earlier in the sequence, immediately
        # followed by the recorded target_token.
        occurrences = (row[:-2] == queried_key).nonzero(as_tuple=True)[0]
        assert len(occurrences) >= 1
        pos = int(occurrences[0].item())
        assert int(row[pos + 1].item()) == ex.target_token


def test_variable_tracking_ground_truth_matches_planted_chain():
    examples = rs.generate_batch(
        "variable_tracking", n=5, seq_len=60, vocab_size=100, seed=0
    )
    for ex in examples:
        row = ex.input_ids
        assert int(row[-2].item()) == rs.QUERY_MARKER
        last_var = int(row[-1].item())
        # Resolve the chain purely from the sequence to double check the
        # generator's own bookkeeping.
        var = last_var
        seen = set()
        while True:
            assert var not in seen, "cycle detected in variable_tracking chain"
            seen.add(var)
            occurrences = (row[:-2] == var).nonzero(as_tuple=True)[0]
            assert len(occurrences) >= 1
            pos = int(occurrences[0].item())
            assert int(row[pos + 1].item()) == rs.VT_ASSIGN_MARKER
            rhs = int(row[pos + 2].item())
            if (
                rs.VT_VAR_BASE <= rhs < rs.VT_VAR_BASE + 8
            ):  # generous upper bound on num_vars
                # rhs could coincidentally be a "value" token that happens to
                # fall in the var id range only if vocab is tiny; the default
                # vocab_size=100 keeps value_lo comfortably above var ids.
                var = rhs
                continue
            resolved = rhs
            break
        assert resolved == ex.target_token


def test_niah_multivalue_ground_truth_is_the_last_planted_value():
    examples = rs.generate_batch(
        "niah_multivalue", n=5, seq_len=40, vocab_size=100, seed=0
    )
    for ex in examples:
        row = ex.input_ids
        assert int(row[-2].item()) == rs.QUERY_MARKER
        assert int(row[-1].item()) == rs.NIAH_MULTIVALUE_KEY
        occurrences = (row[:-2] == rs.NIAH_MULTIVALUE_KEY).nonzero(as_tuple=True)[0]
        assert len(occurrences) >= 2  # multiple (re)assignments planted
        last_pos = int(occurrences[-1].item())
        assert int(row[last_pos + 1].item()) == ex.target_token


def test_niah_multiquery_ground_truth_matches_final_probe():
    examples = rs.generate_batch(
        "niah_multiquery", n=5, seq_len=50, vocab_size=100, seed=0
    )
    for ex in examples:
        row = ex.input_ids
        # Final probe is the last [QUERY_MARKER, key_id] pair in the sequence.
        final_key = int(row[-1].item())
        assert int(row[-2].item()) == rs.QUERY_MARKER
        occurrences = (row[:-2] == final_key).nonzero(as_tuple=True)[0]
        # first occurrence of final_key before the query blocks is the planted pair
        pos = int(occurrences[0].item())
        assert int(row[pos + 1].item()) == ex.target_token


def test_frequent_token_is_actually_most_frequent():
    examples = rs.generate_batch(
        "frequent_token", n=5, seq_len=50, vocab_size=200, seed=0
    )
    for ex in examples:
        row = ex.input_ids[:-1]  # exclude QUERY_MARKER
        values, counts = torch.unique(row, return_counts=True)
        winner = int(values[torch.argmax(counts)].item())
        assert winner == ex.target_token


class _KeyValueOracle:
    """Solves niah_multikey by reading whatever value follows the queried
    key's first earlier occurrence -- proves score_batch's tensor plumbing
    for a multi-instance-per-context task, not just the single-needle case.
    """

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch, seq_len = input_ids.shape
        logits = torch.zeros(batch, seq_len, self.vocab_size)
        for i in range(batch):
            row = input_ids[i]
            queried_key = int(row[-1].item())
            occurrences = (row[:-2] == queried_key).nonzero(as_tuple=True)[0]
            pos = int(occurrences[0].item())
            value = int(row[pos + 1].item())
            logits[i, -1, value] = 10.0
        return logits


def test_run_benchmark_oracle_achieves_perfect_recall_on_niah_multikey():
    vocab_size = 100
    oracle = _KeyValueOracle(vocab_size)
    records = rs.run_benchmark(
        oracle,
        "oracle",
        "test_oracle",
        seq_lengths=[40],
        subtasks=("niah_multikey",),
        n_samples=16,
        vocab_size=vocab_size,
        seed=0,
    )
    assert len(records) == 1
    assert records[0].metric_value == pytest.approx(1.0)
    assert records[0].task == "ruler_subset:niah_multikey"
    assert records[0].metric_name == "recall_accuracy"


def test_run_benchmark_covers_all_subtasks_by_default():
    class _AlwaysWrong:
        def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
            batch, seq_len = input_ids.shape
            return torch.zeros(batch, seq_len, 100)

    records = rs.run_benchmark(
        _AlwaysWrong(), "m", "a", seq_lengths=[40], n_samples=4, vocab_size=100, seed=0
    )
    seen_subtasks = {r.task for r in records}
    assert seen_subtasks == {f"ruler_subset:{s}" for s in rs.SUBTASKS}
