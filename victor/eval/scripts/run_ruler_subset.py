"""CLI: run the reduced RULER-style benchmark against toy dummy models.

Usage (from repo root, with the repo root on PYTHONPATH):
    python -m victor.eval.scripts.run_ruler_subset

See victor/eval/tasks/ruler_subset.py's module docstring for exactly which
RULER task categories are implemented (niah_single, niah_multikey,
niah_multivalue, niah_multiquery, variable_tracking, frequent_token -- the
multivalue/multiquery variants are reduced/simplified, see that docstring)
and what's still missing (real word-frequency CWE/FWE). Real-corpus
long-document QA (RULER's qa_1/qa_2) is a separate task, see
`run_ruler_qa.py` / `tasks/ruler_qa.py`.

Harness self-test only: runs against randomly-initialized toy models, not
a trained Victor-Model checkpoint. Reports numbers as measured; does not
rank models against each other.
"""

from __future__ import annotations

import argparse

from victor.eval.config import EvalRunConfig, ModelSpec
from victor.eval.dummy_model import DummyGrowingMemoryRNN, DummyRNN
from victor.eval.logging_utils import create_run_dir, log_metrics, write_summary
from victor.eval.results import format_comparison_table
from victor.eval.tasks.ruler_subset import SUBTASKS, run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--n-samples", type=int, default=32)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--subtasks",
        type=str,
        nargs="+",
        default=list(SUBTASKS),
        choices=list(SUBTASKS),
    )
    parser.add_argument("--short-desc", type=str, default="ruler-subset-smoketest")
    args = parser.parse_args()

    model_defs = [
        (
            "dummy_rnn",
            "dummy_baseline_rnn",
            DummyRNN(args.vocab_size, hidden_size=32, seed=args.seed),
        ),
        (
            "dummy_growing_memory_rnn",
            "dummy_growing_memory",
            DummyGrowingMemoryRNN(args.vocab_size, hidden_size=32, seed=args.seed),
        ),
    ]

    all_records = []
    for model_name, architecture, model in model_defs:
        records = run_benchmark(
            model,
            model_name,
            architecture,
            args.seq_lengths,
            subtasks=tuple(args.subtasks),
            n_samples=args.n_samples,
            vocab_size=args.vocab_size,
            seed=args.seed,
        )
        all_records.extend(records)

    config = EvalRunConfig(
        phase="phase0",
        task="ruler_subset",
        model=ModelSpec(name="dummy_models", architecture="multiple", params="toy"),
        seq_lengths=args.seq_lengths,
        seed=args.seed,
        short_desc=args.short_desc,
        extra={"subtasks": list(args.subtasks)},
    )
    run_dir = create_run_dir(config)
    log_metrics(run_dir, all_records)

    table = format_comparison_table(all_records)
    summary = (
        "# RULER-Style Subset Benchmark Run\n\n"
        "Harness self-test against randomly-initialized toy models "
        "(`victor/eval/dummy_model.py`) -- not a trained checkpoint. "
        "Reduced/representative RULER-style subset: "
        f"{', '.join(args.subtasks)}. See tasks/ruler_subset.py for what is "
        "and is not covered relative to the full RULER benchmark. Numbers "
        "are reported as measured; no ranking or interpretation is "
        "implied.\n\n" + table + "\n"
    )
    write_summary(run_dir, summary)

    print(table)
    print(f"\nRun written to: {run_dir}")


if __name__ == "__main__":
    main()
