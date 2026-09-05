"""CLI: run the needle-in-haystack benchmark against toy dummy models.

Usage (from repo root, with the repo root on PYTHONPATH):
    python -m victor.eval.scripts.run_needle_haystack

This is a harness self-test, not a real experiment: it runs against
victor/eval/dummy_model.py's randomly-initialized toy models, not a
trained Victor-Model checkpoint (none exist yet -- see
model_interface.load_checkpoint). Numbers are reported as-is; this script
does not rank or interpret which model "wins."
"""

from __future__ import annotations

import argparse

from victor.eval.config import EvalRunConfig, ModelSpec
from victor.eval.dummy_model import DummyGrowingMemoryRNN, DummyRNN
from victor.eval.logging_utils import create_run_dir, log_metrics, write_summary
from victor.eval.results import format_comparison_table
from victor.eval.tasks.needle_haystack import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--n-samples", type=int, default=64)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--short-desc", type=str, default="needle-haystack-smoketest")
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
            n_samples=args.n_samples,
            vocab_size=args.vocab_size,
            seed=args.seed,
        )
        all_records.extend(records)

    config = EvalRunConfig(
        phase="phase0",
        task="needle_haystack",
        model=ModelSpec(name="dummy_models", architecture="multiple", params="toy"),
        seq_lengths=args.seq_lengths,
        seed=args.seed,
        short_desc=args.short_desc,
    )
    run_dir = create_run_dir(config)
    log_metrics(run_dir, all_records)

    table = format_comparison_table(all_records)
    summary = (
        "# Needle-in-Haystack Benchmark Run\n\n"
        "Harness self-test against randomly-initialized toy models "
        "(`victor/eval/dummy_model.py`) -- not a trained checkpoint. "
        "Numbers are reported as measured; no ranking or interpretation "
        "is implied.\n\n" + table + "\n"
    )
    write_summary(run_dir, summary)

    print(table)
    print(f"\nRun written to: {run_dir}")


if __name__ == "__main__":
    main()
