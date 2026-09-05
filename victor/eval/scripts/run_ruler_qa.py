"""CLI: run the real-corpus RULER-style QA benchmark against toy dummy models.

Usage (from repo root, with the repo root on PYTHONPATH):
    python -m victor.eval.scripts.run_ruler_qa

Requires `tiktoken` (a core dependency, see requirements.txt) and the
local extracted data files under
`victor/eval/tasks/ruler_qa/data/*.jsonl` (checked into the repo; see
`victor/eval/tasks/ruler_qa/README.md` to regenerate them, and
`tasks/ruler_qa.py`'s module docstring for what was downloaded and the
project-lead sign-off that authorized it).

Harness self-test only: runs against randomly-initialized toy models with
a real GPT-2 (50257-token) vocabulary, not a trained Victor-Model
checkpoint. Reports numbers as measured; does not rank models against
each other. Untrained random models are expected to score at or near 0
accuracy -- this exercises the real-corpus haystack-building + greedy
generation + answer-scoring pipeline, not model quality.
"""

from __future__ import annotations

import argparse
import sys

from victor.eval.config import EvalRunConfig, ModelSpec
from victor.eval.dummy_model import DummyGrowingMemoryRNN, DummyRNN
from victor.eval.logging_utils import create_run_dir, log_metrics, write_summary
from victor.eval.results import format_comparison_table
from victor.eval.tasks.ruler_qa import HOTPOTQA_PATH, SQUAD_PATH, SUBTASKS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--n-samples", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--subtasks",
        type=str,
        nargs="+",
        default=list(SUBTASKS),
        choices=list(SUBTASKS),
    )
    parser.add_argument("--short-desc", type=str, default="ruler-qa-smoketest")
    args = parser.parse_args()

    if not SQUAD_PATH.exists() or not HOTPOTQA_PATH.exists():
        print(
            "ruler_qa local data files not found. See "
            "victor/eval/tasks/ruler_qa/README.md to regenerate them via "
            "victor/eval/scripts/build_ruler_qa_data.py.",
            file=sys.stderr,
        )
        return 1

    from victor.eval.tasks.ruler_qa import run_benchmark

    vocab_size = 50257  # GPT-2 BPE, matches tiktoken's "gpt2" encoding
    model_defs = [
        (
            "dummy_rnn",
            "dummy_baseline_rnn",
            DummyRNN(vocab_size, hidden_size=32, seed=args.seed),
        ),
        (
            "dummy_growing_memory_rnn",
            "dummy_growing_memory",
            DummyGrowingMemoryRNN(vocab_size, hidden_size=32, seed=args.seed),
        ),
    ]

    all_records = []
    for model_name, architecture, model in model_defs:
        all_records.extend(
            run_benchmark(
                model,
                model_name,
                architecture,
                args.seq_lengths,
                subtasks=tuple(args.subtasks),
                n_samples=args.n_samples,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed,
            )
        )

    config = EvalRunConfig(
        phase="phase0",
        task="ruler_qa",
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
        "# RULER-Style Real-Corpus QA Benchmark Run\n\n"
        "Harness self-test against randomly-initialized toy models "
        "(`victor/eval/dummy_model.py`, GPT-2 vocab) -- not a trained "
        "checkpoint. Real-corpus QA built on SQuAD/HotpotQA validation "
        "splits (see tasks/ruler_qa/README.md for the exact download "
        "accounting and sign-off). Numbers are reported as measured; no "
        "ranking or interpretation is implied.\n\n" + table + "\n"
    )
    write_summary(run_dir, summary)

    print(table)
    print(f"\nRun written to: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
