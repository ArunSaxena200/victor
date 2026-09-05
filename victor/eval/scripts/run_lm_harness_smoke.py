"""CLI: run the lm-evaluation-harness integration against toy dummy models.

Usage (from repo root, with the repo root on PYTHONPATH):
    python -m victor.eval.scripts.run_lm_harness_smoke

Requires the `lm-eval` pip package to be importable. If it isn't, this
prints instructions and exits 1 rather than failing on an unhelpful
ImportError -- see victor/eval/README.md for a known Windows MAX_PATH
install issue and workaround.

Runs the local, no-download `synthetic_recall` custom task
(victor/eval/lm_harness/tasks/synthetic_recall/) plus a direct perplexity
check against randomly-initialized toy models. Not a trained Victor-Model
checkpoint -- see model_interface.load_checkpoint.
"""

from __future__ import annotations

import argparse
import sys

from victor.eval.config import EvalRunConfig, ModelSpec
from victor.eval.dummy_model import DummyGrowingMemoryRNN, DummyRNN
from victor.eval.lm_harness.model_wrapper import _LM_EVAL_AVAILABLE
from victor.eval.logging_utils import create_run_dir, log_metrics, write_summary
from victor.eval.results import format_comparison_table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--short-desc", type=str, default="lm-harness-smoketest")
    args = parser.parse_args()

    if not _LM_EVAL_AVAILABLE:
        print(
            "lm-eval is not installed in this Python environment.\n"
            "See victor/eval/README.md ('lm-evaluation-harness setup') for "
            "install instructions, including a Windows MAX_PATH workaround.",
            file=sys.stderr,
        )
        return 1

    from victor.eval.lm_harness.runner import run_lm_eval_smoke

    # Vocab size must cover the fixed synthetic_recall vocabulary; 64 is
    # comfortably larger than the ~20 distinct words/numbers it uses.
    vocab_size = 64
    model_defs = [
        (
            "dummy_rnn",
            "dummy_baseline_rnn",
            DummyRNN(vocab_size, hidden_size=16, seed=args.seed),
        ),
        (
            "dummy_growing_memory_rnn",
            "dummy_growing_memory",
            DummyGrowingMemoryRNN(vocab_size, hidden_size=16, seed=args.seed),
        ),
    ]

    all_records = []
    for model_name, architecture, model in model_defs:
        all_records.extend(
            run_lm_eval_smoke(model, model_name, architecture, seq_len=args.seq_len)
        )

    config = EvalRunConfig(
        phase="phase0",
        task="lm_harness",
        model=ModelSpec(name="dummy_models", architecture="multiple", params="toy"),
        seq_lengths=[args.seq_len],
        seed=args.seed,
        short_desc=args.short_desc,
    )
    run_dir = create_run_dir(config)
    log_metrics(run_dir, all_records)

    table = format_comparison_table(all_records)
    summary = (
        "# lm-evaluation-harness Integration Smoke Test\n\n"
        "Harness self-test against randomly-initialized toy models "
        "(`victor/eval/dummy_model.py`) run through real `lm-eval` via "
        "`victor/eval/lm_harness/model_wrapper.py`, using the local "
        "`synthetic_recall` custom task (no downloads). Numbers are "
        "reported as measured; no ranking or interpretation is "
        "implied.\n\n" + table + "\n"
    )
    write_summary(run_dir, summary)

    print(table)
    print(f"\nRun written to: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
