"""CLI: run every victor/eval benchmark against the toy dummy models and
print one combined comparison table.

Usage (from repo root, with the repo root on PYTHONPATH):
    python -m victor.eval.scripts.run_all_smoke

This is the single command to prove the whole harness works end-to-end.
The lm-evaluation-harness section is skipped (with a note) if `lm-eval`
isn't importable in the current environment; the real-corpus ruler_qa
section is skipped (with a note) if its local data files aren't present
(see tasks/ruler_qa/README.md). needle_haystack and ruler_subset always
run since they have no external dependency beyond torch.
"""

from __future__ import annotations

import argparse

from victor.eval.config import EvalRunConfig, ModelSpec
from victor.eval.dummy_model import DummyGrowingMemoryRNN, DummyRNN
from victor.eval.lm_harness.model_wrapper import _LM_EVAL_AVAILABLE
from victor.eval.logging_utils import create_run_dir, log_metrics, write_summary
from victor.eval.results import format_comparison_table
from victor.eval.tasks.needle_haystack import run_benchmark as run_needle_haystack
from victor.eval.tasks.ruler_subset import run_benchmark as run_ruler_subset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--n-samples", type=int, default=32)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--short-desc", type=str, default="full-harness-smoketest")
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
        all_records.extend(
            run_needle_haystack(
                model,
                model_name,
                architecture,
                args.seq_lengths,
                n_samples=args.n_samples,
                vocab_size=args.vocab_size,
                seed=args.seed,
            )
        )
        all_records.extend(
            run_ruler_subset(
                model,
                model_name,
                architecture,
                args.seq_lengths,
                n_samples=args.n_samples,
                vocab_size=args.vocab_size,
                seed=args.seed,
            )
        )

    lm_harness_note = ""
    if _LM_EVAL_AVAILABLE:
        from victor.eval.lm_harness.runner import run_lm_eval_smoke

        lm_vocab_size = 64
        for model_name, architecture, model_cls in [
            ("dummy_rnn", "dummy_baseline_rnn", DummyRNN),
            ("dummy_growing_memory_rnn", "dummy_growing_memory", DummyGrowingMemoryRNN),
        ]:
            lm_model = model_cls(lm_vocab_size, hidden_size=16, seed=args.seed)
            all_records.extend(
                run_lm_eval_smoke(lm_model, model_name, architecture, seq_len=32)
            )
    else:
        lm_harness_note = (
            "\n_lm-evaluation-harness section skipped: `lm_eval` is not "
            "installed in this environment. See README.md for install "
            "instructions._\n"
        )

    ruler_qa_note = ""
    from victor.eval.tasks.ruler_qa import HOTPOTQA_PATH, SQUAD_PATH

    if SQUAD_PATH.exists() and HOTPOTQA_PATH.exists():
        from victor.eval.tasks.ruler_qa import run_benchmark as run_ruler_qa

        for model_name, architecture, model_cls in [
            ("dummy_rnn", "dummy_baseline_rnn", DummyRNN),
            ("dummy_growing_memory_rnn", "dummy_growing_memory", DummyGrowingMemoryRNN),
        ]:
            qa_model = model_cls(50257, hidden_size=32, seed=args.seed)
            all_records.extend(
                run_ruler_qa(
                    qa_model,
                    model_name,
                    architecture,
                    seq_lengths=[256],
                    n_samples=2,
                    seed=args.seed,
                )
            )
    else:
        ruler_qa_note = (
            "\n_ruler_qa section skipped: local data files not found. See "
            "tasks/ruler_qa/README.md to regenerate them._\n"
        )

    config = EvalRunConfig(
        phase="phase0",
        task="all_smoke",
        model=ModelSpec(name="dummy_models", architecture="multiple", params="toy"),
        seq_lengths=args.seq_lengths,
        seed=args.seed,
        short_desc=args.short_desc,
    )
    run_dir = create_run_dir(config)
    log_metrics(run_dir, all_records)

    table = format_comparison_table(all_records)
    summary = (
        "# Full Harness Smoke Test\n\n"
        "Combined run of needle_haystack, ruler_subset, and (if available) "
        "lm_harness and ruler_qa against randomly-initialized toy models "
        "(`victor/eval/dummy_model.py`) -- not a trained checkpoint. "
        "Numbers are reported as measured; no ranking or interpretation "
        "is implied." + lm_harness_note + ruler_qa_note + "\n\n" + table + "\n"
    )
    write_summary(run_dir, summary)

    print(table)
    if lm_harness_note:
        print(lm_harness_note)
    if ruler_qa_note:
        print(ruler_qa_note)
    print(f"\nRun written to: {run_dir}")


if __name__ == "__main__":
    main()
