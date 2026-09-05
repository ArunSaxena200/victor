"""Victor-Eval: benchmark harness for the Memory Caching (MC) project.

Subpackages / modules:
    config          Shared dataclass-based config + YAML load/dump helpers.
    model_interface Minimal protocol eval/ needs from any model under test,
                     plus the (currently stubbed) checkpoint-loading entry
                     point for Victor-Model's checkpoints.
    dummy_model     Small randomly-initialized toy models used to verify the
                     harness end-to-end without a real trained checkpoint.
    results         Generic ResultRecord + comparison-table formatting,
                     reused by every task runner in this package.
    logging_utils   Run-directory / metrics.jsonl / summary.md helpers that
                     follow victor/docs/CONVENTIONS.md's run-logging format.
    tasks/          Benchmark task implementations (needle-in-haystack,
                     RULER-style subset).
    lm_harness/     lm-evaluation-harness integration (model wrapper + a
                     local, no-download custom task).
    scripts/        CLI entry points that tie the above together and write
                     run folders.

See victor/eval/README.md for usage, and victor/docs/CONVENTIONS.md for the
shared logging/config conventions this package follows.
"""
