"""Run-directory / metrics.jsonl / summary.md helpers.

Implements the run folder layout from victor/docs/CONVENTIONS.md:

    runs/{phase}_{model}_{params}_{yyyymmdd}_{short-desc}/
        config.yaml
        metrics.jsonl
        summary.md

NOTE on `runs/` location: CONVENTIONS.md says run folders live under a
top-level `runs/` directory "created by whichever agent runs the first
experiment." Victor-Eval's own operating brief restricts it to only
creating/editing files inside `victor/eval`, so the smoke-test runs this
package produces for its own verification are written to
`victor/eval/runs/` by default. `runs_root` is a parameter precisely so
that whoever runs real Phase 1/2 experiments can point it at the
project's shared top-level `runs/` directory instead -- no code change
needed, just pass a different `runs_root`.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

from .config import EvalRunConfig, save_config
from .results import ResultRecord, records_to_jsonl

DEFAULT_RUNS_ROOT = Path(__file__).parent / "runs"


def create_run_dir(
    config: EvalRunConfig, runs_root: str | Path = DEFAULT_RUNS_ROOT
) -> Path:
    """Create (and return) the run directory for `config`, writing config.yaml.

    Fills in `config.date` (yyyymmdd, UTC) if not already set.
    """
    if config.date is None:
        config.date = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d")
    run_name = config.run_name(config.date)
    run_dir = Path(runs_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, run_dir / "config.yaml")
    return run_dir


def log_metrics(run_dir: str | Path, records: list[ResultRecord]) -> None:
    """Append result records to `run_dir/metrics.jsonl`."""
    records_to_jsonl(records, Path(run_dir) / "metrics.jsonl", mode="a")


def write_summary(run_dir: str | Path, summary_markdown: str) -> None:
    """Write `run_dir/summary.md`.

    Callers are responsible for keeping summary text to neutral, numeric
    reporting (no "beats" / "wins" / "loses to" language) per this
    project's reporting convention -- interpretation is left to whoever
    reviews the phase gate.
    """
    path = Path(run_dir) / "summary.md"
    path.write_text(summary_markdown, encoding="utf-8")
