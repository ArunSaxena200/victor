"""Generic result record + comparison-table formatting.

This is the one piece of victor/eval every task runner (needle-haystack,
RULER subset, lm-evaluation-harness) and every future Phase 1/2 experiment
funnels through, so the comparison table format stays identical across
runs no matter which model or task produced the numbers.

Deliberately generic: `ResultRecord` does not know about MC or baselines
specifically, and `format_comparison_table` does not rank or label a
"winner" -- it only renders the numbers it is given.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ResultRecord:
    """One (model, task, sequence length) result.

    metric_name should be one of the shared metric names from
    CONVENTIONS.md (currently: "recall_accuracy", "perplexity"). If a task
    needs a new metric name, add it here and flag it to the project lead so
    CONVENTIONS.md can be updated (victor/eval cannot edit that file
    itself -- see README.md "Open questions").
    """

    model: str
    architecture: str
    task: (
        str  # e.g. "needle_haystack", "ruler_subset:niah_multikey", "lm_harness:<task>"
    )
    seq_len: int
    metric_name: str  # e.g. "recall_accuracy", "perplexity"
    metric_value: float
    n_samples: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def records_to_jsonl(
    records: list[ResultRecord], path: str | Path, mode: str = "a"
) -> None:
    """Append (default) or overwrite result records as metrics.jsonl lines.

    Matches CONVENTIONS.md's "metrics.jsonl -- one JSON object per logged
    step/epoch" format (here, one JSON object per result record).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_dict()) + "\n")


def records_from_jsonl(path: str | Path) -> list[ResultRecord]:
    path = Path(path)
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            records.append(ResultRecord(**d))
    return records


def format_comparison_table(
    records: list[ResultRecord],
    columns: tuple[str, ...] = (
        "model",
        "architecture",
        "task",
        "seq_len",
        "metric_name",
        "metric_value",
        "n_samples",
    ),
) -> str:
    """Render records as a Markdown table with columns:
    model, sequence length, and the reported metric (accuracy/perplexity),
    plus architecture/task/n_samples for disambiguation across runs.

    Purely a formatter: does not sort by "best" value, does not compare
    models against each other, does not annotate a winner. Rows are kept
    in input order (callers can pre-sort e.g. by seq_len if they want a
    particular presentation order).
    """
    if not records:
        return "_(no results)_"

    header_labels = {
        "model": "model",
        "architecture": "architecture",
        "task": "task",
        "seq_len": "sequence length",
        "metric_name": "metric",
        "metric_value": "value",
        "n_samples": "n_samples",
    }
    header = [header_labels[c] for c in columns]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for r in records:
        d = r.to_dict()
        row = []
        for c in columns:
            v = d.get(c)
            if c == "metric_value" and isinstance(v, float):
                row.append(f"{v:.4f}")
            else:
                row.append("" if v is None else str(v))
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def format_comparison_table_csv(
    records: list[ResultRecord],
    columns: tuple[str, ...] = (
        "model",
        "architecture",
        "task",
        "seq_len",
        "metric_name",
        "metric_value",
        "n_samples",
    ),
) -> str:
    """Same data as format_comparison_table but as CSV, for spreadsheet use."""
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(columns)
    for r in records:
        d = r.to_dict()
        writer.writerow([d.get(c) for c in columns])
    return buf.getvalue()
