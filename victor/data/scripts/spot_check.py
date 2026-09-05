#!/usr/bin/env python
"""CLI: run quality spot-checks against the built sample and write
victor/data/samples/spot_check_report.md.

Usage: python scripts/spot_check.py   (after scripts/build_sample.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mc_data.config import load_config  # noqa: E402
from mc_data.spot_check import report_to_markdown, run_all_checks  # noqa: E402
from mc_data.tokenizer import load_tokenizer  # noqa: E402


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent  # victor/data
    config = load_config(base_dir / "samples" / "config.yaml")
    tokenizer = load_tokenizer(config.tokenizer)

    raw_path = base_dir / config.download.output_dir / config.download.raw_filename
    tokens_path = (
        base_dir / config.tokenize.output_dir / config.tokenize.tokens_filename
    )

    stage_lengths = {s.name: (s.min_len, s.max_len) for s in config.curriculum.stages}

    report = run_all_checks(
        raw_jsonl_path=raw_path,
        tokens_path=tokens_path,
        tokenizer=tokenizer,
        curriculum_stage_lengths=stage_lengths,
        seed=config.seed,
    )
    md = report_to_markdown(report)
    out_path = base_dir / "samples" / "spot_check_report.md"
    out_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
