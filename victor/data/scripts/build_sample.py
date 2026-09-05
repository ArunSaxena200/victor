#!/usr/bin/env python
"""CLI: fetch the configured FineWeb sample, tokenize it, and write
victor/data/samples/{raw,tokens}/*.

Usage (from victor/data, with mc_data installed / on PYTHONPATH):

    python scripts/build_sample.py
    python scripts/build_sample.py --max-row-groups-per-shard 10 --shards 0

Writes/overwrites:
    samples/raw/fineweb_sample.jsonl
    samples/tokens/fineweb_sample.bin
    samples/tokens/fineweb_sample_doc_offsets.npy
    samples/tokens/fineweb_sample_stats.json
    samples/config.yaml   (exact config used, for reproducibility)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mc_data.build_sample import run  # noqa: E402
from mc_data.config import DataPipelineConfig, save_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-row-groups-per-shard", type=int, default=20)
    parser.add_argument("--max-docs-total", type=int, default=40_000)
    parser.add_argument(
        "--shards", type=int, nargs="+", default=[0, 1], help="FineWeb shard indices"
    )
    args = parser.parse_args()

    config = DataPipelineConfig()
    config.download.max_row_groups_per_shard = args.max_row_groups_per_shard
    config.download.max_docs_total = args.max_docs_total
    config.source.shard_indices = tuple(args.shards)

    base_dir = Path(__file__).resolve().parent.parent  # victor/data
    save_config(config, base_dir / "samples" / "config.yaml")

    print(f"Fetching FineWeb sample with config: {config}")
    stats = run(config, base_dir=base_dir)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
