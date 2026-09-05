"""Shared dataclass-based config objects for victor/data (mc_data).

CONVENTIONS.md leaves the exact config mechanism to Victor-Model/Victor-Infra
but requires whatever is chosen to be reused rather than reinvented per
subdirectory. As of this writing no shared `victor.config` module has
landed, so mc_data follows the same pattern Victor-Eval already established
in `victor/eval/config.py`: a small dataclass + YAML round-trip. If/when a
shared config module lands, this file should build on top of it instead.

All dataset-sourcing, tokenizer, and curriculum configuration used anywhere
in mc_data lives in the dataclasses below.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class FineWebSourceConfig:
    """Identifies the remote FineWeb parquet shard(s) to sample from.

    FineWeb (HuggingFaceFW/fineweb) ships pre-shuffled, deduplicated parquet
    files at `sample/{subset}/{shard:03d}_00000.parquet`. We read a bounded
    number of row groups from each of `shard_indices` via HTTP Range
    requests (see `source.py`), never downloading a full shard (each shard
    is ~2GB; a row group is ~1-2MB compressed for ~1000 documents).
    """

    repo_id: str = "HuggingFaceFW/fineweb"
    subset: str = "sample-10BT"
    revision: str = "main"
    shard_indices: tuple[int, ...] = (0, 1)
    license: str = "ODC-BY-1.0"

    def shard_url(self, shard_index: int) -> str:
        return (
            f"https://huggingface.co/datasets/{self.repo_id}/resolve/"
            f"{self.revision}/sample/{self.subset.split('-')[-1]}/"
            f"{shard_index:03d}_00000.parquet"
        )


@dataclass
class DownloadConfig:
    """Bounds on how much of each shard we actually fetch.

    This is the knob that enforces the project's spend rule ("no dataset
    download above a few GB without sign-off") at the mc_data level: with
    the defaults below, total bytes fetched over HTTP is on the order of
    tens of MB, not GB. See README.md for the measured figures from the
    sample actually built in this repo.
    """

    max_row_groups_per_shard: int = 20
    """Row groups read per shard before moving to the next / stopping.
    Each FineWeb row group is ~1000 docs / ~1-2MB compressed."""

    max_docs_total: int | None = 40_000
    """Hard cap on total documents across all shards, independent of
    row-group counting. None = no additional cap beyond row groups."""

    columns: tuple[str, ...] = ("text", "id", "url")

    output_dir: str = "samples/raw"
    raw_filename: str = "fineweb_sample.jsonl"


@dataclass
class TokenizerConfig:
    """Off-the-shelf tokenizer selection. No tokenizer is trained here."""

    encoding_name: str = "gpt2"
    """tiktoken encoding name. GPT-2 BPE, vocab_size=50257, reused as-is."""


@dataclass
class TokenizeConfig:
    """Where tokenized output (binary id shard + doc offsets) is written."""

    output_dir: str = "samples/tokens"
    tokens_filename: str = "fineweb_sample.bin"
    offsets_filename: str = "fineweb_sample_doc_offsets.npy"
    stats_filename: str = "fineweb_sample_stats.json"


@dataclass
class CurriculumStage:
    """One stage of a length curriculum.

    Sequence lengths for samples drawn while this stage is active are drawn
    uniformly from `[min_len, max_len]`. `samples` is how many training
    samples this stage lasts before the schedule advances to the next
    stage (the last stage in a `CurriculumConfig` runs indefinitely).
    """

    name: str
    min_len: int
    max_len: int
    samples: int | None = None

    def __post_init__(self) -> None:
        if self.min_len <= 0:
            raise ValueError(f"min_len must be positive, got {self.min_len}")
        if self.max_len < self.min_len:
            raise ValueError(
                f"max_len ({self.max_len}) must be >= min_len ({self.min_len})"
            )
        if self.samples is not None and self.samples <= 0:
            raise ValueError(f"samples must be positive when set, got {self.samples}")


@dataclass
class CurriculumConfig:
    """A full curriculum: an ordered list of stages of growing sequence length.

    Consumed by `mc_data.dataset.CurriculumTokenDataset`. Victor-Model's
    training loop advances the curriculum by calling
    `CurriculumTokenDataset.notify_samples_seen(n)` (or `.set_stage(i)`
    directly) as it steps; mc_data does not know about optimizer steps or
    epochs, only "samples produced so far".
    """

    stages: list[CurriculumStage] = field(
        default_factory=lambda: [
            CurriculumStage("short", min_len=64, max_len=128, samples=2000),
            CurriculumStage("medium", min_len=128, max_len=384, samples=2000),
            CurriculumStage("long", min_len=384, max_len=1024, samples=None),
        ]
    )

    def __post_init__(self) -> None:
        if not self.stages:
            raise ValueError("CurriculumConfig requires at least one stage")
        for s in self.stages[:-1]:
            if s.samples is None:
                raise ValueError(
                    f"stage '{s.name}' must set `samples` (only the final "
                    "stage may run indefinitely with samples=None)"
                )


@dataclass
class DataPipelineConfig:
    """Top-level config tying source, download, tokenizer, curriculum together.

    Written verbatim to config.yaml for any run that builds or consumes a
    data sample, per CONVENTIONS.md's run-logging format.
    """

    source: FineWebSourceConfig = field(default_factory=FineWebSourceConfig)
    download: DownloadConfig = field(default_factory=DownloadConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    tokenize: TokenizeConfig = field(default_factory=TokenizeConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    seed: int = 0

    def to_yaml_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_yaml_dict(cls, d: dict[str, Any]) -> DataPipelineConfig:
        source_dict = dict(d["source"])
        source_dict["shard_indices"] = tuple(source_dict["shard_indices"])
        source = FineWebSourceConfig(**source_dict)
        download_dict = dict(d["download"])
        download_dict["columns"] = tuple(download_dict["columns"])
        download = DownloadConfig(**download_dict)
        tokenizer = TokenizerConfig(**d["tokenizer"])
        tokenize = TokenizeConfig(**d["tokenize"])
        curriculum = CurriculumConfig(
            stages=[CurriculumStage(**s) for s in d["curriculum"]["stages"]]
        )
        return cls(
            source=source,
            download=download,
            tokenizer=tokenizer,
            tokenize=tokenize,
            curriculum=curriculum,
            seed=d.get("seed", 0),
        )


def save_config(config: DataPipelineConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config.to_yaml_dict(), f, sort_keys=False)


def load_config(path: str | Path) -> DataPipelineConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        d = yaml.safe_load(f)
    return DataPipelineConfig.from_yaml_dict(d)
