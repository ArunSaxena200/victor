"""Shared config objects for victor/eval.

CONVENTIONS.md leaves the exact config mechanism to Victor-Model/Victor-Infra
but requires whatever is chosen to be reused rather than reinvented per
subdirectory. As of this writing neither has published a shared config
module yet, so victor/eval defines its own small dataclass + YAML
round-trip here. If/when a shared `victor.config` module lands, this file
should be updated to build on top of it instead of duplicating the pattern.

All eval-specific run configuration (task, sequence lengths, seed, model
identity) lives in `EvalRunConfig` below. It intentionally mirrors the
run-naming scheme from CONVENTIONS.md:

    {phase}_{model}_{params}_{yyyymmdd}_{short-desc}
    e.g. phase1_mc_125m_20260905_baseline-vs-mc
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelSpec:
    """Identifies the model under test for logging/table purposes.

    This is deliberately decoupled from *how* the model is instantiated
    (see model_interface.py) so the same ModelSpec shape can describe a
    dummy toy model today and a real Victor-Model checkpoint later.
    """

    name: str  # e.g. "dummy_rnn", "mc_125m", "baseline_rnn_125m"
    architecture: str  # e.g. "dummy", "mc", "baseline_rnn", "transformer_kv"
    params: str  # e.g. "1k", "125m" -- free-form, used in run naming
    checkpoint_path: str | None = None  # None for dummy/random-init models


@dataclass
class EvalRunConfig:
    """Exact configuration for one eval run, written verbatim to config.yaml."""

    phase: str  # e.g. "phase0"
    task: str  # e.g. "needle_haystack", "ruler_subset", "lm_harness"
    model: ModelSpec
    seq_lengths: list[int]
    seed: int = 0
    short_desc: str = "eval-run"
    date: str | None = None  # yyyymmdd; filled in by logging_utils if None
    extra: dict[str, Any] = field(default_factory=dict)

    def run_name(self, date: str) -> str:
        """Build the CONVENTIONS.md-style run name for this config."""
        return f"{self.phase}_{self.model.name}_{self.model.params}_{date}_{self.short_desc}"

    def to_yaml_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        return d

    @classmethod
    def from_yaml_dict(cls, d: dict[str, Any]) -> EvalRunConfig:
        model = ModelSpec(**d["model"])
        kwargs = dict(d)
        kwargs["model"] = model
        return cls(**kwargs)


def save_config(config: EvalRunConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config.to_yaml_dict(), f, sort_keys=False)


def load_config(path: str | Path) -> EvalRunConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        d = yaml.safe_load(f)
    return EvalRunConfig.from_yaml_dict(d)
