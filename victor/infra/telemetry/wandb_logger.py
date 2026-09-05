"""Weights & Biases logging wrapper consistent with the run-naming and
run-folder conventions in victor/docs/CONVENTIONS.md.

BEFORE FIRST REAL USE: this has not been tested against a real W&B account
in this sandbox (no network access, no API key configured, `wandb` is not
even installed here). To use it for real:
  1. `pip install wandb` (already listed in victor/infra/requirements.txt).
  2. `wandb login` or set the `WANDB_API_KEY` env var with a real key.
  3. Set `WandbConfig.entity` to the real W&B team/entity name and
     `WandbConfig.project` to the real project name.
  4. Pass `mode="online"`.
Until then, use `mode="offline"` (writes locally, syncs later via `wandb
sync`) or `mode="disabled"` (no W&B involvement at all) — both of these
still populate the local `runs/<run_name>/metrics.jsonl` file so results
are never silently lost.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Matches victor/docs/CONVENTIONS.md's run-naming rule:
#   {phase}_{model}_{params}_{yyyymmdd}_{short-desc}
#   e.g. phase1_mc_125m_20260905_baseline-vs-mc
_RUN_NAME_RE = re.compile(
    r"^(?P<phase>phase\d+)_(?P<model>[a-z0-9]+)_(?P<params>[0-9]+[mb])_"
    r"(?P<date>\d{8})_(?P<desc>[a-z0-9]+(?:-[a-z0-9]+)*)$"
)


def validate_run_name(run_name: str) -> bool:
    """Checks `run_name` against CONVENTIONS.md's
    `{phase}_{model}_{params}_{yyyymmdd}_{short-desc}` pattern. Returns a
    bool rather than raising, so callers can decide whether a mismatch is
    a warning or a hard error.
    """
    return bool(_RUN_NAME_RE.match(run_name))


def build_run_name(
    phase: str, model_name: str, param_count: str, date: str, description: str
) -> str:
    """Builds a run name in the CONVENTIONS.md format and validates it,
    e.g. `build_run_name("phase1", "mc", "125m", "20260905",
    "baseline-vs-mc")` -> `"phase1_mc_125m_20260905_baseline-vs-mc"`.
    """
    name = f"{phase}_{model_name}_{param_count}_{date}_{description}"
    if not validate_run_name(name):
        raise ValueError(
            f"Constructed run name '{name}' does not match the "
            "CONVENTIONS.md pattern '{phase}_{model}_{params}_{yyyymmdd}_"
            "{short-desc}' (lowercase alnum segments, params like '125m', "
            "date as yyyymmdd, description as lowercase hyphenated words)."
        )
    return name


@dataclasses.dataclass
class WandbConfig:
    project: str = "victor-mc"
    entity: str | None = None  # fill in the real W&B entity/team before first real use
    mode: str = "disabled"  # "online" | "offline" | "disabled"
    tags: list[str] = dataclasses.field(default_factory=list)
    run_name: str = "phase0_dummy_0m_00000000_unnamed-run"
    local_runs_dir: str = "runs"


class WandbLogger:
    """Call `.log(metrics, step)` / `.finish()` exactly as you would call
    `wandb.log` / `wandb.finish` directly. This wrapper decides whether
    that also drives a real W&B run, and *always* mirrors metrics to the
    local `runs/<run_name>/metrics.jsonl` file that CONVENTIONS.md
    requires every run folder to have — so training code gets a working
    metrics record whether or not W&B credentials are configured, and
    Victor-Eval/other agents can read results without a W&B account.

    Falls back from `mode="online"` to `"offline"` (missing API key) or to
    `"disabled"` (wandb not installed) automatically, logging a warning
    each time so the fallback is never silent.
    """

    def __init__(
        self, config: WandbConfig, run_config: dict[str, Any] | None = None
    ) -> None:
        self.config = config
        if not validate_run_name(config.run_name):
            logger.warning(
                "run_name '%s' does not match the CONVENTIONS.md pattern "
                "'{phase}_{model}_{params}_{yyyymmdd}_{short-desc}' "
                "(e.g. 'phase1_mc_125m_20260905_baseline-vs-mc'); proceeding "
                "anyway, but please fix this before a real run.",
                config.run_name,
            )

        self._wandb_module: Any = None
        self._run_dir = Path(config.local_runs_dir) / config.run_name
        self._effective_mode = config.mode

        if self._effective_mode in ("online", "offline"):
            self._init_wandb(run_config or {})

        # Always write the local metrics.jsonl / config.yaml expected by
        # CONVENTIONS.md's run-folder layout, even when a real W&B run is
        # also active, so `runs/` stays a self-sufficient source of truth.
        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._metrics_fp = (self._run_dir / "metrics.jsonl").open("a", encoding="utf-8")
        if run_config is not None:
            self._write_config_yaml(run_config)

    def _init_wandb(self, run_config: dict[str, Any]) -> None:
        try:
            import wandb
        except ImportError:
            logger.warning(
                "mode='%s' requested but the `wandb` package is not "
                "installed; falling back to local-only JSONL logging at "
                "%s/metrics.jsonl. Run `pip install wandb` (see "
                "victor/infra/requirements.txt) to enable real W&B logging.",
                self._effective_mode,
                self._run_dir,
            )
            self._effective_mode = "disabled"
            return

        if self._effective_mode == "online" and not (
            os.environ.get("WANDB_API_KEY") or wandb.api.api_key
        ):
            logger.warning(
                "mode='online' requested but no WANDB_API_KEY is set (and "
                "no cached wandb login found); falling back to 'offline' "
                "mode. Run `wandb login` or set WANDB_API_KEY, then use "
                "mode='online' for a real run."
            )
            self._effective_mode = "offline"

        os.environ["WANDB_MODE"] = self._effective_mode
        self._wandb_module = wandb
        self._wandb_module.init(
            project=self.config.project,
            entity=self.config.entity,
            name=self.config.run_name,
            tags=list(self.config.tags),
            config=run_config,
            dir=str(self._run_dir),
        )

    def _write_config_yaml(self, run_config: dict[str, Any]) -> None:
        try:
            import yaml
        except ImportError:
            logger.debug("pyyaml not installed; skipping config.yaml snapshot.")
            return
        config_path = self._run_dir / "config.yaml"
        if not config_path.exists():
            config_path.write_text(yaml.safe_dump(run_config, sort_keys=False))

    @property
    def effective_mode(self) -> str:
        """The mode actually in effect after any automatic fallback (may
        differ from `self.config.mode`)."""
        return self._effective_mode

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        record = {"step": step, "wall_time_unix": time.time(), **metrics}
        self._metrics_fp.write(json.dumps(record) + "\n")
        self._metrics_fp.flush()
        if self._wandb_module is not None:
            self._wandb_module.log(metrics, step=step)

    def finish(self) -> None:
        self._metrics_fp.close()
        if self._wandb_module is not None:
            self._wandb_module.finish()
