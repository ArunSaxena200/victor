"""Loads a YAML infra config into `TrainingInfraConfig`, enforcing the
>1 node / >8 GPU human-approval gate along the way.

See victor/infra/configs/ for example YAML files and
victor/infra/README.md for the full config contract.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from victor.infra.config.schema import (
    CheckpointConfig,
    DistributedConfig,
    RunConfig,
    TrainingInfraConfig,
)
from victor.infra.telemetry.cost_throughput import CostConfig
from victor.infra.telemetry.wandb_logger import WandbConfig

_KNOWN_TOP_LEVEL_KEYS = {"run", "distributed", "checkpoint", "wandb", "cost"}


class RequiresHumanApprovalError(RuntimeError):
    """Raised when a config requests more than 1 node or more than 8 GPUs
    total without `distributed.human_approved_multi_node: true`.

    Per victor/docs/PROJECT.md's Spend Rule ("no cloud compute spend ...
    without explicit sign-off from the project lead") and the
    Victor-Infra brief ("flags anything requiring more than 1 node/8 GPUs
    for human approval"), no config at this scale may be used to launch
    anything until a human has reviewed and explicitly approved it.
    """


def load_infra_config(path: str | Path) -> TrainingInfraConfig:
    path = Path(path)
    raw: dict[str, Any] = yaml.safe_load(path.read_text()) or {}

    run_cfg = RunConfig(**raw.get("run", {}))
    dist_cfg = DistributedConfig(**raw.get("distributed", {}))
    ckpt_cfg = CheckpointConfig(**raw.get("checkpoint", {}))
    wandb_raw = dict(raw.get("wandb", {}))
    wandb_raw.setdefault("run_name", run_cfg.run_name)
    wandb_cfg = WandbConfig(**wandb_raw)
    cost_cfg = CostConfig(**raw.get("cost", {}))

    if dist_cfg.exceeds_single_node_limit and not dist_cfg.human_approved_multi_node:
        raise RequiresHumanApprovalError(
            f"Config '{path}' requests {dist_cfg.num_nodes} node(s) x "
            f"{dist_cfg.gpus_per_node} GPU(s)/node = {dist_cfg.total_gpus} "
            "GPU(s) total, which exceeds the 1 node / 8 GPU default this "
            "project operates under without sign-off. Do NOT launch "
            "anything with this config. If the project lead has explicitly "
            "approved this specific scale-up (see victor/docs/PROJECT.md's "
            "Spend Rule), set `distributed.human_approved_multi_node: true` "
            "in the YAML and re-run — otherwise reduce num_nodes/"
            "gpus_per_node to fit within 1 node / 8 GPUs."
        )

    extra = {k: v for k, v in raw.items() if k not in _KNOWN_TOP_LEVEL_KEYS}

    return TrainingInfraConfig(
        run=run_cfg,
        distributed=dist_cfg,
        checkpoint=ckpt_cfg,
        wandb=wandb_cfg,
        cost=cost_cfg,
        extra=extra,
    )
