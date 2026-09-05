"""Structured (dataclass-backed) config schema for infra-owned training
concerns: run identity, distributed topology, checkpointing, W&B logging,
and cost/throughput. Loaded from YAML by `victor.infra.config.loader`.

This is the "single structured format" CONVENTIONS.md asks Victor-Model/
Victor-Infra to settle on for config shared across subdirectories. Scope
note: this schema covers *infra* concerns only (distributed/checkpoint/
telemetry/cost) — Victor-Model's architecture hyperparameters (layer count,
hidden size, MC memory settings, etc.) are Victor-Model's own config and
are expected to live alongside this in the same YAML file under a
separate top-level key (e.g. `model:`) that this loader does not need to
understand structurally, only pass through if present. See
victor/infra/README.md for the proposed convention and an example.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from victor.infra.telemetry.cost_throughput import CostConfig
from victor.infra.telemetry.wandb_logger import WandbConfig


@dataclasses.dataclass
class RunConfig:
    """Identifies a run per CONVENTIONS.md's naming rule:
    `{phase}_{model}_{params}_{yyyymmdd}_{short-desc}`.
    `date` is an explicit field (not computed from "now") so config files
    are reproducible/inspectable rather than depending on when they
    happen to be loaded.
    """

    phase: str
    model_name: str
    param_count: str
    date: str
    description: str

    @property
    def run_name(self) -> str:
        return f"{self.phase}_{self.model_name}_{self.param_count}_{self.date}_{self.description}"


@dataclasses.dataclass
class DistributedConfig:
    """Distributed training topology and strategy.

    HUMAN APPROVAL GATE: per victor/docs/PROJECT.md's Spend Rule and the
    Victor-Infra brief, any config implying more than 1 node or more than
    8 GPUs total requires explicit project-lead sign-off before use.
    `human_approved_multi_node` defaults to False; `load_infra_config`
    raises `RequiresHumanApprovalError` if the topology exceeds the
    single-node/8-GPU limit while this stays False. Do not flip it to
    True in a config file except to record that a human has actually
    approved that specific config for that specific run.
    """

    backend: str = "fsdp"  # "fsdp" | "deepspeed" | "none"
    num_nodes: int = 1
    gpus_per_node: int = 1
    human_approved_multi_node: bool = False
    sharding_strategy: str = (
        "FULL_SHARD"  # torch.distributed.fsdp.ShardingStrategy name
    )
    mixed_precision: str = "bf16"  # "bf16" | "fp16" | "fp32"
    activation_checkpointing: bool = True
    cpu_offload: bool = False
    deepspeed_config_path: str | None = (
        None  # path to a DeepSpeed JSON config, if backend == "deepspeed"
    )

    @property
    def total_gpus(self) -> int:
        return self.num_nodes * self.gpus_per_node

    @property
    def exceeds_single_node_limit(self) -> bool:
        """True if this topology needs more than 1 node or more than 8
        GPUs — the threshold past which Victor-Infra's brief requires
        human approval before use.
        """
        return self.num_nodes > 1 or self.gpus_per_node > 8


@dataclasses.dataclass
class CheckpointConfig:
    checkpoint_dir: str = "runs/unnamed-run/checkpoints"
    save_every_n_steps: int = 500
    keep_last_n: int = 3
    save_optimizer_state: bool = True


@dataclasses.dataclass
class TrainingInfraConfig:
    run: RunConfig
    distributed: DistributedConfig
    checkpoint: CheckpointConfig
    wandb: WandbConfig
    cost: CostConfig
    # Anything else in the YAML (e.g. Victor-Model's `model:` section, or a
    # `train:` section with batch size/LR/etc.) is preserved verbatim here
    # rather than dropped, so this loader doesn't need to know about every
    # other agent's config schema to be useful as the shared entry point.
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)
