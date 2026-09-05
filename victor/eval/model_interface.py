"""The interface eval/ needs from any model under test, and the (stubbed)
checkpoint-loading entry point for Victor-Model's output.

PLANNED INTEGRATION PATH (confirmed by the project lead 2026-09-05; not
yet implemented -- `load_checkpoint` stays a NotImplementedError stub
until real checkpoints exist, per the lead's explicit instruction not to
build ahead of that):

  - Checkpoints are saved/loaded via Victor-Infra's `CheckpointManager`
    (`victor/infra/checkpoint/checkpoint_manager.py`), whose `save()`
    payload already bundles model + optimizer + scheduler + RNG state in
    one `.pt` file (see that module's docstring). `load_checkpoint` below
    should call `CheckpointManager(...).load(path, model=...)` (or
    `.load_latest(...)`) once a concrete model instance exists to load
    into.
  - That model instance is built from Victor-Model's own config +
    factory functions in `victor/model/mc_model/`: construct a
    `ModelConfig` (`victor/model/mc_model/config.py` -- top-level fields
    `vocab_size`, `embed_dim`, `hidden_size`, `use_mc`, plus nested
    `backbone`/`mc` configs) and pass it to `build_mc_model` (when
    `use_mc=True`) or `build_baseline_model` (when `use_mc=False`), both
    exported from `victor.model.mc_model`. Both return a
    `RecurrentSequenceModel` that already satisfies `SequenceModel`
    below (same `(batch, seq_len) -> (batch, seq_len, vocab_size)`
    contract).
  - So the eventual `load_checkpoint` body is roughly: read
    `model_config` (however Victor-Model/Infra decide to serialize
    `ModelConfig` alongside the checkpoint -- not yet settled), call the
    matching `build_*_model`, then `CheckpointManager(checkpoint_dir).load(
    path, model)` to fill in trained weights, then `model.eval()`.
  - Victor-Model's `mc_model` package is mid-revision (adding a second
    `LinearAttentionBackbone` alongside `GRUBackbone` -- see
    `victor/model/mc_model/config.py`'s `BackboneType`), so the exact
    `ModelConfig` shape may still shift before Phase 1; this integration
    isn't implemented yet specifically to avoid coding against a moving
    target. Revisit once Victor-Model/Infra publish the checkpoint+config
    serialization convention they intend to use together (the one
    remaining gap: *where*/*how* `ModelConfig` itself gets saved next to
    a `CheckpointManager` payload -- that payload's own `extra_state`
    dict is one natural place, but hasn't been agreed).

Until this lands, everything in victor/eval is verified against
`dummy_model.py` instead, which implements the same `SequenceModel`
protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class SequenceModel(Protocol):
    """Minimal interface every task runner in victor/eval programs against.

    Both the toy models in dummy_model.py and (eventually) real Victor-Model
    checkpoints should satisfy this so task code never branches on model
    type.
    """

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        """input_ids: (batch, seq_len) LongTensor of token ids.

        Returns logits: (batch, seq_len, vocab_size) float Tensor.
        """
        ...


@dataclass
class CheckpointSpec:
    """Identifies a Victor-Model checkpoint to load for evaluation."""

    path: str
    model_name: str
    params: str
    architecture: str  # "mc" | "baseline_rnn" | ...


def load_checkpoint(spec: CheckpointSpec) -> SequenceModel:
    """Load a Victor-Model checkpoint as a `SequenceModel`.

    STUB: not implemented. See the module docstring's "PLANNED
    INTEGRATION PATH" for the confirmed target design (Victor-Infra's
    `CheckpointManager` + Victor-Model's `ModelConfig`/`build_mc_model`/
    `build_baseline_model`) -- left unimplemented on purpose until
    Victor-Model's mid-revision `mc_model` package (and the still-unsettled
    question of where `ModelConfig` itself gets serialized) settles, so
    this isn't built against a moving target.

    Until then, use the toy models in `dummy_model.py` to exercise the
    harness end-to-end.
    """
    raise NotImplementedError(
        "load_checkpoint() is a stub pending Victor-Model's mc_model "
        "package settling and a decision on where ModelConfig is "
        "serialized alongside a CheckpointManager payload (see this "
        f"module's docstring for the planned integration path). Requested "
        "spec: "
        f"{spec}. Use victor.eval.dummy_model for harness verification in "
        "the meantime."
    )
