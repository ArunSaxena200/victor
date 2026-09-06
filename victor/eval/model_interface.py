"""The interface eval/ needs from any model under test, and the
checkpoint-loading entry point for Victor-Model's output.

INTEGRATION PATH (implemented 2026-09-05, project-lead integration pass):

  - Checkpoints are saved/loaded via Victor-Infra's `CheckpointManager`
    (`victor/infra/checkpoint/checkpoint_manager.py`), whose `save()`
    payload bundles model + optimizer + scheduler + RNG state, plus an
    arbitrary `extra_state` dict, in one `.pt` file.
  - The previously-open question -- *where* `ModelConfig` itself gets
    serialized alongside a `CheckpointManager` payload -- is resolved as:
    the saver must pass `extra_state={"model_config_yaml": <yaml string>}`
    (see `model_config_to_yaml` below) when calling `CheckpointManager.save`.
    `load_checkpoint` reads that key back out to know how to reconstruct
    the model before loading weights into it.
  - The model instance is built from Victor-Model's own config + factory
    functions in `victor/model/mc_model/`: a `ModelConfig`
    (`victor/model/mc_model/config.py`) is passed to `build_mc_model`
    (when `use_mc=True`) or `build_baseline_model` (when `use_mc=False`),
    both exported from `mc_model`. Both return a `RecurrentSequenceModel`
    that already satisfies `SequenceModel` below.
  - `load_checkpoint` therefore: (1) peeks the checkpoint's `extra_state`
    for `model_config_yaml` via a raw `torch.load`, (2) reconstructs
    `ModelConfig` from that YAML, (3) builds the matching model via
    `build_mc_model`/`build_baseline_model`, (4) uses
    `CheckpointManager(...).load(path, model)` to fill in trained weights
    (RNG restore disabled -- loading a checkpoint for eval should not
    perturb the caller's global RNG state), (5) calls `model.eval()`.
  - `mc_model` and `mc_data` are installed as editable packages (`pip
    install -e victor/model`, `-e victor/data`) and so are importable
    directly by name from any environment that ran that install.
    `victor.infra`/`victor.eval` are plain namespace packages with no
    such install; this module adds the repo root to `sys.path` lazily
    (inside `load_checkpoint`) so `victor.infra.checkpoint.checkpoint_manager`
    is importable regardless of the caller's own sys.path setup.

See `victor/scripts/integration_smoke_test.py` for a full worked example
(train a tiny real model, save it, load it back through this function,
run it through the needle-in-haystack task).

`dummy_model.py`'s toy models remain available and still satisfy
`SequenceModel` for harness verification that doesn't need a real
checkpoint.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch
import yaml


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


def _yaml_safe(value: Any) -> Any:
    """Recursively convert Enum members to their plain `.value` (PyYAML's
    SafeDumper dispatches on exact type, so a StrEnum -- despite being a
    str subclass -- is not representable as-is) so `dataclasses.asdict`
    output round-trips through `yaml.safe_dump`/`yaml.safe_load` cleanly.
    """
    import enum

    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, dict):
        return {k: _yaml_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_yaml_safe(v) for v in value]
    return value


def model_config_to_yaml(model_config: Any) -> str:
    """Serialize a `mc_model.ModelConfig` to a YAML string for embedding in
    a `CheckpointManager.save(..., extra_state={"model_config_yaml": ...})`
    call. Kept generic over the exact `ModelConfig` type (rather than
    importing `mc_model` at module level) so `victor.eval` does not gain a
    hard import-time dependency on `mc_model` being installed.
    """
    return yaml.safe_dump(_yaml_safe(dataclasses.asdict(model_config)), sort_keys=False)


def model_config_from_yaml(yaml_text: str) -> Any:
    """Inverse of `model_config_to_yaml`: reconstruct a `mc_model.ModelConfig`
    (with its nested `BackboneConfig`/`MCConfig`) from a YAML string.
    """
    from mc_model import AggregationType, BackboneConfig, BackboneType, MCConfig, ModelConfig

    d = yaml.safe_load(yaml_text)
    backbone_dict = dict(d["backbone"])
    backbone_dict["backbone_type"] = BackboneType(backbone_dict["backbone_type"])
    mc_dict = dict(d["mc"])
    mc_dict["aggregation"] = AggregationType(mc_dict["aggregation"])
    return ModelConfig(
        vocab_size=d["vocab_size"],
        embed_dim=d["embed_dim"],
        hidden_size=d["hidden_size"],
        use_mc=d["use_mc"],
        backbone=BackboneConfig(**backbone_dict),
        mc=MCConfig(**mc_dict),
    )


def load_checkpoint(spec: CheckpointSpec) -> SequenceModel:
    """Load a Victor-Model checkpoint as a `SequenceModel`.

    Requires the checkpoint to have been saved with
    `extra_state={"model_config_yaml": model_config_to_yaml(config)}`
    passed to `CheckpointManager.save` (see this module's docstring).
    Raises `ValueError` if that key is missing -- e.g. a checkpoint saved
    by code that hasn't adopted this convention yet.
    """
    import sys
    from pathlib import Path

    path = Path(spec.path)

    # Peek extra_state to learn how to reconstruct the model before we can
    # hand it to CheckpointManager.load (which loads weights INTO an
    # already-built model instance).
    raw_payload = torch.load(path, map_location="cpu", weights_only=False)
    extra_state = raw_payload.get("extra_state", {})
    if "model_config_yaml" not in extra_state:
        raise ValueError(
            f"Checkpoint at {path} has no 'model_config_yaml' in extra_state "
            "-- it was not saved via the load_checkpoint integration "
            "convention (see model_interface.py docstring). Requested "
            f"spec: {spec}"
        )
    model_config = model_config_from_yaml(extra_state["model_config_yaml"])

    from mc_model import build_baseline_model, build_mc_model

    build_fn = build_mc_model if model_config.use_mc else build_baseline_model
    model = build_fn(model_config)

    # victor.infra is a plain namespace package (no pip install); make sure
    # the repo root is importable regardless of the caller's own sys.path.
    _repo_root = Path(__file__).resolve().parents[2]
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))
    from victor.infra.checkpoint.checkpoint_manager import CheckpointManager

    ckpt_mgr = CheckpointManager(path.parent, keep_last_n=None)
    ckpt_mgr.load(path, model, restore_rng=False)
    model.eval()
    return model
