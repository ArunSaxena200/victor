"""mc_model: Memory Caching (MC) model implementation for the Victor project.

Public API:
    Config: `BackboneConfig`, `MCConfig`, `ModelConfig`,
        `BackboneType`, `AggregationType`.
    Backbones: `RecurrentBackbone`, `GRUBackbone`, `LinearAttentionBackbone`,
        `build_backbone`.
    Memory Caching: `CheckpointBank`, `MemoryCachingLayer`, plus the pure
        tensor-op building blocks `build_candidates`, `compute_readouts`,
        `compute_readouts_exact`, `build_rank1_matrices`,
        `compute_relevance_logits`, `compute_gamma`, `aggregate_residual`,
        `aggregate_gated_residual`, `aggregate_memory_soup`,
        `aggregate_sparse_selective`.
    Models: `RecurrentSequenceModel`, `build_baseline_model`, `build_mc_model`.

See `victor/docs/PROJECT.md` and `victor/docs/CONVENTIONS.md` for the
project roadmap and cross-agent conventions this package follows.
"""

from .backbones import (
    GRUBackbone,
    LinearAttentionBackbone,
    RecurrentBackbone,
    build_backbone,
)
from .config import (
    AggregationType,
    BackboneConfig,
    BackboneType,
    MCConfig,
    ModelConfig,
)
from .memory_cache import (
    CheckpointBank,
    MemoryCachingLayer,
    aggregate_gated_residual,
    aggregate_memory_soup,
    aggregate_residual,
    aggregate_sparse_selective,
    build_candidates,
    build_rank1_matrices,
    compute_gamma,
    compute_readouts,
    compute_readouts_exact,
    compute_relevance_logits,
)
from .models import (
    RecurrentSequenceModel,
    build_baseline_model,
    build_mc_model,
    run_backbone,
)

__all__ = [
    "AggregationType",
    "BackboneConfig",
    "BackboneType",
    "CheckpointBank",
    "GRUBackbone",
    "LinearAttentionBackbone",
    "MCConfig",
    "MemoryCachingLayer",
    "ModelConfig",
    "RecurrentBackbone",
    "RecurrentSequenceModel",
    "aggregate_gated_residual",
    "aggregate_memory_soup",
    "aggregate_residual",
    "aggregate_sparse_selective",
    "build_backbone",
    "build_baseline_model",
    "build_candidates",
    "build_mc_model",
    "build_rank1_matrices",
    "compute_gamma",
    "compute_readouts",
    "compute_readouts_exact",
    "compute_relevance_logits",
    "run_backbone",
]
