"""Structured configuration objects for backbones, Memory Caching, and models.

Per CONVENTIONS.md, structured config uses dataclasses rather than loose
dicts. These dataclasses are the single source of truth for how a model is
built; Victor-Infra can layer YAML (or another serialization) on top by
loading into / dumping from these types, but the dataclasses themselves are
the shared contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class BackboneType(StrEnum):
    """Recurrent backbone selection.

    GRU and LINEAR_ATTENTION are implemented. GRU uses a rank-1
    linear-memory *adapter* for MC checkpoints (see memory_cache.py module
    docstring) since a GRU hidden state isn't natively a queryable function.
    LINEAR_ATTENTION implements the paper's own simplest memory module
    (Eq. 2/12-13) natively: a full (hidden_size x hidden_size) matrix state
    with an exact linear readout, no adapter/approximation needed. MAMBA and
    S4 are listed here (not left to a bare string) so config validation and
    downstream tooling can already reason about them, but selecting either
    currently raises NotImplementedError from `build_backbone` /
    `BackboneConfig`.
    """

    GRU = "gru"
    LINEAR_ATTENTION = "linear_attention"
    MAMBA = "mamba"
    S4 = "s4"


class AggregationType(StrEnum):
    """MC output-aggregation variants, per Behrouz et al. (arXiv:2602.24281).

    All four variants from the paper (Eq. 6-17) are implemented:
      - RESIDUAL: Residual Memory (RM, Eq. 6-7) -- plain unweighted sum.
      - GATED_RESIDUAL: Gated Residual Memory (GRM, Eq. 8-10) -- softmax
        relevance-weighted sum.
      - MEMORY_SOUP: Memory Soup (MS, Eq. 14-15) -- parameter-level average
        of cached memory modules, then a single query application.
      - SPARSE_SELECTIVE: Sparse Selective Caching (SSC, Eq. 16-17) -- GRM
        restricted to the top-`k` most relevant past checkpoints.

    See the module docstring in memory_cache.py for the exact formulas and
    the GRU-adapter design decision (the paper's own backbones are
    matrix/MLP-valued associative memories; ours is a GRU, so each
    checkpoint is given a linear-memory-style readout as a scoping
    simplification -- flagged for the human lead there).
    """

    RESIDUAL = "residual"
    GATED_RESIDUAL = "gated_residual"
    MEMORY_SOUP = "memory_soup"
    SPARSE_SELECTIVE = "sparse_selective"


@dataclass
class BackboneConfig:
    """Config for the recurrent backbone that both baseline and MC models share."""

    backbone_type: BackboneType = BackboneType.GRU
    input_size: int = 64
    hidden_size: int = 128

    def __post_init__(self) -> None:
        if self.input_size <= 0:
            raise ValueError(f"input_size must be positive, got {self.input_size}")
        if self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {self.hidden_size}")
        implemented = (BackboneType.GRU, BackboneType.LINEAR_ATTENTION)
        if self.backbone_type not in implemented:
            raise NotImplementedError(
                f"Backbone '{self.backbone_type.value}' is reserved for a future "
                f"phase; only {[b.value for b in implemented]} are implemented."
            )


@dataclass
class MCConfig:
    """Configuration for the Memory Caching module (checkpointing + read + gate)."""

    segment_len: int = 16
    """Snapshot the hidden state into the bank every `segment_len` steps."""

    aggregation: AggregationType = AggregationType.GATED_RESIDUAL
    """How cached-checkpoint readouts are combined with the online segment's."""

    checkpoint_final_partial_segment: bool = True
    """If the sequence length isn't a multiple of segment_len, also checkpoint
    the trailing partial segment's final hidden state (so information from
    the tail of the sequence is never dropped from the bank)."""

    max_checkpoints: int | None = None
    """Cap on bank size (oldest checkpoints evicted first). None = unbounded
    growth, matching the paper's "growing memory" framing; set to a positive
    int to study a bounded-memory ablation later."""

    top_k: int | None = None
    """Number of past checkpoints SPARSE_SELECTIVE keeps (Eq. 16-17). Required
    (must be a positive int) when `aggregation is SPARSE_SELECTIVE`; ignored
    otherwise. Setting `top_k >= number of past checkpoints` makes SSC's
    output identical to GATED_RESIDUAL's."""

    def __post_init__(self) -> None:
        if self.segment_len <= 0:
            raise ValueError(f"segment_len must be positive, got {self.segment_len}")
        if self.max_checkpoints is not None and self.max_checkpoints <= 0:
            raise ValueError(
                f"max_checkpoints must be positive when set, got {self.max_checkpoints}"
            )
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError(f"top_k must be positive when set, got {self.top_k}")
        if self.aggregation is AggregationType.SPARSE_SELECTIVE and self.top_k is None:
            raise ValueError(
                "top_k must be set to a positive int when "
                "aggregation is AggregationType.SPARSE_SELECTIVE"
            )


@dataclass
class ModelConfig:
    """Top-level config for a full sequence model (embedding + backbone + head).

    Set `use_mc=False` to build the plain baseline (backbone output used
    directly) or `use_mc=True` to wrap the same backbone with
    `MemoryCachingLayer`. `backbone.input_size`/`backbone.hidden_size` are
    kept in sync with `embed_dim`/`hidden_size` in `__post_init__` so callers
    only need to set the top-level fields.
    """

    vocab_size: int = 50257
    """Defaults to GPT-2 BPE's vocab size (tiktoken 'gpt2' encoding) to match
    Victor-Data's tokenizer (victor/data/mc_data/tokenizer.py) out of the
    box; override freely for small/synthetic tests."""
    embed_dim: int = 64
    hidden_size: int = 128
    use_mc: bool = True
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    mc: MCConfig = field(default_factory=MCConfig)

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive, got {self.embed_dim}")
        if self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {self.hidden_size}")
        self.backbone.input_size = self.embed_dim
        self.backbone.hidden_size = self.hidden_size
