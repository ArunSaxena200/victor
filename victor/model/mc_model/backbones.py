"""Recurrent backbones with a shared step-wise interface.

The Memory Caching (MC) module needs per-timestep access to the backbone's
state so it can checkpoint it into the growing bank. That rules out using
`nn.GRU`'s fused whole-sequence forward directly, so backbones here expose a
`step(x_t, h) -> h'` method plus `init_state`, and MC (or the plain
baseline) drives the timestep loop itself.

Two backbones are implemented:
  - `GRUBackbone`: state is a plain (batch, hidden_size) vector. MC checkpoints
    this state and reads it via a rank-1 linear-memory *adapter* (see
    memory_cache.py module docstring) since a GRU's hidden state isn't
    natively a queryable function.
  - `LinearAttentionBackbone`: state is a full (batch, hidden_size,
    hidden_size) matrix, updated by the paper's own Hebbian outer-product
    rule (Eq. 2/12). MC checkpoints this matrix directly and reads it via an
    *exact* linear map (Eq. 13, M(q) = M @ q) -- no adapter or approximation
    needed, since a matrix already is the "queryable function" the paper's
    memory formalism assumes.

Every backbone declares `payload_kind` ("vector" or "matrix") so
`MemoryCachingLayer` knows which readout math applies to its checkpoints,
without needing to inspect tensor shapes at runtime.

`RecurrentBackbone` is also the seam for Mamba/S4 later: either would
implement this same interface against its own state representation and plug
into `build_backbone` / `MemoryCachingLayer` with no other code changes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Literal

import torch
from torch import nn

from .config import BackboneConfig, BackboneType

PayloadKind = Literal["vector", "matrix"]


class RecurrentBackbone(nn.Module, ABC):
    """Common interface every recurrent backbone must implement."""

    hidden_size: int
    payload_kind: ClassVar[PayloadKind]
    """Whether this backbone's state is a (batch, hidden_size) vector or a
    (batch, hidden_size, hidden_size) matrix -- tells MC which readout math
    (rank-1 adapter vs. exact matvec) applies to its checkpoints."""

    @abstractmethod
    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Return the initial state (shape depends on `payload_kind`)."""

    @abstractmethod
    def step(self, x_t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Advance the recurrence by one timestep.

        Args:
            x_t: input at this timestep, shape (batch, input_size).
            h: previous state (vector or matrix per `payload_kind`).

        Returns:
            New state, same shape as `h`.
        """

    @abstractmethod
    def output(self, x_t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Turn the current state into a (batch, hidden_size) vector, with no
        MC wrapper involved -- used by the plain baseline model (`run_backbone`
        in models.py) so a vector-state and a matrix-state backbone can both
        feed the same downstream linear head. For vector-state backbones this
        is just `h`; for matrix-state backbones this reads the matrix via the
        backbone's own (MC-independent) query projection.
        """


class GRUBackbone(RecurrentBackbone):
    """Single-layer GRU backbone built from `nn.GRUCell` for per-step access."""

    payload_kind: ClassVar[PayloadKind] = "vector"

    def __init__(self, config: BackboneConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.cell = nn.GRUCell(
            input_size=config.input_size, hidden_size=config.hidden_size
        )

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_size, device=device)

    def step(self, x_t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return self.cell(x_t, h)

    def output(self, x_t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        del x_t  # unused: the GRU's hidden state is already the output
        return h


class LinearAttentionBackbone(RecurrentBackbone):
    """Segment-local Linear Attention memory: the paper's own Eq. 2/12-13.

    State is a full (hidden_size x hidden_size) matrix M, updated by a
    Hebbian outer-product rule:

        k_t = x_t W_k,  v_t = x_t W_v
        M_t = M_{t-1} + v_t k_t^T

    Reading the memory at a query q is then an *exact* linear map, with no
    approximation:

        M(q) = M @ q

    `W_k`/`W_v` here are internal to this backbone (they build the state);
    `MemoryCachingLayer` keeps its own separate W_q/W_k/W_u projections for
    MC's relevance scoring and readout (see memory_cache.py). Duplicating
    the key projection this way decouples the backbone's own recurrence from
    MC's bookkeeping -- a deliberate simplification, not something the paper
    requires (the paper shares a single k_t for both roles).
    """

    payload_kind: ClassVar[PayloadKind] = "matrix"

    def __init__(self, config: BackboneConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.proj_k = nn.Linear(config.input_size, config.hidden_size, bias=False)
        self.proj_v = nn.Linear(config.input_size, config.hidden_size, bias=False)
        self.proj_q = nn.Linear(config.input_size, config.hidden_size, bias=False)

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(
            batch_size, self.hidden_size, self.hidden_size, device=device
        )

    def step(self, x_t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        k_t = self.proj_k(x_t)
        v_t = self.proj_v(x_t)
        update = torch.einsum("bh,bg->bhg", v_t, k_t)  # v_t k_t^T outer product
        return h + update

    def output(self, x_t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        q_t = self.proj_q(x_t)
        return torch.einsum("bhg,bg->bh", h, q_t)


def build_backbone(config: BackboneConfig) -> RecurrentBackbone:
    """Factory so model-building code doesn't need to know concrete backbone classes."""
    if config.backbone_type is BackboneType.GRU:
        return GRUBackbone(config)
    if config.backbone_type is BackboneType.LINEAR_ATTENTION:
        return LinearAttentionBackbone(config)
    raise NotImplementedError(
        f"Backbone '{config.backbone_type.value}' is not implemented yet "
        "(reserved for a later phase)."
    )
