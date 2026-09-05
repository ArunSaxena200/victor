"""Memory Caching (MC): segment-based checkpointing of a recurrent memory,
with a query-conditioned readout of each cached checkpoint and an
aggregation of those readouts with the current ("online") segment's readout.

Implements Eq. 4-17 of Behrouz et al., "Memory Caching: RNNs with Growing
Memory" (arXiv:2602.24281), Google Research.

Paper mechanism (Eq. 4-5)
--------------------------
The sequence is split into segments S^(1)...S^(N). Within segment s, at
step t:

    k_t = x_t W_k,  v_t = x_t W_v,  q_t = x_t W_q
    M_t^(s) = f(M_{t-1}^(s); k_t, v_t)      # the recurrent state update

After segment i finishes, its final state is cached as a *queryable
function* M^(i)_{L^(i)}(.) -- not a static vector. For the paper's own
proof-of-concept backbones (Linear Attention, DLA, Titans, SWLA) the memory
state is already matrix- or MLP-valued, so `M(q)` is a matvec or an MLP
forward pass through the frozen, cached weights.

Two backbones, two readout strategies
--------------------------------------
`MemoryCachingLayer` supports any `RecurrentBackbone` that declares a
`payload_kind` of `"vector"` or `"matrix"` (see backbones.py):

  - GRU (`payload_kind = "vector"`): a GRU's hidden state is a plain
    vector, not a queryable function, and the paper does not itself use a
    GRU backbone. This is a project-level scoping simplification, NOT from
    the paper: to bolt MC onto a GRU, each checkpoint is given a
    *linear-memory-style* readout -- the paper's own Section 4.1 "Linear
    Memory" simplification:

        M^(i)(q_t) = scale * <k_i, q_t> * h^(i)          (scale = 1/sqrt(H))

    i.e. checkpoint i acts as the rank-1 linear map q -> scale * (k_i . q) *
    h_i, equivalent to a matrix M_i = h_i (outer) k_i applied to q. `k_i` is
    a learned key projection of the input at the moment the checkpoint was
    written (playing the role of the paper's k_t in the recurrent update);
    `h_i` is the GRU hidden state at that moment, playing the role of the
    cached memory's "value" (the paper's v_t is not otherwise used, since
    the GRUCell already consumes raw x_t internally rather than a separate
    v_t). This readout only partially represents "memory as a queryable
    function" -- a rank-1 map, not a general matrix/MLP.

  - Linear Attention (`payload_kind = "matrix"`, `LinearAttentionBackbone`):
    the paper's own simplest memory module (Eq. 2/12-13), implemented
    *natively*, no adapter needed. State is a full (hidden_size x
    hidden_size) matrix M, updated by a Hebbian outer-product rule
    `M_t = M_{t-1} + v_t k_t^T`; a checkpoint IS that matrix, and its
    readout is the paper's *exact* linear map:

        M^(i)(q_t) = M^(i) @ q_t                          (no adapter, no
                                                             approximation)

    This directly resolves the fidelity gap the GRU adapter has: a full
    d x d matrix is exactly the "queryable function" the paper's memory
    formalism assumes.

Both backbones plug into the *same* aggregation functions below
(`aggregate_residual`, `aggregate_gated_residual`, `aggregate_memory_soup`,
`aggregate_sparse_selective`) -- gamma/softmax/top-k math never changes;
only how a checkpoint's readout `M^(i)(q)` and its explicit matrix (for
Memory Soup) are computed differs per `payload_kind`, dispatched in
`MemoryCachingLayer._aggregate`.

Aggregation variants (Eq. 6-17)
--------------------------------
Let s be the index of the online (in-progress) segment, and 1..s-1 the
finished, cached segments. At every timestep, "candidates" are the online
segment plus every cached checkpoint (s total when there are s-1 cached
checkpoints).

  - RESIDUAL (RM, Eq. 6-7):
        y_t = M_t^(s)(q_t) + sum_{i=1}^{s-1} M^(i)(q_t)
    Plain unweighted sum. No gate, no normalization.

  - GATED_RESIDUAL (GRM, Eq. 8-10):
        u_t = x_t W_u                                    (its own projection,
                                                            distinct from q_t
                                                            -- the paper's own
                                                            "shared u and q"
                                                            ablation collapses
                                                            to degenerate
                                                            scores, Table 5)
        gamma_t^(i) = softmax_i( <u_t, MeanPooling(S^(i))> )   over i = 1..s
        y_t = sum_i gamma_t^(i) * M^(i)(q_t)             (i ranges over the
                                                            online segment s
                                                            too)
    `MeanPooling(S^(i))` is the mean of the segment's per-step *key* vectors
    k_j (not raw inputs, not hidden states); for the online segment this is
    a running mean updated every step and reset at each checkpoint boundary.

  - MEMORY_SOUP (MS, Eq. 14-15): average the cached modules' *parameters*
    with the same gamma weights, then apply q_t once to the resulting
    "souped" matrix:
        M*_t = sum_i gamma_t^(i) * M_i
        y_t = M*_t(q_t)
    For GRU, M_i is the implied rank-1 matrix h_i (outer) k_i; for Linear
    Attention, M_i is the checkpoint's actual stored matrix -- either way
    this is mathematically identical to GRM for a linear memory module
    (ours are, by construction) -- the paper states this equivalence
    explicitly, since matrix-vector product is linear in the matrix. Kept as
    a distinct code path both for architectural completeness (a stepping
    stone to a future nonlinear/MLP memory module where the two would
    diverge) and as a regression check that both paths agree
    (see test_memory_soup_matches_grm_for_linear_memory).

  - SPARSE_SELECTIVE (SSC, Eq. 16-17): identical relevance scores to GRM,
    but only the top-`k` highest-relevance *past* segments are kept (the
    online segment is always included) before renormalizing:
        r_t^(i) = <u_t, MeanPooling(S^(i))>              (i = 1..s-1, i.e.
                                                            same score as GRM,
                                                            pre-softmax)
        R_t = argTop-k({r_t^(i)})
        y_t = gamma_t^(s) * M_t^(s)(q_t)
              + sum_{i in R_t} gamma_t^(i) * M^(i)(q_t)
    Reduces to GRM exactly when `top_k >= number of past checkpoints`.

Segmentation
------------
Constant-size segments (`segment_len`), matching the paper's default
experiments (16/32/64/128/256/512 tokens tested; 256 default for their 4K
LM runs). The paper's logarithmic ("Log-Linear++") segmentation scheme is
lower priority for Phase 0/1 and is not implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .backbones import RecurrentBackbone
from .config import AggregationType, MCConfig


@dataclass
class _Checkpoint:
    """One cached, queryable memory checkpoint (state at the end of one segment)."""

    key: torch.Tensor
    """k_{L^(i)}: key at the checkpoint step, shape (batch, hidden_size).
    Used inside the GRU adapter's readout M^(i)(q) = scale * <key, q> * value;
    unused (but still recorded) for the Linear Attention backbone, whose
    readout reads `value` directly and doesn't need a separate key."""

    mean_key: torch.Tensor
    """MeanPooling(S^(i)): mean of k_j over the whole segment, shape
    (batch, hidden_size). Used only for the GRM/MS/SSC relevance score --
    backbone-agnostic, same role for both payload kinds."""

    value: torch.Tensor
    """The checkpointed state itself: a (batch, hidden_size) vector (GRU's
    hidden state) or a (batch, hidden_size, hidden_size) matrix (Linear
    Attention's memory), depending on the backbone's `payload_kind`."""


class CheckpointBank:
    """A per-forward-pass growing bank of queryable memory checkpoints.

    Not an nn.Module: it's a plain container built and discarded within a
    single `MemoryCachingLayer.forward` call. Checkpoints hold references to
    live (never `.detach()`-ed) tensors so gradients from a later readout
    flow all the way back to the timestep where that checkpoint was written.
    """

    def __init__(self, max_checkpoints: int | None = None) -> None:
        self.max_checkpoints = max_checkpoints
        self._checkpoints: list[_Checkpoint] = []

    def __len__(self) -> int:
        return len(self._checkpoints)

    def write(
        self, key: torch.Tensor, mean_key: torch.Tensor, value: torch.Tensor
    ) -> None:
        self._checkpoints.append(_Checkpoint(key=key, mean_key=mean_key, value=value))
        if (
            self.max_checkpoints is not None
            and len(self._checkpoints) > self.max_checkpoints
        ):
            self._checkpoints.pop(0)

    def stacked(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (keys, mean_keys, values).

        `keys`/`mean_keys` are (batch, num_checkpoints, hidden_size); `values`
        is (batch, num_checkpoints, hidden_size) for a vector-payload backbone
        or (batch, num_checkpoints, hidden_size, hidden_size) for a
        matrix-payload backbone. Caller must ensure `len(self) > 0`.
        """
        keys = torch.stack([c.key for c in self._checkpoints], dim=1)
        mean_keys = torch.stack([c.mean_key for c in self._checkpoints], dim=1)
        values = torch.stack([c.value for c in self._checkpoints], dim=1)
        return keys, mean_keys, values


# --- Pure tensor ops (module-level, independently unit-testable) ------------


def build_candidates(
    online_key: torch.Tensor,
    online_mean_key: torch.Tensor,
    online_value: torch.Tensor,
    bank: CheckpointBank,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenate cached checkpoints with the online segment into one candidate set.

    The online segment is always the *last* index along the candidate dim,
    so `[..., -1, ...]` reliably picks it out downstream. Shape-agnostic:
    works whether `online_value`/the bank's values are (batch, hidden_size)
    vectors or (batch, hidden_size, hidden_size) matrices.

    Returns (keys_all, mean_keys_all, values_all) with num_candidates =
    len(bank) + 1 inserted at dim 1; keys_all/mean_keys_all are always
    (batch, num_candidates, hidden_size).
    """
    online_key_c = online_key.unsqueeze(1)
    online_mean_key_c = online_mean_key.unsqueeze(1)
    online_value_c = online_value.unsqueeze(1)
    if len(bank) == 0:
        return online_key_c, online_mean_key_c, online_value_c
    bank_keys, bank_mean_keys, bank_values = bank.stacked()
    keys_all = torch.cat([bank_keys, online_key_c], dim=1)
    mean_keys_all = torch.cat([bank_mean_keys, online_mean_key_c], dim=1)
    values_all = torch.cat([bank_values, online_value_c], dim=1)
    return keys_all, mean_keys_all, values_all


def compute_readouts(
    query: torch.Tensor,
    keys_all: torch.Tensor,
    values_all: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Bilinear readout M^(i)(q) = scale * <key_i, q> * value_i for every candidate.

    Args:
        query: (batch, hidden_size)
        keys_all: (batch, num_candidates, hidden_size)
        values_all: (batch, num_candidates, hidden_size)
        scale: attention-style scaling factor (1 / sqrt(hidden_size))

    Returns:
        (batch, num_candidates, hidden_size)
    """
    scores = (keys_all * query.unsqueeze(1)).sum(dim=-1, keepdim=True) * scale
    return scores * values_all


def compute_readouts_exact(
    query: torch.Tensor, matrices_all: torch.Tensor
) -> torch.Tensor:
    """Exact linear-memory readout M^(i)(q) = matrix_i @ q (Eq. 13), no adapter.

    Args:
        query: (batch, hidden_size)
        matrices_all: (batch, num_candidates, hidden_size, hidden_size)

    Returns:
        (batch, num_candidates, hidden_size)
    """
    return torch.einsum("bchg,bg->bch", matrices_all, query)


def build_rank1_matrices(
    values_all: torch.Tensor, keys_all: torch.Tensor, scale: float
) -> torch.Tensor:
    """Explicit rank-1 matrices M_i = scale * value_i (outer) key_i.

    Used only for the GRU adapter's Memory Soup path, so souping (averaging
    matrices) and gating (averaging outputs) can share the exact same
    `aggregate_memory_soup`/`aggregate_gated_residual` math as the Linear
    Attention backbone, which already stores explicit matrices.

    Args:
        values_all: (batch, num_candidates, hidden_size)
        keys_all: (batch, num_candidates, hidden_size)
        scale: attention-style scaling factor (1 / sqrt(hidden_size))

    Returns:
        (batch, num_candidates, hidden_size, hidden_size)
    """
    return scale * torch.einsum("bch,bcg->bchg", values_all, keys_all)


def compute_relevance_logits(
    connector: torch.Tensor, mean_keys_all: torch.Tensor, scale: float
) -> torch.Tensor:
    """<u_t, MeanPooling(S^(i))> for every candidate (Eq. 10, pre-softmax)."""
    return (mean_keys_all * connector.unsqueeze(1)).sum(dim=-1) * scale


def compute_gamma(logits_all: torch.Tensor) -> torch.Tensor:
    """Softmax-normalized relevance weights over the candidate dim (last dim)."""
    return torch.softmax(logits_all, dim=-1)


def aggregate_residual(readouts_all: torch.Tensor) -> torch.Tensor:
    """RM (Eq. 6-7): plain unweighted sum of every candidate's readout."""
    return readouts_all.sum(dim=1)


def aggregate_gated_residual(
    logits_all: torch.Tensor, readouts_all: torch.Tensor
) -> torch.Tensor:
    """GRM (Eq. 8-10): softmax relevance-weighted sum of every candidate's readout."""
    gamma = compute_gamma(logits_all)
    return (gamma.unsqueeze(-1) * readouts_all).sum(dim=1)


def aggregate_memory_soup(
    logits_all: torch.Tensor,
    matrices_all: torch.Tensor,
    query: torch.Tensor,
) -> torch.Tensor:
    """MS (Eq. 14-15): average the per-candidate matrices, then apply the query once.

    M*_t = sum_i gamma_i * M_i; y_t = M*_t(q_t). Backbone-agnostic: the
    caller supplies `matrices_all`, already backbone-appropriate (an exact
    Linear Attention checkpoint matrix, or a GRU adapter's implied rank-1
    matrix from `build_rank1_matrices`). Mathematically identical to
    `aggregate_gated_residual` for a linear memory module (see module
    docstring) -- both backbones' readouts are linear in their matrix.

    Args:
        logits_all: (batch, num_candidates) pre-softmax relevance scores.
        matrices_all: (batch, num_candidates, hidden_size, hidden_size).
        query: (batch, hidden_size).
    """
    gamma = compute_gamma(logits_all)
    souped_matrix = torch.einsum("bc,bchg->bhg", gamma, matrices_all)
    return torch.einsum("bhg,bg->bh", souped_matrix, query)


def aggregate_sparse_selective(
    logits_all: torch.Tensor, readouts_all: torch.Tensor, top_k: int
) -> torch.Tensor:
    """SSC (Eq. 16-17): GRM restricted to the top-`k` most relevant past candidates.

    Assumes the online segment is the last index along the candidate dim
    (as produced by `build_candidates`) and is always kept.
    """
    batch_size, num_candidates, hidden_size = readouts_all.shape
    num_past = num_candidates - 1
    online_logits = logits_all[:, -1:]
    online_readouts = readouts_all[:, -1:, :]

    if num_past == 0:
        gamma = compute_gamma(online_logits)
        return (gamma.unsqueeze(-1) * online_readouts).sum(dim=1)

    k = min(top_k, num_past)
    past_logits = logits_all[:, :num_past]
    past_readouts = readouts_all[:, :num_past, :]

    topk_logits, topk_indices = torch.topk(past_logits, k=k, dim=-1)
    gather_index = topk_indices.unsqueeze(-1).expand(-1, -1, hidden_size)
    topk_readouts = torch.gather(past_readouts, dim=1, index=gather_index)

    selected_logits = torch.cat([topk_logits, online_logits], dim=1)
    selected_readouts = torch.cat([topk_readouts, online_readouts], dim=1)
    gamma = compute_gamma(selected_logits)
    return (gamma.unsqueeze(-1) * selected_readouts).sum(dim=1)


# --- The layer ----------------------------------------------------------------


class MemoryCachingLayer(nn.Module):
    """Wraps a `RecurrentBackbone`, adding segment-based checkpointing + MC readout.

    Drop-in replacement for driving the backbone directly: same input shape
    (batch, seq_len, input_size) and same output shape (batch, seq_len,
    hidden_size), so a baseline model and an MC model can share every other
    component (embedding, output head) and differ only in whether this layer
    sits between the backbone and the head.
    """

    def __init__(
        self, backbone: RecurrentBackbone, config: MCConfig, input_size: int
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.config = config
        self.hidden_size = backbone.hidden_size
        self.scale = self.hidden_size**-0.5
        self.proj_q = nn.Linear(input_size, self.hidden_size)
        self.proj_k = nn.Linear(input_size, self.hidden_size)
        self.proj_u = nn.Linear(input_size, self.hidden_size)
        self.last_bank_size: int = 0

    def _should_checkpoint(self, t: int, seq_len: int) -> bool:
        segment_len = self.config.segment_len
        if (t + 1) % segment_len == 0:
            return True
        is_last_step = t == seq_len - 1
        ends_mid_segment = (t + 1) % segment_len != 0
        return bool(
            self.config.checkpoint_final_partial_segment
            and is_last_step
            and ends_mid_segment
        )

    def expected_bank_size(self, seq_len: int) -> int:
        """Number of checkpoints a sequence of this length produces.

        Exposed so tests (and callers who want to reason about memory
        growth) don't have to reimplement the checkpointing schedule.
        """
        segment_len = self.config.segment_len
        full_segments = seq_len // segment_len
        remainder = seq_len % segment_len
        has_partial_checkpoint = (
            remainder != 0 and self.config.checkpoint_final_partial_segment
        )
        total = full_segments + (1 if has_partial_checkpoint else 0)
        if self.config.max_checkpoints is not None:
            total = min(total, self.config.max_checkpoints)
        return total

    def _aggregate(
        self,
        query: torch.Tensor,
        connector: torch.Tensor,
        keys_all: torch.Tensor,
        mean_keys_all: torch.Tensor,
        values_all: torch.Tensor,
    ) -> torch.Tensor:
        # This is the one place readout math depends on the backbone's
        # payload_kind; everything below (gamma/softmax/top-k) is identical
        # for both. `values_all` is (B, C, H) for a vector-payload backbone
        # (GRU) or (B, C, H, H) for a matrix-payload backbone (Linear
        # Attention, whose checkpoints are already exact matrices).
        if self.backbone.payload_kind == "vector":
            readouts_all = compute_readouts(query, keys_all, values_all, self.scale)
        else:
            readouts_all = compute_readouts_exact(query, values_all)

        aggregation = self.config.aggregation

        if aggregation is AggregationType.RESIDUAL:
            return aggregate_residual(readouts_all)

        logits_all = compute_relevance_logits(connector, mean_keys_all, self.scale)

        if aggregation is AggregationType.GATED_RESIDUAL:
            return aggregate_gated_residual(logits_all, readouts_all)
        if aggregation is AggregationType.MEMORY_SOUP:
            if self.backbone.payload_kind == "vector":
                matrices_all = build_rank1_matrices(values_all, keys_all, self.scale)
            else:
                matrices_all = values_all  # already explicit matrices
            return aggregate_memory_soup(logits_all, matrices_all, query)
        if aggregation is AggregationType.SPARSE_SELECTIVE:
            assert self.config.top_k is not None  # validated in MCConfig
            return aggregate_sparse_selective(
                logits_all, readouts_all, self.config.top_k
            )
        raise AssertionError(
            f"unhandled aggregation {aggregation!r}"
        )  # pragma: no cover

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Args:
            x: input sequence (the embedding, pre-backbone), shape
                (batch, seq_len, input_size).

        Returns:
            output: shape (batch, seq_len, hidden_size) -- per-step MC output.
            bank_size: number of checkpoints written over the full sequence.
        """
        batch_size, seq_len, _ = x.shape
        device = x.device
        h = self.backbone.init_state(batch_size, device)
        bank = CheckpointBank(self.config.max_checkpoints)

        running_key_sum = torch.zeros(batch_size, self.hidden_size, device=device)
        running_key_count = 0
        outputs: list[torch.Tensor] = []

        for t in range(seq_len):
            x_t = x[:, t, :]
            h = self.backbone.step(x_t, h)
            q_t = self.proj_q(x_t)
            k_t = self.proj_k(x_t)
            u_t = self.proj_u(x_t)

            running_key_sum = running_key_sum + k_t
            running_key_count += 1
            online_mean_key = running_key_sum / running_key_count

            keys_all, mean_keys_all, values_all = build_candidates(
                online_key=k_t,
                online_mean_key=online_mean_key,
                online_value=h,
                bank=bank,
            )
            y_t = self._aggregate(q_t, u_t, keys_all, mean_keys_all, values_all)
            outputs.append(y_t)

            if self._should_checkpoint(t, seq_len):
                bank.write(key=k_t, mean_key=online_mean_key, value=h)
                running_key_sum = torch.zeros(
                    batch_size, self.hidden_size, device=device
                )
                running_key_count = 0

        self.last_bank_size = len(bank)
        return torch.stack(outputs, dim=1), self.last_bank_size
