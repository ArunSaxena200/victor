"""Tests for CheckpointBank growth, MC readout/aggregation, and gradient flow.

Covers the properties called out in the Victor-Model brief plus the
paper-fidelity fixes (Eq. 6-17 of arXiv:2602.24281), for BOTH backbones:
`BackboneType.GRU` (payload_kind="vector", rank-1 linear-memory adapter) and
`BackboneType.LINEAR_ATTENTION` (payload_kind="matrix", the paper's own
Eq. 2/12-13 memory, no adapter):
  1. Checkpoint bank grows as expected as sequence length increases.
  2. Gradients flow through both the online-segment readout path and the
     checkpoint-bank readout path (no detached/dead gradients).
  3. Forward-pass shape correctness for the MC-wrapped layer.
  4. GRM's softmax relevance weights (gamma) sum to 1 across candidates
     (backbone-agnostic math, tested once at the pure-function level).
  5. Memory Soup's output matches GRM's exactly, per the paper's stated
     equivalence -- checked for both the GRU adapter's implied rank-1
     matrices and Linear Attention's exact matrices.
  6. Sparse Selective Caching (SSC) selects exactly the top-k highest-
     relevance past checkpoints, and reduces to GRM exactly when
     top_k >= number of past checkpoints.
"""

from __future__ import annotations

import pytest
import torch

from mc_model.backbones import GRUBackbone, LinearAttentionBackbone
from mc_model.config import AggregationType, BackboneConfig, BackboneType, MCConfig
from mc_model.memory_cache import (
    CheckpointBank,
    MemoryCachingLayer,
    aggregate_gated_residual,
    aggregate_memory_soup,
    aggregate_sparse_selective,
    build_candidates,
    build_rank1_matrices,
    compute_gamma,
    compute_readouts,
    compute_readouts_exact,
    compute_relevance_logits,
)
from mc_model.models import run_backbone

HIDDEN_SIZE = 16
INPUT_SIZE = 8

BACKBONE_TYPES = [BackboneType.GRU, BackboneType.LINEAR_ATTENTION]


def make_backbone(backbone_type: BackboneType) -> GRUBackbone | LinearAttentionBackbone:
    config = BackboneConfig(
        backbone_type=backbone_type, input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE
    )
    if backbone_type is BackboneType.GRU:
        return GRUBackbone(config)
    return LinearAttentionBackbone(config)


def make_layer(
    backbone_type: BackboneType = BackboneType.GRU, **mc_kwargs: object
) -> MemoryCachingLayer:
    backbone = make_backbone(backbone_type)
    config = MCConfig(**mc_kwargs)  # type: ignore[arg-type]
    return MemoryCachingLayer(backbone, config, input_size=INPUT_SIZE)


# --- 1. Checkpoint bank growth -----------------------------------------------


def test_checkpoint_bank_write_and_len() -> None:
    bank = CheckpointBank()
    assert len(bank) == 0
    zeros = torch.zeros(2, HIDDEN_SIZE)
    bank.write(key=zeros, mean_key=zeros, value=zeros)
    assert len(bank) == 1
    bank.write(key=zeros, mean_key=zeros, value=zeros)
    assert len(bank) == 2
    keys, mean_keys, values = bank.stacked()
    assert keys.shape == (2, 2, HIDDEN_SIZE)
    assert mean_keys.shape == (2, 2, HIDDEN_SIZE)
    assert values.shape == (2, 2, HIDDEN_SIZE)


def test_checkpoint_bank_write_and_len_with_matrix_payload() -> None:
    """Same as above but with a matrix payload (Linear Attention's state)."""
    bank = CheckpointBank()
    zeros_key = torch.zeros(2, HIDDEN_SIZE)
    zeros_matrix = torch.zeros(2, HIDDEN_SIZE, HIDDEN_SIZE)
    bank.write(key=zeros_key, mean_key=zeros_key, value=zeros_matrix)
    bank.write(key=zeros_key, mean_key=zeros_key, value=zeros_matrix)
    assert len(bank) == 2
    keys, mean_keys, values = bank.stacked()
    assert keys.shape == (2, 2, HIDDEN_SIZE)
    assert mean_keys.shape == (2, 2, HIDDEN_SIZE)
    assert values.shape == (2, 2, HIDDEN_SIZE, HIDDEN_SIZE)


def test_checkpoint_bank_respects_max_checkpoints_fifo() -> None:
    bank = CheckpointBank(max_checkpoints=2)
    for i in range(5):
        v = torch.full((1, HIDDEN_SIZE), float(i))
        bank.write(key=v, mean_key=v, value=v)
    assert len(bank) == 2
    _keys, _mean_keys, values = bank.stacked()
    # Oldest entries (0, 1, 2) should have been evicted; only 3 and 4 remain.
    assert torch.equal(values[0, 0], torch.full((HIDDEN_SIZE,), 3.0))
    assert torch.equal(values[0, 1], torch.full((HIDDEN_SIZE,), 4.0))


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
@pytest.mark.parametrize("segment_len", [1, 3, 5, 8])
@pytest.mark.parametrize("seq_len", [1, 4, 7, 10, 16, 25])
def test_bank_size_matches_expected_schedule(
    segment_len: int, seq_len: int, backbone_type: BackboneType
) -> None:
    layer = make_layer(backbone_type=backbone_type, segment_len=segment_len)
    x = torch.randn(2, seq_len, INPUT_SIZE)
    _output, bank_size = layer(x)
    assert bank_size == layer.expected_bank_size(seq_len)


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
def test_bank_grows_monotonically_with_sequence_length(
    backbone_type: BackboneType,
) -> None:
    layer = make_layer(backbone_type=backbone_type, segment_len=4)
    sizes = []
    for seq_len in [4, 8, 12, 20, 32]:
        x = torch.randn(1, seq_len, INPUT_SIZE)
        _output, bank_size = layer(x)
        sizes.append(bank_size)
    assert sizes == sorted(sizes)
    assert sizes[-1] > sizes[0]


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
def test_bank_size_without_final_partial_checkpoint(
    backbone_type: BackboneType,
) -> None:
    layer = make_layer(
        backbone_type=backbone_type,
        segment_len=5,
        checkpoint_final_partial_segment=False,
    )
    x = torch.randn(1, 12, INPUT_SIZE)  # 12 = 2 full segments of 5 + remainder 2
    _output, bank_size = layer(x)
    assert bank_size == 2
    assert bank_size == layer.expected_bank_size(12)


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
def test_bank_size_with_final_partial_checkpoint(backbone_type: BackboneType) -> None:
    layer = make_layer(
        backbone_type=backbone_type,
        segment_len=5,
        checkpoint_final_partial_segment=True,
    )
    x = torch.randn(1, 12, INPUT_SIZE)
    _output, bank_size = layer(x)
    assert bank_size == 3  # 2 full segments + 1 checkpoint for the trailing 2 steps
    assert bank_size == layer.expected_bank_size(12)


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
def test_bank_size_bounded_by_max_checkpoints(backbone_type: BackboneType) -> None:
    layer = make_layer(backbone_type=backbone_type, segment_len=2, max_checkpoints=3)
    x = torch.randn(1, 20, INPUT_SIZE)
    _output, bank_size = layer(x)
    assert bank_size == 3
    assert bank_size == layer.expected_bank_size(20)


# --- build_candidates ---------------------------------------------------------


def test_build_candidates_online_only_when_bank_empty() -> None:
    bank = CheckpointBank()
    online = torch.randn(2, HIDDEN_SIZE)
    keys_all, mean_keys_all, values_all = build_candidates(online, online, online, bank)
    assert keys_all.shape == (2, 1, HIDDEN_SIZE)
    assert torch.equal(values_all[:, -1, :], online)


def test_build_candidates_online_is_last_index() -> None:
    bank = CheckpointBank()
    cached = torch.zeros(2, HIDDEN_SIZE)
    bank.write(key=cached, mean_key=cached, value=cached)
    online = torch.ones(2, HIDDEN_SIZE)
    keys_all, _mean_keys_all, values_all = build_candidates(
        online, online, online, bank
    )
    assert values_all.shape == (2, 2, HIDDEN_SIZE)
    assert torch.equal(values_all[:, -1, :], online)
    assert torch.equal(values_all[:, 0, :], cached)


def test_build_candidates_works_with_matrix_payloads() -> None:
    """build_candidates is shape-agnostic: also works when payloads are
    (batch, hidden, hidden) matrices, as Linear Attention checkpoints are."""
    bank = CheckpointBank()
    key = torch.zeros(2, HIDDEN_SIZE)
    cached_matrix = torch.zeros(2, HIDDEN_SIZE, HIDDEN_SIZE)
    bank.write(key=key, mean_key=key, value=cached_matrix)
    online_matrix = torch.ones(2, HIDDEN_SIZE, HIDDEN_SIZE)
    _keys_all, _mean_keys_all, values_all = build_candidates(
        key, key, online_matrix, bank
    )
    assert values_all.shape == (2, 2, HIDDEN_SIZE, HIDDEN_SIZE)
    assert torch.equal(values_all[:, -1], online_matrix)
    assert torch.equal(values_all[:, 0], cached_matrix)


# --- 2. Gradient flow ---------------------------------------------------------


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
@pytest.mark.parametrize(
    "aggregation",
    [
        AggregationType.RESIDUAL,
        AggregationType.GATED_RESIDUAL,
        AggregationType.MEMORY_SOUP,
        AggregationType.SPARSE_SELECTIVE,
    ],
)
def test_gradients_flow_through_online_and_checkpoint_readout_paths(
    aggregation: AggregationType, backbone_type: BackboneType
) -> None:
    extra_kwargs: dict[str, object] = {}
    if aggregation is AggregationType.SPARSE_SELECTIVE:
        extra_kwargs["top_k"] = 2

    layer = make_layer(
        backbone_type=backbone_type,
        segment_len=3,
        aggregation=aggregation,
        **extra_kwargs,
    )
    x = torch.randn(3, 10, INPUT_SIZE, requires_grad=True)

    output, bank_size = layer(x)
    assert bank_size > 0, "test needs a non-empty bank to exercise the readout path"

    loss = output.sum()
    loss.backward()

    # Online-segment readout path: the backbone's *state-building* params
    # (GRU's cell; Linear Attention's proj_k/proj_v) and MC's own proj_q must
    # receive gradient for every aggregation variant. Two documented
    # exceptions for the matrix-payload (Linear Attention) backbone, both
    # because its exact readout M(q) = M @ q never touches any key vector:
    #   - Linear Attention's own `proj_q` is only used by `backbone.output()`
    #     for the plain baseline path (see models.run_backbone), never
    #     inside MemoryCachingLayer.forward -- covered separately by
    #     test_baseline_gradients_flow_through_linear_attention_output below.
    #   - MC's own `proj_k` feeds only into the relevance score's mean_key
    #     (never into the readout itself, unlike the GRU adapter); for
    #     RESIDUAL aggregation the relevance score is never computed at all,
    #     so proj_k is legitimately unused for this one combination.
    is_matrix_backbone = backbone_type is BackboneType.LINEAR_ATTENTION
    inert_backbone_params = {"proj_q"} if is_matrix_backbone else set()
    for name, param in layer.backbone.named_parameters():
        if name.split(".")[0] in inert_backbone_params:
            continue
        assert param.grad is not None, f"backbone param {name} got no gradient"
        assert torch.any(param.grad != 0), f"backbone param {name} got a zero gradient"

    mc_projections_to_check = ["proj_q"]
    if not (is_matrix_backbone and aggregation is AggregationType.RESIDUAL):
        mc_projections_to_check.append("proj_k")
    for proj_name in mc_projections_to_check:
        proj = getattr(layer, proj_name)
        for name, param in proj.named_parameters():
            assert param.grad is not None, f"{proj_name} param {name} got no gradient"
            assert torch.any(param.grad != 0), f"{proj_name} param {name} got zero grad"

    # Checkpoint-bank readout path is exercised via proj_k/backbone above
    # (checkpoints are just earlier h_t/k_t values). The relevance-weighting
    # path (GRM/Soup/SSC only) additionally exercises proj_u.
    if aggregation is not AggregationType.RESIDUAL:
        for name, param in layer.proj_u.named_parameters():
            assert param.grad is not None, f"proj_u param {name} got no gradient"
            assert torch.any(
                param.grad != 0
            ), f"proj_u param {name} got a zero gradient"

    # Input itself must receive gradient too (end-to-end differentiability).
    assert x.grad is not None
    assert torch.any(x.grad != 0)


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
def test_gradient_reaches_earliest_timestep_via_checkpoint_readout(
    backbone_type: BackboneType,
) -> None:
    """A loss on only the last timestep must still backprop into the first
    timestep's input -- this can only happen through the checkpoint-bank
    readout path (direct recurrence also contributes, but a genuinely
    dead/detached checkpoint readout would be a red flag if this were ever
    zero for a segment_len small enough to checkpoint early)."""
    torch.manual_seed(0)
    layer = make_layer(
        backbone_type=backbone_type,
        segment_len=2,
        aggregation=AggregationType.GATED_RESIDUAL,
    )
    x = torch.randn(1, 6, INPUT_SIZE, requires_grad=True)
    output, bank_size = layer(x)
    assert bank_size >= 2

    loss = output[:, -1, :].sum()
    loss.backward()

    assert x.grad is not None
    assert torch.any(x.grad[:, 0, :] != 0)


# --- 4. Gamma (softmax relevance weights) sum to 1 ----------------------------


@pytest.mark.parametrize("num_candidates", [1, 2, 5])
def test_gamma_sums_to_one_across_candidates(num_candidates: int) -> None:
    torch.manual_seed(0)
    batch_size = 4
    connector = torch.randn(batch_size, HIDDEN_SIZE)
    mean_keys_all = torch.randn(batch_size, num_candidates, HIDDEN_SIZE)
    scale = HIDDEN_SIZE**-0.5

    logits_all = compute_relevance_logits(connector, mean_keys_all, scale)
    gamma = compute_gamma(logits_all)

    assert gamma.shape == (batch_size, num_candidates)
    assert torch.allclose(gamma.sum(dim=-1), torch.ones(batch_size), atol=1e-6)
    assert torch.all(gamma >= 0)


# --- 5. Memory Soup === GRM for a linear memory readout -----------------------


def test_memory_soup_matches_grm_for_linear_memory() -> None:
    torch.manual_seed(1)
    batch_size, num_candidates, hidden_size = 3, 4, HIDDEN_SIZE
    scale = hidden_size**-0.5

    query = torch.randn(batch_size, hidden_size)
    connector = torch.randn(batch_size, hidden_size)
    keys_all = torch.randn(batch_size, num_candidates, hidden_size)
    mean_keys_all = torch.randn(batch_size, num_candidates, hidden_size)
    values_all = torch.randn(batch_size, num_candidates, hidden_size)

    readouts_all = compute_readouts(query, keys_all, values_all, scale)
    logits_all = compute_relevance_logits(connector, mean_keys_all, scale)

    grm_output = aggregate_gated_residual(logits_all, readouts_all)
    matrices_all = build_rank1_matrices(values_all, keys_all, scale)
    soup_output = aggregate_memory_soup(logits_all, matrices_all, query)

    assert torch.allclose(grm_output, soup_output, atol=1e-5)


def test_memory_soup_matches_grm_for_exact_matrix_memory() -> None:
    """Same equivalence, but for the Linear Attention backbone's exact
    (non-adapter) matrix readout: matrices_all is used as-is, no rank-1
    construction needed."""
    torch.manual_seed(5)
    batch_size, num_candidates, hidden_size = 3, 4, HIDDEN_SIZE
    scale = hidden_size**-0.5

    query = torch.randn(batch_size, hidden_size)
    connector = torch.randn(batch_size, hidden_size)
    mean_keys_all = torch.randn(batch_size, num_candidates, hidden_size)
    matrices_all = torch.randn(batch_size, num_candidates, hidden_size, hidden_size)

    readouts_all = compute_readouts_exact(query, matrices_all)
    logits_all = compute_relevance_logits(connector, mean_keys_all, scale)

    grm_output = aggregate_gated_residual(logits_all, readouts_all)
    soup_output = aggregate_memory_soup(logits_all, matrices_all, query)

    assert torch.allclose(grm_output, soup_output, atol=1e-5)


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
def test_memory_soup_matches_grm_end_to_end_through_the_layer(
    backbone_type: BackboneType,
) -> None:
    """Same equivalence, exercised through the full MemoryCachingLayer forward
    pass (two layers with tied weights, one per aggregation type), for both
    the GRU adapter's implied rank-1 matrices and Linear Attention's exact
    checkpoint matrices."""
    torch.manual_seed(2)
    layer_grm = MemoryCachingLayer(
        make_backbone(backbone_type),
        MCConfig(segment_len=3, aggregation=AggregationType.GATED_RESIDUAL),
        input_size=INPUT_SIZE,
    )
    layer_soup = MemoryCachingLayer(
        make_backbone(backbone_type),
        MCConfig(segment_len=3, aggregation=AggregationType.MEMORY_SOUP),
        input_size=INPUT_SIZE,
    )
    # Tie weights so both layers compute over identical parameters.
    layer_soup.load_state_dict(layer_grm.state_dict())

    x = torch.randn(2, 10, INPUT_SIZE)
    with torch.no_grad():
        grm_output, _ = layer_grm(x)
        soup_output, _ = layer_soup(x)

    assert torch.allclose(grm_output, soup_output, atol=1e-5)


# --- 6. Sparse Selective Caching (SSC) -----------------------------------------


def test_ssc_selects_exact_top_k_past_candidates() -> None:
    torch.manual_seed(3)
    batch_size, hidden_size = 1, HIDDEN_SIZE
    num_past = 5
    top_k = 2

    # readouts_all: [past_0..past_4, online] -> 6 candidates.
    readouts_all = torch.randn(batch_size, num_past + 1, hidden_size)
    # Craft distinct, known logits so the top-k choice is unambiguous.
    past_logits = torch.tensor([[1.0, 5.0, 3.0, 0.5, 4.0]])
    online_logit = torch.tensor([[2.0]])
    logits_all = torch.cat([past_logits, online_logit], dim=1)

    output = aggregate_sparse_selective(logits_all, readouts_all, top_k=top_k)

    # Top-2 past logits are indices 1 (5.0) and 4 (4.0); online (index 5,
    # logit 2.0) is always included. Reconstruct the expected weighted sum.
    selected_logits = torch.tensor([[5.0, 4.0, 2.0]])
    gamma = compute_gamma(selected_logits)
    expected = (
        gamma[0, 0] * readouts_all[0, 1]
        + gamma[0, 1] * readouts_all[0, 4]
        + gamma[0, 2] * readouts_all[0, 5]
    )
    assert torch.allclose(output[0], expected, atol=1e-6)


def test_ssc_matches_grm_when_top_k_covers_all_past_candidates() -> None:
    torch.manual_seed(4)
    batch_size, num_candidates, hidden_size = 2, 6, HIDDEN_SIZE
    scale = hidden_size**-0.5
    num_past = num_candidates - 1

    query = torch.randn(batch_size, hidden_size)
    connector = torch.randn(batch_size, hidden_size)
    keys_all = torch.randn(batch_size, num_candidates, hidden_size)
    mean_keys_all = torch.randn(batch_size, num_candidates, hidden_size)
    values_all = torch.randn(batch_size, num_candidates, hidden_size)

    readouts_all = compute_readouts(query, keys_all, values_all, scale)
    logits_all = compute_relevance_logits(connector, mean_keys_all, scale)

    grm_output = aggregate_gated_residual(logits_all, readouts_all)
    ssc_output = aggregate_sparse_selective(logits_all, readouts_all, top_k=num_past)

    assert torch.allclose(grm_output, ssc_output, atol=1e-5)


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
def test_ssc_layer_end_to_end_shape_and_bank_growth(
    backbone_type: BackboneType,
) -> None:
    layer = make_layer(
        backbone_type=backbone_type,
        segment_len=2,
        aggregation=AggregationType.SPARSE_SELECTIVE,
        top_k=2,
    )
    x = torch.randn(2, 12, INPUT_SIZE)
    output, bank_size = layer(x)
    assert output.shape == (2, 12, HIDDEN_SIZE)
    assert bank_size == layer.expected_bank_size(12)


# --- 3. Forward-pass shape correctness ---------------------------------------


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
@pytest.mark.parametrize("batch_size,seq_len", [(1, 1), (2, 7), (4, 20)])
@pytest.mark.parametrize(
    "aggregation", [AggregationType.RESIDUAL, AggregationType.GATED_RESIDUAL]
)
def test_mc_layer_forward_shape(
    batch_size: int,
    seq_len: int,
    aggregation: AggregationType,
    backbone_type: BackboneType,
) -> None:
    layer = make_layer(
        backbone_type=backbone_type, segment_len=4, aggregation=aggregation
    )
    x = torch.randn(batch_size, seq_len, INPUT_SIZE)
    output, _bank_size = layer(x)
    assert output.shape == (batch_size, seq_len, HIDDEN_SIZE)


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
def test_mc_layer_single_step_before_any_checkpoint(
    backbone_type: BackboneType,
) -> None:
    """Before any checkpoint exists, aggregation must fall back to just the
    online segment (a single-candidate softmax is trivially 1.0)."""
    layer = make_layer(
        backbone_type=backbone_type,
        segment_len=100,
        aggregation=AggregationType.GATED_RESIDUAL,
        checkpoint_final_partial_segment=False,
    )
    x = torch.randn(2, 3, INPUT_SIZE)
    output, bank_size = layer(x)
    assert bank_size == 0
    assert output.shape == (2, 3, HIDDEN_SIZE)


# --- LinearAttentionBackbone: state/update/readout correctness ---------------


def test_linear_attention_init_state_is_zero_matrix() -> None:
    backbone = LinearAttentionBackbone(
        BackboneConfig(
            backbone_type=BackboneType.LINEAR_ATTENTION,
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
        )
    )
    h0 = backbone.init_state(batch_size=3, device=torch.device("cpu"))
    assert h0.shape == (3, HIDDEN_SIZE, HIDDEN_SIZE)
    assert torch.equal(h0, torch.zeros(3, HIDDEN_SIZE, HIDDEN_SIZE))


def test_linear_attention_step_applies_hebbian_outer_product_update() -> None:
    """M_t = M_{t-1} + v_t k_t^T (Eq. 2/12), checked against the backbone's
    own proj_k/proj_v so this test doesn't hardcode unrelated weights."""
    torch.manual_seed(6)
    backbone = LinearAttentionBackbone(
        BackboneConfig(
            backbone_type=BackboneType.LINEAR_ATTENTION,
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
        )
    )
    h0 = backbone.init_state(batch_size=2, device=torch.device("cpu"))
    x_t = torch.randn(2, INPUT_SIZE)

    with torch.no_grad():
        h1 = backbone.step(x_t, h0)
        k_t = backbone.proj_k(x_t)
        v_t = backbone.proj_v(x_t)
        expected_update = torch.einsum("bh,bg->bhg", v_t, k_t)

    assert h1.shape == (2, HIDDEN_SIZE, HIDDEN_SIZE)
    assert torch.allclose(h1, h0 + expected_update, atol=1e-6)


def test_linear_attention_state_accumulates_across_steps() -> None:
    """M grows by one outer-product term per step (it never resets/decays
    within a segment) -- a basic sanity check on the Hebbian accumulation."""
    torch.manual_seed(7)
    backbone = LinearAttentionBackbone(
        BackboneConfig(
            backbone_type=BackboneType.LINEAR_ATTENTION,
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
        )
    )
    h = backbone.init_state(batch_size=1, device=torch.device("cpu"))
    expected = torch.zeros(1, HIDDEN_SIZE, HIDDEN_SIZE)
    with torch.no_grad():
        for _ in range(4):
            x_t = torch.randn(1, INPUT_SIZE)
            h = backbone.step(x_t, h)
            expected = expected + torch.einsum(
                "bh,bg->bhg", backbone.proj_v(x_t), backbone.proj_k(x_t)
            )
    assert torch.allclose(h, expected, atol=1e-5)


def test_linear_attention_output_is_exact_matrix_vector_product() -> None:
    """`output(x_t, h) = h @ proj_q(x_t)` (Eq. 13's M(q) = M @ q), used by the
    plain baseline path so a matrix state can feed a linear head."""
    torch.manual_seed(8)
    backbone = LinearAttentionBackbone(
        BackboneConfig(
            backbone_type=BackboneType.LINEAR_ATTENTION,
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
        )
    )
    h = torch.randn(2, HIDDEN_SIZE, HIDDEN_SIZE)
    x_t = torch.randn(2, INPUT_SIZE)
    with torch.no_grad():
        output = backbone.output(x_t, h)
        expected = torch.einsum("bhg,bg->bh", h, backbone.proj_q(x_t))
    assert output.shape == (2, HIDDEN_SIZE)
    assert torch.allclose(output, expected, atol=1e-6)


def test_backbone_config_accepts_linear_attention() -> None:
    config = BackboneConfig(backbone_type=BackboneType.LINEAR_ATTENTION)
    assert config.backbone_type is BackboneType.LINEAR_ATTENTION


def test_baseline_gradients_flow_through_linear_attention_output() -> None:
    """Companion to the exclusion in
    test_gradients_flow_through_online_and_checkpoint_readout_paths: Linear
    Attention's own `proj_q` IS on the gradient path for the plain baseline
    (no MC), via `backbone.output()` in `run_backbone`."""
    backbone = LinearAttentionBackbone(
        BackboneConfig(
            backbone_type=BackboneType.LINEAR_ATTENTION,
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
        )
    )
    x = torch.randn(2, 5, INPUT_SIZE, requires_grad=True)
    output = run_backbone(backbone, x)
    output.sum().backward()

    for name, param in backbone.named_parameters():
        assert param.grad is not None, f"backbone param {name} got no gradient"
        assert torch.any(param.grad != 0), f"backbone param {name} got a zero gradient"
