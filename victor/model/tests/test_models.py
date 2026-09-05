"""Tests for the full baseline vs. MC sequence models, for both backbones."""

from __future__ import annotations

import pytest
import torch

from mc_model.config import BackboneConfig, BackboneType, MCConfig, ModelConfig
from mc_model.models import (
    RecurrentSequenceModel,
    build_baseline_model,
    build_mc_model,
)

VOCAB_SIZE = 32
EMBED_DIM = 8
HIDDEN_SIZE = 16

BACKBONE_TYPES = [BackboneType.GRU, BackboneType.LINEAR_ATTENTION]


def make_config(
    backbone_type: BackboneType = BackboneType.GRU, **overrides: object
) -> ModelConfig:
    defaults: dict[str, object] = dict(
        vocab_size=VOCAB_SIZE,
        embed_dim=EMBED_DIM,
        hidden_size=HIDDEN_SIZE,
        backbone=BackboneConfig(backbone_type=backbone_type),
        mc=MCConfig(segment_len=4),
    )
    defaults.update(overrides)
    return ModelConfig(**defaults)  # type: ignore[arg-type]


def random_tokens(batch_size: int, seq_len: int) -> torch.Tensor:
    return torch.randint(0, VOCAB_SIZE, (batch_size, seq_len))


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
def test_baseline_forward_shape(backbone_type: BackboneType) -> None:
    model = build_baseline_model(make_config(backbone_type))
    tokens = random_tokens(2, 10)
    logits = model(tokens)
    assert logits.shape == (2, 10, VOCAB_SIZE)
    assert model.last_bank_size is None


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
def test_mc_forward_shape_matches_baseline(backbone_type: BackboneType) -> None:
    model = build_mc_model(make_config(backbone_type))
    tokens = random_tokens(2, 10)
    logits = model(tokens)
    assert logits.shape == (2, 10, VOCAB_SIZE)
    assert model.last_bank_size is not None
    assert model.last_bank_size > 0


def test_build_baseline_and_mc_ignore_config_use_mc_flag() -> None:
    config = make_config(use_mc=True)
    baseline = build_baseline_model(config)
    assert baseline.memory_cache is None

    config2 = make_config(use_mc=False)
    mc_model = build_mc_model(config2)
    assert mc_model.memory_cache is not None


def test_recurrent_sequence_model_respects_use_mc_flag_directly() -> None:
    baseline = RecurrentSequenceModel(make_config(use_mc=False))
    mc_model = RecurrentSequenceModel(make_config(use_mc=True))
    assert baseline.memory_cache is None
    assert mc_model.memory_cache is not None


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
def test_mc_model_has_more_parameters_than_baseline(
    backbone_type: BackboneType,
) -> None:
    baseline = build_baseline_model(make_config(backbone_type))
    mc_model = build_mc_model(make_config(backbone_type))
    baseline_params = sum(p.numel() for p in baseline.parameters())
    mc_params = sum(p.numel() for p in mc_model.parameters())
    assert mc_params > baseline_params


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
def test_mc_bank_size_tracks_sequence_length(backbone_type: BackboneType) -> None:
    model = build_mc_model(make_config(backbone_type, mc=MCConfig(segment_len=3)))
    for seq_len in [3, 9, 15]:
        tokens = random_tokens(1, seq_len)
        model(tokens)
        assert model.last_bank_size == model.memory_cache.expected_bank_size(seq_len)


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
def test_gradients_flow_into_embedding_for_both_models(
    backbone_type: BackboneType,
) -> None:
    for build in (build_baseline_model, build_mc_model):
        model = build(make_config(backbone_type))
        tokens = random_tokens(2, 10)
        logits = model(tokens)
        loss = logits.sum()
        loss.backward()
        assert model.embedding.weight.grad is not None
        assert torch.any(model.embedding.weight.grad != 0)


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
def test_single_timestep_sequence_does_not_crash(backbone_type: BackboneType) -> None:
    for build in (build_baseline_model, build_mc_model):
        model = build(make_config(backbone_type))
        tokens = random_tokens(1, 1)
        logits = model(tokens)
        assert logits.shape == (1, 1, VOCAB_SIZE)
