"""Tests for the recurrent backbone interface, GRU, and Linear Attention."""

from __future__ import annotations

import pytest
import torch

from mc_model.backbones import GRUBackbone, LinearAttentionBackbone, build_backbone
from mc_model.config import BackboneConfig, BackboneType


def test_gru_backbone_init_state_shape_and_zeros() -> None:
    backbone = GRUBackbone(BackboneConfig(input_size=8, hidden_size=16))
    h0 = backbone.init_state(batch_size=4, device=torch.device("cpu"))
    assert h0.shape == (4, 16)
    assert torch.equal(h0, torch.zeros(4, 16))


def test_gru_backbone_step_shape() -> None:
    backbone = GRUBackbone(BackboneConfig(input_size=8, hidden_size=16))
    h = backbone.init_state(batch_size=4, device=torch.device("cpu"))
    x_t = torch.randn(4, 8)
    h_next = backbone.step(x_t, h)
    assert h_next.shape == (4, 16)


def test_gru_backbone_step_changes_state() -> None:
    torch.manual_seed(0)
    backbone = GRUBackbone(BackboneConfig(input_size=8, hidden_size=16))
    h = backbone.init_state(batch_size=2, device=torch.device("cpu"))
    x_t = torch.randn(2, 8)
    h_next = backbone.step(x_t, h)
    assert not torch.equal(h, h_next)


def test_gru_backbone_output_is_hidden_state() -> None:
    backbone = GRUBackbone(BackboneConfig(input_size=8, hidden_size=16))
    h = torch.randn(4, 16)
    x_t = torch.randn(4, 8)
    assert torch.equal(backbone.output(x_t, h), h)


def test_gru_backbone_payload_kind_is_vector() -> None:
    assert GRUBackbone.payload_kind == "vector"


def test_build_backbone_returns_gru_for_gru_config() -> None:
    backbone = build_backbone(BackboneConfig())
    assert isinstance(backbone, GRUBackbone)


def test_linear_attention_backbone_payload_kind_is_matrix() -> None:
    assert LinearAttentionBackbone.payload_kind == "matrix"


def test_build_backbone_returns_linear_attention_for_that_config() -> None:
    config = BackboneConfig(
        backbone_type=BackboneType.LINEAR_ATTENTION, input_size=8, hidden_size=16
    )
    backbone = build_backbone(config)
    assert isinstance(backbone, LinearAttentionBackbone)


@pytest.mark.parametrize("backbone_type", [BackboneType.MAMBA, BackboneType.S4])
def test_backbone_config_construction_rejects_future_backbones(
    backbone_type: BackboneType,
) -> None:
    # Validation happens at BackboneConfig construction time, before
    # build_backbone would even be reached.
    with pytest.raises(NotImplementedError):
        BackboneConfig(backbone_type=backbone_type)
