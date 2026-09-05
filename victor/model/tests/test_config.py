"""Validation tests for the dataclass-based configs."""

from __future__ import annotations

import pytest

from mc_model.config import (
    AggregationType,
    BackboneConfig,
    BackboneType,
    MCConfig,
    ModelConfig,
)


def test_backbone_config_defaults_are_gru() -> None:
    config = BackboneConfig()
    assert config.backbone_type is BackboneType.GRU


def test_backbone_config_accepts_linear_attention() -> None:
    config = BackboneConfig(backbone_type=BackboneType.LINEAR_ATTENTION)
    assert config.backbone_type is BackboneType.LINEAR_ATTENTION


@pytest.mark.parametrize("backbone_type", [BackboneType.MAMBA, BackboneType.S4])
def test_backbone_config_rejects_unimplemented_backbones(
    backbone_type: BackboneType,
) -> None:
    with pytest.raises(NotImplementedError):
        BackboneConfig(backbone_type=backbone_type)


@pytest.mark.parametrize("field_name", ["input_size", "hidden_size"])
def test_backbone_config_rejects_non_positive_sizes(field_name: str) -> None:
    with pytest.raises(ValueError):
        BackboneConfig(**{field_name: 0})


def test_mc_config_rejects_non_positive_segment_len() -> None:
    with pytest.raises(ValueError):
        MCConfig(segment_len=0)


def test_mc_config_rejects_non_positive_max_checkpoints() -> None:
    with pytest.raises(ValueError):
        MCConfig(max_checkpoints=0)


def test_mc_config_allows_unbounded_max_checkpoints_by_default() -> None:
    config = MCConfig()
    assert config.max_checkpoints is None


def test_mc_config_rejects_non_positive_top_k() -> None:
    with pytest.raises(ValueError):
        MCConfig(aggregation=AggregationType.SPARSE_SELECTIVE, top_k=0)


def test_mc_config_sparse_selective_requires_top_k() -> None:
    with pytest.raises(ValueError):
        MCConfig(aggregation=AggregationType.SPARSE_SELECTIVE)


def test_mc_config_sparse_selective_with_top_k_is_valid() -> None:
    config = MCConfig(aggregation=AggregationType.SPARSE_SELECTIVE, top_k=4)
    assert config.top_k == 4


def test_mc_config_top_k_ignored_but_validated_for_other_aggregations() -> None:
    # top_k isn't required for non-SSC aggregations, but if set it must still
    # be a positive int.
    config = MCConfig(aggregation=AggregationType.RESIDUAL, top_k=2)
    assert config.top_k == 2
    with pytest.raises(ValueError):
        MCConfig(aggregation=AggregationType.RESIDUAL, top_k=-1)


def test_model_config_syncs_backbone_sizes() -> None:
    config = ModelConfig(embed_dim=32, hidden_size=64)
    assert config.backbone.input_size == 32
    assert config.backbone.hidden_size == 64


def test_model_config_rejects_non_positive_vocab_size() -> None:
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=0)


def test_model_config_rejects_non_positive_embed_dim() -> None:
    with pytest.raises(ValueError):
        ModelConfig(embed_dim=0)


def test_model_config_default_aggregation_is_gated_residual() -> None:
    config = ModelConfig()
    assert config.mc.aggregation is AggregationType.GATED_RESIDUAL


def test_all_four_aggregation_types_are_recognized() -> None:
    assert {a.value for a in AggregationType} == {
        "residual",
        "gated_residual",
        "memory_soup",
        "sparse_selective",
    }
