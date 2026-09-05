from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from victor.infra.config.loader import RequiresHumanApprovalError, load_infra_config

_CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


def _write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data))
    return path


def _minimal_config(**distributed_overrides) -> dict:
    return {
        "run": {
            "phase": "phase1",
            "model_name": "mc",
            "param_count": "125m",
            "date": "20260101",
            "description": "unit-test",
        },
        "distributed": {"num_nodes": 1, "gpus_per_node": 1, **distributed_overrides},
    }


def test_single_node_config_loads_without_approval(tmp_path):
    path = _write_yaml(tmp_path / "cfg.yaml", _minimal_config(gpus_per_node=8))
    cfg = load_infra_config(path)
    assert cfg.distributed.total_gpus == 8
    assert not cfg.distributed.exceeds_single_node_limit
    assert cfg.run.run_name == "phase1_mc_125m_20260101_unit-test"


def test_multi_node_without_approval_raises(tmp_path):
    path = _write_yaml(
        tmp_path / "cfg.yaml", _minimal_config(num_nodes=2, gpus_per_node=8)
    )
    with pytest.raises(RequiresHumanApprovalError):
        load_infra_config(path)


def test_more_than_8_gpus_single_node_without_approval_raises(tmp_path):
    path = _write_yaml(
        tmp_path / "cfg.yaml", _minimal_config(num_nodes=1, gpus_per_node=16)
    )
    with pytest.raises(RequiresHumanApprovalError):
        load_infra_config(path)


def test_multi_node_with_explicit_approval_loads(tmp_path):
    path = _write_yaml(
        tmp_path / "cfg.yaml",
        _minimal_config(num_nodes=4, gpus_per_node=8, human_approved_multi_node=True),
    )
    cfg = load_infra_config(path)
    assert cfg.distributed.total_gpus == 32


def test_extra_keys_are_preserved():
    path = _CONFIGS_DIR / "fsdp" / "phase1_single_node.yaml"
    cfg = load_infra_config(path)
    assert "train" in cfg.extra
    assert cfg.extra["train"]["micro_batch_size"] == 8


def test_shipped_phase1_fsdp_config_loads_cleanly():
    cfg = load_infra_config(_CONFIGS_DIR / "fsdp" / "phase1_single_node.yaml")
    assert cfg.distributed.backend == "fsdp"
    assert cfg.distributed.num_nodes == 1
    assert cfg.distributed.gpus_per_node == 8
    assert not cfg.distributed.exceeds_single_node_limit


def test_shipped_phase1_deepspeed_config_loads_cleanly():
    cfg = load_infra_config(
        _CONFIGS_DIR / "deepspeed" / "phase1_zero2_single_node.launch.yaml"
    )
    assert cfg.distributed.backend == "deepspeed"
    assert cfg.distributed.deepspeed_config_path.endswith(
        "phase1_zero2_single_node.json"
    )
    assert not cfg.distributed.exceeds_single_node_limit


def test_shipped_multi_node_example_requires_approval():
    path = _CONFIGS_DIR / "fsdp" / "phase2_multi_node_EXAMPLE_REQUIRES_APPROVAL.yaml"
    with pytest.raises(RequiresHumanApprovalError):
        load_infra_config(path)
