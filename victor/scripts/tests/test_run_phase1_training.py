"""Unit tests for the pure-logic pieces of run_phase1_training.py:
config section parsing, the TrainConfig YAML round trip, resume-from-
checkpoint detection, and the paired-dataloader identical-batches guarantee.

Deliberately does NOT import or call `main()` -- these test the individual
helper functions in isolation, not the orchestrator end to end. Running
the orchestrator itself is left to a human on a real (or toy) config, per
the project lead's explicit instruction.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mc_data.config import CurriculumConfig
from mc_model import (
    AggregationType,
    BackboneConfig,
    BackboneType,
    MCConfig,
    ModelConfig,
)

from victor.infra.checkpoint.checkpoint_manager import CheckpointManager
from victor.infra.config.loader import load_infra_config
from victor.infra.config.schema import (
    CheckpointConfig,
    DistributedConfig,
    RunConfig,
    TrainingInfraConfig,
)
from victor.infra.telemetry.cost_throughput import CostConfig
from victor.infra.telemetry.wandb_logger import WandbConfig
from victor.scripts.run_phase1_training import (
    TrainConfig,
    build_paired_dataloaders,
    parse_model_config,
    parse_train_config,
    resume_if_available,
)

_EXAMPLE_CONFIG_PATH = (
    _REPO_ROOT / "victor" / "scripts" / "configs" / "phase1_training_toy_example.yaml"
)


def _make_infra_config(extra: dict) -> TrainingInfraConfig:
    return TrainingInfraConfig(
        run=RunConfig(
            phase="phase0",
            model_name="mc",
            param_count="1k",
            date="20260906",
            description="unit-test",
        ),
        distributed=DistributedConfig(),
        checkpoint=CheckpointConfig(),
        wandb=WandbConfig(mode="disabled", run_name="phase0_mc_1k_20260906_unit-test"),
        cost=CostConfig(),
        extra=extra,
    )


class TestTrainConfig:
    def test_roundtrip_through_yaml(self):
        original = TrainConfig(
            tokens_path="some/path.bin",
            batch_size=8,
            seq_len_min=16,
            seq_len_max=32,
            total_steps=100,
            eval_interval=10,
            eval_seq_lengths=[8, 16, 32],
            eval_n_samples=4,
            learning_rate=5e-4,
            seed=42,
        )
        text = yaml.safe_dump(dataclasses.asdict(original))
        restored = TrainConfig(**yaml.safe_load(text))
        assert restored == original

    def test_defaults_are_usable_standalone(self):
        cfg = TrainConfig(tokens_path="x.bin")
        assert cfg.batch_size > 0
        assert cfg.seq_len_max >= cfg.seq_len_min
        assert cfg.total_steps > 0


class TestParseModelConfig:
    def test_reconstructs_equal_model_config(self):
        # Route through model_config_to_yaml -> yaml.safe_load, the same
        # path a real YAML config file takes (plain strings for enum
        # fields, e.g. "gru" not BackboneType.GRU) -- dataclasses.asdict()
        # directly would leave live Enum objects in the dict, which is not
        # representative of what `load_infra_config`'s `yaml.safe_load`
        # ever actually produces from a real file.
        from victor.eval.model_interface import model_config_to_yaml

        original = ModelConfig(
            vocab_size=999,
            embed_dim=16,
            hidden_size=16,
            use_mc=True,
            backbone=BackboneConfig(backbone_type=BackboneType.GRU),
            mc=MCConfig(segment_len=4, aggregation=AggregationType.GATED_RESIDUAL),
        )
        extra_dict = yaml.safe_load(model_config_to_yaml(original))
        cfg = _make_infra_config(extra={"model": extra_dict})
        restored = parse_model_config(cfg)
        assert restored == original

    def test_missing_model_section_raises(self):
        cfg = _make_infra_config(extra={})
        with pytest.raises(ValueError, match="model"):
            parse_model_config(cfg)


class TestParseTrainConfig:
    def test_reconstructs_train_config(self):
        train_dict = dataclasses.asdict(
            TrainConfig(tokens_path="x.bin", batch_size=2, total_steps=5)
        )
        cfg = _make_infra_config(extra={"train": train_dict})
        restored = parse_train_config(cfg)
        assert restored.tokens_path == "x.bin"
        assert restored.batch_size == 2
        assert restored.total_steps == 5

    def test_missing_train_section_raises(self):
        cfg = _make_infra_config(extra={})
        with pytest.raises(ValueError, match="train"):
            parse_train_config(cfg)


class TestResumeIfAvailable:
    def test_no_checkpoint_returns_zero(self, tmp_path):
        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.AdamW(model.parameters())
        ckpt_mgr = CheckpointManager(tmp_path / "ckpts")
        assert resume_if_available(ckpt_mgr, model, optimizer) == 0

    def test_resumes_from_saved_step_and_restores_weights(self, tmp_path):
        ckpt_mgr = CheckpointManager(tmp_path / "ckpts")

        original_model = torch.nn.Linear(4, 4)
        original_optimizer = torch.optim.AdamW(original_model.parameters())
        # Perturb weights away from init so we can prove they're actually
        # restored, not just coincidentally matching a fresh init.
        with torch.no_grad():
            original_model.weight.fill_(3.14)
        ckpt_mgr.save(step=9, model=original_model, optimizer=original_optimizer)

        fresh_model = torch.nn.Linear(4, 4)
        fresh_optimizer = torch.optim.AdamW(fresh_model.parameters())
        start_step = resume_if_available(ckpt_mgr, fresh_model, fresh_optimizer)

        assert start_step == 10
        assert torch.allclose(fresh_model.weight, original_model.weight)


class TestBuildPairedDataloaders:
    @pytest.fixture
    def tiny_tokens_file(self, tmp_path) -> Path:
        # load_token_shard expects raw uint16 ids (see mc_data/dataset.py);
        # 2000 tokens is comfortably more than any (seq_len_max + 1) used
        # below, satisfying CurriculumTokenDataset's window-sampling needs.
        rng = np.random.default_rng(0)
        tokens = rng.integers(0, 999, size=2000, dtype=np.uint16)
        path = tmp_path / "tokens.bin"
        tokens.tofile(path)
        return path

    def test_paired_loaders_yield_identical_batches(self, tiny_tokens_file):
        train_cfg = TrainConfig(
            tokens_path=str(tiny_tokens_file),
            batch_size=2,
            seq_len_min=8,
            seq_len_max=16,
            total_steps=5,
            seed=123,
        )
        loader_a, loader_b = build_paired_dataloaders(train_cfg)
        it_a, it_b = iter(loader_a), iter(loader_b)
        for _ in range(5):
            batch_a = next(it_a)
            batch_b = next(it_b)
            assert torch.equal(batch_a["input_ids"], batch_b["input_ids"])
            assert torch.equal(batch_a["labels"], batch_b["labels"])

    def test_missing_tokens_file_raises(self, tmp_path):
        train_cfg = TrainConfig(tokens_path=str(tmp_path / "does_not_exist.bin"))
        with pytest.raises(FileNotFoundError):
            build_paired_dataloaders(train_cfg)


class TestExampleConfigFile:
    """Validates the actual shipped example config that a human would run
    by hand (`victor/scripts/configs/phase1_training_toy_example.yaml`) --
    this is config-loading only (load_infra_config + the two parse_*
    functions), never main()/the training loop itself."""

    def test_example_config_loads_without_error(self):
        assert _EXAMPLE_CONFIG_PATH.exists(), (
            f"{_EXAMPLE_CONFIG_PATH} is missing -- it should ship alongside "
            "run_phase1_training.py."
        )
        cfg = load_infra_config(_EXAMPLE_CONFIG_PATH)
        model_config = parse_model_config(cfg)
        train_config = parse_train_config(cfg)

        assert model_config.vocab_size == 50257
        assert model_config.use_mc is True
        assert model_config.backbone.backbone_type == BackboneType.GRU
        assert model_config.mc.aggregation == AggregationType.GATED_RESIDUAL
        assert train_config.total_steps > 0
        assert train_config.batch_size > 0
        assert train_config.tokens_path  # non-empty

    def test_example_config_run_name_matches_conventions_pattern(self):
        from victor.infra.telemetry.wandb_logger import validate_run_name

        cfg = load_infra_config(_EXAMPLE_CONFIG_PATH)
        assert validate_run_name(cfg.run.run_name)
        # loader.py defaults wandb.run_name to run.run_name when the YAML
        # doesn't override it -- confirm that's actually what happened.
        assert cfg.wandb.run_name == cfg.run.run_name


def test_curriculum_config_importable_for_single_stage_pattern():
    # Smoke check that the single-stage CurriculumConfig pattern
    # build_paired_dataloaders relies on is itself valid per mc_data's own
    # validation rules (only the FINAL stage may have samples=None).
    from mc_data.config import CurriculumStage

    cfg = CurriculumConfig(
        stages=[CurriculumStage("only_stage", min_len=8, max_len=16, samples=None)]
    )
    assert len(cfg.stages) == 1
