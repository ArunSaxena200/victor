from __future__ import annotations

import json

from victor.infra.telemetry.wandb_logger import (
    WandbConfig,
    WandbLogger,
    build_run_name,
    validate_run_name,
)


def test_validate_run_name_accepts_convention_example():
    assert validate_run_name("phase1_mc_125m_20260905_baseline-vs-mc")


def test_validate_run_name_rejects_malformed_name():
    assert not validate_run_name("not-a-valid-name")
    assert not validate_run_name("phase1_mc_125m_baseline-vs-mc")  # missing date


def test_build_run_name_matches_convention():
    name = build_run_name("phase1", "mc", "125m", "20260905", "baseline-vs-mc")
    assert name == "phase1_mc_125m_20260905_baseline-vs-mc"
    assert validate_run_name(name)


def test_disabled_mode_writes_local_jsonl(tmp_path):
    config = WandbConfig(
        run_name="phase0_dummy_0m_20260101_smoke-test",
        mode="disabled",
        local_runs_dir=str(tmp_path),
    )
    logger = WandbLogger(config, run_config={"lr": 0.1})
    logger.log({"loss": 1.23}, step=0)
    logger.log({"loss": 0.99}, step=1)
    logger.finish()

    assert logger.effective_mode == "disabled"

    metrics_path = tmp_path / config.run_name / "metrics.jsonl"
    lines = metrics_path.read_text().strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["step"] == 0
    assert first["loss"] == 1.23
    assert "wall_time_unix" in first

    config_path = tmp_path / config.run_name / "config.yaml"
    assert config_path.exists()


def test_online_mode_without_wandb_installed_falls_back_to_disabled(tmp_path):
    # In this sandbox `wandb` is not installed, so mode="online" must not
    # crash -- it should fall back to local-only logging.
    config = WandbConfig(
        run_name="phase0_dummy_0m_20260101_fallback-test",
        mode="online",
        local_runs_dir=str(tmp_path),
    )
    logger = WandbLogger(config)
    assert logger.effective_mode == "disabled"
    logger.log({"loss": 1.0}, step=0)
    logger.finish()

    metrics_path = tmp_path / config.run_name / "metrics.jsonl"
    assert metrics_path.exists()


def test_invalid_run_name_logs_warning_but_does_not_raise(tmp_path, caplog):
    config = WandbConfig(
        run_name="not-conventional", mode="disabled", local_runs_dir=str(tmp_path)
    )
    with caplog.at_level("WARNING"):
        logger = WandbLogger(config)
    logger.finish()
    assert any("does not match" in record.message for record in caplog.records)
