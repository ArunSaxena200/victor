from __future__ import annotations

import warnings

import pytest

from victor.infra.telemetry.cost_throughput import (
    PLACEHOLDER_DOLLARS_PER_GPU_HOUR,
    CostConfig,
    ThroughputCostTracker,
)


def test_placeholder_rate_warns():
    with pytest.warns(UserWarning, match="placeholder"):
        CostConfig()


def test_real_rate_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        CostConfig(dollars_per_gpu_hour=3.14)  # should not raise


def test_tokens_per_sec_calculation():
    config = CostConfig(num_gpus=1, dollars_per_gpu_hour=1.0)
    tracker = ThroughputCostTracker(config)
    tracker.start_window()
    now = 1000.0
    tracker._window_start = now  # deterministic window start for the test
    tracker.add_tokens(2000)
    sample = tracker.sample(step=1, now=now + 2.0)  # 2000 tokens / 2s = 1000 tok/s
    assert sample.tokens_per_sec == pytest.approx(1000.0)
    assert sample.tokens_in_window == 2000


def test_cost_per_hour_usd():
    config = CostConfig(num_gpus=8, dollars_per_gpu_hour=2.5)
    tracker = ThroughputCostTracker(config)
    assert tracker.cost_per_hour_usd() == pytest.approx(20.0)


def test_cost_per_million_tokens_usd():
    config = CostConfig(num_gpus=1, dollars_per_gpu_hour=3600.0)  # $1/sec, easy math
    tracker = ThroughputCostTracker(config)
    # At 1000 tokens/sec and $1/sec, 1M tokens takes 1000s -> costs $1000.
    cost = tracker.cost_per_million_tokens_usd(tokens_per_sec=1000.0)
    assert cost == pytest.approx(1000.0)


def test_cost_per_million_tokens_usd_zero_throughput_is_infinite():
    tracker = ThroughputCostTracker(CostConfig(dollars_per_gpu_hour=1.0))
    assert tracker.cost_per_million_tokens_usd(tokens_per_sec=0.0) == float("inf")


def test_log_dict_contains_standard_metric_names():
    config = CostConfig(num_gpus=4, dollars_per_gpu_hour=1.5, gpu_type="A100-80GB")
    tracker = ThroughputCostTracker(config)
    tracker.add_tokens(1000)
    metrics = tracker.log_dict(step=5, now=tracker._window_start + 1.0)
    assert set(metrics) == {
        "step",
        "tokens_per_sec",
        "gpu_hours_rate_usd",
        "estimated_cost_per_million_tokens_usd",
        "num_gpus",
        "gpu_type",
    }
    assert metrics["step"] == 5
    assert metrics["num_gpus"] == 4
    assert metrics["gpu_type"] == "A100-80GB"
    assert metrics["gpu_hours_rate_usd"] == pytest.approx(6.0)


def test_default_placeholder_value_is_documented_constant():
    # Guards against silently changing the placeholder without updating
    # the module docstring / warning message that references it.
    assert CostConfig().dollars_per_gpu_hour == PLACEHOLDER_DOLLARS_PER_GPU_HOUR
