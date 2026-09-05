"""Tokens/sec throughput tracking and estimated $/hour cost logging.

IMPORTANT — PLACEHOLDER PRICING:
`PLACEHOLDER_DOLLARS_PER_GPU_HOUR` below is NOT a real quoted price for any
cloud provider, GPU type, region, or purchasing tier (on-demand/reserved/
spot) as of any date. This module has no network access to real pricing
APIs. Before trusting any `$/hour` or `$/1M tokens` figure this module
reports:
  1. Look up the actual, currently-quoted on-demand (or committed-use, if
     that's what will really be paid) price for the specific GPU type and
     region that will be used.
  2. Pass that real number in as `CostConfig.dollars_per_gpu_hour` (e.g.
     via the `cost:` section of an infra YAML config) rather than relying
     on the default.
  3. Re-check it periodically — cloud GPU pricing changes over time and
     varies a lot between providers.

This module still computes tokens/sec correctly regardless of pricing
accuracy; only the dollar figures are placeholder-dependent.
"""

from __future__ import annotations

import dataclasses
import time
import warnings

# NOT a real quoted price. See module docstring.
PLACEHOLDER_DOLLARS_PER_GPU_HOUR = 2.00


@dataclasses.dataclass
class CostConfig:
    """Configurable cost-estimation inputs. `dollars_per_gpu_hour` MUST be
    overridden with a real, currently-quoted number before any cost figure
    produced from it is used for real budgeting, reporting, or decisions.
    """

    num_gpus: int = 1
    dollars_per_gpu_hour: float = PLACEHOLDER_DOLLARS_PER_GPU_HOUR
    gpu_type: str = "UNSPECIFIED-PLACEHOLDER"

    def __post_init__(self) -> None:
        if self.dollars_per_gpu_hour == PLACEHOLDER_DOLLARS_PER_GPU_HOUR:
            warnings.warn(
                "CostConfig.dollars_per_gpu_hour is using the placeholder "
                f"default (${PLACEHOLDER_DOLLARS_PER_GPU_HOUR:.2f}/GPU-hr), "
                "not a real quoted price. Replace it with a real number "
                "before trusting any cost estimate (see cost_throughput.py "
                "module docstring).",
                stacklevel=2,
            )


@dataclasses.dataclass
class ThroughputSample:
    step: int
    tokens_per_sec: float
    elapsed_sec: float
    tokens_in_window: int


class ThroughputCostTracker:
    """Tracks tokens/sec over a rolling window (reset each time `sample()`
    is called) and derives an estimated $/hour and $/1M-tokens figure from
    a configurable GPU-hour rate.

    Usage:
        tracker = ThroughputCostTracker(CostConfig(
            num_gpus=8, gpu_type="A100-80GB", dollars_per_gpu_hour=REAL_RATE,
        ))
        for step, batch in enumerate(loader):
            ...  # train step
            tracker.add_tokens(batch_token_count)
            if step % log_every == 0:
                metrics = tracker.log_dict(step)
                wandb_logger.log(metrics, step=step)
    """

    def __init__(self, cost_config: CostConfig) -> None:
        self.cost_config = cost_config
        self._window_tokens = 0
        self._window_start = time.monotonic()
        self._last_sample: ThroughputSample | None = None

    def start_window(self) -> None:
        self._window_tokens = 0
        self._window_start = time.monotonic()

    def add_tokens(self, n_tokens: int) -> None:
        self._window_tokens += n_tokens

    def sample(self, step: int, now: float | None = None) -> ThroughputSample:
        """Computes tokens/sec since the last `sample()` (or since
        construction / `start_window()`), then resets the window.
        """
        now = now if now is not None else time.monotonic()
        elapsed = max(now - self._window_start, 1e-9)
        tokens_per_sec = self._window_tokens / elapsed
        sample = ThroughputSample(
            step=step,
            tokens_per_sec=tokens_per_sec,
            elapsed_sec=elapsed,
            tokens_in_window=self._window_tokens,
        )
        self._last_sample = sample
        self.start_window()
        return sample

    def cost_per_hour_usd(self) -> float:
        return self.cost_config.num_gpus * self.cost_config.dollars_per_gpu_hour

    def cost_per_million_tokens_usd(self, tokens_per_sec: float | None = None) -> float:
        tps = (
            tokens_per_sec
            if tokens_per_sec is not None
            else (self._last_sample.tokens_per_sec if self._last_sample else 0.0)
        )
        if tps <= 0:
            return float("inf")
        seconds_per_million_tokens = 1_000_000 / tps
        cost_per_sec = self.cost_per_hour_usd() / 3600.0
        return cost_per_sec * seconds_per_million_tokens

    def log_dict(
        self, step: int, now: float | None = None
    ) -> dict[str, float | int | str]:
        """Returns a flat dict of standard metric names, suitable for
        passing straight to `WandbLogger.log(...)`:

            tokens_per_sec, gpu_hours_rate_usd,
            estimated_cost_per_million_tokens_usd, num_gpus, gpu_type

        These names are proposed as the shared convention for
        throughput/cost metrics across the project (see
        victor/infra/README.md); if adopted, they should also be recorded
        in victor/docs/CONVENTIONS.md's metric-naming section.
        """
        sample = self.sample(step, now=now)
        return {
            "step": step,
            "tokens_per_sec": sample.tokens_per_sec,
            "gpu_hours_rate_usd": self.cost_per_hour_usd(),
            "estimated_cost_per_million_tokens_usd": self.cost_per_million_tokens_usd(
                sample.tokens_per_sec
            ),
            "num_gpus": self.cost_config.num_gpus,
            "gpu_type": self.cost_config.gpu_type,
        }
