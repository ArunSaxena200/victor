"""Reusable checkpoint save/load and resume-from-failure utilities.

Framework: PyTorch (per victor/docs/CONVENTIONS.md). Works with any object
exposing the standard `state_dict()` / `load_state_dict()` pair — i.e. any
`torch.nn.Module`, `torch.optim.Optimizer`, or
`torch.optim.lr_scheduler.LRScheduler`.

This module is intentionally NOT distributed-aware: it saves/loads whatever
state dict you hand it. For FSDP, gather a full (or sharded, per
`StateDictType`) state dict using FSDP's own APIs before calling `save`,
and load it back the same way after `load_latest`/`load`. For DeepSpeed,
prefer its built-in `save_checkpoint`/`load_checkpoint` (which already
handle ZeRO-partitioned optimizer state) and use this module only for the
non-DeepSpeed-managed extras (e.g. RNG state, custom `extra_state`). See
victor/infra/README.md for the exact call sequence expected in each case.

Tested locally (see victor/infra/tests/test_checkpoint_manager.py and
victor/infra/scripts/simulate_interruption.py) with a tiny dummy model on
CPU only — no multi-GPU or distributed behavior has been exercised.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import random
import signal
import tempfile
import time
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch

if TYPE_CHECKING:
    from typing import Self

logger = logging.getLogger(__name__)

_CKPT_FILENAME_TEMPLATE = "ckpt_step{step:012d}.pt"
_CKPT_GLOB = "ckpt_step*.pt"
_LATEST_POINTER_FILENAME = "latest.json"


@runtime_checkable
class Stateful(Protocol):
    """Structural type for anything `CheckpointManager` can save/load:
    `torch.nn.Module`, `torch.optim.Optimizer`, and LR schedulers all
    satisfy this without any explicit subclassing.
    """

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state_dict: dict[str, Any]) -> None: ...


@dataclasses.dataclass
class CheckpointRecord:
    """Metadata about the most recently saved checkpoint, written to
    `latest.json` alongside the checkpoint files so a resuming process can
    find the right file without re-globbing/sorting (glob-based discovery
    in `find_latest_checkpoint` is still available as a fallback).
    """

    step: int
    path: str
    saved_at_unix: float
    metrics: dict[str, float] = dataclasses.field(default_factory=dict)


class CheckpointManager:
    """Saves/loads model + optimizer + scheduler + RNG state to/from disk,
    and locates the most recent checkpoint so a training loop can resume
    after a crash, preemption, or manual restart.

    Example:
        ckpt_mgr = CheckpointManager("runs/my_run/checkpoints", keep_last_n=3)

        start_step = 0
        resumed = ckpt_mgr.load_latest(model, optimizer, scheduler)
        if resumed is not None:
            start_step = resumed["step"] + 1

        for step in range(start_step, total_steps):
            ...  # train
            if step % save_every == 0:
                ckpt_mgr.save(step, model, optimizer, scheduler,
                              metrics={"loss": loss.item()})
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        keep_last_n: int | None = 3,
        save_optimizer: bool = True,
        save_rng: bool = True,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_n = keep_last_n
        self.save_optimizer = save_optimizer
        self.save_rng = save_rng

    # -- saving ---------------------------------------------------------

    def save(
        self,
        step: int,
        model: Stateful,
        optimizer: Stateful | None = None,
        scheduler: Stateful | None = None,
        metrics: dict[str, float] | None = None,
        extra_state: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically writes a checkpoint for `step` and prunes old ones
        per `keep_last_n`. Atomicity is via write-to-tempfile-then-
        `os.replace` in the same directory, so a crash mid-write never
        leaves a corrupt file at the final path.
        """
        payload: dict[str, Any] = {
            "step": step,
            "model": model.state_dict(),
            "metrics": dict(metrics or {}),
            "extra_state": dict(extra_state or {}),
            "saved_at_unix": time.time(),
        }
        if self.save_optimizer and optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        if scheduler is not None:
            payload["scheduler"] = scheduler.state_dict()
        if self.save_rng:
            payload["rng_state"] = self._capture_rng_state()

        final_path = self.checkpoint_dir / _CKPT_FILENAME_TEMPLATE.format(step=step)
        # Suffix matters here, not just cosmetically: torch's zip-based
        # serializer (PyTorchFileWriter) rejects extensionless filenames
        # on Windows with "invalid file name", so the temp file needs a
        # `.pt` suffix even though it's renamed away immediately after.
        fd, tmp_name = tempfile.mkstemp(
            dir=self.checkpoint_dir, prefix=".tmp_ckpt_", suffix=".pt"
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, final_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        self._write_latest_pointer(step, final_path, metrics or {})
        self._prune_old_checkpoints()
        logger.info("Saved checkpoint at step %d -> %s", step, final_path)
        return final_path

    # -- loading ----------------------------------------------------------

    def load(
        self,
        path: str | Path,
        model: Stateful,
        optimizer: Stateful | None = None,
        scheduler: Stateful | None = None,
        map_location: str | torch.device = "cpu",
        restore_rng: bool = True,
    ) -> dict[str, Any]:
        """Loads a specific checkpoint file into `model`/`optimizer`/
        `scheduler` in place, and returns `{"step", "metrics",
        "extra_state"}` so the caller can resume its loop at the right
        step.
        """
        payload = torch.load(path, map_location=map_location, weights_only=False)
        model.load_state_dict(payload["model"])
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        if scheduler is not None and "scheduler" in payload:
            scheduler.load_state_dict(payload["scheduler"])
        if restore_rng and "rng_state" in payload:
            self._restore_rng_state(payload["rng_state"])
        logger.info("Loaded checkpoint from %s (step %d)", path, payload["step"])
        return {
            "step": payload["step"],
            "metrics": payload.get("metrics", {}),
            "extra_state": payload.get("extra_state", {}),
        }

    def load_latest(
        self,
        model: Stateful,
        optimizer: Stateful | None = None,
        scheduler: Stateful | None = None,
        map_location: str | torch.device = "cpu",
        restore_rng: bool = True,
    ) -> dict[str, Any] | None:
        """Like `load`, but auto-discovers the most recent checkpoint on
        disk. Returns `None` (and loads nothing) if no checkpoint exists
        yet, so this is safe to call unconditionally at the top of a
        training loop to implement resume-from-failure:

            resumed = ckpt_mgr.load_latest(model, optimizer)
            start_step = resumed["step"] + 1 if resumed else 0
        """
        latest = self.find_latest_checkpoint()
        if latest is None:
            return None
        return self.load(latest, model, optimizer, scheduler, map_location, restore_rng)

    # -- discovery / bookkeeping -----------------------------------------

    def find_latest_checkpoint(self) -> Path | None:
        checkpoints = self._list_checkpoints()
        return checkpoints[-1][1] if checkpoints else None

    def has_checkpoint(self) -> bool:
        return self.find_latest_checkpoint() is not None

    def _list_checkpoints(self) -> list[tuple[int, Path]]:
        found: list[tuple[int, Path]] = []
        for candidate in self.checkpoint_dir.glob(_CKPT_GLOB):
            try:
                step = int(candidate.stem.rsplit("step", 1)[-1])
            except ValueError:
                continue
            found.append((step, candidate))
        found.sort(key=lambda item: item[0])
        return found

    def _write_latest_pointer(
        self, step: int, path: Path, metrics: dict[str, float]
    ) -> None:
        record = CheckpointRecord(
            step=step, path=str(path), saved_at_unix=time.time(), metrics=dict(metrics)
        )
        pointer_path = self.checkpoint_dir / _LATEST_POINTER_FILENAME
        tmp_path = pointer_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(dataclasses.asdict(record), indent=2))
        os.replace(tmp_path, pointer_path)

    def _prune_old_checkpoints(self) -> None:
        if not self.keep_last_n or self.keep_last_n <= 0:
            return
        checkpoints = self._list_checkpoints()
        excess = checkpoints[: max(0, len(checkpoints) - self.keep_last_n)]
        for _, path in excess:
            try:
                path.unlink()
                logger.info("Pruned old checkpoint %s", path)
            except OSError:
                logger.warning(
                    "Could not remove old checkpoint %s", path, exc_info=True
                )

    # -- RNG state ---------------------------------------------------------

    @staticmethod
    def _capture_rng_state() -> dict[str, Any]:
        state: dict[str, Any] = {
            "python_random": random.getstate(),
            "torch_cpu": torch.get_rng_state(),
        }
        try:
            import numpy as np

            state["numpy"] = np.random.get_state()
        except ImportError:
            pass
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
        return state

    @staticmethod
    def _restore_rng_state(state: dict[str, Any]) -> None:
        if "python_random" in state:
            random.setstate(state["python_random"])
        if "torch_cpu" in state:
            torch.set_rng_state(state["torch_cpu"])
        if "numpy" in state:
            try:
                import numpy as np

                np.random.set_state(state["numpy"])
            except ImportError:
                pass
        if "torch_cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["torch_cuda"])


class GracefulInterruptHandler:
    """Context manager that traps SIGINT/SIGTERM and sets `.triggered =
    True` instead of killing the process immediately, so a training loop
    can finish its current step, save a checkpoint, and exit cleanly.

    This mirrors how most cloud providers give some warning before
    reclaiming a node (e.g. spot/preemptible instance termination
    notices), which is a friendlier interruption than the hard
    `os._exit()` kill simulated in
    victor/infra/scripts/simulate_interruption.py. Both paths are worth
    supporting: this one for a clean, minimal-rework shutdown; the
    checkpoint-based resume in `CheckpointManager` for when there is no
    warning at all.

    Usage:
        with GracefulInterruptHandler() as handler:
            for step in range(start_step, total_steps):
                ...  # train one step
                if handler.triggered:
                    ckpt_mgr.save(step, model, optimizer)
                    break

    Note: on Windows, SIGTERM delivery to a Python process is best-effort
    (there is no true POSIX signal delivery); SIGINT (Ctrl+C) is reliable
    on all platforms this project targets.
    """

    def __init__(
        self, signals: tuple[signal.Signals, ...] = (signal.SIGINT, signal.SIGTERM)
    ) -> None:
        self.signals = signals
        self.triggered = False
        self._original_handlers: dict[signal.Signals, Any] = {}

    def __enter__(self) -> Self:
        for sig in self.signals:
            try:
                self._original_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._handle)
            except (ValueError, OSError):
                # Some signals aren't available/settable on some platforms
                # (e.g. non-main thread, or SIGTERM quirks on Windows).
                logger.debug(
                    "Could not install handler for signal %s", sig, exc_info=True
                )
        return self

    def _handle(self, signum: int, frame: Any) -> None:
        logger.warning(
            "Received signal %s; will checkpoint and stop at the next safe point.",
            signum,
        )
        self.triggered = True

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        for sig, handler in self._original_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass
        return False
