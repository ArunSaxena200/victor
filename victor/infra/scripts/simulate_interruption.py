"""Local, real-process demonstration of resume-from-failure.

Hard-kills a tiny training worker mid-run (a real OS process getting a
real `os._exit`, not a mocked interruption), restarts the exact same
command with no special "resume" flag, and checks the resumed run reaches
the same final state as an uninterrupted reference run. This is meant to
mirror a real cluster preemption or node failure as closely as is
possible on a single local machine with no GPUs.

This is intentionally separate from victor/infra/tests/test_checkpoint_manager.py,
which covers the same save/load/resume logic with fast in-process
(pytest) tests. Run this one manually or via
victor/infra/tests/test_simulate_interruption_integration.py (which just
shells out to this script and checks it exits 0):

    python victor/infra/scripts/simulate_interruption.py

CPU only, tiny dummy model, no GPUs/cloud/real data involved.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_WORKER = Path(__file__).resolve().with_name("_tiny_train_worker.py")
_TOTAL_STEPS = 40
_SAVE_EVERY = 5
_CRASH_AT_STEP = 23


def _run_worker(
    checkpoint_dir: Path, result_file: Path, crash_at_step: int | None
) -> int:
    cmd = [
        sys.executable,
        str(_WORKER),
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--total-steps",
        str(_TOTAL_STEPS),
        "--save-every",
        str(_SAVE_EVERY),
        "--result-file",
        str(result_file),
    ]
    if crash_at_step is not None:
        cmd += ["--crash-at-step", str(crash_at_step)]
    completed = subprocess.run(cmd, check=False)
    return completed.returncode


def main() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="victor_infra_resume_demo_"))
    try:
        # 1. Reference run: uninterrupted, for comparison.
        reference_ckpt_dir = tmp_dir / "reference_ckpts"
        reference_result = tmp_dir / "reference_result.json"
        rc = _run_worker(reference_ckpt_dir, reference_result, crash_at_step=None)
        if rc != 0:
            raise RuntimeError(f"reference run failed with exit code {rc}")
        reference = json.loads(reference_result.read_text())
        print(f"[demo] reference (uninterrupted) run result: {reference}")

        # 2. Interrupted run: worker gets hard-killed mid-training.
        resumed_ckpt_dir = tmp_dir / "resumed_ckpts"
        crash_result = tmp_dir / "crash_result.json"
        rc = _run_worker(resumed_ckpt_dir, crash_result, crash_at_step=_CRASH_AT_STEP)
        if rc == 0:
            raise RuntimeError(
                "expected the worker to crash (nonzero exit code), but it exited 0"
            )
        if crash_result.exists():
            raise RuntimeError(
                "worker should not have finished writing a result before crashing"
            )
        if not (resumed_ckpt_dir / "latest.json").exists():
            raise RuntimeError(
                "expected at least one checkpoint to exist before the crash"
            )
        print(
            f"[demo] worker crashed as expected at step {_CRASH_AT_STEP} "
            f"(exit code {rc}); a checkpoint from before the crash is on disk."
        )

        # 3. Resume run: identical command, no crash flag -- should pick up
        #    from the last checkpoint and finish normally.
        resumed_result = tmp_dir / "resumed_result.json"
        rc = _run_worker(resumed_ckpt_dir, resumed_result, crash_at_step=None)
        if rc != 0:
            raise RuntimeError(f"resumed run failed with exit code {rc}")
        resumed = json.loads(resumed_result.read_text())
        print(f"[demo] resumed run result: {resumed}")

        if resumed["final_step"] != reference["final_step"]:
            raise AssertionError(
                f"final_step mismatch: resumed={resumed['final_step']} "
                f"reference={reference['final_step']}"
            )
        if abs(resumed["final_loss"] - reference["final_loss"]) > 1e-6:
            raise AssertionError(
                f"final_loss mismatch: resumed={resumed['final_loss']} "
                f"reference={reference['final_loss']} -- resumed run should "
                "exactly match the uninterrupted reference run given "
                "deterministic training and correctly restored state."
            )
        print("[demo] PASS: resumed run matches the uninterrupted reference run.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
