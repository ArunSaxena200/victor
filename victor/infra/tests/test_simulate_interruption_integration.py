"""Runs the real subprocess-kill resume-from-failure demo
(victor/infra/scripts/simulate_interruption.py) end to end and checks it
reports success. Slower than the other unit tests (spawns 3 subprocesses)
but exercises an actual hard-killed OS process, which
test_checkpoint_manager.py's in-process tests cannot.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "simulate_interruption.py"


def test_simulate_interruption_demo_passes():
    result = subprocess.run(
        [sys.executable, str(_SCRIPT)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "PASS: resumed run matches" in result.stdout
