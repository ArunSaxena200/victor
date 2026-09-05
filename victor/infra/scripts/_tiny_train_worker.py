"""Standalone worker process used by simulate_interruption.py to
demonstrate resume-from-failure with a real (tiny) PyTorch model and a
real hard process kill -- not just an in-process unit test.

Not part of the public infra API; internal to the local demo.

Usage:
    python _tiny_train_worker.py --checkpoint-dir DIR --total-steps 40 \
        --save-every 5 --result-file result.json [--crash-at-step 23]

Trains a tiny 2-layer MLP on a small deterministic synthetic regression
task (fixed seed, CPU only). Per-step data is generated from a local
`torch.Generator` seeded from the step index, not the global RNG, so an
uninterrupted run and a crashed+resumed run see bit-identical batches --
which makes it possible to assert the resumed run reaches the exact same
final loss as an uninterrupted reference run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch import nn

# Make `victor.infra...` importable regardless of cwd: repo_root/victor/infra/scripts/this_file.py
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from victor.infra.checkpoint.checkpoint_manager import CheckpointManager

SEED = 1234
INPUT_DIM = 16
HIDDEN_DIM = 32
BATCH_SIZE = 8


def make_model_and_optimizer() -> tuple[nn.Module, torch.optim.Optimizer]:
    torch.manual_seed(SEED)
    model = nn.Sequential(
        nn.Linear(INPUT_DIM, HIDDEN_DIM),
        nn.ReLU(),
        nn.Linear(HIDDEN_DIM, 1),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    return model, optimizer


def make_synthetic_batch(step: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(SEED * 100_003 + step)
    x = torch.randn(BATCH_SIZE, INPUT_DIM, generator=generator)
    y = x.sum(dim=1, keepdim=True) * 0.1
    return x, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--total-steps", type=int, required=True)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--crash-at-step", type=int, default=None)
    parser.add_argument("--result-file", required=True)
    args = parser.parse_args()

    model, optimizer = make_model_and_optimizer()
    checkpoint_manager = CheckpointManager(args.checkpoint_dir, keep_last_n=3)
    loss_fn = nn.MSELoss()

    start_step = 0
    resumed = checkpoint_manager.load_latest(model, optimizer)
    if resumed is not None:
        start_step = resumed["step"] + 1
        print(
            f"[worker] resumed from checkpoint at step {resumed['step']}",
            file=sys.stderr,
        )
    else:
        print("[worker] no checkpoint found, starting fresh", file=sys.stderr)

    last_loss: float | None = None
    for step in range(start_step, args.total_steps):
        if args.crash_at_step is not None and step == args.crash_at_step:
            print(
                f"[worker] simulating a hard crash at step {step} (no cleanup)",
                file=sys.stderr,
            )
            sys.stderr.flush()
            os._exit(137)  # hard kill: bypasses normal interpreter shutdown, proving
            # recovery depends only on the last checkpoint actually written to disk.

        x, y = make_synthetic_batch(step)
        optimizer.zero_grad()
        prediction = model(x)
        loss = loss_fn(prediction, y)
        loss.backward()
        optimizer.step()
        last_loss = loss.item()

        is_last_step = step == args.total_steps - 1
        if (step + 1) % args.save_every == 0 or is_last_step:
            checkpoint_manager.save(step, model, optimizer, metrics={"loss": last_loss})

    Path(args.result_file).write_text(
        json.dumps({"final_step": args.total_steps - 1, "final_loss": last_loss})
    )
    print(f"[worker] finished, final_loss={last_loss}", file=sys.stderr)


if __name__ == "__main__":
    main()
