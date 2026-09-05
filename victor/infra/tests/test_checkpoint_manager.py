"""Local tests for victor.infra.checkpoint.checkpoint_manager, using a
tiny dummy PyTorch model (CPU only) -- no real distributed hardware.

For a slower, end-to-end demonstration that hard-kills a real OS process
and resumes it, see test_simulate_interruption_integration.py (which
shells out to scripts/simulate_interruption.py).
"""

from __future__ import annotations

import random

import torch
from torch import nn

from victor.infra.checkpoint.checkpoint_manager import CheckpointManager


def _make_model_and_optimizer(seed: int = 0) -> tuple[nn.Module, torch.optim.Optimizer]:
    torch.manual_seed(seed)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    return model, optimizer


def _train_one_step(
    model: nn.Module, optimizer: torch.optim.Optimizer, seed: int
) -> float:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(4, 4, generator=generator)
    y = torch.randn(4, 2, generator=generator)
    optimizer.zero_grad()
    loss = nn.functional.mse_loss(model(x), y)
    loss.backward()
    optimizer.step()
    return loss.item()


def test_save_and_load_roundtrip(tmp_path):
    model, optimizer = _make_model_and_optimizer()
    for step in range(3):
        _train_one_step(model, optimizer, seed=step)

    manager = CheckpointManager(tmp_path / "ckpts", keep_last_n=3)
    manager.save(step=2, model=model, optimizer=optimizer, metrics={"loss": 0.5})

    saved_weight = (
        model[0].weight.clone()
        if isinstance(model, nn.Sequential)
        else model.weight.clone()
    )
    saved_momentum = optimizer.state_dict()["state"][0]["momentum_buffer"].clone()

    # Fresh model/optimizer, as if a new process started from scratch.
    new_model, new_optimizer = _make_model_and_optimizer(seed=999)
    assert not torch.equal(new_model.weight, saved_weight)

    resumed = manager.load_latest(new_model, new_optimizer)

    assert resumed is not None
    assert resumed["step"] == 2
    assert resumed["metrics"] == {"loss": 0.5}
    assert torch.equal(new_model.weight, saved_weight)
    assert torch.equal(
        new_optimizer.state_dict()["state"][0]["momentum_buffer"], saved_momentum
    )


def test_load_latest_returns_none_when_no_checkpoint(tmp_path):
    manager = CheckpointManager(tmp_path / "ckpts")
    model, optimizer = _make_model_and_optimizer()
    assert manager.find_latest_checkpoint() is None
    assert manager.load_latest(model, optimizer) is None
    assert not manager.has_checkpoint()


def test_keep_last_n_prunes_old_checkpoints(tmp_path):
    manager = CheckpointManager(tmp_path / "ckpts", keep_last_n=2)
    model, optimizer = _make_model_and_optimizer()
    for step in range(5):
        manager.save(step=step, model=model, optimizer=optimizer)

    remaining = sorted(p.name for p in (tmp_path / "ckpts").glob("ckpt_step*.pt"))
    assert len(remaining) == 2
    assert manager.find_latest_checkpoint().name == "ckpt_step000000000004.pt"


def test_latest_pointer_json_matches_most_recent_save(tmp_path):
    manager = CheckpointManager(tmp_path / "ckpts")
    model, optimizer = _make_model_and_optimizer()
    manager.save(step=0, model=model, optimizer=optimizer, metrics={"loss": 1.0})
    manager.save(step=1, model=model, optimizer=optimizer, metrics={"loss": 0.8})

    import json

    pointer = json.loads((tmp_path / "ckpts" / "latest.json").read_text())
    assert pointer["step"] == 1
    assert pointer["metrics"] == {"loss": 0.8}


def test_rng_state_save_restore_reproducibility(tmp_path):
    manager = CheckpointManager(tmp_path / "ckpts")
    model, optimizer = _make_model_and_optimizer()

    torch.manual_seed(42)
    random.seed(42)
    manager.save(step=0, model=model, optimizer=optimizer)

    # Advance both RNGs past the saved state.
    _ = torch.rand(10)
    _ = [random.random() for _ in range(10)]

    manager.load_latest(model, optimizer)

    # After restoring, the next draws should match what they'd have been
    # immediately after the original save (before the "advance" above).
    torch.manual_seed(42)
    random.seed(42)
    expected_torch = torch.rand(10)
    expected_random = [random.random() for _ in range(10)]

    # Re-load again (state was consumed above and shouldn't be identical
    # unless re-restored) to get a fair comparison against expected values.
    manager.load_latest(model, optimizer)
    actual_torch = torch.rand(10)
    actual_random = [random.random() for _ in range(10)]

    assert torch.equal(actual_torch, expected_torch)
    assert actual_random == expected_random


def test_resume_after_simulated_in_process_crash(tmp_path):
    """Simulates a crash by simply abandoning the loop partway through and
    constructing brand-new model/optimizer/manager objects (as a fresh
    process would have), then checks the resumed run reaches the same
    final loss as an uninterrupted reference run. This is the fast,
    in-process counterpart to the real subprocess-kill demo in
    scripts/simulate_interruption.py.
    """
    total_steps = 10
    save_every = 3

    # Uninterrupted reference run.
    ref_model, ref_optimizer = _make_model_and_optimizer(seed=7)
    ref_losses = [
        _train_one_step(ref_model, ref_optimizer, seed=step)
        for step in range(total_steps)
    ]

    # Interrupted run: "crash" partway through, before ever getting a
    # chance to make it to the end.
    manager = CheckpointManager(tmp_path / "ckpts", keep_last_n=3)
    model, optimizer = _make_model_and_optimizer(seed=7)
    crash_at_step = 6
    for step in range(crash_at_step):
        loss = _train_one_step(model, optimizer, seed=step)
        if (step + 1) % save_every == 0:
            manager.save(
                step=step, model=model, optimizer=optimizer, metrics={"loss": loss}
            )
    # (simulated crash here: process just stops, no final checkpoint at step 5)

    # "Restart": brand-new objects, as a fresh process would create.
    new_model, new_optimizer = _make_model_and_optimizer(seed=7)
    resumed = manager.load_latest(new_model, new_optimizer)
    assert resumed is not None
    start_step = resumed["step"] + 1
    assert (
        start_step == 6
    )  # last checkpoint saved was at step 5 (0-indexed, save_every=3 -> steps 2, 5)

    last_loss = None
    for step in range(start_step, total_steps):
        last_loss = _train_one_step(new_model, new_optimizer, seed=step)

    assert last_loss == ref_losses[-1]
    assert torch.equal(new_model.weight, ref_model.weight)
