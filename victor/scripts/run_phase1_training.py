"""Phase 1 training orchestrator: trains a Victor-Model MC model and a
matched baseline side by side on Victor-Data's tokenized sample, with
Victor-Infra checkpointing/logging/cost-tracking and periodic Victor-Eval
needle-in-haystack comparisons.

*** IN THIS SESSION THIS SCRIPT IS RUN AT TOY SCALE ONLY, TO VALIDATE THE
*** ORCHESTRATION IS CORRECT -- NOT AS A REAL PHASE 1 TRAINING RUN.
A real run (real token budget, real GPU, hours-to-days of wall time) needs
the project lead's explicit go-ahead per PROJECT.md's spend rule, and is
launched the same way: point --config at a real-scale YAML and run this
same script on a provisioned GPU pod. Nothing about the script itself
changes between the toy run and a real one.

Config format: an infra YAML per `victor.infra.config.schema.TrainingInfraConfig`
(`run`/`distributed`/`checkpoint`/`wandb`/`cost` sections -- see
victor/infra/README.md), PLUS two additional top-level sections this
script itself understands. `victor.infra.config.loader.load_infra_config`
already passes through any top-level key it doesn't recognize into
`.extra` verbatim (this is its documented design, see schema.py's module
docstring), so no changes to victor/infra were needed to support this:

    model:  <same shape as dataclasses.asdict(mc_model.ModelConfig) --
             i.e. exactly what victor.eval.model_interface.model_config_to_yaml
             produces. Both mc and baseline models are built from this one
             ModelConfig (build_mc_model/build_baseline_model each force
             use_mc regardless of what's set here).>
    train:  tokens_path, batch_size, seq_len_min, seq_len_max, total_steps,
            eval_interval, eval_seq_lengths, eval_n_samples, learning_rate,
            seed

See victor/scripts/configs/phase1_training_toy_example.yaml for a complete,
runnable example at toy scale, with comments on what to change for a real
Phase 1 run.

Usage:
    python victor/scripts/run_phase1_training.py --config victor/scripts/configs/phase1_training_toy_example.yaml

Resume: re-running the same command with the same config after an
interruption resumes both models from their latest checkpoints instead of
starting over (see `resume_if_available` below for the exact semantics).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mc_data.config import CurriculumConfig, CurriculumStage
from mc_data.dataset import (
    CurriculumTokenDataset,
    curriculum_collate_fn,
    load_token_shard,
)
from mc_model import ModelConfig, build_baseline_model, build_mc_model

from victor.eval.logging_utils import log_metrics, write_summary
from victor.eval.model_interface import (
    CheckpointSpec,
    load_checkpoint,
    model_config_to_yaml,
)
from victor.eval.results import ResultRecord, format_comparison_table
from victor.eval.tasks.needle_haystack import run_benchmark
from victor.infra.checkpoint.checkpoint_manager import (
    CheckpointManager,
    GracefulInterruptHandler,
    Stateful,
)
from victor.infra.config.loader import load_infra_config
from victor.infra.config.schema import TrainingInfraConfig
from victor.infra.telemetry.cost_throughput import ThroughputCostTracker
from victor.infra.telemetry.wandb_logger import WandbLogger


@dataclasses.dataclass
class TrainConfig:
    """The `train:` section of the config YAML -- flat scalars only, so a
    plain `dataclasses.asdict`/`TrainConfig(**d)` round trip is sufficient
    (unlike ModelConfig, this needs no enum reconstruction)."""

    tokens_path: str
    batch_size: int = 4
    seq_len_min: int = 32
    seq_len_max: int = 64
    total_steps: int = 40
    eval_interval: int = 20
    eval_seq_lengths: list[int] = dataclasses.field(default_factory=lambda: [16, 32])
    eval_n_samples: int = 8
    learning_rate: float = 1e-3
    seed: int = 0


def parse_model_config(cfg: TrainingInfraConfig) -> ModelConfig:
    """Reuses victor.eval.model_interface's ModelConfig<->YAML convention
    rather than inventing a second serialization for the same dataclass."""
    if "model" not in cfg.extra:
        raise ValueError(
            "Config is missing a top-level 'model:' section (a "
            "dataclasses.asdict(mc_model.ModelConfig)-shaped dict)."
        )
    from victor.eval.model_interface import model_config_from_yaml

    return model_config_from_yaml(yaml.safe_dump(cfg.extra["model"]))


def parse_train_config(cfg: TrainingInfraConfig) -> TrainConfig:
    if "train" not in cfg.extra:
        raise ValueError("Config is missing a top-level 'train:' section.")
    return TrainConfig(**cfg.extra["train"])


def resume_if_available(
    ckpt_mgr: CheckpointManager, model: Stateful, optimizer: Stateful
) -> int:
    """Loads the latest checkpoint into `model`/`optimizer` in place if one
    exists, and returns the step to resume training AT (i.e. one past the
    checkpointed step), or 0 if no checkpoint exists yet. Pure enough to
    unit-test with a tiny dummy model + a real CheckpointManager against a
    tmp dir (see tests/test_run_phase1_training.py).
    """
    resumed = ckpt_mgr.load_latest(model, optimizer)
    return resumed["step"] + 1 if resumed is not None else 0


def load_prior_eval_records(run_dir: Path) -> list[ResultRecord]:
    """Reloads ResultRecords already appended to run_dir/metrics.jsonl by a
    prior (possibly crashed) invocation of this script, so a resumed run's
    final summary/table covers eval history from every session, not just
    this process's lifetime. metrics.jsonl intentionally mixes per-step
    loss records (written every step by WandbLogger) with ResultRecord
    rows (written by us, below) -- loss records lack ResultRecord's
    required fields, so they're skipped rather than raising.
    """
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.exists():
        return []
    records = []
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if "task" not in d or "metric_name" not in d:
                continue
            records.append(ResultRecord(**d))
    return records


def build_paired_dataloaders(
    train_cfg: TrainConfig,
) -> tuple[DataLoader, DataLoader]:
    """Two independently-instantiated loaders, seeded identically, so they
    yield bit-identical batches when stepped in lockstep -- this is how
    "same data order for both models" is achieved. CurriculumTokenDataset
    reseeds `np.random.default_rng(seed)` fresh in each `__iter__()` call
    and draws deterministically from it (see mc_data/dataset.py), so two
    separate instances with the same seed/curriculum/epoch_length produce
    the same sample sequence without any shared state between them --
    confirmed correct by the assertion in the training loop below, not
    just assumed.
    """
    tokens_path = Path(train_cfg.tokens_path)
    if not tokens_path.is_absolute():
        tokens_path = _REPO_ROOT / tokens_path
    if not tokens_path.exists():
        raise FileNotFoundError(
            f"{tokens_path} not found -- run victor/data/scripts/build_sample.py "
            "first (see victor/data/README.md)."
        )
    tokens = load_token_shard(tokens_path)
    curriculum = CurriculumConfig(
        stages=[
            CurriculumStage(
                "single_stage",
                min_len=train_cfg.seq_len_min,
                max_len=train_cfg.seq_len_max,
                samples=None,
            )
        ]
    )
    epoch_length = train_cfg.total_steps * train_cfg.batch_size
    loaders = []
    for _ in range(2):
        dataset = CurriculumTokenDataset(
            tokens, curriculum, seed=train_cfg.seed, epoch_length=epoch_length
        )
        loaders.append(
            DataLoader(
                dataset,
                batch_size=train_cfg.batch_size,
                collate_fn=curriculum_collate_fn,
                num_workers=0,
            )
        )
    return loaders[0], loaders[1]


def run_eval(
    mc_model_instance: torch.nn.Module,
    baseline_model_instance: torch.nn.Module,
    train_cfg: TrainConfig,
    vocab_size: int,
    step: int,
) -> list[ResultRecord]:
    """Runs needle-in-haystack against both live in-memory models and
    tags each resulting record with the training step it was measured at
    (via `extra`, since `ResultRecord`/`run_benchmark` are deliberately
    generic and don't know about "training step" -- this script owns that
    context, not victor/eval)."""
    records: list[ResultRecord] = []
    for model_instance, name, arch in (
        (mc_model_instance, "mc", "mc"),
        (baseline_model_instance, "baseline", "baseline_rnn"),
    ):
        was_training = model_instance.training
        model_instance.eval()
        batch_records = run_benchmark(
            model_instance,
            name,
            arch,
            train_cfg.eval_seq_lengths,
            n_samples=train_cfg.eval_n_samples,
            vocab_size=vocab_size,
            seed=train_cfg.seed,
        )
        if was_training:
            model_instance.train()
        for r in batch_records:
            r.extra["training_step"] = step
        records.extend(batch_records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--device", default=None, help="Force a device. Default: auto-detect CUDA."
    )
    args = parser.parse_args()

    cfg = load_infra_config(args.config)  # raises RequiresHumanApprovalError if unsafe
    # WandbLogger resolves cfg.wandb.local_runs_dir relative to the CURRENT
    # WORKING DIRECTORY, while everything else in this script resolves run
    # paths relative to the repo root -- left as a relative path, this
    # silently splits training-loss metrics (written by WandbLogger) from
    # eval-comparison metrics (written by log_metrics() below) into two
    # different directories depending on where the script happens to be
    # launched from (e.g. `cd victor && python scripts/...` vs
    # `python victor/scripts/...` from the repo root). Make it absolute
    # once, up front, so every consumer agrees regardless of cwd.
    if not Path(cfg.wandb.local_runs_dir).is_absolute():
        cfg.wandb.local_runs_dir = str(_REPO_ROOT / cfg.wandb.local_runs_dir)
    model_config = parse_model_config(cfg)
    train_cfg = parse_train_config(cfg)
    baseline_config = dataclasses.replace(model_config, use_mc=False)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    torch.manual_seed(train_cfg.seed)

    run_dir = _REPO_ROOT / cfg.wandb.local_runs_dir / cfg.wandb.run_name
    ckpt_root = run_dir / "checkpoints"
    ckpt_mgr_mc = CheckpointManager(
        ckpt_root / "mc",
        keep_last_n=cfg.checkpoint.keep_last_n,
        save_optimizer=cfg.checkpoint.save_optimizer_state,
    )
    ckpt_mgr_baseline = CheckpointManager(
        ckpt_root / "baseline",
        keep_last_n=cfg.checkpoint.keep_last_n,
        save_optimizer=cfg.checkpoint.save_optimizer_state,
    )

    print("Building MC model and matched baseline...")
    mc_model_instance = build_mc_model(model_config).to(device)
    baseline_model_instance = build_baseline_model(model_config).to(device)
    n_params_mc = sum(p.numel() for p in mc_model_instance.parameters())
    n_params_baseline = sum(p.numel() for p in baseline_model_instance.parameters())
    print(f"  mc params: {n_params_mc:,}  baseline params: {n_params_baseline:,}")

    opt_mc = torch.optim.AdamW(
        mc_model_instance.parameters(), lr=train_cfg.learning_rate
    )
    opt_baseline = torch.optim.AdamW(
        baseline_model_instance.parameters(), lr=train_cfg.learning_rate
    )

    # Resume: each model resumes independently from its own latest
    # checkpoint. Both are always saved together at the same step in the
    # loop below, so in practice they stay in lockstep; if a crash landed
    # exactly between the two save() calls, taking min() below means the
    # slightly-ahead model harmlessly re-trains a few already-seen steps
    # rather than the loop ever running a model at a step its optimizer
    # state doesn't match. Simpler than a two-phase-commit save and
    # sufficient at this validation scale.
    start_step_mc = resume_if_available(ckpt_mgr_mc, mc_model_instance, opt_mc)
    start_step_baseline = resume_if_available(
        ckpt_mgr_baseline, baseline_model_instance, opt_baseline
    )
    start_step = min(start_step_mc, start_step_baseline)
    if start_step > 0:
        print(f"Resuming from step {start_step}.")

    loader_mc, loader_baseline = build_paired_dataloaders(train_cfg)
    it_mc, it_baseline = iter(loader_mc), iter(loader_baseline)
    # Deterministic-seed replay: CurriculumTokenDataset regenerates the same
    # sample sequence from scratch every time __iter__() is called (fresh
    # seeded RNG), so resuming means re-drawing (and discarding) the
    # batches already trained on in prior steps, then continuing with the
    # same never-before-seen batches a fresh run would have reached at
    # that point. This is correct and simple; for very long resumes it
    # costs `start_step` cheap re-samples (no I/O beyond memmap reads), not
    # `start_step` bytes of real work.
    for _ in range(start_step):
        next(it_mc)
        next(it_baseline)

    run_config_dict = {
        "run": dataclasses.asdict(cfg.run),
        # model_config contains enum members (BackboneType/AggregationType)
        # that yaml.safe_dump can't represent directly -- reuse the
        # enum-normalizing round trip model_interface.py already
        # established, rather than dataclasses.asdict's raw output.
        "model": yaml.safe_load(model_config_to_yaml(model_config)),
        "train": dataclasses.asdict(train_cfg),
    }
    logger = WandbLogger(cfg.wandb, run_config=run_config_dict)
    cost_tracker = ThroughputCostTracker(cfg.cost)

    all_eval_records: list[ResultRecord] = load_prior_eval_records(run_dir)
    final_loss_mc = float("nan")
    final_loss_baseline = float("nan")

    with GracefulInterruptHandler() as interrupt_handler:
        for step in range(start_step, train_cfg.total_steps):
            batch_mc = next(it_mc)
            batch_baseline = next(it_baseline)
            assert torch.equal(batch_mc["input_ids"], batch_baseline["input_ids"]), (
                "Paired dataloaders diverged -- both models must see identical "
                "batches for a fair comparison. See build_paired_dataloaders."
            )

            input_ids = batch_mc["input_ids"].to(device)
            labels = batch_mc["labels"].to(device)

            logits_mc = mc_model_instance(input_ids)
            loss_mc = torch.nn.functional.cross_entropy(
                logits_mc.reshape(-1, model_config.vocab_size),
                labels.reshape(-1),
                ignore_index=-100,
            )
            opt_mc.zero_grad()
            loss_mc.backward()
            opt_mc.step()
            final_loss_mc = loss_mc.item()

            logits_baseline = baseline_model_instance(input_ids)
            loss_baseline = torch.nn.functional.cross_entropy(
                logits_baseline.reshape(-1, model_config.vocab_size),
                labels.reshape(-1),
                ignore_index=-100,
            )
            opt_baseline.zero_grad()
            loss_baseline.backward()
            opt_baseline.step()
            final_loss_baseline = loss_baseline.item()

            for ds in (loader_mc.dataset, loader_baseline.dataset):
                ds.notify_samples_seen(input_ids.shape[0])

            n_tokens_this_step = 2 * input_ids.shape[0] * input_ids.shape[1]
            cost_tracker.add_tokens(n_tokens_this_step)
            log_payload = {
                "loss_mc": final_loss_mc,
                "loss_baseline": final_loss_baseline,
                **cost_tracker.log_dict(step),
            }
            logger.log(log_payload, step=step)
            print(
                f"  step {step:4d}  loss_mc {final_loss_mc:.4f}  "
                f"loss_baseline {final_loss_baseline:.4f}"
            )

            is_last_step = step == train_cfg.total_steps - 1
            if (step + 1) % train_cfg.eval_interval == 0 or is_last_step:
                new_eval_records = run_eval(
                    mc_model_instance,
                    baseline_model_instance,
                    train_cfg,
                    model_config.vocab_size,
                    step + 1,
                )
                all_eval_records.extend(new_eval_records)
                # Persist immediately -- do not wait for the run to finish
                # all total_steps, since a crash (not just a graceful
                # SIGINT/SIGTERM) skips the log_metrics()/write_summary()
                # calls at the bottom of main() entirely, which would
                # otherwise silently drop every eval result gathered by
                # this process.
                log_metrics(run_dir, new_eval_records)

            should_checkpoint = (
                (step + 1) % cfg.checkpoint.save_every_n_steps == 0
                or is_last_step
                or interrupt_handler.triggered
            )
            if should_checkpoint:
                mc_ckpt_path = ckpt_mgr_mc.save(
                    step,
                    mc_model_instance,
                    opt_mc,
                    metrics={"loss": final_loss_mc},
                    extra_state={
                        "model_config_yaml": model_config_to_yaml(model_config)
                    },
                )
                baseline_ckpt_path = ckpt_mgr_baseline.save(
                    step,
                    baseline_model_instance,
                    opt_baseline,
                    metrics={"loss": final_loss_baseline},
                    extra_state={
                        "model_config_yaml": model_config_to_yaml(baseline_config)
                    },
                )
                print(f"  checkpointed at step {step} -> {mc_ckpt_path.parent}")

            if interrupt_handler.triggered:
                print("Interrupt received; checkpointed and stopping.")
                break

    logger.finish()

    # Correctness check, same spirit as integration_smoke_test.py: prove the
    # saved checkpoint is actually standalone-usable, not just "didn't
    # crash" -- reload it and confirm it reproduces the in-memory model's
    # eval score exactly, for BOTH models.
    print(
        "Verifying final checkpoints round-trip losslessly through load_checkpoint..."
    )
    reloaded_mc = load_checkpoint(
        CheckpointSpec(
            path=str(mc_ckpt_path),
            model_name="mc",
            params=cfg.run.param_count,
            architecture="mc",
        )
    )
    reloaded_baseline = load_checkpoint(
        CheckpointSpec(
            path=str(baseline_ckpt_path),
            model_name="baseline",
            params=cfg.run.param_count,
            architecture="baseline_rnn",
        )
    )
    probe = torch.randint(0, model_config.vocab_size, (1, 20))
    with torch.no_grad():
        mc_model_instance.eval()
        baseline_model_instance.eval()
        assert torch.allclose(
            mc_model_instance(probe), reloaded_mc(probe)
        ), "Reloaded MC checkpoint diverged from the in-memory trained model."
        assert torch.allclose(
            baseline_model_instance(probe), reloaded_baseline(probe)
        ), "Reloaded baseline checkpoint diverged from the in-memory trained model."
    print("Both checkpoints verified lossless.")

    # Not calling log_metrics(run_dir, all_eval_records) here: each batch of
    # eval records was already appended to metrics.jsonl as it was computed
    # (see the loop above), and all_eval_records includes records reloaded
    # from prior sessions via load_prior_eval_records() -- writing the full
    # accumulated list again here would duplicate every already-persisted
    # record.
    table = format_comparison_table(all_eval_records)
    summary = (
        f"# {cfg.run.run_name}\n\n"
        f"Phase 1 training orchestrator run. Trained MC ({n_params_mc:,} params) "
        f"and a matched baseline ({n_params_baseline:,} params, same "
        "embed_dim/hidden_size/backbone, no MC layer) for "
        f"{train_cfg.total_steps} steps on identical batches drawn from "
        f"{train_cfg.tokens_path}. Final train loss: mc={final_loss_mc:.4f}, "
        f"baseline={final_loss_baseline:.4f}. Both final checkpoints were "
        "reloaded via victor.eval.model_interface.load_checkpoint and "
        "verified to reproduce the in-memory models' outputs exactly.\n\n"
        + table
        + "\n"
    )
    write_summary(run_dir, summary)
    print()
    print(table)
    print(f"\nRun written to: {run_dir}")


if __name__ == "__main__":
    main()
