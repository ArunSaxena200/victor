# Victor-Infra

Owns `victor/infra`: distributed-training config templates, checkpoint/
resume-from-failure utilities, a W&B logging wrapper, and cost/throughput
logging. Per the Victor-Infra brief, this directory does **not** provision
or launch any cloud compute — everything here is config templates + local
utility code + local tests against tiny dummy models on CPU.

## Layout

```
victor/infra/
  config/                 shared dataclass config schema + YAML loader
    schema.py             RunConfig, DistributedConfig, CheckpointConfig, TrainingInfraConfig
    loader.py             load_infra_config(path) -> TrainingInfraConfig; enforces the >1 node/8 GPU approval gate
  configs/                YAML/JSON config templates (see configs/README.md)
    fsdp/phase1_single_node.yaml                                default Phase 1 example (<=1 node, <=8 GPUs)
    fsdp/phase2_multi_node_EXAMPLE_REQUIRES_APPROVAL.yaml       flagged example, blocked by default
    deepspeed/phase1_zero2_single_node.json + .launch.yaml     DeepSpeed alternative
  checkpoint/
    checkpoint_manager.py  CheckpointManager (save/load/resume) + GracefulInterruptHandler
  telemetry/
    wandb_logger.py         WandbLogger wrapper + run-name validation
    cost_throughput.py       ThroughputCostTracker (tokens/sec, $/hour, $/1M tokens)
  scripts/
    simulate_interruption.py    real subprocess hard-kill + resume demo
    _tiny_train_worker.py       internal worker used by the demo above
  tests/                   pytest suite (see "Running the tests" below)
```

(Named `telemetry/`, not `logging/`, deliberately — a package literally
named `logging` shadows the stdlib `logging` module for anything run with
`cwd` as this directory, which broke `pytest` itself during local testing.)

## Config format

Per CONVENTIONS.md, config is a single structured format (YAML, backed by
dataclasses) reused across subdirectories. This directory defines the
*infra* slice of that schema — `run:`, `distributed:`, `checkpoint:`,
`wandb:`, `cost:` — in `config/schema.py`, loaded via
`config.loader.load_infra_config(path)`. Any other top-level YAML keys
(e.g. a `model:` section with Victor-Model's architecture hyperparameters,
or a `train:` section with batch size/LR) are preserved verbatim on
`TrainingInfraConfig.extra` rather than dropped, so other agents can add
their own sections to the same file without this loader needing to
understand them structurally.

**Open question for the human lead / Victor-Model**: this proposes YAML +
dataclasses as *the* shared config mechanism per CONVENTIONS.md's mandate
that Victor-Model/Victor-Infra settle this jointly. Victor-Model's
directory was empty at the time this was written, so there was no
existing convention to align with — please confirm this is acceptable or
say what Victor-Model needs instead before wiring real training code to
it.

## The >1 node / 8 GPU human-approval gate

`load_infra_config` raises `RequiresHumanApprovalError` if a config
implies more than 1 node or more than 8 GPUs total
(`distributed.num_nodes > 1 or distributed.gpus_per_node > 8`), unless
`distributed.human_approved_multi_node: true` is set in that config. This
is enforced in code, not just a comment, so a config like
`configs/fsdp/phase2_multi_node_EXAMPLE_REQUIRES_APPROVAL.yaml` cannot be
silently loaded and used — see that file's header for the full policy and
`configs/README.md` for the Phase 2 scaling discussion. Nothing in this
project has set that flag to `true`, and nothing here provisions or
launches the compute it describes even if it were set.

## Checkpointing & resume-from-failure

`victor.infra.checkpoint.CheckpointManager`:

```python
from victor.infra.checkpoint import CheckpointManager

ckpt_mgr = CheckpointManager("runs/<run_name>/checkpoints", keep_last_n=3)

start_step = 0
resumed = ckpt_mgr.load_latest(model, optimizer, scheduler)
if resumed is not None:
    start_step = resumed["step"] + 1

for step in range(start_step, total_steps):
    ...  # train
    if step % save_every_n_steps == 0:
        ckpt_mgr.save(step, model, optimizer, scheduler, metrics={"loss": loss.item()})
```

- Saves model/optimizer/scheduler `state_dict()`s plus Python/NumPy/torch
  (CPU and CUDA) RNG state, atomically (write-temp-file-then-`os.replace`
  in the same directory), and prunes to `keep_last_n` checkpoints.
- `load_latest` returns `None` (loading nothing) if no checkpoint exists
  yet, so it's safe to call unconditionally at the top of a training loop.
- `GracefulInterruptHandler` traps SIGINT/SIGTERM so a loop can finish its
  current step, checkpoint, and exit cleanly on a warned shutdown (e.g. a
  cloud provider's spot-preemption notice) — a complement to, not a
  replacement for, checkpoint-based resume after a *hard*, unwarned crash.
- **Not distributed-aware by itself.** For FSDP, gather a full or sharded
  state dict via FSDP's own APIs before calling `save`, and scatter it
  back the same way after `load_latest`. For DeepSpeed, prefer its
  built-in `save_checkpoint`/`load_checkpoint` for the ZeRO-partitioned
  optimizer state, and use `CheckpointManager` only for extras (RNG,
  custom `extra_state`) alongside it. Neither of these distributed paths
  has been exercised — see "What's not tested" below.

### What was actually tested, and how

- `tests/test_checkpoint_manager.py`: fast, in-process pytest tests with a
  tiny `nn.Linear` model on CPU — save/load roundtrip (weights + optimizer
  momentum buffers), checkpoint pruning, the `latest.json` pointer, RNG
  state save/restore, and a simulated "crash partway through, restart with
  fresh objects" scenario compared against an uninterrupted reference run.
- `scripts/simulate_interruption.py` (also run via
  `tests/test_simulate_interruption_integration.py`): a **real** local
  demonstration — spawns a tiny training worker as an actual OS
  subprocess, has it call `os._exit(137)` mid-training (a hard kill with
  no cleanup, closer to what a real node failure looks like than a Python
  exception), then relaunches the identical command with no special
  "resume" flag. Confirms the resumed run reaches the exact same final
  step and loss as an uninterrupted reference run. CPU only, no GPUs.

Run everything:

```bash
cd victor/infra
pip install -r requirements.txt
pytest tests/ -v
# or just the real-process demo on its own:
python scripts/simulate_interruption.py
```

(Verified locally in this session using a CPU-only PyTorch 2.14 build,
Python 3.10, on Windows — CONVENTIONS.md specifies Python 3.11+; this code
avoids anything 3.11-only, but re-verify on 3.11 in the real training
environment.)

## Weights & Biases logging

`victor.infra.telemetry.WandbLogger` wraps `wandb.init`/`log`/`finish` and
*always* mirrors metrics into `runs/<run_name>/metrics.jsonl` (plus a
`config.yaml` snapshot) per CONVENTIONS.md's run-folder layout — so
training code gets a working metrics record with or without real W&B
credentials, and other agents can read results without a W&B account.

```python
from victor.infra.telemetry import WandbConfig, WandbLogger

config = WandbConfig(
    project="victor-mc",
    entity="REAL_ENTITY_HERE",     # placeholder until set
    mode="online",                  # falls back to "offline" then "disabled" automatically if unavailable
    run_name="phase1_mc_125m_20260905_baseline-vs-mc",
    tags=["phase1", "fsdp"],
)
logger = WandbLogger(config, run_config={"lr": 3e-4, "seq_len": 2048})
logger.log({"loss": 1.23, "recall_accuracy": 0.42}, step=100)
logger.finish()
```

`validate_run_name` / `build_run_name` check/construct names against
CONVENTIONS.md's `{phase}_{model}_{params}_{yyyymmdd}_{short-desc}`
pattern.

**Before first real use**: this has not been tested against a real W&B
account (no network access, no API key, `wandb` isn't even installed in
this sandbox). To go live: `pip install wandb`, `wandb login` (or set
`WANDB_API_KEY`), set `WandbConfig.entity`/`project` to the real
team/project, and pass `mode="online"`. Tested locally: the `"disabled"`
local-JSONL path, and the automatic `"online"` -> `"disabled"` fallback
when `wandb` isn't installed (see `tests/test_wandb_logger.py`).

## Cost / throughput logging

`victor.infra.telemetry.ThroughputCostTracker` computes tokens/sec over a
rolling window and derives `$/hour` and `$/1M tokens` from a configurable
GPU-hour rate:

```python
from victor.infra.telemetry import CostConfig, ThroughputCostTracker

tracker = ThroughputCostTracker(CostConfig(
    num_gpus=8, gpu_type="A100-80GB", dollars_per_gpu_hour=REAL_RATE_HERE,
))
for step, batch in enumerate(loader):
    ...  # train step
    tracker.add_tokens(batch_token_count)
    if step % log_every == 0:
        wandb_logger.log(tracker.log_dict(step), step=step)
```

Standard metric names produced by `log_dict`: `tokens_per_sec`,
`gpu_hours_rate_usd`, `estimated_cost_per_million_tokens_usd`, `num_gpus`,
`gpu_type`. Proposed as the shared convention for throughput/cost metrics
project-wide — if the human lead agrees, these should be added to
CONVENTIONS.md's metric-naming section (Victor-Infra can't edit that file
directly per its ownership scope).

**Before first real use**: `CostConfig.dollars_per_gpu_hour` defaults to
`PLACEHOLDER_DOLLARS_PER_GPU_HOUR = 2.00` — **not a real quoted price for
any provider, GPU, or region**. Constructing a `CostConfig` with the
placeholder value emits a `UserWarning` on purpose, as a reminder. Look up
the actual on-demand (or committed-use, if that's what will really be
paid) price for the specific GPU type/region before trusting any dollar
figure this produces; tokens/sec itself is accurate regardless. Tested
locally: the throughput math, cost math, and the placeholder warning
(`tests/test_cost_throughput.py`).

## FSDP / DeepSpeed configs

See `configs/README.md` for the full breakdown. Summary:

- **Default for Phase 1** (~125M params): `configs/fsdp/phase1_single_node.yaml`
  (FSDP, `FULL_SHARD`, bf16, up to 8 GPUs on 1 node) or the DeepSpeed
  ZeRO-2 equivalent in `configs/deepspeed/`. Neither has been run against
  real multi-GPU hardware (no GPUs in this sandbox) — validate launch
  mechanics with 1-2 local GPUs (or a CPU `gloo`-backend smoke test) before
  trusting them at 8xGPU scale.
- **Phase 2** (350M-1B params): documented scaling path in
  `configs/README.md` — try single-node (`cpu_offload`, smaller
  micro-batch, more grad-accum steps) before adding nodes.
  `configs/fsdp/phase2_multi_node_EXAMPLE_REQUIRES_APPROVAL.yaml` is an
  **example only**, blocked from loading by the approval gate described
  above.

## What still needs real credentials / hardware / pricing before first real use

- **W&B**: real API key (`WANDB_API_KEY` or `wandb login`) and a real
  `entity`/`project` — currently only the local-JSONL and
  online-with-no-network fallback paths are tested.
- **GPU pricing**: `dollars_per_gpu_hour` is a placeholder everywhere it
  appears (all three example configs, `CostConfig`'s default) — needs a
  real, currently-quoted number per provider/GPU/region before any cost
  estimate is trusted.
- **Multi-GPU/multi-node hardware**: nothing here has been run on an
  actual GPU, let alone multiple GPUs or nodes. The FSDP `auto_wrap_policy`
  in `configs/fsdp/phase1_single_node.yaml` is left as a comment/TODO
  because it needs Victor-Model's actual block class name to wrap
  correctly — fill that in once `victor/model` exists.
- **DeepSpeed itself**: not installed or tested in this sandbox (limited
  Windows support); the JSON config is a template based on DeepSpeed's
  documented schema, not validated by actually running DeepSpeed.
- **>1 node / >8 GPU compute**: explicitly out of scope without
  project-lead sign-off (see the approval gate above and
  `victor/docs/PROJECT.md`'s Spend Rule). No such compute has been
  provisioned, launched, or paid for.

## Open questions for the human lead

1. Confirm YAML + dataclasses (this directory's `config/schema.py`) as the
   shared config mechanism CONVENTIONS.md asks Victor-Model/Victor-Infra
   to settle on, or redirect if Victor-Model needs something else.
2. Confirm the proposed throughput/cost metric names
   (`tokens_per_sec`, `gpu_hours_rate_usd`,
   `estimated_cost_per_million_tokens_usd`) for addition to
   CONVENTIONS.md's metric-naming section.
3. Real W&B project/entity name and API key need to be provisioned before
   Phase 1 training actually starts logging to W&B.
4. Real $/GPU-hour figures (provider, GPU type, region, purchasing tier)
   need to be supplied before any cost estimate from this project should
   be treated as accurate.
5. Whichever agent/person writes the actual Phase 1 `train.py` should
   confirm the FSDP `auto_wrap_policy` block-class wiring against
   Victor-Model's real module names once `victor/model` has code in it.
