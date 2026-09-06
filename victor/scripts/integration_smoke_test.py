"""Cross-agent integration smoke test: Model + Data + Infra + Eval wired
together end to end, on CPU, with no new downloads or real training.

This is deliberately NOT owned by any single one of the four agent
directories (victor/model, victor/data, victor/eval, victor/infra) -- it
exercises the seams between them, so it lives at the victor/ level
instead. It is a wiring test, not a real experiment: the "training" here
is a few dozen steps on a tiny slice of Victor-Data's existing sample, just
enough to produce a real (not random-init) checkpoint to push through the
full save/load/eval pipeline.

What it does:
  1. Builds a tiny MC model (GRU backbone) and a matched baseline via
     Victor-Model's `build_mc_model`/`build_baseline_model`.
  2. Trains the MC model for a few dozen steps on Victor-Data's existing
     tokenized FineWeb sample (victor/data/samples/tokens/), using
     `CurriculumTokenDataset`.
  3. Saves a checkpoint via Victor-Infra's `CheckpointManager`, embedding
     the `ModelConfig` per the now-implemented `model_config_yaml`
     convention in `victor/eval/model_interface.py`.
  4. Loads it back via `victor.eval.model_interface.load_checkpoint`.
  5. Runs Victor-Eval's needle-in-haystack task against: the reloaded real
     (barely-trained) MC model, the freshly-built (untrained) baseline
     model, and one of Victor-Eval's existing dummy models -- producing
     one comparison table via the shared `ResultRecord`/
     `format_comparison_table` format.
  6. Writes a CONVENTIONS.md-style run folder under the top-level
     `victor/runs/` directory.

Usage (from repo root):
    python -m victor.scripts.integration_smoke_test

No cloud spend, no new data downloads (reuses the sample Victor-Data
already built), no real Phase 1 training -- this only proves the four
pieces fit together.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mc_model import (  # noqa: E402
    BackboneConfig,
    BackboneType,
    MCConfig,
    ModelConfig,
    build_baseline_model,
    build_mc_model,
)
from mc_data.config import CurriculumConfig, CurriculumStage  # noqa: E402
from mc_data.dataset import (  # noqa: E402
    CurriculumTokenDataset,
    curriculum_collate_fn,
    load_token_shard,
)
from victor.infra.checkpoint.checkpoint_manager import CheckpointManager  # noqa: E402
from victor.eval.config import EvalRunConfig, ModelSpec  # noqa: E402
from victor.eval.dummy_model import DummyRNN  # noqa: E402
from victor.eval.logging_utils import create_run_dir, log_metrics, write_summary  # noqa: E402
from victor.eval.model_interface import (  # noqa: E402
    CheckpointSpec,
    load_checkpoint,
    model_config_to_yaml,
)
from victor.eval.results import format_comparison_table  # noqa: E402
from victor.eval.tasks.needle_haystack import run_benchmark  # noqa: E402

VOCAB_SIZE = 50257  # matches Victor-Data's tiktoken GPT-2 BPE tokenizer
TOKENS_PATH = (
    _REPO_ROOT / "victor" / "data" / "samples" / "tokens" / "fineweb_sample.bin"
)
RUNS_ROOT = _REPO_ROOT / "victor" / "runs"


def build_train_dataloader(batch_size: int, epoch_length: int) -> DataLoader:
    tokens = load_token_shard(TOKENS_PATH)
    curriculum = CurriculumConfig(
        stages=[CurriculumStage("smoke", min_len=32, max_len=64, samples=None)]
    )
    dataset = CurriculumTokenDataset(
        tokens, curriculum, seed=0, epoch_length=epoch_length
    )
    return DataLoader(
        dataset, batch_size=batch_size, collate_fn=curriculum_collate_fn, num_workers=0
    )


def train_tiny_model(model: torch.nn.Module, loader: DataLoader, n_steps: int) -> float:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    last_loss = float("nan")
    step = 0
    for batch in loader:
        if step >= n_steps:
            break
        logits = model(batch["input_ids"])
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE),
            batch["labels"].reshape(-1),
            ignore_index=-100,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = loss.item()
        print(f"  step {step:3d}  loss {last_loss:.4f}")
        step += 1
    model.eval()
    return last_loss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--n-samples", type=int, default=8)
    args = parser.parse_args()

    if not TOKENS_PATH.exists():
        raise FileNotFoundError(
            f"{TOKENS_PATH} not found -- run victor/data/scripts/build_sample.py "
            "first (see victor/data/README.md). This smoke test reuses that "
            "existing sample; it does not download anything itself."
        )

    model_config = ModelConfig(
        vocab_size=VOCAB_SIZE,
        embed_dim=32,
        hidden_size=32,
        use_mc=True,
        backbone=BackboneConfig(backbone_type=BackboneType.GRU),
        mc=MCConfig(segment_len=8),
    )

    print("Building tiny MC model and matched baseline...")
    mc_model_instance = build_mc_model(model_config)
    baseline_model_instance = build_baseline_model(model_config)

    print(f"Training MC model for {args.n_steps} steps on the existing FineWeb sample...")
    loader = build_train_dataloader(
        batch_size=args.batch_size, epoch_length=args.n_steps * args.batch_size
    )
    final_loss = train_tiny_model(mc_model_instance, loader, args.n_steps)

    run_config = EvalRunConfig(
        phase="phase0",
        task="integration_smoke_test",
        model=ModelSpec(name="mc-gru-tiny", architecture="mc", params="tiny"),
        seq_lengths=args.seq_lengths,
        short_desc="integration-smoketest",
    )
    run_dir = create_run_dir(run_config, runs_root=RUNS_ROOT)
    ckpt_dir = run_dir / "checkpoints"

    print(f"Saving checkpoint to {ckpt_dir}...")
    ckpt_mgr = CheckpointManager(ckpt_dir, keep_last_n=None)
    ckpt_path = ckpt_mgr.save(
        step=args.n_steps,
        model=mc_model_instance,
        metrics={"final_train_loss": final_loss},
        extra_state={"model_config_yaml": model_config_to_yaml(model_config)},
    )

    print(f"Loading checkpoint back via victor.eval.model_interface.load_checkpoint...")
    reloaded_mc_model = load_checkpoint(
        CheckpointSpec(
            path=str(ckpt_path),
            model_name="mc-gru-tiny",
            params="tiny",
            architecture="mc",
        )
    )

    # Sanity check: reloaded model must reproduce the exact same output as
    # the in-memory trained model (proves the checkpoint round trip is
    # lossless, not just "doesn't crash").
    probe_input = torch.randint(0, VOCAB_SIZE, (1, 20))
    with torch.no_grad():
        mc_model_instance.eval()
        expected = mc_model_instance(probe_input)
        actual = reloaded_mc_model(probe_input)
    assert torch.allclose(expected, actual), (
        "Reloaded checkpoint's output diverged from the in-memory trained "
        "model -- checkpoint round trip is not lossless."
    )
    print("Checkpoint round-trip verified lossless (reloaded output == in-memory output).")

    print("Running needle-in-haystack across three models...")
    all_records = []
    all_records += run_benchmark(
        reloaded_mc_model,
        "mc-gru-tiny (reloaded checkpoint)",
        "mc",
        args.seq_lengths,
        n_samples=args.n_samples,
        vocab_size=VOCAB_SIZE,
        seed=0,
    )
    all_records += run_benchmark(
        baseline_model_instance,
        "baseline-gru-tiny (untrained)",
        "baseline_rnn",
        args.seq_lengths,
        n_samples=args.n_samples,
        vocab_size=VOCAB_SIZE,
        seed=0,
    )
    all_records += run_benchmark(
        DummyRNN(VOCAB_SIZE, hidden_size=32, seed=0),
        "dummy_rnn",
        "dummy_baseline_rnn",
        args.seq_lengths,
        n_samples=args.n_samples,
        vocab_size=VOCAB_SIZE,
        seed=0,
    )

    log_metrics(run_dir, all_records)
    table = format_comparison_table(all_records)

    summary = (
        "# Integration Smoke Test\n\n"
        "Cross-agent wiring test (Model + Data + Infra + Eval), not a real "
        "experiment. The MC model was trained for only "
        f"{args.n_steps} steps on a tiny slice of Victor-Data's existing "
        f"FineWeb sample (final train loss: {final_loss:.4f}); the baseline "
        "and dummy models are untrained/random-init. Needle-in-haystack "
        "accuracy for all three is expected to be near chance level "
        f"(~1/{VOCAB_SIZE} for an untrained/barely-trained model) -- these "
        "numbers demonstrate the pipeline works end to end (real MC model "
        "-> checkpoint -> reload -> eval), not that MC improves recall. "
        "That question needs real Phase 1 training, which is out of scope "
        "for this smoke test.\n\n" + table + "\n"
    )
    write_summary(run_dir, summary)

    print()
    print(table)
    print(f"\nRun written to: {run_dir}")


if __name__ == "__main__":
    main()
