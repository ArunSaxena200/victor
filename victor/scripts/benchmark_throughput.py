"""Measure real training throughput (tokens/sec) for a Victor-Model
MC/baseline model on whatever device is available, and extrapolate wall-clock
time for a target token budget.

Run this on a rented GPU pod the same way it was run locally on CPU: it
auto-detects CUDA and uses it if present, otherwise falls back to CPU. This
is a wiring/throughput probe, not a real training run -- weights are
untrained and results are discarded.

Usage (from repo root, after `pip install -e victor/model`):

    python victor/scripts/benchmark_throughput.py
    python victor/scripts/benchmark_throughput.py --hidden-size 1024 --seq-len 2048 --backbone linear_attention
    python victor/scripts/benchmark_throughput.py --target-tokens 500_000_000

See victor/runs/*/summary.md for the CPU baseline this was first run
against (i7-1260P, GRU backbone, hidden_size=768, seq_len=512: ~175 tok/s).
"""

from __future__ import annotations

import argparse
import time

import torch
from mc_model import (
    AggregationType,
    BackboneConfig,
    BackboneType,
    MCConfig,
    ModelConfig,
    build_mc_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backbone", choices=["gru", "linear_attention"], default="gru"
    )
    parser.add_argument("--embed-dim", type=int, default=768)
    parser.add_argument("--hidden-size", type=int, default=768)
    parser.add_argument("--vocab-size", type=int, default=50257)
    parser.add_argument("--segment-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--n-steps", type=int, default=5)
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=None,
        help="If set, print an extrapolated wall-clock estimate for training "
        "on this many tokens at the measured throughput.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Force a device (e.g. 'cuda', 'cpu'). Default: auto-detect CUDA.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    if device == "cuda":
        print(f"  gpu: {torch.cuda.get_device_name(0)}")

    torch.manual_seed(0)

    backbone_type = (
        BackboneType.GRU if args.backbone == "gru" else BackboneType.LINEAR_ATTENTION
    )
    cfg = ModelConfig(
        vocab_size=args.vocab_size,
        embed_dim=args.embed_dim,
        hidden_size=args.hidden_size,
        use_mc=True,
        backbone=BackboneConfig(backbone_type=backbone_type),
        mc=MCConfig(
            segment_len=args.segment_len, aggregation=AggregationType.GATED_RESIDUAL
        ),
    )
    model = build_mc_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"backbone: {args.backbone}")
    print(f"params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = torch.nn.CrossEntropyLoss()

    x = torch.randint(
        0, args.vocab_size, (args.batch_size, args.seq_len), device=device
    )
    y = torch.randint(
        0, args.vocab_size, (args.batch_size, args.seq_len), device=device
    )

    def step() -> float:
        logits = model(x)
        loss = loss_fn(logits.reshape(-1, args.vocab_size), y.reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad()
        return loss.item()

    for _ in range(args.warmup_steps):
        step()
    if device == "cuda":
        torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(args.n_steps):
        step()
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0

    per_step = elapsed / args.n_steps
    tokens_per_step = args.batch_size * args.seq_len
    tokens_per_sec = tokens_per_step / per_step

    print(
        f"batch_size={args.batch_size} seq_len={args.seq_len} segment_len={args.segment_len}"
    )
    print(f"seconds/step: {per_step:.3f}")
    print(f"tokens/sec: {tokens_per_sec:.1f}")
    print(
        "NOTE: MC's per-token cost grows WITHIN a sequence as the checkpoint "
        "bank fills up (paper's O(N*L) complexity), so tokens/sec measured "
        "at a short --seq-len will overestimate throughput at your real "
        "training seq_len. Re-run with --seq-len set to the actual sequence "
        "length you intend to train at before trusting an extrapolation."
    )

    if args.target_tokens:
        total_seconds = args.target_tokens / tokens_per_sec
        hours = total_seconds / 3600
        print(
            f"estimated time for {args.target_tokens:,} tokens: "
            f"{hours:.1f} hours ({hours / 24:.1f} days)"
        )


if __name__ == "__main__":
    main()
