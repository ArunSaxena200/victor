"""Full sequence models: plain baseline RNN and Memory-Caching-augmented RNN.

Both share the same embedding, backbone-construction, and output-head code
so that Victor-Eval can do an apples-to-apples comparison: identical
embedding/backbone/head, differing only in whether `MemoryCachingLayer` sits
between the backbone and the head. Note that the MC model does have more
trainable parameters than the baseline (the attention projections and gate),
which is expected and should be accounted for when comparing results, not a
bug in the parity setup.
"""

from __future__ import annotations

import dataclasses

import torch
from torch import nn

from .backbones import RecurrentBackbone, build_backbone
from .config import ModelConfig
from .memory_cache import MemoryCachingLayer


class RecurrentSequenceModel(nn.Module):
    """Token sequence model: embedding -> recurrent backbone (+ optional MC) -> head."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        self.backbone: RecurrentBackbone = build_backbone(config.backbone)
        self.memory_cache: MemoryCachingLayer | None
        if config.use_mc:
            self.memory_cache = MemoryCachingLayer(
                self.backbone, config.mc, input_size=config.embed_dim
            )
        else:
            self.memory_cache = None
        self.head = nn.Linear(config.hidden_size, config.vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Args:
            tokens: shape (batch, seq_len), int64 token ids.

        Returns:
            logits: shape (batch, seq_len, vocab_size).
        """
        x = self.embedding(tokens)
        if self.memory_cache is not None:
            hidden, _bank_size = self.memory_cache(x)
        else:
            hidden = run_backbone(self.backbone, x)
        return self.head(hidden)

    @property
    def last_bank_size(self) -> int | None:
        """Checkpoint-bank size from the last forward pass, or None (baseline)."""
        if self.memory_cache is None:
            return None
        return self.memory_cache.last_bank_size


def run_backbone(backbone: RecurrentBackbone, x: torch.Tensor) -> torch.Tensor:
    """Plain baseline: drive the backbone step by step with no memory augmentation.

    Equivalent to `MemoryCachingLayer`'s timestep loop minus the checkpoint
    bank, so baseline and MC forward passes are structurally comparable.
    Uses `backbone.output(x_t, h)` rather than the raw state `h` directly, so
    this works uniformly whether `h` is a vector (GRU) or a matrix (Linear
    Attention) -- a matrix state isn't itself something a linear head can
    consume, so matrix-payload backbones read themselves down to a vector
    via their own (MC-independent) query projection.
    """
    batch_size, seq_len, _ = x.shape
    h = backbone.init_state(batch_size, x.device)
    outputs: list[torch.Tensor] = []
    for t in range(seq_len):
        x_t = x[:, t, :]
        h = backbone.step(x_t, h)
        outputs.append(backbone.output(x_t, h))
    return torch.stack(outputs, dim=1)


def build_baseline_model(config: ModelConfig) -> RecurrentSequenceModel:
    """Build the plain baseline model, forcing `use_mc=False` regardless of input."""
    return RecurrentSequenceModel(dataclasses.replace(config, use_mc=False))


def build_mc_model(config: ModelConfig) -> RecurrentSequenceModel:
    """Build the MC-augmented model, forcing `use_mc=True` regardless of input."""
    return RecurrentSequenceModel(dataclasses.replace(config, use_mc=True))
