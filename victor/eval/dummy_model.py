"""Small, randomly-initialized toy models used to verify the eval harness
end-to-end before any real Victor-Model checkpoint exists.

These are NOT meant to model MC or a baseline RNN faithfully -- that is
Victor-Model's job. They exist purely so victor/eval's task runners,
comparison-table code, and lm-evaluation-harness wrapper can be exercised
and unit-tested against something that implements `SequenceModel`
(model_interface.py) without depending on victor/model.

Two toy architectures are provided (both random-init, untrained):
  - DummyRNN: a plain GRU + linear head, standing in for the "baseline
    fixed-hidden-state RNN" shape.
  - DummyGrowingMemoryRNN: a GRU plus a naive growing list-of-checkpoints
    "memory" that the current step attention-reads over, standing in for
    the *shape* of an MC-style model. This is a toy illustration only --
    it does not implement the paper's mechanism -- so results from it must
    never be reported as if they measure real MC behavior.
"""

from __future__ import annotations

import torch
from torch import nn


class DummyRNN(nn.Module):
    """Toy fixed-hidden-state RNN baseline shape. Random-init, untrained."""

    def __init__(self, vocab_size: int, hidden_size: int = 32, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)  # seeds global RNG before layers below are initialized
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.rnn = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, vocab_size)
        self.eval()  # no training in this harness; deterministic forward

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        out, _ = self.rnn(x)
        return self.head(out)


class DummyGrowingMemoryRNN(nn.Module):
    """Toy illustration of a "growing checkpointed memory read" shape.

    Every `checkpoint_every` steps the current hidden state is appended to
    a memory bank; the current step attends over that bank (in addition to
    its own recurrent state) before producing logits. This is a simplified
    stand-in used ONLY to prove the eval harness handles more than one
    model shape -- it is not the paper's MC mechanism (that belongs to
    victor/model) and results from it should not be interpreted as
    representative of real MC performance.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 32,
        checkpoint_every: int = 16,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.checkpoint_every = checkpoint_every
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.rnn = nn.GRUCell(hidden_size, hidden_size)
        self.query_proj = nn.Linear(hidden_size, hidden_size)
        self.key_proj = nn.Linear(hidden_size, hidden_size)
        self.gate = nn.Linear(hidden_size * 2, hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)
        self.eval()

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch, seq_len = input_ids.shape
        x = self.embed(input_ids)
        h = torch.zeros(batch, self.hidden_size, dtype=x.dtype)
        memory: list[torch.Tensor] = []  # each: (batch, hidden_size)
        logits = torch.empty(batch, seq_len, self.vocab_size, dtype=x.dtype)

        for t in range(seq_len):
            h = self.rnn(x[:, t, :], h)
            if memory:
                bank = torch.stack(memory, dim=1)  # (batch, n_ckpts, hidden)
                q = self.query_proj(h).unsqueeze(1)  # (batch, 1, hidden)
                k = self.key_proj(bank)  # (batch, n_ckpts, hidden)
                attn = torch.softmax(
                    (q @ k.transpose(1, 2)).squeeze(1) / (self.hidden_size**0.5),
                    dim=-1,
                )  # (batch, n_ckpts)
                read = torch.einsum("bn,bnh->bh", attn, bank)
            else:
                read = torch.zeros_like(h)
            combined = torch.sigmoid(self.gate(torch.cat([h, read], dim=-1)))
            h_out = combined * h + (1 - combined) * read
            logits[:, t, :] = self.head(h_out)

            if (t + 1) % self.checkpoint_every == 0:
                memory.append(h.clone())

        return logits
