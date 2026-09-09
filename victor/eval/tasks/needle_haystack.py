"""Synthetic long-range recall benchmark (needle-in-haystack style).

A single "needle" fact -- a `[NEEDLE_MARKER, value]` pair -- is inserted at
a random position inside a sequence of random distractor tokens. A
`QUERY_MARKER` token is appended at the end. A model is scored on whether
its predicted next token at the query position matches the needle's value,
i.e. whether it can recall a fact planted earlier in a long context when
asked for it at the end.

This works at the raw token-id level (no real tokenizer/vocabulary is
needed) so it can be run against any `SequenceModel`
(model_interface.SequenceModel) regardless of what real tokenizer
Victor-Data eventually settles on -- useful for architecture-shape sanity
checks (Phase 0) independent of the real data pipeline.

Reserved token ids (must have vocab_size >= 3):
    NEEDLE_MARKER = 0
    QUERY_MARKER  = 1
    all other ids [2, vocab_size) are used for distractors and the needle
    value.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..model_interface import SequenceModel
from ..results import ResultRecord

NEEDLE_MARKER = 0
QUERY_MARKER = 1
MIN_VOCAB_SIZE = 3
MIN_SEQ_LEN = 4


@dataclass
class NeedleExample:
    input_ids: torch.Tensor  # (seq_len,) long
    needle_position: int  # index of NEEDLE_MARKER
    target_token: int  # the value the model must recall
    query_position: int  # index whose next-token prediction is scored
    seq_len: int


def generate_example(
    seq_len: int, vocab_size: int, generator: torch.Generator
) -> NeedleExample:
    """Generate one needle-in-haystack example of exactly `seq_len` tokens."""
    if seq_len < MIN_SEQ_LEN:
        raise ValueError(f"seq_len must be >= {MIN_SEQ_LEN}, got {seq_len}")
    if vocab_size < MIN_VOCAB_SIZE:
        raise ValueError(f"vocab_size must be >= {MIN_VOCAB_SIZE}, got {vocab_size}")

    sequence = torch.randint(2, vocab_size, (seq_len,), generator=generator)

    # Needle occupies [p, p+1]; the last token is reserved for the query
    # marker, so p+1 must be <= seq_len - 2.
    max_p = seq_len - 3
    p = int(torch.randint(0, max_p + 1, (1,), generator=generator).item())
    value = int(torch.randint(2, vocab_size, (1,), generator=generator).item())

    sequence[p] = NEEDLE_MARKER
    sequence[p + 1] = value
    sequence[-1] = QUERY_MARKER

    return NeedleExample(
        input_ids=sequence,
        needle_position=p,
        target_token=value,
        query_position=seq_len - 1,
        seq_len=seq_len,
    )


def generate_batch(
    n: int, seq_len: int, vocab_size: int, seed: int
) -> list[NeedleExample]:
    """Deterministically generate `n` examples of a given seq_len for a given seed."""
    generator = torch.Generator().manual_seed(seed)
    return [generate_example(seq_len, vocab_size, generator) for _ in range(n)]


@torch.no_grad()
def score_batch(
    model: SequenceModel, examples: list[NeedleExample]
) -> tuple[float, int]:
    """Return (recall_accuracy, n_samples) for `examples` under `model`.

    All examples must share the same seq_len (they are stacked into one
    batch tensor).
    """
    seq_lens = {e.seq_len for e in examples}
    if len(seq_lens) != 1:
        raise ValueError("score_batch requires all examples to share one seq_len")

    device = next(model.parameters()).device
    input_ids = torch.stack([e.input_ids for e in examples], dim=0).to(device)
    logits = model(input_ids)  # (batch, seq_len, vocab)

    batch_idx = torch.arange(len(examples), device=device)
    query_positions = torch.tensor(
        [e.query_position for e in examples], device=device
    )
    predicted = logits[batch_idx, query_positions, :].argmax(dim=-1)
    target = torch.tensor([e.target_token for e in examples], device=device)

    accuracy = (predicted == target).float().mean().item()
    return accuracy, len(examples)


def run_benchmark(
    model: SequenceModel,
    model_name: str,
    architecture: str,
    seq_lengths: list[int],
    n_samples: int = 64,
    vocab_size: int = 256,
    seed: int = 0,
) -> list[ResultRecord]:
    """Sweep needle-in-haystack recall over `seq_lengths`.

    Returns one ResultRecord per seq_len with metric_name="recall_accuracy".
    """
    records: list[ResultRecord] = []
    for seq_len in seq_lengths:
        examples = generate_batch(n_samples, seq_len, vocab_size, seed=seed)
        accuracy, n = score_batch(model, examples)
        records.append(
            ResultRecord(
                model=model_name,
                architecture=architecture,
                task="needle_haystack",
                seq_len=seq_len,
                metric_name="recall_accuracy",
                metric_value=accuracy,
                n_samples=n,
                extra={"vocab_size": vocab_size, "seed": seed},
            )
        )
    return records
