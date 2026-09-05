"""Curriculum-style variable-length streaming loader for tokenized shards.

This is the interface Victor-Model's training code is expected to import
directly (per CONVENTIONS.md: "Victor-Data owns the data loading /
tokenization interface that Victor-Model's training code consumes").

Usage sketch from a training loop::

    tokens = load_token_shard(tokens_path)
    ds = CurriculumTokenDataset(tokens, curriculum_config, seed=0)
    loader = DataLoader(ds, batch_size=32, collate_fn=curriculum_collate_fn)

    for batch in loader:
        logits = model(batch["input_ids"])
        loss = cross_entropy(logits, batch["labels"], ignore_index=-100)
        ...
        ds.notify_samples_seen(batch["input_ids"].shape[0])

`notify_samples_seen` is how the curriculum advances -- mc_data counts
samples produced, not optimizer steps or epochs, so it has no dependency
on Victor-Model's training-loop internals beyond "call this after each
batch". A stage with `samples=None` (only ever the last stage) never
advances further.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset

from .config import CurriculumConfig, CurriculumStage


def load_token_shard(path: str | Path) -> np.ndarray:
    """Memory-map a `.bin` token shard written by `build_sample.run`.

    dtype is fixed at uint16 (matches GPT-2's 50257-token vocabulary, which
    fits in 16 bits) -- if a future tokenizer config needs a larger
    vocabulary, `build_sample.run` and this loader must be updated
    together.
    """
    return np.memmap(path, dtype=np.uint16, mode="r")


class CurriculumTokenDataset(IterableDataset):
    """Samples fixed-but-growing-over-training-length windows from a
    concatenated token stream (documents separated by `<|endoftext|>`,
    already baked in by `build_sample.run`).

    Thread-/process-safety note: `current_stage_index` is protected by a
    lock so `notify_samples_seen` can be called from the main process
    while `__iter__` runs in DataLoader worker processes -- but note that
    with `num_workers > 0`, each worker is a separate process with its own
    copy of this object (standard `torch.utils.data.IterableDataset`
    semantics), so stage-advance calls from the main process do NOT reach
    already-spawned workers. Until Victor-Model's training loop needs
    multi-worker loading, run with `num_workers=0` (single process); if
    multi-worker throughput is needed later, move `current_stage_index`
    into a `multiprocessing.Value` shared across workers, or re-create the
    DataLoader at each stage transition.
    """

    def __init__(
        self,
        tokens: np.ndarray,
        curriculum: CurriculumConfig,
        seed: int = 0,
        epoch_length: int | None = None,
    ) -> None:
        super().__init__()
        if len(tokens) < 2:
            raise ValueError("tokens must contain at least 2 ids")
        self._tokens = tokens
        self._curriculum = curriculum
        self._seed = seed
        self._epoch_length = epoch_length
        self._samples_seen_in_stage = 0
        self._stage_index = 0
        self._lock = threading.Lock()

    @property
    def current_stage(self) -> CurriculumStage:
        with self._lock:
            return self._curriculum.stages[self._stage_index]

    def set_stage(self, stage_index: int) -> None:
        with self._lock:
            if not (0 <= stage_index < len(self._curriculum.stages)):
                raise IndexError(
                    f"stage_index {stage_index} out of range "
                    f"[0, {len(self._curriculum.stages)})"
                )
            self._stage_index = stage_index
            self._samples_seen_in_stage = 0

    def notify_samples_seen(self, n: int) -> None:
        """Advance the internal sample counter; auto-advance to the next
        curriculum stage once the current stage's `samples` budget is
        exhausted. No-op on the final stage (which has `samples=None`)."""
        with self._lock:
            stage = self._curriculum.stages[self._stage_index]
            if stage.samples is None:
                return
            self._samples_seen_in_stage += n
            while (
                self._stage_index < len(self._curriculum.stages) - 1
                and self._samples_seen_in_stage >= stage.samples
            ):
                self._samples_seen_in_stage -= stage.samples
                self._stage_index += 1
                stage = self._curriculum.stages[self._stage_index]
                if stage.samples is None:
                    break

    def _sample_one(self, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        stage = self.current_stage
        n = len(self._tokens)
        length = int(rng.integers(stage.min_len, stage.max_len + 1))
        length = min(length, n - 1)
        # start in [0, n - length - 1] inclusive so start + length + 1 <= n;
        # `high` to np.random.Generator.integers is exclusive, hence n - length.
        start = int(rng.integers(0, n - length))
        window = self._tokens[start : start + length + 1].astype(np.int64)
        input_ids = torch.from_numpy(window[:-1].copy())
        labels = torch.from_numpy(window[1:].copy())
        return {"input_ids": input_ids, "labels": labels}

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        worker_seed = self._seed if worker_info is None else self._seed + worker_info.id
        rng = np.random.default_rng(worker_seed)
        count = 0
        while self._epoch_length is None or count < self._epoch_length:
            yield self._sample_one(rng)
            count += 1


def curriculum_collate_fn(
    batch: list[dict[str, torch.Tensor]],
    pad_token_id: int = 0,
    label_ignore_index: int = -100,
) -> dict[str, torch.Tensor]:
    """Right-pad a batch of variable-length (input_ids, labels) pairs.

    Returns a dict with `input_ids` (batch, max_len), `labels`
    (batch, max_len, padded with `label_ignore_index` so a standard
    `cross_entropy(..., ignore_index=label_ignore_index)` skips padding),
    and `attention_mask` (batch, max_len; 1 for real tokens, 0 for pad).
    """
    max_len = max(item["input_ids"].shape[0] for item in batch)
    batch_size = len(batch)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((batch_size, max_len), label_ignore_index, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)

    for i, item in enumerate(batch):
        seq_len = item["input_ids"].shape[0]
        input_ids[i, :seq_len] = item["input_ids"]
        labels[i, :seq_len] = item["labels"]
        attention_mask[i, :seq_len] = 1

    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}
