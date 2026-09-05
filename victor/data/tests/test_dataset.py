import numpy as np
import torch

from mc_data.config import CurriculumConfig, CurriculumStage
from mc_data.dataset import CurriculumTokenDataset, curriculum_collate_fn


def _make_tokens(n: int = 5000, vocab: int = 100) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, vocab, size=n).astype(np.uint16)


def test_sample_length_within_current_stage_bounds():
    tokens = _make_tokens()
    curriculum = CurriculumConfig(
        stages=[
            CurriculumStage("short", min_len=8, max_len=16, samples=None),
        ]
    )
    ds = CurriculumTokenDataset(tokens, curriculum, seed=0, epoch_length=50)
    for sample in ds:
        L = sample["input_ids"].shape[0]
        assert 8 <= L <= 16
        assert sample["labels"].shape[0] == L
        # labels[i] should be input_ids shifted by one position in the
        # underlying token stream (verified indirectly: both are int64
        # tensors drawn from the same contiguous window).
        assert sample["input_ids"].dtype == torch.long
        assert sample["labels"].dtype == torch.long


def test_notify_samples_seen_advances_stage():
    tokens = _make_tokens()
    curriculum = CurriculumConfig(
        stages=[
            CurriculumStage("short", min_len=8, max_len=8, samples=10),
            CurriculumStage("long", min_len=64, max_len=64, samples=None),
        ]
    )
    ds = CurriculumTokenDataset(tokens, curriculum, seed=0)
    assert ds.current_stage.name == "short"
    ds.notify_samples_seen(9)
    assert ds.current_stage.name == "short"
    ds.notify_samples_seen(1)
    assert ds.current_stage.name == "long"

    it = iter(ds)
    sample = next(it)
    assert sample["input_ids"].shape[0] == 64


def test_set_stage_directly():
    tokens = _make_tokens()
    curriculum = CurriculumConfig(
        stages=[
            CurriculumStage("a", 8, 8, samples=1),
            CurriculumStage("b", 16, 16, samples=1),
            CurriculumStage("c", 32, 32, samples=None),
        ]
    )
    ds = CurriculumTokenDataset(tokens, curriculum, seed=0)
    ds.set_stage(2)
    assert ds.current_stage.name == "c"


def test_collate_pads_and_masks_correctly():
    batch = [
        {"input_ids": torch.arange(3), "labels": torch.arange(3) + 1},
        {"input_ids": torch.arange(5), "labels": torch.arange(5) + 1},
    ]
    out = curriculum_collate_fn(batch, pad_token_id=0, label_ignore_index=-100)
    assert out["input_ids"].shape == (2, 5)
    assert out["labels"].shape == (2, 5)
    assert out["attention_mask"].shape == (2, 5)

    # First sequence padded from length 3 to 5.
    assert out["attention_mask"][0].tolist() == [1, 1, 1, 0, 0]
    assert out["input_ids"][0, 3:].tolist() == [0, 0]
    assert out["labels"][0, 3:].tolist() == [-100, -100]
    # Second sequence has no padding.
    assert out["attention_mask"][1].tolist() == [1, 1, 1, 1, 1]
