"""Reduced, synthetic RULER-style long-context benchmark.

RULER (Hsieh et al., "RULER: What's the Real Context Size of Your
Long-Context Language Models?", NVIDIA) defines several task categories at
sweeping context lengths: multiple Needle-In-A-Haystack (NIAH) variants
(single/multi-key/multi-value/multi-query), Variable Tracking (VT),
Common/Frequent Words Extraction (CWE/FWE), and long-document QA built on
real corpora (SQuAD, HotpotQA, PaulGrahamEssays, etc.).

WHAT THIS MODULE IMPLEMENTS (a representative subset, all synthetic /
token-id level, no downloads):
    - niah_single    : identical in spirit to tasks/needle_haystack.py
                        (one key-value pair, recall it at the end).
    - niah_multikey   : several distinct key-value pairs planted in the
                        context; query for one specific key's value.
    - niah_multivalue : one key is (re)assigned several different values
                        at different points in the context; query for its
                        value. **Simplified** relative to real RULER: real
                        RULER's multi-value task requires recovering the
                        *entire set* of values ever associated with the
                        key (scored by list-recall over a generated
                        string); this reduced version only requires
                        recovering the single most-recently-assigned value
                        (a "what's the current value under overwriting"
                        test), scored with the same single-token argmax
                        machinery as every other subtask here.
    - niah_multiquery : several distinct key-value pairs planted, followed
                        by several back-to-back query probes; only the
                        *last* probe is scored. **Simplified** relative to
                        real RULER: real RULER requires answering *every*
                        query in the prompt (scored by matching a
                        generated multi-line answer list); this reduced
                        version only tests whether earlier same-shaped
                        query probes in-context distract the model from
                        answering the final one correctly.
    - variable_tracking: a chain of variable-to-variable assignments
                        (v0=VALUE, v1=v0, v2=v1, ...); query the value of
                        the last variable in the chain, requiring the
                        model to resolve multiple hops.
    - frequent_token  : one token appears at elevated frequency among
                        distractors; query for the most frequent token
                        (stands in for RULER's word-frequency tasks
                        without needing a real word/essay corpus).

Real-corpus long-document QA (RULER's `qa_1`/`qa_2`, built on SQuAD /
HotpotQA) is implemented separately in `tasks/ruler_qa.py` -- it needed a
real-dataset download, which required project-lead sign-off per the spend
rule in PROJECT.md/CONVENTIONS.md before proceeding (obtained; see that
module's docstring for the exact bytes downloaded and what was fetched).

WHAT IS **STILL NOT** IMPLEMENTED / MISSING relative to the real RULER
benchmark (documented explicitly per this task's brief -- "if not fully
feasible, implement a reduced/representative subset and clearly document
what's missing"):
    - Full (non-reduced) niah_multivalue / niah_multiquery semantics --
      see the simplifications noted above.
    - CWE/FWE here uses a single synthetic "elevated-frequency token"
      rather than RULER's actual word-frequency distributions over real
      text (PaulGrahamEssays).
    - RULER's official aggregation methodology (effective context length
      via a score threshold across all 13 of its tasks) is not
      reproduced; this module (and ruler_qa.py) report per-subtask
      metrics only.

All subtasks in this module work at the raw token-id level (like
needle_haystack.py) so they can be run against any SequenceModel
regardless of Victor-Data's eventual real tokenizer. (ruler_qa.py's
real-corpus tasks are the exception -- they use real GPT-2 BPE tokens
since the text is real.)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..model_interface import SequenceModel
from ..results import ResultRecord
from .needle_haystack import generate_example as _generate_niah_single

QUERY_MARKER = 1
MIN_VOCAB_SIZE = 16

# niah_multikey reserved ids
NIAH_MULTIKEY_KEY_BASE = 2

# niah_multivalue reserved ids
NIAH_MULTIVALUE_KEY = 2

# niah_multiquery reuses NIAH_MULTIKEY_KEY_BASE's key-id scheme

# variable_tracking reserved ids
VT_ASSIGN_MARKER = 2
VT_VAR_BASE = 3


@dataclass
class RulerExample:
    input_ids: torch.Tensor  # (seq_len,) long
    target_token: int
    query_position: int
    seq_len: int
    subtask: str


# ---------------------------------------------------------------------------
# niah_single (thin wrapper for a consistent RulerExample shape)
# ---------------------------------------------------------------------------


def _gen_niah_single(
    seq_len: int, vocab_size: int, generator: torch.Generator
) -> RulerExample:
    ex = _generate_niah_single(seq_len, vocab_size, generator)
    return RulerExample(
        input_ids=ex.input_ids,
        target_token=ex.target_token,
        query_position=ex.query_position,
        seq_len=seq_len,
        subtask="niah_single",
    )


# ---------------------------------------------------------------------------
# niah_multikey
# ---------------------------------------------------------------------------


def _gen_niah_multikey(
    seq_len: int, vocab_size: int, generator: torch.Generator, num_keys: int = 4
) -> RulerExample:
    # Reserve ids: 0 unused/spare, QUERY_MARKER=1, key ids [2, 2+num_keys),
    # values drawn from [2+num_keys, vocab_size).
    key_base = NIAH_MULTIKEY_KEY_BASE
    value_lo = key_base + num_keys
    if vocab_size <= value_lo + 1:
        raise ValueError(f"vocab_size too small for num_keys={num_keys}")
    # Reserve last 2 slots for [QUERY_MARKER, queried_key]; split the rest
    # into num_keys chunks, placing one (key, value) pair at a random
    # offset inside each chunk so pairs never overlap.
    body_len = seq_len - 2
    if body_len < num_keys * 2:
        raise ValueError("seq_len too small for niah_multikey with this num_keys")

    sequence = torch.randint(value_lo, vocab_size, (seq_len,), generator=generator)
    chunk = body_len // num_keys
    values: dict[int, int] = {}
    for i in range(num_keys):
        key_id = key_base + i
        chunk_start = i * chunk
        chunk_end = body_len if i == num_keys - 1 else (i + 1) * chunk
        # need room for [key_id, value] pair within [chunk_start, chunk_end)
        max_offset = max(chunk_end - chunk_start - 2, 0)
        offset = int(torch.randint(0, max_offset + 1, (1,), generator=generator).item())
        pos = chunk_start + offset
        value = int(
            torch.randint(value_lo, vocab_size, (1,), generator=generator).item()
        )
        sequence[pos] = key_id
        sequence[pos + 1] = value
        values[key_id] = value

    queried_key = key_base + int(
        torch.randint(0, num_keys, (1,), generator=generator).item()
    )
    sequence[-2] = QUERY_MARKER
    sequence[-1] = queried_key

    return RulerExample(
        input_ids=sequence,
        target_token=values[queried_key],
        query_position=seq_len - 1,
        seq_len=seq_len,
        subtask="niah_multikey",
    )


# ---------------------------------------------------------------------------
# niah_multivalue (reduced: recovers only the most recent value)
# ---------------------------------------------------------------------------


def _gen_niah_multivalue(
    seq_len: int, vocab_size: int, generator: torch.Generator, num_values: int = 3
) -> RulerExample:
    key_id = NIAH_MULTIVALUE_KEY
    value_lo = key_id + 1
    if vocab_size <= value_lo + 1:
        raise ValueError("vocab_size too small for niah_multivalue")
    body_len = seq_len - 2  # last 2 slots reserved for [QUERY_MARKER, key_id]
    if body_len < num_values * 2:
        raise ValueError("seq_len too small for niah_multivalue with this num_values")

    sequence = torch.randint(value_lo, vocab_size, (seq_len,), generator=generator)
    chunk = body_len // num_values
    last_value = None
    for i in range(num_values):
        chunk_start = i * chunk
        chunk_end = body_len if i == num_values - 1 else (i + 1) * chunk
        max_offset = max(chunk_end - chunk_start - 2, 0)
        offset = int(torch.randint(0, max_offset + 1, (1,), generator=generator).item())
        pos = chunk_start + offset
        value = int(
            torch.randint(value_lo, vocab_size, (1,), generator=generator).item()
        )
        sequence[pos] = key_id
        sequence[pos + 1] = value
        last_value = value  # occurrences are planted in increasing-position order

    sequence[-2] = QUERY_MARKER
    sequence[-1] = key_id

    return RulerExample(
        input_ids=sequence,
        target_token=last_value,
        query_position=seq_len - 1,
        seq_len=seq_len,
        subtask="niah_multivalue",
    )


# ---------------------------------------------------------------------------
# niah_multiquery (reduced: only the final query probe is scored)
# ---------------------------------------------------------------------------


def _gen_niah_multiquery(
    seq_len: int,
    vocab_size: int,
    generator: torch.Generator,
    num_keys: int = 4,
    num_queries: int = 3,
) -> RulerExample:
    key_base = NIAH_MULTIKEY_KEY_BASE
    value_lo = key_base + num_keys
    if vocab_size <= value_lo + 1:
        raise ValueError(f"vocab_size too small for num_keys={num_keys}")
    # Last 2*num_queries slots hold num_queries back-to-back
    # [QUERY_MARKER, key_id] probes; only the final probe is scored.
    body_len = seq_len - 2 * num_queries
    if body_len < num_keys * 2:
        raise ValueError("seq_len too small for niah_multiquery with these settings")

    sequence = torch.randint(value_lo, vocab_size, (seq_len,), generator=generator)
    chunk = body_len // num_keys
    values: dict[int, int] = {}
    for i in range(num_keys):
        key_id = key_base + i
        chunk_start = i * chunk
        chunk_end = body_len if i == num_keys - 1 else (i + 1) * chunk
        max_offset = max(chunk_end - chunk_start - 2, 0)
        offset = int(torch.randint(0, max_offset + 1, (1,), generator=generator).item())
        pos = chunk_start + offset
        value = int(
            torch.randint(value_lo, vocab_size, (1,), generator=generator).item()
        )
        sequence[pos] = key_id
        sequence[pos + 1] = value
        values[key_id] = value

    queried_keys = [
        key_base + int(torch.randint(0, num_keys, (1,), generator=generator).item())
        for _ in range(num_queries)
    ]
    for i, key_id in enumerate(queried_keys):
        pos = body_len + i * 2
        sequence[pos] = QUERY_MARKER
        sequence[pos + 1] = key_id

    final_key = queried_keys[-1]
    return RulerExample(
        input_ids=sequence,
        target_token=values[final_key],
        query_position=seq_len - 1,
        seq_len=seq_len,
        subtask="niah_multiquery",
    )


# ---------------------------------------------------------------------------
# variable_tracking
# ---------------------------------------------------------------------------


def _gen_variable_tracking(
    seq_len: int, vocab_size: int, generator: torch.Generator, num_vars: int = 4
) -> RulerExample:
    # Reserve ids: QUERY_MARKER=1, ASSIGN_MARKER=2, var ids [3, 3+num_vars),
    # values drawn from [3+num_vars, vocab_size).
    assign_marker = VT_ASSIGN_MARKER
    var_base = VT_VAR_BASE
    value_lo = var_base + num_vars
    if vocab_size <= value_lo + 1:
        raise ValueError(f"vocab_size too small for num_vars={num_vars}")

    # Chain: var_0 = VALUE ; var_i = var_{i-1} for i in 1..num_vars-1.
    # Resolved value of every variable in the chain is VALUE, so the
    # ground-truth answer requires following (or shortcutting) num_vars-1
    # hops -- the model isn't told it can shortcut.
    value = int(torch.randint(value_lo, vocab_size, (1,), generator=generator).item())

    # 3 tokens per assignment: [var_id, ASSIGN_MARKER, rhs] where rhs is
    # either the literal value (first assignment) or the previous var id.
    triplets: list[tuple[int, int, int]] = []
    triplets.append((var_base, assign_marker, value))
    for i in range(1, num_vars):
        triplets.append((var_base + i, assign_marker, var_base + i - 1))

    body_len = seq_len - 2  # last 2 slots reserved for [QUERY_MARKER, last_var]
    needed = len(triplets) * 3
    if body_len < needed:
        raise ValueError("seq_len too small for variable_tracking with this num_vars")

    sequence = torch.randint(value_lo, vocab_size, (seq_len,), generator=generator)
    chunk = body_len // len(triplets)
    for i, (a, b, c) in enumerate(triplets):
        chunk_start = i * chunk
        chunk_end = body_len if i == len(triplets) - 1 else (i + 1) * chunk
        max_offset = max(chunk_end - chunk_start - 3, 0)
        offset = int(torch.randint(0, max_offset + 1, (1,), generator=generator).item())
        pos = chunk_start + offset
        sequence[pos] = a
        sequence[pos + 1] = b
        sequence[pos + 2] = c

    last_var = var_base + num_vars - 1
    sequence[-2] = QUERY_MARKER
    sequence[-1] = last_var

    return RulerExample(
        input_ids=sequence,
        target_token=value,
        query_position=seq_len - 1,
        seq_len=seq_len,
        subtask="variable_tracking",
    )


# ---------------------------------------------------------------------------
# frequent_token
# ---------------------------------------------------------------------------


def _gen_frequent_token(
    seq_len: int,
    vocab_size: int,
    generator: torch.Generator,
    frequent_frac: float = 0.15,
) -> RulerExample:
    value_lo = 2
    if vocab_size <= value_lo + 1:
        raise ValueError("vocab_size too small for frequent_token")

    sequence = torch.randint(value_lo, vocab_size, (seq_len,), generator=generator)
    body_len = seq_len - 1  # last slot reserved for QUERY_MARKER
    frequent_token = int(
        torch.randint(value_lo, vocab_size, (1,), generator=generator).item()
    )
    n_inject = max(int(body_len * frequent_frac), 2)
    positions = torch.randperm(body_len, generator=generator)[:n_inject]
    sequence[positions] = frequent_token
    sequence[-1] = QUERY_MARKER

    return RulerExample(
        input_ids=sequence,
        target_token=frequent_token,
        query_position=seq_len - 1,
        seq_len=seq_len,
        subtask="frequent_token",
    )


_GENERATORS = {
    "niah_single": _gen_niah_single,
    "niah_multikey": _gen_niah_multikey,
    "niah_multivalue": _gen_niah_multivalue,
    "niah_multiquery": _gen_niah_multiquery,
    "variable_tracking": _gen_variable_tracking,
    "frequent_token": _gen_frequent_token,
}

SUBTASKS = tuple(_GENERATORS.keys())


def generate_batch(
    subtask: str, n: int, seq_len: int, vocab_size: int, seed: int
) -> list[RulerExample]:
    if subtask not in _GENERATORS:
        raise ValueError(f"unknown RULER subtask {subtask!r}; choose from {SUBTASKS}")
    generator = torch.Generator().manual_seed(seed)
    gen_fn = _GENERATORS[subtask]
    return [gen_fn(seq_len, vocab_size, generator) for _ in range(n)]


@torch.no_grad()
def score_batch(
    model: SequenceModel, examples: list[RulerExample]
) -> tuple[float, int]:
    seq_lens = {e.seq_len for e in examples}
    if len(seq_lens) != 1:
        raise ValueError("score_batch requires all examples to share one seq_len")

    input_ids = torch.stack([e.input_ids for e in examples], dim=0)
    logits = model(input_ids)

    batch_idx = torch.arange(len(examples))
    query_positions = torch.tensor([e.query_position for e in examples])
    predicted = logits[batch_idx, query_positions, :].argmax(dim=-1)
    target = torch.tensor([e.target_token for e in examples])

    accuracy = (predicted == target).float().mean().item()
    return accuracy, len(examples)


def run_benchmark(
    model: SequenceModel,
    model_name: str,
    architecture: str,
    seq_lengths: list[int],
    subtasks: tuple[str, ...] = SUBTASKS,
    n_samples: int = 64,
    vocab_size: int = 256,
    seed: int = 0,
) -> list[ResultRecord]:
    """Sweep the RULER-style subtasks over `seq_lengths`.

    Returns one ResultRecord per (subtask, seq_len) with
    metric_name="recall_accuracy" and task="ruler_subset:<subtask>".
    """
    records: list[ResultRecord] = []
    for subtask in subtasks:
        for seq_len in seq_lengths:
            examples = generate_batch(
                subtask, n_samples, seq_len, vocab_size, seed=seed
            )
            accuracy, n = score_batch(model, examples)
            records.append(
                ResultRecord(
                    model=model_name,
                    architecture=architecture,
                    task=f"ruler_subset:{subtask}",
                    seq_len=seq_len,
                    metric_name="recall_accuracy",
                    metric_value=accuracy,
                    n_samples=n,
                    extra={"vocab_size": vocab_size, "seed": seed},
                )
            )
    return records
