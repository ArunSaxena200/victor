"""RULER-style real-corpus long-document QA (`qa_1`/`qa_2` in RULER's own
naming), the piece of `ruler_subset.py`'s "not implemented" list that
needed real data and therefore project-lead sign-off (PROJECT.md's spend
rule) before downloading anything.

**Sign-off**: authorized by the project lead, capped at 1GB combined
across SQuAD + HotpotQA. Actual network transfer measured: 375,534,656
bytes total (see `tasks/ruler_qa/README.md` for the exact breakdown and
how it was measured) -- well under the cap, and the raw HF Hub downloads
were not committed to the repo; only the small extracted JSONL subsets
below were.

Data used (extracted once via a short-lived script, not part of this
module's runtime dependencies -- see `tasks/ruler_qa/README.md`):
  - `tasks/ruler_qa/data/squad_qa1.jsonl` -- 300 (question, context,
    answer) triples from SQuAD v1.1 (`rajpurkar/squad`, **validation**
    split only), deduplicated by context. Used for `qa_1_squad`: RULER's
    single-hop long-document QA, where the gold passage is planted among
    distractor passages (other SQuAD contexts) padded out to a target
    context length.
  - `tasks/ruler_qa/data/hotpotqa_qa2.jsonl` -- 200 (question, answer,
    10 context paragraphs) tuples from HotpotQA (`hotpotqa/hotpot_qa`,
    `distractor` config, **validation** split only). Used for
    `qa_2_hotpotqa`: RULER's multi-hop long-document QA, where the
    provided distractor paragraphs already form most of the haystack and
    are optionally padded further with paragraphs from other examples to
    reach longer target lengths.

Both tasks use greedy generation (via any `SequenceModel`) rather than
next-token argmax at a single position, since the answer is open-ended
text, not a single planted token -- see `_generate_greedy` below. Scoring
is a normalized substring/exact-match check against the gold answer
(SQuAD-style answer normalization: lowercase, strip punctuation/articles),
reported as `accuracy` (one of this project's three approved metric
names per CONVENTIONS.md, alongside `perplexity` and `recall_accuracy`).
**Not implemented**: RULER's token-level F1 metric (only exact/substring
match is reported here, to stay within the currently-approved metric
name set -- F1 would need a new name proposed to the project lead first).

Tokenization uses GPT-2 BPE via `tiktoken` directly -- the same encoding
Victor-Data selected for the real pretraining corpus
(`victor/data/mc_data/tokenizer.py`, `encoding_name: gpt2`) -- so a
`SequenceModel`'s vocab_size here (50257) is realistic for eventual real
checkpoints, unlike the small synthetic vocabularies used elsewhere in
this package. `tiktoken` is imported directly rather than through
`victor.data.mc_data` to avoid a hard cross-directory code dependency;
switching to Victor-Data's own `Tokenizer` class later is a drop-in
change if that becomes the agreed shared interface.
"""

from __future__ import annotations

import json
import random
import re
import string
from dataclasses import dataclass
from pathlib import Path

import tiktoken
import torch

from ..model_interface import SequenceModel
from ..results import ResultRecord

DATA_DIR = Path(__file__).parent / "ruler_qa" / "data"
SQUAD_PATH = DATA_DIR / "squad_qa1.jsonl"
HOTPOTQA_PATH = DATA_DIR / "hotpotqa_qa2.jsonl"

SUBTASKS = ("qa_1_squad", "qa_2_hotpotqa")

_ENCODING_NAME = "gpt2"


def _get_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(_ENCODING_NAME)


@dataclass
class QAExample:
    input_ids: list[int]
    gold_answer: str
    subtask: str
    requested_seq_len: int
    actual_len: int  # <= requested_seq_len (see _pack_haystack)


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _pack_haystack(
    gold_text: str,
    distractor_pool: list[str],
    question: str,
    enc: tiktoken.Encoding,
    target_tokens: int,
    rng: random.Random,
) -> list[int]:
    """Build a haystack of ~target_tokens tokens containing `gold_text`
    plus as many distractor passages as fit, in random order, followed by
    a "Question: ...\\nAnswer:" suffix. The gold passage is always
    included in full (never truncated) -- if it doesn't fit alongside the
    suffix within target_tokens, raises ValueError so the caller can pick
    a larger seq_len instead of silently truncating the answer out of the
    context.
    """
    suffix = f"\n\nQuestion: {question}\nAnswer:"
    suffix_ids = enc.encode(suffix, disallowed_special=())
    gold_ids = enc.encode(gold_text, disallowed_special=())
    budget = target_tokens - len(suffix_ids)
    if budget < len(gold_ids):
        raise ValueError(
            f"seq_len={target_tokens} is too small to fit the gold passage "
            f"({len(gold_ids)} tokens) plus the question/answer suffix "
            f"({len(suffix_ids)} tokens); use a larger seq_len for this task."
        )

    included_ids = [gold_ids]
    used = len(gold_ids)
    pool = list(distractor_pool)
    rng.shuffle(pool)
    for passage in pool:
        ids = enc.encode(passage, disallowed_special=())
        if used + len(ids) > budget:
            continue
        included_ids.append(ids)
        used += len(ids)

    rng.shuffle(included_ids)
    input_ids: list[int] = []
    for ids in included_ids:
        input_ids.extend(ids)
    input_ids.extend(suffix_ids)
    return input_ids


def generate_batch(
    subtask: str,
    n: int,
    seq_len: int,
    seed: int,
    enc: tiktoken.Encoding | None = None,
) -> list[QAExample]:
    """Deterministically build `n` QAExamples of ~seq_len tokens for one
    of SUBTASKS. Requires the local extracted data files under
    tasks/ruler_qa/data/ (see module docstring); raises FileNotFoundError
    with a clear message if they're missing.
    """
    if subtask not in SUBTASKS:
        raise ValueError(
            f"unknown ruler_qa subtask {subtask!r}; choose from {SUBTASKS}"
        )
    enc = enc or _get_encoding()
    rng = random.Random(seed)

    if subtask == "qa_1_squad":
        if not SQUAD_PATH.exists():
            raise FileNotFoundError(
                f"{SQUAD_PATH} not found -- see tasks/ruler_qa/README.md to regenerate it."
            )
        rows = _load_jsonl(SQUAD_PATH)
        examples = []
        for _ in range(n):
            gold = rng.choice(rows)
            distractor_pool = [r["context"] for r in rows if r["id"] != gold["id"]]
            input_ids = _pack_haystack(
                gold["context"], distractor_pool, gold["question"], enc, seq_len, rng
            )
            examples.append(
                QAExample(
                    input_ids=input_ids,
                    gold_answer=gold["answer"],
                    subtask=subtask,
                    requested_seq_len=seq_len,
                    actual_len=len(input_ids),
                )
            )
        return examples

    # qa_2_hotpotqa
    if not HOTPOTQA_PATH.exists():
        raise FileNotFoundError(
            f"{HOTPOTQA_PATH} not found -- see tasks/ruler_qa/README.md to regenerate it."
        )
    rows = _load_jsonl(HOTPOTQA_PATH)
    examples = []
    for _ in range(n):
        gold = rng.choice(rows)
        # HotpotQA's own paragraphs already form most of the haystack
        # (some are the supporting facts, most are distractors); use the
        # longest one as the "gold_text" placeholder purely so budgeting
        # never drops the whole set, and treat the rest (plus other
        # examples' paragraphs) as the fillable distractor pool.
        own_paragraphs = list(gold["paragraphs"])
        gold_text = own_paragraphs[0] if own_paragraphs else ""
        distractor_pool = own_paragraphs[1:] + [
            p for r in rows if r["id"] != gold["id"] for p in r["paragraphs"]
        ]
        input_ids = _pack_haystack(
            gold_text, distractor_pool, gold["question"], enc, seq_len, rng
        )
        examples.append(
            QAExample(
                input_ids=input_ids,
                gold_answer=gold["answer"],
                subtask=subtask,
                requested_seq_len=seq_len,
                actual_len=len(input_ids),
            )
        )
    return examples


_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text: str) -> str:
    """SQuAD-style answer normalization: lowercase, strip punctuation and
    articles, collapse whitespace."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = _ARTICLES_RE.sub(" ", text)
    return " ".join(text.split())


def is_correct(generated_text: str, gold_answer: str) -> bool:
    """True if the normalized gold answer appears as a substring of the
    normalized generated text (forgiving of extra generated tokens after
    the answer, since generation isn't stopped early)."""
    gold_norm = normalize_answer(gold_answer)
    gen_norm = normalize_answer(generated_text)
    return bool(gold_norm) and gold_norm in gen_norm


@torch.no_grad()
def _generate_greedy(
    model: SequenceModel, input_ids: list[int], max_new_tokens: int
) -> list[int]:
    """Greedy decode, re-running the full sequence through `model` each
    step (no KV-cache assumption -- matches lm_harness/model_wrapper.py's
    generate_until). Fine for this harness's toy-scale smoke tests."""
    ids = list(input_ids)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        x = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
        logits = model(x)[0]
        next_id = int(logits[-1].argmax().item())
        ids.append(next_id)
        generated.append(next_id)
    return generated


def score_batch(
    model: SequenceModel,
    examples: list[QAExample],
    enc: tiktoken.Encoding | None = None,
    max_new_tokens: int = 6,
) -> tuple[float, int]:
    enc = enc or _get_encoding()
    correct = 0
    for ex in examples:
        generated_ids = _generate_greedy(model, ex.input_ids, max_new_tokens)
        generated_text = enc.decode(generated_ids)
        if is_correct(generated_text, ex.gold_answer):
            correct += 1
    return correct / len(examples), len(examples)


def run_benchmark(
    model: SequenceModel,
    model_name: str,
    architecture: str,
    seq_lengths: list[int],
    subtasks: tuple[str, ...] = SUBTASKS,
    n_samples: int = 4,
    max_new_tokens: int = 6,
    seed: int = 0,
) -> list[ResultRecord]:
    """Sweep the real-corpus QA subtasks over `seq_lengths`.

    Returns one ResultRecord per (subtask, seq_len) with
    metric_name="accuracy" and task="ruler_qa:<subtask>". Requires the
    local extracted data files under tasks/ruler_qa/data/ (see module
    docstring) and `tiktoken` to be installed.
    """
    enc = _get_encoding()
    records: list[ResultRecord] = []
    for subtask in subtasks:
        for seq_len in seq_lengths:
            examples = generate_batch(subtask, n_samples, seq_len, seed=seed, enc=enc)
            accuracy, n = score_batch(
                model, examples, enc=enc, max_new_tokens=max_new_tokens
            )
            actual_lens = [e.actual_len for e in examples]
            records.append(
                ResultRecord(
                    model=model_name,
                    architecture=architecture,
                    task=f"ruler_qa:{subtask}",
                    seq_len=seq_len,
                    metric_name="accuracy",
                    metric_value=accuracy,
                    n_samples=n,
                    extra={
                        "seed": seed,
                        "max_new_tokens": max_new_tokens,
                        "actual_len_min": min(actual_lens),
                        "actual_len_max": max(actual_lens),
                    },
                )
            )
    return records
