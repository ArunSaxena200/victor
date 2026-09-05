"""Quality spot-checks for a built sample: encoding sanity, boilerplate /
duplication signal, and tokenizer round-trip verification.

See `scripts/spot_check.py` for the CLI entry point that calls
`run_all_checks` and writes `samples/spot_check_report.md`.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .dataset import load_token_shard
from .tokenizer import Tokenizer


@dataclass
class EncodingReport:
    n_checked: int
    n_valid_utf8: int
    n_replacement_char_present: int
    avg_doc_len_chars: float
    avg_line_duplication_ratio: float
    """Mean, over checked docs, of (duplicate non-blank lines / total
    non-blank lines) -- a cheap boilerplate/nav-menu-repetition signal."""
    examples: list[str] = field(default_factory=list)


@dataclass
class RoundtripReport:
    n_checked: int
    n_exact_match: int
    mismatches: list[str] = field(default_factory=list)


@dataclass
class SpotCheckReport:
    encoding: EncodingReport
    roundtrip: RoundtripReport
    curriculum_examples: dict[str, str]


def _line_duplication_ratio(text: str) -> float:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    counts = Counter(lines)
    duplicates = sum(c - 1 for c in counts.values() if c > 1)
    return duplicates / len(lines)


def check_encoding_and_duplication(
    raw_jsonl_path: str | Path, sample_size: int = 25, seed: int = 0
) -> EncodingReport:
    raw_jsonl_path = Path(raw_jsonl_path)
    lines = raw_jsonl_path.read_text(encoding="utf-8").splitlines()
    rng = random.Random(seed)
    chosen = rng.sample(lines, min(sample_size, len(lines)))

    n_valid_utf8 = 0
    n_replacement = 0
    total_chars = 0
    total_dup_ratio = 0.0
    examples: list[str] = []

    for line in chosen:
        doc = json.loads(line)
        text = doc["text"]
        try:
            text.encode("utf-8").decode("utf-8")
            n_valid_utf8 += 1
        except UnicodeError:
            pass
        if "�" in text:
            n_replacement += 1
        total_chars += len(text)
        total_dup_ratio += _line_duplication_ratio(text)
        if len(examples) < 5:
            examples.append(text[:300].replace("\n", " "))

    n = len(chosen)
    return EncodingReport(
        n_checked=n,
        n_valid_utf8=n_valid_utf8,
        n_replacement_char_present=n_replacement,
        avg_doc_len_chars=total_chars / n if n else 0.0,
        avg_line_duplication_ratio=total_dup_ratio / n if n else 0.0,
        examples=examples,
    )


def check_tokenizer_roundtrip(
    raw_jsonl_path: str | Path,
    tokenizer: Tokenizer,
    sample_size: int = 10,
    seed: int = 0,
) -> RoundtripReport:
    """Encode then decode a sample of raw documents and verify the decoded
    text exactly matches the original -- a basic sanity check that the
    tokenizer round-trips without silently mangling text."""
    raw_jsonl_path = Path(raw_jsonl_path)
    lines = raw_jsonl_path.read_text(encoding="utf-8").splitlines()
    rng = random.Random(seed)
    chosen = rng.sample(lines, min(sample_size, len(lines)))

    n_exact = 0
    mismatches: list[str] = []
    for line in chosen:
        doc = json.loads(line)
        text = doc["text"]
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)
        if decoded == text:
            n_exact += 1
        else:
            mismatches.append(
                f"original[:80]={text[:80]!r} decoded[:80]={decoded[:80]!r}"
            )

    return RoundtripReport(
        n_checked=len(chosen), n_exact_match=n_exact, mismatches=mismatches
    )


def sample_curriculum_excerpts(
    tokens_path: str | Path,
    tokenizer: Tokenizer,
    stage_lengths: dict[str, tuple[int, int]],
    seed: int = 0,
) -> dict[str, str]:
    """Draw one random window per named curriculum stage directly from the
    tokenized shard and decode it back to text, for manual eyeballing that
    each stage's sequences look like coherent (if truncated) text."""
    tokens = load_token_shard(tokens_path)
    rng = random.Random(seed)
    out: dict[str, str] = {}
    for name, (min_len, max_len) in stage_lengths.items():
        length = rng.randint(min_len, max_len)
        length = min(length, len(tokens) - 1)
        start = rng.randint(0, len(tokens) - length - 1)
        window = tokens[start : start + length].tolist()
        out[name] = tokenizer.decode(window)
    return out


def run_all_checks(
    raw_jsonl_path: str | Path,
    tokens_path: str | Path,
    tokenizer: Tokenizer,
    curriculum_stage_lengths: dict[str, tuple[int, int]],
    seed: int = 0,
) -> SpotCheckReport:
    encoding = check_encoding_and_duplication(raw_jsonl_path, seed=seed)
    roundtrip = check_tokenizer_roundtrip(raw_jsonl_path, tokenizer, seed=seed)
    curriculum_examples = sample_curriculum_excerpts(
        tokens_path, tokenizer, curriculum_stage_lengths, seed=seed
    )
    return SpotCheckReport(
        encoding=encoding, roundtrip=roundtrip, curriculum_examples=curriculum_examples
    )


def report_to_markdown(report: SpotCheckReport) -> str:
    lines = ["# Data Quality Spot-Check Report", ""]
    lines.append("## Encoding & boilerplate/duplication")
    e = report.encoding
    lines.append(f"- Documents checked: {e.n_checked}")
    lines.append(f"- Valid UTF-8: {e.n_valid_utf8}/{e.n_checked}")
    lines.append(
        f"- Documents containing a Unicode replacement char (U+FFFD): "
        f"{e.n_replacement_char_present}/{e.n_checked}"
    )
    lines.append(f"- Average document length: {e.avg_doc_len_chars:.0f} chars")
    lines.append(
        f"- Average within-document duplicate-line ratio: "
        f"{e.avg_line_duplication_ratio:.3f}"
    )
    lines.append("")
    lines.append("### Example excerpts (first 300 chars, newlines collapsed)")
    for ex in e.examples:
        lines.append(f"> {ex}")
        lines.append("")

    lines.append("## Tokenizer round-trip")
    r = report.roundtrip
    lines.append(f"- Documents checked: {r.n_checked}")
    lines.append(f"- Exact round-trip matches: {r.n_exact_match}/{r.n_checked}")
    if r.mismatches:
        lines.append("- Mismatches:")
        for m in r.mismatches:
            lines.append(f"  - {m}")
    lines.append("")

    lines.append("## Curriculum stage excerpts (decoded from the tokenized shard)")
    for name, text in report.curriculum_examples.items():
        lines.append(f"### stage: {name}")
        lines.append(f"> {text[:500].replace(chr(10), ' ')}")
        lines.append("")

    return "\n".join(lines)
