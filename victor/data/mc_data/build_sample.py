"""End-to-end pipeline: fetch a bounded FineWeb sample, clean, tokenize,
and write a binary token shard + doc-offset index + stats.

This is the one place download bytes actually get spent, so it is also
where the project's spend rule is enforced in code (not just by convention):
`DownloadConfig.max_row_groups_per_shard` / `max_docs_total` bound the
fetch, and `run()` refuses to proceed if a config would fetch more than
`hard_cap_bytes` (default 1.5GB, comfortably inside the "a few GB" ceiling
from PROJECT.md) -- see `EstimatedTooLargeError`.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import DataPipelineConfig
from .source import FetchStats, iter_fineweb_documents_with_stats
from .tokenizer import Tokenizer, load_tokenizer

# Bytes-per-row-group observed empirically against FineWeb sample-10BT
# shard 0 (see README.md "Implementation notes"): ~1.9MB compressed for a
# ~1000-doc row group, plus a few MB one-time footer fetch per shard. Used
# only for the pre-flight estimate/guard below, not for the real fetch.
_OBSERVED_BYTES_PER_ROW_GROUP = 2_000_000
_OBSERVED_FOOTER_BYTES_PER_SHARD = 5_000_000


class EstimatedTooLargeError(RuntimeError):
    """Raised when a config's estimated fetch size exceeds the local guard
    rail, before any network request is made."""


@dataclass
class DocRecord:
    text: str
    id: str | None
    url: str | None
    shard_index: int
    row_group_index: int


def _clean_and_filter(doc: dict) -> DocRecord | None:
    text = doc.get("text")
    if not isinstance(text, str):
        return None
    text = text.strip()
    if len(text) < 200:
        # Too short to be a useful pretraining document at any curriculum
        # stage (our shortest stage is 64 tokens; ~200 chars comfortably
        # clears that after BPE).
        return None
    return DocRecord(
        text=text,
        id=doc.get("id"),
        url=doc.get("url"),
        shard_index=doc["_shard_index"],
        row_group_index=doc["_row_group_index"],
    )


def estimate_fetch_bytes(config: DataPipelineConfig) -> int:
    """Rough pre-flight estimate of network bytes a run of `config` will
    fetch, from the observed per-row-group cost above. Deliberately
    conservative (over-, not under-, estimates) so it's safe to gate on.
    """
    n_shards = len(config.source.shard_indices)
    return n_shards * (
        _OBSERVED_FOOTER_BYTES_PER_SHARD
        + config.download.max_row_groups_per_shard * _OBSERVED_BYTES_PER_ROW_GROUP
    )


def run(
    config: DataPipelineConfig,
    base_dir: str | Path = ".",
    hard_cap_bytes: int = 1_500_000_000,
) -> dict:
    """Run the full fetch -> clean -> tokenize -> write pipeline.

    Returns the stats dict that is also written to
    `config.tokenize.output_dir/config.tokenize.stats_filename`.
    """
    estimate = estimate_fetch_bytes(config)
    if estimate > hard_cap_bytes:
        raise EstimatedTooLargeError(
            f"Estimated fetch size {estimate / 1e6:.1f}MB exceeds the "
            f"{hard_cap_bytes / 1e6:.1f}MB local guard rail. This project's "
            "spend rule requires explicit project-lead sign-off before "
            "downloading more than a few GB -- reduce "
            "max_row_groups_per_shard / shard_indices, or get sign-off and "
            "raise hard_cap_bytes explicitly."
        )

    base_dir = Path(base_dir)
    raw_dir = base_dir / config.download.output_dir
    tok_dir = base_dir / config.tokenize.output_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)

    tokenizer: Tokenizer = load_tokenizer(config.tokenizer)

    raw_path = raw_dir / config.download.raw_filename
    docs_kept = 0
    docs_seen = 0
    seen_text_hashes: set[bytes] = set()
    duplicate_docs_dropped = 0

    token_chunks: list[np.ndarray] = []
    doc_offsets: list[int] = [0]
    total_tokens = 0
    total_chars = 0

    t0 = time.time()
    last_stats: FetchStats | None = None

    with raw_path.open("w", encoding="utf-8") as raw_f:
        for doc, fetch_stats in iter_fineweb_documents_with_stats(
            config.source, config.download
        ):
            docs_seen += 1
            last_stats = fetch_stats
            record = _clean_and_filter(doc)
            if record is None:
                continue

            text_hash = hashlib.sha256(record.text.encode("utf-8")).digest()
            if text_hash in seen_text_hashes:
                duplicate_docs_dropped += 1
                continue
            seen_text_hashes.add(text_hash)

            raw_f.write(
                json.dumps(
                    {
                        "text": record.text,
                        "id": record.id,
                        "url": record.url,
                        "shard_index": record.shard_index,
                        "row_group_index": record.row_group_index,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

            ids = tokenizer.encode(record.text)
            ids.append(tokenizer.eot_token)
            arr = np.asarray(ids, dtype=np.uint16)
            token_chunks.append(arr)
            total_tokens += len(ids)
            total_chars += len(record.text)
            doc_offsets.append(total_tokens)
            docs_kept += 1

    elapsed = time.time() - t0

    all_tokens = (
        np.concatenate(token_chunks) if token_chunks else np.array([], dtype=np.uint16)
    )
    tokens_path = tok_dir / config.tokenize.tokens_filename
    offsets_path = tok_dir / config.tokenize.offsets_filename
    all_tokens.tofile(tokens_path)
    np.save(offsets_path, np.asarray(doc_offsets, dtype=np.int64))

    stats = {
        "docs_seen": docs_seen,
        "docs_kept": docs_kept,
        "duplicate_docs_dropped": duplicate_docs_dropped,
        "short_docs_dropped": docs_seen - docs_kept - duplicate_docs_dropped,
        "total_tokens": int(total_tokens),
        "total_chars": total_chars,
        "avg_tokens_per_doc": (total_tokens / docs_kept) if docs_kept else 0,
        "avg_chars_per_token": (total_chars / total_tokens) if total_tokens else 0,
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_encoding": config.tokenizer.encoding_name,
        "bytes_fetched_over_http": last_stats.bytes_fetched if last_stats else 0,
        "http_requests": last_stats.http_requests if last_stats else 0,
        "shards_opened": last_stats.shards_opened if last_stats else 0,
        "row_groups_read": last_stats.row_groups_read if last_stats else 0,
        "per_shard": last_stats.per_shard if last_stats else [],
        "elapsed_seconds": elapsed,
        "source": asdict(config.source),
        "download": asdict(config.download),
    }
    stats_path = tok_dir / config.tokenize.stats_filename
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    return stats
