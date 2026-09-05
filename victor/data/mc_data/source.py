"""Bounded, row-group-level streaming access to FineWeb parquet shards.

FineWeb (HuggingFaceFW/fineweb) shards are ~2GB parquet files -- far more
than the "few GB total" budget this project allows without sign-off, and
more than we want for a prototyping sample. Rather than downloading a full
shard (or relying on `datasets`' streaming mode, which in testing stalled
for minutes with no bytes visibly progressing -- see README.md
"Implementation notes"), this module opens each shard as a plain HTTP
Range-addressable file and reads only the parquet footer plus the specific
row groups it needs via `pyarrow.parquet.ParquetFile`. Parquet's format
(row group data, then a footer with per-row-group byte offsets, at the end
of the file) makes this practical: pyarrow only calls `.seek()`/`.read()`
for the bytes it actually needs, so total bytes transferred is bounded by
`max_row_groups_per_shard`, not by shard size.

Measured cost (see README.md): ~1-2MB compressed per row group of ~1000
documents, plus a one-time few-MB footer fetch per shard opened.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pyarrow.parquet as pq
import requests

from .config import DownloadConfig, FineWebSourceConfig

_USER_AGENT = "victor-mc-data/0.1 (research pipeline; bounded row-group reads)"


class RangeHTTPFile(io.RawIOBase):
    """A read-only, seekable file-like object backed by HTTP Range requests.

    Each `readinto` issues exactly one ranged GET for the bytes requested.
    No local caching beyond what the caller does -- pyarrow's own metadata
    parsing issues a small, bounded number of reads per row group. Tracks
    `total_bytes_fetched` / `num_requests` so callers can report actual
    network cost.
    """

    def __init__(self, url: str, session: requests.Session, timeout: float = 60.0):
        self.url = url
        self._session = session
        self._timeout = timeout
        self.pos = 0
        self.total_bytes_fetched = 0
        self.num_requests = 0
        self.size = self._head_size()

    def _head_size(self) -> int:
        r = self._session.get(
            self.url, headers={"Range": "bytes=0-0"}, timeout=self._timeout
        )
        r.raise_for_status()
        content_range = r.headers.get("Content-Range")
        if content_range is None:
            # Server ignored the Range request and returned the full body;
            # fall back to Content-Length (still correct, just means the
            # server doesn't support partial content for this URL).
            return int(r.headers["Content-Length"])
        return int(content_range.split("/")[-1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b: bytearray) -> int:
        n = len(b)
        if n == 0 or self.pos >= self.size:
            return 0
        end = min(self.pos + n, self.size) - 1
        headers = {"Range": f"bytes={self.pos}-{end}"}
        r = self._session.get(self.url, headers=headers, timeout=self._timeout)
        r.raise_for_status()
        data = r.content
        self.total_bytes_fetched += len(data)
        self.num_requests += 1
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


@dataclass
class FetchStats:
    """Accounting for how much was actually pulled over the network."""

    shards_opened: int = 0
    row_groups_read: int = 0
    docs_yielded: int = 0
    bytes_fetched: int = 0
    http_requests: int = 0
    per_shard: list[dict[str, Any]] = field(default_factory=list)


def _new_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": _USER_AGENT})
    return s


def iter_fineweb_documents(
    source: FineWebSourceConfig, download: DownloadConfig
) -> Iterator[dict[str, Any]]:
    """Yield FineWeb documents (dicts) within the configured bounds.

    Stops as soon as `download.max_docs_total` is reached (if set) or all
    configured shards have each contributed
    `download.max_row_groups_per_shard` row groups -- whichever comes
    first. Never reads a row group beyond what's needed to hit those caps,
    so this function's total network cost is bounded before running, given
    only the config (see README.md for measured bytes-per-row-group).

    Call `iter_fineweb_documents_with_stats` instead if you need a running
    byte/row-group accounting alongside the documents (e.g. to log or to
    stop early on a byte budget rather than a doc-count budget).
    """
    for doc, _stats in iter_fineweb_documents_with_stats(source, download):
        yield doc


def iter_fineweb_documents_with_stats(
    source: FineWebSourceConfig, download: DownloadConfig
) -> Iterator[tuple[dict[str, Any], FetchStats]]:
    """Like `iter_fineweb_documents`, but also yields a running `FetchStats`
    snapshot alongside each document so callers can log/stop on byte budget
    as well as doc count.
    """
    session = _new_session()
    stats = FetchStats()
    docs_total = 0
    bytes_before_shard = 0
    requests_before_shard = 0

    for shard_index in source.shard_indices:
        if (
            download.max_docs_total is not None
            and docs_total >= download.max_docs_total
        ):
            break

        url = source.shard_url(shard_index)
        f = RangeHTTPFile(url, session)
        parquet_file = pq.ParquetFile(f)
        stats.shards_opened += 1
        shard_row_groups_read = 0

        n_row_groups = min(
            download.max_row_groups_per_shard, parquet_file.num_row_groups
        )
        for rg_index in range(n_row_groups):
            if (
                download.max_docs_total is not None
                and docs_total >= download.max_docs_total
            ):
                break
            table = parquet_file.read_row_group(
                rg_index, columns=list(download.columns)
            )
            shard_row_groups_read += 1
            stats.row_groups_read += 1
            columns_data = {c: table.column(c).to_pylist() for c in download.columns}
            n_rows = table.num_rows
            for i in range(n_rows):
                if (
                    download.max_docs_total is not None
                    and docs_total >= download.max_docs_total
                ):
                    break
                doc = {c: columns_data[c][i] for c in download.columns}
                doc["_shard_index"] = shard_index
                doc["_row_group_index"] = rg_index
                docs_total += 1
                stats.docs_yielded = docs_total
                stats.bytes_fetched = bytes_before_shard + f.total_bytes_fetched
                stats.http_requests = requests_before_shard + f.num_requests
                yield doc, stats

        stats.per_shard.append(
            {
                "shard_index": shard_index,
                "row_groups_read": shard_row_groups_read,
                "shard_total_row_groups": parquet_file.num_row_groups,
                "shard_size_bytes": f.size,
                "bytes_fetched_this_shard_open": f.total_bytes_fetched,
            }
        )
        bytes_before_shard += f.total_bytes_fetched
        requests_before_shard += f.num_requests
        stats.bytes_fetched = bytes_before_shard
        stats.http_requests = requests_before_shard
