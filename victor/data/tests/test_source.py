"""Tests for RangeHTTPFile against a fake in-memory HTTP session (no real
network calls), verifying the byte-range seek/read logic pyarrow relies on.
"""

from __future__ import annotations

from mc_data.source import RangeHTTPFile


class _FakeResponse:
    def __init__(self, status: int, headers: dict, content: bytes):
        self.status_code = status
        self.headers = headers
        self.content = content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeSession:
    """Serves byte-range GETs against a fixed in-memory buffer."""

    def __init__(self, data: bytes):
        self.data = data
        self.requests_made: list[tuple[int, int]] = []

    def get(self, url, headers=None, timeout=None):
        rng = headers["Range"]  # "bytes=start-end"
        start_s, end_s = rng[len("bytes=") :].split("-")
        start, end = int(start_s), int(end_s)
        self.requests_made.append((start, end))
        end = min(end, len(self.data) - 1)
        chunk = self.data[start : end + 1]
        content_range = f"bytes {start}-{end}/{len(self.data)}"
        return _FakeResponse(206, {"Content-Range": content_range}, chunk)


def test_range_http_file_reads_correct_bytes():
    data = bytes(range(256)) * 40  # 10240 bytes, deterministic content
    session = _FakeSession(data)
    f = RangeHTTPFile("http://fake/x", session)

    assert f.size == len(data)

    f.seek(100)
    chunk = f.read(50)
    assert chunk == data[100:150]

    f.seek(0)
    chunk2 = f.read(10)
    assert chunk2 == data[0:10]

    # tell() reflects position after reads.
    assert f.tell() == 10


def test_range_http_file_tracks_bytes_and_requests():
    data = b"x" * 5000
    session = _FakeSession(data)
    f = RangeHTTPFile("http://fake/y", session)
    initial_requests = f.num_requests  # the size-probe GET already counted
    f.seek(0)
    f.read(1000)
    f.seek(2000)
    f.read(500)
    assert f.total_bytes_fetched == 1500
    assert f.num_requests == initial_requests + 2


def test_range_http_file_seek_whence_variants():
    data = b"0123456789"
    session = _FakeSession(data)
    f = RangeHTTPFile("http://fake/z", session)

    f.seek(2, 0)
    assert f.tell() == 2
    f.seek(3, 1)
    assert f.tell() == 5
    f.seek(-1, 2)
    assert f.tell() == len(data) - 1
