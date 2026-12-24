"""What a run is finished with (1.12.0): <run>/seen.json.gz, gzip JSON

    {"version": 1, "urls": [picture addresses], "sha256": [content hashes]}

Every run writes one (also when cancelled), so "Run again, new images only" can skip, before downloading,
a picture address an earlier run finished with and, before judging, a picture whose content hash it finished with:
skipped (too small, a copy), judged, saved, or impossible to download (not found, not a picture). A picture whose
download failed for now (a timeout, a busy server), whose check or save failed, or that a Cancel cut off is in
neither list, so the next run tries it. A folder scan has no addresses worth keeping (a path says little about a file), so it
records and skips by content hash only. Older runs have no such file: loading one gives None.
"""

from __future__ import annotations

import gzip
import json
import logging
import threading
import zlib
from pathlib import Path
from typing import Iterable

from .storage import _unlink_quietly, json_bytes, replace_retrying

SEEN_FILE = "seen.json.gz"
VERSION = 1
MAX_URL_LEN = 2000
MAX_ENTRIES = 500_000  # per list: a run is bounded by its own limits, this only stops a runaway
MAX_FILE_BYTES = 200 * 1024 * 1024  # a seen.json.gz bigger than this is not read
MAX_DECOMPRESSED_BYTES = 64 * 1024 * 1024  # nor one that unpacks to more than this (a "gzip bomb", or damage)
MAX_SHA_LEN = 64  # a SHA-256 in hex
# What a write may produce (unpacked): always under the read limit, so a list this app wrote is never dropped on
# reading. Hashes (at most MAX_ENTRIES of MAX_SHA_LEN) always fit; addresses are added while the budget lasts.
WRITE_BUDGET_BYTES = 48 * 1024 * 1024

log = logging.getLogger(__name__)


class SeenSet:
    """What one run has seen. Added to from the event loop, written from a worker thread: the lock only
    guards the two sets."""

    def __init__(self) -> None:
        self.urls: set[str] = set()
        self.sha256: set[str] = set()
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()  # one write at a time: the ticker's and the final one share a .part file
        self._version = 0
        self._written = 0

    def add_urls(self, urls: Iterable[str]) -> None:
        with self._lock:
            for u in urls:
                if u[:4].lower() == "http" and len(u) <= MAX_URL_LEN and u not in self.urls and len(self.urls) < MAX_ENTRIES:
                    self.urls.add(u)
                    self._version += 1

    def add_sha(self, sha256: str) -> None:
        with self._lock:
            if len(sha256) <= MAX_SHA_LEN and sha256 not in self.sha256 and len(self.sha256) < MAX_ENTRIES:
                self.sha256.add(sha256)
                self._version += 1

    @property
    def dirty(self) -> bool:
        return self._version != self._written

    def write(self, folder: Path) -> None:
        """seen.json.gz in `folder`, atomically (written beside it, then put in place)."""
        with self._write_lock:  # taken before the snapshot: a later write always holds the newer state
            with self._lock:
                version = self._version
                urls, shas = sorted(self.urls), sorted(self.sha256)
            doc = {"version": VERSION, "urls": _fit(urls, shas), "sha256": shas}
            target = folder / SEEN_FILE
            tmp = folder / (SEEN_FILE + ".part")
            try:
                tmp.write_bytes(gzip.compress(json_bytes(doc), compresslevel=6, mtime=0))
                replace_retrying(tmp, target)
            except BaseException:
                _unlink_quietly(tmp)
                raise
            self._written = max(self._written, version)


def _fit(urls: list[str], shas: list[str]) -> list[str]:
    """The addresses that fit in WRITE_BUDGET_BYTES after the hashes (which are kept whole)."""
    # A list is written as its items with two characters after each, so its length is theirs plus two each: the usual
    # case, where everything fits, needs no look at every address.
    used = 64 + (len(json_bytes(shas)) if shas else 0)
    if used + len(json_bytes(urls)) <= WRITE_BUDGET_BYTES:
        return urls
    kept: list[str] = []
    for u in urls:
        used += len(json_bytes(u)) + 2
        if used > WRITE_BUDGET_BYTES:
            log.warning("seen list over its size budget: %d of %d addresses kept (all hashes kept)", len(kept), len(urls))
            break
        kept.append(u)
    return kept


def load_seen(folder: Path) -> tuple[set[str], set[str]] | None:
    """(addresses, hashes) a finished run saw; None when it has no seen.json.gz (a run from before 1.12.0)
    or the file cannot be read. Blocking: call it in a worker thread."""
    path = folder / SEEN_FILE
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        raw = path.read_bytes()
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)  # gzip framing; output is bounded as it is produced
        data = d.decompress(raw, MAX_DECOMPRESSED_BYTES + 1)
        if not d.eof and len(data) <= MAX_DECOMPRESSED_BYTES:
            return None  # cut short
        if d.eof and d.unused_data:
            log.warning("%s has data after its first gzip member; read as having no seen list", path)
            return None  # an extra member (or garbage) is never unpacked, so the size check could not cover it
        if len(data) > MAX_DECOMPRESSED_BYTES or d.unconsumed_tail:
            log.warning("%s unpacks to more than %d bytes; read as having no seen list", path, MAX_DECOMPRESSED_BYTES)
            return None
        doc = json.loads(data.decode("utf-8"))
    except (OSError, ValueError, EOFError, zlib.error):
        return None
    if not isinstance(doc, dict) or doc.get("version") != VERSION:
        return None
    urls = doc.get("urls")
    shas = doc.get("sha256")
    if (isinstance(urls, list) and len(urls) > MAX_ENTRIES) or (isinstance(shas, list) and len(shas) > MAX_ENTRIES):
        log.warning("%s lists more than %d entries; read as having no seen list", path, MAX_ENTRIES)
        return None
    return (
        {u for u in urls if isinstance(u, str)} if isinstance(urls, list) else set(),
        {h for h in shas if isinstance(h, str)} if isinstance(shas, list) else set(),
    )
