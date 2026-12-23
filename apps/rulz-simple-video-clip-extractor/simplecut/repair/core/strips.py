"""Rows of one picture worked on by several threads (Clip Extractor addition).

numpy leaves Python's lock while it computes but uses one core, so work on independent rows is cut
into strips that a few shared threads take. The window, an export and a frame PNG may all use them at once.
"""
from __future__ import annotations

import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

ROWS = 64           # rows per strip: its temporaries stay in the processor's cache
MAX_WORKERS = 8

_pool: ThreadPoolExecutor | None = None
_pool_lock = threading.Lock()


def _shared_pool() -> ThreadPoolExecutor:
    """The threads, started on first use (starting the app costs nothing)."""
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(min(os.cpu_count() or 1, MAX_WORKERS), thread_name_prefix="repair-rows")
        return _pool


def each_strip(work: Callable[[int, int], None], start: int, end: int) -> None:
    """work(y0, y1) for every strip of the rows start..end; returns when all are done. An error in
    one is raised here. `work` must write to its own rows only, and must not call each_strip itself."""
    strips = [(y, min(y + ROWS, end)) for y in range(start, end, ROWS)]
    if len(strips) < 2 or (os.cpu_count() or 1) < 2:
        for y0, y1 in strips:
            work(y0, y1)
        return
    pool = _shared_pool()
    futures, here = [], []
    for s in strips:
        try:
            futures.append(pool.submit(work, *s))
        except RuntimeError:      # (Python is shutting down and takes no more work)
            here.append(s)
    try:
        for y0, y1 in here:
            work(y0, y1)
    finally:
        errors = [e for f in futures if (e := f.exception()) is not None]   # (waits for each)
    if errors:
        raise errors[0]
