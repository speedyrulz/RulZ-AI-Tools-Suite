"""Asking the disk about many files."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")

_BLOCK = 64  # files looked at one after the other before the time is checked
_SLOW_S = 0.00025  # per file: a local disk is well below this, a network drive above it
_THREADS = 16
_PART = 16  # files per job of a thread


def map_files(ask: Callable[[str], T], paths: Sequence[str]) -> list[T]:
    """``[ask(p) for p in paths]``, where each call waits for the disk.

    On a fast disk the calls are made here, one by one: threads would only cost time. As soon as
    two blocks in a row are slow, as on a network drive where each call is a round trip, the rest is
    shared between threads. The order is kept, and an exception of ``ask`` is raised here.
    """
    out: list[T] = []
    slow = 0  # slow blocks in a row: one alone may be a moment the PC was busy
    while len(out) < len(paths):
        block = paths[len(out):len(out) + _BLOCK]
        started = time.perf_counter()
        out.extend([ask(p) for p in block])
        slow = slow + 1 if time.perf_counter() - started > _SLOW_S * len(block) else 0
        if slow == 2:
            break
    rest = paths[len(out):]
    if rest:
        # In small parts: one job per file would cost more than a fast disk's answer, which is what
        # follows when a busy moment was taken for a slow drive.
        parts = [rest[i:i + _PART] for i in range(0, len(rest), _PART)]
        with ThreadPoolExecutor(min(_THREADS, len(parts)), thread_name_prefix="posematch-stat") as pool:
            for answers in pool.map(lambda part: [ask(p) for p in part], parts):
                out.extend(answers)
    return out
