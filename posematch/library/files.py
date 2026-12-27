"""Asking the disk about many files."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")

_BLOCK = 64  # files looked at one after the other before the time is checked
_SLOW_S = 0.00025  # per file: a local disk is well below this, a network drive above it
_THREADS = 16
_PART = 16  # files a thread takes at a time


def with_tick(ask: Callable[[str], T], tick: Callable[[], None], every: int = 32) -> Callable[[str], T]:
    """``ask`` for ``map_files``, with ``tick`` called before every few files. Only on the thread that
    calls this: never from a helper thread. An exception of ``tick`` ends the asking."""
    caller, asked = threading.get_ident(), 0

    def ticking(path: str) -> T:
        nonlocal asked
        if threading.get_ident() == caller:
            if asked % every == 0:
                tick()
            asked += 1
        return ask(path)

    return ticking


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
        out.extend(_shared(ask, rest))
    return out


def _shared(ask: Callable[[str], T], paths: Sequence[str]) -> list[T]:
    """The answers from several threads, this one included, so it also works when none can be
    started. They are daemon threads and take one small part at a time (not a thread pool, whose
    queue Python finishes before the process may end): the app can close while a drive hangs."""
    starts = range(0, len(paths), _PART)
    answers: list[list[T]] = [[] for _ in starts]
    errors: dict[int, BaseException] = {}
    todo, lock = iter(enumerate(starts)), threading.Lock()

    def work() -> None:
        while not errors:
            with lock:
                part = next(todo, None)
            if part is None:
                return
            number, start = part
            try:
                answers[number] = [ask(p) for p in paths[start:start + _PART]]
            except BaseException as exc:  # noqa: BLE001 - raised by the thread that asked for it all
                errors[number] = exc

    helpers = []
    for _ in range(min(_THREADS, len(starts)) - 1):
        helper = threading.Thread(target=work, name="posematch-stat", daemon=True)
        try:
            helper.start()
        except RuntimeError:  # no more threads: go on with the ones there are
            break
        helpers.append(helper)
    work()
    for helper in helpers:
        helper.join()
    if errors:
        raise errors[min(errors)]
    return [answer for part in answers for answer in part]
