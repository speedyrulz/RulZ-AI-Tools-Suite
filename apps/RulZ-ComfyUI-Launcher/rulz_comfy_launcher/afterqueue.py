"""Is a server rendering, and what waits until its queue is done? Pure logic, no Qt.

``BusyTracker`` remembers whether each server was busy at its last reading. A server that stops answering
keeps that answer: ComfyUI often does not answer while it loads a model, and that must never count as idle.

``AfterQueue`` holds the stops and restarts that wait for a queue, at most one for each server, and says when
the queue counts as done: at least two idle readings in a row, the last one at least 15 seconds after the
first, because auto-queue leaves short gaps between jobs. The window takes one more fresh reading right
before it really stops the server.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

DONE_READINGS = 2
DONE_SECONDS = 15.0

STOP = "stop"
RESTART = "restart"


class _Busy:
    def __init__(self, busy: bool, now: float):
        self.busy = busy
        self.seen_busy = busy
        self.answered_at = now


class BusyTracker:
    """The last known answer of each running server. ``ended`` forgets a server when its run ends."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._servers: dict[str, _Busy] = {}

    def reading(self, server_id: str, busy: bool) -> None:
        now = self._clock()
        server = self._servers.get(server_id)
        if server is None:
            self._servers[server_id] = _Busy(bool(busy), now)
            return
        server.busy = bool(busy)
        server.seen_busy = server.seen_busy or server.busy
        server.answered_at = now

    def ended(self, server_id: str) -> None:
        self._servers.pop(server_id, None)

    def busy(self, server_id: str) -> bool:
        """Busy at the last reading that was answered."""
        server = self._servers.get(server_id)
        return server is not None and server.busy

    def seen_busy(self, server_id: str) -> bool:
        """Busy at any reading of this run."""
        server = self._servers.get(server_id)
        return server is not None and server.seen_busy

    def busy_ids(self) -> list[str]:
        return [server_id for server_id, server in self._servers.items() if server.busy]

    def silent_seconds(self, server_id: str) -> float:
        """How long ago the server last answered (0 for one that is not known)."""
        server = self._servers.get(server_id)
        return max(0.0, self._clock() - server.answered_at) if server is not None else 0.0


def count_reading(item, busy: bool | None, now: float) -> None:
    """Take one reading (None: it failed) into ``item``'s ``idle_count`` and ``idle_since``."""
    if busy is not False:
        item.idle_count = 0
        return
    if item.idle_count == 0:
        item.idle_since = now
    item.idle_count += 1


def queue_done(item, now: float) -> bool:
    """The queue counts as done: enough idle readings in a row, far enough apart."""
    return item.idle_count >= DONE_READINGS and now - item.idle_since >= DONE_SECONDS


@dataclass(eq=False)   # compared by identity: a new request is never mistaken for the one it replaced
class Deferred:
    """One stop or restart that waits until a server's queue is done."""
    kind: str
    payload: Any = None      # for a restart: what it needs, as it was at the click
    asked_at: datetime = field(default_factory=datetime.now)
    checking: bool = False   # the last fresh reading before it is carried out is on its way
    idle_count: int = 0
    idle_since: float = 0.0

    def short_text(self) -> str:
        return ("Restarts" if self.kind == RESTART else "Stops") + " when the queue is done"

    def text(self, now: datetime | None = None) -> str:
        """With, for a restart, the time of the settings it uses."""
        if self.kind != RESTART:
            return self.short_text()
        return f"{self.short_text()}, with the settings from {self.asked_text(now)}"

    def asked_text(self, now: datetime | None = None) -> str:
        today = (now or datetime.now()).date()
        return self.asked_at.strftime("%H:%M" if self.asked_at.date() == today else "%Y-%m-%d %H:%M")


class AfterQueue:
    def __init__(self, clock: Callable[[], float] = time.monotonic,
                 wall_clock: Callable[[], datetime] = datetime.now):
        self._clock = clock
        self._wall_clock = wall_clock
        self._items: dict[str, Deferred] = {}

    def arm(self, server_id: str, kind: str, payload: Any = None) -> Deferred:
        """Wait for this server's queue. Replaces what was waiting for it; idle readings count from now."""
        item = Deferred(kind, payload, self._wall_clock())
        self._items[server_id] = item
        return item

    def get(self, server_id: str) -> Deferred | None:
        return self._items.get(server_id)

    def pop(self, server_id: str) -> Deferred | None:
        return self._items.pop(server_id, None)

    def ids(self) -> list[str]:
        return list(self._items)

    def reading(self, server_id: str, busy: bool | None) -> bool:
        """Take in one reading (None: it failed). True when the queue counts as done."""
        item = self._items.get(server_id)
        if item is None:
            return False
        count_reading(item, busy, self._clock())
        return self.due(server_id)

    def due(self, server_id: str) -> bool:
        item = self._items.get(server_id)
        return item is not None and queue_done(item, self._clock())
