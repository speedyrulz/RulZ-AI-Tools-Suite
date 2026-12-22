"""When has a server been idle long enough to stop? Pure logic, no Qt.

The window feeds each status reading in; the tracker says "warn" once a minute before the
stop and "stop" at the limit. A server whose state is unknown (no reading) or that stopped
answering is never counted as idle, so a stuck server is never stopped as if it were done.
"""
from __future__ import annotations

import time
from typing import Callable

WARN_LEAD_SECONDS = 60.0


class _Track:
    def __init__(self, minutes: int, now: float):
        self.limit = max(1, int(minutes)) * 60.0
        self.idle_since = now
        self.seen = False       # no reading yet: the idle clock starts at the first one
        self.warned = False
        self.stopped = False


class IdleTracker:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._tracks: dict[str, _Track] = {}

    def start(self, profile_id: str, minutes: int) -> None:
        """Begin tracking (call when the server is ready). The idle time starts at zero here."""
        self._tracks[profile_id] = _Track(minutes, self._clock())

    def stop(self, profile_id: str) -> None:
        self._tracks.pop(profile_id, None)

    def tracked(self, profile_id: str) -> bool:
        return profile_id in self._tracks

    def idle_seconds(self, profile_id: str) -> float | None:
        t = self._tracks.get(profile_id)
        if t is None:
            return None
        return max(0.0, self._clock() - t.idle_since)

    def update(self, profile_id: str, status, responding: bool) -> str | None:
        """``"warn"`` once near the limit, ``"stop"`` once at it, else None."""
        t = self._tracks.get(profile_id)
        if t is None or t.stopped:
            return None
        now = self._clock()
        if status is None or not responding or status.busy or not t.seen:
            # Busy, unknown, or the first reading: the idle time starts again from here, so time
            # without readings (before the first one, or a failed round) never counts as idle.
            t.idle_since = now
            t.warned = False
            t.seen = t.seen or (status is not None and responding)
            return None
        idle = now - t.idle_since
        if t.limit > WARN_LEAD_SECONDS and not t.warned and idle >= t.limit + WARN_LEAD_SECONDS:
            # Far past the limit without a warning: the PC slept. Warn now and give the full minute.
            t.warned = True
            t.idle_since = now - (t.limit - WARN_LEAD_SECONDS)
            return "warn"
        if idle >= t.limit:
            t.stopped = True
            return "stop"
        if t.limit > WARN_LEAD_SECONDS and not t.warned and idle >= t.limit - WARN_LEAD_SECONDS:
            t.warned = True
            return "warn"
        return None
