"""The window's side of ``startcheck.py``: the drive and folder reading in the background, and its findings
as the lines the window shows.

One thread for each distro and user (and one for Windows), all under one time limit. A thread that is still
reading when the launcher exits is a daemon and holds nothing up.
"""
from __future__ import annotations

import threading
import time
from typing import Callable

from PySide6.QtCore import QObject, QTimer

from .. import startcheck
from ..model import Profile

# The most a reading takes. A start by hand and a Restart click block the window while they wait, at most as
# long as their RAM reading may; the others overlap it with longer readings or run in the background.
MANUAL_LIMIT = 6.0
UNATTENDED_LIMIT = 8.0
_GRACE = 0.5        # the reading ends this much earlier, so its partial answer is still taken
_POLL_MS = 50


def read_drives(requests: list, timeout_seconds: float) -> str:
    """The blocking reading (looked up when it runs, so tests can replace it)."""
    return startcheck.read_once(requests, timeout_seconds)


def spawn(work: Callable[[], None]) -> threading.Thread:
    thread = threading.Thread(target=work, name="rulz-drive-check", daemon=True)
    thread.start()
    return thread


class DriveReading:
    """A reading for (profile, catalog) pairs that has been started."""

    def __init__(self, items: list, limit: float, low_gb: int):
        self._low_gb = low_gb
        self._end = time.monotonic() + limit
        self._parts = []
        requests = [startcheck.request_for(profile, catalog) for profile, catalog in items]
        for batch in startcheck.group(requests):
            box: list[str] = []

            def work(batch=batch, box=box):
                try:
                    box.append(read_drives(batch, limit - _GRACE))
                except Exception:   # noqa: BLE001 - a failed reading says nothing
                    pass

            self._parts.append((batch, box, spawn(work)))

    def done(self) -> bool:
        return time.monotonic() >= self._end or not any(thread.is_alive() for _b, _x, thread in self._parts)

    def findings(self) -> dict[str, list]:
        """Profile id -> findings, for the configurations whose reading answered. Waits for what is still
        out, never past the limit."""
        result: dict[str, list] = {}
        for batch, box, thread in self._parts:
            thread.join(max(0.0, self._end - time.monotonic()))
            if box and box[0]:
                result.update(startcheck.findings(batch, box[0], self._low_gb))
        return result

    def when_done(self, parent: QObject, callback: Callable[[], None]) -> None:
        """Call ``callback`` once the answer is there or the time is up, without blocking."""
        if self.done():
            callback()
            return
        timer = QTimer(parent)
        timer.setInterval(_POLL_MS)

        def look():
            if self.done():
                timer.stop()
                timer.deleteLater()
                callback()

        timer.timeout.connect(look)
        timer.start()


def refusals(profile: Profile, found: list) -> list[str]:
    return [f"{profile.name}: {f.text}" for f in found if f.refusal]


def questions(profile: Profile, found: list) -> list[tuple[str, str]]:
    """(key, text) of each warning, for the "Start anyway?" box."""
    return [(f"drive-check:{profile.id}:{f.key}", f"{profile.name}: {f.text}") for f in found if not f.refusal]


def warnings(found: list) -> list[str]:
    """The warnings for the server's own log."""
    return [f.text for f in found if not f.refusal]
