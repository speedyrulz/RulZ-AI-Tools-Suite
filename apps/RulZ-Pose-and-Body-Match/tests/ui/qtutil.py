"""Small helpers shared by the UI tests."""

from __future__ import annotations

import time


def pump(qapp, predicate, timeout: float = 20.0, what: str = "the condition") -> None:
    """Run the Qt event loop (the host's replies arrive through it) until `predicate()`."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError(f"timed out waiting for {what}")


def settle(qapp, seconds: float = 0.3) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.005)
