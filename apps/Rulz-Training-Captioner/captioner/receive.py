"""Receiving from Send to (docs/send-to-contract.md): what other RulZ apps hand over is taken from the inbox at once,
on threads of their own, and shown by the window when nothing is in the way.

Nothing here touches Qt. A look at the inbox runs on its own daemon thread and leaves its result in a list that the
window reads on its own thread, so:
- a look that is stuck (a dead or slow drive: poll() checks that the paths exist) never holds up the next one, and the
  second hand-over is taken within the 8 seconds the launcher waits for it;
- closing the window never waits for a stuck look for more than about a second, there is no signal to an object that is
  already deleted, and a thread that is still stuck does not keep the process alive (it is a daemon thread)."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import rulz_sendto

APP_ID = "training-captioner"
MAX_LOOKS = 8  # looks running at once: more than this are only stuck ones, and each one holds a file it took
CLOSE_WAIT = 1.0  # seconds the window waits for running looks when it closes, at most


@dataclass
class Incoming:
    """One hand-over, ready to show: the folder to add, or why there is nothing to add."""
    who: str  # the sender's name
    folder: str | None = None
    problem: str | None = None  # a sentence for the user when the hand-over cannot be used
    background: bool = False  # sent by an app a coding agent is testing (RULZ_BACKGROUND): do not come forward


def incoming_from(arrival: rulz_sendto.Arrival) -> Incoming:
    who = rulz_sendto.display_name(arrival.sender)
    request = arrival.request
    if request is None or request.kind != "folder" or not request.paths:
        return Incoming(who, problem=arrival.problem or f"{who} sent something that cannot be used.")
    return Incoming(who, folder=str(Path(request.paths[0])), background=request.background)


class Receiver:
    """Looks in the inbox when asked (`look`, from the window's 2-second timer) and keeps what it took until the window
    asks for it (`take`). `poll` is rulz_sendto.poll unless a test gives its own."""

    def __init__(self, poll: Callable[[str], list] | None = None):
        self._poll = poll or (lambda app_id: rulz_sendto.poll(app_id))
        self._lock = threading.Lock()
        self._done: list[Incoming] = []
        self._threads: list[threading.Thread] = []
        self._closed = False

    def look(self) -> bool:
        """Start one look at the inbox on a thread of its own. False when closed or when too many looks are stuck."""
        with self._lock:
            if self._closed:
                return False
            self._threads = [t for t in self._threads if t.is_alive()]
            if len(self._threads) >= MAX_LOOKS:
                return False
            t = threading.Thread(target=self._run, name="send-to-look", daemon=True)
            self._threads.append(t)
        t.start()
        return True

    def _run(self):
        out: list[Incoming] = []
        try:
            for arrival in self._poll(APP_ID):
                try:
                    out.append(incoming_from(arrival))
                except Exception:  # noqa: BLE001 - one bad hand-over never hides the others
                    who = rulz_sendto.display_name(getattr(arrival, "sender", None))
                    out.append(Incoming(who, problem=f"{who} sent something that cannot be used."))
        except Exception:  # noqa: BLE001
            pass
        if out:
            with self._lock:
                if not self._closed:  # the window is gone: nobody to show it to
                    self._done.extend(out)

    def take(self) -> list[Incoming]:
        """What the looks have taken since the last call, oldest first."""
        with self._lock:
            out, self._done = self._done, []
        return out

    def running(self) -> int:
        with self._lock:
            return sum(1 for t in self._threads if t.is_alive())

    def close(self, wait: float = CLOSE_WAIT) -> int:
        """Stop taking and showing. Waits for the running looks for `wait` seconds in all, no longer. Returns how many
        are still running (they end by themselves, and their result is dropped)."""
        with self._lock:
            self._closed = True
            self._done = []
            threads = list(self._threads)
        end = time.monotonic() + max(0.0, wait)
        for t in threads:
            left = end - time.monotonic()
            if left <= 0:
                break
            t.join(left)
        return sum(1 for t in threads if t.is_alive())
