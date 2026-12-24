"""Receiving from Send to (docs/send-to-contract.md). Two kinds of work, on threads of their own, so that taking never
waits for listing: a look in the inbox every 2 s (take, read, delete: also while a save runs or a dialog is open, or the
launcher, finding the hand-over untaken after 8 s, would open a second window), and one lister that turns what was taken
into pictures to add, in the order taken (a folder is listed, which can take long). The result is added to the window on
the GUI thread when nothing is in the way. The threads are daemon threads: one stuck on a dead drive neither keeps the
app from closing nor, once stopped, touches anything that is gone."""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, Signal

from .. import imageio, rulz_sendto

APP_ID = "image-preparer"
ADD_CHUNK = 500  # pictures added to the window per turn of its event loop: a big folder never freezes it
LOOK_PATIENCE = 4.0  # seconds a look may run (poll checks every listed path: slow on a sleeping drive) before another starts
MAX_LOOKS = 3  # looks running at once, at most
CLOSE_WAIT = 1.0  # seconds closing waits for the threads in all


@dataclass
class Incoming:
    """One hand-over, ready to show: the pictures to add (already listed), or why there is nothing to add."""
    who: str  # the sender's name
    paths: list[Path] = field(default_factory=list)
    unopenable: dict[str, int] = field(default_factory=dict)  # file type -> how many this app cannot open
    missing: int = 0  # listed pictures that were gone when the hand-over was read
    problem: str | None = None  # a sentence for the user when the hand-over cannot be used
    folder: bool = False  # a folder was handed over, so "no pictures" means an empty folder
    background: bool = False  # sent by an app a coding agent is testing (RULZ_BACKGROUND): do not come forward


def _unreadable(folder: Path) -> bool:
    """True when the folder itself cannot be opened (it is gone, or no permission). Asked only when the listing found
    nothing, so a folder with pictures costs no extra look."""
    try:
        with os.scandir(folder):
            return False
    except OSError:
        return True


def incoming_from(arrival: rulz_sendto.Arrival, list_folder: Callable[[Path], list[Path]]) -> Incoming:
    """A taken hand-over as something to show. `list_folder` lists the pictures in a folder and its subfolders."""
    who = rulz_sendto.display_name(arrival.sender)
    request = arrival.request
    if request is None:
        return Incoming(who, problem=arrival.problem or f"{who} sent something that cannot be used.")
    if request.kind == "folder":
        folder = Path(request.paths[0])
        found = sorted(list_folder(folder))
        if not found and _unreadable(folder):  # the listing says "nothing" for a folder it could not open, too
            return Incoming(who, problem=f"The folder {who} sent could not be read: {folder}",
                            background=request.background)
        return Incoming(who, found, {}, arrival.missing, None, True, request.background)
    paths: list[Path] = []
    unopenable: dict[str, int] = {}
    for text in request.paths:
        if imageio.is_image(text):
            paths.append(Path(text))
        else:  # heic, avif, gif, jxl: in the contract's list, but not something this app decodes
            ext = Path(text).suffix.lower()
            unopenable[ext] = unopenable.get(ext, 0) + 1
    return Incoming(who, paths, unopenable, arrival.missing, background=request.background)


class Intake(QObject):
    """The inbox's two workers. `listed` carries one `Incoming` at a time, in the order the hand-overs were taken. It has
    no parent and nothing deletes it while a thread holds it, so a worker that wakes up after the window is gone has
    nothing to crash on: after `stop()` it emits nothing at all."""

    listed = Signal(object)

    def __init__(self, list_folder: Callable[[Path, threading.Event], list[Path]]):
        super().__init__()
        self._list_folder = list_folder
        self._stop = threading.Event()
        self._lock = threading.Condition()
        self._looks: list[float] = []  # start times (monotonic) of the looks running now
        self._queue: deque = deque()  # taken hand-overs waiting to be listed
        self._now: rulz_sendto.Arrival | None = None  # the one being listed
        self._said: list[Incoming] = []  # listed, but not heard by the window yet
        self._threads: list[threading.Thread] = []
        self._lister: threading.Thread | None = None

    # -- looking ----------------------------------------------------------------------------------------
    def look(self) -> bool:
        """Start a look in the inbox unless one is running; one that has run for more than LOOK_PATIENCE seconds does
        not hold the next back (at most MAX_LOOKS together). Never waits. Whether a look was started."""
        with self._lock:
            now = time.monotonic()
            if self._stop.is_set() or len(self._looks) >= MAX_LOOKS or (self._looks and now - self._looks[-1] < LOOK_PATIENCE):
                return False
            self._looks.append(now)
            self._spawn(self._look, now)
        return True

    def _look(self, started: float):
        try:
            arrivals = rulz_sendto.poll(APP_ID)  # takes at once (rename); two looks never take the same file
            if arrivals:
                self._submit(arrivals)
        except Exception:  # noqa: BLE001 - poll does not raise; whatever else does must not end the thread loudly
            pass
        finally:
            with self._lock:
                if started in self._looks:
                    self._looks.remove(started)

    @property
    def looking(self) -> int:
        with self._lock:
            return len(self._looks)

    # -- listing ----------------------------------------------------------------------------------------
    def _submit(self, arrivals):
        with self._lock:
            self._queue.extend(arrivals)  # also while stopping: see unheard()
            if self._stop.is_set():
                return
            if self._lister is None or not self._lister.is_alive():
                self._lister = self._spawn(self._list_loop)
            self._lock.notify_all()

    @property
    def waiting(self) -> int:
        with self._lock:
            return len(self._queue)

    def _list_loop(self):
        while True:
            with self._lock:
                while not self._queue and not self._stop.is_set():
                    self._lock.wait(1.0)
                if self._stop.is_set():
                    return
                arrival = self._now = self._queue.popleft()
            try:
                inc = incoming_from(arrival, lambda folder: self._list_folder(folder, self._stop))
            except Exception:  # noqa: BLE001 - one bad hand-over never hides the others
                who = rulz_sendto.display_name(arrival.sender)
                inc = Incoming(who, problem=f"{who} sent something that cannot be used.")
            with self._lock:
                if self._stop.is_set():
                    return  # the window is closing: nothing to show it to (unheard() has what `_now` holds)
                self._now = None
                self._said.append(inc)
            try:
                self.listed.emit(inc)
            except RuntimeError:  # the C++ side is gone
                return

    def heard(self, inc: Incoming):
        """The window has got what `listed` carried."""
        with self._lock:
            self._said = [x for x in self._said if x is not inc]

    def unheard(self) -> list[Path]:
        """After stop(): the pictures that were taken but never reached the window, in the order taken. A folder that
        was not listed yet has none: listing it would mean waiting for its disk."""
        with self._lock:
            paths = [p for inc in self._said if not inc.problem for p in inc.paths]
            for arrival in ([self._now] if self._now is not None else []) + list(self._queue):
                if arrival.request is not None and arrival.request.kind == "pictures":
                    paths += [Path(p) for p in arrival.request.paths if imageio.is_image(p)]
        return paths

    # -- stopping ---------------------------------------------------------------------------------------
    def _spawn(self, target, *args) -> threading.Thread:
        t = threading.Thread(target=target, args=args, daemon=True, name="rulz-send-to")
        self._threads = [x for x in self._threads if x.is_alive()] + [t]
        t.start()
        return t

    def stop(self, wait: float = CLOSE_WAIT) -> bool:
        """Tell the workers to stop (they check between files and folders), list no more, and wait at most `wait`
        seconds in all for them. A worker still stuck then (a disconnected drive) is left behind: it is a daemon thread
        that emits nothing, so it neither crashes the app nor keeps the process alive. Whether all of them ended."""
        with self._lock:
            self._stop.set()
            self._lock.notify_all()
            threads = list(self._threads)
        end = time.monotonic() + wait
        for t in threads:
            t.join(max(0.0, end - time.monotonic()))
        return not any(t.is_alive() for t in threads)


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def message(inc: Incoming, added: int) -> str:
    """The sentence for the status bar once a hand-over's pictures have been added."""
    if inc.folder and not inc.paths:
        text = f"There were no pictures in the folder {inc.who} sent"
    elif added:
        text = f"Added {plural(added, 'picture')} from {inc.who}"
    else:
        text = f"No new pictures from {inc.who}"
    notes = []
    already = len(inc.paths) - added
    if already > 0:
        notes.append(f"{already} already in the list")
    opened_not = sum(inc.unopenable.values())
    if opened_not:
        notes.append(f"{opened_not} could not be opened here: {', '.join(sorted(inc.unopenable))} not supported")
    if inc.missing:
        notes.append(f"{inc.missing} not found")
    return text + (f" ({'; '.join(notes)})" if notes else "")
