"""Looking whether the remembered pictures are still there, off the GUI thread. A disconnected network drive can hold a
look at one file for a minute, so every drive or share has a thread of its own, which holds up neither the others, nor
the window, nor closing it (they are daemon threads that say nothing once stopped, like those in receive.py)."""
from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

from PySide6.QtCore import QObject, Signal

from ..session import file_stamp, plain_key
from .workers import path_key

SLOW = 2.0  # seconds: a file not found after longer than this may mean that its whole drive doesn't answer


def root_of(path: str) -> str:
    """The drive or network share a path is on ("" where there are no drives)."""
    return os.path.normcase(os.path.splitdrive(os.path.abspath(path))[0])


def _answers(root: str) -> bool:
    try:
        os.stat(os.path.join(root, os.sep))
        return True
    except OSError:
        return False


class FileChecks(QObject):
    """Looks at files. Pictures are known here by their key only, so one that was taken off the list isn't kept alive by
    a look that hangs. `ready` says that there are results to `take()`: once, however many come in until then."""

    ready = Signal()

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._waiting: dict[str, OrderedDict[str, str]] = {}  # drive or share -> {key: path} still to look at
        self._running: set[str] = set()  # drives and shares that have a thread now
        self._results: list[tuple[str, tuple[int, int] | None, str | None]] = []
        self._told = False
        self._stopped = False

    def look(self, pictures: Iterable[tuple[str, str]]) -> None:
        """Have a look at these (key, path). Never waits. One that is waiting already isn't added again."""
        with self._lock:
            if self._stopped:
                return
            for key, path in pictures:
                self._waiting.setdefault(root_of(path), OrderedDict())[key] = path
            start = [root for root in self._waiting if root not in self._running]
            self._running.update(start)
        for root in start:
            try:
                threading.Thread(target=self._run, args=(root,), daemon=True, name="rulz-file-check").start()
            except RuntimeError:  # no more threads to be had: the next look tries again
                with self._lock:
                    self._running.discard(root)

    def forget(self) -> None:
        """Drop what waits: the list was cleared."""
        with self._lock:
            self._waiting.clear()
            self._results.clear()

    def take(self) -> list[tuple[str, tuple[int, int] | None, str | None]]:
        """What was found since the last call: (key, the file's stamp or None when it isn't there, the key with links
        followed when that is another one)."""
        with self._lock:
            results, self._results, self._told = self._results, [], False
        return results

    def stop(self) -> None:
        """No more looks, and nothing is told any more. A look that hangs is left behind."""
        with self._lock:
            self._stopped = True
            self._waiting.clear()
            self._results.clear()

    def _run(self, root: str) -> None:
        folders: dict = {}  # path_key's: each folder is resolved and listed once
        while True:
            with self._lock:
                todo = self._waiting.get(root)
                if self._stopped or not todo:
                    self._waiting.pop(root, None)
                    self._running.discard(root)
                    return
                key, path = todo.popitem(last=False)
            began = time.monotonic()
            stamp, real = file_stamp(path), None
            if stamp is not None and key == plain_key(path):
                # Worked out without the disk (a picture that was still waiting to be added when the window closed),
                # or a path without links. Followed now, so that one file isn't in the list twice.
                try:
                    real = path_key(Path(path), folders)
                except (OSError, RuntimeError, ValueError):
                    pass
            found = [(key, stamp, real if real != key else None)]
            if stamp is None and time.monotonic() - began > SLOW and not _answers(root):
                with self._lock:  # the drive is gone: asking for each of its pictures would take hours
                    found += [(k, None, None) for k in self._waiting.pop(root, ())]
            with self._lock:
                if self._stopped:
                    continue
                self._results += found
                tell, self._told = not self._told, True
            if tell:
                try:
                    self.ready.emit()
                except RuntimeError:  # the C++ side is gone
                    return
