"""Database queries on a pool thread, for the parts of a page that may be slow on a big library.

Each query opens its own connection (a connection belongs to the thread that made it), so the window never
waits on it. Only the answer to the latest ``start`` is delivered: an older one that finishes later is dropped.
"""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from ..db import Database


class _Signals(QObject):
    done = Signal(int, object, bool)  # generation, result, failed


class _Job(QRunnable):
    def __init__(self, gen: int, path: str, fn: Callable[[Database], object], sig: _Signals):
        super().__init__()
        self.gen, self.path, self.fn, self.sig = gen, path, fn, sig

    def run(self):
        db = None
        try:
            db = Database(self.path, timeout=5)
            result, failed = self.fn(db), False
        except Exception:  # a busy or vanished library: the part of the page just stays as it was
            result, failed = None, True
        finally:
            if db is not None:
                try:
                    db.close()
                except Exception:
                    pass
        try:
            self.sig.done.emit(self.gen, result, failed)
        except RuntimeError:  # the window was destroyed meanwhile
            pass


class BackgroundQuery(QObject):
    """``start(fn, callback)`` runs ``fn(db)`` on a pool thread and then ``callback(result)`` on the GUI thread."""

    def __init__(self, parent, db_path: Callable[[], str]):
        super().__init__(parent)
        self._path = db_path
        self._gen = 0
        self._callback: Callable[[object], None] | None = None
        self._on_error: Callable[[], None] | None = None
        self._sig = _Signals(self)
        self._sig.done.connect(self._done)

    def start(self, fn: Callable[[Database], object], callback: Callable[[object], None],
              on_error: Callable[[], None] | None = None) -> None:
        """``on_error()`` runs (on the GUI thread) when this query itself failed, so the page can retry later."""
        self._gen += 1
        self._callback = callback
        self._on_error = on_error
        QThreadPool.globalInstance().start(_Job(self._gen, self._path(), fn, self._sig))

    def cancel(self) -> None:
        """Drop the answer to the query that is running, if any."""
        self._gen += 1

    def _done(self, gen: int, result, failed: bool) -> None:
        if gen != self._gen:
            return
        if failed:
            if self._on_error is not None:
                self._on_error()
        elif self._callback is not None:
            self._callback(result)
