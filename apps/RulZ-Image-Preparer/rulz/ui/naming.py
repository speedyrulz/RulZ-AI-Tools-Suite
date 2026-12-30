"""What has to be known of the pictures before names for the saved files are chosen: which HEIC and AVIF pictures, and
which named .jpg that are something else, have transparency, as these become PNG and the others JPG. Most of it came with
the thumbnails (ThumbLoad). Before every save the files are looked at again, off the GUI thread: one can have changed, or
its thumbnail not be loaded yet."""
from __future__ import annotations

import threading

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QProgressDialog

from .. import batch
from ..session import file_stamp
from .controls import hide_bar_text, percent_text
from .workers import ImageItem

THREADS = 4  # most of the work is waiting for the disk
AT_ONCE = 0.2  # seconds: a look that takes longer shows its progress
TICK_MS = 50


class PngLook:
    """Looks at pictures on threads of its own. Daemon threads, as in filecheck.py: one stuck on a drive that has just
    gone is left behind by Cancel, and holds up neither the window nor closing it. The window asks how far they are, so
    nothing of Qt is shared with a thread that may outlive it."""

    def __init__(self, items: list[ImageItem]):
        self.found: set[ImageItem] = set()  # those that become PNG
        self.done = 0  # pictures looked at so far
        self.finished = threading.Event()  # every picture was looked at
        self._lock = threading.Lock()
        self._again = threading.Lock()  # held by the one thread that tries a picture a second time
        self._total = len(items)
        self._waiting = iter(items)
        self._cancel = False

    def start(self) -> None:
        if not self._total:
            self.finished.set()
        for _ in range(min(THREADS, self._total)):
            threading.Thread(target=self._run, daemon=True, name="rulz-png-look").start()

    def cancel(self) -> None:
        self._cancel = True

    def _run(self) -> None:
        while not self._cancel:
            with self._lock:
                it = next(self._waiting, None)
            if it is None:
                return
            png = self._look(it)
            with self._lock:
                if png:
                    self.found.add(it)
                self.done += 1
                if self.done == self._total:
                    self.finished.set()

    def _look(self, it: ImageItem) -> bool:
        stamp = file_stamp(it.path)
        if stamp is None:  # gone just now: saving it says so
            return False
        known = it.as_png
        if known is not None and known[0] == stamp:
            return known[1]
        try:
            try:
                return batch.becomes_png(it.path, it.path.name)
            except (MemoryError, OSError):  # too many at once, or a file in use for a moment: once more, alone
                with self._again:
                    return batch.becomes_png(it.path, it.path.name)
        except Exception:  # noqa: BLE001 - it can't be read: saving it says why, and writes nothing
            return False


def saved_as_png(parent, title: str, items: list[ImageItem]) -> set[ImageItem] | None:
    """Those of `items` that are saved as PNG for their transparency, whatever the File types choice; None when the user
    cancelled. Only for pictures whose files are there as far as is known. When it takes long, a window with the
    progress keeps the user from changing anything meanwhile; the app ending counts as Cancel."""
    look = PngLook(items)
    look.start()
    if look.finished.wait(AT_ONCE):
        return look.found
    dlg = QProgressDialog("Looking at the pictures…", "Cancel", 0, len(items), parent)
    dlg.setWindowTitle(title)
    dlg.setWindowModality(Qt.WindowModal)
    dlg.setMinimumWidth(420)
    dlg.setAutoReset(False)
    hide_bar_text(dlg)
    dlg.canceled.connect(look.cancel)

    def tick():
        dlg.setValue(look.done)
        dlg.setLabelText(f"Looking at the pictures…{percent_text(look.done, len(items))}")
        if look.finished.is_set():
            dlg.accept()

    timer = QTimer(dlg, interval=TICK_MS, timeout=tick)
    timer.start()
    done = dlg.exec() == QProgressDialog.Accepted
    timer.stop()
    look.cancel()
    dlg.deleteLater()
    return look.found if done else None
