"""The "Open folder" button and its menu. The rules are in folders.py.

Looking for a folder never blocks the window: WSL is asked in its own process, and a Windows folder (which
may be on a network share) is looked at in a thread. The launcher does not wait for either when it exits."""
from __future__ import annotations

import os
import threading
from typing import Callable

from PySide6.QtCore import QObject, QPoint, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QMenu, QPushButton, QWidget

from .. import folders, wsl
from ..model import Profile
from ..options import Catalog
from . import theme

WSL_TIMEOUT_MS = 30000       # WSL may have to start first
WINDOWS_TIMEOUT_MS = 20000   # a network share that does not answer


def open_in_explorer(path: str) -> bool:
    """``path`` ends in a backslash (folders.as_folder), so only a folder can be opened."""
    return QDesktopServices.openUrl(QUrl.fromLocalFile(path))


class FolderOpener(QObject):
    """``context`` gives (profile id, settings, option list, distro) of the selected configuration, or None;
    ``say(text, milliseconds)`` writes to the status bar."""

    _looked = Signal(int, bool)   # from the thread: request number, is it a folder

    def __init__(self, context: Callable[[], tuple[str, Profile, Catalog, str] | None],
                 say: Callable[[str, int], None], parent: QWidget):
        super().__init__(parent)
        self._context, self._say = context, say
        self.run_wsl = wsl.run_bash               # replaced by tests
        self.open_path = open_in_explorer
        self.is_dir = os.path.isdir
        self._number = 0
        self._busy: tuple[str, str] | None = None   # (profile id, kind) being looked for
        self._pending: tuple[str, str] = ("", "")   # (kind, Windows path) of the thread's request
        self._closed = False
        self._looked.connect(self._on_looked, Qt.ConnectionType.QueuedConnection)

        self.button = QPushButton("Open folder")
        self.button.setProperty("controlSize", "sm")
        self.button.setLayoutDirection(Qt.LayoutDirection.RightToLeft)   # the arrow after the words
        theme.set_icon(self.button, "chevron-down", "muted", 16)
        self.button.setToolTip("Open a folder of this configuration")
        self.menu = QMenu(self.button)
        self.actions = {}
        for kind, label in folders.LABELS.items():
            action = self.menu.addAction(label)
            action.triggered.connect(lambda _=False, kind=kind: self.open(kind))
            self.actions[kind] = action
        self.button.clicked.connect(self._show_menu)

    def _show_menu(self):
        self.menu.popup(self.button.mapToGlobal(QPoint(0, self.button.height() + 2)))

    def close(self) -> None:
        """The launcher exits: answers that still come are ignored."""
        self._closed = True

    def open(self, kind: str) -> None:
        context = self._context()
        if context is None or self._closed:
            return
        profile_id, profile, catalog, distro = context
        if self._busy == (profile_id, kind):
            return   # asked already
        self._busy = (profile_id, kind)
        self._number += 1
        number = self._number
        what = folders.LABELS[kind]
        self._say(f"Looking for the {what} folder ...", 0)
        if profile.is_windows:
            path = folders.windows_path(profile, catalog, kind)
            if not path:
                self._finish(number, folders.Answer(error="The ComfyUI folder is empty."))
                return
            self._pending = (kind, path)
            is_dir, looked = self.is_dir, self._looked

            def look():
                try:
                    found = bool(is_dir(path))
                    looked.emit(number, found)
                except (OSError, ValueError, RuntimeError):   # RuntimeError: the window is gone
                    pass

            threading.Thread(target=look, name="rulz-folder", daemon=True).start()
            QTimer.singleShot(WINDOWS_TIMEOUT_MS, self, lambda: self._finish(number, folders.Answer(
                error=f"The {what} folder did not answer: {path}")))
            return
        cmd = self.run_wsl(folders.wsl_script(profile, catalog, kind), distro, profile.user,
                           timeout_ms=WSL_TIMEOUT_MS, parent=self)
        cmd.finished.connect(lambda code, out, err: self._finish(number, folders.parse_answer(kind, code, out, err)))

    def _on_looked(self, number: int, found: bool) -> None:
        kind, path = self._pending
        self._finish(number, folders.Answer(path=path) if found else
                     folders.Answer(error=f"The {folders.LABELS[kind]} folder does not exist: {path}"))

    def _finish(self, number: int, answer: folders.Answer) -> None:
        if number != self._number or self._busy is None or self._closed:
            return   # an older request, answered already, or the launcher is closing
        profile_id, _kind = self._busy
        self._busy = None
        context = self._context()
        if context is None or context[0] != profile_id:
            self._say("", 1)   # another configuration is selected now, or it was deleted
            return
        if answer.error:
            self._say(answer.error, 15000)
            return
        self._say("", 1)
        if not self.open_path(folders.as_folder(answer.path)):
            self._say(f"Windows could not open the folder: {answer.path}", 15000)
