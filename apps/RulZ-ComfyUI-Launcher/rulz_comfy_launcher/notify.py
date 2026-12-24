"""Windows tray messages, filtered by the user's notification settings.

The Notifier only decides whether a message is wanted and shows it; the window calls
it from the signals of the instance manager. With no tray icon it does nothing.
"""
from __future__ import annotations

import time
from typing import Callable

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QSystemTrayIcon

from . import APP_NAME
from .model import Settings

_REPEAT_SECONDS = 60.0     # the same title and text is not shown again within this time
_SHOW_MS = 8000


def autostart_refused_text(names: list[str]) -> str:
    """The tray message for configurations the start at sign-in did not start (the reasons are in each
    one's log). Not a Notifier message: the user asked for these starts, so it is always shown, whatever the
    notification settings, and it waits for the tray icon (the window's ``_tray_notice``)."""
    return f"Not started at sign-in: {', '.join(names)}. The log of each one says why."


def _clock() -> float:
    """Seconds on a clock that never goes back (a function, so tests can move it)."""
    return time.monotonic()


class Notifier(QObject):
    def __init__(self, tray: QSystemTrayIcon | None, settings_getter: Callable[[], Settings],
                 parent: QObject | None = None):
        super().__init__(parent)
        self._tray = tray
        self._settings = settings_getter
        self._shown: dict[tuple[str, str], float] = {}

    # -- messages -----------------------------------------------------------
    def ready(self, name: str, url: str) -> None:
        if self._settings().notify_ready:
            text = f"{name} is ready at {url}." if url else f"{name} is ready."
            self._show(APP_NAME, text, info=True)

    def stopped(self, name: str) -> None:
        if self._settings().notify_stopped:
            self._show(APP_NAME, f"{name} has stopped.", info=True)

    def crashed(self, name: str, exit_code: int) -> None:
        if self._settings().notify_crash:
            self._show(name, f"{name} crashed (exit code {exit_code}).", info=False)

    def restarting(self, name: str, try_number: int, max_tries: int) -> None:
        if self._settings().notify_crash:
            self._show(name, f"Restarting {name} (try {try_number} of {max_tries}).", info=True)

    def gave_up(self, name: str, tries: int) -> None:
        if self._settings().notify_crash:
            self._show(name, f"{name} was not restarted again after {tries} tries.", info=False)

    def refused(self, name: str, reason: str) -> None:
        if self._settings().notify_crash:
            self._show(name, f"{name} was not restarted: {reason}", info=False)

    def detached_gone(self, name: str) -> None:
        """A server that keeps running when the launcher closes has ended, and how is not known."""
        if self._settings().notify_crash:
            self._show(name, f"{name} is not running any more (its exit code is not known).", info=False)

    def not_responding(self, name: str) -> None:
        if self._settings().notify_crash:
            self._show(name, f"{name} is not answering. It may be loading a model, or stuck.", info=False)

    def idle_stopping(self, name: str) -> None:
        if self._settings().notify_stopped:
            self._show(name, f"{name} is idle and stops in 1 minute unless a job starts.", info=True)

    def ram_low(self, available_gb: float, total_gb: float) -> None:
        if self._settings().ram_notify:
            self._show(APP_NAME, f"Free memory is low: {available_gb:.1f} GB of {total_gb:.1f} GB "
                                 "is available.", info=False)

    def wants_job_failed(self) -> bool:
        return self._tray is not None and self._settings().notify_job_failed

    def job_failed(self, name: str, text: str) -> bool:
        """True when it was shown."""
        return self.wants_job_failed() and self._show(name, text, info=False)

    def queue_finished(self, name: str, text: str) -> bool:
        if not self._settings().notify_queue_done:
            return False
        return self._show(name, text, info=True)

    # -- internals ----------------------------------------------------------
    def _show(self, title: str, text: str, info: bool) -> bool:
        if self._tray is None:
            return False
        now = _clock()
        # Forget old entries so the table cannot grow without end.
        self._shown = {k: t for k, t in self._shown.items() if now - t < _REPEAT_SECONDS}
        key = (title, text)
        if key in self._shown:
            return False
        self._shown[key] = now
        icon = (QSystemTrayIcon.MessageIcon.Information if info
                else QSystemTrayIcon.MessageIcon.Warning)
        self._tray.showMessage(title, text, icon, _SHOW_MS)
        return True
