"""Keeps a Windows PC from going to sleep by itself while the app transfers something. The screen may still turn off."""

from __future__ import annotations

import ctypes
import logging
import threading
from collections.abc import Callable

from . import config
from .jobs import manager
from .platform_utils import IS_WINDOWS

log = logging.getLogger('rulz_hf_manager')

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
EVERY_SECONDS = 5.0


def wanted() -> bool:
    """A follow of a transfer on a vast.ai instance does not count: it goes on there while this PC sleeps."""
    return config.get().keep_awake and any(j.active and j.limited for j in list(manager.jobs))


class KeepAwake:
    """``set_state`` is SetThreadExecutionState (0 means it failed). The setting belongs to the thread that made it, so
    tick() and release() all run on the one thread of run()."""

    def __init__(self, set_state: Callable[[int], int], want: Callable[[], bool] = wanted) -> None:
        self.set_state = set_state
        self.want = want
        self.held = False
        self.warned = False

    def _set(self, held: bool) -> None:
        if self.set_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED if held else ES_CONTINUOUS):
            self.held = held
        else:
            self._warn('Windows refused to change whether this PC may sleep')

    def _warn(self, text: str, **kwargs) -> None:
        if not self.warned:
            self.warned = True
            log.warning(text, **kwargs)

    def tick(self) -> None:
        try:
            want = bool(self.want())
            if want != self.held:
                self._set(want)
        except Exception:  # noqa: BLE001  (the thread must live on)
            self._warn('Keep awake failed', exc_info=True)

    def release(self) -> None:
        try:
            if self.held:
                self._set(False)
        except Exception:  # noqa: BLE001
            self._warn('Keep awake failed', exc_info=True)

    def run(self, stop: threading.Event, every: float = EVERY_SECONDS) -> None:
        try:
            while not stop.wait(every):
                self.tick()
        finally:
            self.release()


def _windows_call() -> Callable[[int], int]:
    from ctypes import wintypes

    fn = ctypes.WinDLL('kernel32', use_last_error=True).SetThreadExecutionState
    fn.argtypes = [wintypes.DWORD]
    fn.restype = wintypes.DWORD
    return fn


_thread: threading.Thread | None = None
_stop = threading.Event()


def start(set_state: Callable[[int], int] | None = None, every: float = EVERY_SECONDS) -> None:
    """Once, at app startup. Does nothing off Windows. Never raises."""
    global _thread
    if _thread is not None and _thread.is_alive():
        return
    try:
        if set_state is None:
            if not IS_WINDOWS:
                return
            set_state = _windows_call()
        _stop.clear()
        _thread = threading.Thread(target=KeepAwake(set_state).run, args=(_stop, every), name='keep-awake',
                                   daemon=True)
        _thread.start()
    except Exception:  # noqa: BLE001
        log.warning('Keep awake is not available', exc_info=True)


def stop() -> None:
    """At app shutdown: the thread lets the PC sleep again, then ends."""
    _stop.set()
    if _thread is not None:
        _thread.join(2)
