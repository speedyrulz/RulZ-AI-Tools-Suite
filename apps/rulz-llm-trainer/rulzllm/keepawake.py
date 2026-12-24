"""Keep Windows awake while a job runs: an idle PC that goes to sleep stops a run of many hours half way.

Each job process (trainer, fit check, export, task scores) holds the request itself, so it also works for command-line
runs and when the WebUI is closed, and Windows drops it when the process ends, however it ends. The request belongs to
the calling thread (SetThreadExecutionState), so `hold` is used on the main thread, which lives as long as the job. Only
idle sleep is held off: the display may still turn off, and closing a laptop lid or choosing Sleep still sleeps.

The environment variable `RULZLLM_KEEP_AWAKE=0` turns it off (the WebUI sets it for its jobs when the switch in
Settings is off). Off Windows it does nothing. A failure is logged once and never fails a job. Standard library only:
the WebUI imports this too.
"""
from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager

log = logging.getLogger(__name__)

ENV = "RULZLLM_KEEP_AWAKE"
ES_CONTINUOUS = 0x80000000  # the state stays until the next call with this flag, not just for one idle period
ES_SYSTEM_REQUIRED = 0x00000001  # no ES_DISPLAY_REQUIRED: the screen may turn off

_warned = False


def _load_api() -> Callable[[int], int] | None:
    """kernel32's SetThreadExecutionState, or None off Windows. The tests replace this, so nothing real is called."""
    if sys.platform != "win32":
        return None
    import ctypes

    fn = ctypes.WinDLL("kernel32").SetThreadExecutionState  # our own handle: the types set here affect no one else
    fn.argtypes = [ctypes.c_uint]
    fn.restype = ctypes.c_uint  # ES_CONTINUOUS does not fit the default signed int
    return fn


def _warn(why: object) -> None:
    global _warned
    if not _warned:
        _warned = True
        log.warning("Could not keep Windows awake (%s); the job goes on, but the PC may go to sleep.", why)


def _set(api: Callable[[int], int], flags: int) -> bool:
    try:
        if api(flags):  # the previous state; 0 is the function's way of saying it failed
            return True
        _warn("SetThreadExecutionState failed")
    except Exception as e:  # noqa: BLE001
        _warn(e)
    return False


@contextmanager
def hold() -> Iterator[None]:
    """Ask Windows not to go to sleep on its own for as long as the block runs. Use it on the main thread."""
    api = None
    if os.environ.get(ENV) != "0":
        try:
            api = _load_api()
        except Exception as e:  # noqa: BLE001
            _warn(e)
    held = api is not None and _set(api, ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    try:
        yield
    finally:
        if held:
            _set(api, ES_CONTINUOUS)
