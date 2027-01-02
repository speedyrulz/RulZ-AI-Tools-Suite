"""Keep this PC awake while it works: ask Windows not to go to sleep by itself (the screen may still turn off, and the
sleep button and lid work as before).

Standard library only. Nothing here decides when: the WebUI's queue thread and the trainer process say whether there is
work. Windows ties the request to the thread that made it and drops it when that thread ends, so one Awake is used from
one thread only, and a process that dies leaves nothing behind. Does nothing anywhere but Windows."""
from __future__ import annotations

import sys

from rulztrainer import notify

DEFAULTS = {"keep_awake": True}

_ES_CONTINUOUS = 0x80000000  # the request stays until it is changed, not only for this moment
_ES_SYSTEM_REQUIRED = 0x00000001  # no idle sleep (the display is left alone)


def supported(platform: str | None = None) -> bool:
    return (platform or sys.platform) == "win32"


def _set_thread_execution_state(flags: int) -> int:
    """SetThreadExecutionState: the previous flags, 0 when Windows refused."""
    import ctypes

    call = ctypes.windll.kernel32.SetThreadExecutionState
    call.argtypes, call.restype = [ctypes.c_uint32], ctypes.c_uint32  # (0x80000000 does not fit the default int)
    return call(flags)


class Awake:
    """One thread's "do not sleep" request. set(True) holds it, set(False) drops it; Windows is told only when that
    changes."""

    def __init__(self, api=None, platform: str = sys.platform):
        self.api = api or _set_thread_execution_state
        self.supported = supported(platform)
        self.holding = False

    def set(self, on: bool) -> bool:
        """Returns whether the request is held now. Never raises: a call that fails is tried again the next time."""
        on = bool(on)
        if not self.supported or on == self.holding:
            return self.holding
        try:
            if self.api(_ES_CONTINUOUS | (_ES_SYSTEM_REQUIRED if on else 0)):
                self.holding = on
        except Exception:  # noqa: BLE001  (keeping awake must never disturb a run or the queue)
            pass
        return self.holding


# ---- settings (the "pc" key of .rulz_settings.json)

def load(path) -> dict:
    """The saved "This PC" settings; a missing or broken value reads as the default."""
    data = notify.read_key(path, "pc")
    out = dict(DEFAULTS)
    if isinstance(data, dict) and isinstance(data.get("keep_awake"), bool):
        out["keep_awake"] = data["keep_awake"]
    return out


def save_pc(path, changes: dict) -> None:
    """Set these values under "pc" and keep what else is there (gpubusy.py's value too): read and written under the
    file's lock, so of two saves at the same time neither is lost. Raises OSError when the file cannot be written."""
    with notify._settings_lock:
        old = notify.read_key(path, "pc")
        notify.write_key(path, "pc", {**(old if isinstance(old, dict) else {}), **changes})


def save(path, data: dict) -> dict:
    """Save the values given; what else is under "pc" (and every other key of the file) stays. Returns the settings as
    load() reads them now. Raises OSError when the file cannot be written."""
    save_pc(path, {k: data[k] for k in DEFAULTS if isinstance(data.get(k), bool)})
    return load(path)
