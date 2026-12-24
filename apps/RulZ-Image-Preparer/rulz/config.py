"""Application-wide paths and constants."""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

APP_NAME = "RulZ Image Preparer"
APP_VERSION = "0.16.0"


def _switched_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def background_mode() -> bool:
    """RULZ_BACKGROUND=1 (also true/yes/on): an agent is testing the app, so its window opens minimized on
    the taskbar and nothing raises or activates it. Unset, or any other value: off."""
    return _switched_on("RULZ_BACKGROUND")


def session_enabled() -> bool:
    """Whether the app may remember its list: not while an agent tests it, or the user's own list would come up in that
    test and be changed by it. RULZ_SESSION=1 turns it on there too, for tests of the list with a LOCALAPPDATA of
    their own."""
    return not background_mode() or _switched_on("RULZ_SESSION")


THUMB_MAX_SIDE = 400  # the most a grid thumbnail is made (the card at 200%+ screen scaling)


def resource_path(*parts: str) -> Path:
    """Path to a bundled resource (works from source and from a PyInstaller build)."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return base.joinpath(*parts)


def data_path() -> Path:
    """The app's data folder, without making it (what a check that writes nothing may look at)."""
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "RulZ" / "Image Preparer"


def models_dir() -> Path:
    """Where the AI models go. Not made here: only a download makes it. The app asks at every start whether a model is
    there, and a folder that can't be made (a link to a drive that is gone) kept it from starting."""
    return data_path() / "models"


@lru_cache(maxsize=1)
def settings():
    from PySide6.QtCore import QSettings

    return QSettings("RulZ", APP_NAME)


def stored_int(key: str, default: int, lo: int, hi: int) -> int:
    """A whole number from the saved settings, kept within lo..hi; the default when it is damaged (text, a list,
    nan...), so that a bad value never keeps the app from starting."""
    try:
        v = int(float(settings().value(key, default)))
    except (TypeError, ValueError, OverflowError):
        return default
    return max(lo, min(hi, v))
