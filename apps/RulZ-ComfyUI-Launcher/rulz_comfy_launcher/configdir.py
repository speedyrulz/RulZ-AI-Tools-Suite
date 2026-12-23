"""Where the config file is kept. A module of its own, because ``rcl`` needs only this: importing model.py
for it made up a third of the time each rcl command takes to start."""
from __future__ import annotations

import os
from pathlib import Path

from . import APP_NAME


def default_config_dir() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home())
    return Path(base) / APP_NAME
