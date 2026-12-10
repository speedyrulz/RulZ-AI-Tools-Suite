"""Where the app keeps its data. Only the command line reads the default folder."""

from __future__ import annotations

import os
from pathlib import Path

APP_FOLDER_NAME = "RulZ Pose and Body Match"
DB_NAME = "library.sqlite"
THUMBS_NAME = "thumbs"
LOCK_NAME = "index.lock"


def default_data_dir() -> Path:
    """The app's data folder under the Windows user profile."""
    try:
        base = os.environ["LOCALAPPDATA"]
    except KeyError:
        raise FileNotFoundError("LOCALAPPDATA is not set; pass --data-dir") from None
    return Path(base) / APP_FOLDER_NAME
