"""Where the app keeps its data. Only the command line and the window's start-up
(posematch/ui/app.py) read the default folder."""

from __future__ import annotations

import os
from pathlib import Path

APP_FOLDER_NAME = "RulZ Pose and Body Match"
DB_NAME = "library.sqlite"
THUMBS_NAME = "thumbs"
HANDOVER_NAME = "handover"  # pictures the window made to hand over (posematch/ui/handover.py)
INPUTS_NAME = "inputs"  # pasted input images (posematch/ui/inputs.py)
LOCK_NAME = "index.lock"
MARKS_NAME = "marks.json"  # pinned, hidden and used pictures (posematch/library/marks.py)
MARKS_LOCK_NAME = "marks.lock"


def default_data_dir() -> Path:
    """The app's data folder under the Windows user profile."""
    try:
        base = os.environ["LOCALAPPDATA"]
    except KeyError:
        raise FileNotFoundError("LOCALAPPDATA is not set; pass --data-dir") from None
    return Path(base) / APP_FOLDER_NAME
