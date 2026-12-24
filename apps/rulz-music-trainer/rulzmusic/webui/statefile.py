"""Small JSON state files of the app folder: one object with a `version`, replaced whole, and never lost silently: a
damaged file is kept under another name. Standard library only."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..prep.store import atomic_write, json_bytes
from .settings import unique_aside


class Damaged(ValueError):
    """The file is there but is not what this version of the app writes."""


def read(path: Path, version: int) -> dict[str, Any] | None:
    """The file's object, None when there is no file. Damaged when it is not one of this version; OSError when it cannot
    be read now (then it must not be written over)."""
    try:
        data = json.loads(path.read_bytes().decode("utf-8-sig"))
    except FileNotFoundError:
        return None
    except ValueError as e:
        raise Damaged(str(e)) from e
    if not isinstance(data, dict) or data.get("version") != version:
        raise Damaged("not a file of this version")
    return data


def write(path: Path, version: int, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json_bytes({**data, "version": version}, indent=1))


def set_aside(path: Path) -> str:
    """Rename a damaged file to `<name>.corrupt-<time>` and return that name. OSError when it cannot be renamed."""
    aside = unique_aside(path)
    os.rename(path, aside)
    return aside.name
