"""File-name helper shared by the evaluation and the report."""

from __future__ import annotations


def file_name(path: str) -> str:
    """The part after the last "/" or "\\", so Windows and POSIX paths both work."""
    return path.replace("\\", "/").rsplit("/", 1)[-1]
