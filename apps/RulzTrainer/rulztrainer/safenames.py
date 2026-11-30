"""Paths a vast.ai instance names (a `files` listing, a tar member, a status.json or round.json entry), checked as text
before this Windows PC's file system sees them. Standard library only: scripts/vast/rulz_remote.py, rulz_fleet.py and
rulz_send.py import it as well as the package.

Besides roots, drives, UNC shares and `..`, Windows has names that are not plain files (review 4.14.1, the same rule
as RulZ Music Trainer 0.9.0's windows_safe_part):
- a colon in a part is an alternate data stream: `run/status.json:x` is written as a hidden stream of status.json;
- device names (CON, PRN, AUX, NUL, CONIN$, CONOUT$, COM1-9, LPT1-9, also with the superscript digits Windows treats
  the same) open a device, with any extension and in any case: `run/con.txt` is the console;
- a trailing dot or space is dropped by Windows, so `a.` and `a ` name the file `a`;
- control characters are not allowed in Windows names.
The parts are split as text (PureWindowsPath, which also splits on "/"), so the answer is the same on Linux."""
from __future__ import annotations

from pathlib import PurePosixPath, PureWindowsPath

_SUPERSCRIPTS = (chr(0xB9), chr(0xB2), chr(0xB3))  # (built from code points: written as escapes they get mangled)
WINDOWS_DEVICES = frozenset({"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
                             *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10)),
                             *(f"COM{s}" for s in _SUPERSCRIPTS), *(f"LPT{s}" for s in _SUPERSCRIPTS)})


def windows_safe_part(part: str) -> bool:
    """A path part Windows treats as a plain file or folder name: no colon, no control character, not a device name
    (with or without an extension, any case), not ending in a dot or a space. "." passes (it names the folder)."""
    if not isinstance(part, str) or not part:
        return False
    if part == ".":
        return True
    if ":" in part or any(ord(c) < 32 or ord(c) == 127 for c in part) or part[-1] in ". ":
        return False
    return part.split(".", 1)[0].strip().upper() not in WINDOWS_DEVICES


def safe_relative(name) -> bool:
    """Whether `name` is a plain relative path that stays inside the folder it is joined to, as text only (no file
    system call: exists() on a UNC path contacts that server): not empty, no root, drive or UNC share, no `..`, and
    every part windows_safe_part. Either slash separates parts."""
    if not isinstance(name, str) or not name or name.startswith(("\\", "/")):
        return False
    pure = PureWindowsPath(name)
    if pure.drive or pure.root or PurePosixPath(name.replace("\\", "/")).is_absolute() or ".." in pure.parts:
        return False
    return bool(pure.parts) and all(windows_safe_part(p) for p in pure.parts)


def listing_problem(files, under: str | None = None) -> str:
    """Why a `files` listing from the instance can't be used ("" when it can), checked before anything here is
    touched: not a list, an entry without a text path and a whole-number size, a path with a line break or that is not
    safe_relative, or with `under`, a path whose first part is not that job folder (a listing naming another run's
    folder would write into that local run)."""
    if not isinstance(files, list):
        return "the instance sent a file list this tool could not read"
    for entry in files:
        name = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(name, str) or "\n" in name or "\r" in name or "\0" in name or not safe_relative(name):
            return f"the instance named an unsafe file path: {str(name)[:120]!r}"
        if under is not None and PureWindowsPath(name).parts[:1] != (under,):
            return f"the instance named a file outside the run folder: {name[:120]!r}"
        size = entry.get("size")
        if not isinstance(size, int) or isinstance(size, bool):
            return f"the instance sent a file list this tool could not read ({name[:120]!r})"
    return ""
