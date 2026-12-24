"""What the user marked on reference pictures: pinned, hidden and used.

Kept in ``marks.json`` in the data folder, not in the database, so that prune, removing a library
and clearing the saved results leave the marks alone. The keys are the database's file keys
(`store.file_key` of the path), so a mark belongs to the picture in every library. See
docs/library.md, section 13.

A change takes ``marks.lock`` (not the data folder lock: marking works during an analysis), reads
the file again, changes only what was asked and replaces the file, so two open windows never lose
each other's marks. The set-aside copy and the retries repeat ``ui/settings.py``, which this
package must not import.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .datadir import MARKS_LOCK_NAME, MARKS_NAME
from .lock import DataLock, LockHeldError
from .store import LibraryError, storable_text

MARKS = ("pinned", "hidden", "used")
_VERSION = 1
_EXCLUDES = {"pinned": "hidden", "hidden": "pinned"}
_LOCK_WAIT_S = 2.0


class MarksError(LibraryError):
    """The marks cannot be saved. The message is a sentence for the user."""


@dataclass(frozen=True, slots=True)
class Mark:
    """The marks of one picture. Pinned and hidden are never both true."""

    pinned: bool = False
    hidden: bool = False
    used: bool = False


class _Damaged(Exception):
    """The file is there but is not a marks file."""


class _MarksLock(DataLock):
    """`DataLock` on ``marks.lock``, waited for up to `_LOCK_WAIT_S` seconds."""

    def __init__(self, data_dir: Path) -> None:
        super().__init__(data_dir)
        self.path = data_dir / MARKS_LOCK_NAME

    def __enter__(self) -> "_MarksLock":
        deadline = time.monotonic() + _LOCK_WAIT_S
        while True:
            try:
                self.acquire()
                return self
            except LockHeldError:
                if time.monotonic() >= deadline:
                    raise MarksError(
                        f"The mark was not saved: another window is holding {self.path}. Try again."
                    ) from None
                time.sleep(0.02)
            except OSError as exc:
                raise MarksError(f"The mark was not saved: {self.path} cannot be opened ({exc}).") from exc


class Marks:
    """The marks as they were read, unchangeable, so any thread may read it. `change` and `clear`
    write to the file and return a new object; this one stays as it was.

    ``len()`` is the number of pictures with at least one mark. ``unread``: `load` could not read
    the file, so these are not its marks; it is worth another try later."""

    __slots__ = ("_data_dir", "_keys", "_count", "unread")

    def __init__(self, data_dir: str | Path, content: dict[str, Any] | None = None) -> None:
        self._data_dir = Path(data_dir)
        self.unread = False
        files = content.get("files") if content else None
        found: dict[str, set[str]] = {mark: set() for mark in MARKS}
        if isinstance(files, dict):
            for key, entry in files.items():
                if isinstance(entry, dict):
                    for mark in MARKS:
                        if entry.get(mark) is True:
                            found[mark].add(key)
        found["hidden"] -= found["pinned"]  # only a hand-edited file has both: show the picture
        self._keys = {mark: frozenset(keys) for mark, keys in found.items()}
        self._count = len(frozenset().union(*self._keys.values()))

    @classmethod
    def load(cls, data_dir: str | Path) -> tuple["Marks", list[str]]:
        """Read the marks of `data_dir`. Never raises: returns them with a list of warnings. A
        damaged file is moved aside (never deleted); one that cannot be moved stays, and `change`
        then refuses to write over it."""
        data = Path(data_dir)
        path = data / MARKS_NAME
        try:
            try:
                content = _read(path)
            except _Damaged:
                # Looked at again under the lock: another window may just have replaced the file.
                with _MarksLock(data):
                    try:
                        content = _read(path)
                    except _Damaged as exc:
                        return cls(data), [f"{MARKS_NAME} is damaged ({exc}){_set_aside(path)}."]
        except MarksError:  # the lock for moving a damaged file aside could not be had
            marks = cls(data)
            marks.unread = True
            return marks, [f"{MARKS_NAME} is damaged and another window is using it; "
                           "no marks are shown."]
        except OSError as exc:
            marks = cls(data)
            marks.unread = True
            return marks, [f"The marks could not be read ({exc})."]
        warnings = []
        if content["version"] > _VERSION:
            warnings.append(f"{MARKS_NAME} was written by a newer version of the app. Its marks are "
                            "shown, but marks cannot be changed until the app is updated.")
        return cls(data, content), warnings

    def get(self, key: str) -> Mark:
        keys = self._keys
        return Mark(key in keys["pinned"], key in keys["hidden"], key in keys["used"])

    def keys(self, mark: str) -> frozenset[str]:
        """The file keys that have `mark` ("pinned", "hidden" or "used"). Made at load, so cheap."""
        return self._keys[mark]

    def __len__(self) -> int:
        return self._count

    def change(self, keys: Iterable[str], **marks: bool) -> "Marks":
        """Set or remove marks of the pictures `keys`, e.g. ``change(keys, pinned=True)``. Marks
        not named stay. Setting pinned removes hidden and the other way round. Raises MarksError."""
        if isinstance(keys, str):
            raise TypeError("keys must be a collection of keys, not one text")
        unknown = set(marks) - set(MARKS)
        if unknown or not all(isinstance(value, bool) for value in marks.values()):
            raise ValueError(f"marks are {', '.join(MARKS)}, each True or False")
        if marks.get("pinned") and marks.get("hidden"):
            raise ValueError("a picture cannot be both pinned and hidden")
        keys = list(keys)
        if not all(storable_text(key) for key in keys):
            raise MarksError("The mark was not saved: the picture's name has characters that cannot "
                             "be saved. Rename the file.")
        remove = [name for name, value in marks.items() if not value]
        remove += [_EXCLUDES[name] for name, value in marks.items() if value and name in _EXCLUDES]
        add = [name for name, value in marks.items() if value]

        def apply(files: dict[str, Any]) -> bool:
            changed = False
            for key in keys:
                old = files.get(key)
                entry = dict(old) if isinstance(old, dict) else {}
                for name in remove:
                    entry.pop(name, None)
                for name in add:
                    entry[name] = True
                if entry == (old if isinstance(old, dict) else {}) and all(old[n] is True for n in add):
                    continue
                changed = True
                if entry:
                    files[key] = entry
                else:
                    del files[key]
            return changed

        return self._update(apply)

    def clear(self, mark: str) -> "Marks":
        """Remove `mark` from every picture (for "Clear used mark"). Raises MarksError."""
        if mark not in MARKS:
            raise ValueError(f"marks are {', '.join(MARKS)}")

        def apply(files: dict[str, Any]) -> bool:
            marked = [key for key, entry in files.items() if isinstance(entry, dict) and mark in entry]
            for key in marked:
                del files[key][mark]
                if not files[key]:
                    del files[key]
            return bool(marked)

        return self._update(apply)

    def _update(self, apply) -> "Marks":
        """Under the lock: read the file, let `apply` edit its "files", write it if it says so."""
        path = self._data_dir / MARKS_NAME
        with _MarksLock(self._data_dir):
            try:
                content = _read(path)
            except _Damaged as exc:
                raise MarksError(f"The mark was not saved: {MARKS_NAME} is damaged ({exc})"
                                 f"{_set_aside(path)}.") from None
            except OSError as exc:
                raise MarksError(f"The mark was not saved: {path} cannot be read ({exc}).") from exc
            if content["version"] > _VERSION:
                raise MarksError(f"The mark was not saved: {path} was written by a newer version of "
                                 "the app. Update the app to change marks.")
            if apply(content["files"]):
                try:
                    _write(path, content)
                except (OSError, ValueError, RecursionError) as exc:
                    raise MarksError(f"The mark was not saved: {path} cannot be written ({exc}).") from exc
        return Marks(self._data_dir, content)


def _read(path: Path, tries: int = 6, delay: float = 0.1) -> dict[str, Any]:
    """The file's content; a missing file reads as an empty one. Raises _Damaged, or OSError when
    the file cannot be read now (PermissionError is tried again for about half a second)."""
    for attempt in range(tries):
        try:
            text = path.read_text(encoding="utf-8-sig")  # a BOM (Notepad adds one) is fine
            break
        except FileNotFoundError:
            return {"version": _VERSION, "files": {}}
        except UnicodeDecodeError as exc:
            raise _Damaged(exc) from None
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(delay)
    try:
        content = json.loads(text)
    except (ValueError, RecursionError) as exc:  # (RecursionError: nested too deep)
        raise _Damaged(exc) from None
    version = content.get("version") if isinstance(content, dict) else None
    if type(version) is not int or version < 1:
        raise _Damaged("it has no version number")
    if version == _VERSION and not isinstance(content.get("files"), dict):
        raise _Damaged("it has no list of files")
    return content


def _set_aside(path: Path) -> str:
    """Move a damaged file to ``marks.json.corrupt-<UTC time>``. Returns the end of the sentence
    for the user. Never raises."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        n = 0
        while True:
            target = path.with_name(f"{path.name}.corrupt-{stamp}" + (f"-{n}" if n else ""))
            if not target.exists():  # never overwrite an earlier copy
                os.rename(path, target)
                return f"; it was kept as {target}"
            n += 1
    except OSError as exc:
        return f"; it could not be moved aside ({exc}), so marks cannot be saved until it is renamed"


def _write(path: Path, content: dict[str, Any], tries: int = 6, delay: float = 0.1) -> None:
    """Replace the file atomically: a temp file in the same folder, then ``os.replace``, tried
    again on PermissionError. On failure the old file stays and no temp file is left behind."""
    # Without indent json uses its fast encoder. backslashreplace only meets half a UTF-16 pair in
    # an unknown field, and writes it as the JSON escape it was.
    data = (json.dumps(content, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
        "utf-8", "backslashreplace")
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(tries):
            try:
                os.replace(tmp_name, path)
                return
            except PermissionError:
                if attempt == tries - 1:
                    raise
                time.sleep(delay)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
