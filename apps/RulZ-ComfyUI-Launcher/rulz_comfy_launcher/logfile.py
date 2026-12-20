"""Keep each server run's log in a file, so it can be read after a crash or a restart.

``LogFileWriter`` takes the same raw output chunks the log panel gets and writes finished
lines only, as a terminal would finally show them: a line that a progress bar redrew a
thousand times is one line in the file. No Qt imports, so it can be unit-tested on its own.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from .textstream import TextStream

_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {"CON", "PRN", "AUX", "NUL",
             *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def safe_folder_name(name: str) -> str:
    """A configuration name as a folder name Windows accepts (never empty)."""
    cleaned = _BAD_CHARS.sub("_", name or "").strip().rstrip(". ")
    if not cleaned:
        return "config"
    if cleaned.split(".")[0].strip().upper() in _RESERVED:
        cleaned = "_" + cleaned
    return cleaned


# The launcher's own file names: start time, an optional -N when several runs began in one
# second, an optional _partN. Anything else in the folder belongs to the user.
_OWN_FILE = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})(?:-(\d+))?(?:_part(\d+))?\.log$", re.IGNORECASE)


def _age_key(path: Path) -> tuple[str, int, int, str]:
    """Oldest first: by start time, then run number, then part number as a number (_part10 after _part9)."""
    match = _OWN_FILE.match(path.name)
    if match:
        return match.group(1), int(match.group(2) or 1), int(match.group(3) or 1), path.name
    return path.stem, 1, 1, path.name


def open_folder_path(logs_dir: Path, config_name: str, profile_id: str) -> Path:
    """The folder that holds a configuration's log files (for an "Open log folder" button).

    The name is readable and unique: two names that clean to the same text (``A:B`` and
    ``A?B``, or names that differ only in case) still get different folders by profile id.
    """
    ident = _BAD_CHARS.sub("_", profile_id or "")[:8] or "noid"
    return Path(logs_dir) / f"{safe_folder_name(config_name)} ({ident})"


class LogFileWriter:
    """Writes one server run's log to ``logs_dir/<config>/<date>_<time>.log``."""

    def __init__(self, logs_dir: Path, config_name: str, profile_id: str, max_mb: int = 20,
                 keep: int = 10, now=None):
        self._folder = open_folder_path(Path(logs_dir), config_name, profile_id)
        self._max_bytes = max(1, int(max_mb * 1024 * 1024))
        self._keep = max(1, int(keep))
        clock = now or datetime.now
        started = clock() if callable(clock) else clock
        self._time_stem = started.strftime("%Y-%m-%d_%H-%M-%S")
        self._stem = self._time_stem        # becomes <time>-N when another run began in the same second
        self._stream = TextStream()
        self._line = ""             # the line being built (partial lines stay here)
        self._handle = None
        self._path: Path | None = None
        self._size = 0
        self._part = 1
        self._closed = False
        self.error: str | None = None

    @property
    def path(self) -> Path | None:
        """The current file, or None before the first write."""
        return self._path

    def write(self, text: str) -> None:
        """Take a raw chunk. Never raises: an OS error stops the writer and sets ``error``."""
        if self._closed or self.error is not None or not text:
            return
        try:
            lines: list[str] = []
            for step in self._stream.feed(text):
                kind = step[0]
                if kind == "text":
                    self._line += step[1]
                elif kind == "newline":
                    lines.append(self._line)
                    self._line = ""
                else:               # restart: a carriage return, the next text replaces the line
                    self._line = ""
            if lines:
                self._write_lines(lines)
        except OSError as exc:
            self._fail(exc)

    def close(self) -> None:
        """Write the partial last line and close the file. Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._line and self.error is None:
                self._write_lines([self._line])
            self._line = ""
        except OSError as exc:
            self._fail(exc)
        self._close_handle()

    # -- internals ------------------------------------------------------------
    def _write_lines(self, lines: list[str]) -> None:
        for line in lines:
            if self._handle is None:
                self._open_next()
            data = (line + "\n").encode("utf-8", "replace")
            self._handle.write(data)
            self._size += len(data)
            if self._size >= self._max_bytes:
                self._close_handle()
                self._part += 1
        if self._handle is not None:
            self._handle.flush()

    def _open_next(self) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        if self._part == 1:
            # Created exclusively, so a run that began in the same second never shares this file.
            number = 1
            while True:
                stem = self._time_stem + ("" if number == 1 else f"-{number}")
                number += 1
                if (self._folder / f"{stem}.log").exists() or any(self._folder.glob(f"{stem}_part*.log")):
                    continue
                try:
                    self._handle = open(self._folder / f"{stem}.log", "xb")
                except FileExistsError:
                    continue
                self._stem = stem
                self._path = self._folder / f"{stem}.log"
                break
        else:
            self._path = self._folder / f"{self._stem}_part{self._part}.log"
            self._handle = open(self._path, "xb")
        self._size = 0
        self._prune()

    def _close_handle(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                handle.close()
            except OSError as exc:
                self._fail(exc)

    def _prune(self) -> None:
        """Keep the newest files only. Touches only the launcher's own log files (see ``_OWN_FILE``)
        in this one folder, never the current one; a user's own ``notes.log`` stays."""
        try:
            files = sorted((p for p in self._folder.iterdir()
                            if p.is_file() and _OWN_FILE.match(p.name)), key=_age_key)
            for old in files[:-self._keep] if len(files) > self._keep else []:
                if old != self._path:
                    try:
                        old.unlink()
                    except OSError:
                        pass        # in use or locked: leave it, pruning is only housekeeping
        except OSError:
            pass

    def _fail(self, exc: OSError) -> None:
        self.error = str(exc) or exc.__class__.__name__
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass
