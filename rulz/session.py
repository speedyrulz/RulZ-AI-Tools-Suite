"""The list the app remembers: session.json in the app's data folder, with each picture's path, own values, painted
areas (shadows, and what the Remove brush takes away) and crop box set by hand. Paths and settings only, never pixels.
No window code here (rulz/ui/remember.py has that).

What matters most, in this order: the user's work is never lost or overwritten, a bad file never keeps the app from
starting, and no picture file is ever touched. So a file that can't be used is kept: a damaged one under another name,
one from a newer app or one that can't be read right now where it is, with nothing written in that run."""
from __future__ import annotations

import errno
import json
import os
import stat
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from . import config, imageio
from .filters import ADJUSTMENTS
from .handbox import HandBox
from .remove import RemoveEdit
from .shadows import DEFAULT_BLEND, DEFAULT_STRENGTH, ShadowEdit

# Goes up whenever a later release adds to the file: an older app then leaves it alone. 2 (0.17.0) added "crop",
# 3 (0.19.0) "remove".
FORMAT = 3
FILE_NAME, LOCK_NAME = "session.json", "session.lock"
MAX_BYTES = 512 * 2 ** 20  # far more than any real list; a bigger file isn't read into memory
READ_TRIES, READ_WAIT = 5, 0.1  # a virus scanner or a backup can hold the file for a moment
LOCK_TRIES, LOCK_WAIT = 10, 0.05  # a second window looking whether the lock is taken holds it for an instant
# Points are kept inside 0..1 by the editor and its brush goes up to 0.2 of the longer side; this only keeps out numbers
# that can't be drawn.
POINT_RANGE = (-1.0, 2.0)
MAX_RADIUS = 2.0

NOTHING, LOADED, DAMAGED, NEWER, UNREADABLE = "nothing", "loaded", "damaged", "newer", "unreadable"


@dataclass(frozen=True)
class Entry:
    """One picture of the list. Nothing in it changes, so a thread can write it while the window goes on."""
    path: str
    key: str  # workers.path_key as worked out when the picture was added: restoring asks no disk for it
    stamp: tuple[int, int] | None = None  # the file's (size, time changed in ns) when it was last looked at
    custom: tuple[tuple[str, int], ...] = ()  # own values
    shadow: ShadowEdit | None = None
    box: HandBox | None = None  # crop box set by hand
    remove: RemoveEdit | None = None  # what is painted with the Remove brush


@dataclass
class Loaded:
    status: str
    entries: list[Entry] = field(default_factory=list)
    left_out: int = 0  # entries that could not be used at all
    parts_lost: int = 0  # pictures that came back without a damaged part of their settings
    kept_as: str = ""  # the name a damaged file was kept under
    writable: bool = True  # False: write nothing in this run, or the file that is there would be lost


# ---- paths and files -----------------------------------------------------------------------------------------
def file_stamp(path: str | Path) -> tuple[int, int] | None:
    """(size, time changed) of the file, or None when it can't be found. Asks the disk: never on the GUI thread."""
    try:
        st = os.stat(path)
    except (OSError, ValueError):  # ValueError: a path no file can have
        return None
    return (st.st_size, st.st_mtime_ns) if stat.S_ISREG(st.st_mode) else None


def full_path(path: str | Path) -> str:
    """The path as text; a relative one (typed on the command line) made whole, as the next start is elsewhere."""
    text = str(path)
    return text if os.path.isabs(text) else os.path.abspath(text)


def plain_key(path: str | Path) -> str:
    """A picture's key without asking the disk: links and junctions in the path are not followed."""
    return os.path.normcase(os.path.abspath(str(path)))


# ---- reading -------------------------------------------------------------------------------------------------
class _Bad(Exception):
    """A part of the file is not what this app writes."""


def _whole(v, lo: int, hi: int) -> int:
    if type(v) is not int or not lo <= v <= hi:  # True and False are ints too, but no numbers here
        raise _Bad
    return v


def _number(v, lo: float, hi: float) -> float:
    if type(v) not in (int, float) or not lo <= v <= hi:  # nan fails both; compared first: a huge int has no float
        raise _Bad
    return float(v)


def _check_strokes(d) -> None:
    if not isinstance(d, dict) or not isinstance(d.get("strokes", []), list):
        raise _Bad
    lo, hi = POINT_RANGE
    for s in d.get("strokes", []):
        if not isinstance(s, dict) or not isinstance(s.get("p"), list) or not s["p"]:
            raise _Bad
        if not _number(s.get("r"), 0, MAX_RADIUS) > 0 or type(s.get("e", False)) is not bool:
            raise _Bad
        for p in s["p"]:
            if type(p) is not list or len(p) != 2:
                raise _Bad
            x, y = p
            # written out: this runs for every point of every stroke
            if type(x) not in (int, float) or type(y) not in (int, float) or not (lo <= x <= hi and lo <= y <= hi):
                raise _Bad


def _shadow(d) -> ShadowEdit:
    _check_strokes(d)
    _whole(d.get("strength", DEFAULT_STRENGTH), 0, 100)
    _whole(d.get("blend", DEFAULT_BLEND), 0, 100)
    if type(d.get("spots", False)) is not bool:
        raise _Bad
    return ShadowEdit.from_dict(d)


def _remove(d) -> RemoveEdit:
    _check_strokes(d)
    return RemoveEdit.from_dict(d)  # it has limits of its own: ValueError


def _entry(d) -> tuple[Entry, bool]:
    """(picture, whether a part of it was damaged and left out). _Bad when the picture itself can't be told."""
    if not isinstance(d, dict):
        raise _Bad
    path = d.get("path")
    if not isinstance(path, str) or "\0" in path or not os.path.isabs(path):
        raise _Bad
    key = d.get("key")
    if not isinstance(key, str) or not key:
        key = plain_key(path)  # nothing of the user's is lost with it
    damaged = False
    stamp = d.get("stamp")
    if stamp is not None:
        try:
            if not isinstance(stamp, list) or len(stamp) != 2:
                raise _Bad
            stamp = (_whole(stamp[0], 0, 2 ** 63), _whole(stamp[1], -2 ** 63, 2 ** 63))
        except _Bad:
            stamp, damaged = None, True
    custom = d.get("custom")
    values = []
    if custom is not None and not isinstance(custom, dict):
        custom, damaged = None, True
    for k, v in (custom or {}).items():
        try:
            if k not in ADJUSTMENTS:
                raise _Bad
            values.append((k, _whole(v, 0, 100)))
        except _Bad:
            damaged = True
    painted = []
    for name, read in (("shadow", _shadow), ("remove", _remove)):
        edit = d.get(name)
        if edit is not None:
            try:
                edit = read(edit)
            except (_Bad, TypeError, ValueError, OverflowError):
                edit, damaged = None, True
        painted.append(edit)
    shadow, removed = painted
    box = d.get("crop")
    if box is not None:
        box = HandBox.from_dict(box)
        damaged = damaged or box is None
    return Entry(path, key, stamp, tuple(values), shadow, box, removed), damaged


def parse(data: bytes) -> Loaded:
    """What the bytes of a session file say. Never raises, except MemoryError."""
    try:
        doc = json.loads(data.decode("utf-8-sig"))
        version = doc["format"] if isinstance(doc, dict) else None
        if type(version) is int and version > FORMAT:
            return Loaded(NEWER, writable=False)
        if type(version) is not int or version < 1 or not isinstance(doc.get("pictures"), list):
            return Loaded(DAMAGED)
        out = Loaded(LOADED)
        seen = set()
        for d in doc["pictures"]:
            try:
                entry, damaged = _entry(d)
            except _Bad:
                out.left_out += 1
                continue
            if entry.key in seen:  # the same picture twice: the first counts, and nothing is damaged
                continue
            seen.add(entry.key)
            out.entries.append(entry)
            out.parts_lost += damaged
        return out
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001 - cut off, not text, nested too deep (RecursionError), numbers too long...
        return Loaded(DAMAGED)


def _spare_name(path: Path) -> Path:
    """A name beside `path` for a damaged file, that nothing has yet."""
    base = f"{path.stem}.damaged-{time.strftime('%Y%m%d-%H%M%S')}"
    n, spare = 1, path.with_name(f"{base}{path.suffix}")
    while os.path.lexists(spare):
        n += 1
        spare = path.with_name(f"{base}-{n}{path.suffix}")
    return spare


def _copy_aside(path: Path, data: bytes) -> Path:
    spare = _spare_name(path)
    with open(spare, "xb") as f:  # x: never over a file that is there
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            os.unlink(spare)  # half a copy is of no use
            raise
    return spare


def _read(path: Path) -> bytes | None:
    """The file's bytes; None when it is too big. OSError when it can't be read now."""
    for attempt in range(READ_TRIES):
        try:
            with open(path, "rb") as f:
                size = os.fstat(f.fileno()).st_size
                return f.read(size) if size <= MAX_BYTES else None
        except PermissionError:
            if attempt == READ_TRIES - 1:
                raise
            time.sleep(READ_WAIT)
    raise AssertionError  # never reached


def load(path: Path) -> Loaded:
    """The remembered list. A damaged file is kept beside it under another name before anything can be written over
    it: moved when nothing in it can be used, copied when only some of it is damaged. Never raises."""
    try:
        try:
            data = _read(path)
        except FileNotFoundError:
            return Loaded(NOTHING)
        if data is None:
            return Loaded(UNREADABLE, writable=False)
        got = parse(data)
        try:
            if got.status == DAMAGED:
                spare = _spare_name(path)
                os.rename(path, spare)
                got.kept_as = spare.name
            elif got.left_out or got.parts_lost:
                got.kept_as = _copy_aside(path, data).name
        except OSError:
            got.writable = False  # the only copy is the file itself: it stays as it is
        return got
    except Exception:  # noqa: BLE001 - also MemoryError, which says nothing about the file: it stays as it is
        return Loaded(UNREADABLE, writable=False)


# ---- writing ------------------------------------------------------------------------------------------------
class Writer:
    """Writes the list on a thread of its own, one write at a time, always the newest state: one that is still waiting
    is replaced by a newer one, so an older state never lands after a newer one. The text is made on that thread
    too; a picture's painted areas, the long part, are kept as text until they change."""

    def __init__(self, path: Path, done: Callable[[Exception | None], None] = lambda error: None):
        """`done` is called on the writing thread after every write, with what went wrong or None."""
        self.path, self._done = path, done
        self._cond = threading.Condition()
        self._next: list[Entry] | None = None
        self._busy = False
        self._failed = False
        self._painted: dict[tuple[str, str], tuple] = {}  # (key, field) -> painted areas, and their text
        self._swept = False

    def put(self, entries: list[Entry]) -> None:
        """Have this state written. Never waits for the disk."""
        with self._cond:
            self._next = entries
            if self._busy:
                return  # the thread takes it when it is done with the last one
            self._busy = True
        try:
            threading.Thread(target=self._run, daemon=True, name="rulz-session").start()
        except RuntimeError:  # no more threads to be had
            self._run()

    @property
    def unsaved(self) -> bool:
        """The newest state given is not in the file (yet)."""
        with self._cond:
            return self._busy or self._failed

    def wait(self, seconds: float) -> bool:
        """Wait at most this long until nothing is being written. Whether that is so."""
        with self._cond:
            return self._cond.wait_for(lambda: not self._busy, seconds)

    def _run(self):
        while True:
            with self._cond:
                entries, self._next = self._next, None
                if entries is None:
                    self._busy = False
                    self._cond.notify_all()
                    return
            error = None
            try:
                self._write(entries)
            except Exception as e:  # noqa: BLE001 - said by the window, and tried again
                error = e.with_traceback(None)
            entries = None  # a picture taken off the list isn't held by a thread that waits
            with self._cond:
                self._failed = error is not None
            self._done(error)

    def _write(self, entries: list[Entry]) -> None:
        data = self.text(entries).encode("ascii")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self._swept:  # what a run that was killed while writing left behind
            self._swept = True
            imageio.remove_stale_parts(self.path.parent, {self.path.stem})
        imageio.write_atomic(self.path, data)

    def text(self, entries: Iterable[Entry]) -> str:
        """The file's text. Every character outside ASCII is escaped, so odd ones in a path survive, also half a
        surrogate pair, which UTF-8 can't hold."""
        kept, lines = {}, []
        for e in entries:
            d: dict = {"path": e.path, "key": e.key}
            if e.stamp is not None:
                d["stamp"] = list(e.stamp)
            if e.custom:
                d["custom"] = dict(e.custom)
            if e.box is not None:
                d["crop"] = e.box.to_dict()
            line = json.dumps(d)
            for name, edit in (("shadow", e.shadow), ("remove", e.remove)):
                if edit is None or edit in _UNPAINTED:
                    continue
                old = self._painted.get((e.key, name))
                painted = old[1] if old is not None and old[0] is edit else json.dumps(edit.to_dict())
                kept[e.key, name] = edit, painted
                line = f'{line[:-1]}, "{name}": {painted}}}'
            lines.append(line)
        self._painted = kept  # only the pictures that are still there
        head = f'{{"format": {FORMAT}, "app": {json.dumps(config.APP_VERSION)}, "pictures": ['
        return head + ("\n" + ",\n".join(lines) + "\n" if lines else "") + "]}\n"


_UNPAINTED = ShadowEdit(), RemoveEdit()  # what a picture without painted areas has anyway: left out


# ---- one window at a time ------------------------------------------------------------------------------------
class Taken(Exception):
    """Another window has the lock."""


class Lock:
    """session.lock, held by the system for the window that keeps the list. The system lets it go when the program
    ends, however it ends, so a crash can't leave it taken."""

    def __init__(self, path: Path):
        self.path = path
        self._fd: int | None = None

    def take(self, tries: int = LOCK_TRIES) -> None:
        """Take the lock and keep it. Taken when another window has it, OSError when there can be no lock here."""
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            for attempt in range(tries):
                try:
                    _lock(fd)
                    self._fd, fd = fd, None
                    return
                except Taken:
                    if attempt == tries - 1:
                        raise
                time.sleep(LOCK_WAIT)
        finally:
            if fd is not None:
                os.close(fd)

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is not None:
            _unlock(fd)
            os.close(fd)

    def taken_elsewhere(self) -> bool:
        """Whether another window has the lock: tested by taking it for an instant."""
        try:
            self.take(tries=1)
        except Taken:
            return True
        except OSError:  # nothing there to lock: nobody keeps a list
            return False
        self.release()
        return False


_TAKEN_ERRORS = (errno.EACCES, errno.EAGAIN, errno.EDEADLK, 36)  # 36: EDEADLOCK on Windows


def _lock(fd: int) -> None:
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)  # the lock is on the bytes from here on
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        if e.errno in _TAKEN_ERRORS:
            raise Taken from None
        raise


def _unlock(fd: int) -> None:
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass  # closing the file lets it go as well
