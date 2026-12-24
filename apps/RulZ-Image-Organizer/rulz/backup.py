"""Back up the library, and put a backup back in its place (no Qt here).

A backup is one zip: ``manifest.json`` (what is in it, with checksums), ``library.db`` and the face pictures. It holds
the names, albums, favourites and everything RulZ found out, never the photos themselves, and no thumbnails: those are
made again from the photos (rebuild.py). It is written under a temporary name, read back and compared, and only then
gets its own name, so a file with a backup's name is always whole.

**Restoring** happens in two halves, because nothing can replace a library that is open:

* ``stage_restore`` (RulZ is running) checks the whole backup, unpacks it into ``restore-staged`` in the library's
  data folder, and as its very last step writes the marker ``restore.json``. Until then nothing has happened.
* ``finish_restore`` (the next start, before anything opens the library) moves the old library's files one by one into
  ``before-restore-<date>``, then the restored ones into their place. They are renames on one drive, and the marker says
  which half is under way, so wherever RulZ or the PC stops, the next start knows from the marker and from what is
  where how to go on:

  ================  ====================================================================================================
  phase             what is true
  ================  ====================================================================================================
  staged            nothing was moved. The restored files are checked once more before anything is
  moving            what the data folder holds is old; what is in ``before-restore-...`` was moved out already
  placing           everything old is out; what the data folder holds is restored
  rollback-out      as placing, but it can't go on: the restored files leave again
  rollback-in       everything restored is out again; the old files come back
  done, failed      nothing is left to do except to tidy up
  ================  ====================================================================================================

  When it can't go on (a restored file is gone, another program keeps a file in use) it goes back to the whole old
  library. When that can't be done either right now, ``RestoreOutcome.usable`` is False: RulZ must not open anything,
  and the next start tries again. The library is never a mix of both, and nothing of the old one is ever deleted.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import sqlite3
import time
import zipfile
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Iterator
from urllib.parse import quote

from . import config, db as db_mod, recycle, transfer
from .db import Database, LibraryBusy, backup_library

Progress = Callable[[int, int, str], None]

PREFIX = "RulZ library backup"
FORMAT = 1                       # of the zip. A backup with a higher one is refused
MANIFEST, DB_NAME, FACES = "manifest.json", "library.db", "faces"

RESTORED_KEY = "restored_from"   # library setting, JSON: {"at", "created", "file"} of the backup it came from
REBUILD_KEY = "rebuild_files"    # library setting: thumbnails and face pictures are missing (see rebuild.py)

WORK = "backup-work"             # in the data folder: the copy of the library while a backup is made
STAGED = "restore-staged"        # in the data folder: an unpacked backup that waits for the next start
MARKER = "restore.json"
STRAY = "unexpected files"       # in before-restore-...: what turned up in the data folder during a restore

_BLOCK = 1 << 20
_FACE_NAME = re.compile(r"faces/([0-9a-f]{2})/([1-9]\d{0,17})\.jpg", re.ASCII)
_MAX_MANIFEST = 1 << 20          # also of the marker
_MAX_DATE = 32_000_000_000       # the year 2984: Windows can't show a date after 3000
_DAY = 86400
_MAX_CROP = 64 << 20
_FULL = (errno.ENOSPC, errno.EFBIG, getattr(errno, "EDQUOT", errno.ENOSPC))
_UNDO_TABLES = ("undo_values", "undo_changes", "undo_steps")
# What every library has that a backup can have been made of. Not all tables of today: a backup of an older version is
# fine without the ones that came later (opening it adds them).
_NEEDED = {
    "folders": {"id", "path"},
    "photos": {"id", "folder_id", "path", "size", "mtime", "fp", "taken_at", "faces_done", "favorite", "kind"},
    "people": {"id", "name", "hidden", "cover_face_id"},
    "faces": {"id", "photo_id", "x", "y", "w", "h", "embedding", "person_id", "assigned_by", "ignored", "manual"},
    "rejections": {"face_id", "person_id"},
    "albums": {"id", "name"},
    "album_photos": {"album_id", "photo_id"},
    "ai_tags": {"photo_id", "tags"},
    "recycle_guards": {"guard_path", "original_path"},
    "settings": {"key", "value"},
}


class BackupError(Exception):
    """Why a backup or restore can't be done, in plain words for the user."""


class Cancelled(BackupError):
    """The user stopped it. Nothing is left behind."""


@dataclass
class Info:
    """What a backup says about itself."""
    path: str
    created: float               # when it was made (unix seconds)
    app_version: str
    photos: int                  # photos and videos in the library
    people: int
    faces: int
    has_faces: bool              # the face pictures are in it
    missing_crops: int           # face pictures that weren't there when it was made
    size: int                    # of the zip
    library: str                 # which library it is of (see library_tag)
    manifest: dict

    @property
    def date_text(self) -> str:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(self.created))


@dataclass
class BackupResult:
    path: str
    photos: int
    people: int
    faces: int
    missing_crops: int
    size: int

    def summary(self) -> str:
        from .duplicates import size_text

        def count(n: int, one: str, more: str) -> str:
            return f"{n:,} {one if n == 1 else more}"

        text = (f"Library backed up: {count(self.photos, 'photo', 'photos')}, {count(self.people, 'person', 'people')}"
                f" and {count(self.faces, 'face', 'faces')} ({size_text(self.size)}). The photos themselves are not "
                "in it.")
        if self.missing_crops:
            text += (f" {count(self.missing_crops, 'face picture was', 'face pictures were')} missing; after a restore "
                     "RulZ makes them again from the photos.")
        return text


@dataclass
class RestoreOutcome:
    status: str                  # "done" or "failed"
    message: str                 # for the user
    old_library: str | None = None  # the folder the library from before is in (done); None: there was none, or it is
    #                                 back in its place
    usable: bool = True          # False: it is neither the old nor the new library yet, so nothing may open it


# ---- small helpers ---------------------------------------------------------------------------------------------------
class _Meter:
    """Counts what is done, tells the window now and then, and stops everything when the user cancels."""

    def __init__(self, progress: Progress | None, should_stop: Callable[[], bool] | None, cancelled: str):
        self.progress, self.should_stop, self.cancelled = progress, should_stop or (lambda: False), cancelled
        self.done = self.total = 0
        self._told = 0.0

    def check(self) -> None:
        if self.should_stop():
            raise Cancelled(self.cancelled)

    def say(self, text: str) -> None:
        self.check()
        if self.progress is not None:
            self.progress(self.done, self.total, text)
        self._told = time.monotonic()

    def add(self, n: int, text: str) -> None:
        self.check()
        self.done += n
        if self.progress is not None and time.monotonic() - self._told > 0.1:
            self.progress(min(self.done, self.total), self.total, text)
            self._told = time.monotonic()

    @contextmanager
    def watch(self, conn: sqlite3.Connection):
        """Long statements on ``conn`` stop too when the user cancels."""
        conn.set_progress_handler(lambda: int(self.should_stop()), 100_000)
        try:
            yield
        except sqlite3.OperationalError:
            self.check()
            raise
        finally:
            conn.set_progress_handler(None, 0)


def _blocks(size: int) -> int:
    return size // _BLOCK + 1


def _is_full(e: BaseException) -> bool:
    return (getattr(e, "errno", None) in _FULL
            or getattr(e, "sqlite_errorcode", 0) & 0xFF == sqlite3.SQLITE_FULL)


@contextmanager
def _writing_to(folder: Path | str, what: str):
    """Turns what can go wrong while files are written in ``folder`` into a message for the user."""
    try:
        yield
    except (OSError, sqlite3.Error) as e:
        if _is_full(e):
            raise BackupError(f"{what}: there isn't enough room on the drive of {folder}. Free some space or choose "
                              "another drive.") from e
        raise BackupError(f"{what}: {folder} can't be written to ({transfer._why(e)}).") from e


def _discard(path: Path) -> None:
    """Remove one of RulZ's own temporary files or folders; what can't be removed now goes the next time."""
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink()
    except OSError:
        pass


def _there(path: Path) -> bool:
    """Is something at ``path``? Only "not found" means no: any other answer is an error, never a guess."""
    try:
        os.lstat(path)
        return True
    except FileNotFoundError:
        return False


def _sync_folder(folder: Path) -> None:
    """Renames in ``folder`` reach the disk now, before the next step. Windows (NTFS) keeps them in order by itself."""
    if os.name == "nt":
        return
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def library_tag() -> str:
    """Tells the backups of this library on this PC from those of another one that share a folder: ``prune`` only ever
    removes its own. A digest, so the backup doesn't tell the PC's name."""
    where = os.path.normcase(os.path.abspath(config.data_dir()))
    return hashlib.sha256(f"{platform.node()}\0{where}".encode("utf-8", "surrogatepass")).hexdigest()[:12]


def _version(text) -> tuple[int, ...]:
    return tuple(int(n) for n in str(text).split("."))


def _counts(conn: sqlite3.Connection) -> dict[str, int]:
    one = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
    return {"photos": one("SELECT COUNT(*) FROM photos"),
            "people": one("SELECT COUNT(*) FROM people p WHERE EXISTS(SELECT 1 FROM faces f WHERE f.person_id=p.id AND "
                          "f.ignored=0)"),
            "faces": one("SELECT COUNT(*) FROM faces WHERE ignored=0")}


# ---- making a backup -------------------------------------------------------------------------------------------------
def create(dest_dir: str | Path, progress: Progress | None = None, should_stop: Callable[[], bool] | None = None,
           faces: bool = True, prefix: str = PREFIX) -> BackupResult:
    """Back up the library into a new zip in ``dest_dir``. Raises BackupError (Cancelled when the user stopped it); then
    nothing is left there. Edits made meanwhile are in it or not, each as a whole. ``faces=False``: without the face
    pictures (small and quick; after a restore they are made again from the photos)."""
    root, dest = config.data_dir(), Path(os.path.abspath(dest_dir))
    if not dest.is_dir():
        raise BackupError(f"The backup folder can't be found: {dest}. If it is on another drive, connect that drive "
                          "and try again.")
    if _inside_own_folders(dest, root):
        raise BackupError(f"{dest} is a folder RulZ uses for its own files. Please choose another folder for your "
                          "backups.")
    library = config.db_path()
    if not library.exists():
        raise BackupError("There is no library to back up yet.")
    meter = _Meter(progress, should_stop, "The backup was cancelled. Nothing was saved.")
    meter.say("Backing up your library…")
    _remove_stale(dest)
    work, tmp = root / WORK, None
    _discard(work)
    try:
        with _writing_to(root, "The backup couldn't be made"):
            work.mkdir(exist_ok=True)
        copy = work / DB_NAME
        ids, about = _copy_library(library, copy, root, meter)
        if not faces:
            ids = []
        name = f"{prefix} {time.strftime('%Y-%m-%d %H%M')}.zip"
        with _writing_to(dest, "The backup couldn't be saved"):
            meter.total = 2 * (_blocks(copy.stat().st_size) + len(ids))  # written, then read back
            tmp = dest / f"{name}.{library_tag()}.{secrets.token_hex(4)}.part"
            with open(tmp, "xb") as f:
                manifest = _write_zip(f, copy, ids, {**about, "has_faces": faces}, meter)
                f.flush()
                os.fsync(f.fileno())
        try:
            with _open_zip(tmp) as zf:
                if _read_manifest(zf, tmp) != manifest:
                    raise BackupError("other contents")
                _read_through(zf, manifest, None, meter, "Checking the backup…")
        except Cancelled:
            raise
        except BackupError as e:
            raise BackupError(f"The backup couldn't be saved: what was written to {dest} doesn't read back right. The "
                              "drive may be failing; please try another one.") from e
        meter.check()
        with _writing_to(dest, "The backup couldn't be saved"):
            final = _take_name(tmp, dest, name)
            size = os.path.getsize(final)
        return BackupResult(str(final), about["photos"], about["people"], about["faces"], manifest["missing_crops"],
                            size)
    finally:
        if tmp is not None:
            _discard(tmp)
        _discard(work)


def _inside_own_folders(dest: Path, root: Path) -> bool:
    """A restore moves these folders away, and temporary ones are emptied: no place for a backup."""
    at, own = (os.path.normcase(os.path.realpath(p)) for p in (dest, root))
    return any(at == os.path.join(own, n) or at.startswith(os.path.join(own, n) + os.sep)
               for n in ("thumbs", FACES, "undo", WORK, STAGED))


def _remove_stale(dest: Path) -> None:
    """Unfinished backups of a RulZ that was stopped. Only this library's: another PC may be writing one here now. One
    of those is only removed when nobody has written to it for days."""
    pattern = re.compile(r".+ \d{4}-\d\d-\d\d \d{4}\.zip\.([0-9a-f]{12})\.[0-9a-f]{8}\.part", re.ASCII)
    tag = library_tag()
    try:
        with os.scandir(dest) as it:
            found = [(e, m) for e in it if (m := pattern.fullmatch(e.name)) and e.is_file(follow_symlinks=False)]
        for e, m in found:
            if m[1] == tag or time.time() - e.stat().st_mtime > 3 * 86400:
                _discard(Path(e.path))
    except OSError:
        pass


def _copy_library(library: Path, copy: Path, root: Path, meter: _Meter) -> tuple[list[tuple[int, bool]], dict]:
    """Copy the library and take out what doesn't belong in a backup. Returns [(face id, "not a face")] and counts."""
    busy = "Another program is using your library right now. Please close it and try the backup again."
    damaged = ("Your library file is damaged, so a backup of it could not be restored. Your older backups are not "
               "touched: restore one of them, or keep a copy of ")
    try:
        with _writing_to(root, "The backup couldn't be made"):
            try:
                _can_be_read(library)
                backup_library(library, copy)
            except LibraryBusy as e:
                raise BackupError(busy) from e
            meter.check()
            conn = sqlite3.connect(str(copy), isolation_level=None)
            try:
                with meter.watch(conn):
                    # One file from here on, and nothing of this copy has to survive a power cut.
                    conn.execute("PRAGMA journal_mode=DELETE")
                    conn.execute("PRAGMA synchronous=OFF")
                    if conn.execute("PRAGMA integrity_check(1)").fetchone()[0] != "ok":
                        raise BackupError(f"{damaged}{library}.")
                    have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    for table in _UNDO_TABLES:  # the steps' set-aside pictures aren't in the backup
                        if table in have:
                            conn.execute(f"DELETE FROM {table}")
                    if "recycle_guards" in have:  # with a row RulZ can't have made, the backup would be refused
                        bad = [(r[0],) for r in conn.execute("SELECT id, guard_path, original_path FROM recycle_guards")
                               if not recycle.is_guard(r[1], r[2])]
                        conn.executemany("DELETE FROM recycle_guards WHERE id=?", bad)
                    # None is kept there today (the AI key is in ai_settings.json, which isn't backed up). In case one
                    # ever is: a backup goes to other drives and into the cloud.
                    conn.execute("DELETE FROM settings WHERE key LIKE '%api_key%' OR key LIKE '%apikey%' OR key LIKE "
                                 "'%password%' OR key LIKE '%secret%' OR key LIKE '%token%'")
                    conn.execute("VACUUM")  # deleted rows would still be in the file
                    about = _counts(conn)
                    # Some very old libraries have rows that refer to nothing: no damage, so a restore must not mind.
                    about["loose_ends"] = len(conn.execute("PRAGMA foreign_key_check").fetchall())
                    ids = [(r[0], bool(r[1])) for r in conn.execute("SELECT id, ignored FROM faces ORDER BY id")]
            finally:
                conn.close()
    except BackupError as e:
        if isinstance(e.__cause__, sqlite3.DatabaseError) and _damaged(e.__cause__):
            raise BackupError(f"{damaged}{library}.") from e
        raise
    return ids, about


def _can_be_read(library: Path) -> None:
    """Raises LibraryBusy when another program keeps everyone out. Asked first: SQLite's backup, as Python calls it,
    waits for that program without an end."""
    conn = sqlite3.connect(str(library), timeout=db_mod.BUSY_WAIT)
    try:
        conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
    except sqlite3.OperationalError as e:
        if getattr(e, "sqlite_errorcode", 0) & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise LibraryBusy(str(e)) from e
        raise
    finally:
        conn.close()


def is_damage(e: sqlite3.Error) -> bool:
    """Does the error say that the library's file is damaged, so that a backup is what helps?"""
    return _damaged(e) or "malformed" in str(e)


def _damaged(e: sqlite3.Error) -> bool:
    """The file is no (whole) database, or its drive can't read all of it. Not: it is in use, or can't be written."""
    code = getattr(e, "sqlite_errorcode", 0)
    return code & 0xFF in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB) or code in (
        sqlite3.SQLITE_IOERR_READ, sqlite3.SQLITE_IOERR_SHORT_READ, sqlite3.SQLITE_IOERR_CORRUPTFS)


def _entry(name: str, how: int) -> zipfile.ZipInfo:
    now = time.localtime()[:6]
    info = zipfile.ZipInfo(name, now if 1980 <= now[0] <= 2107 else (1980, 1, 1, 0, 0, 0))
    info.compress_type = how
    return info


def _write_zip(f: BinaryIO, copy: Path, ids: list[tuple[int, bool]], about: dict, meter: _Meter) -> dict:
    with zipfile.ZipFile(f, "w", allowZip64=True) as zf:
        size, digest = 0, hashlib.sha256()
        with open(copy, "rb") as src, zf.open(_entry(DB_NAME, zipfile.ZIP_DEFLATED), "w", force_zip64=True) as out:
            while block := src.read(_BLOCK):
                out.write(block)
                digest.update(block)
                size += len(block)
                meter.add(1, "Backing up your library…")
        crops = _Crops()
        missing: list[tuple[int, bool]] = []

        def put(face_id: int, path: Path) -> bool:
            try:
                with recycle.open_unlocked(str(path)) as src:  # a face the user deletes meanwhile isn't kept from it
                    data = src.read(_MAX_CROP + 1)
            except OSError:
                return False
            if not data or len(data) > _MAX_CROP:
                return False
            name = f"{FACES}/{face_id % 256:02x}/{face_id}.jpg"
            zf.writestr(_entry(name, zipfile.ZIP_STORED), data)
            crops.add(name, data)
            return True

        for n, (face_id, ignored) in enumerate(ids, 1):
            meter.add(1, f"Backing up the pictures of your people… {n:,} of {len(ids):,}")
            if not put(face_id, config.face_crop_path(face_id)):
                missing.append((face_id, ignored))
        if missing:  # a face deleted since the copy was made has its picture set aside for an undo
            aside = {p.stem: p for p in (config.data_dir() / "undo").glob("*/*.jpg")}
            missing = [(i, ignored) for i, ignored in missing if str(i) not in aside or not put(i, aside[str(i)])]
        manifest = {
            "app": config.APP_NAME, "format": FORMAT, "app_version": config.APP_VERSION, "created": time.time(),
            "library": library_tag(), **about,
            # "not a face" marks have a picture too, but nobody sees it: its absence isn't worth a word
            "missing_crops": sum(not ignored for _, ignored in missing),
            "parts": {DB_NAME: {"size": size, "sha256": digest.hexdigest()}, FACES: crops.part()},
        }
        zf.writestr(_entry(MANIFEST, zipfile.ZIP_DEFLATED), json.dumps(manifest, indent=1))
    return manifest


class _Crops:
    """One digest over all face pictures, in the order they are in the zip: their names, sizes and contents."""

    def __init__(self):
        self.count = self.size = 0
        self._digest = hashlib.sha256()

    def add(self, name: str, data: bytes) -> None:
        self.count += 1
        self.size += len(data)
        self._digest.update(f"{name}:{len(data)}\n".encode())
        self._digest.update(data)

    def part(self) -> dict:
        return {"count": self.count, "size": self.size, "sha256": self._digest.hexdigest()}


def _take_name(tmp: Path, dest: Path, name: str) -> Path:
    """Give the finished backup its name, or the next free "name (2)": never over another file."""
    for cand in transfer._candidates(name):
        for left in reversed(range(MOVE_TRIES)):
            try:
                transfer._claim(str(tmp), str(dest / cand))
                return dest / cand
            except FileExistsError:
                break
            except PermissionError:  # a virus scanner looks at the new file
                if not left:
                    raise
                time.sleep(MOVE_WAIT)
    raise AssertionError  # there is always a next name


# ---- reading a backup ------------------------------------------------------------------------------------------------
DAMAGED = "This backup is damaged or incomplete, so it can't be used. Your library wasn't changed."
NOT_OURS = "This file isn't a RulZ Image Organizer library backup."

_READ_ERRORS = (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError, ValueError, KeyError)


@contextmanager
def _open_zip(path: str | Path) -> Iterator[zipfile.ZipFile]:
    try:
        f = open(path, "rb")
    except FileNotFoundError as e:
        raise BackupError(f"The backup can't be found: {path}") from e
    except OSError as e:
        raise BackupError(f"The backup can't be read ({transfer._why(e)}): {path}") from e
    with f:
        try:
            head = f.read(4)
            f.seek(0)
            zf = zipfile.ZipFile(f)
        except OSError as e:
            raise BackupError(f"The backup can't be read ({transfer._why(e)}): {path}") from e
        except _READ_ERRORS as e:
            raise BackupError(DAMAGED if head == b"PK\x03\x04" else NOT_OURS) from e
        with zf:
            yield zf


def _data(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> Iterator[bytes]:
    """The contents of one file in the zip, never more than it says it holds."""
    try:
        with zf.open(info) as src:
            while block := src.read(_BLOCK):
                yield block
    except _READ_ERRORS as e:
        raise BackupError(DAMAGED) from e
    except OSError as e:
        raise BackupError(f"The backup can't be read ({transfer._why(e)}). Your library wasn't changed.") from e


def _number(value, least: float = 0) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and least <= value < 1 << 62


def _is_date(value) -> bool:
    return _number(value) and value < _MAX_DATE


def _shallow(value, levels: int = 4) -> bool:
    """JSON of ours is nested three deep. One nested without end makes whatever looks at it later fail."""
    if isinstance(value, (dict, list)):
        return levels > 0 and all(_shallow(v, levels - 1)
                                  for v in (value.values() if isinstance(value, dict) else value))
    return True


def _read_manifest(zf: zipfile.ZipFile, path: str | Path) -> dict:
    found = [i for i in zf.infolist() if i.filename == MANIFEST]
    if len(found) != 1 or found[0].file_size > _MAX_MANIFEST:
        raise BackupError(NOT_OURS)
    raw = b"".join(_data(zf, found[0]))
    try:
        m = json.loads(raw)
    except (ValueError, RecursionError) as e:
        raise BackupError(NOT_OURS) from e
    if not isinstance(m, dict) or m.get("app") != config.APP_NAME:
        raise BackupError(NOT_OURS)
    if not _shallow(m) or not isinstance(m.get("app_version"), str):
        raise BackupError(DAMAGED)
    try:
        version = _version(m["app_version"])
    except ValueError as e:
        raise BackupError(DAMAGED) from e
    if not isinstance(m.get("format"), int):
        raise BackupError(DAMAGED)
    if m["format"] > FORMAT or version > _version(config.APP_VERSION):
        raise BackupError(f"This backup was made by a newer version of RulZ Image Organizer ({m['app_version']}). "
                          f"Update RulZ (this is {config.APP_VERSION}), then try again.")
    parts = m.get("parts")
    ok = (isinstance(parts, dict) and set(parts) == {DB_NAME, FACES} and all(
        isinstance(p, dict) and isinstance(p.get("sha256"), str) and isinstance(p.get("size"), int)
        and _number(p["size"]) for p in parts.values())
        and isinstance(parts[FACES].get("count"), int) and _is_date(m.get("created"))
        and all(isinstance(m.get(k), int) and _number(m[k])
                for k in ("photos", "people", "faces", "missing_crops", "loose_ends")))
    if not ok:
        raise BackupError(DAMAGED)
    return m


def _listing(zf: zipfile.ZipFile, manifest: dict) -> list[zipfile.ZipInfo]:
    """The files in the zip besides the manifest. Refused when anything is in it that RulZ doesn't put there, so no
    name can lead out of the folder it is unpacked into."""
    out, seen = [], set()
    for info in zf.infolist():
        name = info.filename
        if name in seen:
            raise BackupError(DAMAGED)
        seen.add(name)
        if name == MANIFEST:
            continue
        m = _FACE_NAME.fullmatch(name)
        if name == DB_NAME:
            if info.file_size != manifest["parts"][DB_NAME]["size"]:
                raise BackupError(DAMAGED)
        elif m is None or int(m[2]) % 256 != int(m[1], 16) or not 0 < info.file_size <= _MAX_CROP:
            raise BackupError(DAMAGED)
        out.append(info)
    if DB_NAME not in seen or len(out) - 1 != manifest["parts"][FACES]["count"] or \
            sum(i.file_size for i in out if i.filename != DB_NAME) != manifest["parts"][FACES]["size"]:
        raise BackupError(DAMAGED)
    return out


def _read_through(zf: zipfile.ZipFile, manifest: dict, into: Path | None, meter: _Meter, text: str) -> None:
    """Read everything and compare it with the manifest's checksums; ``into``: unpack it there as well."""
    crops, folders = _Crops(), set()
    for info in _listing(zf, manifest):
        if info.filename == DB_NAME:
            digest = hashlib.sha256()
            out = open(into / DB_NAME, "xb") if into is not None else None
            try:
                for block in _data(zf, info):
                    digest.update(block)
                    if out is not None:
                        out.write(block)
                    meter.add(1, text)
            finally:
                if out is not None:
                    out.close()
            if digest.hexdigest() != manifest["parts"][DB_NAME]["sha256"]:
                raise BackupError(DAMAGED)
            continue
        data = b"".join(_data(zf, info))
        crops.add(info.filename, data)
        if into is not None:
            path = into.joinpath(*info.filename.split("/"))  # checked by _listing
            if path.parent not in folders:
                path.parent.mkdir(parents=True, exist_ok=True)
                folders.add(path.parent)
            with open(path, "xb") as f:
                f.write(data)
        meter.add(1, text)
    if crops.part() != manifest["parts"][FACES]:
        raise BackupError(DAMAGED)


def inspect(path: str | Path) -> Info:
    """What the backup at ``path`` is, from its manifest: quick, its contents are only checked by ``stage_restore``.
    Raises BackupError with the reason when it can't be used."""
    with _open_zip(path) as zf:
        m = _read_manifest(zf, path)
        _listing(zf, m)
    try:
        size = os.path.getsize(path)
    except OSError as e:
        raise BackupError(f"The backup can't be read ({transfer._why(e)}): {path}") from e
    return Info(str(path), float(m["created"]), str(m["app_version"]), m["photos"], m["people"], m["faces"],
                bool(m.get("has_faces")), m["missing_crops"], size, str(m.get("library", "")), m)


def list_backups(dest_dir: str | Path, prefix: str | None = PREFIX) -> list[Info]:
    """The backups in a folder that can be read, newest first. By their names first, so that no other zip is ever
    opened. ``prefix`` None: also the ones RulZ made under another prefix."""
    start = re.escape(prefix) if prefix is not None else ".+"
    pattern = re.compile(start + r" \d{4}-\d\d-\d\d \d{4}( \(\d+\))?\.zip", re.ASCII)
    out = []
    try:
        with os.scandir(dest_dir) as it:
            paths = [e.path for e in it if pattern.fullmatch(e.name) and e.is_file(follow_symlinks=False)]
    except OSError:
        return []
    for path in paths:
        try:
            out.append(inspect(path))
        except BackupError:
            pass
    return sorted(out, key=lambda i: (i.created, i.path), reverse=True)


def _spelled(path: str | Path) -> str:
    return os.path.normcase(os.path.realpath(path))


def prune(dest_dir: str | Path, keep: int, prefix: str = PREFIX, new: str | Path | None = None) -> list[str]:
    """Delete this library's oldest backups in a folder, all but the newest ``keep`` (at least one). Only files with a
    backup's name and a readable manifest of this library: never one of another PC that shares the folder, a damaged one
    (somebody may want to look at it), or another prefix. Returns the deleted paths.

    ``new``: the backup just made. It always stays and is one of the kept, whatever its date says: the clock may have
    been wrong before. For the same reason a backup from the future (more than a day) neither counts nor goes.

    A backup without any photo never pushes out one that has some: after a library was lost and RulZ started with an
    empty one, those are what the user needs. While ``new`` is empty (or can't be read) nothing goes at all, and later
    the empty ones go first."""
    ours = [i for i in list_backups(dest_dir, prefix) if i.library == library_tag()]
    places = max(1, int(keep))
    if new is not None:
        made = [i for i in ours if _spelled(i.path) == _spelled(new)]
        if not made or not made[0].photos:
            return []
        ours.remove(made[0])
        places -= 1
    ours = [i for i in ours if i.created <= time.time() + _DAY]
    ours.sort(key=lambda i: not i.photos)  # the newest first still, but the empty ones last
    gone = []
    for info in ours[places:]:
        try:
            os.unlink(info.path)
            gone.append(info.path)
        except OSError:
            pass  # in use, or read-only: the next time
    return gone


# ---- restore, first half: check and unpack ---------------------------------------------------------------------------
def stage_restore(path: str | Path, progress: Progress | None = None,
                  should_stop: Callable[[], bool] | None = None, damaged: bool = False) -> None:
    """Check the backup at ``path`` completely and unpack it beside the library, for ``finish_restore`` at the next
    start. The library itself isn't changed, except that photos on their way to the Recycle Bin are dealt with. Raises
    BackupError (Cancelled when the user stopped it); then nothing is waiting. ``damaged``: the library can't be opened
    any more (app.py found that out at the start), so nothing about it can stand in the way of the restore."""
    root = config.data_dir()
    info = inspect(path)
    meter = _Meter(progress, should_stop, "The restore was cancelled. Your library wasn't changed.")
    meter.say("Checking the backup…")
    if not cancel_staged():
        raise BackupError("An earlier restore isn't finished yet. Restart RulZ to finish it, then try again.")
    _settle_recycle_bin(config.db_path(), damaged)
    staged, ready = root / STAGED, False
    with _writing_to(root, "The backup couldn't be unpacked"):
        _check_room(root, info)
        if _there(staged):
            raise BackupError(f"{staged} is left from an earlier try and can't be removed: another program has it "
                              "open. Close it, or restart your PC, then try again.")
        try:
            parts = info.manifest["parts"]
            meter.total = _blocks(parts[DB_NAME]["size"]) + parts[FACES]["count"]
            staged.mkdir()
            with _open_zip(path) as zf:
                if _read_manifest(zf, path) != info.manifest:
                    raise BackupError("The backup changed while it was checked. Please try again.")
                _read_through(zf, info.manifest, staged, meter, "Checking the backup…")
            restored = json.dumps({"at": time.time(), "created": info.created, "file": os.path.basename(path)})
            _prepare_library(staged / DB_NAME, info, restored, meter)
            size, digest = _digest(staged / DB_NAME, meter)
            new = ([FACES] if _there(staged / FACES) else []) + [DB_NAME]
            meter.check()
            _write_marker(root, {"format": FORMAT, "phase": "staged", "created": info.created, "restored": restored,
                                 "db": {"size": size, "sha256": digest}, "new": new, "old": [], "old_dir": ""})
            ready = True
        finally:
            if not ready:
                _discard(root / MARKER)
                _discard(root / (MARKER + ".tmp"))
                _discard(staged)


def _check_room(root: Path, info: Info) -> None:
    parts = info.manifest["parts"]
    # Unpacked, and once more the library: opening it for the first time writes to it.
    need = 2 * parts[DB_NAME]["size"] + parts[FACES]["size"] + 4096 * parts[FACES]["count"] + (64 << 20)
    free = shutil.disk_usage(root).free
    if free < need:
        from .duplicates import size_text

        raise BackupError(f"There isn't enough room to restore this backup: it needs {size_text(need)} on the drive of "
                          f"{root}, and {size_text(free)} are free. Your library wasn't changed.")


def _settle_recycle_bin(library: Path, damaged: bool = False) -> None:
    """Photos that a stopped RulZ left on their way to the Recycle Bin get their names back, or are finished. The row
    may be the only record of a photo's hidden second name, and the restored library wouldn't know it."""
    if not library.exists():
        return
    try:
        db = Database(library)
        try:
            recycle.recover_guards(db)
            left = db.one("SELECT COUNT(*) FROM recycle_guards")[0]
        finally:
            db.close()
    except sqlite3.Error as e:
        # A damaged library can't be asked, and is what a backup is for. It is kept as it is with all it knows.
        if damaged or is_damage(e):
            return
        raise BackupError("Your library can't be checked right now, because another program is using it or its drive "
                          f"can't be written to ({e}). Nothing was changed.") from e
    if left and not damaged:  # a damaged one can't be scanned; the record stays in it, and it is kept
        raise BackupError(f"{left:,} {'photo is' if left == 1 else 'photos are'} still on the way to the Recycle Bin, "
                          "and only your present library knows about it. Connect the drive with your photos, close "
                          "programs that have photos open, scan the library once, then try again.")


def _prepare_library(path: Path, info: Info, restored: str, meter: _Meter) -> None:
    """Check the unpacked library, open it once with this version (what doesn't open here must never replace a library
    that does), and note in it where it came from."""
    try:
        conn = sqlite3.connect(str(path), isolation_level=None)
        try:
            with meter.watch(conn):
                conn.execute("PRAGMA trusted_schema=OFF")
                if conn.execute("PRAGMA integrity_check(1)").fetchone()[0] != "ok":
                    raise BackupError(DAMAGED)
                for table, columns in _NEEDED.items():
                    if not columns <= {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}:
                        raise BackupError(DAMAGED)
                if len(conn.execute("PRAGMA foreign_key_check").fetchall()) > info.manifest["loose_ends"]:
                    raise BackupError(DAMAGED)
                if not all(recycle.is_guard(*r) for r in conn.execute(
                        "SELECT guard_path, original_path FROM recycle_guards")):
                    raise BackupError(DAMAGED)  # the next scan would delete or rename the files it names
                if any(info.manifest[k] != n for k, n in _counts(conn).items()):
                    raise BackupError(DAMAGED)
        finally:
            conn.close()
        db = Database(path)
        try:
            with db.transaction():
                for table in _UNDO_TABLES:
                    db.x(f"DELETE FROM {table}")
                db.set_setting(RESTORED_KEY, restored)
                db.set_setting(REBUILD_KEY, "1")
            db.x("PRAGMA journal_mode=DELETE")  # one file, so that it can be moved
        finally:
            db.close()
    except sqlite3.Error as e:
        if _is_full(e):
            raise
        raise BackupError(DAMAGED) from e
    if any(_there(path.with_name(DB_NAME + end)) for end in ("-wal", "-journal")):
        raise BackupError("The unpacked library couldn't be saved completely. Please try again.")
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


def _digest(path: Path, meter: _Meter | None = None) -> tuple[int, str]:
    size, digest = 0, hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(_BLOCK):
            size += len(block)
            digest.update(block)
            if meter is not None:
                meter.check()
    return size, digest.hexdigest()


def cancel_staged() -> bool:
    """Forget a restore that waits for the next start. False when there is one that has begun to move files: only
    ``finish_restore`` can end that."""
    root = config.data_dir()
    try:
        state = _read_marker(root)
    except (OSError, _Unreadable):
        return False
    if state is not None:
        if state["phase"] not in ("staged", "done", "failed"):
            return False
        try:
            _retry(lambda: os.unlink(root / MARKER))  # first: without it nothing is waiting
        except OSError:
            return False
    _discard(root / STAGED)
    return True


# ---- restore, second half: change places -----------------------------------------------------------------------------
# What a library is made of. The database is the first to leave and the last to arrive, so while it is in its place
# nothing else has begun to move (_unreadable goes by that). Everything else in the data folder stays: the lock,
# settings.ini, the AI's settings and log, and the copies from before 1.10.0.
ITEMS = (DB_NAME, DB_NAME + "-wal", DB_NAME + "-shm", DB_NAME + "-journal", "thumbs", FACES, "undo")
PHASES = ("staged", "moving", "placing", "rollback-out", "rollback-in", "done", "failed")

MOVE_TRIES, MOVE_WAIT = 20, 0.5  # a virus scanner or the search index lets go of a file after a moment


class _Unreadable(Exception):
    """The marker is there, but it can't be understood."""


class _Lost(Exception):
    """A restored file isn't where it was put."""


def _retry(action: Callable[[], None]) -> None:
    for left in reversed(range(MOVE_TRIES)):
        try:
            return action()
        except (FileNotFoundError, FileExistsError):
            raise
        except OSError as e:
            if not left or _is_full(e):
                raise
            time.sleep(MOVE_WAIT)


def _move(src: Path, dst: Path) -> None:
    """Rename, on one drive: it happens or it doesn't. Never onto something."""
    if _there(dst):
        raise FileExistsError(errno.EEXIST, "a file is in the way", str(dst))
    _retry(lambda: os.rename(src, dst))


def _write_marker(root: Path, state: dict) -> None:
    """Whole or not at all, and on the disk before anything that follows from it is done."""
    tmp = root / (MARKER + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f)
        f.flush()
        os.fsync(f.fileno())
    _sync_folder(root)  # the moves before it
    _retry(lambda: os.replace(tmp, root / MARKER))
    _sync_folder(root)


def _read_start(path: Path, size: int) -> bytes:
    with open(path, "rb") as f:
        return f.read(size)


def _read_marker(root: Path) -> dict | None:
    data: list[bytes] = []
    try:
        _retry(lambda: data.append(_read_start(root / MARKER, _MAX_MANIFEST + 1)))
    except FileNotFoundError:
        return None
    try:
        s = json.loads(data[-1])  # cut off when it is too long: then it isn't JSON
        folder = s["old_dir"]
        ok = (_shallow(s) and s["format"] == FORMAT and s["phase"] in PHASES and set(s["old"]) <= set(ITEMS)
              and s["new"] and set(s["new"]) <= {DB_NAME, FACES} and s["new"][-1] == DB_NAME and isinstance(folder, str)
              and re.fullmatch(r"(before-restore-[\w ()-]+)?", folder)
              and (folder or s["phase"] in ("staged", "failed"))
              and isinstance(s["db"]["sha256"], str) and isinstance(s["restored"], str) and _is_date(s["created"]))
    except (ValueError, KeyError, TypeError, IndexError, RecursionError):
        ok = False
    if not ok:
        raise _Unreadable
    return s


def finish_restore() -> RestoreOutcome | None:
    """Put a restored library that waits (``stage_restore``) in its place, or go on with that where an earlier start
    stopped. None when nothing waits. Must run while no other RulZ has this library and before anything opens it. Never
    raises. See the top of this file."""
    root = config.data_dir()
    try:
        state = _read_marker(root)
        if state is None:
            for name in (STAGED, WORK, MARKER + ".tmp"):  # of a RulZ that was stopped before it was ready
                if _there(root / name):
                    _discard(root / name)
            return None
        return _finish(root, state)
    except _Unreadable:
        return _unreadable(root)
    except Exception as e:  # noqa: BLE001 - whatever it is, nothing may open the library now
        return RestoreOutcome(
            "failed", f"RulZ couldn't finish restoring your library ({transfer._why(e)}). Nothing is lost.\n\nClose "
                      f"other programs that may be using the folder {root}, or restart your PC, then start RulZ again: "
                      "it goes on from here.", usable=False)


def _unreadable(root: Path) -> RestoreOutcome:
    try:
        untouched = _there(root / DB_NAME) and _there(root / STAGED / DB_NAME)
        if untouched:  # nothing was moved yet, or everything is back
            _retry(lambda: os.unlink(root / MARKER))
            _discard(root / STAGED)
            return RestoreOutcome("failed", "The backup couldn't be restored (RulZ's note about it is damaged). Your "
                                            "library is as it was. You can try the restore again.")
    except OSError:
        pass
    return RestoreOutcome(
        "failed", f"RulZ can't tell how far the restore of your library got: its note {MARKER} is damaged or was made "
                  f"by another version. Nothing was deleted. Your files are in {root}, and those of the library from "
                  "before are in the folder there whose name starts with before-restore.", usable=False)


def _finish(root: Path, state: dict) -> RestoreOutcome:
    why: str | None = None
    if state["phase"] == "staged":
        try:
            if _digest(root / STAGED / DB_NAME) != (state["db"]["size"], state["db"]["sha256"]) or \
                    not all(_there(root / STAGED / n) for n in state["new"]):
                raise _Lost("the unpacked backup isn't complete any more")
            _fold(root / DB_NAME)
            state.update(old=[n for n in ITEMS if _there(root / n)], old_dir=_new_folder_name(root))
            _write_marker(root, {**state, "phase": "moving"})
        except (OSError, _Lost) as e:  # nothing was moved
            return _give_up(root, state, transfer._why(e))
        state["phase"] = "moving"
    before = root / state["old_dir"]
    if state["phase"] in ("moving", "placing"):
        try:
            if state["phase"] == "moving":
                _move_out(root, before, state)
                _next(root, state, "placing")
            _place(root, before, state)
            _next(root, state, "done")
        except (OSError, _Lost) as e:
            why = transfer._why(e)
            state["why"] = why  # for a start that has to go on with it
            _next(root, state, "rollback-in" if state["phase"] == "moving" else "rollback-out")
    if state["phase"].startswith("rollback"):
        if state["phase"] == "rollback-out":
            _take_back(root, before, state)
            _next(root, state, "rollback-in")
        for name in reversed(ITEMS):  # the database last
            if name in state["old"] and _there(before / name):
                if _there(root / name):
                    _set_aside(root / name, before)
                _move(before / name, root / name)
        _next(root, state, "failed")
    if state["phase"] == "failed":
        return _give_up(root, state, str(state.get("why") or "it was stopped"))
    _tidy(root, before)
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(state["created"]))
    kept = str(before) if state["old"] and before.is_dir() else None
    return RestoreOutcome("done", f"Your library was restored from the backup of {when}."
                          + (f" The library you had before is kept in {kept}." if kept else ""), kept)


def _next(root: Path, state: dict, phase: str) -> None:
    if state["old_dir"] and (root / state["old_dir"]).is_dir():
        _sync_folder(root / state["old_dir"])
    _write_marker(root, {**state, "phase": phase})
    state["phase"] = phase


def _fold(library: Path) -> None:
    """Bring what is in the write-ahead log into the old database itself, so that it is one file again. When that isn't
    possible (it is damaged) the log is moved along with it."""
    if not library.is_file() or not library.stat().st_size:
        return
    try:
        conn = sqlite3.connect(str(library), timeout=5)
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        finally:
            conn.close()  # the last one to close it removes the log
    except sqlite3.Error:
        pass


def _new_folder_name(root: Path) -> str:
    name = f"before-restore-{time.strftime('%Y-%m-%d %H%M')}"
    return next(n for n in transfer._candidates(name) if not _there(root / n))


def _move_out(root: Path, before: Path, state: dict) -> None:
    if state["old"]:
        before.mkdir(exist_ok=True)
    for name in state["old"]:
        if not _there(root / name):
            continue  # moved before RulZ was stopped (or a log SQLite removed itself)
        if _there(before / name):  # the old one is out already: another program made this since
            _set_aside(root / name, before)
        else:
            _move(root / name, before / name)


def _place(root: Path, before: Path, state: dict) -> None:
    staged = root / STAGED
    if _there(staged / DB_NAME):  # it is the last one: until then nothing here may be left of another library
        for name in ITEMS:
            if _there(root / name) and (name not in state["new"] or _there(staged / name)):
                _set_aside(root / name, before)
    for name in state["new"]:
        if _there(staged / name):
            _move(staged / name, root / name)
        elif not _there(root / name):
            raise _Lost("a restored file has disappeared")
    if not _is_restored(root / DB_NAME, state):
        raise _Lost("the restored library was replaced by another file")


def _is_restored(library: Path, state: dict) -> bool:
    """Is this the library from the backup? Also when something has opened it since: it says so itself."""
    if _digest(library) == (state["db"]["size"], state["db"]["sha256"]):
        return True
    where = quote(str(library).replace("\\", "/"), errors="surrogatepass")
    try:  # immutable: only looks at it, and makes no files beside it
        conn = sqlite3.connect(f"file://{'' if where.startswith('/') else '/'}{where}?immutable=1", uri=True)
        try:
            row = conn.execute("SELECT value FROM settings WHERE key=?", (RESTORED_KEY,)).fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return False
    return row is not None and row[0] == state["restored"]


def _take_back(root: Path, before: Path, state: dict) -> None:
    """Everything old is out, so whatever is in the place of a library's file now is restored, or a stranger."""
    staged = root / STAGED
    for name in ITEMS:
        if not _there(root / name):
            continue
        ours = name in state["new"] and _there(staged) and not _there(staged / name)
        if ours and (name != DB_NAME or _is_restored(root / name, state)):
            _move(root / name, staged / name)
        else:
            _set_aside(root / name, before)


def _set_aside(path: Path, before: Path) -> None:
    """Something that nobody expected in the data folder (an older RulZ was started in between): kept, never deleted."""
    folder = before / STRAY
    folder.mkdir(parents=True, exist_ok=True)
    name = next(n for n in transfer._candidates(path.name) if not _there(folder / n))
    _move(path, folder / name)


def _give_up(root: Path, state: dict, why: str) -> RestoreOutcome:
    """The library is the old one, whole. The restore must not begin again by itself at a later start."""
    if not _tidy(root, root / state["old_dir"] if state["old_dir"] else None):
        _write_marker(root, {**state, "phase": "failed"})  # raises: then nothing is opened (finish_restore)
    return RestoreOutcome("failed", f"The backup couldn't be restored: {why}. Your library is as it was before. Close "
                                    "other programs that may be using RulZ's files, then try the restore again.")


def _tidy(root: Path, before: Path | None) -> bool:
    """The restore has ended: the marker goes, then what is left of the unpacked backup. False: the marker is there."""
    try:
        _retry(lambda: os.unlink(root / MARKER))
        _sync_folder(root)
    except FileNotFoundError:
        pass
    except OSError:
        return False
    _discard(root / STAGED)
    if before is not None:
        try:
            before.rmdir()  # only when it is empty: everything is back in its place
        except OSError:
            pass
    return True
