"""Make missing thumbnails and face pictures again from the photos and videos (no Qt here).

A backup holds no thumbnails, and maybe not every face picture. The scan makes both only while it analyzes a photo for
the first time, and analyzing the photos again would throw away what the user did with their faces. So this pass writes
the missing files and nothing else: no row of a photo or a face is changed.

A picture is only made from the very file its row is about. A file that is gone, changed, or on a drive that is away is
left for later, and so is a photo that waits for its analysis (its faces may be those of an older version of it).
``rebuild_files`` in the library's settings says that there is something to do, and stays until there isn't.
"""
from __future__ import annotations

import errno
import json
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import config, imaging, recycle, scanner, video
from .backup import REBUILD_KEY
from .db import Database, _chunks

Progress = Callable[[int, int, str], None]

# Library setting, JSON {photo id: how often}: videos RulZ began to read here and never came back from. A damaged video
# can bring the decoder down, and RulZ with it: after two times it is left alone, or RulZ would never start again.
TRIES_KEY = "rebuild_tries"
MAX_TRIES = 2
NOTIFY_EVERY = 1.5  # seconds between two calls of ``rewritten``


class _Later(Exception):
    """This one can't be done now, but a later pass may."""


class _Full(Exception):
    """Nothing more can be written."""


@dataclass
class _New:
    """What was made since ``rewritten`` was told."""
    photos: list[int]
    faces: list[int]


def needed(db: Database) -> bool:
    """A restore left files to make again."""
    return bool(db.get_setting(REBUILD_KEY))


def rebuild_files(db: Database, progress: Progress, should_stop: Callable[[], bool],
                  rewritten: scanner.Rewritten | None = None) -> int:
    """Write the thumbnails and face pictures that are missing; returns how many files were made. One photo at a time,
    the newest first, then the videos. Raises scanner.Cancelled; the next call goes on from there. ``rewritten(photo
    ids, face ids)`` hears which files are new, as from a scan. The ``rebuild_files`` setting goes once nothing is left
    but files that can be read and aren't pictures."""
    progress(0, 0, "Looking for missing thumbnails…")
    have_thumbs, have_crops = _made("thumbs"), _made("faces")
    faces: dict[int, list[int]] = {}  # photo -> its faces without a picture
    for face_id, photo_id in db.conn.execute("SELECT id, photo_id FROM faces"):
        if face_id not in have_crops:
            faces.setdefault(photo_id, []).append(face_id)
    del have_crops
    todo = [r[0] for r in db.conn.execute("SELECT id FROM photos ORDER BY kind, taken_at DESC, id DESC")
            if r[0] not in have_thumbs or r[0] in faces]
    del have_thumbs
    held = {r[0] for r in db.q(recycle.HELD)}
    away = scanner._away(db)
    left = made = 0
    new = _New([], [])
    last_notify = time.monotonic()

    def notify():
        nonlocal last_notify, made
        made += len(new.photos) + len(new.faces)
        if rewritten is not None and (new.photos or new.faces):
            rewritten(new.photos[:], new.faces[:])
        new.photos.clear()
        new.faces.clear()
        last_notify = time.monotonic()

    try:
        for n, photo_id in enumerate(todo, 1):
            if should_stop():
                raise scanner.Cancelled
            row = db.one("SELECT id, folder_id, path, size, mtime, fp, kind, faces_done, meta_done, error FROM photos "
                         "WHERE id=?", (photo_id,))
            if row is not None:
                try:
                    if photo_id in held or row["folder_id"] in away:
                        raise _Later
                    _rebuild_one(db, row, faces.get(photo_id, []), should_stop, new)
                except _Later:
                    left += 1
                except _Full:  # every other one would fail too
                    left += 1
                    break
            progress(n, len(todo), f"Making thumbnails again… {n:,} of {len(todo):,}")
            if time.monotonic() - last_notify > NOTIFY_EVERY:
                notify()
    finally:
        notify()
    if not left:
        db.x("DELETE FROM settings WHERE key IN (?, ?)", (REBUILD_KEY, TRIES_KEY))
    return made


def _made(folder: str) -> set[int]:
    """The ids that have a file in ``thumbs`` or ``faces``. An empty one (the power went before it was written) isn't
    one."""
    out: set[int] = set()
    try:
        with os.scandir(config.data_dir() / folder) as it:
            subs = [e.path for e in it if e.is_dir()]
    except OSError:
        return out
    for sub in subs:
        try:
            with os.scandir(sub) as it:
                for e in it:
                    stem, ext = os.path.splitext(e.name)
                    if ext == ".jpg" and stem.isdigit() and e.stat().st_size:
                        out.add(int(stem))
        except OSError:
            pass
    return out


def _rebuild_one(db: Database, row, face_ids: list[int], should_stop: Callable[[], bool], new: _New) -> None:
    """Raises _Later when something of it has to wait."""
    waiting = False
    if row["kind"] == 0:
        if not row["faces_done"]:
            raise _Later  # the scan makes both when it analyzes it
    elif row["error"] == scanner.DIED_TWICE or (row["error"] and not row["meta_done"]):
        return  # it can't be read, and never had a picture
    elif not row["meta_done"]:
        raise _Later  # the scan lists it first
    elif not row["faces_done"]:  # maybe for good: "Find people in videos" can be off. Only its faces wait for that
        waiting = bool(face_ids)
        face_ids = []
    want_thumb, boxes = not _is_file(config.thumb_path(row["id"])), _boxes(db, face_ids)
    if want_thumb or boxes:
        (_read_video if row["kind"] == 1 else _read_photo)(db, row, want_thumb, boxes, should_stop, new)
    if waiting:
        raise _Later


def _is_file(path: Path) -> bool:
    try:
        return path.stat().st_size > 0
    except OSError:
        return False


def _boxes(db: Database, face_ids: list[int]) -> list:
    return [r for chunk in _chunks(face_ids, 500) for r in db.q(
        f"SELECT id, x, y, w, h, frame_ms FROM faces WHERE id IN ({','.join('?' * len(chunk))}) "
        "ORDER BY frame_ms, id", chunk)]


def _same_file(row) -> tuple[int, int]:
    """(size, date) of the file, once it is known to be the one the row is about; raises _Later when it isn't, or can't
    be told. A copy with a new date (a new drive) is the same file by its fingerprint, except for the formats where an
    edit doesn't show in that (see scanner._uncompressed)."""
    try:
        st = os.stat(row["path"])
    except (OSError, ValueError):
        raise _Later from None
    if st.st_size != row["size"]:
        raise _Later
    if row["mtime"] is None or abs(st.st_mtime - row["mtime"]) > 1:
        if not row["fp"] or scanner._uncompressed(row["path"]) or \
                imaging.fingerprint(row["path"], st.st_size) != row["fp"]:
            raise _Later
    return st.st_size, st.st_mtime_ns


def _still(row, before: tuple[int, int]) -> None:
    try:
        st = os.stat(row["path"])
    except (OSError, ValueError):
        raise _Later from None
    if (st.st_size, st.st_mtime_ns) != before:
        raise _Later


def _write(dest: Path, save: Callable[[Path], None]) -> None:
    """A stopped RulZ or a full drive never leaves half a picture: it would count as made. ``save`` raises unless all of
    it was written (imaging._write_jpeg)."""
    tmp = dest.with_name(f".{dest.name}.part")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        save(tmp)
        os.replace(tmp, dest)
    except OSError as e:
        try:
            tmp.unlink()
        except OSError:
            pass
        if e.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
            raise _Full from e
        raise _Later from e  # e.g. the window has the old one open


def _write_thumb(row, img, new: _New) -> None:
    _write(config.thumb_path(row["id"]), lambda tmp: imaging.save_thumbnail(img, tmp))
    new.photos.append(row["id"])


def _write_crop(db: Database, img, box, new: _New) -> None:
    dest = config.face_crop_path(box["id"])
    _write(dest, lambda tmp: imaging.save_face_crop(img, (box["x"], box["y"], box["w"], box["h"]), tmp))
    if db.one("SELECT 1 FROM faces WHERE id=?", (box["id"],)) is None:  # the user deleted it meanwhile
        dest.unlink(missing_ok=True)
    else:
        new.faces.append(box["id"])


def _read_photo(db: Database, row, want_thumb: bool, boxes: list, should_stop, new: _New) -> None:
    before = _same_file(row)
    try:
        img = imaging.load(row["path"], config.DETECT_MAX_SIDE).image  # the size the scan makes both from
    except Exception as e:  # noqa: BLE001 - Pillow raises all sorts for a damaged picture
        if scanner._passing(e, row["path"]):
            raise _Later from e
        return  # no picture: it never had a thumbnail
    _still(row, before)
    if want_thumb:
        _write_thumb(row, img, new)
    for box in boxes:
        _write_crop(db, img, box, new)


def _read_video(db: Database, row, want_thumb: bool, boxes: list, should_stop, new: _New) -> None:
    before = _same_file(row)
    tries, key = _tries(db), str(row["id"])
    if tries.get(key, 0) >= MAX_TRIES:
        return
    db.set_setting(TRIES_KEY, json.dumps({**tries, key: tries.get(key, 0) + 1}))
    later = False
    try:
        if want_thumb:
            _, picture = video.look(row["path"], should_stop)
            _still(row, before)
            _write_thumb(row, picture, new)
            del picture
        at = frame = None
        for box in boxes:  # in the order of their frames: faces on one frame share it
            if box["frame_ms"] is None:
                continue
            if at != box["frame_ms"]:
                at, frame = box["frame_ms"], None  # one at a time
                frame = video.frame_at(row["path"], at, config.DETECT_MAX_SIDE, should_stop)
                if should_stop():
                    raise scanner.Cancelled
                _still(row, before)
            if frame is not None:
                _write_crop(db, frame, box, new)
            elif scanner._unreachable(row["path"]):
                later = True
    except video.Stopped:
        raise scanner.Cancelled from None
    except (video.NotAVideo, OSError) as e:
        if isinstance(e, OSError) or scanner._unreachable(row["path"]):
            raise _Later from e
    finally:  # RulZ is still here, so the video didn't bring it down
        tries.pop(key, None)
        try:
            db.set_setting(TRIES_KEY, json.dumps(tries))
        except sqlite3.OperationalError:
            pass
    if later:
        raise _Later


def _tries(db: Database) -> dict[str, int]:
    try:
        got = json.loads(db.get_setting(TRIES_KEY) or "{}")
        return {str(k): int(v) for k, v in got.items()}
    except (ValueError, TypeError, AttributeError):
        return {}
