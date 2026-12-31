"""Library indexing: find image files, make thumbnails, detect faces and group them.

UI-independent; the Qt worker in ``ui/worker.py`` drives it with callbacks.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from io import BytesIO
from typing import Callable, Iterable

import numpy as np
from PIL import Image

from . import clustering, config, imaging, recycle, video
from .db import Database, from_blob
from .faces import DetectedFace, FaceAttrs, FaceEngine

Progress = Callable[[int, int, str], None]

# Library changes are written in short transactions of this many photos, so the UI can save its own
# edits in between instead of waiting on (or failing behind) the scanner's write lock.
BATCH = 1000
# Seconds between the grouping passes that run during a long scan (stretched when grouping is slow).
GROUP_EVERY = 20
GROUP_REST = 5   # after a pass at least so many times as long as it took: no more than about a sixth of the scan
FULL_REST = 30   # the same for the passes that look at all faces without a person again, not only at the new ones
# The scan guard: when this many photos of a library folder are gone and they are more than this share of it, or when
# at least HOLD_ALL are gone and they are more than half of it (or not one is there), the scan keeps them until the
# user says yes (HeldFolder). A folder that is there but empty, or half filled, is what a drive swap, a restore or a
# copy that still runs looks like: dropping the rows would take the names, albums and favourites along.
HOLD_COUNT = 50
HOLD_SHARE = 0.20
HOLD_ALL = 10


Cancelled = clustering.Cancelled  # what stops the grouping is a stopped scan like any other


# What RulZ keeps pictures in, in its data folder: its own, and what a backup or a restore puts there (backup.py).
OWN_FOLDERS = ("thumbs", "faces", "undo", "restore-staged", "backup-work")
OWN_PREFIX = "before-restore-"


def _is_own(name: str) -> bool:
    name = os.path.normcase(name)
    return name in OWN_FOLDERS or name.startswith(OWN_PREFIX)


def _in_own(path: str, data: str) -> bool:
    """Is ``path`` in one of RulZ's own folders? Both as ``_same`` spells them; ``data``: the data folder."""
    data = data.rstrip(os.sep) + os.sep
    return path.startswith(data) and _is_own(path[len(data):].split(os.sep, 1)[0])


def _same(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _walk(root: str, should_stop: Callable[[], bool], unreadable: set[str] | None = None):
    """Yield (path, size, mtime) of every image and video under ``root``, without RulZ's own thumbnails and face
    pictures: in a library folder that holds the data folder (a whole user folder or drive) each scan would take in the
    thumbnails the last one made, and make thumbnails of those.

    Folders and files that can't be read right now (access denied, a network hiccup) are added to
    ``unreadable``, so the caller can tell "gone" from "couldn't look".
    """
    data = _same(str(config.data_dir()))
    if _in_own(_same(root), data):
        return
    stack = [root]
    while stack:
        if should_stop():
            raise Cancelled
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    name = e.name
                    if name.startswith(".") or name.startswith("$"):
                        continue
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if _is_own(name) and _in_own(_same(e.path), data):
                                continue
                            stack.append(e.path)
                        elif os.path.splitext(name)[1].lower() in config.IMAGE_EXTS or video.is_video(name):
                            st = e.stat()
                            yield e.path, st.st_size, st.st_mtime
                    except OSError:
                        if unreadable is not None:
                            unreadable.add(e.path)
                        continue
        except OSError:
            if unreadable is not None:
                unreadable.add(d)
            continue


def _storable(path: str) -> bool:
    """Can the library hold this path? Windows and Linux allow file names that aren't valid text: half an emoji, where
    a program cut a long title. SQLite refuses those."""
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _under(path: str, roots: set[str]) -> bool:
    """True if ``path`` is one of ``roots`` or inside one of them."""
    while path:
        if path in roots:
            return True
        parent = os.path.dirname(path)
        if parent == path:
            return False
        path = parent
    return False


LIVE_CLIP_MS = 5000
LIVE_CLIP_BYTES = 30 << 20


def _leave_out(db: Database, root: str, found: dict[str, tuple[int, float]], known: dict,
               unreadable: set[str], should_stop: Callable[[], bool]) -> None:
    """Take out of ``found`` what has a video's name but isn't a video to show: TypeScript modules called .mts, and the
    clip of a few seconds an iPhone keeps beside each Live Photo (same name, .mov): everyone would see each of those
    photos twice."""
    videos = [p for p in found if video.is_video(p)]
    clips = {r["path"]: r for r in db.q("SELECT path, size, mtime FROM live_clips") if _under(r["path"], {root})}
    if not videos and not clips:
        return

    def same(r, path: str) -> bool:
        return r is not None and r["size"] == found[path][0] and abs((r["mtime"] or 0) - found[path][1]) <= 1

    pictures = {os.path.splitext(p)[0].lower() for p in found if not video.is_video(p)}
    # A clip the user did something with stays in the library: also when it is found under another name now.
    kept_sizes = {r["size"] for p, r in known.items() if r["kind"] == 1 and p not in found and _has_work(db, r["id"])}
    new: list[tuple] = []
    for path in videos:
        if should_stop():
            raise Cancelled
        size, mtime = found[path]
        stem, ext = os.path.splitext(path)
        row = known.get(path)
        unchanged = same(row, path)
        try:
            if not unchanged and not video.is_video_file(path):
                del found[path]
                continue
            if ext.lower() != ".mov" or size >= LIVE_CLIP_BYTES or stem.lower() not in pictures:
                continue
            if same(clips.get(path), path):
                del found[path], clips[path]
                continue
            if unchanged and (row["duration_ms"] or 0) > LIVE_CLIP_MS:
                continue  # a video already: most are, so the file isn't opened on every scan
            if _has_work(db, row["id"]) if row else size in kept_sizes:
                continue
            length = video.read_mp4(path).duration_ms
        except OSError:
            continue  # can't be read now: the caller finds that out too, and leaves it for the next scan
        if length is None or length > LIVE_CLIP_MS:
            continue
        del found[path]
        new.append((path, size, mtime))
    gone = [(p,) for p in clips if not _under(p, unreadable)]
    if new or gone:
        with db.transaction():
            db.conn.executemany("DELETE FROM live_clips WHERE path=?", gone)
            db.conn.executemany("INSERT OR REPLACE INTO live_clips(path, size, mtime) VALUES(?,?,?)", new)


def _has_work(db: Database, photo_id: int) -> bool:
    """True when the user did something with it that would be lost with its row."""
    return bool(db.one("""SELECT EXISTS(SELECT 1 FROM photos WHERE id=?1 AND (favorite=1 OR date_user IS NOT NULL))
        OR EXISTS(SELECT 1 FROM album_photos WHERE photo_id=?1)
        OR EXISTS(SELECT 1 FROM faces WHERE photo_id=?1 AND (assigned_by='user' OR manual=1 OR ignored=1))
        OR EXISTS(SELECT 1 FROM faces f JOIN rejections r ON r.face_id=f.id WHERE f.photo_id=?1)
        OR EXISTS(SELECT 1 FROM faces f JOIN not_same n ON n.a=f.id OR n.b=f.id WHERE f.photo_id=?1)""",
                       (photo_id,))[0])


def _is_changed(row, size: int, mtime: float) -> bool:
    return row["size"] != size or abs((row["mtime"] or 0) - mtime) > 1


@dataclass
class _Swaps:
    """What _find_swaps found out: rows that go to another path of the folder, and what waits for the next scan."""
    moves: dict = field(default_factory=dict)    # path -> the row of the photo that is there now
    dropped: list = field(default_factory=list)  # rows whose path is taken and whose photo is gone: see parked
    waiting: set = field(default_factory=set)    # paths to leave alone: it can't be told now whose photo is there
    wait_for: set = field(default_factory=set)   # (kind, fp) of the photos of the rows that wait


def _alike(a: tuple, b: tuple) -> bool:
    """Do two pictures with these (pHash, dHash) look alike, as Duplicates sees it?"""
    from . import duplicates  # (it imports this module)

    if None in (*a, *b):
        return False
    differ = [((x ^ y) & 0xFFFF_FFFF_FFFF_FFFF).bit_count() for x, y in zip(a, b)]
    return differ[0] <= duplicates.PHASH_BITS and differ[1] <= duplicates.DHASH_BITS


def _hashes(db: Database, photo_id: int) -> tuple:
    return tuple(db.one("SELECT phash, dhash FROM photos WHERE id=?", (photo_id,)) or (None, None))


def _edit_of(db: Database, old, new) -> bool:
    """The photo of row ``new`` was put over the one of ``old``: is it an edited copy of it ("a-edited.jpg" renamed to
    "a.jpg")? They look alike, and only the old one has something of the user's to lose."""
    return (_alike(_hashes(db, old["id"]), _hashes(db, new["id"]))
            and _has_work(db, old["id"]) and not _has_work(db, new["id"]))


def _edited(db: Database, row, path: str) -> bool | None:
    """Does the new file at ``path`` look like the photo of ``row``? None: it can't be read now."""
    look = _hashes(db, row["id"])
    if None in look:
        return False
    try:
        return _alike(look, imaging.look_hashes(imaging.load(path, config.DETECT_MAX_SIDE).image))
    except Exception as e:  # noqa: BLE001 - Pillow raises all sorts for a damaged picture
        return None if _passing(e, path) else False


def _find_swaps(known: dict, found: dict[str, tuple[int, float]], missing: dict, held: set[int],
                fingerprint: Callable[[str, int], str], edit_of: Callable = lambda old, new: False) -> _Swaps:
    """Photos that were renamed onto a name another known photo had: 1.jpg > 2.jpg > 3.jpg, two names swapped, or 2.jpg
    deleted and 1.jpg renamed to it. By its name each is a changed file, and its row would go to the wrong photo.

    A row only leaves a path that is still there when the photo there now is one of another row that moves: one whose
    own path is gone, or was taken in the same way. Everything else is an edit (also with a backup copy of the old
    file beside it) or a copy pasted over the photo, and the row stays. So it does when ``edit_of(row, other row)``
    says that the photo there now is an edited copy. Files are only read when their size fits."""
    out = _Swaps()

    def key(row) -> tuple[int, str]:
        return row["kind"], row["fp"]

    changed = {p: r for p, r in known.items() if p in found and r["id"] not in held and r["fp"]
               and _is_changed(r, *found[p])}
    if not changed:
        return out
    gone: dict[tuple, list] = {}
    for r in missing.values():
        if r["fp"]:
            gone.setdefault(key(r), []).append(r)
    sizes = Counter((r["kind"], r["size"]) for r in changed.values())
    sizes.update((r["kind"], r["size"]) for rows in gone.values() for r in rows)
    now: dict[str, tuple[int, str]] = {}  # changed path -> what is there now
    unread: list = []                     # rows whose changed file can't be read
    unsure: set[int] = set()              # sizes of files that can't be read
    for p, r in changed.items():
        size, kind = found[p][0], int(video.is_video(p))
        if sizes[kind, size] <= ((r["kind"], r["size"]) == (kind, size)):
            continue  # no other row's photo has this size
        fp = fingerprint(p, size)
        if not fp:
            unread.append(r)
            unsure.add(size)
        elif (kind, fp) != key(r):  # the same: only its date is new
            now[p] = kind, fp
    sources = {key(changed[p]) for p in now} | {key(r) for r in unread} | set(gone)
    taken_by: dict[tuple, list[str]] = {}  # photo -> the changed paths it is at now, that no row was found for yet
    for p, k in now.items():
        if k in sources:
            taken_by.setdefault(k, []).append(p)
    if not taken_by and not unread:
        return out

    # New files with one of these photos: they come first, as for any renamed photo.
    wanted = {(r["kind"], r["size"]) for k in taken_by for r in gone.get(k, ())}
    wanted |= {(changed[p]["kind"], changed[p]["size"]) for paths in taken_by.values() for p in paths}
    new: dict[tuple, list[str]] = {}
    for p, (size, _) in found.items():
        if p not in known and (int(video.is_video(p)), size) in wanted:
            fp = fingerprint(p, size)
            if fp:
                new.setdefault((int(video.is_video(p)), fp), []).append(p)
            else:
                unsure.add(size)

    # 1. Chains: from a photo whose own path is gone, to the path it took, to where that path's photo went, ...
    homeless = Counter({k: len(rows) for k, rows in gone.items()})  # photo -> rows without a path
    goes_to: dict[tuple, list[str]] = {}                            # photo -> changed paths given to its rows
    left: dict[tuple, list] = {}                                    # photo -> rows that lost their path
    settled: set[str] = set()

    def take(path: str) -> tuple:
        row = changed[path]
        settled.add(path)
        goes_to.setdefault(now[path], []).append(path)
        left.setdefault(key(row), []).append(row)
        homeless[key(row)] += 1
        return key(row)

    todo = deque(taken_by)
    while todo:
        k = todo.popleft()
        paths = taken_by.get(k, [])
        while paths and homeless[k] > len(new.get(k, ())) + len(goes_to.get(k, ())):
            todo.append(take(paths.pop(0)))

    # 2. Circles: two names swapped, or more passed round. A path that leads to no circle is never looked at again.
    done = set(settled)
    ways = {k: list(paths) for k, paths in taken_by.items()}
    for start in [p for paths in taken_by.values() for p in paths]:
        walk, at = [start], {start: 0}
        if start in done:
            continue
        while walk:
            paths = ways.get(key(changed[walk[-1]]), [])
            while paths and paths[-1] in done:
                paths.pop()
            if not paths:
                done.add(walk[-1])
                del at[walk.pop()]
            elif paths[-1] in at:
                circle = walk[at[paths[-1]]:]
                del walk[at[paths[-1]]:]
                for p in circle:
                    del at[p]
                    done.add(p)
                    take(p)
            else:
                at[paths[-1]] = len(walk)
                walk.append(paths[-1])

    # 3. Which row goes where. Equal photos (duplicates) keep their names where they can, as in _take_moved.
    for k in goes_to.keys() | left.keys():
        rows = gone.get(k, []) + left.get(k, [])
        new_names = {os.path.basename(p).lower() for p in new.get(k, ())}
        for p in goes_to.get(k, []) + new.get(k, []):
            if not rows:
                break
            name = os.path.basename(p).lower()
            names = [os.path.basename(r["path"]).lower() for r in rows]
            pick = next((i for i, n in enumerate(names) if n == name), None)
            if pick is None:
                pick = next((i for i, n in enumerate(names) if n not in new_names), 0)
            out.moves[p] = rows.pop(pick)
        out.dropped += [r for r in rows if r["path"] in settled]
    for old in list(out.dropped):
        new_row = out.moves.get(old["path"])
        if new_row is not None and edit_of(old, new_row):  # the old row stays, as a changed file; the copy's row goes
            del out.moves[old["path"]]
            out.dropped.remove(old)
            if new_row["path"] in found:
                out.dropped.append(new_row)

    # 4. A photo that seems gone may be in a file that can't be read now. Then nothing is moved or deleted yet, nor are
    # the rows given up that such a file may belong to.
    waits = list(unread)
    if any(r["size"] in unsure for r in out.dropped):
        out.waiting.update(out.moves)
        waits += [*out.moves.values(), *out.dropped]
    while waits:
        k = key(waits.pop())
        out.wait_for.add(k)
        for p in taken_by.get(k, ()):
            if p not in settled and p not in out.waiting:
                out.waiting.add(p)
                waits.append(changed[p])
    return out


def _write_swaps(db: Database, swaps: _Swaps, found: dict[str, tuple[int, float]]) -> bool:
    """Save the moves, all at once. The dropped rows let go of their paths (``parked``); whether they may be deleted is
    judged with all the others that are missing. False, and nothing is saved, when the library isn't as it was (the
    user moved or removed a photo while files were read): the next scan looks again."""
    rows = {r["id"]: r for r in (*swaps.moves.values(), *swaps.dropped)}
    with db.transaction():
        for r in rows.values():
            if not db.one("SELECT 1 FROM photos WHERE id=? AND path=? AND fp=?", (r["id"], r["path"], r["fp"])):
                return False
        for p in swaps.moves:
            there = db.one("SELECT id FROM photos WHERE path=?", (p,))
            if there is not None and there["id"] not in rows:
                return False
        _park(db, swaps.dropped)
        # Paths are unique: every row lets go of its old one before any gets its new one.
        db.conn.executemany("UPDATE photos SET path=? WHERE id=?",
                            [(f"?moving:{r['id']}", r["id"]) for r in swaps.moves.values()])
        db.conn.executemany("UPDATE photos SET path=?, mtime=? WHERE id=?",
                            [(p, found[p][1], r["id"]) for p, r in swaps.moves.items()])
        # The same fingerprint doesn't prove the same pixels for these: read again, unless the date came along too.
        db.conn.executemany(_READ_AGAIN, [(*found[p], r["fp"], r["id"]) for p, r in swaps.moves.items()
                                          if _uncompressed(p) and _is_changed(r, *found[p])])
    return True


# A changed file is analyzed again; its faces stay until then, and the user's work on them moves over to the new
# detection (_replace_faces). Its hashes, position and date are of the old picture: they are read again with the faces
# (the fingerprint alone doesn't say so: it can be the same, see _uncompressed). The date the user gave stays.
_READ_AGAIN = ("UPDATE photos SET size=?, mtime=?, fp=?, faces_done=0, error=NULL, phash=NULL, dhash=NULL, lat=NULL, "
               "lon=NULL, duration_ms=NULL, meta_done=0, date_fp=NULL WHERE id=?")
# taken_at only follows the file while the user gave no date; with one, date_before does (see db.SCHEMA). Said in the
# SQL, because they can do so in the window while this thread is reading the file. Takes the date twice.
_TAKEN_AT = ("taken_at=CASE WHEN date_user IS NULL THEN ? ELSE taken_at END, "
             "date_before=CASE WHEN date_user IS NOT NULL THEN ? END")
# date_fp of a photo whose file's date was read (see db.SCHEMA), and the photos where that is still to do. Also those
# where taken_at says something else: backfill_meta only writes the oldest dates there, and an older RulZ can have read
# a changed file with the same fingerprint since, so neither of the two is sure to be right.
_READ_FP = "COALESCE(fp, '')"
_DATE_UNREAD = (f"(date_fp IS NOT {_READ_FP} OR "
                "(date_user IS NULL AND date_file IS NOT NULL AND date_file IS NOT taken_at))")


# ---- photos whose name another file has -----------------------------------------------------------------------------
# A row can be kept although its file is gone (the scan guard), and then another photo gets its name. The row must not
# stay on that path: it would show the names and albums of one photo on another. So it is "parked": its path gets a
# folder ".missing?<photo id>" before the file name. No file can be there: Windows allows no "?" in a name, and no scan
# goes into a folder that starts with a dot. Everything that uses the path sees what it sees for any missing photo, with
# the right file name and inside the same library folder. The photo is still found by its content wherever it turns up.
_PARKED = re.compile(r"\.missing\?\d+")


def unparked(path: str) -> str:
    """The path the photo had before another file got its name; any other path as it is."""
    folder, name = os.path.split(path)
    up, last = os.path.split(folder)
    return os.path.join(up, name) if _PARKED.fullmatch(last) else path


def parked(path: str, photo_id: int) -> str:
    folder, name = os.path.split(unparked(path))
    return os.path.join(folder, f".missing?{photo_id}", name)


def _park(db: Database, rows: Iterable) -> None:
    """(Inside the caller's transaction.) A row that got another path meanwhile stays there."""
    db.conn.executemany("UPDATE photos SET path=? WHERE id=? AND path=?",
                        [(parked(r["path"], r["id"]), r["id"], r["path"]) for r in rows])


# ---- the scan guard ------------------------------------------------------------------------------------------------
HELD_KEY = "missing_held"  # settings: JSON, folder id -> _Hold


@dataclass
class HeldFolder:
    """A library folder with photos whose files are gone, and that a scan kept for the user to decide about."""
    folder_id: int
    path: str
    missing: int          # how many are kept
    total: int            # photos and videos the library has in the folder, these included
    asked: bool           # the user was asked about them and said "Not now"
    ids: frozenset = field(default=frozenset(), repr=False)  # which ones: what an answer to this is about


@dataclass
class _Hold:
    """What is kept for one folder, all photo ids (never used twice, unlike folder ids)."""
    missing: set[int] = field(default_factory=set)  # kept by the last scan
    told: set[int] = field(default_factory=set)     # the user was asked about these
    keep: set[int] = field(default_factory=set)     # kept whatever their number (keep_missing)
    allowed: set[int] = field(default_factory=set)  # the user said yes: the next scan may remove them


_HOLD_SETS = ("missing", "told", "keep", "allowed")


def _read_held(db: Database) -> dict[int, _Hold]:
    """The saved state, as far as it is still true: rows that are gone are left out, and rows that are in another
    folder now (one was added around theirs) are kept there, whatever their number: that folder is larger, so their
    share of it says nothing, and the user wasn't asked."""
    try:
        raw = json.loads(db.get_setting(HELD_KEY) or "{}")
        saved = {int(fid): _Hold(**{k: {int(i) for i in h.get(k, ())} for k in _HOLD_SETS})
                 for fid, h in raw.items()}
    except (ValueError, TypeError, AttributeError):  # not ours to understand: the next scan judges again
        return {}
    if not saved:
        return {}
    ids = sorted(set().union(*(h.missing for h in saved.values())))
    folder_of: dict[int, int] = {}
    for i in range(0, len(ids), 500):
        part = ids[i:i + 500]
        folder_of.update(db.q(f"SELECT id, folder_id FROM photos WHERE id IN ({','.join('?' * len(part))})", part))
    out: dict[int, _Hold] = {}
    for fid, h in saved.items():
        for i in h.missing:
            now = folder_of.get(i)
            if now is None:
                continue
            to = out.setdefault(now, _Hold())
            to.missing.add(i)
            for k in ("told", "keep", "allowed"):
                if i in getattr(h, k):
                    getattr(to, k).add(i)
            if now != fid:
                to.keep.add(i)
    for fid, h in out.items():
        if fid in saved:
            h.told |= saved[fid].told  # also those that are back: gone again, they are no news
    return out


def _save_held(db: Database, held: dict[int, _Hold]) -> None:
    text = json.dumps({fid: {k: sorted(getattr(h, k)) for k in _HOLD_SETS} for fid, h in held.items() if h.missing})
    if text != (db.get_setting(HELD_KEY) or "{}"):
        db.set_setting(HELD_KEY, text)


def held_folders(db: Database) -> list[HeldFolder]:
    """The folders with photos that a scan kept although their files are gone, for the user to decide about."""
    held = _read_held(db)
    return [HeldFolder(f["id"], f["path"], len(h.missing), f["n"], h.missing <= h.told, frozenset(h.missing))
            for f in db.folders() if (h := held.get(f["id"])) is not None]


def mark_asked(db: Database, folder_id: int, ids: Iterable[int] | None = None) -> None:
    """"Not now": the photos stay, and the user isn't asked again until others are missing as well. ``ids``: the ones
    the question was about (HeldFolder.ids), when a scan may have run since; None: all that are kept now."""
    _answer(db, folder_id, ids, False)


def allow_removal(db: Database, folder_id: int, ids: Iterable[int] | None = None) -> None:
    """"Remove them": the next scan that gets through the folder may remove exactly these photos (``ids`` as for
    ``mark_asked``), as far as their files are still gone then. Others that are missing by then are judged by
    themselves. Nothing is removed here."""
    _answer(db, folder_id, ids, True)


def _answer(db: Database, folder_id: int, ids: Iterable[int] | None, yes: bool) -> None:
    with db.transaction():  # a scan may be saving its own findings
        held = _read_held(db)
        h = held.get(folder_id)
        if h is None:
            return
        about = h.missing if ids is None else h.missing & set(ids)
        h.told |= about
        h.allowed = set(about) if yes else set()
        _save_held(db, held)


def keep_missing(db: Database, folder_id: int, photo_ids: Iterable[int], back: Iterable[int] = ()) -> None:
    """The files of these photos of a folder are gone, and no scan may remove one before the user said yes, however few
    they are (relocate.py: "nothing is lost without asking"). Those that were kept already stay so, except the ones
    that are ``back``. The user is asked (again) about all of them."""
    ids, back = set(photo_ids), set(back)
    with db.transaction():
        held = _read_held(db)
        ids |= held.pop(folder_id, _Hold()).missing - back
        if ids:
            held[folder_id] = _Hold(set(ids), keep=set(ids))
        _save_held(db, held)


def _forget_yes(db: Database, folder_id: int) -> None:
    """The folder can't be looked at now. A yes is for one scan: it must not wait for whatever the drive holds when it
    comes back, so the user is asked again then."""
    h = _read_held(db).get(folder_id)
    if h is None or not h.allowed:
        return
    with db.transaction():
        held = _read_held(db)
        if folder_id in held:
            held[folder_id].allowed, held[folder_id].told = set(), set()
            _save_held(db, held)


def _large_loss(gone: int, total: int) -> bool:
    return (gone >= HOLD_COUNT and gone > total * HOLD_SHARE) or (gone >= HOLD_ALL and gone > total / 2)


def _match_kept(db: Database, fid: int, known: dict, found: dict[str, tuple[int, float]], skip: set[int],
                fingerprint: Callable[[str, int], str]) -> tuple[int, set[int]]:
    """There can be a file again under the name of a photo that was kept without one. It is that photo when it has the
    same content, or when it looks like an edited copy and the photo itself isn't back under another name; then the row
    goes on with it. Any other file is a new photo, and the kept row lets go of the name (``parked``). Returns how many
    rows got an edited file, and the ids of those that can't be told now, because a file can't be read. ``skip``: rows
    to leave alone.

    What was found out is saved in between, so a stopped scan doesn't have to read all of it again."""
    kept = (_read_held(db).get(fid) or _Hold()).missing
    rows = [r for p, r in known.items() if r["id"] not in skip and (r["id"] in kept or unparked(p) != p)]
    if not rows:
        return 0, set()
    spelled = {os.path.normcase(p): p for p in found}  # on Windows a name in other upper and lower case is the same
    photos = {(r["kind"], r["fp"]) for r in known.values() if r["fp"]}
    unsure: set[int] = set()
    changed = 0
    park: list = []
    edits: list[tuple] = []  # (path, its size, date and fingerprint, row)
    back: set[int] = set()
    taken: set[str] = set()  # paths given to a row here
    by_size: dict[tuple[int, int], list[str]] = {}  # (kind, size) -> the files that aren't as a row knows them

    def elsewhere(r, at: str) -> bool | None:
        """Is the photo of ``r``, byte for byte, in another file that no row has? None: that can't be told now. Such
        files are read by every scan anyway, so this costs nothing more."""
        if not by_size:
            for p, now in found.items():
                if p not in known or _is_changed(known[p], *now):
                    by_size.setdefault((int(video.is_video(p)), now[0]), []).append(p)
        fps = {fingerprint(p, r["size"]) for p in by_size.get((r["kind"], r["size"]), ())
               if p != at and (p not in known or known[p]["fp"] != r["fp"])}
        return True if r["fp"] in fps else None if "" in fps else False

    def save():
        nonlocal changed
        if not (park or edits or back):
            return
        with db.transaction():
            _park(db, park)
            for path, *now, r in edits:
                if db.x("UPDATE OR IGNORE photos SET path=? WHERE id=? AND path=?",
                        (path, r["id"], r["path"])).rowcount:
                    db.x(_READ_AGAIN, (*now, r["id"]))
                    back.add(r["id"])
                    changed += 1
            held = _read_held(db)
            if back and fid in held:
                for ids in (held[fid].missing, held[fid].keep, held[fid].allowed):
                    ids -= back
                _save_held(db, held)
        park.clear()
        edits.clear()
        back.clear()

    try:
        for r in rows:
            name = unparked(r["path"])
            at = name if name in found else spelled.get(os.path.normcase(name))
            if at is None or at in taken:
                continue
            if at in known and known[at]["id"] != r["id"]:  # another photo of the library: _find_swaps looks at those
                if name == r["path"]:
                    park.append(r)
                continue
            size, mtime = found[at]
            kind, fp = int(video.is_video(at)), fingerprint(at, size)
            if not fp:
                unsure.add(r["id"])
                continue
            if r["fp"] is None:
                same = at == r["path"] and not _is_changed(r, size, mtime)
            else:
                same = (kind, fp) == (r["kind"], r["fp"])
            if same:
                if at == r["path"]:
                    back.add(r["id"])
                continue  # else it is found like every photo that was moved
            # A picture that another row is about is that photo, however much the two look alike.
            edit = kind == r["kind"] == 0 and (kind, fp) not in photos and _edited(db, r, at)
            if edit and (own := elsewhere(r, at)) is not False:
                edit = None if own is None else False  # its own file comes first: sync_files gives it that one
            if edit is None:
                unsure.add(r["id"])
            elif edit:
                taken.add(at)
                edits.append((at, size, mtime, fp, r))
            elif name == r["path"]:
                park.append(r)
            if len(park) + len(edits) + len(back) >= BATCH:
                save()
    finally:
        save()
    return changed, unsure


def _there_now(gone: dict[int, str], root: str, should_stop: Callable[[], bool], progress: Progress
               ) -> tuple[set[int], set[int]]:
    """Which of these photos (id -> path) have a file by now, and which can't be told? Each folder is listed once, from
    the library folder down, so nothing is asked about the files of a folder that is gone itself."""
    names: dict[str, set[str] | None] = {}  # folder -> what is in it; None: it can't be read

    def listed(folder: str) -> set[str] | None:
        way = [folder]
        while way[-1] != root and way[-1] not in names and (up := os.path.dirname(way[-1])) != way[-1]:
            way.append(up)
        for d in reversed(way):
            if d in names:
                continue
            above = names.get(os.path.dirname(d)) if d != way[-1] else {os.path.normcase(os.path.basename(d))}
            if not above or os.path.normcase(os.path.basename(d)) not in above:
                names[d] = None if above is None else set()
                continue
            try:
                with os.scandir(d) as it:
                    names[d] = {os.path.normcase(e.name) for e in it}
            except (FileNotFoundError, NotADirectoryError):
                names[d] = None if d == root else set()  # without the library folder nothing can be said
            except OSError:
                names[d] = None
        return names[folder]

    there: set[int] = set()
    unsure: set[int] = set()
    for n, (i, path) in enumerate(gone.items()):
        if should_stop():
            raise Cancelled
        if n % 500 == 0:
            progress(n, len(gone), f"Looking for missing photos once more… {n:,} of {len(gone):,}")
        folder, name = os.path.split(path)
        inside = listed(folder)
        if inside is None:
            unsure.add(i)
        elif os.path.normcase(name) in inside and os.path.isfile(path):
            there.add(i)
    return there, unsure


def _remove_missing(db: Database, folder_id: int, gone: set[int], absent: set[int], other: set[int],
                    name_taken: set[int], total: int) -> tuple[list[int], list[int]]:
    """Delete the rows of photos whose files are ``gone``, unless it is a loss to ask the user about first; returns the
    deleted (photo ids, face ids). ``absent``: every row whose file wasn't seen, also those that can't be told
    (``gone`` included); ``other``: rows that have to stay, because a file that just turned up under their name may or
    may not be theirs; ``name_taken``: rows whose name is that of another file; ``total``: rows of the folder.

    The state, a yes that is used up and the deletion are saved together."""
    with db.transaction():
        if not db.one("SELECT 1 FROM folders WHERE id=?", (folder_id,)):
            return [], []  # removed meanwhile, or in a folder that was added around it: that one is judged by itself
        held = _read_held(db)
        h = held.pop(folder_id, None) or _Hold()
        go = (gone & h.allowed) - other
        total -= len(go)
        # Photos that were kept and can't be checked now (a subfolder that can't be read) are still a part of the loss.
        rest = (gone - go) | other | (h.missing & absent - go)
        nothing_seen = total >= HOLD_ALL and len(absent - go) >= total
        if nothing_seen or _large_loss(len(rest), total):
            kept = rest
        else:
            # What was kept stays kept until its files are back or the user says yes: while a folder is being copied
            # back, the last few photos still to come must not go because the loss got small.
            kept = (rest & (h.keep | h.missing)) | other
        deleted = db.delete_photos(sorted(go | (gone - kept)))
        ids = sorted(kept & name_taken)
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            _park(db, db.q(f"SELECT id, path FROM photos WHERE id IN ({','.join('?' * len(part))})", part))
        if kept:
            # A yes that couldn't be carried out for all of them is asked again.
            held[folder_id] = _Hold(kept, set() if h.allowed else h.told, h.keep & kept)
        _save_held(db, held)  # also without the folders that were removed
    return deleted


def _folder_over(db: Database, root: str) -> int | None:
    """The library folder that ``root`` is, or is inside of, now."""
    norm = os.path.normcase(os.path.abspath(root))
    for f in db.q("SELECT id, path FROM folders"):
        other = os.path.normcase(os.path.abspath(f["path"]))
        if norm == other or norm.startswith(other.rstrip("\\/") + os.sep):
            return f["id"]
    return None


def sync_files(db: Database, progress: Progress, should_stop: Callable[[], bool],
               rewritten: Rewritten | None = None, bad_names: list[str] | None = None) -> int:
    """Bring the photos table in line with what's on disk. Returns number of new/changed photos.

    ``rewritten`` hears the ids of deleted photos and faces: new rows may get those ids, and their cached
    thumbnails must not show up for them. ``bad_names`` gets the files that were left out because the library can't hold
    their name (``_storable``), as paths below their library folder."""
    # First, photos a stopped RulZ left on their way to the Recycle Bin get their names back. The rows of the ones that
    # can't be sorted out now are left alone, whatever is under their names.
    held = recycle.recover_guards(db)
    changed = 0
    for folder in db.folders():
        fid, root = folder["id"], folder["path"]
        if not os.path.isdir(root):
            _forget_yes(db, fid)
            continue  # drive unplugged? keep what we have
        progress(0, 0, f"Looking for photos and videos in {root}")
        data, top = _same(str(config.data_dir())), _same(root)
        # What an older version took in from RulZ's own folders (_walk). These rows are no photos of the user, and so
        # no loss: they go without a question.
        near = _under(data, {top}) or _under(top, {data})
        own = {r["id"] for r in db.q("SELECT id, path FROM photos WHERE folder_id=?", (fid,))
               if _in_own(_same(r["path"]), data)} if near else set()

        def rows_now() -> dict:
            return {r["path"]: r for r in db.q("SELECT id, path, size, mtime, fp, kind, duration_ms FROM photos "
                                               "WHERE folder_id=?", (fid,)) if r["id"] not in own}

        known = rows_now()
        found: dict[str, tuple[int, float]] = {}
        unreadable: set[str] = set()
        unsure_sizes: set[int] = set()  # sizes of files that can't be read or taken in: a missing photo may be one
        for path, size, mtime in _walk(root, should_stop, unreadable):
            if not _storable(path):
                unsure_sizes.add(size)
                if bad_names is not None:
                    bad_names.append(os.path.relpath(path, root))
                continue
            found[path] = (size, mtime)
            if len(found) % 500 == 0:
                progress(0, 0, f"Looking for photos and videos… {len(found):,} found")
        there = known.keys() & found.keys()
        _leave_out(db, root, found, known, unreadable, should_stop)
        # Clips that aren't shown as videos any more: their files are there, so their rows are no loss. Unless the user
        # did something with one: then its file is damaged or replaced, and that work would go with the row.
        left_out = {known[p]["id"] for p in there if p not in found}
        worked = {i for i in left_out if _has_work(db, i)}
        left_out -= worked

        read: dict[str, str] = {}  # fingerprints of the files that had to be looked into before all are

        def fingerprint(path: str, size: int) -> str:
            if should_stop():
                raise Cancelled
            if path not in read:
                if len(read) % 250 == 249:
                    progress(0, 0, f"Checking files… {len(read) + 1:,}")
                read[path] = imaging.fingerprint(path, size)
            return read[path]

        edited, unsure = _match_kept(db, fid, known, found, held, fingerprint)
        changed += edited
        known = rows_now()
        # Rows whose file wasn't seen so far, whatever the reason.
        absent = {r["id"] for p, r in known.items() if p not in found and r["id"] not in left_out}
        known_now = len(known) - len(left_out)

        missing = {p: r for p, r in known.items() if p not in found and r["id"] not in held}
        if unreadable:
            # A folder we couldn't list this time is not a deleted folder: keep its photos and their tags.
            missing = {p: r for p, r in missing.items() if not _under(p, unreadable)}

        swaps = _find_swaps(known, found, missing, held, fingerprint, lambda old, new: _edit_of(db, old, new))
        dropped = {r["id"] for r in swaps.dropped}
        for r in swaps.moves.values():
            missing.pop(r["path"], None)
            absent.discard(r["id"])  # it is there, under another name
        if swaps.moves and not swaps.waiting.intersection(swaps.moves) and _write_swaps(db, swaps, found):
            # The photos that lost their names are missing like the others.
            missing.update((p, r) for p, r in rows_now().items() if r["id"] in dropped)
            absent |= dropped
        settled = swaps.waiting.union(swaps.moves)
        # By kind as well: a photo that got a video's name (or the reverse) is something else now, not a moved photo.
        missing_by_fp: dict[tuple[int, str], list] = {}
        for r in missing.values():
            if r["fp"]:
                missing_by_fp.setdefault((r["kind"], r["fp"]), []).append(r)
        # name -> the new files with that name, as (path, size) (a duplicate's moved copy keeps its name)
        new_names: dict[str, list[tuple[str, int]]] = {}
        if missing_by_fp:
            for p, (size, _) in found.items():
                if p not in known and p not in settled:
                    new_names.setdefault(os.path.basename(p).lower(), []).append((p, size))
        updated: list[tuple[int, int, float, str]] = []  # (photo id, size, mtime, fp) of changed files
        touched: list[tuple[float, int]] = []            # (mtime, photo id): new date, same content
        moved: list[tuple[str, float, int]] = []
        new_rows: list[tuple] = []

        def flush():
            nonlocal changed
            if not (updated or touched or moved or new_rows):
                return
            with db.transaction():
                if new_rows and not db.one("SELECT 1 FROM folders WHERE id=?", (fid,)):
                    # Removed meanwhile, or a folder around it was added: that one has its photos now.
                    now_in = _folder_over(db, root)
                    new_rows[:] = [(now_in, *r[1:]) for r in new_rows] if now_in is not None else []
                db.conn.executemany(_READ_AGAIN, [(size, mtime, fp, photo_id) for photo_id, size, mtime, fp in updated])
                db.conn.executemany("UPDATE photos SET mtime=? WHERE id=?", touched)
                db.conn.executemany("UPDATE photos SET path=?, mtime=? WHERE id=?", moved)
                db.conn.executemany("INSERT OR IGNORE INTO photos(folder_id, path, size, mtime, fp, taken_at, kind) "
                                    "VALUES(?,?,?,?,?,?,?)", new_rows)
            changed += len(updated) + len(new_rows)
            updated.clear()
            touched.clear()
            moved.clear()
            new_rows.clear()

        total = len(found)
        # Fingerprinting reads every new file, which can take minutes: it happens outside any transaction.
        for n, (path, (size, mtime)) in enumerate(found.items(), 1):
            if should_stop():
                flush()  # keep what's done; the next scan carries on from here
                raise Cancelled
            if n % 250 == 0:
                progress(n, total, f"Checking files… {n:,} of {total:,}")
            if path in settled:
                continue
            row = known.get(path)
            if row is not None:
                if row["id"] in held:
                    continue
                if _is_changed(row, size, mtime):
                    fp = read[path] if path in read else imaging.fingerprint(path, size)
                    if not fp:
                        unsure_sizes.add(size)
                        continue  # can't read it right now: leave it (and its tags) for the next scan
                    if row["id"] in unsure:
                        continue  # a kept row: _match_kept couldn't tell yet whether that is its photo
                    if fp == row["fp"] and row["size"] == size and not _uncompressed(path):
                        # Only the file date moved (a copy or backup tool, a DST shift on a FAT32 card):
                        # the picture is the same, so its faces and the user's corrections stay.
                        touched.append((mtime, row["id"]))
                    else:
                        updated.append((row["id"], size, mtime, fp))
            else:
                fp = read[path] if path in read else imaging.fingerprint(path, size)
                if not fp:
                    unsure_sizes.add(size)
                    continue  # added on a later scan, once it can be read
                kind = int(video.is_video(path))
                if (kind, fp) in swaps.wait_for:
                    continue  # may be the photo of a row that waits for the next scan
                moved_row = _take_moved(missing_by_fp, (kind, fp), path, new_names, fingerprint)
                if moved_row is not None:
                    # Same file, new name/location: keep its faces and people.
                    moved.append((path, mtime, moved_row["id"]))
                    absent.discard(moved_row["id"])
                    missing.pop(moved_row["path"], None)
                else:
                    new_rows.append((fid, path, size, mtime, fp, mtime, kind))
            if len(updated) + len(touched) + len(moved) + len(new_rows) >= BATCH:
                flush()
        flush()
        # A moved file keeps its size: a missing photo the size of an unreadable (new or changed) file, or of one with a
        # name the library can't hold, may just have moved.
        gone = {r["id"]: p for p, r in missing.items() if r["size"] not in unsure_sizes}
        free = own | (gone.keys() & left_out)
        # Looked at once more: the files above can take minutes to check, and a copy or a drive may have gone on
        # meanwhile. (A name in other upper and lower case is another file here, which has a row of its own.)
        look = {i: p for i, p in gone.items() if i not in left_out and i not in worked}
        spelled = {os.path.normcase(p) for p in found} if look else set()
        name_taken = {i for i, p in look.items() if os.path.normcase(p) in spelled}
        reappeared, cannot_tell = _there_now({i: p for i, p in look.items() if i not in name_taken}, root, should_stop,
                                             progress)
        seen = {r["id"] for p, r in known.items() if p in found}
        back, other = set(), unsure & (absent | seen)
        for i in reappeared:
            r = missing[gone[i]]
            try:
                st = os.stat(r["path"])
                same = fingerprint(r["path"], st.st_size) == r["fp"] if r["fp"] else \
                    not _is_changed(r, st.st_size, st.st_mtime)
            except OSError:
                same = False
            # Half a copy, or another photo: the next scan looks at it, and the row must not be taken for its row.
            (back if same else other).add(i)
        deleted = _remove_missing(db, fid, gone.keys() - left_out - back - cannot_tell - unsure, absent - back, other,
                                  name_taken, known_now)
        if free:
            deleted = tuple(a + b for a, b in zip(deleted, db.delete_photos(sorted(free))))
        if rewritten is not None and deleted[0]:
            rewritten(*deleted)
    db.cleanup_people()
    return changed


def _inter(a, b) -> float:
    """Area shared by two (x, y, w, h) boxes."""
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy


def _iou(a, b) -> float:
    """Overlap of two (x, y, w, h) boxes: intersection over union."""
    inter = _inter(a, b)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-12)


def _box(r) -> tuple[float, float, float, float]:
    return r["x"], r["y"], r["w"], r["h"]


def _replace_faces(db: Database, row, full_size, found: list, crops: list) -> list[int]:
    """Store a fresh detection for a photo (inside the caller's transaction); returns the new face ids.

    The user's work on the old faces carries over, so a re-analysis (the file changed: an edit, or just
    metadata such as a star rating written into it) doesn't lose it:
      * a new detection on the spot of an old one (IoU >= 0.5, best overlaps first) takes over its person,
        how it was assigned, "not a face", the "not this person" and "not the same person" answers, and being
        someone's profile photo;
      * boxes they drew stay while the picture is still laid out the same (same size, and old detections
        line up with new ones where there were any: not rotated or cropped), and a detection of the same
        face isn't added next to one.
    New faces are inserted before the old rows go, so none of them can reuse an old face's id here.
    """
    pid = row["id"]
    old = db.q("SELECT id, x, y, w, h, person_id, assigned_by, ignored, manual, embedding FROM faces "
               "WHERE photo_id=?", (pid,))
    prev = [o for o in old if not o["manual"]]
    boxes = [f.box for f in found]
    # Same spot AND same face: after a mirror, a crop or a turn, another person can land on the spot.
    t_same = db.match_threshold()
    pairs = sorted(((_iou(b, _box(o)), i, j) for i, b in enumerate(boxes) for j, o in enumerate(prev)),
                   key=lambda t: -t[0])
    match: dict[int, int] = {}  # found index -> prev index
    taken: set[int] = set()
    for v, i, j in pairs:
        if v < 0.5:
            break
        if i in match or j in taken:
            continue
        emb = prev[j]["embedding"]
        if emb is not None and float(np.dot(from_blob(emb), found[i].embedding)) < t_same:
            continue
        match[i] = j
        taken.add(j)
    # Drawn boxes stay unless the picture was laid out anew: another size, or faces found again but none
    # where they were. (Nothing found at all says nothing about the layout.)
    sizes = [(row["width"], row["height"])]
    if row["path"].lower().endswith((".tif", ".tiff")):
        sizes.append((row["height"], row["width"]))  # up to 2.2.0 a sideways TIFF was stored with its sides swapped
    same_layout = (row["width"] is None or tuple(full_size) in sizes) and (not prev or not found or bool(match))
    keep = [o for o in old if o["manual"] and same_layout]
    rejected: dict[int, list[int]] = {}
    covers: dict[int, list[int]] = {}
    if prev:
        marks = ",".join("?" * len(prev))
        ids = [o["id"] for o in prev]
        for f, p in db.q(f"SELECT face_id, person_id FROM rejections WHERE face_id IN ({marks})", ids):
            rejected.setdefault(f, []).append(p)
        for p, f in db.q(f"SELECT id, cover_face_id FROM people WHERE cover_face_id IN ({marks})", ids):
            covers.setdefault(f, []).append(p)

    # A detection that is an old detected face found again is never mistaken for a drawn one.
    skip = _covered_by_manual(boxes, [_box(o) for o in keep], exclude=set(match))
    new_ids: list[int] = []
    goes_to: dict[int, int] = {}
    for i, (f, crop) in enumerate(zip(found, crops)):
        if i in skip:
            continue
        face_id = db.insert_face(pid, f)
        new_ids.append(face_id)
        try:
            imaging.save_crop(crop, config.face_crop_path(face_id))
        except OSError:
            pass
        if i not in match:
            continue
        best = prev[match[i]]
        goes_to[best["id"]] = face_id
        db.x("UPDATE faces SET person_id=?, assigned_by=?, ignored=? WHERE id=?",
             (best["person_id"], best["assigned_by"], best["ignored"], face_id))
        db.conn.executemany("INSERT OR IGNORE INTO rejections(face_id, person_id) VALUES(?,?)",
                            [(face_id, p) for p in rejected.get(best["id"], ())])
        db.conn.executemany("UPDATE people SET cover_face_id=? WHERE id=?",
                            [(face_id, p) for p in covers.get(best["id"], ())])
    db.hand_on_pairs(goes_to)
    kept = {o["id"] for o in keep}
    db.delete_faces([o["id"] for o in old if o["id"] not in kept])
    return new_ids


def _covered_by_manual(found: list, manual: list, exclude: set[int] = frozenset()) -> set[int]:
    """Indexes of detections that are a hand-drawn face again. For each drawn box: of the detections at
    least half inside it (or IoU >= 0.3; drawn boxes are usually much looser than the detector's), the one
    whose center is nearest the box's center, i.e. the face it was drawn around. ``exclude``: never these."""
    skip: set[int] = set()
    for box in manual:
        cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
        best, best_d = None, None
        for i, b in enumerate(found):
            if i in skip or i in exclude:
                continue
            if _inter(b, box) / max(b[2] * b[3], 1e-12) < 0.5 and _iou(b, box) < 0.3:
                continue
            d = (b[0] + b[2] / 2 - cx) ** 2 + (b[1] + b[3] / 2 - cy) ** 2
            if best_d is None or d < best_d:
                best, best_d = i, d
        if best is not None:
            skip.add(best)
    return skip


def _uncompressed(path: str) -> bool:
    """Formats where a local edit keeps the file size and the fingerprinted start and end of the file: for
    these a new date may mean new pixels, so the photo is analyzed again."""
    return os.path.splitext(path)[1].lower() in (".bmp", ".tif", ".tiff")


def _take_moved(missing_by_fp: dict[tuple[int, str], list], fp: tuple[int, str], path: str,
                new_names: dict[str, list[tuple[str, int]]], fingerprint: Callable[[str, int], str]):
    """Pick (and remove) the missing photo a new file at ``path`` was moved from, or None. ``fp``: (kind, fingerprint).

    Several missing photos can share a fingerprint (duplicate copies): prefer the one with the same file
    name, so each renamed or moved copy keeps its own row and tags. Rows whose name another new file with the
    same content has (``new_names``: lower-case name -> files) are left for that file; if every candidate is
    taken that way, this file is an extra copy and gets a row of its own.
    """
    rows = missing_by_fp.get(fp)
    if not rows:
        return None
    name = os.path.basename(path).lower()
    names = [os.path.basename(r["path"]).lower() for r in rows]
    pick = next((i for i, n in enumerate(names) if n == name), None)
    if pick is None:
        def reserved(n: str, r) -> bool:
            return any(size == r["size"] and p != path and fingerprint(p, size) == fp[1]
                       for p, size in new_names.get(n, ()))

        pick = next((i for i, (n, r) in enumerate(zip(names, rows)) if not reserved(n, r)), None)
        if pick is None:
            return None
    row = rows.pop(pick)
    if not rows:
        del missing_by_fp[fp]
    return row


_local = threading.local()
_UNREACHABLE = "unreachable"  # _prepare's answer for a file that can't be opened right now


def _unreachable(path: str) -> bool:
    """True when the file can't be opened at all (drive gone, network down, locked), as opposed to a file
    that opens but isn't a picture."""
    try:
        with open(path, "rb"):
            return False
    except OSError:
        return True


def _passing(e: Exception, path: str) -> bool:
    """True when the drive or the memory failed, not the picture (Pillow's own OSErrors for a damaged one have no
    errno): worth another try on the next scan. OpenCV says -4 for "insufficient memory"."""
    return isinstance(e, (MemoryError, FileNotFoundError, PermissionError)) or getattr(e, "errno", None) is not None \
        or getattr(e, "code", None) == -4 or _unreachable(path)


def _twins(engine_factory: Callable[[], FaceEngine]) -> Callable[[], FaceEngine]:
    """A factory for the threads of one pool: the first engine is a whole one, the others are twins of it, which share
    its big models."""
    lock = threading.Lock()
    first: list[FaceEngine] = []

    def make() -> FaceEngine:
        with lock:
            if not first:
                first.append(engine_factory())
                return first[0]
        return first[0].twin() if isinstance(first[0], FaceEngine) else engine_factory()

    return make


def _file_now(path: str) -> tuple | None:
    """(size, date) of the file; None when it can't be reached."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_size, st.st_mtime_ns


def _is_its_file(row, now: tuple) -> bool:
    """Is the file at the row's path, with this (size, date), the one the row is about? Another photo can have got there
    since the files were looked at, or while the row was kept without its own (the scan guard)."""
    if row["size"] is not None and row["size"] != now[0]:
        return False
    if row["fp"]:
        return imaging.fingerprint(row["path"], now[0]) == row["fp"]
    return row["mtime"] is None or abs(row["mtime"] - now[1] / 1e9) <= 1


def _prepare(row: dict, engine_factory: Callable[[], FaceEngine]) -> tuple:
    """Runs on a pool thread: decode, thumbnail, metadata, face detection and face crops. Only of the file the row is
    about: any other one is left for the next scan, which finds out whose it is.

    Each pool thread keeps its own FaceEngine (they're not thread-safe); the scan thread only writes.
    """
    later = row, None, None, None, [], [], _UNREACHABLE  # stays pending, so the next scan tries again
    now = _file_now(row["path"])
    its_file = now is not None and ("size" not in row or _is_its_file(row, now))
    if (now is not None and not its_file and not row.get("kept") and row["fp"] and row["size"] == now[0]
            and row["mtime"] is not None and abs(row["mtime"] - now[1] / 1e9) <= 1):
        # Changed in place with the same size and date (a program that keeps the date): no scan sees that as a change,
        # so the photo would wait for ever. It is analyzed as it is now, and the row gets the new fingerprint.
        row = {**row, "new_fp": imaging.fingerprint(row["path"], now[0])}
        its_file = bool(row["new_fp"])
    # A damaged file is noted for any other photo: the next scan sees that the file changed and starts anew. A kept one
    # can get its own file back, which is no change.
    if now is None or (row.get("kept") and not its_file):
        return later
    try:
        li = imaging.load(row["path"], config.DETECT_MAX_SIDE)
        if not its_file or _file_now(row["path"]) != now:
            return later
        imaging.save_thumbnail(li.image, config.thumb_path(row["id"]))
    except Exception as e:  # unreadable / corrupt / unsupported
        if _passing(e, row["path"]) or _file_now(row["path"]) != now:
            return later
        return row, None, None, None, [], [], f"{type(e).__name__}: {e}"
    engine = getattr(_local, "engine", None)
    if engine is None:  # model loading errors are real failures: let them end the scan
        engine = _local.engine = engine_factory()
    err = None
    try:
        found = engine.detect(li.bgr())
    except Exception as e:  # pragma: no cover - defensive
        if _passing(e, row["path"]):
            return later
        found, err = [], f"Face detection failed: {e}"
    crops = [imaging.face_crop(li.image, f.box) for f in found]
    return row, li.full_size, li.taken_at, _meta(li), found, crops, err


def _meta(li: imaging.LoadedImage) -> tuple:
    """(phash, dhash, lat, lon) of a photo decoded at DETECT_MAX_SIDE, the size every hash is made from."""
    return (*imaging.look_hashes(li.image), *(li.position or (None, None)))


Rewritten = Callable[[list[int], list[int]], None]


def _retry_passing_errors(db: Database) -> None:
    """Once per library: earlier releases gave a photo up for good when the drive or the memory failed for a moment, or
    when only its EXIF was damaged (a SyntaxError, TypeError or struct.error, whose name is "error")."""
    if db.get_setting("passing_errors_retried"):
        return
    with db.transaction():
        db.x("UPDATE photos SET faces_done=0, error=NULL WHERE kind=0 AND faces_done=1 AND "
             "(error LIKE 'OSError: [Errno%' OR error LIKE 'MemoryError%' OR error LIKE 'SyntaxError:%' "
             "OR error LIKE 'TypeError:%' OR error LIKE 'error:%')")
        db.set_setting("passing_errors_retried", 1)


def _retry_long_text(db: Database) -> None:
    """Once per library: a picture with a very long text or comment in it was given up on (see ``imaging``)."""
    if db.get_setting("png_text_retried"):
        return
    with db.transaction():
        db.x("UPDATE photos SET faces_done=0, error=NULL WHERE kind=0 AND faces_done=1 AND "
             "(error LIKE 'ValueError: Decompressed data too large%' OR error LIKE 'ValueError: Comment is too long%')")
        db.set_setting("png_text_retried", 1)


def _away(db: Database) -> set[int]:
    """The library folders that can't be reached now (a drive or share that is away)."""
    return {f["id"] for f in db.folders() if not os.path.isdir(f["path"])}


class _Grouping:
    """The grouping passes while a scan runs, so People fills in during it.

    The faces that no pass can place become thousands in a big library, and comparing them all with everyone again is
    nearly the whole pass. So most passes place only the faces found since the last one. The first one, and one now and
    then, looks at all: an older face can look like someone only by now, or have lost its person again. (In a small
    library, where that takes no time, each does.) When the scan ends, full_scan has all of them looked at."""

    def __init__(self, db: Database, every: float):
        self.db, self.every = db, every
        self.last = self.full_from = time.monotonic()
        self.wait = every
        self.newest = 0  # the newest face the last pass knew

    def due(self) -> bool:
        return time.monotonic() - self.last > self.wait

    def run(self, should_stop: Callable[[], bool]) -> None:
        began = time.monotonic()
        full = began >= self.full_from
        newest = self.db.one("SELECT MAX(id) FROM faces")[0] or 0
        clustering.cluster(self.db, should_stop=should_stop, since=None if full else self.newest)
        self.newest, self.last = newest, time.monotonic()
        took = self.last - began
        self.wait = max(self.every, GROUP_REST * took)
        if full:
            self.full_from = self.last + FULL_REST * took


def process_pending(db: Database, progress: Progress, changed: Callable[[], None],
                    should_stop: Callable[[], bool], engine_factory: Callable[[], FaceEngine] = FaceEngine,
                    rewritten: Rewritten | None = None) -> int:
    """Analyze photos that need it. ``rewritten(photo_ids, face_ids)`` hears which thumbnails and face
    crops were (re)written, so the UI can drop stale cached copies: an edited photo keeps its id, and
    SQLite hands a deleted face's id to the next new face."""
    _retry_passing_errors(db)
    _retry_long_text(db)
    away = _away(db)
    kept = set().union(*(h.ids for h in held_folders(db)))
    pending = [{**r, "kept": r["id"] in kept}
               for r in db.q("SELECT id, folder_id, path, size, mtime, fp, width, height FROM photos WHERE "
                             f"faces_done=0 AND kind=0 AND id NOT IN ({recycle.HELD}) ORDER BY id")
               if r["folder_id"] not in away]
    total = len(pending)
    if not total:
        return 0
    last_notify = time.monotonic()
    grouping = _Grouping(db, GROUP_EVERY)
    new_photos: list[int] = []
    new_faces: list[int] = []

    def notify():
        if rewritten is not None and (new_photos or new_faces):
            rewritten(new_photos[:], new_faces[:])
        new_photos.clear()
        new_faces.clear()
        changed()

    done = skipped = 0
    # Detection runs on these threads too. OpenCV DNN already spreads each call over several cores and
    # every thread needs a detector of its own (~150 MB with its buffers), so a handful of threads is enough.
    workers = max(2, min(4, (os.cpu_count() or 4) // 2))
    engine_factory = _twins(engine_factory)
    pool = ThreadPoolExecutor(workers)
    rows = iter(pending)
    window: deque = deque()

    def fill():
        # Keep a few photos in flight so the pool never waits on this thread's database writes.
        while len(window) < workers * 2:
            row = next(rows, None)
            if row is None:
                break
            window.append(pool.submit(_prepare, row, engine_factory))

    try:
        fill()
        while window:
            if should_stop():
                raise Cancelled
            row, full_size, taken_at, meta, found, crops, err = window.popleft().result()
            fill()
            if err == _UNREACHABLE:
                skipped += 1  # nothing is written: the photo stays pending for the next scan
            elif full_size is None or (err and not found):
                # Unreadable, or the detector failed: the faces it had (and the user's work on them) stay.
                db.x("UPDATE photos SET faces_done=1, error=? WHERE id=?", (err, row["id"]))
                if full_size is not None:
                    new_photos.append(row["id"])  # its thumbnail was written all the same
            else:
                w, h = full_size
                with db.transaction():
                    new_faces += _replace_faces(db, row, full_size, found, crops)
                    if row.get("new_fp"):
                        db.x("UPDATE photos SET fp=? WHERE id=?", (row["new_fp"], row["id"]))
                    db.x(f"UPDATE photos SET width=?, height=?, {_TAKEN_AT}, date_file=?, date_fp={_READ_FP}, "
                         "faces_done=1, error=?, phash=?, dhash=?, lat=?, lon=?, meta_done=1 WHERE id=?",
                         (w, h, *[taken_at or row["mtime"]] * 2, taken_at or None, err, *meta, row["id"]))
                new_photos.append(row["id"])
            if err != _UNREACHABLE:
                done += 1
            seen = done + skipped
            progress(seen, total, f"Analyzing photos… {seen:,} of {total:,}")
            if grouping.due():
                grouping.run(should_stop)
            now = time.monotonic()
            if now - last_notify > 1.5:
                notify()
                last_notify = now
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        if rewritten is not None and (new_photos or new_faces):
            rewritten(new_photos[:], new_faces[:])
    return done


def backfill_attributes(db: Database, engine: FaceEngine | Callable[[], FaceEngine], progress: Progress,
                        changed: Callable[[], None], should_stop: Callable[[], bool]) -> int:
    """Add expression, head direction and body pose to faces found before those features existed.

    Works from the stored face boxes, so people assignments stay untouched. ``engine`` may be a factory:
    the models (~90 MB) are then only loaded when some face still needs this.
    """
    if not db.one("SELECT 1 FROM faces WHERE attrs_done=0 OR body_done=0 LIMIT 1"):
        return 0
    away = _away(db)
    if all(r[0] in away for r in db.q("SELECT DISTINCT p.folder_id FROM photos p JOIN faces f ON f.photo_id=p.id "
                                      "WHERE (f.attrs_done=0 OR f.body_done=0) AND p.kind=0")):
        return 0  # before the models are loaded
    if not isinstance(engine, FaceEngine) and callable(engine):
        engine = engine()
    want_body = engine.body is not None
    pending = "f.attrs_done=0" + (" OR f.body_done=0" if want_body else "")
    rows = [r for r in db.q(f"SELECT DISTINCT p.id, p.folder_id, p.path FROM photos p JOIN faces f ON f.photo_id=p.id "
                            f"WHERE ({pending}) AND p.kind=0 AND p.id NOT IN ({recycle.HELD}) ORDER BY p.id")
            if r["folder_id"] not in away]
    total = len(rows)
    last_notify = time.monotonic()
    for n, row in enumerate(rows, 1):
        if should_stop():
            raise Cancelled
        todo = db.q("SELECT id, x, y, w, h, ignored, attrs_done, body_done FROM faces f WHERE photo_id=? AND "
                    f"({pending})", (row["id"],))
        try:
            bgr = imaging.load(row["path"], config.DETECT_MAX_SIDE).bgr()
        except Exception as e:
            bgr = None
            if _passing(e, row["path"]):
                todo = []  # away for now: leave the flags so a later scan fills them in
        need_pose = [f for f in todo if want_body and not f["body_done"] and not f["ignored"]]
        poses = engine.poses(bgr, [(f["x"], f["y"], f["w"], f["h"]) for f in need_pose]) if bgr is not None \
            else [None] * len(need_pose)
        pose_of = {f["id"]: body for f, body in zip(need_pose, poses)}
        attrs_of = {}
        detections = None  # detected once per photo, then matched against every stored box
        for f in todo:
            if f["attrs_done"]:
                continue
            attrs = None
            if bgr is not None and not f["ignored"]:
                if detections is None:
                    detections = engine.detect_rows(bgr)
                match = engine.find_row(bgr, (f["x"], f["y"], f["w"], f["h"]), detections)
                if match is not None:
                    attrs = engine.attributes_row(bgr, match)
            attrs_of[f["id"]] = attrs
        with db.transaction():  # only the writes hold the lock
            for f in todo:
                if not f["attrs_done"]:
                    db.set_face_attrs(f["id"], attrs_of[f["id"]])
                if want_body and not f["body_done"]:
                    body = pose_of.get(f["id"])
                    db.set_face_pose(f["id"], body.pose if body else None, bool(body and body.arms_up))
        progress(n, total, f"Reading expressions and poses… {n:,} of {total:,}")
        if time.monotonic() - last_notify > 3:
            changed()
            last_notify = time.monotonic()
    return total


# An EXIF date before this is stored by backfill_meta: releases before 1.13.0 took those dates for "no date".
_OLD_DATES = imaging.local_timestamp(datetime(1901, 1, 1))
META_BATCH = 100


def backfill_meta(db: Database, progress: Progress, changed: Callable[[], None],
                  should_stop: Callable[[], bool]) -> int:
    """Read what photos analyzed before 1.13.0 don't have yet: the hashes look-alike photos are found with, where the
    photo was taken, and a date before 1901. Each file is decoded once, on a few threads; the results are saved in
    small batches, so a stopped scan goes on from there. Nothing is saved for a file that isn't the one the row is
    about (the next scan sees the change), or that can't be read now (it is tried again)."""
    rows = db.q("SELECT id, folder_id, path, size, mtime FROM photos WHERE faces_done=1 AND meta_done=0 "
                f"AND kind=0 AND error IS NULL AND id NOT IN ({recycle.HELD}) ORDER BY id")

    def write(row, result) -> bool:
        meta, taken_at = result
        # The date in the file is kept as well, so that backfill_dates needn't read the file again (see _DATE_UNREAD).
        cur = db.x(f"UPDATE photos SET phash=?, dhash=?, lat=?, lon=?, meta_done=1, date_file=?, date_fp={_READ_FP} "
                   "WHERE id=? AND size IS ? AND mtime IS ? AND faces_done=1 AND meta_done=0",
                   (*meta, taken_at or None, row["id"], row["size"], row["mtime"]))
        if not cur.rowcount or taken_at is None or taken_at >= _OLD_DATES:
            return False
        db.x(f"UPDATE photos SET {_TAKEN_AT} WHERE id=?", (taken_at, taken_at, row["id"]))
        return True

    return _backfill(db, rows, lambda row: _read_meta(row["path"], row["size"], row["mtime"]), write,
                     "Reading photo details…", progress, changed, should_stop)


def _backfill(db: Database, rows: list, read: Callable, write: Callable, text: str, progress: Progress,
              changed: Callable[[], None], should_stop: Callable[[], bool]) -> int:
    """Read something from the files of these photos on a few threads, and save it in small batches. ``read(row)`` runs
    on a pool thread; None: not now. ``write(row, what it returned)`` runs in a transaction, and says whether the photo
    has another date now. Returns how many photos there were, without those on a drive that is away."""
    away = _away(db)
    rows = [r for r in rows if r["folder_id"] not in away]
    total = len(rows)
    if not total:
        return 0
    ready: list[tuple] = []
    last_save = last_notify = time.monotonic()
    new_dates = False

    def save():
        nonlocal new_dates
        with db.transaction():
            for row, result in ready:
                new_dates = write(row, result) or new_dates
        ready.clear()

    workers = max(2, min(4, (os.cpu_count() or 4) // 2))
    pool = ThreadPoolExecutor(workers)
    todo = iter(rows)
    window: deque = deque()

    def fill():
        while len(window) < workers * 2:
            row = next(todo, None)
            if row is None:
                break
            window.append((row, pool.submit(read, row)))

    try:
        fill()
        seen = 0
        while window:
            if should_stop():
                raise Cancelled
            row, job = window.popleft()
            result = job.result()
            fill()
            if result is not None:
                ready.append((row, result))
            seen += 1
            progress(seen, total, f"{text} {seen:,} of {total:,}")
            now = time.monotonic()
            if len(ready) >= META_BATCH or (ready and now - last_save > 2):
                save()
                last_save = now
            if new_dates and now - last_notify > 3:
                changed()
                new_dates, last_notify = False, now
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        if ready:
            save()
    return total


def backfill_dates(db: Database, progress: Progress, changed: Callable[[], None],
                   should_stop: Callable[[], bool]) -> int:
    """Read the date in the file of every photo and video where that wasn't done from this file yet: all of a library
    from before 2.10.0 once, and what an older RulZ analyzed since. Only the start of a file is read. The photos the
    other passes still have to read are left to them. Saved, stopped and tried again as in ``backfill_meta``.

    taken_at follows where the file has a date, except where the user gave one: there date_before does. Without a date
    in the file both stay as they are. Returns how many photos were looked at."""
    rows = db.q(f"SELECT id, folder_id, path, size, mtime, fp, kind FROM photos WHERE {_DATE_UNREAD} AND "
                "(error IS NOT NULL OR meta_done=1) AND (kind=1 OR faces_done=1) "
                f"AND id NOT IN ({recycle.HELD}) ORDER BY id")

    def write(row, result) -> bool:
        taken_at = result[0]
        before = db.one("SELECT taken_at FROM photos WHERE id=?", (row["id"],))
        db.x("UPDATE photos SET taken_at=CASE WHEN date_user IS NULL THEN COALESCE(?1, taken_at) ELSE taken_at END, "
             # An older RulZ read a changed file since: date_before is the old one's, and taken_at was written over.
             f"date_before=CASE WHEN date_user IS NOT NULL THEN COALESCE(?1, CASE WHEN date_fp > '' AND date_fp IS NOT "
             f"{_READ_FP} THEN mtime END, date_before) END, "
             f"date_file=?1, date_fp={_READ_FP} WHERE id=?2 AND size IS ?3 AND mtime IS ?4 AND fp IS ?5",
             (taken_at, row["id"], row["size"], row["mtime"], row["fp"]))
        return before != db.one("SELECT taken_at FROM photos WHERE id=?", (row["id"],))

    return _backfill(db, rows, _read_date, write, "Reading dates…", progress, changed, should_stop)


def _read_date(row) -> tuple | None:
    """Runs on a pool thread: ``(the date in the file or None,)``. None: it is another file now (also when it changed
    while it was read), or it can't be read at the moment (see ``_read_meta``)."""
    before = _as_known(row)
    if before is None:
        return None
    try:
        if row["kind"]:
            taken_at = video.read_mp4(row["path"]).taken_at
        else:
            with Image.open(row["path"]) as im:
                # Asked for its EXIF, Pillow decodes the whole picture of a PNG first, in case there is some behind it.
                behind = im.format != "PNG" or _png_text_behind(row["path"])
                taken_at = imaging._exif_date(im.getexif() if behind else Image.Image.getexif(im))
    except Exception as e:  # noqa: BLE001 - damaged, or no picture at all: it has no date
        if _passing(e, row["path"]):
            return None
        taken_at = None
    return (taken_at or None,) if _as_known(row) == before else None


def _png_text_behind(path: str) -> bool:
    """Does a PNG have EXIF or text after its picture? Only the heads of its chunks are read."""
    with open(path, "rb", buffering=0) as f:
        pos, picture = 8, False
        while True:
            f.seek(pos)
            head = f.read(8)
            if len(head) < 8 or head[4:] == b"IEND":
                return False
            if head[4:] == b"IDAT":
                picture = True
            elif picture and head[4:] in (b"eXIf", b"tEXt", b"zTXt", b"iTXt"):
                return True
            pos += 12 + int.from_bytes(head[:4], "big")


def _read_meta(path: str, size, mtime) -> tuple | None:
    """Runs on a pool thread: ``((phash, dhash, lat, lon), EXIF date or None)`` of the file the row is about. None: it
    is another file now (also when it changed while it was read), or it can't be read at the moment: the drive or the
    memory failed, not the picture."""
    def seen() -> tuple | None:
        try:
            st = os.stat(path)
        except OSError:
            return None
        return (st.st_size, st.st_mtime_ns) if st.st_size == size and abs(st.st_mtime - mtime) <= 1 else None

    before = seen() if mtime is not None else None
    if before is None:
        return None
    try:
        li = imaging.load(path, config.DETECT_MAX_SIDE)
        result = _meta(li), li.taken_at
    except Exception as e:  # noqa: BLE001 - a damaged picture: nothing to read later
        if _passing(e, path):
            return None
        result = (None, None, None, None), None
    return result if seen() == before else None


# ---- videos --------------------------------------------------------------------------------------------------------
VIDEO_SAVE_EVERY = 30       # seconds of work between the points a stopped RulZ can go on from in the middle of a video
VIDEO_GROUP_EVERY = 180     # seconds between the grouping passes while videos are read
DIED_TWICE = "RulZ stopped twice while reading this video"
# Videos this RulZ itself began to read, as (library, photo id): when one of those wasn't ended properly (the library
# was locked just then), RulZ is still here, so it wasn't the video that brought it down.
_begun_here: set[tuple[str, int]] = set()


class _Later(Exception):
    """This video can't be read now (its drive is away, or the file is another one by now): a later scan does it."""


def _as_known(row) -> tuple | None:
    """(size, date) of the file the row is about; None when it can't be reached, or is another file by now."""
    try:
        st = os.stat(row["path"])
    except OSError:
        return None
    if st.st_size != row["size"] or row["mtime"] is None or abs(st.st_mtime - row["mtime"]) > 1:
        return None
    return st.st_size, st.st_mtime_ns


def _videos_todo(db: Database, where: str, order: str) -> list:
    """The videos a pass has to do, without those on a drive that is away."""
    away = _away(db)
    return [r for r in db.q("SELECT id, folder_id, path, size, mtime, fp, duration_ms FROM photos WHERE kind=1 AND "
                            f"{where} AND error IS NULL AND id NOT IN ({recycle.HELD}) ORDER BY {order}")
            if r["folder_id"] not in away]


def _find_crashes(db: Database) -> None:
    """A damaged video can bring the decoder down, and RulZ with it, on every scan. So the library says which video is
    being read (``_attempt``): one that still says so now is one RulZ died on. When that happened twice in a row
    without getting any further in between, the video is left alone until its file changes."""
    for r in db.q("SELECT photo_id, fp, pos_ms, tries, tried_pos FROM video_state WHERE tried_pos IS NOT NULL"):
        if (str(db.path), r["photo_id"]) in _begun_here:
            continue
        got_on = r["tried_pos"] != (-1 if r["pos_ms"] is None else r["pos_ms"])
        tries = 0 if got_on else r["tries"] + 1
        with db.transaction():
            if tries >= 2:
                db.x("UPDATE photos SET faces_done=1, error=? WHERE id=? AND fp IS ?",
                     (DIED_TWICE, r["photo_id"], r["fp"]))
                db.x("DELETE FROM video_state WHERE photo_id=?", (r["photo_id"],))
            else:
                db.x("UPDATE video_state SET tries=?, tried_pos=NULL WHERE photo_id=?", (tries, r["photo_id"]))


@contextmanager
def _attempt(db: Database, row):
    """Around everything that decodes a video: says so in the library before, and takes it back after, however it
    ended. What is saved about an older file of that name is forgotten."""
    db.x("INSERT INTO video_state(photo_id, fp, tried_pos) VALUES(?,?,-1) ON CONFLICT(photo_id) DO UPDATE SET "
         "tries=CASE WHEN fp IS excluded.fp THEN tries ELSE 0 END, "
         "tried_pos=CASE WHEN fp IS excluded.fp THEN COALESCE(pos_ms, -1) ELSE -1 END, "
         "pos_ms=CASE WHEN fp IS excluded.fp THEN pos_ms END, data=CASE WHEN fp IS excluded.fp THEN data END, "
         "fp=excluded.fp", (row["id"], row["fp"]))
    _begun_here.add((str(db.path), row["id"]))
    try:
        yield
    finally:
        try:
            with db.transaction():
                db.x("DELETE FROM video_state WHERE photo_id=? AND pos_ms IS NULL", (row["id"],))
                db.x("UPDATE video_state SET tries=0, tried_pos=NULL WHERE photo_id=?", (row["id"],))
        except sqlite3.OperationalError:  # locked: see _begun_here
            pass


def list_videos(db: Database, progress: Progress, changed: Callable[[], None], should_stop: Callable[[], bool],
                rewritten: Rewritten | None = None) -> int:
    """Get what the pages show of each new video: a picture, its length, when and where it was taken. Quick, so it is
    done for all of them before the first one is searched for people."""
    _find_crashes(db)
    rows = _videos_todo(db, "meta_done=0", "id")
    last_notify = time.monotonic()
    done = 0
    for n, row in enumerate(rows, 1):
        if should_stop():
            raise Cancelled
        progress(n - 1, len(rows), f"Reading videos… {n:,} of {len(rows):,}")
        before = _as_known(row)
        if before is None:
            continue
        with _attempt(db, row):
            about = err = None
            try:
                about, picture = video.look(row["path"], should_stop)
            except video.Stopped:
                raise Cancelled from None
            except video.NotAVideo as e:
                err = str(e)
            except OSError:
                continue
            if _as_known(row) != before or (err and _unreachable(row["path"])):
                continue
            if err:
                db.x("UPDATE photos SET faces_done=1, error=? WHERE id=? AND size IS ? AND mtime IS ?",
                     (err, row["id"], row["size"], row["mtime"]))
            else:
                try:
                    imaging.save_thumbnail(picture, config.thumb_path(row["id"]))
                except OSError:
                    continue
                db.x(f"UPDATE photos SET width=?, height=?, duration_ms=?, {_TAKEN_AT}, date_file=?, "
                     f"date_fp={_READ_FP}, lat=?, lon=?, meta_done=1 WHERE id=? AND size IS ? AND mtime IS ?",
                     (about.width, about.height, about.duration_ms, *[about.taken_at or row["mtime"]] * 2,
                      about.taken_at or None, *(about.position or (None, None)), row["id"], row["size"], row["mtime"]))
                if rewritten is not None:
                    rewritten([row["id"]], [])
            done += 1
        if time.monotonic() - last_notify > 1.5:
            changed()
            last_notify = time.monotonic()
    return done


def _video_faces(ms: int, bgr: np.ndarray, engine_factory: Callable[[], FaceEngine]) -> list[video.Sighting] | None:
    """Runs on a pool thread: the faces in one frame. None: the detector failed on it."""
    engine = getattr(_local, "engine", None)
    if engine is None:  # model loading errors are real failures: let them end the scan
        engine = _local.engine = engine_factory()
    H, W = bgr.shape[:2]
    out = []
    try:
        found = [f for f in engine.detect(bgr) if min(f.box[2] * W, f.box[3] * H) >= config.MIN_VIDEO_FACE_PX]
        picture = video.to_image(bgr) if found else None
        for f in found:
            a = f.attrs
            # The crop is a JPEG from here on, so that a video read in two goes ends up with the same files.
            jpeg = BytesIO()
            imaging.face_crop(picture, f.box).save(jpeg, "JPEG", quality=88)
            out.append(video.Sighting(ms, tuple(map(float, f.box)), float(f.score), f.embedding,
                                      float(min(f.box[2] * W, f.box[3] * H)), video.sharpness(bgr, f.box),
                                      jpeg.getvalue(), a.expression, a.expr_conf, a.yaw, a.pitch, a.roll, a.pose,
                                      a.arms_up))
    except Exception:  # noqa: BLE001 - one frame the detector can't take: the next one will do
        return None
    return out


def _replace_appearances(db: Database, photo_id: int, found: list[video.Appearance]) -> list[int]:
    """Store the faces of a video that was read (inside the caller's transaction); returns the new face ids.

    When a changed video is read again, the user's work on its old faces (who it is, "not a face", the "not this
    person" and "not the same person" answers, profile pictures) goes to the new face that looks most like the old
    one, and to the nearest in time of equal ones. Not to the one at the same time: after a cut, someone else is
    there. What finds no face that looks like it is dropped with it."""
    old = db.q("SELECT id, person_id, assigned_by, ignored, frame_ms, embedding FROM faces WHERE photo_id=? "
               "ORDER BY id", (photo_id,))
    new_ids = []
    for a in found:
        b = a.best
        face = DetectedFace(b.box, b.score, b.embedding, FaceAttrs(b.expression, b.expr_conf, b.yaw, b.pitch, b.roll,
                                                                   b.pose, b.arms_up))
        face_id = db.insert_face(photo_id, face, when=(b.ms, a.from_ms, a.to_ms))
        new_ids.append(face_id)
        try:
            path = config.face_crop_path(face_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b.crop)
        except OSError:
            pass
    if old and found:
        _carry_over(db, photo_id, old, found, new_ids)
    db.delete_faces([o["id"] for o in old])
    return new_ids


def _carry_over(db: Database, photo_id: int, old: list, found: list[video.Appearance], new_ids: list[int]) -> None:
    least = db.match_threshold()
    vecs = np.stack([a.best.embedding for a in found])
    rejected: dict[int, list[int]] = {}
    for f, p in db.q("SELECT r.face_id, r.person_id FROM rejections r JOIN faces f ON f.id=r.face_id "
                     "WHERE f.photo_id=?", (photo_id,)):
        rejected.setdefault(f, []).append(p)
    taken: dict[int, int | None] = {}  # new face -> the person it got
    # Every pair that looks alike, the best first. The user's own decisions come before all automatic ones: those never
    # take their place. A new face that is taken leaves the next old one its second best, not nothing.
    pairs = []
    for n, o in enumerate(old):
        if o["embedding"] is None:
            continue
        decided = o["assigned_by"] == "user" or o["ignored"] or o["id"] in rejected
        sims = vecs @ from_blob(o["embedding"])
        pairs += [(not decided, -round(float(sims[i]), 2), abs(found[i].best.ms - (o["frame_ms"] or 0)), n, i)
                  for i in range(len(found)) if sims[i] >= least]
    pairs.sort()
    goes_to: dict[int, int] = {}  # old face -> new face
    for *_, n, i in pairs:
        if n not in goes_to and i not in taken:
            goes_to[n] = i
            taken[i] = old[n]["person_id"]
    first = {}
    for *_, n, i in pairs:
        first.setdefault(n, i)
    heirs: dict[int, int] = {}
    junk = {i for n, i in goes_to.items() if old[n]["ignored"]}  # new faces that are "not a face"
    for n, o in enumerate(old):
        i = goes_to.get(n, first.get(n))
        if i is None:
            continue
        if n in goes_to:
            db.x("UPDATE faces SET person_id=?, assigned_by=?, ignored=? WHERE id=?",
                 (o["person_id"], o["assigned_by"], o["ignored"], new_ids[i]))
        # A second old face of the same new one only adds what doesn't speak against the first. "Not the same person" is
        # about the person it was with, so that goes on only when both were the same one's.
        if n in goes_to or (o["person_id"] == taken[i] and i not in junk):
            heirs[o["id"]] = new_ids[i]
        db.conn.executemany("INSERT OR IGNORE INTO rejections(face_id, person_id) VALUES(?,?)",
                            [(new_ids[i], p) for p in rejected.get(o["id"], ()) if p != taken[i]])
        db.x("UPDATE people SET cover_face_id=? WHERE cover_face_id=? AND id IS ?", (new_ids[i], o["id"], taken[i]))
    db.hand_on_pairs(heirs)


class _VideoRead:
    """Reading one video for faces: from where an earlier scan got to, to the end."""

    def __init__(self, db: Database, row, pool: ThreadPoolExecutor, in_flight: int,
                 engine_factory: Callable[[], FaceEngine], should_stop: Callable[[], bool],
                 say: Callable[[int], None]):
        self.db, self.row, self.pool, self.in_flight = db, row, pool, in_flight
        self.engine_factory, self.should_stop, self.say = engine_factory, should_stop, say
        self.jobs: deque = deque()
        self.before = _as_known(row)
        if self.before is None:
            raise _Later
        state = db.one("SELECT pos_ms, data FROM video_state WHERE photo_id=? AND fp IS ?", (row["id"], row["fp"]))
        self.pos: int | None = state["pos_ms"] if state is not None else None  # the last frame whose faces are in
        self.tracker = video.Tracker.load(state["data"] or "") if self.pos is not None else None
        if self.tracker is None:
            self.pos = None
            self.tracker = video.Tracker(db.match_threshold())
            db.x("UPDATE video_state SET pos_ms=NULL, data=NULL WHERE photo_id=? AND pos_ms IS NOT NULL", (row["id"],))
        self.save_every = VIDEO_SAVE_EVERY

    def _take(self) -> None:
        """Put the faces of the oldest frame that is being looked at in place."""
        ms, job = self.jobs.popleft()
        faces = job.result()
        if faces is not None:
            self.tracker.add(ms, faces)
        self.pos = ms

    def _save(self) -> None:
        """Keep what is found so far. Not when the file isn't the same any more: it belongs to neither then."""
        if _as_known(self.row) != self.before:
            raise _Later
        try:
            self.db.x("UPDATE video_state SET pos_ms=?, data=? WHERE photo_id=? AND fp IS ?",
                      (self.pos, self.tracker.dump(), self.row["id"], self.row["fp"]))
        except sqlite3.OperationalError:  # locked: the next time will do
            pass

    def _frames(self) -> int:
        """Read on from ``pos`` to the end; returns the time of the last frame there was."""
        frames = video.Sampler(self.row["path"], should_stop=self.should_stop, after_ms=self.pos)
        saved, last_save = self.pos, time.monotonic()
        for ms, bgr in frames:
            self.jobs.append((ms, self.pool.submit(_video_faces, ms, bgr, self.engine_factory)))
            while self.jobs and (len(self.jobs) >= self.in_flight or self.jobs[0][1].done()):
                self._take()
            self.say(ms)
            now = time.monotonic()
            if self.pos != saved and now - last_save >= self.save_every:
                self._save()
                saved, last_save = self.pos, time.monotonic()
                # A long video with many people is a lot to save: never more than a fifth of the time.
                self.save_every = max(VIDEO_SAVE_EVERY, 5 * (last_save - now))
        while self.jobs:
            if self.should_stop():
                raise video.Stopped
            self._take()
        return frames.last_ms

    def read(self) -> list[int]:
        """The ids of the faces it has now, all stored at once at the very end. _Later, Cancelled."""
        row = self.row
        try:
            last = self._frames()
            # Less than there should be: the drive may have been gone for a moment, so look once more from here. A
            # damaged video ends at the same place again.
            while row["duration_ms"] and last < row["duration_ms"] * 0.95 - 5000:
                again = self._frames()
                if again <= last:
                    break
                last = again
        except video.Stopped:
            while self.jobs and not self.jobs[0][1].cancel():  # the ones that are nearly done
                self._take()
            if self.pos is not None:
                self._save()
            raise Cancelled from None
        except OSError as e:
            raise _Later from e
        except video.NotAVideo as e:
            return self._failed(str(e))
        finally:
            for _, job in self.jobs:
                job.cancel()
        if self.pos is None:
            return self._failed("RulZ can't get a picture out of this video")
        if not self.tracker.looked:  # in none of the frames, also not before a stop
            return self._failed("Face detection failed")
        if _as_known(row) != self.before:
            raise _Later
        db = self.db
        with db.transaction():
            cur = db.x("UPDATE photos SET faces_done=1, duration_ms=COALESCE(duration_ms, ?) WHERE id=? AND size IS ? "
                       "AND mtime IS ? AND faces_done=0", (last or None, row["id"], row["size"], row["mtime"]))
            if not cur.rowcount:
                raise _Later
            new_ids = _replace_appearances(db, row["id"], self.tracker.finish())
            db.x("DELETE FROM video_state WHERE photo_id=?", (row["id"],))
        return new_ids

    def _failed(self, why: str) -> list[int]:
        """It can't be read: it says so, and keeps the faces it had (and the user's work on them)."""
        if _as_known(self.row) != self.before or _unreachable(self.row["path"]):
            raise _Later
        with self.db.transaction():
            self.db.x("UPDATE photos SET faces_done=1, error=? WHERE id=? AND size IS ? AND mtime IS ?",
                      (why, self.row["id"], self.row["size"], self.row["mtime"]))
            self.db.x("DELETE FROM video_state WHERE photo_id=?", (self.row["id"],))
        return []


def process_videos(db: Database, progress: Progress, changed: Callable[[], None], should_stop: Callable[[], bool],
                   engine_factory: Callable[[], FaceEngine] = FaceEngine, rewritten: Rewritten | None = None) -> int:
    """Look for people in the videos that still need it, one after the other, the shortest first (so a folder of clips
    isn't behind a two-hour recording). It can take hours: each video is stored when it is done, and a video that was
    stopped half-way goes on from there on the next scan. Nothing while "Find people in videos" is off."""
    if not db.video_faces_on():
        return 0
    _find_crashes(db)
    rows = _videos_todo(db, "faces_done=0 AND meta_done=1", "duration_ms IS NULL, duration_ms, id")
    if not rows:
        return 0
    seconds = [(r["duration_ms"] or 60_000) // 1000 + 1 for r in rows]
    total, before, done = sum(seconds), 0, 0
    grouping, ungrouped = _Grouping(db, VIDEO_GROUP_EVERY), False

    def stop() -> bool:
        return should_stop() or not db.video_faces_on()

    workers = max(2, min(4, (os.cpu_count() or 4) // 2))
    engine_factory = _twins(engine_factory)
    pool = ThreadPoolExecutor(workers)
    try:
        for n, row in enumerate(rows, 1):
            if should_stop():
                raise Cancelled
            name = os.path.basename(row["path"])

            def say(ms: int) -> None:
                at = video.clock(ms) + (f" of {video.clock(row['duration_ms'])}" if row["duration_ms"] else "")
                progress(before + min(ms // 1000, seconds[n - 1]), total,
                         f"Looking for people in videos… {n:,} of {len(rows):,} · {name} · {at}")

            try:
                with _attempt(db, row):
                    new_faces = _VideoRead(db, row, pool, workers * 2, engine_factory, stop, say).read()
            except _Later:
                pass
            except Cancelled:
                if should_stop():
                    raise
                break  # "Find people in videos" was switched off
            else:
                done += 1
                ungrouped = ungrouped or bool(new_faces)
                if rewritten is not None and new_faces:
                    rewritten([], new_faces)
                if ungrouped and grouping.due():
                    grouping.run(should_stop)
                    ungrouped = False
                changed()
            before += seconds[n - 1]
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return done


def full_scan(db: Database, engine: FaceEngine | Callable[[], FaceEngine], progress: Progress,
              changed: Callable[[], None], should_stop: Callable[[], bool],
              rewritten: Rewritten | None = None) -> str:
    bad_names: list[str] = []
    n_changed = sync_files(db, progress, should_stop, rewritten, bad_names)
    if n_changed:
        changed()
    n = process_pending(db, progress, changed, should_stop, rewritten=rewritten)
    if backfill_attributes(db, engine, progress, changed, should_stop):
        changed()
    progress(0, 0, "Grouping faces…")
    clustering.cluster(db, should_stop=should_stop)
    changed()
    # Last, so that People never waits for it (an older library has every photo to read once).
    if backfill_meta(db, progress, changed, should_stop):
        changed()
    if backfill_dates(db, progress, changed, should_stop):
        changed()
    if list_videos(db, progress, changed, should_stop, rewritten):
        changed()
    n_videos = process_videos(db, progress, changed, should_stop, engine if callable(engine) else FaceEngine, rewritten)
    if n_videos:
        progress(0, 0, "Grouping faces…")
        clustering.cluster(db, should_stop=should_stop)
        changed()
    s = db.stats()

    def count(n: int, what: str, more: str = "") -> str:
        return f"{n:,} {what if n == 1 else more or what + 's'}"

    msg = f"{count(s['photos'] - s['videos'], 'photo')} · " \
        + (f"{count(s['videos'], 'video')} · " if s["videos"] else "") + count(s["people"], "person", "people")
    if n or n_videos:
        msg = "Analyzed " + " and ".join(([count(n, "photo")] if n else []) +
                                         ([count(n_videos, "video")] if n_videos else [])) + ". " + msg
    # Files that couldn't be opened this time (a drive or share away): tried again next scan. A video that only waits
    # for "Find people in videos" isn't one.
    photos, videos = db.one("SELECT SUM(kind=0 AND faces_done=0), SUM(kind=1 AND error IS NULL AND (meta_done=0 OR "
                            "(faces_done=0 AND ?))) FROM photos", (db.video_faces_on(),))
    away = " and ".join(([count(photos, "photo")] if photos else []) + ([count(videos, "video")] if videos else []))
    if away:
        msg += f" · {away} couldn't be opened and will be tried again on the next scan"
    if bad_names:
        shown = bad_names[0].encode("utf-8", "replace").decode("utf-8")  # a ? for what can't be shown
        msg += f" · {count(len(bad_names), 'file')} left out because of a broken character in the name: {shown}" \
               + (f" and {len(bad_names) - 1:,} more" if len(bad_names) > 1 else "") \
               + f". Rename {'it' if len(bad_names) == 1 else 'them'} and scan again"
    kept = sum(h.missing for h in held_folders(db))
    if kept:
        msg += f" · {count(kept, 'missing photo')} {'was' if kept == 1 else 'were'} kept until you decide about " \
               f"{'it' if kept == 1 else 'them'}"
    return msg
