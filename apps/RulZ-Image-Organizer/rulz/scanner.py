"""Library indexing: find image files, make thumbnails, detect faces and group them.

UI-independent; the Qt worker in ``ui/worker.py`` drives it with callbacks.
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from io import BytesIO
from typing import Callable

import numpy as np

from . import clustering, config, imaging, recycle, video
from .db import Database, from_blob
from .faces import DetectedFace, FaceAttrs, FaceEngine

Progress = Callable[[int, int, str], None]

# Library changes are written in short transactions of this many photos, so the UI can save its own
# edits in between instead of waiting on (or failing behind) the scanner's write lock.
BATCH = 1000
# Seconds between the grouping passes that run during a long scan (stretched when grouping is slow).
GROUP_EVERY = 20


class Cancelled(Exception):
    pass


def _walk(root: str, should_stop: Callable[[], bool], unreadable: set[str] | None = None):
    """Yield (path, size, mtime) of every image and video under ``root``.

    Folders and files that can't be read right now (access denied, a network hiccup) are added to
    ``unreadable``, so the caller can tell "gone" from "couldn't look".
    """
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
    return bool(db.one("""SELECT EXISTS(SELECT 1 FROM photos WHERE id=?1 AND favorite=1)
        OR EXISTS(SELECT 1 FROM album_photos WHERE photo_id=?1)
        OR EXISTS(SELECT 1 FROM faces WHERE photo_id=?1 AND (assigned_by='user' OR manual=1 OR ignored=1))
        OR EXISTS(SELECT 1 FROM faces f JOIN rejections r ON r.face_id=f.id WHERE f.photo_id=?1)""", (photo_id,))[0])


def sync_files(db: Database, progress: Progress, should_stop: Callable[[], bool],
               rewritten: Rewritten | None = None) -> int:
    """Bring the photos table in line with what's on disk. Returns number of new/changed photos.

    ``rewritten`` hears the ids of deleted photos and faces: new rows may get those ids, and their cached
    thumbnails must not show up for them."""
    # First, photos a stopped RulZ left on their way to the Recycle Bin get their names back. The rows of the ones that
    # can't be sorted out now are left alone, whatever is under their names.
    held = recycle.recover_guards(db)
    changed = 0
    for folder in db.folders():
        fid, root = folder["id"], folder["path"]
        if not os.path.isdir(root):
            continue  # drive unplugged? keep what we have
        progress(0, 0, f"Looking for photos and videos in {root}")
        known = {r["path"]: r for r in db.q("SELECT id, path, size, mtime, fp, kind, duration_ms FROM photos "
                                         "WHERE folder_id=?", (fid,))}
        found: dict[str, tuple[int, float]] = {}
        unreadable: set[str] = set()
        for path, size, mtime in _walk(root, should_stop, unreadable):
            found[path] = (size, mtime)
            if len(found) % 500 == 0:
                progress(0, 0, f"Looking for photos and videos… {len(found):,} found")
        _leave_out(db, root, found, known, unreadable, should_stop)

        missing = {p: r for p, r in known.items() if p not in found and r["id"] not in held}
        if unreadable:
            # A folder we couldn't list this time is not a deleted folder: keep its photos and their tags.
            missing = {p: r for p, r in missing.items() if not _under(p, unreadable)}
        # By kind as well: a photo that got a video's name (or the reverse) is something else now, not a moved photo.
        missing_by_fp: dict[tuple[int, str], list] = {}
        for r in missing.values():
            if r["fp"]:
                missing_by_fp.setdefault((r["kind"], r["fp"]), []).append(r)
        # name -> sizes of the new files with that name (a duplicate's moved copy keeps its name and size)
        new_names: dict[str, set[int]] = {}
        if missing_by_fp:
            for p, (size, _) in found.items():
                if p not in known:
                    new_names.setdefault(os.path.basename(p).lower(), set()).add(size)
        unsure_sizes: set[int] = set()  # sizes of new files that couldn't be read: a missing photo may be one
        updated: list[tuple[int, int, float, str]] = []  # (photo id, size, mtime, fp) of changed files
        touched: list[tuple[float, int]] = []            # (mtime, photo id): new date, same content
        moved: list[tuple[str, float, int]] = []
        new_rows: list[tuple] = []

        def flush():
            nonlocal changed
            if not (updated or touched or moved or new_rows):
                return
            with db.transaction():
                # A changed file is analyzed again; its faces stay until then, and the user's work on them
                # moves over to the new detection (_replace_faces).
                # Its hashes and position are of the old picture: they are read again with the faces.
                db.conn.executemany("UPDATE photos SET size=?, mtime=?, fp=?, faces_done=0, error=NULL, phash=NULL, "
                                    "dhash=NULL, lat=NULL, lon=NULL, duration_ms=NULL, meta_done=0 WHERE id=?",
                                    [(size, mtime, fp, photo_id) for photo_id, size, mtime, fp in updated])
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
            row = known.get(path)
            if row is not None:
                if row["id"] in held:
                    continue
                if row["size"] != size or abs((row["mtime"] or 0) - mtime) > 1:
                    fp = imaging.fingerprint(path, size)
                    if not fp:
                        continue  # can't read it right now: leave it (and its tags) for the next scan
                    if fp == row["fp"] and row["size"] == size and not _uncompressed(path):
                        # Only the file date moved (a copy or backup tool, a DST shift on a FAT32 card):
                        # the picture is the same, so its faces and the user's corrections stay.
                        touched.append((mtime, row["id"]))
                    else:
                        updated.append((row["id"], size, mtime, fp))
            else:
                fp = imaging.fingerprint(path, size)
                if not fp:
                    unsure_sizes.add(size)
                    continue  # added on a later scan, once it can be read
                kind = int(video.is_video(path))
                moved_row = _take_moved(missing_by_fp, (kind, fp), path, new_names)
                if moved_row is not None:
                    # Same file, new name/location: keep its faces and people.
                    moved.append((path, mtime, moved_row["id"]))
                    missing.pop(moved_row["path"], None)
                else:
                    new_rows.append((fid, path, size, mtime, fp, mtime, kind))
            if len(updated) + len(touched) + len(moved) + len(new_rows) >= BATCH:
                flush()
        flush()
        # A moved file keeps its size: a missing photo the size of an unreadable new file may just have moved.
        gone = [r["id"] for r in missing.values() if r["size"] not in unsure_sizes]
        if gone:
            deleted = db.delete_photos(gone)
            if rewritten is not None:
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
        how it was assigned, "not a face", the "not this person" answers, and being someone's profile photo;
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
    same_layout = (row["width"] is None or (row["width"], row["height"]) == tuple(full_size)) \
        and (not prev or not found or bool(match))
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
        db.x("UPDATE faces SET person_id=?, assigned_by=?, ignored=? WHERE id=?",
             (best["person_id"], best["assigned_by"], best["ignored"], face_id))
        db.conn.executemany("INSERT OR IGNORE INTO rejections(face_id, person_id) VALUES(?,?)",
                            [(face_id, p) for p in rejected.get(best["id"], ())])
        db.conn.executemany("UPDATE people SET cover_face_id=? WHERE id=?",
                            [(face_id, p) for p in covers.get(best["id"], ())])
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
                new_names: dict[str, set[int]]):
    """Pick (and remove) the missing photo a new file at ``path`` was moved from, or None. ``fp``: (kind, fingerprint).

    Several missing photos can share a fingerprint (duplicate copies): prefer the one with the same file
    name, so each renamed or moved copy keeps its own row and tags. Rows whose name and size another new
    file has (``new_names``: lower-case name -> sizes) are left for that file; if every candidate is taken
    that way, this file is an extra copy and gets a row of its own.
    """
    rows = missing_by_fp.get(fp)
    if not rows:
        return None
    name = os.path.basename(path).lower()
    names = [os.path.basename(r["path"]).lower() for r in rows]
    pick = next((i for i, n in enumerate(names) if n == name), None)
    if pick is None:
        pick = next((i for i, (n, r) in enumerate(zip(names, rows)) if r["size"] not in new_names.get(n, ())),
                    None)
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


def _prepare(row, engine_factory: Callable[[], FaceEngine]) -> tuple:
    """Runs on a pool thread: decode, thumbnail, metadata, face detection and face crops.

    Each pool thread keeps its own FaceEngine (they're not thread-safe); the scan thread only writes.
    """
    try:
        li = imaging.load(row["path"], config.DETECT_MAX_SIDE)
        imaging.save_thumbnail(li.image, config.thumb_path(row["id"]))
    except Exception as e:  # unreadable / corrupt / unsupported
        # Only away for now (the open itself failed, or still fails): stays pending, so the next scan tries again.
        if isinstance(e, (FileNotFoundError, PermissionError)) or _unreachable(row["path"]):
            return row, None, None, None, [], [], _UNREACHABLE
        return row, None, None, None, [], [], f"{type(e).__name__}: {e}"
    engine = getattr(_local, "engine", None)
    if engine is None:  # model loading errors are real failures: let them end the scan
        engine = _local.engine = engine_factory()
    err = None
    try:
        found = engine.detect(li.bgr())
    except Exception as e:  # pragma: no cover - defensive
        found, err = [], f"Face detection failed: {e}"
    crops = [imaging.face_crop(li.image, f.box) for f in found]
    return row, li.full_size, li.taken_at, _meta(li), found, crops, err


def _meta(li: imaging.LoadedImage) -> tuple:
    """(phash, dhash, lat, lon) of a photo decoded at DETECT_MAX_SIDE, the size every hash is made from."""
    return (*imaging.look_hashes(li.image), *(li.position or (None, None)))


Rewritten = Callable[[list[int], list[int]], None]


def process_pending(db: Database, progress: Progress, changed: Callable[[], None],
                    should_stop: Callable[[], bool], engine_factory: Callable[[], FaceEngine] = FaceEngine,
                    rewritten: Rewritten | None = None) -> int:
    """Analyze photos that need it. ``rewritten(photo_ids, face_ids)`` hears which thumbnails and face
    crops were (re)written, so the UI can drop stale cached copies: an edited photo keeps its id, and
    SQLite hands a deleted face's id to the next new face."""
    pending = db.q("SELECT id, path, mtime, width, height FROM photos WHERE faces_done=0 AND kind=0 "
                   f"AND id NOT IN ({recycle.HELD}) ORDER BY id")
    total = len(pending)
    if not total:
        return 0
    last_notify = last_group = time.monotonic()
    group_every = GROUP_EVERY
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
    # every thread loads its own models (~90 MB before buffers), so a handful of threads is enough.
    workers = max(2, min(4, (os.cpu_count() or 4) // 2))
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
                    db.x("UPDATE photos SET width=?, height=?, taken_at=?, faces_done=1, error=?, phash=?, dhash=?, "
                         "lat=?, lon=?, meta_done=1 WHERE id=?",
                         (w, h, taken_at or row["mtime"], err, *meta, row["id"]))
                new_photos.append(row["id"])
            if err != _UNREACHABLE:
                done += 1
            seen = done + skipped
            progress(seen, total, f"Analyzing photos… {seen:,} of {total:,}")
            now = time.monotonic()
            if now - last_group > group_every:  # group periodically so People fills in during long scans
                clustering.cluster(db)
                took = time.monotonic() - now
                # Grouping reads every face, so it slows down as the library grows: never let it take
                # more than about a fifth of the scan.
                group_every = max(GROUP_EVERY, 5 * took)
                last_group = now = time.monotonic()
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
    if not isinstance(engine, FaceEngine) and callable(engine):
        engine = engine()
    want_body = engine.body is not None
    pending = "f.attrs_done=0" + (" OR f.body_done=0" if want_body else "")
    rows = db.q(f"SELECT DISTINCT p.id, p.path FROM photos p JOIN faces f ON f.photo_id=p.id "
                f"WHERE ({pending}) AND p.kind=0 AND p.id NOT IN ({recycle.HELD}) ORDER BY p.id")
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
            if isinstance(e, (FileNotFoundError, PermissionError)) or _unreachable(row["path"]):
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
    away = {f["id"] for f in db.folders() if not os.path.isdir(f["path"])}
    rows = [r for r in db.q("SELECT id, folder_id, path, size, mtime FROM photos WHERE faces_done=1 AND meta_done=0 "
                            f"AND kind=0 AND error IS NULL AND id NOT IN ({recycle.HELD}) ORDER BY id")
            if r["folder_id"] not in away]
    total = len(rows)
    if not total:
        return 0
    ready: list[tuple] = []
    last_save = last_notify = time.monotonic()
    new_dates = False

    def save():
        nonlocal new_dates
        with db.transaction():
            for row, meta, taken_at in ready:
                cur = db.x("UPDATE photos SET phash=?, dhash=?, lat=?, lon=?, meta_done=1 WHERE id=? AND size IS ? AND "
                           "mtime IS ? AND faces_done=1 AND meta_done=0", (*meta, row["id"], row["size"], row["mtime"]))
                if cur.rowcount and taken_at is not None and taken_at < _OLD_DATES:
                    db.x("UPDATE photos SET taken_at=? WHERE id=?", (taken_at, row["id"]))
                    new_dates = True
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
            window.append((row, pool.submit(_read_meta, row["path"], row["size"], row["mtime"])))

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
                ready.append((row, *result))
            seen += 1
            progress(seen, total, f"Reading photo details… {seen:,} of {total:,}")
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
    except Exception as e:  # noqa: BLE001 - a damaged picture (Pillow's OSError has no errno): nothing to read later
        if isinstance(e, MemoryError) or getattr(e, "errno", None) is not None or _unreachable(path):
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
    away = {f["id"] for f in db.folders() if not os.path.isdir(f["path"])}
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
                db.x("UPDATE photos SET width=?, height=?, duration_ms=?, taken_at=?, lat=?, lon=?, meta_done=1 "
                     "WHERE id=? AND size IS ? AND mtime IS ?",
                     (about.width, about.height, about.duration_ms,
                      row["mtime"] if about.taken_at is None else about.taken_at, *(about.position or (None, None)),
                      row["id"], row["size"], row["mtime"]))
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
    person" answers, profile pictures) goes to the new face that looks most like the old one, and to the nearest in
    time of equal ones. Not to the one at the same time: after a cut, someone else is there. What finds no face
    that looks like it is dropped with it."""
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
    for n, o in enumerate(old):
        i = goes_to.get(n, first.get(n))
        if i is None:
            continue
        if n in goes_to:
            db.x("UPDATE faces SET person_id=?, assigned_by=?, ignored=? WHERE id=?",
                 (o["person_id"], o["assigned_by"], o["ignored"], new_ids[i]))
        # A second old face of the same new one only adds what doesn't speak against the first.
        db.conn.executemany("INSERT OR IGNORE INTO rejections(face_id, person_id) VALUES(?,?)",
                            [(new_ids[i], p) for p in rejected.get(o["id"], ()) if p != taken[i]])
        db.x("UPDATE people SET cover_face_id=? WHERE cover_face_id=? AND id IS ?", (new_ids[i], o["id"], taken[i]))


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
    last_group, group_every, ungrouped = time.monotonic(), VIDEO_GROUP_EVERY, False

    def stop() -> bool:
        return should_stop() or not db.video_faces_on()

    workers = max(2, min(4, (os.cpu_count() or 4) // 2))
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
                if ungrouped and time.monotonic() - last_group > group_every:
                    began = time.monotonic()
                    clustering.cluster(db)
                    last_group, ungrouped = time.monotonic(), False
                    group_every = max(VIDEO_GROUP_EVERY, 5 * (last_group - began))
                changed()
            before += seconds[n - 1]
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return done


def full_scan(db: Database, engine: FaceEngine | Callable[[], FaceEngine], progress: Progress,
              changed: Callable[[], None], should_stop: Callable[[], bool],
              rewritten: Rewritten | None = None) -> str:
    n_changed = sync_files(db, progress, should_stop, rewritten)
    if n_changed:
        changed()
    n = process_pending(db, progress, changed, should_stop, rewritten=rewritten)
    if backfill_attributes(db, engine, progress, changed, should_stop):
        changed()
    progress(0, 0, "Grouping faces…")
    clustering.cluster(db)
    changed()
    # Last, so that People never waits for it (an older library has every photo to read once).
    if backfill_meta(db, progress, changed, should_stop):
        changed()
    if list_videos(db, progress, changed, should_stop, rewritten):
        changed()
    n_videos = process_videos(db, progress, changed, should_stop, engine if callable(engine) else FaceEngine, rewritten)
    if n_videos:
        progress(0, 0, "Grouping faces…")
        clustering.cluster(db)
        changed()
    s = db.stats()

    def count(n: int, what: str) -> str:
        return f"{n:,} {what}{'s' if n != 1 else ''}"

    msg = f"{s['photos'] - s['videos']:,} photos · " + (f"{count(s['videos'], 'video')} · " if s["videos"] else "") \
        + f"{s['people']:,} people"
    if n or n_videos:
        msg = "Analyzed " + " and ".join(([f"{n:,} photos"] if n else []) +
                                         ([count(n_videos, "video")] if n_videos else [])) + ". " + msg
    # Files that couldn't be opened this time (a drive or share away): tried again next scan. A video that only waits
    # for "Find people in videos" isn't one.
    photos, videos = db.one("SELECT SUM(kind=0 AND faces_done=0), SUM(kind=1 AND error IS NULL AND (meta_done=0 OR "
                            "(faces_done=0 AND ?))) FROM photos", (db.video_faces_on(),))
    away = " and ".join(([count(photos, "photo")] if photos else []) + ([count(videos, "video")] if videos else []))
    if away:
        msg += f" · {away} couldn't be opened and will be tried again on the next scan"
    return msg
