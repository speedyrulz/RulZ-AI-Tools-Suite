"""Export a person's photos: a training set for LoRA training, and a folder for a family-tree program (no Qt here;
``ui/worker.py`` runs them on a background thread).

Both only read the library and the user's photos. Nothing is ever written into a photo, and nothing in the
destination is ever overwritten: a name that is taken gets the next free number (or " (2)", " (3)" ...), and
the final name is claimed with a rename that fails when the target exists, so a file at its final name is
always complete. Each file is first written to a temporary file made for it alone (an exclusive create under a
random name), and only that file is ever removed again.

Videos are copied for a family tree like photos; a training set and portrait.jpg are only made from photos.

A photo whose library row no longer describes the file (missing, changed since the last scan, faces not read
from it, the last read failed) is left out and listed: see ``checks.stale_reason``.
"""
from __future__ import annotations

import csv
import math
import os
import re
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import Callable, Iterator

from PIL import Image

from . import checks, imaging, transfer, video
from .db import Database

Progress = Callable[[int, int, str], None]

MIN_FACE_PX = 128              # a face smaller than this on the original photo is not used for training
SHOULDERS_SCALE = 2.2          # the square's side, in face sizes
SHOULDERS_SHIFT = 0.12         # the square's centre sits this much of its side below the face's centre
JPEG_QUALITY = 95
PORTRAIT_SIDE = 1024
SIZES = (768, 1024, 1536, 0)   # long side in pixels; 0 = the original size
FULL = 10 ** 6                 # "load at full size" for imaging.load
READERS = 4                    # so many photos are read at once for a training set
AHEAD_PIXELS = 100_000_000     # but no more than so many pixels of them (some 600 MB while they are read)


@dataclass
class TrainingOptions:
    crop: str = "face"             # "face" (face and shoulders) or "photo" (the whole photo)
    size: int = 1024               # long side in pixels, 0 = original; never scaled up
    only_alone: bool = False       # only photos where this person is the only one
    only_confirmed: bool = False   # only faces the user confirmed or tagged
    write_txt: bool = False        # a .txt with each image: trigger word, then the photo's AI tags
    trigger: str = ""


@dataclass
class ExportResult:
    written: int = 0               # images (training set) or photos (family tree) written
    skipped: int = 0               # faces / photos left out
    texts: int = 0                 # .txt files written
    extras: list[str] = field(default_factory=list)   # other files written (portrait.jpg, photos.csv)
    reasons: Counter = field(default_factory=Counter)  # why things were skipped: reason -> count
    problems: list[tuple[str, str]] = field(default_factory=list)  # (path, what happened)
    stopped: bool = False
    total: int = 0
    dest: str = ""
    kind: str = "training"
    videos: int = 0                # how many of ``written`` are videos (family tree)

    def summary(self) -> str:
        if self.kind == "training":
            parts = [f"{self.written:,} image{'' if self.written == 1 else 's'} written"]
        else:
            parts = [f"{transfer.photos_and_videos(self.written, self.videos)} copied"]
        if self.texts:
            parts.append(f"{self.texts:,} .txt file{'' if self.texts == 1 else 's'}")
        parts += self.extras
        if self.skipped:
            why = ", ".join(f"{n:,} {r}" for r, n in self.reasons.most_common())
            parts.append(f"{self.skipped:,} skipped" + (f" ({why})" if why else ""))
        if self.stopped:
            parts.append("stopped early")
        return " · ".join(parts)


# ---- names ---------------------------------------------------------------------------------------------------
_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_DEVICE = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])\s*(?:\..*)?", re.IGNORECASE)


def safe_name(name: str | None, fallback: str = "Person") -> str:
    """A person's name as part of a file or folder name: no characters Windows refuses, no trailing dots or spaces."""
    text = _BAD.sub("", (name or "").strip()).strip(" .")
    text = re.sub(r"\s+", " ", text)
    return text[:80].strip(" .") or fallback


def folder_name(name: str | None, fallback: str = "Person") -> str:
    """``safe_name`` for a folder of its own: "Con" and "Aux" are devices to Windows, so they get a "_"."""
    text = safe_name(name, fallback)
    return f"_{text}" if _DEVICE.fullmatch(text) else text


# ---- crop geometry ---------------------------------------------------------------------------------------------
def shoulders_square(box, width: int, height: int) -> tuple[int, int, int]:
    """(left, top, side) in pixels of the square for "face and shoulders": the face box (x, y, w, h, normalized)
    grown to 2.2 times its longer side and moved down a little so the shoulders fit, then kept inside the image
    (the square is shifted, never cut; on a small image it shrinks to the image's shorter side)."""
    x, y, w, h = box
    face = max(w * width, h * height)
    side = max(1.0, min(face * SHOULDERS_SCALE, width, height))
    cx = (x + w / 2) * width
    cy = (y + h / 2) * height + SHOULDERS_SHIFT * side
    side_px = max(1, min(int(round(side)), width, height))
    left = int(round(min(max(cx - side_px / 2, 0), width - side_px)))
    top = int(round(min(max(cy - side_px / 2, 0), height - side_px)))
    return left, top, side_px


def fit_long_side(size: tuple[int, int], long_side: int) -> tuple[int, int]:
    """``size`` scaled so its longer side is ``long_side`` (0 = unchanged); never larger than it is."""
    w, h = size
    if long_side <= 0 or max(w, h) <= long_side:
        return w, h
    k = long_side / max(w, h)
    return max(1, round(w * k)), max(1, round(h * k))


def render(path: str, boxes: list, crop: str, size: int, db_size: tuple[int, int] | None = None):
    """Load the photo at the size the output needs, and give back ``(full_size, [images])``: one image per box
    (``crop`` "face": face and shoulders; "photo": the whole photo for each). Oriented by EXIF, RGB, sRGB, never
    scaled up. ``size`` is the longer side in pixels (0 = original)."""
    max_side = FULL
    if size > 0 and db_size and db_size[0] > 0 and db_size[1] > 0:
        W, H = db_size
        if crop == "photo":
            need = size
        else:
            need = 1
            for box in boxes:
                side = shoulders_square(box, W, H)[2]
                need = max(need, math.ceil(max(W, H) * min(1.0, size / side)))
        max_side = max(need + 2, 64)
    li = imaging.load(path, max_side, srgb=True)  # the embedded profile is applied on the photo's own mode
    img = li.image
    out = []
    for box in boxes:
        if crop == "photo":
            part = img
            target = fit_long_side(img.size, size)
        else:
            left, top, side = shoulders_square(box, *img.size)
            part = img.crop((left, top, left + side, top + side))
            target = (side, side)
            if size > 0:
                target = fit_long_side(target, size)
        if part.size != target:
            part = part.resize(target, Image.Resampling.LANCZOS)
        out.append(part)  # RGB already, as imaging.load gives it: a convert() would copy it once more
    return li.full_size, out


def _save_jpeg(im: Image.Image, dest: str) -> None:
    """Quality 95, sRGB, no metadata (nothing is passed on from the photo)."""
    im.info.clear()  # Pillow writes a JPEG comment it finds here into the new file (the picture is this export's own)
    im.save(dest, "JPEG", quality=JPEG_QUALITY, optimize=True)


# ---- writing without overwriting -------------------------------------------------------------------------------
def _claim_new(dest_dir: str, name: str, write: Callable[[str], None], taken: set[str]) -> str:
    """Write a file with ``write(tmp_path)`` under a temporary name, then give it ``name`` (or the first free
    "name (2)"); returns the final path. Nothing is left behind on failure."""
    tmp = transfer._new_temp(dest_dir, name)
    try:
        write(tmp)
        return transfer._take_name(tmp, dest_dir, name, taken)
    except BaseException:
        transfer._remove_quietly(tmp)  # this call's own temporary file
        raise


def _prepare(db: Database, dest_dir: str, res: ExportResult) -> set[str] | None:
    """Make the folder; the lower-case names in it, or None (and a problem noted) if it can't be used. A folder
    inside the library is refused: the scan would add the exported copies to the library as new photos."""
    if transfer.inside_library(db, dest_dir):
        res.problems.append((dest_dir, "that folder is part of your library: choose a folder outside it"))
        return None
    try:
        os.makedirs(dest_dir, exist_ok=True)
        return {n.lower() for n in os.listdir(dest_dir)}
    except OSError as e:
        res.problems.append((dest_dir, f"the folder can't be used ({transfer._why(e)})"))
        return None


class _LibraryGuard:
    """Looks again, before each file, whether the destination became part of the library (a folder added while
    the export runs: the scan would take the exported files in as new photos). Each folder is resolved once."""

    def __init__(self, db: Database, dest: str):
        self.db = db
        self.dest = transfer._norm(dest)
        self._norms: dict[str, str] = {}

    def inside(self) -> bool:
        for (path,) in self.db.q("SELECT path FROM folders"):
            norm = self._norms.get(path)
            if norm is None:
                norm = self._norms[path] = transfer._norm(path)
            if self.dest == norm or self.dest.startswith(norm.rstrip("\\/") + os.sep):
                return True
        return False


ADDED = "that folder was added to your library while the export ran: stopped, so it isn't scanned in as photos"


def _stop_added(res: ExportResult, left: int) -> None:
    res.stopped = True
    res.skipped += left
    res.reasons["stopped: folder added to the library"] += left
    res.problems.append((res.dest, ADDED))


# ---- training set ----------------------------------------------------------------------------------------------
# Photos only: a face in a video is one small, often soft frame of it.
_FACES_SQL = ("SELECT f.id, f.photo_id, f.x, f.y, f.w, f.h, p.path, p.width, p.height, p.faces_done, p.size, "
              "p.mtime, p.error FROM faces f JOIN photos p ON p.id=f.photo_id WHERE f.person_id=? AND f.ignored=0 "
              "AND p.kind=0")


def training_faces(db: Database, person_id: int, only_alone: bool = False, only_confirmed: bool = False):
    """The faces a training set would use, oldest photo first: the person's faces that are not ignored, with the
    options' filters ("alone": no other face, assigned or not, in the photo; "confirmed": assigned by the user)."""
    sql, params = _FACES_SQL, [person_id]
    if only_confirmed:
        sql += " AND f.assigned_by='user'"
    if only_alone:
        sql += (" AND NOT EXISTS(SELECT 1 FROM faces o WHERE o.photo_id=f.photo_id AND o.ignored=0 "
                "AND o.id<>f.id AND o.person_id IS NOT ?)")
        params.append(person_id)
    return db.q(sql + " ORDER BY p.taken_at, p.id, f.x, f.id", params)


def count_training_faces(db: Database, person_id: int, only_alone: bool = False, only_confirmed: bool = False,
                         crop: str = "face") -> int:
    """About how many images the export will write: one COUNT query with the same filters as the export (not
    ignored, photos read from the file as it is now without an error, the face at least MIN_FACE_PX on the
    original; for the whole photo, one per photo that has such a face, as the export uses the biggest of them).
    A missing file, or one changed since the scan, is only found when the export runs."""
    sql, params = _FACES_SQL, [person_id]
    sql = ("SELECT COUNT(DISTINCT f.photo_id) " if crop == "photo" else "SELECT COUNT(*) ") + sql[sql.index(" FROM"):]
    sql += " AND p.faces_done=1 AND p.error IS NULL"
    if only_confirmed:
        sql += " AND f.assigned_by='user'"
    if only_alone:
        sql += (" AND NOT EXISTS(SELECT 1 FROM faces o WHERE o.photo_id=f.photo_id AND o.ignored=0 "
                "AND o.id<>f.id AND o.person_id IS NOT ?)")
        params.append(person_id)
    # the size is known from the library: a face under the limit on the original is left out
    sql += " AND (p.width<=0 OR p.height<=0 OR p.width IS NULL OR p.height IS NULL OR MAX(f.w*p.width, f.h*p.height)>=?)"
    params.append(MIN_FACE_PX)
    return int(db.one(sql, params)[0])


def _numbered_taken(taken: set[str], prefix: str) -> int:
    """The highest number already used by ``<prefix>_<number>.jpg/.txt`` in the folder."""
    pat = re.compile(re.escape(prefix.lower()) + r"_(\d+)\.(?:jpg|txt)$")
    top = 0
    for name in taken:
        m = pat.match(name)
        if m:
            top = max(top, int(m.group(1)))
    return top


def export_training_set(db: Database, person_id: int, dest_dir: str, opts: TrainingOptions,
                        progress: Progress | None = None,
                        should_stop: Callable[[], bool] | None = None) -> ExportResult:
    """Write one JPEG per face of the person: ``<person>_0001.jpg``, ... (with a same-named ``.txt`` when asked).
    Numbering continues after the files already in the folder; existing files are never touched."""
    res = ExportResult(dest=os.path.abspath(dest_dir), kind="training")
    should_stop = should_stop or (lambda: False)
    person = db.person(person_id)
    prefix = safe_name(person.name if person else None)
    faces = training_faces(db, person_id, opts.only_alone, opts.only_confirmed)
    res.total = len(faces)
    taken = _prepare(db, res.dest, res)
    if taken is None:
        res.skipped = len(faces)
        res.reasons["folder can't be used"] += len(faces)
        return res
    videos = db.one("SELECT COUNT(DISTINCT f.photo_id) FROM faces f JOIN photos p ON p.id=f.photo_id "
                    "WHERE f.person_id=? AND f.ignored=0 AND p.kind=1", (person_id,))[0]
    if videos:  # said, not listed one by one: there is nothing wrong with them
        res.skipped += videos
        res.reasons["video" if videos == 1 else "videos"] += videos
    number = _numbered_taken(taken, prefix)
    trigger = (opts.trigger or "").strip()
    guard = _LibraryGuard(db, res.dest)

    by_photo: dict[int, list] = {}
    for f in faces:
        by_photo.setdefault(f["photo_id"], []).append(f)
    done = 0
    for group, read in _reading(list(by_photo.values()), opts):
        if should_stop():
            res.stopped = True
            res.skipped += len(faces) - done
            break
        if guard.inside():
            _stop_added(res, len(faces) - done)
            break
        path = group[0]["path"]
        if progress is not None:
            progress(done, len(faces), f"Exporting training images… {done + 1:,} of {len(faces):,}")
        done += len(group)
        stale, usable, full, images, error = read()
        if stale is not None:  # its faces may not belong to the file on disk
            _skip(res, path, stale[1], stale[0], len(group))
            continue
        if len(usable) < (1 if opts.crop == "photo" else len(group)):
            _skip(res, path, f"the face is under {MIN_FACE_PX} px", "too small",
                  1 if opts.crop == "photo" else len(group) - len(usable), problem=False)
        if not usable:
            continue
        if error is not None:  # this photo is left out, the rest carry on
            _skip(res, path, f"it can't be read ({transfer._why(error)})", "unreadable", len(usable))
            continue
        tags = None
        for f, img in zip(usable, images):
            if _face_px(f, *full) < MIN_FACE_PX:
                _skip(res, path, f"the face is under {MIN_FACE_PX} px", "too small", 1, problem=False)
                continue
            if opts.write_txt and tags is None:
                tags = _current_tags(db, group[0]["photo_id"])
            try:
                number = _write_one(res, taken, prefix, number, img, trigger, tags if opts.write_txt else None,
                                    opts.write_txt)
            except OSError as e:
                _skip(res, path, f"it can't be written ({transfer._why(e)})", "not written", 1)
        images = img = None  # at full size they are big: not kept while the next photo is read
    if progress is not None and not res.stopped:
        progress(len(faces), len(faces), f"Exporting training images… {len(faces):,} of {len(faces):,}")
    return res


def _read_photo(group: list, opts: TrainingOptions) -> tuple:
    """What a training set needs of one photo: (why it can't be used, the faces it uses, its full size, their images,
    what went wrong while reading). Runs on a thread of _reading, so it asks nothing of the library."""
    db_size = (group[0]["width"] or 0, group[0]["height"] or 0)
    stale = checks.row_reason(group[0])
    if stale is not None:
        return stale, [], None, [], None
    # A face too small on the original is not used; with the size known from the library the photo
    # isn't even opened when none is big enough.
    usable = _usable_faces(group, opts.crop, db_size)
    if not usable:
        return None, usable, None, [], None
    try:
        full, images = render(group[0]["path"], [(f["x"], f["y"], f["w"], f["h"]) for f in usable], opts.crop,
                              opts.size, db_size)
    except Exception as e:  # noqa: BLE001 - told in the photo's turn
        return None, usable, None, [], e.with_traceback(None)
    return None, usable, full, images, None


def _reading(groups: list[list], opts: TrainingOptions) -> Iterator[tuple[list, Callable[[], tuple]]]:
    """(a photo's faces, what gives _read_photo of them) for each photo, in order. Reading and shrinking a photo takes
    ten to twenty times as long as writing its picture, so READERS are read at once while the caller writes. Not at the
    original size: those pictures are big, so there only one is in memory at a time."""
    if opts.size <= 0 or len(groups) < 2:
        for group in groups:
            yield group, partial(_read_photo, group, opts)
        return
    pool = ThreadPoolExecutor(min(READERS, os.cpu_count() or 1), thread_name_prefix="export")
    left, ahead, pixels = deque(groups), deque(), 0
    try:
        while left or ahead:
            while left and len(ahead) < 2 * READERS and (not ahead or pixels + _pixels(left[0]) <= AHEAD_PIXELS):
                pixels += _pixels(left[0])
                ahead.append((left[0], pool.submit(_read_photo, left.popleft(), opts)))
            group, job = ahead.popleft()
            yield group, job.result
            pixels -= _pixels(group)
    finally:  # also when the caller stops early
        pool.shutdown(wait=True, cancel_futures=True)


def _pixels(group: list) -> int:
    return (group[0]["width"] or 0) * (group[0]["height"] or 0)


def _face_px(f, width: int, height: int) -> float:
    return max(f["w"] * width, f["h"] * height)


def _usable_faces(group: list, crop: str, db_size: tuple[int, int]) -> list:
    """The faces of one photo the export uses: those at least MIN_FACE_PX on the original (when the library knows
    the photo's size); for the whole photo only the biggest of them, once (the count uses the same rule)."""
    known = db_size[0] > 0 and db_size[1] > 0
    usable = [f for f in group if not known or _face_px(f, *db_size) >= MIN_FACE_PX]
    if crop == "photo" and usable:
        usable = [max(usable, key=(lambda f: _face_px(f, *db_size)) if known else (lambda f: f["w"] * f["h"]))]
    return usable


def _skip(res: ExportResult, path: str, why: str, reason: str, n: int, problem: bool = True) -> None:
    res.skipped += n
    res.reasons[reason] += n
    if problem:
        res.problems.append((path, why))


def _current_tags(db: Database, photo_id: int) -> list[str]:
    """The photo's AI tags if they still describe the file (they are ignored once the file changed)."""
    info = db.ai_photo(photo_id)
    if info["tags"] is None or info["stale"]:
        return []
    return list(info["tags"])


def _write_one(res: ExportResult, taken: set[str], prefix: str, number: int, img: Image.Image, trigger: str,
               tags: list[str] | None, want_txt: bool) -> int:
    """Write one image (and its .txt); returns the number it took. The number is the first one for which neither
    the .jpg nor the .txt exists."""
    text = ", ".join(([trigger] if trigger else []) + (tags or []))
    while True:
        number += 1
        stem = f"{prefix}_{number:04d}"
        if f"{stem}.jpg".lower() in taken or f"{stem}.txt".lower() in taken:
            continue
        dest = res.dest
        try:
            _claim_exact(dest, f"{stem}.jpg", lambda tmp: _save_jpeg(img, tmp), taken)
        except FileExistsError:
            continue
        res.written += 1
        if want_txt:  # one per image, as the tick box says: empty when there is nothing to write
            try:
                _claim_exact(dest, f"{stem}.txt", lambda tmp: _write_text(tmp, text), taken)
                res.texts += 1
            except FileExistsError:  # another program made it since the folder was listed: theirs stays
                res.problems.append((os.path.join(dest, f"{stem}.txt"), "caption not written: name taken"))
            except OSError as e:
                res.problems.append((os.path.join(dest, f"{stem}.txt"), f"the .txt can't be written ({transfer._why(e)})"))
        return number


def _write_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n" if text else "")


def _claim_exact(dest_dir: str, name: str, write: Callable[[str], None], taken: set[str]) -> str:
    """Like ``_claim_new`` but only under exactly ``name``: raises FileExistsError if it is taken."""
    final = os.path.join(dest_dir, name)
    tmp = transfer._new_temp(dest_dir, name)
    try:
        write(tmp)
        transfer._claim(tmp, final)
    except BaseException as e:
        transfer._remove_quietly(tmp)  # this call's own temporary file
        if isinstance(e, FileExistsError):
            taken.add(name.lower())
        raise
    taken.add(name.lower())
    return final


# ---- family tree ---------------------------------------------------------------------------------------------
CSV_HEADER = ["File", "Date taken", "Original path", "Other people", "Albums"]


def _date_part(taken_at, date_user: str | None = None) -> str:
    """For a file name. The user's date comes first, with only what is known of it."""
    if date_user:
        return date_user[:10]
    if not taken_at:
        return "undated"
    try:
        return imaging.local_datetime(taken_at).strftime("%Y-%m-%d")
    except (ValueError, OverflowError, OSError):
        return "undated"


def _date_full(taken_at, date_user: str | None = None) -> str:
    if date_user:
        return date_user.replace("T", " ")
    if not taken_at:
        return ""
    try:
        return imaging.local_datetime(taken_at).strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, OverflowError, OSError):
        return ""


def _portrait_face(db: Database, person):
    """The face for portrait.jpg: the profile photo, else the person's biggest face."""
    if person.cover_face_id is not None:
        r = db.one(_FACES_SQL + " AND f.id=?", (person.id, person.cover_face_id))
        if r is not None:
            return r
    return db.one(_FACES_SQL + " ORDER BY f.w*f.h DESC, f.id LIMIT 1", (person.id,))


@dataclass
class _Snapshot:
    person: object
    photos: list
    others: dict[int, list[str]]
    albums: dict[int, list[str]]
    portrait: object


def _family_snapshot(db: Database, person_id: int) -> _Snapshot | None:
    """Everything the family export needs from the library, read in one transaction at the start: an edit made
    while the files are copied (a rename, a new album) can't mix into this export. None if the person is gone."""
    own_tx = not db.conn.in_transaction
    if own_tx:
        db.x("BEGIN")  # deferred: a consistent read that never blocks the window's writes
    try:
        person = db.person(person_id)
        if person is None:
            return None
        mine = "SELECT photo_id FROM faces WHERE person_id=? AND ignored=0"
        photos = db.q("SELECT p.id, p.path, p.size, p.mtime, p.faces_done, p.error, p.kind, p.date_user FROM photos p "
                      f"WHERE p.id IN ({mine}) ORDER BY p.taken_at, p.id", (person_id,))
        others: dict[int, list[str]] = {}
        for pid, name in db.q("SELECT f.photo_id, pe.name FROM faces f JOIN people pe ON pe.id=f.person_id "
                              f"WHERE f.photo_id IN ({mine}) AND f.ignored=0 AND f.person_id<>? "
                              "AND pe.name IS NOT NULL AND pe.name<>'' ORDER BY f.photo_id, f.x, f.id",
                              (person_id, person_id)):
            others.setdefault(pid, []).append(name)
        albums: dict[int, list[str]] = {}
        for pid, name in db.q("SELECT ap.photo_id, a.name FROM album_photos ap JOIN albums a ON a.id=ap.album_id "
                              f"WHERE ap.photo_id IN ({mine}) ORDER BY ap.photo_id, a.name COLLATE NOCASE",
                              (person_id,)):
            albums.setdefault(pid, []).append(name)
        portrait = _portrait_face(db, person)
    finally:
        if own_tx:
            db.x("COMMIT")
    return _Snapshot(person, photos, others, albums, portrait)


def export_family_tree(db: Database, person_id: int, dest_dir: str, progress: Progress | None = None,
                       should_stop: Callable[[], bool] | None = None) -> ExportResult:
    """Copy the person's photos and videos (the originals stay where they are) to ``dest_dir`` as
    ``<Person>_<YYYY-MM-DD>_<original name>``, plus ``portrait.jpg`` (their profile-photo face, face and shoulders,
    up to 1024 px) and ``photos.csv`` (UTF-8 with a BOM, for Excel): file, date taken, original path, the other
    named people in the photo, albums. The date is the one the user gave, with only what is known of it ("1987",
    "1987-06"), else the one in the photo's EXIF (read from the file now); a photo without one is "undated"."""
    res = ExportResult(dest=os.path.abspath(dest_dir), kind="family")
    should_stop = should_stop or (lambda: False)
    snap = _family_snapshot(db, person_id)
    if snap is None:
        res.problems.append((f"person {person_id}", "they are no longer in your library"))
        return res
    who = safe_name(snap.person.name)
    photos = snap.photos
    res.total = len(photos)
    taken = _prepare(db, res.dest, res)
    if taken is None:
        res.skipped = len(photos)
        res.reasons["folder can't be used"] += len(photos)
        return res
    guard = _LibraryGuard(db, res.dest)
    added = False
    what = "photos and videos" if any(ph["kind"] for ph in photos) else "photos"
    rows: list[list[str]] = []
    for n, ph in enumerate(photos):
        if should_stop():
            res.stopped = True
            res.skipped += len(photos) - n
            break
        if guard.inside():
            _stop_added(res, len(photos) - n)
            added = True
            break
        if progress is not None:
            progress(n, len(photos), f"Copying {what}… {n + 1:,} of {len(photos):,}")
        src = ph["path"]
        stale = checks.row_reason(ph)
        if stale is not None:
            _skip(res, src, stale[1], stale[0], 1)
            continue
        taken_at = (video if ph["kind"] else imaging).read_taken_at(src)
        stem, ext = os.path.splitext(os.path.basename(src))
        when = _date_part(taken_at, ph["date_user"])
        name = transfer._fit_name(f"{who}_{when}_{stem}", ext)  # a long name still fits
        try:
            final = transfer._copy_in(src, res.dest, name, taken, should_stop=should_stop if ph["kind"] else None)
        except transfer.Stopped:
            res.stopped = True
            res.skipped += len(photos) - n
            break
        except OSError as e:
            _skip(res, src, f"it can't be copied ({transfer._why(e)})", "not copied", 1)
            continue
        res.written += 1
        res.videos += ph["kind"]
        rows.append([os.path.basename(final), _date_full(taken_at, ph["date_user"]), src,
                     "; ".join(dict.fromkeys(snap.others.get(ph["id"], []))),
                     "; ".join(snap.albums.get(ph["id"], []))])
    if not res.stopped and should_stop():  # cancelled while the last photo was copied
        res.stopped = True
    if progress is not None and not res.stopped:
        progress(len(photos), len(photos), f"Copying {what}… {len(photos):,} of {len(photos):,}")
    if not added and guard.inside():
        _stop_added(res, 0)
        added = True
    if not res.stopped:  # a cancel makes no portrait; the CSV still lists the photos that were copied
        _write_portrait(snap.portrait, res, taken)
        if snap.portrait is None and res.videos:
            res.problems.append((os.path.join(res.dest, "portrait.jpg"),
                                 "not made: it needs a photo, and this person is only in videos"))
    if not added:  # nothing more goes into a folder that is in the library now
        _write_csv(res, rows, taken)
    return res


def _write_portrait(face, res: ExportResult, taken: set[str]) -> None:
    if face is None:
        return
    path = face["path"]
    stale = checks.row_reason(face)
    if stale is not None:
        res.problems.append((path, f"portrait.jpg: {stale[1]}"))
        return
    try:
        _, images = render(path, [(face["x"], face["y"], face["w"], face["h"])], "face", PORTRAIT_SIDE,
                           (face["width"] or 0, face["height"] or 0))
        final = _claim_new(res.dest, "portrait.jpg", lambda tmp: _save_jpeg(images[0], tmp), taken)
        res.extras.append(os.path.basename(final))
    except Exception as e:  # noqa: BLE001
        res.problems.append((path, f"portrait.jpg can't be made ({transfer._why(e)})"))


def _cell(text: str) -> str:
    """A CSV cell that a spreadsheet will not run as a formula: one that starts with = + - @ (or a tab / CR) gets a
    ' in front."""
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def _write_csv(res: ExportResult, rows: list[list[str]], taken: set[str]) -> None:
    def write(tmp: str) -> None:
        # errors="replace": a lone surrogate in a file name (they exist on Windows) must not end the job
        with open(tmp, "w", encoding="utf-8-sig", errors="replace", newline="") as f:
            w = csv.writer(f)
            w.writerow(CSV_HEADER)
            w.writerows([[_cell(c) for c in row] for row in rows])

    try:
        final = _claim_new(res.dest, "photos.csv", write, taken)
        res.extras.append(os.path.basename(final))
    except Exception as e:  # noqa: BLE001 - the copies are made: the summary must still be shown
        res.problems.append((os.path.join(res.dest, "photos.csv"), f"photos.csv can't be written ({transfer._why(e)})"))
