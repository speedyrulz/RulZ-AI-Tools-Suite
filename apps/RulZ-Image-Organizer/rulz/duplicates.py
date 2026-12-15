"""Duplicate photos: finding them, and sending the ones the user ticked to the Recycle Bin (no Qt here).

Finding only reads. *Identical* photos are files with the same size and fingerprint; *look-alike* photos have nearly the
same hashes (``imaging.look_hashes``) and shape: resized, recompressed or slightly brighter copies. Photos are gone
through best first, and each one not in a group yet takes every later photo that matches it. So a photo is in at most
one group, and every member matches the group's first photo, the one suggested to keep, directly: a row of photos that
change little by little is never strung together into one group.

Removing goes one file at a time through ``recycle.recycle``. Right before each one everything is checked again (the
library and the files can have changed since the user looked), identical files byte for byte, and what the user did with
the photo moves to the one that is kept, in the same transaction that takes the photo out of the library.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import checks, recycle
from .db import Database
from .scanner import _box, _iou

Progress = Callable[[int, int, str], None]

IDENTICAL = "identical"
ALIKE = "alike"

# How many of the 64 bits may differ. Measured on 25 sample pictures and 60 drawn scenes: of 581 copies (half, quarter
# and 30% size, JPEG quality 30 and 50, brightness and contrast 8% up or down) 577 are found. Two photos of one scene
# match while their subject moved up to about 5% of the width, never from 10%; different pictures differ by 18 bits or
# more, pages of text by 12 or more.
PHASH_BITS = 4
DHASH_BITS = 5
SHAPE = 0.03            # how much width / height may differ
MAX_DISMISS = 1000      # photos in one "not duplicates" answer: every pair of them is stored
SAME_FACE = 0.9         # overlap of two face boxes in identical pictures

TOO_MANY = f"This group has more than {MAX_DISMISS:,} photos: too many to mark as not duplicates."


class Cancelled(Exception):
    pass


# ---- finding ----------------------------------------------------------------------------------------------------
@dataclass
class Member:
    id: int
    path: str
    size: int
    width: int
    height: int
    problem: str | None = None   # why it can't go to the Recycle Bin


@dataclass
class Group:
    kind: str                    # IDENTICAL or ALIKE
    members: list[Member]        # best first: the first one is the photo to keep


@dataclass
class Found:
    identical: list[Group] = field(default_factory=list)
    alike: list[Group] = field(default_factory=list)
    pending: int = 0             # photos whose details aren't read yet: look-alikes among them can't be found
    off: str | None = None       # why no photo can be removed on this PC at all


def size_text(n: float) -> str:
    """"3.2 MB"."""
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            break
        n /= 1024
    return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"


def pending_details(db: Database) -> int:
    """How many photos still wait for a scan to read what they look like."""
    return db.one("SELECT COUNT(*) FROM photos WHERE faces_done=0 OR (meta_done=0 AND error IS NULL)")[0]


def find(db: Database, should_stop: Callable[[], bool] | None = None, bins: recycle.Bins | None = None) -> Found:
    """Every group of identical and of look-alike photos, biggest saving first. Reads the library and looks at the files
    of photos that are in a group; changes nothing. Raises Cancelled when ``should_stop`` says so."""
    return _Finder(db, should_stop or (lambda: False), bins if bins is not None else recycle.Bins()).run()


class _Finder:
    def __init__(self, db: Database, should_stop, bins: recycle.Bins):
        self.db, self.should_stop, self.bins = db, should_stop, bins
        self.rows: list = []                           # best first
        self.dismissed: dict[int, set[int]] = {}
        self.away: set[int] = set()                    # library folders that can't be reached
        self.usable: dict[int, tuple | bool] = {}      # photo id -> its file's identity, or False

    def check_stop(self) -> None:
        if self.should_stop():
            raise Cancelled

    def run(self) -> Found:
        db = self.db
        self.away = {f["id"] for f in db.folders() if not os.path.isdir(f["path"])}
        for a, b in db.q("SELECT a, b FROM dup_dismissed"):
            self.dismissed.setdefault(a, set()).add(b)
            self.dismissed.setdefault(b, set()).add(a)
        rows = db.q("""
            SELECT p.id, p.folder_id, p.path, p.size, p.mtime, p.fp, p.width, p.height, p.taken_at, p.faces_done,
                   p.error, p.phash, p.dhash, p.meta_done, p.favorite + COALESCE(f.n, 0) + COALESCE(a.n, 0) AS work
            FROM photos p
            LEFT JOIN (SELECT photo_id, COUNT(*) AS n FROM faces WHERE assigned_by='user' OR manual=1
                       GROUP BY photo_id) f ON f.photo_id=p.id
            LEFT JOIN (SELECT photo_id, COUNT(*) AS n FROM album_photos GROUP BY photo_id) a ON a.photo_id=p.id
            WHERE p.faces_done=1 AND p.error IS NULL AND p.size > 0 AND p.width > 0 AND p.height > 0""")
        self.check_stop()
        self.rows = sorted((r for r in rows if r["folder_id"] not in self.away), key=_rank)
        found = Found(self.identical(), self.alike(), pending_details(db), recycle.available())
        for groups in (found.identical, found.alike):
            groups.sort(key=lambda g: (-sum(m.size for m in g.members[1:]), g.members[0].id))
        return found

    def identical(self) -> list[Group]:
        classes: dict[tuple, list] = {}
        for r in self.rows:
            if r["fp"]:
                classes.setdefault((r["size"], r["fp"]), []).append(r)
        out = []
        for rows in classes.values():
            while len(rows) > 1:
                self.check_stop()
                members, rest = [], []
                for r in rows:
                    if not self.ok(r):
                        continue
                    if not members or self.may_join(r, members):
                        members.append(r)
                    else:
                        rest.append(r)  # "not duplicates" of one of them: maybe of each other
                if len(members) > 1:
                    out.append(self.group(IDENTICAL, members))
                rows = rest
        return out

    def alike(self) -> list[Group]:
        rows = [r for r in self.rows if r["meta_done"] and r["phash"] is not None and r["dhash"] is not None]
        n = len(rows)
        if n < 2:
            return []
        phash = np.array([r["phash"] for r in rows], dtype=np.int64).view(np.uint64)
        dhash = np.array([r["dhash"] for r in rows], dtype=np.int64).view(np.uint64)
        shape = np.log(np.array([r["width"] / r["height"] for r in rows], dtype=np.float64))
        free = np.ones(n, dtype=bool)
        differs = np.empty((_ROWS, _COLS), dtype=np.uint64)  # one block, used again and again
        out = []
        for top in range(0, n, _ROWS):
            block = slice(top, min(n, top + _ROWS))
            near = np.zeros((block.stop - top, n - top), dtype=bool)
            for left in range(top, n, _COLS):
                self.check_stop()
                cols = slice(left, min(n, left + _COLS))
                part = differs[:block.stop - top, :cols.stop - left]
                np.bitwise_xor(phash[block, None], phash[None, cols], out=part)
                np.less_equal(_bits(part), PHASH_BITS, out=near[:, left - top:cols.stop - top])
            for i in range(top, block.stop):
                if not free[i]:
                    continue
                js = np.flatnonzero(near[i - top]) + top
                js = js[(js > i) & free[js]]
                js = js[_bits(dhash[js] ^ dhash[i]) <= DHASH_BITS]
                js = js[np.abs(shape[js] - shape[i]) <= np.log1p(SHAPE)]
                if not len(js):
                    continue
                self.check_stop()
                if not self.ok(rows[i]):
                    free[i] = False
                    continue
                members, taken = [rows[i]], [i]
                for j in js.tolist():
                    if not self.ok(rows[j]):
                        free[j] = False
                    elif self.may_join(rows[j], members):
                        members.append(rows[j])
                        taken.append(j)
                # Only copies of one file: those are in the identical groups.
                if len({(m["size"], m["fp"]) for m in members}) > 1:
                    out.append(self.group(ALIKE, members))
                    free[taken] = False
        return out

    def ok(self, row) -> bool:
        """Is the file there and still the one the library knows?"""
        known = self.usable.get(row["id"])
        if known is None:
            known = False
            if checks.row_reason(row) is None:
                try:
                    st = os.stat(row["path"])
                    known = (st.st_dev, st.st_ino)
                except OSError:
                    pass
            self.usable[row["id"]] = known
        return known is not False

    def may_join(self, row, members: list) -> bool:
        no = self.dismissed.get(row["id"])
        if no and any(m["id"] in no for m in members):
            return False
        me = self.usable[row["id"]]
        return not me[1] or all(self.usable[m["id"]] != me for m in members)  # one file seen under two names

    def group(self, kind: str, rows: list) -> Group:
        return Group(kind, [Member(r["id"], r["path"], r["size"], r["width"], r["height"],
                                   self.bins.problem(r["path"])) for r in rows])


def _rank(r) -> tuple:
    """Sorts the photo that is best to keep first: most pixels, most of the user's work, a real date, the bigger file,
    then the oldest file, the shortest path and the id."""
    dated = r["taken_at"] is not None and r["taken_at"] != r["mtime"]
    return (-r["width"] * r["height"], -r["work"], not dated, -r["size"], r["mtime"] or 0, len(r["path"]), r["id"])


_ROWS, _COLS = 256, 4096  # photos compared at a time: a block of 8 MB

_COUNTS = np.unpackbits(np.arange(1 << 16, dtype=np.uint16).view(np.uint8).reshape(-1, 2), axis=1).sum(
    1, dtype=np.uint8)


def _bits_by_table(a: np.ndarray) -> np.ndarray:
    return _COUNTS[np.ascontiguousarray(a).view(np.uint16).reshape(*a.shape, 4)].sum(-1, dtype=np.uint8)


_bits = getattr(np, "bitwise_count", _bits_by_table)  # how many bits are set; numpy 1.x has no function for it


def dismiss(db: Database, photo_ids: list[int]) -> None:
    """"Not duplicates": none of these photos is ever shown together with another one of them again."""
    ids = sorted(set(photo_ids))
    if len(ids) > MAX_DISMISS:
        raise ValueError(TOO_MANY)
    with db.transaction():
        here = set()
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            here |= {r[0] for r in db.q(f"SELECT id FROM photos WHERE id IN ({','.join('?' * len(part))})", part)}
        ids = [i for i in ids if i in here]
        db.conn.executemany("INSERT OR IGNORE INTO dup_dismissed(a, b) VALUES(?,?)",
                            ((a, b) for n, a in enumerate(ids) for b in ids[n + 1:]))


# ---- removing ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Request:
    """One photo to remove. The paths are the ones the user saw: an id that now names another file is left alone."""
    photo_id: int
    path: str
    keeper_id: int
    keeper_path: str
    kind: str


@dataclass
class RemoveResult:
    removed: int = 0
    skipped: int = 0
    freed: int = 0                                                 # bytes
    problems: list[tuple[str, str]] = field(default_factory=list)  # (path, what happened)
    deleted_photos: list[int] = field(default_factory=list)        # ids for ``rewritten``
    deleted_faces: list[int] = field(default_factory=list)
    stopped: bool = False
    total: int = 0

    def summary(self) -> str:
        parts = [f"{self.removed:,} photo{'s' if self.removed != 1 else ''} moved to the Recycle Bin"
                 if self.removed else "No photos removed"]
        if self.skipped:
            parts.append(f"{self.skipped:,} skipped")
        if self.stopped:
            parts.append("stopped early")
        return " · ".join(parts)


def _batch_problem(requests: list[Request]) -> str | None:
    """Why the whole batch is refused, or None: a photo that is to be kept and removed, or removed twice."""
    removed = [r.photo_id for r in requests]
    if len(set(removed)) != len(removed):
        return "a photo is in the list twice"
    if set(removed) & {r.keeper_id for r in requests}:
        return "a photo is to be kept and removed at the same time"
    if any(r.kind not in (IDENTICAL, ALIKE) for r in requests):
        return "unknown kind of duplicate"
    return None


def remove_duplicates(db: Database, requests: list[Request], progress: Progress | None = None,
                      should_stop: Callable[[], bool] | None = None, bins: recycle.Bins | None = None) -> RemoveResult:
    """Send each photo to the Recycle Bin and move the user's work on it to its keeper. A photo that can't be removed
    safely is skipped and listed; the job ends early when ``recycle`` says so. ``bins``: a new one unless a test gives
    one (the room in each Recycle Bin is read again for each job)."""
    should_stop = should_stop or (lambda: False)
    res = RemoveResult(total=len(requests))
    why = recycle.available() or _batch_problem(requests)
    if why:
        res.skipped = len(requests)
        res.problems.append(("", f"Nothing was removed: {why}"))
        return res
    recycle.recover_guards(db)
    bins = bins if bins is not None else recycle.Bins()
    twins = _twins(db, requests)
    for n, req in enumerate(requests):
        if should_stop():
            res.stopped = True
            res.skipped += len(requests) - n
            break
        if progress is not None:
            progress(n, len(requests), f"Removing duplicates… {n + 1:,} of {len(requests):,}")
        deleted: list[tuple[list[int], list[int]]] = []
        try:
            got = _remove_one(db, req, bins, twins, should_stop, deleted)
        except Exception as e:  # noqa: BLE001 - the library or a drive failed: not a moment to go on deleting
            got = recycle.Recycled(recycle.STOPPED, f"it could not be removed ({recycle.transfer._why(e)})")
        if got.status == recycle.DONE:
            res.removed += 1
            res.freed += got.size
            for photos, faces in deleted:
                res.deleted_photos += photos
                res.deleted_faces += faces
            continue
        if got.reason:
            res.problems.append((req.path, got.reason))
        if got.status == recycle.STOPPED:
            res.stopped = True
            res.skipped += len(requests) - n
            break
        res.skipped += 1
    if progress is not None and not res.stopped:
        progress(len(requests), len(requests), f"Removing duplicates… {len(requests):,} of {len(requests):,}")
    if res.removed:
        db.cleanup_people()
    return res


def _twins(db: Database, requests: list[Request]) -> dict[int, list[tuple[int, str]]]:
    """For each photo to remove: the other library photos with its size and fingerprint. One of them can be the very
    same file, seen through a linked folder, and would go with it."""
    wanted = {r.photo_id for r in requests}
    classes: dict[tuple, list[tuple[int, str]]] = {}
    key_of: dict[int, tuple] = {}
    for r in db.q("SELECT id, path, size, fp FROM photos"):
        key = (r["size"], r["fp"])
        classes.setdefault(key, []).append((r["id"], r["path"]))
        if r["id"] in wanted:
            key_of[r["id"]] = key
    return {i: [t for t in classes[key] if t[0] != i] for i, key in key_of.items()}


def _skip(reason: str) -> recycle.Recycled:
    return recycle.Recycled(recycle.SKIPPED, reason)


def _remove_one(db: Database, req: Request, bins, twins, should_stop, deleted: list) -> recycle.Recycled:
    sql = "SELECT id, path, size, mtime, faces_done, error FROM photos WHERE id=?"
    row, keep = db.one(sql, (req.photo_id,)), db.one(sql, (req.keeper_id,))
    if row is None or row["path"] != req.path:
        return _skip("it changed in your library since you looked")
    if keep is None or keep["path"] != req.keeper_path:
        return _skip("the photo to keep changed in your library since you looked")
    why = checks.row_reason(row)
    if why is not None:
        return _skip(why[1])
    why = checks.row_reason(keep)
    if why is not None:
        return _skip(f"the photo to keep ({os.path.basename(keep['path'])}) can't be relied on: {why[1]}")
    for _, other in twins.get(row["id"], ()):
        if recycle._same(row["path"], other):
            return _skip("it is the same file as another photo in your library, seen through a linked folder")
    if recycle._same(row["path"], keep["path"]):
        return _skip("it is the same file as the photo to keep")
    try:
        # Open until the photo is in the bin: Windows doesn't let anyone delete or rename an open file.
        with open(keep["path"], "rb") as kept:
            state = os.fstat(kept.fileno())
            if state.st_size != keep["size"]:
                return _skip("the photo to keep just changed")
            if req.kind == IDENTICAL:
                same = _same_bytes(row["path"], kept, should_stop)
                if same is None:
                    return recycle.Recycled(recycle.STOPPED)
                if not same:
                    return _skip("it isn't exactly the same as the photo to keep, so it stays")

            def on_recycled():
                now = os.stat(keep["path"])
                if (now.st_size, now.st_mtime_ns) != (state.st_size, state.st_mtime_ns) or \
                        not os.path.samestat(now, state):
                    raise RuntimeError("the photo to keep just changed")
                for photo_id, path in ((keep["id"], keep["path"]), (row["id"], row["path"])):
                    if db.one("SELECT 1 FROM photos WHERE id=? AND path=?", (photo_id, path)) is None:
                        raise RuntimeError("your library just changed")
                move_work(db, row["id"], keep["id"], req.kind)
                deleted.append(db.delete_photos([row["id"]]))

            return recycle.recycle(db, row["path"], on_recycled, row["id"], keep["id"], bins)
    except OSError as e:
        return _skip(f"the photo to keep can't be read ({recycle.transfer._why(e)})")


def _same_bytes(path: str, kept, should_stop) -> bool | None:
    """Is the file exactly what the open file ``kept`` holds? False too when it changes meanwhile; None: cancelled."""
    try:
        with open(path, "rb") as f:
            before = os.fstat(f.fileno())
            while True:
                if should_stop():
                    return None
                a, b = f.read(1 << 20), kept.read(1 << 20)
                if a != b:
                    return False
                if not a:
                    break
            after = os.stat(path)
            return (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    except OSError:
        return False


# ---- the user's work ---------------------------------------------------------------------------------------------
def move_work(db: Database, removed: int, keeper: int, kind: str) -> None:
    """Give the photo ``keeper`` what the user did with ``removed``, whose row is about to go. Runs inside the caller's
    transaction.

    Always: being a favourite, its albums (with the date it was added) and being an album's cover. For identical files
    also the work on faces (``_move_faces``), the AI's tags and answers, and "not duplicates" answers. Faces of photos
    that only look alike stay where they are: the box would not be the same face for certain."""
    db.x("UPDATE photos SET favorite=1 WHERE id=? AND (SELECT favorite FROM photos WHERE id=?)=1", (keeper, removed))
    db.x("INSERT OR IGNORE INTO album_photos(album_id, photo_id, added_at) "
         "SELECT album_id, ?, added_at FROM album_photos WHERE photo_id=?", (keeper, removed))
    db.x("UPDATE albums SET cover_photo_id=? WHERE cover_photo_id=?", (keeper, removed))
    if kind != IDENTICAL:
        return
    _move_faces(db, removed, keeper)
    for table, same in (("ai_tags", ""), ("ai_answers", " AND t.search_id=k.search_id")):
        cols = "tags, model, at" if table == "ai_tags" else "search_id, found, model, at"
        # What was read from an older version of either file doesn't count (its fingerprint differs).
        db.x(f"INSERT OR REPLACE INTO {table}(photo_id, fp, {cols}) "
             f"SELECT kp.id, kp.fp, {', '.join('t.' + c.strip() for c in cols.split(','))} FROM {table} t "
             "JOIN photos rp ON rp.id=t.photo_id JOIN photos kp ON kp.id=? "
             "WHERE t.photo_id=? AND t.fp=rp.fp AND kp.fp=rp.fp AND NOT EXISTS("
             f"SELECT 1 FROM {table} k WHERE k.photo_id=kp.id AND k.fp=kp.fp{same})", (keeper, removed))
    others = {a if b == removed else b for a, b in
              db.q("SELECT a, b FROM dup_dismissed WHERE a=? OR b=?", (removed, removed))} - {keeper}
    db.conn.executemany("INSERT OR IGNORE INTO dup_dismissed(a, b) VALUES(?,?)",
                        [(min(o, keeper), max(o, keeper)) for o in others])


def _move_faces(db: Database, removed: int, keeper: int) -> None:
    """The work on faces, between two identical pictures. What the user decided about a face of the keeper always
    stays; only what RulZ worked out by itself is replaced.

    A face at the same place takes over the person the user gave it, or "not a face", the "not this person" answers and
    being a profile photo. A face without a match moves over as it is when the user drew it, or when they named it and
    the keeper has no face of that person (the name would be lost otherwise)."""
    sql = "SELECT id, x, y, w, h, person_id, assigned_by, ignored, manual FROM faces WHERE photo_id=? ORDER BY id"
    old, new = db.q(sql, (removed,)), db.q(sql, (keeper,))
    match: dict[int, int] = {}
    taken: set[int] = set()
    for v, i, j in sorted(((_iou(_box(o), _box(k)), i, j) for i, o in enumerate(old) for j, k in enumerate(new)),
                          key=lambda t: (-t[0], t[1], t[2])):
        if v < SAME_FACE:
            break
        if i not in match and j not in taken:
            match[i] = j
            taken.add(j)
    for i, o in enumerate(old):
        named = o["person_id"] if o["assigned_by"] == "user" and not o["ignored"] else None
        if i not in match:
            if o["manual"] or (named is not None and db.one(
                    "SELECT 1 FROM faces WHERE photo_id=? AND person_id=? AND ignored=0", (keeper, named)) is None):
                db.x("UPDATE faces SET photo_id=? WHERE id=?", (keeper, o["id"]))
            continue
        k = new[match[i]]
        if k["assigned_by"] != "user" and not k["ignored"]:
            if o["ignored"]:
                db.x("UPDATE faces SET ignored=1, person_id=NULL, assigned_by='user' WHERE id=?", (k["id"],))
            elif named is not None:
                db.x("UPDATE faces SET person_id=?, assigned_by='user' WHERE id=?", (named, k["id"]))
                db.x("DELETE FROM rejections WHERE face_id=? AND person_id=?", (k["id"], named))
        db.x("INSERT OR IGNORE INTO rejections(face_id, person_id) SELECT k.id, r.person_id FROM rejections r "
             "JOIN faces k ON k.id=? WHERE r.face_id=? AND r.person_id IS NOT k.person_id", (k["id"], o["id"]))
        db.x("UPDATE people SET cover_face_id=? WHERE cover_face_id=? AND id=(SELECT person_id FROM faces WHERE id=? "
             "AND ignored=0)", (k["id"], o["id"], k["id"]))
