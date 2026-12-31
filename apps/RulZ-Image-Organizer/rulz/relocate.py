"""Tell the library that a folder is somewhere else now: another drive letter, a new drive, a new name (no Qt here).

Without this a moved folder is a new one to RulZ, and the names, albums and favourites of its photos stay behind on rows
whose files are gone. No photo is touched, only what the library says about it (and a removal that a stopped RulZ left
half done is finished, as every scan does: recycle.recover_guards):

* ``check`` looks at the new place and compares it with the library: the same photos at the same places below it, with
  the same size, and for a sample of them the same content. It only reads. A place that isn't clearly the same folder
  is refused (``Check.problem``): rows on the wrong photos would be worse than rows without a photo.
* ``relocate`` looks again and then changes every path the library holds, in one transaction: a stop at any moment
  leaves the whole old or the whole new state. Photos that weren't found move along with the folder and keep their
  names; the scan guard keeps them until the user has decided (scanner.keep_missing). When another file has the name
  of one, its row doesn't go on that file (scanner.parked); the next scan sees whether it is an edited copy.

The undo history stays as it is. Its steps are logged by row id and, for faces, by the photo's fingerprint: it holds no
path, and this changes neither. An edit made before the move can be undone after it.

Both read many files: they run on the job thread, where no scan or transfer runs at the same time.
"""
from __future__ import annotations

import filecmp
import os
import sqlite3
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

from . import imaging, recycle, scanner, xmp
from .db import Database
from .scanner import Cancelled, Progress, Rewritten

SAMPLE = 200  # photos whose content is compared, spread over the whole folder
SAME = 0.95   # how much of the sample has to be the same photo: below that it is another folder with the same names


class RelocateError(Exception):
    """The folder wasn't moved in the library, which is as it was; the text says why, for the user."""


@dataclass
class Check:
    folder_id: int
    old: str
    new: str
    total: int = 0                 # photos and videos the library has in the folder
    found: int = 0                 # ... that are at the new place, with the same size (and content, as far as compared)
    missing: list[str] = field(default_factory=list)  # the others, as paths below the folder
    problem: str | None = None     # why it can't be this folder, for the user; None: relocate may run


@dataclass
class _Plan:
    """What ``relocate`` writes, and what it was worked out from."""
    folders: dict[int, str]                          # folder id -> path
    rows: dict[int, tuple] = field(default_factory=dict)      # photo id -> (path, size)
    targets: dict[int, str] = field(default_factory=dict)     # photo id -> its path at the new place
    found: set[int] = field(default_factory=set)              # photos that are there
    gone: set[int] = field(default_factory=set)               # the others: no file, or that of another photo
    names: dict[int, str] = field(default_factory=dict)       # photo id -> its path below the folder
    pending: set[int] = field(default_factory=set)            # photos on their way to the Recycle Bin
    kept: set[int] = field(default_factory=set)               # photos that were missing already at the old place
    disk: dict[str, tuple[int, float]] = field(default_factory=dict)  # path below the new folder -> (size, date)
    spelled: dict[str, list[str]] = field(default_factory=dict)       # _key(path) -> how the disk spells it


# ---- paths -----------------------------------------------------------------------------------------------------------
def _clean(path: str) -> str:
    return path.replace(os.altsep, os.sep) if os.altsep else path


def _rel(path: str, root: str) -> str | None:
    """The part of ``path`` below ``root``, spelled as it is; None when it isn't below it."""
    path, root = _clean(path), _clean(root).rstrip(os.sep)
    if path.startswith(root + os.sep):
        return path[len(root) + 1:] or None
    parts, base = path.split(os.sep), root.split(os.sep)
    if len(parts) <= len(base) or any(os.path.normcase(a) != os.path.normcase(b) for a, b in zip(parts, base)):
        return None
    return os.sep.join(parts[len(base):]) or None


def _rel_of(path: str, roots: list[str]) -> str | None:
    """``_rel`` for the first of ``roots`` that ``path`` is below."""
    return next((rel for root in roots if (rel := _rel(path, root)) is not None), None)


def _forms(path: str) -> list[str]:
    """The folder as it is written, and with links, junctions and mapped drives resolved when that is another path."""
    path = os.path.abspath(path)
    try:
        real = os.path.realpath(path)
    except (OSError, ValueError):
        return [path]
    return [path] if os.path.normcase(real) == os.path.normcase(path) else [path, real]


def _same(a: str, b: str) -> bool:
    if {os.path.normcase(p) for p in _forms(a)} & {os.path.normcase(p) for p in _forms(b)}:
        return True
    try:
        return os.path.samefile(a, b)
    except (OSError, ValueError):
        return False


def _inside(path: str, folder: str) -> bool:
    roots = _forms(folder)
    return any(_rel_of(p, roots) is not None for p in _forms(path))


def _key(rel: str) -> str:
    """Two spellings of one name: upper and lower case on Windows, and the two ways to write an accented letter (a
    drive that went through a Mac)."""
    return os.path.normcase(unicodedata.normalize("NFC", rel))


# ---- looking ---------------------------------------------------------------------------------------------------------
def check(db: Database, folder_id: int, new_root: str, progress: Progress | None = None,
          should_stop: Callable[[], bool] | None = None) -> Check:
    """Is the library folder ``folder_id`` at ``new_root`` now? Reads only. ``Cancelled`` when stopped."""
    return _examine(db, folder_id, new_root, progress, should_stop)[0]


def _examine(db: Database, folder_id: int, new_root: str, progress, should_stop) -> tuple[Check, _Plan]:
    progress = progress or (lambda *_: None)
    should_stop = should_stop or (lambda: False)
    plan = _Plan({r["id"]: r["path"] for r in db.q("SELECT id, path FROM folders")})
    old = plan.folders.get(folder_id, "")
    out = Check(folder_id, old, os.path.abspath(new_root) if new_root.strip() else "")
    out.problem = _refused(db, out, plan)
    if out.problem:
        return out, plan
    rows = db.q("SELECT id, path, size, fp FROM photos WHERE folder_id=? ORDER BY path", (folder_id,))
    plan.rows = {r["id"]: (r["path"], r["size"]) for r in rows}
    out.total = len(rows)

    progress(0, 0, f"Looking for your photos in {out.new}")
    unreadable: set[str] = set()
    for path, size, mtime in scanner._walk(out.new, should_stop, unreadable):
        rel = _rel(path, out.new)
        if rel is None:  # pragma: no cover - the walk only yields what is below the folder
            continue
        plan.disk[rel] = size, mtime
        if len(plan.disk) % 500 == 0:
            progress(0, 0, f"Looking for your photos in {out.new}… {len(plan.disk):,} files")
    if out.new in unreadable:
        out.problem = f"The folder {out.new} can't be read right now."
        return out, plan
    for rel in plan.disk:
        plan.spelled.setdefault(_key(rel), []).append(rel)

    plan.pending = {r[0] for r in db.q("SELECT photo_id FROM recycle_guards")}
    held = next((h.ids for h in scanner.held_folders(db) if h.folder_id == folder_id), frozenset())
    plan.kept = {r["id"] for r in rows if r["id"] in held or _is_parked(r)}
    _match(rows, out, plan, should_stop)
    for look in (None, _compare):
        if look is not None:
            out.problem = look([r for r in rows if r["id"] in plan.found and r["fp"]], out, plan, progress, should_stop)
        out.found = len(plan.found)
        out.missing = [plan.names[r["id"]] for r in rows if r["id"] in plan.gone]
        # A photo that was missing before the move can't be expected there: it says nothing about the place.
        before = len(plan.kept & plan.gone)
        expected = out.total - before
        if out.problem is None and (out.found * 2 < expected or (out.total and not out.found)):
            out.problem = ((f"Only {out.found:,} of the {expected:,} photos and videos are there" if expected > 1 else
                            "None of your photos and videos are there")
                           + (f", not counting {before:,} that {'was' if before == 1 else 'were'} missing before"
                              if before and expected else "")
                           + f". Choose the folder that has everything that was in {out.old}.")
        if out.problem:
            break
    return out, plan


def _refused(db: Database, c: Check, plan: _Plan) -> str | None:
    """Why the new place can't be used, whatever is in it."""
    if c.folder_id not in plan.folders:
        return "This folder isn't in your library any more."
    if not c.new or not os.path.isdir(c.new):
        return f"There is no folder {c.new}." if c.new else "Choose a folder first."
    if _same(c.new, c.old):
        return "That is where this folder is in your library already."
    for fid, path in plan.folders.items():
        if fid == c.folder_id:
            continue
        if _same(c.new, path):
            return "That folder is already in your library as a folder of its own."
        if _inside(c.new, path):
            return f"That folder is inside {path}, which is in your library already."
        if _inside(path, c.new):
            return f"{path} is inside that folder and is in your library already."
    if _photos_there(db, c):
        return "Your library already has photos from that folder. Choose the folder that these photos were moved to."
    return None


def _photos_there(db: Database, c: Check) -> bool:
    """Does the library have photos at the new place already? Two rows would then be about one file. The folder's own
    photos count too, except when the new place is around the old one: there they all are below it."""
    new, old = _forms(c.new), _forms(c.old)
    nested = _inside(c.new, c.old)
    for fid, path in db.conn.execute("SELECT folder_id, path FROM photos"):
        if _rel_of(path, new) is not None and (fid != c.folder_id or nested or _rel_of(path, old) is None):
            return True
    return False


def _match(rows, c: Check, plan: _Plan, should_stop) -> None:
    """Find each photo's file at the same place below the new folder. The path it gets is spelled as the disk does,
    because the scan compares paths exactly. A file belongs to one photo at most: several rows can have had its name
    (scanner.parked), and one of another size isn't the photo."""
    old = _forms(c.old)
    for r in rows:
        rel = _rel_of(r["path"], old)
        # Not below the folder (it never should be): it stays as it is.
        plan.names[r["id"]] = r["path"] if rel is None else scanner.unparked(rel)
        if rel is None:
            plan.gone.add(r["id"])
    exact = {rel for rel in plan.names.values() if rel in plan.disk}  # first those spelled just like the file
    wants: dict[str, list] = {}  # file -> the rows with that name
    for r in rows:
        if r["id"] in plan.gone:
            continue
        rel = plan.names[r["id"]]
        at = rel if rel in plan.disk else None
        if at is None:
            spelled = plan.spelled.get(_key(rel), ())
            at = next((s for s in spelled if s not in exact and s not in wants), spelled[0] if spelled else None)
        if at is not None:
            wants.setdefault(at, []).append(r)
    is_at: dict[int, str] = {}
    for at, claims in wants.items():
        if should_stop():
            raise Cancelled
        r = _whose(at, claims, c, plan)
        if r is not None:
            is_at[r["id"]] = at
    for r in rows:
        if r["id"] in is_at:
            plan.found.add(r["id"])
            plan.targets[r["id"]] = os.path.join(c.new, is_at[r["id"]])
        elif r["id"] not in plan.gone:
            _not_there(r, c, plan)


def _whose(at: str, claims: list, c: Check, plan: _Plan):
    """The row whose photo the file ``at`` is, of those with that name; None when it is none of them."""
    # recycle.recover_guards goes by the name of a photo that is on its way to the bin: nobody else gets that. Whether
    # the photo still has it is only seen by the content.
    pending = [r for r in claims if r["id"] in plan.pending and not _is_parked(r)]
    fit = [r for r in pending or claims if r["size"] == plan.disk[at][0]]
    if len(fit) > 1 or (fit and pending):
        fp = imaging.fingerprint(os.path.join(c.new, at), plan.disk[at][0])
        if fp:
            fit = [r for r in fit if r["fp"] in (None, fp)]
    return min(fit, key=lambda r: (_is_parked(r), plan.names[r["id"]] != at), default=None)


def _is_parked(r) -> bool:
    return scanner.unparked(r["path"]) != r["path"]


def _not_there(r, c: Check, plan: _Plan) -> None:
    """The photo of this row isn't at the new place. If another file has its name there, the row must not go on it."""
    name = plan.names[r["id"]]
    plan.found.discard(r["id"])
    plan.gone.add(r["id"])
    path = os.path.join(c.new, name)
    if _is_parked(r) or (_key(name) in plan.spelled and r["id"] not in plan.pending):
        path = scanner.parked(path, r["id"])
    plan.targets[r["id"]] = path


UNREADABLE = "Most of the photos there can't be read right now. Try again when the drive is ready."
OTHERS = "The files there have the same names, but they are other photos."


def _compare(rows, c: Check, plan: _Plan, progress, should_stop) -> str | None:
    """Names like IMG_0001.jpg are on every camera card, so for some of the photos the content is compared as well. As
    soon as one of those is another photo, all of them are: each one that differs isn't there.

    A photo that was missing already is always compared, and is only there when its file can be read: another photo can
    have got its name long ago. For the same reason those that differ say nothing about the place."""
    def differing(some: list) -> tuple[list, list]:
        """(rows whose file is another photo, rows whose file can't be read)"""
        other, unread = [], []
        for i, r in enumerate(some):
            if should_stop():
                raise Cancelled
            if i % 10 == 0:
                progress(i, len(some), f"Comparing photos… {i:,} of {len(some):,}")
            fp = imaging.fingerprint(plan.targets[r["id"]], r["size"])
            if not fp:
                unread.append(r)
            elif fp != r["fp"]:
                other.append(r)
        return other, unread

    kept = [r for r in rows if r["id"] in plan.kept]
    rows = [r for r in rows if r["id"] not in plan.kept]
    n = min(SAMPLE, len(rows))
    sample = [rows[i * len(rows) // n] for i in range(n)]
    other, unread = differing(sample)
    read = n - len(unread)
    if read * 2 < n:
        return UNREADABLE
    if read - len(other) < SAME * read:
        return OTHERS
    if other and n < len(rows):
        done = {r["id"] for r in sample}
        other += differing([r for r in rows if r["id"] not in done])[0]
    if kept:
        kept_other, unread = differing(kept)
        if not rows and len(unread) * 2 > len(kept):
            return UNREADABLE
        if not rows and len(kept_other) + len(unread) == len(kept):
            return OTHERS
        other += kept_other + unread
    for r in other:
        _not_there(r, c, plan)
    return None


# ---- changing the library --------------------------------------------------------------------------------------------
CHANGED = "Your library or the folder changed since RulZ looked. Nothing was changed: look for the folder again."


def relocate(db: Database, check: Check, rewritten: Rewritten | None = None, progress: Progress | None = None,
             should_stop: Callable[[], bool] | None = None) -> int:
    """Move the library folder to the place that ``check`` looked at; returns how many of its photos are there.

    Everything is looked at again first: ``RelocateError`` when it isn't as good as what the user said yes to. Other
    file dates at the new place are left for the next scan, which finds the content unchanged and only takes the date.
    ``rewritten`` is never called: rows, faces and their pictures keep their ids, and no row is deleted."""
    if check.problem:
        raise RelocateError(check.problem)
    if db.conn.in_transaction:
        raise RuntimeError("relocate() must not be called inside a transaction")
    # Photos on their way to the Recycle Bin get their names back at the old place, if that can still be reached.
    recycle.recover_guards(db)
    now, plan = _examine(db, check.folder_id, check.new, progress, should_stop)
    if now.problem:
        raise RelocateError(now.problem)
    if now.old != check.old or now.found < check.found or len(now.missing) > len(check.missing):
        raise RelocateError(CHANGED)
    guards = _guards(db, now, plan)
    digests: dict[str, str | None] = {}
    _sidecars(db, now, digests)  # reads the sidecars it has to choose by, before the library is locked
    with db.transaction():
        if {r["id"]: r["path"] for r in db.q("SELECT id, path FROM folders")} != plan.folders \
                or {r["id"]: (r["path"], r["size"]) for r in db.q(
                    "SELECT id, path, size FROM photos WHERE folder_id=?", (now.folder_id,))} != plan.rows \
                or _photos_there(db, now):
            raise RelocateError(CHANGED)
        db.x("UPDATE folders SET path=? WHERE id=?", (now.new, now.folder_id))
        # Paths are unique, and the new place can be inside or around the old one: every row lets go of its path first.
        db.conn.executemany("UPDATE photos SET path=? WHERE id=?", [(f"?moving:{i}", i) for i in plan.targets])
        db.conn.executemany("UPDATE photos SET path=? WHERE id=?", [(p, i) for i, p in plan.targets.items()])
        _move_clips(db, now, plan)
        gone, records = _sidecars(db, now, digests)
        db.conn.executemany("DELETE FROM xmp_written WHERE path=?", [(p,) for p in gone])
        db.conn.executemany("INSERT INTO xmp_written(path, sha256, written_at) VALUES(?,?,?)", records)
        db.conn.executemany("UPDATE recycle_guards SET guard_path=?, original_path=?, state=? WHERE id=?", guards)
        scanner.keep_missing(db, now.folder_id, plan.gone, back=plan.found)
    try:
        recycle.recover_guards(db)
    except (sqlite3.Error, OSError):
        pass  # the move is saved, and the next scan does this again
    return now.found


def _move_clips(db: Database, c: Check, plan: _Plan) -> None:
    """The clips beside Live Photos. A row can be at the new place already (that folder was in the library once): the
    one that is right about the file there stays, else the one that comes along; if neither is, the scan looks again."""
    old = _forms(c.old)
    moved, there = [], {}
    for r in db.q("SELECT path, size, mtime FROM live_clips"):
        rel = _rel_of(r["path"], old)
        if rel is None:
            there[r["path"]] = r
        else:
            at = rel if rel in plan.disk else next(iter(plan.spelled.get(_key(rel), ())), rel)
            moved.append((r["path"], at, r["size"], r["mtime"]))

    def right(size, mtime, rel: str) -> bool:
        on_disk = plan.disk.get(rel)
        return on_disk is not None and size == on_disk[0] and abs((mtime or 0) - on_disk[1]) <= 1

    db.conn.executemany("DELETE FROM live_clips WHERE path=?", [(m[0],) for m in moved])
    for _, rel, size, mtime in moved:
        path = os.path.join(c.new, rel)
        now = there.get(path)
        if now is None or not right(now["size"], now["mtime"], rel):
            db.x("INSERT OR REPLACE INTO live_clips(path, size, mtime) VALUES(?,?,?)", (path, size, mtime))


_ASCII_LOWER = {c: c + 32 for c in range(ord("A"), ord("Z") + 1)}  # what COLLATE NOCASE takes for one letter


def _sidecars(db: Database, c: Check, digests: dict[str, str | None]) -> tuple[list[str], list[tuple]]:
    """What to delete from ``xmp_written`` and what to insert. When two records come to one path (the folder was in the
    library there once), the one whose SHA-256 is that of the file on the disk stays: the other would make RulZ take its
    own sidecar for one that another program changed. ``digests`` keeps what was read from the disk."""
    old = _forms(c.old)
    moved: dict[str, list[tuple]] = defaultdict(list)
    there: dict[str, tuple] = {}
    gone: list[str] = []
    for path, sha, at in db.q("SELECT path, sha256, written_at FROM xmp_written"):
        rel = _rel_of(path, old)
        if rel is None:
            there[path.translate(_ASCII_LOWER)] = path, sha, at
        else:
            gone.append(path)
            path = os.path.join(c.new, rel)
            moved[path.translate(_ASCII_LOWER)].append((path, sha, at))
    records = []
    for key, rows in moved.items():
        if key in there:
            rows.append(there[key])
            gone.append(there[key][0])
        if len(rows) > 1:
            if key not in digests:
                try:
                    digests[key] = xmp._hash_of_file(rows[0][0])
                except OSError:
                    digests[key] = None
            rows.sort(key=lambda r: (r[1] == digests[key], r[2] or 0), reverse=True)
        records.append(rows[0])
    return gone, records


def _guards(db: Database, c: Check, plan: _Plan) -> list[tuple]:
    """``(guard path, original path, state, id)`` of the photos of this folder that are still on their way to the
    Recycle Bin (recycle.py): the old place couldn't be read just now.

    Their paths are resolved ones, and a link that is gone can't be resolved any more: the photo's own row then tells
    where the folder was. A record only moves when its photo or the guard is at the new place. Otherwise it is all that
    is known about a photo with another name on a drive that is away, and it keeps pointing there."""
    out = []
    old, root = _forms(c.old), _forms(c.new)[-1]
    for g in db.q("SELECT id, guard_path, original_path, photo_id, state FROM recycle_guards"):
        folder, name = os.path.split(_clean(g["original_path"]))
        rel = _rel_of(g["original_path"], old)
        if g["photo_id"] in plan.targets:
            of_row = _rel_of(plan.rows[g["photo_id"]][0], old)
            if of_row is not None and _key(_clean(g["original_path"])).endswith(_key(os.sep + of_row)):
                rel = _rel(plan.targets[g["photo_id"]], c.new)
        if rel is None or os.path.normcase(folder) != os.path.normcase(os.path.dirname(_clean(g["guard_path"]))):
            continue
        original = os.path.join(root, rel)
        guard = os.path.join(os.path.dirname(original), os.path.basename(_clean(g["guard_path"])))
        here = os.path.lexists(guard)
        if not here and g["photo_id"] not in plan.found:
            continue
        state = g["state"]
        if state != 1 and here and os.path.lexists(original) and not recycle._same(original, guard):
            # Two names of one file become two files when a folder is copied. The photo has its name, so the other one
            # is only a left-over; to recover_guards it would look like a photo whose name was taken.
            try:
                if filecmp.cmp(original, guard, shallow=False):
                    state = 1
            except OSError:
                pass
        out.append((guard, original, state, g["id"]))
    return out
