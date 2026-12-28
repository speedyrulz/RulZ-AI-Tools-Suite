"""XMP sidecars: a small ``<photo name>.xmp`` next to a photo with the names of the people in it, so Lightroom,
digiKam and other programs can read them (no Qt here; the UI runs it as a background job).

They are written only when the user asks (Library > Other photo programs, the selected photos, a person's photos).
The one rule: **RulZ replaces only bytes it wrote itself, and never deletes a sidecar.**

* Only separate ``.xmp`` files are ever written: never the photo itself.
* A sidecar that isn't there is made from a temporary file that is given its name with a rename that never
  overwrites: if another program made one meanwhile, theirs stays.
* A sidecar that is there is replaced only when RulZ wrote it: the table ``xmp_written`` holds the SHA-256 of the
  exact bytes RulZ last wrote at that path, and the file must still hash to it, checked again right before every
  attempt to replace it. Another program's sidecar, or ours after another program changed it, is left alone.
* A link (symlink, junction or other reparse point) is never followed or replaced.
* Nothing is deleted: a photo that has no names and no rating any more gets its own sidecar rewritten without them.
* A temporary file is only ever removed by the call that made it.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import stat as statmod
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import groupby
from typing import Callable
from xml.sax.saxutils import escape, quoteattr

from . import checks, config, transfer
from .db import Database
from .transfer import _remove_quietly, _why

Progress = Callable[[int, int, str], None]

MARKER = "RulZ Image Organizer"   # what CreatorTool starts with in a sidecar this app wrote
NS_XMP = "http://ns.adobe.com/xap/1.0/"
_NS_X = "adobe:ns:meta/"
MAX_SIDECAR = 16 * 1024 * 1024    # a bigger file is not one RulZ wrote: it is never read whole
# Files that count as "another picture with that name" (they would share the .xmp): what RulZ reads, plus the
# raw and other picture formats other programs keep next to a JPEG, and videos (a Live Photo's IMG_1.MOV).
# Compared without regard to case.
SHARED_NAME_EXTS = set(config.IMAGE_EXTS) | {
    ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw",
    ".x3f", ".3fr", ".iiq", ".erf", ".kdc", ".mrw", ".rwl", ".dcr", ".psd", ".psb", ".avif", ".jxl", ".tga", ".exr",
    ".mov", ".mp4", ".m4v", ".avi", ".mts", ".m2ts", ".3gp", ".3g2", ".mkv", ".wmv", ".mpg", ".mpeg", ".webm",
    ".hevc", ".insv", ".lrv",
}

# What write_sidecar did
CREATED = "created"          # there was no sidecar: RulZ made one
REPLACED = "replaced"        # RulZ's own unchanged sidecar was replaced
SAME = "same"                # RulZ's own sidecar already says this: nothing written
NOTHING = "nothing"          # no sidecar, and none is wanted
FOREIGN = "foreign"          # a sidecar RulZ did not write is there: left alone
TAKEN = "taken"              # another program made one while RulZ was writing: left alone
CHANGED = "changed"          # RulZ wrote it, another program changed it since: left alone
LINK = "link"                # the sidecar's name is a link (or not a file): never followed


def creator_tool() -> str:
    return f"{MARKER} {config.APP_VERSION}"


def sidecar_path(photo_path: str) -> str:
    """``D:\\Pics\\a.jpg`` -> ``D:\\Pics\\a.xmp`` (Lightroom's naming)."""
    return os.path.splitext(photo_path)[0] + ".xmp"


# ---- content ---------------------------------------------------------------------------------------------------
def _xml_char(o: int) -> bool:
    """A character XML 1.0 allows (no control characters other than tab and line breaks, no lone surrogates,
    no U+FFFE / U+FFFF)."""
    return o in (0x9, 0xA, 0xD) or 0x20 <= o <= 0xD7FF or 0xE000 <= o <= 0xFFFD or 0x10000 <= o <= 0x10FFFF


def xml_safe(text: str) -> str:
    """``text`` without the characters XML can't hold (a name can come from anywhere)."""
    return "".join(c for c in text if _xml_char(ord(c)))


@dataclass
class Want:
    """What a photo's sidecar should say."""
    photo_id: int
    path: str
    width: int
    height: int
    favorite: bool
    faces: list[tuple[str, float, float, float, float]] = field(default_factory=list)  # name, x, y, w, h

    @property
    def names(self) -> list[str]:
        out: list[str] = []
        for name, *_ in self.faces:
            if name not in out:
                out.append(name)
        return out

    def has_content(self) -> bool:
        """A new sidecar is only made for a photo with a named face or a favourite."""
        return bool(self.faces) or self.favorite


def build(want: Want) -> bytes:
    """The XMP packet for a photo, as UTF-8 bytes. Regions follow the Metadata Working Group's schema (Lightroom and
    digiKam read it): a face's area is its centre and size, normalized to the photo."""
    bom = chr(0xFEFF)
    rows = [
        f'<?xpacket begin="{bom}" id="W5M0MpCehiHzreSzNTczkc9d"?>',
        f'<x:xmpmeta xmlns:x="{_NS_X}" x:xmptk={quoteattr(creator_tool())}>',
        ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">',
        '  <rdf:Description rdf:about=""',
        f'    xmlns:xmp="{NS_XMP}"',
        '    xmlns:dc="http://purl.org/dc/elements/1.1/"',
        '    xmlns:mwg-rs="http://www.metadataworkinggroup.com/schemas/regions/"',
        '    xmlns:stDim="http://ns.adobe.com/xap/1.0/sType/Dimensions#"',
        '    xmlns:stArea="http://ns.adobe.com/xmp/sType/Area#">',
        f'   <xmp:CreatorTool>{escape(creator_tool())}</xmp:CreatorTool>',
    ]
    if want.favorite:
        rows.append("   <xmp:Rating>5</xmp:Rating>")
    names = want.names
    if names:
        rows.append("   <dc:subject>")
        rows.append("    <rdf:Bag>")
        rows += [f"     <rdf:li>{escape(n)}</rdf:li>" for n in names]
        rows.append("    </rdf:Bag>")
        rows.append("   </dc:subject>")
    if want.faces:
        rows.append('   <mwg-rs:Regions rdf:parseType="Resource">')
        if want.width > 0 and want.height > 0:
            rows.append(f'    <mwg-rs:AppliedToDimensions stDim:w="{want.width}" stDim:h="{want.height}" '
                        'stDim:unit="pixel"/>')
        rows.append("    <mwg-rs:RegionList>")
        rows.append("     <rdf:Bag>")
        for name, x, y, w, h in want.faces:
            cx, cy = min(1.0, max(0.0, x + w / 2)), min(1.0, max(0.0, y + h / 2))
            rows.append("      <rdf:li>")
            rows.append(f'       <rdf:Description mwg-rs:Name={quoteattr(name)} mwg-rs:Type="Face">')
            rows.append(f'        <mwg-rs:Area stArea:x="{cx:.6f}" stArea:y="{cy:.6f}" stArea:w="{w:.6f}" '
                        f'stArea:h="{h:.6f}" stArea:unit="normalized"/>')
            rows.append("       </rdf:Description>")
            rows.append("      </rdf:li>")
        rows.append("     </rdf:Bag>")
        rows.append("    </mwg-rs:RegionList>")
        rows.append("   </mwg-rs:Regions>")
    rows += ["  </rdf:Description>", " </rdf:RDF>", "</x:xmpmeta>", '<?xpacket end="w"?>', ""]
    return "\n".join(rows).encode("utf-8")


# ---- the record of what RulZ wrote -----------------------------------------------------------------------------
def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def recorded(db: Database, path: str) -> str | None:
    """The SHA-256 of the bytes RulZ last wrote at ``path`` (case ignored), or None if it never wrote there."""
    row = db.one("SELECT sha256 FROM xmp_written WHERE path=?", (path,))
    return row[0] if row else None


def _remember(db: Database, path: str, digest: str) -> None:
    db.x("INSERT INTO xmp_written(path, sha256, written_at) VALUES(?,?,?) "
         "ON CONFLICT(path) DO UPDATE SET path=excluded.path, sha256=excluded.sha256, "
         "written_at=excluded.written_at", (path, digest, time.time()))


# ---- the gate: every sidecar RulZ writes goes through write_sidecar ----------------------------------------------
def _is_link(st: os.stat_result) -> bool:
    return statmod.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & 0x400)  # reparse point


def _lstat(path: str):
    """``os.lstat`` (never follows a link), or None if nothing is there."""
    try:
        return os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None


def _hash_of_file(path: str) -> str | None:
    """SHA-256 of a regular file that is not a link, or None (a link, not a file, too big, gone)."""
    st = _lstat(path)
    if st is None or _is_link(st) or not statmod.S_ISREG(st.st_mode) or st.st_size > MAX_SIDECAR:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(1 << 20)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _new_temp(folder: str, data: bytes) -> str:
    """``data`` in a new temporary file in ``folder``: an exclusive create under a random name, so no existing file
    or link is ever opened. Closed before it returns (Windows can't rename an open file)."""
    fd, tmp = transfer._open_temp(folder, ".rulz-", ".xmp-part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        _remove_quietly(tmp)
        raise
    return tmp


def _claim(tmp: str, final: str) -> None:
    """Give ``tmp`` the name ``final``; FileExistsError when ``final`` exists (never overwrites)."""
    if os.name == "nt":
        os.rename(tmp, final)  # fails if the target exists
    else:  # a POSIX rename would replace it
        os.link(tmp, final)
        _remove_quietly(tmp)


def _take_back(path: str, digest: str, old: bytes | None = None) -> None:
    """The library couldn't save the record after all (its drive is full): undo this call's own write, as long as
    nothing else has changed the file. ``old``: what RulZ's sidecar held before; None for a new one."""
    if _hash_of_file(path) != digest:
        return
    if old is None:
        _remove_quietly(path)
        return
    tmp = _new_temp(os.path.dirname(path) or ".", old)
    try:
        os.replace(tmp, path)
    except OSError:
        _remove_quietly(tmp)


def write_sidecar(db: Database, path: str, data: bytes, create: bool = True) -> str:
    """Write ``data`` as the sidecar ``path``, if the one rule allows it; returns what happened (CREATED, REPLACED,
    SAME, NOTHING, FOREIGN, TAKEN, CHANGED or LINK). ``create``: False when no new sidecar may be made (a photo
    with nothing left to say: only RulZ's own sidecar is rewritten). OSError for a write that failed.

    * No file there: a temporary file is renamed into place without overwriting (TAKEN if one appeared).
    * A file there: replaced only if ``xmp_written`` has a record for this path and the file's bytes still hash to
      it, checked right before each attempt; otherwise left alone. Identical content is not written again.
    * A link, or anything that is not a regular file, is never touched.
    The SHA-256 of ``data`` is recorded for ``path`` together with the write: a library that can't be written makes
    the write fail, instead of leaving a sidecar RulZ would take for another program's for good."""
    st = _lstat(path)
    if st is not None and (_is_link(st) or not statmod.S_ISREG(st.st_mode)):
        return LINK
    digest = sha256(data)
    if st is None:
        return _create(db, path, data, digest) if create else NOTHING
    mine = recorded(db, path)
    if mine is None:
        return FOREIGN
    if _hash_of_file(path) != mine:
        return CHANGED
    if mine == digest:
        return SAME
    tmp = _new_temp(os.path.dirname(path) or ".", data)
    done = False
    try:
        for attempt in range(6):
            st = _lstat(path)
            if st is None:  # deleted meanwhile (by the user or another program)
                if not create:
                    return NOTHING
                try:
                    with db.transaction():
                        _remember(db, path, digest)
                        _claim(tmp, path)
                        db.after_commit(lambda: None, lambda: _take_back(path, digest))
                except FileExistsError:
                    return TAKEN
                done = True
                break
            if _is_link(st) or not statmod.S_ISREG(st.st_mode):
                return LINK
            if _hash_of_file(path) != mine:  # changed by another program since the first look
                return CHANGED
            try:
                with db.transaction():  # the record is undone when the file can't be replaced
                    _remember(db, path, digest)
                    with open(path, "rb") as f:  # again: saving may have waited for a busy library
                        old = f.read()
                    same = sha256(old) == mine
                    if same:
                        os.replace(tmp, path)
                        db.after_commit(lambda: None, lambda: _take_back(path, digest, old))
                    else:
                        _remember(db, path, mine)
                if not same:
                    return CHANGED
                done = True
                break
            except PermissionError:  # Windows refuses while a program (an indexer, a viewer) has it open
                if attempt == 5:
                    raise
                time.sleep(0.05)
    finally:
        if not done:
            _remove_quietly(tmp)  # this call's own temporary file, never anything else
    return REPLACED


def _create(db: Database, path: str, data: bytes, digest: str) -> str:
    tmp = _new_temp(os.path.dirname(path) or ".", data)
    try:
        with db.transaction():  # the record is undone when the name is taken or the file can't be made
            _remember(db, path, digest)
            _claim(tmp, path)
            db.after_commit(lambda: None, lambda: _take_back(path, digest))
    except FileExistsError:
        _remove_quietly(tmp)
        return TAKEN
    except BaseException:
        _remove_quietly(tmp)
        raise
    return CREATED


# ---- results ---------------------------------------------------------------------------------------------------
SHARED = "share a name with another picture or video"
UNLISTED = "folder can't be read"
LINKED = "sidecar name is a link"
PHOTO_LINK = "photo is a link"


@dataclass
class SidecarResult:
    written: int = 0                # made or replaced
    same: int = 0                   # already up to date
    foreign: int = 0                # another program's sidecar is there: left alone
    changed: int = 0                # RulZ wrote it, another program changed it since: left alone
    skipped: int = 0                # photos left out (see reasons)
    reasons: Counter = field(default_factory=Counter)
    failed: int = 0
    problems: list[tuple[str, str]] = field(default_factory=list)   # (path, what happened)
    total: int = 0
    stopped: bool = False

    def summary(self) -> str:
        def n(k: int, noun: str) -> str:
            return f"{k:,} {noun}{'' if k == 1 else 's'}"

        parts = []
        if self.written:
            parts.append(f"{n(self.written, 'sidecar')} written")
        if self.same:
            parts.append(f"{n(self.same, 'sidecar')} already up to date")
        if self.foreign:
            parts.append(f"{self.foreign:,} left alone: from another program")
        if self.changed:
            parts.append(f"{self.changed:,} left alone: changed by another program")
        if self.skipped:
            why = ", ".join(f"{k:,} {r}" for r, k in self.reasons.most_common())
            parts.append(f"{self.skipped:,} skipped" + (f" ({why})" if why else ""))
        if self.failed:
            parts.append(f"{self.failed:,} could not be written")
        if not parts:
            parts.append("No photos with named people or favourites")
        if self.stopped:
            parts.append("stopped early")
        return " · ".join(parts)

    def _skip(self, path: str, reason: str, why: str) -> None:
        self.skipped += 1
        self.reasons[reason] += 1
        self.problems.append((path, why))


# ---- what the library says ---------------------------------------------------------------------------------------
_CHUNK = 500
_PHOTO_COLS = "p.id, p.path, p.size, p.mtime, p.faces_done, p.error, p.width, p.height, p.favorite, p.kind"


def _scope_ids(db: Database, scope) -> list[int] | None:
    """The photo ids a job looks at: None for the whole library, ("photos", ids), or ("person", person id) for
    the photos with one of their (not ignored) faces."""
    if scope is None:
        return None
    kind, value = scope
    if kind == "person":
        return [r[0] for r in db.q("SELECT DISTINCT photo_id FROM faces WHERE person_id=? AND ignored=0", (value,))]
    return list(dict.fromkeys(int(i) for i in value))


def _read(db: Database, scope, should_stop: Callable[[], bool]):
    """The photos in scope and the named faces in them, read in one transaction (a consistent snapshot).
    None when stopped."""
    own_tx = not db.conn.in_transaction
    if own_tx:
        db.x("BEGIN")  # deferred: a read snapshot that never blocks the window's writes
    try:
        ids = _scope_ids(db, scope)
        face_sql = ("SELECT f.photo_id, pe.name, f.x, f.y, f.w, f.h FROM faces f JOIN people pe ON pe.id=f.person_id "
                    "WHERE f.ignored=0 AND pe.name IS NOT NULL AND pe.name<>''")
        if ids is None:
            photos = db.q(f"SELECT {_PHOTO_COLS} FROM photos p ORDER BY p.id")
            faces = db.q(face_sql + " ORDER BY f.photo_id, f.x, f.id")
        else:
            photos, faces = [], []
            for i in range(0, len(ids), _CHUNK):
                if should_stop():
                    return None
                chunk = ids[i:i + _CHUNK]
                marks = ",".join("?" * len(chunk))
                photos += db.q(f"SELECT {_PHOTO_COLS} FROM photos p WHERE p.id IN ({marks})", chunk)
                faces += db.q(face_sql + f" AND f.photo_id IN ({marks}) ORDER BY f.photo_id, f.x, f.id", chunk)
            photos.sort(key=lambda r: r[0])
        records = {os.path.normcase(r[0]) for r in db.q("SELECT path FROM xmp_written")}
    finally:
        if own_tx:
            db.x("COMMIT")
    by_photo: dict[int, list] = {}
    for n, (pid, grp) in enumerate(groupby(faces, key=lambda r: r[0])):
        if n % 2000 == 0 and should_stop():
            return None
        by_photo[pid] = [(xml_safe(r[1]).strip(), r[2], r[3], r[4], r[5]) for r in grp]
    for pid in by_photo:
        by_photo[pid] = [f for f in by_photo[pid] if f[0]]  # a name of only unusable characters is no name
    return photos, by_photo, records


_MANY_NAMES = 500  # a folder with more names than this rests between two listings (_Folders):
_REST = 20         # so many times as long as the last one took,
_MOST_REST = 2.0   # but no more than this many seconds


class _Folders:
    """The stems of the picture and video files in each folder (case ignored). A folder is listed again when its
    time changed since the last look: a file may have been added while the job runs. Each sidecar written changes that
    time too, so only the names that came or went are taken apart then, and a big folder isn't listed for each of its
    photos, which took minutes: a file added to it is seen up to _MOST_REST seconds later."""

    def __init__(self):
        # folder -> (its time before it was listed, the names in it, the stems, not to be listed again before)
        self._seen: dict[str, tuple[int, set[str], Counter, float]] = {}

    @staticmethod
    def _stems_of(names) -> Counter:
        return Counter(stem.casefold() for stem, ext in map(os.path.splitext, names) if ext.lower() in SHARED_NAME_EXTS)

    def stems(self, folder: str) -> Counter | None:
        key = os.path.normcase(folder)
        try:
            mtime = os.stat(folder).st_mtime_ns  # before the listing: a file added during it is seen next time
            seen = self._seen.get(key)
            if seen is None or (seen[0] != mtime and time.perf_counter() >= seen[3]):
                began = time.perf_counter()
                names = set(os.listdir(folder))
                _, before, stems, _ = seen or (None, set(), Counter(), 0)
                stems.update(self._stems_of(names - before))
                stems.subtract(self._stems_of(before - names))
                now = time.perf_counter()
                rest = min(_MOST_REST, _REST * (now - began)) if len(names) > _MANY_NAMES else 0
                seen = self._seen[key] = (mtime, names, stems, now + rest)
        except OSError:
            return None
        return seen[2]


def write_sidecars(db: Database, scope=None, progress: Progress | None = None,
                   should_stop: Callable[[], bool] | None = None) -> SidecarResult:
    """Write the sidecars of the photos in ``scope`` (None: the whole library; ("photos", ids); ("person", id)).

    A photo is looked at when it has a named face, is a favourite, or RulZ once wrote the sidecar at its name. It
    is skipped (and listed) when its file is missing or changed since the last scan, its faces aren't read from
    the file as it is now, the last read failed, it is a link, its folder can't be listed, or another picture or
    video in the folder has the same name (the sidecar would belong to both). Everything else goes through
    ``write_sidecar``. Videos get none: the other programs don't read faces from one, and its name is often a photo's
    as well. They are only counted."""
    res = SidecarResult()
    should_stop = should_stop or (lambda: False)
    got = _read(db, scope, should_stop)
    if got is None:
        res.stopped = True
        return res
    photos, by_photo, records = got
    videos = sum(1 for r in photos if r["kind"] and (r["favorite"] or by_photo.get(r["id"])))
    if videos:
        res.skipped += videos
        res.reasons["video" if videos == 1 else "videos"] += videos
    photos = [r for r in photos if not r["kind"]]
    todo = [r for r in photos if r["favorite"] or by_photo.get(r["id"])
            or os.path.normcase(sidecar_path(r["path"])) in records]
    res.total = total = len(todo)
    folders = _Folders()
    for n, row in enumerate(todo):
        if should_stop():
            res.stopped = True
            break
        if progress is not None:
            progress(n, total, f"Writing XMP sidecars… {n + 1:,} of {total:,}")
        path = row["path"]
        stale = checks.row_reason(row)
        if stale is not None:
            res._skip(path, stale[0], stale[1])
            continue
        try:
            st = _lstat(path)
        except OSError:
            st = None
        if st is None:  # gone since the check above
            res._skip(path, checks.MISSING, "the file is missing")
            continue
        if _is_link(st):
            res._skip(path, PHOTO_LINK, "the photo is a link: its sidecar belongs next to the real file")
            continue
        folder, name = os.path.split(path)
        stems = folders.stems(folder)
        if stems is None:
            res._skip(path, UNLISTED, "its folder can't be read")
            continue
        if stems[os.path.splitext(name)[0].casefold()] > 1:
            res._skip(path, SHARED, "another picture or video in the folder has the same name: "
                                    "a sidecar would belong to both")
            continue
        want = Want(row["id"], path, row["width"] or 0, row["height"] or 0, bool(row["favorite"]),
                    by_photo.get(row["id"], []))
        sc = sidecar_path(path)
        try:
            outcome = write_sidecar(db, sc, build(want), create=want.has_content())
        except OSError as e:
            res.failed += 1
            res.problems.append((sc, f"could not be written ({_why(e)})"))
            continue
        except sqlite3.Error as e:  # reading or saving the record of what RulZ wrote: the other photos carry on
            res.failed += 1
            res.problems.append((sc, f"your library could not be read or updated for it ({_why(e)})"))
            continue
        if outcome in (CREATED, REPLACED):
            res.written += 1
        elif outcome == SAME:
            res.same += 1
        elif outcome in (FOREIGN, TAKEN):
            res.foreign += 1
            res.problems.append((sc, "a sidecar from another program is there: left alone"))
        elif outcome == CHANGED:
            res.changed += 1
            res.problems.append((sc, "another program changed this sidecar since RulZ wrote it: left alone"))
        elif outcome == LINK:
            res._skip(path, LINKED, "the sidecar's name is a link or a folder: left alone")
    if progress is not None and not res.stopped:
        progress(total, total, f"Writing XMP sidecars… {total:,} of {total:,}")
    return res
