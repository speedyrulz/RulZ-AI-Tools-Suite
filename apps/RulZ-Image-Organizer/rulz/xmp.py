"""XMP sidecars: a small ``<photo name>.xmp`` next to a photo with the names of the people in it, so Lightroom,
digiKam and other programs can read them (no Qt here; the UI runs it on a background job).

Only separate ``.xmp`` files are ever written: never the photo itself. A sidecar is ours when it parses as XML (a
file with a DOCTYPE or entity declaration is refused unread) and its ``xmp:CreatorTool`` (an element or an
attribute, in the XMP namespace) starts with "RulZ Image Organizer"; anything else, or anything that does not parse,
belongs to another program and is never changed or deleted. A link is never followed or replaced.

A sidecar is written to a random temporary file in the same folder (created exclusively, so no existing file or
link is ever opened) and then renamed into place. Just before the rename the target is looked at again: it must
still be absent, or still be the file we checked (same size and time) and still ours; otherwise it is left alone and
counted as another program's. A very small window remains between that last look and the rename; a plain rename
cannot close it.

What was written for each photo is remembered (table ``xmp_state``: a fingerprint of the content, the photo's and the
sidecar's path, and the sidecar's size and time after writing), so a sync only touches the photos that changed, and
can find and remove the sidecar of a photo that was renamed or left the library - if it is still ours and unchanged.

A name shared by two files (``a.jpg`` and ``a.png`` would both want ``a.xmp``) gets no sidecar. A photo whose file is
missing or waits to be read again (``faces_done`` is not 1) is skipped until it is read: its faces may not belong to
the file on disk any more. A write or delete that fails is not recorded, so the next sync tries it again.
"""
from __future__ import annotations

import hashlib
import os
import re
import stat as statmod
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from itertools import groupby
from typing import Callable
from xml.sax.saxutils import escape, quoteattr

from . import config
from .db import Database

Progress = Callable[[int, int, str], None]

SETTING = "xmp_sidecars"          # "1" when sidecars are on
MARKER = "RulZ Image Organizer"   # what CreatorTool starts with in a sidecar this app wrote
FORMAT = "2"                      # part of every fingerprint: change it to make every sidecar be written again
NS_XMP = "http://ns.adobe.com/xap/1.0/"
_NS_X = "adobe:ns:meta/"
MAX_SIDECAR = 4 * 1024 * 1024     # a bigger file is not ours
# Files that count as "another picture with that name" (they would share the .xmp): what RulZ reads, plus the
# raw and other picture formats other programs keep next to a JPEG.
PICTURE_EXTS = set(config.IMAGE_EXTS) | {
    ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw",
    ".x3f", ".3fr", ".iiq", ".erf", ".kdc", ".mrw", ".rwl", ".dcr", ".psd", ".psb", ".avif", ".jxl", ".tga", ".exr",
}
STALE_TEMP_SECONDS = 3600         # a ".rulz-*.xmp-part" file older than this is a leftover of ours
_DOCTYPE = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.I)


def enabled(db: Database) -> bool:
    return db.get_setting(SETTING, "0") == "1"


def creator_tool() -> str:
    return f"{MARKER} {config.APP_VERSION}"


def sidecar_path(photo_path: str) -> str:
    """``D:\\Pics\\a.jpg`` -> ``D:\\Pics\\a.xmp`` (Lightroom's naming)."""
    return os.path.splitext(photo_path)[0] + ".xmp"


# ---- what a sidecar on disk is ---------------------------------------------------------------------------------
def _is_link_stat(st: os.stat_result) -> bool:
    return statmod.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & 0x400)  # reparse point


def stat_of(path: str):
    """(size, mtime in ns) of a regular file that is not a link, else None."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if _is_link_stat(st) or not statmod.S_ISREG(st.st_mode):
        return None
    return st.st_size, st.st_mtime_ns


def is_ours(path: str) -> bool | None:
    """True if the sidecar at ``path`` is XML whose xmp:CreatorTool starts with our marker; False if it is anything
    else (another program's file, a link, a file that does not parse, one with a DOCTYPE); None if it can't be read."""
    try:
        st = os.lstat(path)
        if _is_link_stat(st) or not statmod.S_ISREG(st.st_mode) or st.st_size > MAX_SIDECAR:
            return False
        with open(path, "rb") as f:
            data = f.read(MAX_SIDECAR + 1)
    except OSError:
        return None
    return _creator_is_ours(data)


def _creator_is_ours(data: bytes) -> bool:
    if data.startswith((b"\xef\xbb\xbf", b"\xff\xfe", b"\xfe\xff")):  # a BOM / UTF-16: not what we write
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    if _DOCTYPE.search(data):  # no entity can be defined, so nothing expands (and nothing is fetched)
        return False
    try:
        root = ET.fromstring(data)
    except (ET.ParseError, ValueError):
        return False
    tag = f"{{{NS_XMP}}}CreatorTool"
    for el in root.iter():
        if (el.get(tag) or "").strip().startswith(MARKER):
            return True
        if el.tag == tag and (el.text or "").strip().startswith(MARKER):
            return True
    return False


# ---- content ---------------------------------------------------------------------------------------------------
@dataclass
class Want:
    """What a photo's sidecar should say."""
    photo_id: int
    path: str
    width: int
    height: int
    favorite: bool
    faces: list[tuple[str, float, float, float, float]] = field(default_factory=list)  # name, x, y, w, h
    done: bool = True            # the photo's faces are read from the file as it is now (faces_done == 1)

    @property
    def names(self) -> list[str]:
        out: list[str] = []
        for name, *_ in self.faces:
            if name not in out:
                out.append(name)
        return out

    def wanted(self) -> bool:
        """A sidecar is only kept for a photo with a named face or a favourite."""
        return bool(self.faces) or self.favorite

    def signature(self) -> str:
        h = hashlib.sha1()
        h.update(f"{FORMAT}|{self.path}|{self.width}x{self.height}|{int(self.favorite)}".encode("utf-8", "replace"))
        for name, x, y, w, hh in self.faces:
            h.update(f"|{name}:{x:.4f},{y:.4f},{w:.4f},{hh:.4f}".encode("utf-8", "replace"))
        return h.hexdigest()[:20]


def build(want: Want) -> str:
    """The XMP packet for a photo. Regions follow the Metadata Working Group's schema (Lightroom and digiKam read
    it): a face's area is its centre and size, normalized to the photo."""
    rows = [
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>',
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
    return "\n".join(rows)


# ---- writing and removing without hurting anything that is not ours ---------------------------------------------
class SidecarChanged(OSError):
    """The target is not what it was when it was checked (another program wrote or replaced it)."""


def _claim(src: str, final: str) -> None:
    """Rename ``src`` to ``final``; raises FileExistsError when ``final`` exists (never overwrites)."""
    if os.name == "nt":
        os.rename(src, final)  # fails if the target exists
    else:  # a POSIX rename would replace it
        os.link(src, final)
        os.unlink(src)


def _check_target(path: str, expect) -> None:
    """The target must be absent (``expect`` None) or still the regular file we wrote (same size and time)."""
    if expect is None:
        if os.path.lexists(path):
            raise SidecarChanged("a file appeared where the sidecar goes")
        return
    if stat_of(path) != tuple(expect):
        raise SidecarChanged("the sidecar was changed by another program")


def write_atomic(path: str, text: str, expect=None) -> None:
    """Write ``text`` as the sidecar ``path``: to an exclusively created random temporary file in the same folder,
    then renamed into place. ``expect``: None when no file may be there, or the (size, mtime ns) of our own sidecar
    that is being replaced; checked again right before the rename (SidecarChanged if it no longer holds).
    Only the temporary file this call made is ever removed."""
    folder = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=".rulz-", suffix=".xmp-part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        _check_target(path, expect)
        if expect is None:
            try:
                _claim(tmp, path)
            except FileExistsError as e:
                raise SidecarChanged("a file appeared where the sidecar goes") from e
        else:
            for attempt in range(6):  # Windows refuses while a program (an indexer, a viewer) has it open
                try:
                    os.replace(tmp, path)
                    break
                except PermissionError:
                    if attempt == 5:
                        raise
                    time.sleep(0.05)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def remove_checked(path: str, expect) -> None:
    """Delete our sidecar if it is still the file we wrote (size and time ``expect``)."""
    _check_target(path, expect)
    os.remove(path)


# ---- results ---------------------------------------------------------------------------------------------------
@dataclass
class SidecarResult:
    written: int = 0
    removed: int = 0
    foreign: int = 0                # photos whose sidecar came from another program: left alone
    altered: int = 0                # sidecars RulZ wrote that another program changed since: left alone
    shared: int = 0                 # photos that share their name with another file in the folder: no sidecar
    pending: int = 0                # photos missing or waiting to be read again: skipped for now
    unchanged: int = 0
    checked: int = 0
    problems: list[tuple[str, str]] = field(default_factory=list)   # (path, what happened)
    failed: int = 0
    stopped: bool = False

    @property
    def changed(self) -> bool:
        return bool(self.written or self.removed)

    @property
    def notable(self) -> bool:
        return bool(self.written or self.removed or self.failed or self.foreign or self.altered or self.shared)

    def summary(self) -> str:
        def n(k: int, noun: str) -> str:
            return f"{k:,} {noun}{'' if k == 1 else 's'}"

        parts = []
        if self.written:
            parts.append(f"{n(self.written, 'sidecar')} written")
        if self.removed:
            parts.append(f"{n(self.removed, 'sidecar')} removed")
        if self.foreign:
            parts.append(f"{n(self.foreign, 'photo')} already had a sidecar from another program; left alone")
        if self.altered:
            parts.append(f"{n(self.altered, 'sidecar')} {'was' if self.altered == 1 else 'were'} changed by another "
                         "program; left alone")
        if self.shared:
            parts.append(f"{n(self.shared, 'photo')} share a name with another file in their folder: no sidecar")
        if self.pending:
            parts.append(f"{n(self.pending, 'photo')} missing or waiting to be read again: skipped")
        if self.failed:
            parts.append(f"{self.failed:,} could not be written")
        if not parts:
            parts.append("Sidecars are up to date")
        if self.stopped:
            parts.append("stopped early")
        return " · ".join(parts)


# ---- what the library says ---------------------------------------------------------------------------------------
_CHUNK = 500
_COLS = "photo_id, sig, ppath, spath, ssize, smtime"


@dataclass
class Record:
    photo_id: int
    sig: str
    ppath: str | None
    spath: str | None
    ssize: int | None
    smtime: int | None

    @property
    def stat(self):
        return None if self.ssize is None or self.smtime is None else (self.ssize, self.smtime)


def records(db: Database) -> dict[int, Record]:
    return {r[0]: Record(*r) for r in db.q(f"SELECT {_COLS} FROM xmp_state")}


def record_of(db: Database, photo_id: int) -> Record | None:
    r = db.one(f"SELECT {_COLS} FROM xmp_state WHERE photo_id=?", (photo_id,))
    return Record(*r) if r else None


def save_record(db: Database, photo_id: int, sig: str, ppath: str | None, spath: str | None, stat) -> None:
    db.x("INSERT INTO xmp_state(photo_id, sig, ppath, spath, ssize, smtime) VALUES(?,?,?,?,?,?) "
         "ON CONFLICT(photo_id) DO UPDATE SET sig=excluded.sig, ppath=excluded.ppath, spath=excluded.spath, "
         "ssize=excluded.ssize, smtime=excluded.smtime",
         (photo_id, sig, ppath, spath, stat[0] if stat else None, stat[1] if stat else None))


def forget(db: Database, photo_id: int) -> None:
    db.x("DELETE FROM xmp_state WHERE photo_id=?", (photo_id,))


def _wants(db: Database, photo_ids: list[int] | None, every: bool) -> list[Want]:
    """The photos that should have a sidecar (a named face or a favourite) or already have a record; with
    ``every``, all photos (to clean up the sidecars of photos that no longer want one)."""
    cond = ("1=1" if every else
            "(p.favorite=1 OR p.id IN (SELECT f2.photo_id FROM faces f2 JOIN people p2 ON p2.id=f2.person_id "
            "WHERE f2.ignored=0 AND p2.name IS NOT NULL AND p2.name<>'') "
            "OR p.id IN (SELECT photo_id FROM xmp_state))")
    sql = ("SELECT p.id, p.path, p.width, p.height, p.favorite, f.x, f.y, f.w, f.h, pe.name, p.faces_done "
           "FROM photos p "
           "LEFT JOIN faces f ON f.photo_id=p.id AND f.ignored=0 AND f.person_id IS NOT NULL "
           "LEFT JOIN people pe ON pe.id=f.person_id AND pe.name IS NOT NULL AND pe.name<>'' "
           f"WHERE {cond}")
    rows: list = []
    if photo_ids is None:
        rows = db.q(sql + " ORDER BY p.id, f.x")
    else:
        ids = list(dict.fromkeys(photo_ids))
        for i in range(0, len(ids), _CHUNK):
            chunk = ids[i:i + _CHUNK]
            rows += db.q(sql + f" AND p.id IN ({','.join('?' * len(chunk))}) ORDER BY p.id, f.x", chunk)
    out = []
    for pid, grp in groupby(rows, key=lambda r: r[0]):
        grp = list(grp)
        first = grp[0]
        faces = [(r[9], r[5], r[6], r[7], r[8]) for r in grp if r[9] is not None]
        out.append(Want(pid, first[1], first[2] or 0, first[3] or 0, bool(first[4]), faces,
                        done=first[10] == 1))
    return out


def _stem_key(path: str) -> tuple[str, str]:
    folder, name = os.path.split(path)
    return os.path.normcase(folder), os.path.normcase(os.path.splitext(name)[0])


class _Names:
    """Which stems are used by more than one picture file: the library's photos, and any other file in the folder
    with an extension of a picture format. A folder is listed once per instance. With ``clean``, a folder it lists
    also loses the leftover temporary files of ours (``.rulz-*.xmp-part`` older than an hour)."""

    def __init__(self, db: Database, clean: bool = False):
        paths = [r[0] for r in db.q("SELECT path FROM photos")]
        self.lib = Counter(_stem_key(p) for p in paths)
        self.owners = {os.path.normcase(sidecar_path(p)) for p in paths}
        self.clean = clean
        self._folders: dict[str, Counter | None] = {}

    def folder(self, folder: str) -> Counter | None:
        key = os.path.normcase(folder)
        if key not in self._folders:
            try:
                names = os.listdir(folder)
            except OSError:
                self._folders[key] = None
            else:
                if self.clean:
                    _remove_stale_temps(folder, names)
                self._folders[key] = Counter(os.path.normcase(os.path.splitext(n)[0]) for n in names
                                             if os.path.splitext(n)[1].lower() in PICTURE_EXTS)
        return self._folders[key]

    def shared(self, path: str) -> bool:
        key = _stem_key(path)
        if self.lib[key] > 1:
            return True
        stems = self.folder(os.path.dirname(path))
        return stems is not None and stems[key[1]] > 1


def _remove_stale_temps(folder: str, names: list[str]) -> None:
    now = time.time()
    for n in names:
        if n.startswith(".rulz-") and n.endswith(".xmp-part"):
            full = os.path.join(folder, n)
            try:
                st = os.lstat(full)
                if statmod.S_ISREG(st.st_mode) and not _is_link_stat(st) and now - st.st_mtime > STALE_TEMP_SECONDS:
                    os.remove(full)
            except OSError:
                pass


def shared_stem(db: Database, photo_path: str) -> bool:
    """True if another picture file (a library photo, or any file with a photo extension) has the same name
    without the extension."""
    key = _stem_key(photo_path)
    stems = _Names(db).folder(os.path.dirname(photo_path))
    if stems is not None and stems[key[1]] > 1:
        return True
    folder, name = os.path.split(photo_path)
    like = (folder.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + os.sep
            + os.path.splitext(name)[0].replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + ".%")
    same = [r[0] for r in db.q("SELECT path FROM photos WHERE path LIKE ? ESCAPE '\\'", (like,))]
    return sum(1 for p in same if _stem_key(p) == key) > 1


def written_by_us(rec: Record | None, path: str) -> bool:
    """True if the file at ``path`` is exactly what RulZ recorded after its own write (a sidecar that was
    written for it, same size and time): anything else has been changed or made by another program."""
    return (rec is not None and not rec.sig.startswith("foreign:") and rec.spath is not None
            and rec.stat is not None and os.path.normcase(rec.spath) == os.path.normcase(path)
            and stat_of(path) == rec.stat)


def carriable(db: Database, photo_id: int, photo_path: str):
    """``(sidecar path, its size and time)`` of the sidecar that goes along with this photo in Copy to folder:
    written by RulZ for this very photo (the record names this photo's path and sidecar), not changed since, and
    its name not shared. None otherwise."""
    rec = record_of(db, photo_id)
    path = sidecar_path(photo_path)
    if rec is None or rec.ppath != photo_path or not written_by_us(rec, path) or shared_stem(db, photo_path):
        return None
    return path, rec.stat


def rebind(db: Database, photo_id: int, new_photo_path: str | None, new_sidecar_path: str | None) -> None:
    """A photo and its sidecar moved: the record follows them (or is forgotten if the photo left the library)."""
    rec = record_of(db, photo_id)
    if rec is None:
        return
    if new_photo_path is None or new_sidecar_path is None:
        forget(db, photo_id)
        return
    save_record(db, photo_id, rec.sig, new_photo_path, new_sidecar_path, stat_of(new_sidecar_path))


# ---- sync ------------------------------------------------------------------------------------------------------
def _why(e: BaseException) -> str:
    return (getattr(e, "strerror", None) or str(e) or type(e).__name__).rstrip(".")


def _drop_old(rec: Record, names: _Names, res: SidecarResult) -> bool:
    """Remove the sidecar a record names when its photo was renamed or left the library: only if it is still
    exactly what RulZ wrote, and no photo in the library owns that path now. True when nothing is left to retry."""
    if not rec.spath or rec.stat is None or os.path.normcase(rec.spath) in names.owners:
        return True
    if rec.sig.startswith("foreign:") or not os.path.lexists(rec.spath):
        return True
    try:
        if written_by_us(rec, rec.spath):
            remove_checked(rec.spath, rec.stat)
            res.removed += 1
        else:
            res.altered += 1  # another program changed it: not ours to delete any more
    except SidecarChanged:
        res.altered += 1
    except OSError as e:
        res.failed += 1
        res.problems.append((rec.spath, _why(e)))
        return False
    return True


def sync(db: Database, photo_ids: list[int] | None = None, *, force: bool = False, seed: bool = False,
         progress: Progress | None = None, should_stop: Callable[[], bool] | None = None,
         seed_rest_on_stop: Callable[[], bool] | None = None) -> SidecarResult:
    """Bring the sidecars in line with the library: write a photo's sidecar when its names, face boxes, favourite or
    file name changed since the last sync; remove our own sidecar from a photo that no longer has a named face or
    favourite; remove the old sidecar of a photo that was renamed or left the library. ``force`` looks at every
    photo whatever was remembered (and cleans up the sidecars of photos that no longer want one). ``seed`` writes
    nothing: it only remembers the photos that have no record yet as in sync. When stopped, ``seed_rest_on_stop``
    (if it says yes) remembers the photos not reached yet as in sync, so they are written only by the next
    explicit "write all" or when they change. Another program's sidecar is never touched, only counted."""
    res = SidecarResult()
    should_stop = should_stop or (lambda: False)
    recs = records(db)
    names = _Names(db, clean=True)
    pending: list[tuple] = []   # (photo id, sig or None to forget, photo path, sidecar path, stat)

    def flush() -> None:
        if not pending:
            return
        with db.transaction():
            for pid, sig, ppath, spath, st in pending:
                if sig is None:
                    forget(db, pid)
                else:
                    save_record(db, pid, sig, ppath, spath, st)
        pending.clear()

    try:
        if photo_ids is None and not seed:  # photos that left the library, or were renamed
            now = {r[0]: r[1] for r in db.q("SELECT id, path FROM photos")}
            for pid, rec in list(recs.items()):
                if pid in now and (rec.ppath is None or rec.ppath == now[pid]):
                    continue
                if _drop_old(rec, names, res) and pid not in now:
                    pending.append((pid, None, None, None, None))
                    del recs[pid]
        wants = _wants(db, photo_ids, every=force and not seed)
        total = len(wants)
        for n, want in enumerate(wants):
            if should_stop():
                res.stopped = True
                if seed_rest_on_stop is not None and seed_rest_on_stop():
                    # only photos with no sidecar file at all: one that exists may differ from what is wanted
                    for rest in wants[n:]:
                        if (rest.done and rest.wanted() and recs.get(rest.photo_id) is None
                                and not os.path.lexists(sidecar_path(rest.path)) and not names.shared(rest.path)):
                            pending.append((rest.photo_id, rest.signature(), rest.path, sidecar_path(rest.path),
                                            None))
                break
            if progress is not None and n % 25 == 0:
                progress(n, total, f"Writing sidecars… {n + 1:,} of {total:,}")
            res.checked += 1
            rec = recs.get(want.photo_id)
            if not want.done or not os.path.isfile(want.path):
                res.pending += 1  # waiting to be read again, or gone: nothing is written or removed yet
                continue
            shared = names.shared(want.path)
            sig = want.signature() if want.wanted() and not shared else None
            if seed:
                if sig is not None and rec is None and not os.path.lexists(sidecar_path(want.path)):
                    pending.append((want.photo_id, sig, want.path, sidecar_path(want.path), None))
                continue
            _apply(want, sig, shared, rec, force, res, pending)
            if len(pending) >= 200:
                flush()
    finally:
        flush()
    if progress is not None and not res.stopped:
        progress(total, total, f"Writing sidecars… {total:,} of {total:,}")
    return res


def _apply(want: Want, sig: str | None, shared: bool, rec: Record | None, force: bool, res: SidecarResult,
           pending: list) -> None:
    """Write, rewrite or remove one photo's sidecar and queue what to remember. Nothing is queued for a failure,
    so the next sync tries again.

    RulZ rewrites or deletes a sidecar only when its size and time are still what RulZ recorded after writing it;
    any other file there (another program's, or ours after another program edited it) is left alone for good."""
    path = sidecar_path(want.path)
    mine_rec = (rec is not None and rec.spath is not None
                and os.path.normcase(rec.spath) == os.path.normcase(path))
    try:
        exists = os.path.lexists(path)
        st = stat_of(path) if exists else None
        is_mine = bool(exists and st is not None and mine_rec and written_by_us(rec, path))
        if sig is None:  # no sidecar for this photo: nothing to say, or the name is shared
            if shared:
                res.shared += 1
            if is_mine:
                remove_checked(path, st)
                res.removed += 1
            elif mine_rec and exists and not rec.sig.startswith("foreign:") and rec.stat is not None:
                res.altered += 1  # we wrote it, somebody changed it: it stays
            pending.append((want.photo_id, None, None, None, None))
            return
        expect = None
        if not exists:
            if mine_rec and rec.sig == sig and not force:
                res.unchanged += 1  # seeded, or deleted by the user: not brought back until it changes or "write all"
                return
        elif is_mine:
            if rec.sig == sig and not force:
                res.unchanged += 1
                return
            expect = st
        else:  # a file we did not write (or that was changed since): never touched
            if st is None:
                _foreign(want, sig, path, None, mine_rec, rec, res, pending)
                return
            if rec is not None and rec.sig.startswith("foreign:") and mine_rec and rec.stat == st:
                res.unchanged += 1  # already counted
                return
            if _is_what_we_would_write(want, path):  # an exact copy of our own output: adopt it
                pending.append((want.photo_id, sig, want.path, path, st))
                res.unchanged += 1
                return
            _foreign(want, sig, path, st, mine_rec, rec, res, pending)
            return
        if not os.path.isdir(os.path.dirname(want.path)):
            raise OSError("the folder is missing")
        try:
            write_atomic(path, build(want), expect)
        except SidecarChanged:
            _foreign(want, sig, path, stat_of(path), mine_rec, rec, res, pending)
            return
        res.written += 1
        pending.append((want.photo_id, sig, want.path, path, stat_of(path)))
    except OSError as e:
        res.failed += 1
        res.problems.append((path, _why(e)))


def _is_what_we_would_write(want: Want, path: str) -> bool:
    try:
        if os.path.getsize(path) > MAX_SIDECAR:
            return False
        with open(path, "rb") as f:
            return f.read() == build(want).encode("utf-8")
    except OSError:
        return False


def _foreign(want: Want, sig: str, path: str, st, was_ours: bool, rec: Record | None, res: SidecarResult,
             pending: list) -> None:
    """Another program's sidecar is there (or another program changed ours): left alone, and counted once."""
    marker = f"foreign:{sig}"
    if rec is not None and rec.sig.startswith("foreign:") and rec.stat == st:
        res.unchanged += 1
        return
    if was_ours:
        res.altered += 1
        res.problems.append((path, "another program changed this sidecar; left alone"))
    else:
        res.foreign += 1
        res.problems.append((path, "a sidecar from another program is already there; left alone"))
    pending.append((want.photo_id, marker, want.path, path, st))


def remove_ours(db: Database, progress: Progress | None = None,
                should_stop: Callable[[], bool] | None = None) -> SidecarResult:
    """Delete the sidecars RulZ wrote (the files its records name, including the old ones of photos that were
    renamed or left the library) as long as each is still exactly what RulZ wrote; then forget what was written.
    A file another program made or changed stays."""
    res = SidecarResult()
    should_stop = should_stop or (lambda: False)
    todo = [r for r in records(db).values() if r.spath and r.stat is not None and not r.sig.startswith("foreign:")]
    total = len(todo)
    for n, rec in enumerate(todo):
        if should_stop():
            res.stopped = True
            break
        if progress is not None and n % 50 == 0:
            progress(n, total, f"Removing sidecars… {n + 1:,} of {total:,}")
        res.checked += 1
        if not os.path.lexists(rec.spath):
            continue
        try:
            if written_by_us(rec, rec.spath):
                remove_checked(rec.spath, rec.stat)
                res.removed += 1
            else:
                res.altered += 1
        except SidecarChanged:
            res.altered += 1
        except OSError as e:
            res.failed += 1
            res.problems.append((rec.spath, _why(e)))
    if not res.stopped and not res.failed:
        db.x("DELETE FROM xmp_state")
    if progress is not None and not res.stopped:
        progress(total, total, f"Removing sidecars… {total:,} of {total:,}")
    return res
