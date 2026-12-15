"""XMP sidecars: a small ``<photo name>.xmp`` next to a photo with the names of the people in it, so Lightroom,
digiKam and other programs can read them (no Qt here; the UI runs it on a background thread).

Only separate ``.xmp`` files are ever written: never the photo itself. A sidecar is ours when its
``xmp:CreatorTool`` starts with "RulZ Image Organizer"; one without that marker (another program wrote it) is
never changed or deleted. Files are written under a temporary name in the same folder and then renamed over the
old sidecar, so a reader never sees half a file.

What was written for each photo is remembered as a short fingerprint (table ``xmp_state``), so a sync only
touches the photos whose names, face boxes, favourite or file name changed since: after any edit (a merge, an
undo, a scan that named a face) ``sync`` finds exactly the photos that need a new sidecar.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from itertools import groupby
from typing import Callable
from xml.sax.saxutils import escape, quoteattr

from . import config
from .db import Database

Progress = Callable[[int, int, str], None]

SETTING = "xmp_sidecars"          # "1" when sidecars are on
MARKER = "RulZ Image Organizer"   # what CreatorTool starts with in a sidecar this app wrote
FORMAT = "1"                      # part of every fingerprint: change it to make every sidecar be written again
_NS_X = "adobe:ns:meta/"
_MARKER_RE = re.compile(rb"CreatorTool(?:>|=\")\s*" + re.escape(MARKER.encode()))


def enabled(db: Database) -> bool:
    return db.get_setting(SETTING, "0") == "1"


def creator_tool() -> str:
    return f"{MARKER} {config.APP_VERSION}"


def sidecar_path(photo_path: str) -> str:
    """``D:\\Pics\\a.jpg`` -> ``D:\\Pics\\a.xmp`` (Lightroom's naming)."""
    return os.path.splitext(photo_path)[0] + ".xmp"


def is_ours(path: str) -> bool | None:
    """True if the sidecar at ``path`` carries our marker; False if another program wrote it (or it has none);
    None if it can't be read."""
    try:
        with open(path, "rb") as f:
            head = f.read(131072)
    except OSError:
        return None
    return _MARKER_RE.search(head) is not None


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
        '    xmlns:xmp="http://ns.adobe.com/xap/1.0/"',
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


def write_atomic(path: str, text: str) -> None:
    """Write ``text`` to ``path`` through a temporary file in the same folder, renamed over it when complete."""
    folder, name = os.path.split(path)
    tmp = os.path.join(folder, f".{name}.rulz-part")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


@dataclass
class SidecarResult:
    written: int = 0
    removed: int = 0
    foreign: int = 0                # photos whose sidecar came from another program: left alone
    unchanged: int = 0
    checked: int = 0
    problems: list[tuple[str, str]] = field(default_factory=list)   # (path, what happened)
    failed: int = 0
    stopped: bool = False

    @property
    def changed(self) -> bool:
        return bool(self.written or self.removed)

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
        if self.failed:
            parts.append(f"{self.failed:,} could not be written")
        if not parts:
            parts.append("Sidecars are up to date")
        if self.stopped:
            parts.append("stopped early")
        return " · ".join(parts)


_CHUNK = 500


def _wants(db: Database, photo_ids: list[int] | None) -> list[Want]:
    """The photos that should have a sidecar (a named face or a favourite), or already have a state row."""
    sql = ("SELECT p.id, p.path, p.width, p.height, p.favorite, f.x, f.y, f.w, f.h, pe.name "
           "FROM photos p "
           "LEFT JOIN faces f ON f.photo_id=p.id AND f.ignored=0 AND f.person_id IS NOT NULL "
           "LEFT JOIN people pe ON pe.id=f.person_id AND pe.name IS NOT NULL AND pe.name<>'' "
           "WHERE (p.favorite=1 OR p.id IN (SELECT f2.photo_id FROM faces f2 JOIN people p2 ON p2.id=f2.person_id "
           "WHERE f2.ignored=0 AND p2.name IS NOT NULL AND p2.name<>'') "
           "OR p.id IN (SELECT photo_id FROM xmp_state))")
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
        out.append(Want(pid, first[1], first[2] or 0, first[3] or 0, bool(first[4]), faces))
    return out


def sync(db: Database, photo_ids: list[int] | None = None, *, force: bool = False, seed: bool = False,
         progress: Progress | None = None, should_stop: Callable[[], bool] | None = None) -> SidecarResult:
    """Bring the sidecars in line with the library: write a photo's sidecar when its names, face boxes, favourite
    or file name changed since the last sync, remove our own sidecar from a photo that no longer has a named face
    or favourite. ``force`` ignores what was remembered and looks at every photo. ``seed`` writes nothing: it
    only remembers the photos that have no state yet as in sync (used when sidecars are turned on and the user
    wants only later changes written). Another program's sidecar is never touched, only counted."""
    res = SidecarResult()
    should_stop = should_stop or (lambda: False)
    if photo_ids is None:  # photos that left the library
        db.x("DELETE FROM xmp_state WHERE photo_id NOT IN (SELECT id FROM photos)")
    state = {} if force and not seed else dict(db.q("SELECT photo_id, sig FROM xmp_state"))
    wants = _wants(db, photo_ids)
    total = len(wants)
    pending: list[tuple[int, str | None]] = []   # (photo id, new state or None to forget)

    def flush() -> None:
        if not pending:
            return
        with db.transaction():
            for pid, sig in pending:
                if sig is None:
                    db.x("DELETE FROM xmp_state WHERE photo_id=?", (pid,))
                else:
                    db.x("INSERT INTO xmp_state(photo_id, sig) VALUES(?,?) "
                         "ON CONFLICT(photo_id) DO UPDATE SET sig=excluded.sig", (pid, sig))
        pending.clear()

    try:
        for n, want in enumerate(wants):
            if should_stop():
                res.stopped = True
                break
            if progress is not None and n % 25 == 0:
                progress(n, total, f"Writing sidecars… {n + 1:,} of {total:,}")
            res.checked += 1
            sig = want.signature() if want.wanted() else None
            old = state.get(want.photo_id)
            if seed:
                if old is None and sig is not None:
                    pending.append((want.photo_id, sig))
                continue
            if sig is not None and old is not None and old.split(":", 1)[-1] == sig:
                res.unchanged += 1
                continue
            _apply(want, sig, res, pending)
            if len(pending) >= 200:
                flush()
    finally:
        flush()
    if progress is not None and not res.stopped:
        progress(total, total, f"Writing sidecars… {total:,} of {total:,}")
    return res


def _apply(want: Want, sig: str | None, res: SidecarResult, pending: list) -> None:
    """Write, rewrite or remove one photo's sidecar. The state is remembered with the outcome: a fingerprint when it
    was written, ``foreign:<fingerprint>`` when another program's sidecar is there, ``fail:<fingerprint>`` when it
    could not be written (tried again when something changes, or by "write all")."""
    path = sidecar_path(want.path)
    exists = os.path.lexists(path)
    try:
        if sig is None:  # nothing to say about this photo any more
            if exists and is_ours(path):
                os.remove(path)
                res.removed += 1
            pending.append((want.photo_id, None))
            return
        if exists:
            ours = is_ours(path)
            if ours is None:
                raise OSError("the existing sidecar can't be read")
            if not ours:
                res.foreign += 1
                res.problems.append((path, "a sidecar from another program is already there; left alone"))
                pending.append((want.photo_id, f"foreign:{sig}"))
                return
        if not os.path.isdir(os.path.dirname(want.path)):
            raise OSError("the folder is missing")
        write_atomic(path, build(want))
        res.written += 1
        pending.append((want.photo_id, sig))
    except OSError as e:
        res.failed += 1
        res.problems.append((path, _why(e)))
        pending.append((want.photo_id, f"fail:{sig}" if sig is not None else None))


def remove_ours(db: Database, progress: Progress | None = None,
                should_stop: Callable[[], bool] | None = None) -> SidecarResult:
    """Delete every sidecar this app wrote (one with our marker) next to the library's photos, and forget what was
    written. Other programs' sidecars stay."""
    res = SidecarResult()
    should_stop = should_stop or (lambda: False)
    rows = db.q("SELECT id, path FROM photos ORDER BY id")
    total = len(rows)
    seen: set[str] = set()
    for n, r in enumerate(rows):
        if should_stop():
            res.stopped = True
            break
        if progress is not None and n % 50 == 0:
            progress(n, total, f"Removing sidecars… {n + 1:,} of {total:,}")
        path = sidecar_path(r["path"])
        key = os.path.normcase(path)
        if key in seen:
            continue
        seen.add(key)
        res.checked += 1
        if not os.path.lexists(path) or not is_ours(path):
            continue
        try:
            os.remove(path)
            res.removed += 1
        except OSError as e:
            res.failed += 1
            res.problems.append((path, _why(e)))
    if not res.stopped:
        db.x("DELETE FROM xmp_state")
    if progress is not None and not res.stopped:
        progress(total, total, f"Removing sidecars… {total:,} of {total:,}")
    return res


def _why(e: BaseException) -> str:
    return (getattr(e, "strerror", None) or str(e) or type(e).__name__).rstrip(".")
