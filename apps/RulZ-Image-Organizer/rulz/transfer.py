"""Copy or move photos to a folder on the PC (no Qt here; ``ui/worker.py`` runs it on a background thread).

Nothing is ever overwritten: a name that is taken gets " (2)", " (3)" ... and the final name is claimed with
a rename, which fails when the target exists. A copy is written under a temporary name first, so a file
at its final name is always complete. The library is only touched after a file operation succeeded.
"""
from __future__ import annotations

import filecmp
import os
import shutil
from dataclasses import dataclass, field
from typing import Callable

from . import xmp
from .db import Database

Progress = Callable[[int, int, str], None]


@dataclass
class TransferResult:
    copied: int = 0
    moved: int = 0
    skipped: int = 0                # photos left as they were (missing, same folder, failed)
    problems: list[tuple[str, str]] = field(default_factory=list)  # (path, what happened)
    deleted_photos: list[int] = field(default_factory=list)       # moved out of RulZ: ids for ``rewritten``
    deleted_faces: list[int] = field(default_factory=list)
    sidecars: int = 0               # XMP sidecars of ours that went along with their photos
    sidecars_left: int = 0          # sidecars of ours that could not go along and stayed where they were
    stopped: bool = False
    total: int = 0
    keep_originals: bool = True

    def summary(self) -> str:
        def photos(n: int) -> str:
            return f"{n:,} photo{'s' if n != 1 else ''}"

        parts = []
        if self.moved:
            parts.append(f"{photos(self.moved)} moved")
        if self.copied:
            parts.append(f"{photos(self.copied)} copied")
        if not parts:
            parts.append("No photos copied" if self.keep_originals else "No photos moved")
        if self.skipped:
            parts.append(f"{self.skipped:,} skipped")
        if self.sidecars_left:
            parts.append(f"{self.sidecars_left:,} sidecar{'s' if self.sidecars_left != 1 else ''} left behind")
        if self.stopped:
            parts.append("stopped early")
        return " · ".join(parts)


def _norm(path: str) -> str:
    """The path with links, junctions and mapped drives resolved where Windows can, and case folded: two spellings
    of one folder compare equal."""
    return os.path.normcase(os.path.realpath(path))


def _same_drive(a: str, b: str) -> bool:
    return os.path.normcase(os.path.splitdrive(os.path.abspath(a))[0]) == \
        os.path.normcase(os.path.splitdrive(os.path.abspath(b))[0])


def _library_folder(db: Database, dest: str):
    """(folder row, [path parts below it]) of the library folder that holds ``dest``, or None. Library
    folders never nest, so there is at most one."""
    norm = _norm(dest)
    for row in db.folders():
        root = _norm(row["path"])
        if norm == root:
            return row, []
        prefix = root.rstrip("\\/") + os.sep
        if norm.startswith(prefix):
            rest = os.path.realpath(dest)[len(os.path.realpath(row["path"]).rstrip("\\/")) + 1:]
            return row, [p for p in rest.replace("/", os.sep).split(os.sep) if p]
    return None


def inside_library(db: Database, dest: str) -> bool:
    """True if ``dest`` is a library folder or inside one (the scan afterwards will see what lands there)."""
    return _library_folder(db, dest) is not None


def _scan_view(row, parts: list[str]) -> tuple[int, str] | None:
    """(library folder id, the destination spelled exactly as the scanner will yield it), or None when the
    scan won't look there: a hidden ($ or .) folder, a link, or a folder that isn't there."""
    cur = row["path"]
    for part in parts:
        if part.startswith(".") or part.startswith("$"):
            return None
        real = None
        try:
            with os.scandir(cur) as it:
                for e in it:
                    if e.name.lower() == part.lower() and e.is_dir(follow_symlinks=False):
                        real = e.name
                        break
        except OSError:
            return None
        if real is None:
            return None
        cur = os.path.join(cur, real)
    return row["id"], cur


def _claim(src: str, final: str) -> None:
    """Rename ``src`` to ``final``; raises FileExistsError when ``final`` exists (never overwrites)."""
    if os.name == "nt":
        os.rename(src, final)  # fails if the target exists
    else:  # a POSIX rename would replace it
        os.link(src, final)
        os.unlink(src)


def _candidates(name: str):
    yield name
    base, ext = os.path.splitext(name)
    n = 2
    while True:
        yield f"{base} ({n}){ext}"
        n += 1


def _temp_name(dest: str, name: str) -> str:
    n = 0
    while True:
        tmp = os.path.join(dest, f".{name}.rulz-part" if n == 0 else f".{name}.{n}.rulz-part")
        if not os.path.lexists(tmp):
            return tmp
        n += 1


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _copy_in(src: str, dest: str, name: str, taken: set[str], with_sidecar: bool = False) -> str:
    """Copy ``src`` into ``dest`` under a free name; returns the final path. The copy is complete (same
    size) before it gets its name; on any failure nothing is left behind."""
    size = os.path.getsize(src)
    tmp = _temp_name(dest, name)
    try:
        shutil.copy2(src, tmp)
        if os.path.getsize(tmp) != size:
            raise OSError("the copy came out a different size than the original")
        return _take_name(tmp, dest, name, taken, with_sidecar)
    except BaseException:
        _remove_quietly(tmp)
        raise


def _take_name(src: str, dest: str, name: str, taken: set[str], with_sidecar: bool = False) -> str:
    """Rename ``src`` to the first free name like ``name``; returns the final path. ``with_sidecar``: the photo's
    XMP sidecar goes along, so the name must leave ``<name without extension>.xmp`` free as well (photo and sidecar
    always get the same new name)."""
    for cand in _candidates(name):
        if cand.lower() in taken:
            continue
        stem = os.path.splitext(cand)[0]
        sc = stem + ".xmp"
        # No photo is ever placed where an .xmp of that name already is (it would be read as that photo's
        # sidecar), and a photo that carries its sidecar needs the name to itself.
        if sc.lower() in taken or os.path.lexists(os.path.join(dest, sc)):
            continue
        if with_sidecar and any(n != cand.lower() and os.path.splitext(n)[0] == stem.lower()
                                and os.path.splitext(n)[1] in xmp.PICTURE_EXTS for n in taken):
            continue
        final = os.path.join(dest, cand)
        try:
            _claim(src, final)
        except FileExistsError:
            taken.add(cand.lower())
            continue
        taken.add(cand.lower())
        return final
    raise OSError("no free name")  # unreachable


def transfer_photos(db: Database, photo_ids: list[int], dest_dir: str, keep_originals: bool,
                    progress: Progress | None = None,
                    should_stop: Callable[[], bool] | None = None,
                    expected_paths: dict[int, str] | None = None) -> TransferResult:
    """Copy (``keep_originals``) or move the photos to ``dest_dir``.

    A move into a library folder keeps the photo's row (faces, names, AI tags); a move anywhere else takes
    the photo out of the library. A copy never touches the library: a scan afterwards finds it.
    ``expected_paths`` (photo id -> the path the user saw) skips a photo whose id now names another file:
    a scan can delete photos and hand their ids to new ones while the dialog is open.
    """
    res = TransferResult(keep_originals=keep_originals)
    should_stop = should_stop or (lambda: False)
    ids = list(dict.fromkeys(photo_ids))
    res.total = len(ids)
    dest_dir = os.path.abspath(dest_dir)
    try:
        os.makedirs(dest_dir, exist_ok=True)
        taken = {n.lower() for n in os.listdir(dest_dir)}
    except OSError as e:
        res.skipped = len(ids)
        res.problems.append((dest_dir, f"the folder can't be used ({_why(e)})"))
        return res
    dest_norm = _norm(dest_dir)
    # Names a stale row already has there (a file that was deleted but not scanned yet) must not be reused.
    for r in db.q("SELECT path FROM photos"):
        if _norm(os.path.dirname(r["path"])) == dest_norm:
            taken.add(os.path.basename(r["path"]).lower())
    target = None  # where a move keeps the row: (folder id, folder path as scanned)
    if not keep_originals:
        located = _library_folder(db, dest_dir)
        if located is not None:
            target = _scan_view(*located)

    verb = "Copying" if keep_originals else "Moving"
    for n, pid in enumerate(ids):
        if should_stop():
            res.stopped = True
            res.skipped += len(ids) - n
            break
        if progress is not None:
            progress(n, len(ids), f"{verb} photos… {n + 1:,} of {len(ids):,}")
        row = db.one("SELECT id, path FROM photos WHERE id=?", (pid,))
        if row is None:
            res.skipped += 1
            res.problems.append((f"photo {pid}", "it is no longer in your library"))
            continue
        src = row["path"]
        name = os.path.basename(src)
        seen = (expected_paths or {}).get(pid)
        if seen is not None and seen != src:
            res.skipped += 1
            res.problems.append((seen, "it changed in your library while you were choosing the folder"))
            continue
        if not os.path.isfile(src):
            res.skipped += 1
            res.problems.append((src, "the file is missing"))
            continue
        if not keep_originals and _norm(os.path.dirname(src)) == dest_norm:
            res.skipped += 1
            res.problems.append((src, "it is already in that folder"))
            continue
        try:
            _one(db, res, row, src, name, dest_dir, keep_originals, target, taken)
        except Exception as e:  # this photo stays as it was; the rest carry on
            res.skipped += 1
            res.problems.append((src, _why(e)))
    if progress is not None and not res.stopped:
        progress(len(ids), len(ids), f"{verb} photos… {len(ids):,} of {len(ids):,}")
    if res.deleted_photos:
        db.cleanup_people()
    return res


def _why(e: BaseException) -> str:
    return (getattr(e, "strerror", None) or str(e) or type(e).__name__).rstrip(".")


def _one(db: Database, res: TransferResult, row, src: str, name: str, dest_dir: str, keep: bool,
         target, taken: set[str]) -> None:
    # The sidecar goes along only if it is ours, was written for this very photo and is unchanged; its new name
    # is picked together with the photo's, so the two always match.
    sc = xmp.carriable(db, row["id"], src)
    if sc is None:
        _note_left(db, res, src)
    if keep:
        final = _copy_in(src, dest_dir, name, taken, sc is not None)
        _carry_sidecar(db, res, row, sc, final, taken, move=False, target=None)
        res.copied += 1
        return
    # A move into a library folder must update the photo's row: the scan only recognizes a move inside one
    # library folder, so a row left on the old path would be dropped with its names. So the file and the
    # row change together, and when the row can't be updated the file goes back (or the copy is removed).
    if _same_drive(src, dest_dir):
        final = _take_name(src, dest_dir, name, taken, sc is not None)
        if target is not None:
            try:
                _point_row(db, row, target, final)
            except Exception as e:
                try:
                    _claim(final, src)
                except OSError:
                    res.moved += 1
                    res.problems.append((src, f"moved to {final}, but your library could not be updated "
                                              f"({_why(e)}): the next scan finds it as a new photo"))
                    return
                res.skipped += 1
                res.problems.append((src, f"left where it was: your library could not be updated ({_why(e)})"))
                return
        _carry_sidecar(db, res, row, sc, final, taken, move=True, target=target)
        res.moved += 1
    else:
        final = _copy_in(src, dest_dir, name, taken, sc is not None)
        # The original goes only once the copy reads back the same byte for byte (a flaky drive can write
        # a copy of the right size with wrong contents). A copy that doesn't match is removed again.
        try:
            same = filecmp.cmp(src, final, shallow=False)
            why = "the copy does not match the original"
        except OSError as e:
            same, why = False, f"the copy could not be checked ({_why(e)})"
        if not same:
            _remove_quietly(final)
            res.skipped += 1
            res.problems.append((src, f"not moved: {why}"))
            return
        old = None
        if target is not None:
            try:
                old = _point_row(db, row, target, final)
            except Exception as e:
                _remove_quietly(final)
                res.skipped += 1
                res.problems.append((src, f"left where it was: your library could not be updated ({_why(e)})"))
                return
        try:
            os.remove(src)
        except OSError as e:
            if old is not None:
                try:  # both files stay: the row goes back to the original, the copy is a new photo
                    db.x("UPDATE photos SET path=?, folder_id=?, mtime=?, size=? WHERE id=?", old)
                except Exception:
                    pass  # the row is on the copy, which exists: the original becomes a new photo
            _carry_sidecar(db, res, row, sc, final, taken, move=False, target=None)
            res.copied += 1
            res.problems.append((src, f"copied, but the original could not be removed ({_why(e)})"))
            return
        _carry_sidecar(db, res, row, sc, final, taken, move=True, target=target)
        res.moved += 1
    if target is None:
        # Moved out of the library. If this fails, the row points at a file that's gone and the next scan
        # removes it, which is the same outcome.
        try:
            photos, faces = db.delete_photos([row["id"]])
            res.deleted_photos += photos
            res.deleted_faces += faces
        except Exception as e:
            res.problems.append((src, f"moved, but your library could not be updated yet ({_why(e)}); "
                                      "the next scan removes it"))


def _note_left(db: Database, res: TransferResult, src: str) -> None:
    """A sidecar of ours sits next to the photo but can't go along (not written for this photo, changed since, or
    its name is shared): it stays where it is, and the summary says so."""
    sc = xmp.sidecar_path(src)
    if os.path.isfile(sc) and (xmp.is_ours(sc) or xmp.written_by_us(_record_for(db, src), sc)):
        res.sidecars_left += 1


def _record_for(db: Database, src: str):
    row = db.one("SELECT id FROM photos WHERE path=?", (src,))
    return xmp.record_of(db, row["id"]) if row else None


def _carry_sidecar(db: Database, res: TransferResult, row, sc, final: str, taken: set[str],
                   move: bool, target) -> None:
    """Copy the photo's sidecar ``sc`` = (path, size and time RulZ recorded) next to ``final``, under the name that
    was kept free for it. A move takes the old one away (only if it is still unchanged) and moves the record along
    (or forgets it when the photo leaves the library); a copy leaves the original's record alone."""
    if sc is None:
        return
    sc_path, expect = sc
    sc_dest = xmp.sidecar_path(final)
    sc_name = os.path.basename(sc_dest)
    if xmp.stat_of(sc_path) != expect:  # changed since it was checked
        res.sidecars_left += 1
        return
    try:
        tmp = _temp_name(os.path.dirname(sc_dest), sc_name)
        try:
            shutil.copy2(sc_path, tmp)
            _claim(tmp, sc_dest)
        except BaseException:
            _remove_quietly(tmp)
            raise
    except OSError:
        res.sidecars_left += 1
        return
    taken.add(sc_name.lower())
    if xmp.stat_of(sc_path) != expect:  # changed while it was copied: the copy may not match; keep the original
        _remove_quietly(sc_dest)
        taken.discard(sc_name.lower())
        res.sidecars_left += 1
        return
    res.sidecars += 1
    if move:
        _remove_quietly(sc_path)
        try:
            if target is not None:
                placed = os.path.join(target[1], os.path.basename(final))
                xmp.rebind(db, row["id"], placed, xmp.sidecar_path(placed))
            else:
                xmp.forget(db, row["id"])
        except Exception:
            pass  # the next sync sorts the record out


def _point_row(db: Database, row, target, final: str) -> tuple:
    """Point the photo's row at ``final``, spelled as the next scan will see it so it counts as unchanged.
    Returns the old values, in the same UPDATE's parameter order, to put them back."""
    old = db.one("SELECT path, folder_id, mtime, size FROM photos WHERE id=?", (row["id"],))
    placed = os.path.join(target[1], os.path.basename(final))
    st = os.stat(final)
    db.x("UPDATE photos SET path=?, folder_id=?, mtime=?, size=? WHERE id=?",
         (placed, target[0], st.st_mtime, st.st_size, row["id"]))
    return (old["path"], old["folder_id"], old["mtime"], old["size"], row["id"])
