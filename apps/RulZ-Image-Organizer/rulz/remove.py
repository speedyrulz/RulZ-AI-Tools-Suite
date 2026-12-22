"""Send photos and videos the user picked to the Recycle Bin (no Qt here). Each one goes the guarded way of
rulz/recycle.py; its row, with its names, albums and favourite, goes once the file is proven to be in the bin."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

from . import duplicates, imaging, recycle
from .db import Database
from .duplicates import CHANGED, HELD, SCAN_FIRST, Progress, RemoveResult, send_all


@dataclass(frozen=True)
class Doomed:
    photo_id: int
    path: str        # as the user saw it
    version: tuple   # size, mtime and fingerprint in the library when the user said yes


def requests(db: Database, paths: dict[int, str]) -> list[Doomed]:
    """What to remove, for the photos shown (id -> path). One that is gone from the library is left out."""
    rows = {}
    ids = list(paths)
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        rows.update({r["id"]: r for r in db.q(
            f"SELECT id, size, mtime, fp FROM photos WHERE id IN ({','.join('?' * len(chunk))})", chunk)})
    return [Doomed(i, paths[i], (rows[i]["size"], rows[i]["mtime"], rows[i]["fp"])) for i in ids if i in rows]


def remove_photos(db: Database, doomed: list[Doomed], progress: Progress | None = None,
                  should_stop: Callable[[], bool] | None = None, bins: recycle.Bins | None = None) -> RemoveResult:
    """Send each one to the Recycle Bin. One that can't go safely is skipped and listed; the job ends early when
    ``recycle`` says so."""
    return send_all(db, doomed, lambda d, bins, twins, deleted: _remove_one(db, d, bins, twins, deleted),
                    "Moving to the Recycle Bin…", None, progress, should_stop, bins)


def _remove_one(db: Database, d: Doomed, bins, twins, deleted: list) -> recycle.Recycled:
    def current():
        row = db.one("SELECT id, path, size, mtime, fp FROM photos WHERE id=?", (d.photo_id,))
        same = row is not None and row["path"] == d.path and (row["size"], row["mtime"], row["fp"]) == d.version
        return row if same else None

    row = current()
    if row is None:
        return duplicates.skip(CHANGED)
    if db.one(f"SELECT 1 FROM photos WHERE id=? AND id IN ({recycle.HELD})", (d.photo_id,)):
        return duplicates.skip(HELD)
    for _, other in twins.get(d.photo_id, ()):
        if recycle._same(row["path"], other):
            return duplicates.skip("it is the same file as another photo in your library, seen through a linked folder")

    def verify(photo) -> str | None:
        """The file must still be the one the library shows, not something saved under its name since."""
        st = os.fstat(photo.fileno())
        if st.st_size != row["size"] or abs(st.st_mtime - (row["mtime"] or 0)) > 1 \
                or imaging.fingerprint(photo, row["size"]) != row["fp"]:
            return SCAN_FIRST
        return None

    def on_recycled():
        if current() is None:
            raise RuntimeError("your library just changed")
        deleted.append(db.delete_photos([d.photo_id]))

    return recycle.recycle(db, row["path"], on_recycled, d.photo_id, bins=bins, verify=verify)
