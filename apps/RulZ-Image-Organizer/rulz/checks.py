"""Is a photo's library row still about the file on disk? Shared by the exports and the XMP sidecars: both pass on
what the library knows about a photo (its faces, names, size), which must not be used for a file that changed
since the scan read it (no Qt here)."""
from __future__ import annotations

import os
import stat as statmod

# Reasons, as the summaries count them
MISSING = "file missing"
CHANGED = "changed since the last scan"
UNREADABLE = "couldn't be read at the last scan"


def stale_reason(path: str, size, mtime, faces_done, error) -> tuple[str, str] | None:
    """``(reason, what to say about the file)`` when the row can't be trusted for the file at ``path``, else None.

    The file must be there; its size and time must be what the scan saw (the scan's own rule: the same size and a
    time within a second, so a scan always clears this); its faces must be read from it (``faces_done`` 1); and
    the read must not have failed (``error``: a failed re-read keeps the faces of the old file)."""
    try:
        st = os.stat(path)
    except OSError:
        return MISSING, "the file is missing"
    if not statmod.S_ISREG(st.st_mode):
        return MISSING, "the file is missing"
    if faces_done != 1 or size is None or mtime is None or st.st_size != size or abs(st.st_mtime - mtime) > 1:
        return CHANGED, "it changed since the last scan: scan first"
    if error:
        return UNREADABLE, "it couldn't be read at the last scan"
    return None


def row_reason(row) -> tuple[str, str] | None:
    """``stale_reason`` for a row with path, size, mtime, faces_done and error."""
    return stale_reason(row["path"], row["size"], row["mtime"], row["faces_done"], row["error"])
