"""Thumbnails: small JPEG files in the data folder, named from the file's key, size and mtime."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .datadir import THUMBS_NAME

THUMB_MAX_SIDE = 320
THUMB_QUALITY = 85


def thumb_name(key: str, size: int | None, mtime_ns: int | None) -> str:
    """File name of the thumbnail of a file as it was when analysed."""
    digest = hashlib.sha256(f"{key}|{size}|{mtime_ns}".encode("utf-8")).hexdigest()
    return digest + ".jpg"


def thumbs_dir(data_dir: str | Path) -> Path:
    return Path(data_dir) / THUMBS_NAME


def thumb_path(data_dir: str | Path, key: str, size: int | None, mtime_ns: int | None) -> Path | None:
    """Path of the thumbnail for a file with this key, size and mtime, or None if there is none."""
    p = thumbs_dir(data_dir) / thumb_name(key, size, mtime_ns)
    return p if p.is_file() else None


def thumbnail_jpeg(rgb: np.ndarray) -> bytes:
    """The thumbnail of an already decoded RGB array as JPEG bytes: longest side at most 320 px
    (never enlarged), quality 85. The one place that makes thumbnail bytes."""
    img = Image.fromarray(rgb, "RGB")
    img.thumbnail((THUMB_MAX_SIDE, THUMB_MAX_SIDE), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=THUMB_QUALITY)
    return buf.getvalue()


def write_thumbnail_bytes(
    data_dir: str | Path, key: str, size: int | None, mtime_ns: int | None, data: bytes
) -> Path:
    """Write thumbnail JPEG bytes to their place in the data folder. Written to a temporary
    file, then moved into place."""
    folder = thumbs_dir(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / thumb_name(key, size, mtime_ns)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix="tmp-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, final)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return final


def write_thumbnail(
    data_dir: str | Path, key: str, size: int | None, mtime_ns: int | None, rgb: np.ndarray
) -> Path:
    """Write the thumbnail from an already decoded RGB array (thumbnail_jpeg, then
    write_thumbnail_bytes)."""
    return write_thumbnail_bytes(data_dir, key, size, mtime_ns, thumbnail_jpeg(rgb))
