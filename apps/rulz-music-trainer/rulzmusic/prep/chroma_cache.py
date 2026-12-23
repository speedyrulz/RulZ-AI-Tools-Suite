"""The training songs' chroma for the memorization check, kept in `<dataset>/.rulz_prep/chroma/` so that a run does not
work it out again for songs that did not change. One file per song and audio source (the mix, or the instrumental stem),
valid for the size and modification time of the file that was read and for this method."""
from __future__ import annotations

import hashlib
import io
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from .store import STORE_DIR, atomic_write

CHROMA_DIR = "chroma"


def _path(dataset: str | Path, rel: str, source: str) -> Path:
    name = hashlib.sha256(f"{source}/{rel}".encode("utf-8", "surrogatepass")).hexdigest()
    return Path(dataset) / STORE_DIR / CHROMA_DIR / f"{name}.npz"


def _meta(rel: str, source: str, stat: tuple[int, int]) -> str:
    from rulzmusic.scores import memorization

    try:
        librosa = version("librosa")
    except PackageNotFoundError:
        librosa = None
    return json.dumps({"path": rel, "source": source, "size": stat[0], "mtime_ns": stat[1], "librosa": librosa,
                       "version": memorization.CHROMA_VERSION, "hop": memorization.CHROMA_HOP_SECONDS,
                       "min_rate": memorization.CQT_MIN_RATE}, sort_keys=True)


def _is_chroma(values: np.ndarray) -> bool:
    return (values.dtype.kind == "f" and values.ndim == 2 and values.shape[0] == 12 and bool(np.isfinite(values).all()))


def load_chroma(dataset: str | Path, rel: str, source: str, stat: tuple[int, int]) -> np.ndarray | None:
    """The cached chroma of the song `rel`, None when there is none for this file (size, mtime_ns) and method."""
    try:
        with np.load(_path(dataset, rel, source), allow_pickle=False) as data:
            if str(data["meta"]) != _meta(rel, source, stat):
                return None
            values = data["chroma"]
    except Exception:  # missing or damaged (zipfile has errors of its own): it is made again
        return None
    return values if _is_chroma(values) else None


def save_chroma(dataset: str | Path, rel: str, source: str, stat: tuple[int, int], values: np.ndarray) -> None:
    """Keep the chroma of a song; `stat` is the (size, mtime_ns) of the file, taken before it was read."""
    values = np.asarray(values)
    if not _is_chroma(values):
        return
    buf = io.BytesIO()
    np.savez(buf, chroma=values, meta=np.array(_meta(rel, source, stat)))
    path = _path(dataset, rel, source)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, buf.getvalue())
