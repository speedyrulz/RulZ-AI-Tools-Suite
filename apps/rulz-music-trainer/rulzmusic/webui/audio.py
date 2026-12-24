"""Audio for the WebUI: duration and waveform peaks (soundfile, with PyAV for what soundfile cannot read, such as
m4a and aac) and the rule for which files the audio route may serve.

Files are addressed as `<root key>/<relative path>`, never by an absolute path from the browser. A root is a folder the
WebUI itself chose to show: the current dataset folder or a run folder (`AudioRoots.add`). A request is served only when
the resolved file lies inside a registered root, its name is an audio extension and no part of its relative path starts
with a dot (hidden files and folders are not part of a dataset, see rulzmusic.runsettings.scan_dataset).
"""
from __future__ import annotations

import hashlib
import math
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ..prep.analysis import UNKNOWN_FRAMES, decoded_seconds
from ..runsettings import AUDIO_EXTS

PEAK_BINS = 400
AUDIO_ROUTE = "/music-audio"


# ----------------------------------------------------------------------------------------------------------------
# Duration and peaks
# ----------------------------------------------------------------------------------------------------------------

def _stamp(path: Path) -> tuple:
    st = path.stat()
    return (str(path), st.st_mtime_ns, st.st_size)


class _Memo:
    """A small least-recently-used dict, safe to use from worker threads."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.data: OrderedDict = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            if key in self.data:
                self.data.move_to_end(key)
                return self.data[key]
        return None

    def put(self, key, value) -> None:
        with self.lock:
            self.data[key] = value
            self.data.move_to_end(key)
            while len(self.data) > self.limit:
                self.data.popitem(last=False)


_durations = _Memo(20_000)  # more than a dataset's songs: they are read in the same order, so a smaller one never hits
_peaks = _Memo(1024)  # more than a run's samples, for the same reason (about 50 KB each)


def _duration_av(path: Path) -> float:
    import av

    with av.open(str(path)) as container:
        if container.duration:
            return container.duration / av.time_base
        stream = container.streams.audio[0]
        return float(stream.duration * stream.time_base) if stream.duration else 0.0


def duration_seconds(path: str | Path) -> float:
    """Length of an audio file in seconds, 0.0 when it cannot be read. Memoised by path, size and mtime."""
    path = Path(path)
    try:
        key = _stamp(path)
    except OSError:
        return 0.0
    hit = _durations.get(key)
    if hit is not None:
        return hit
    seconds = 0.0
    try:
        import soundfile as sf

        info = sf.info(str(path))
        if info.frames >= UNKNOWN_FRAMES:
            seconds = decoded_seconds(path)
        else:
            seconds = info.frames / info.samplerate if info.samplerate else 0.0
    except Exception:  # noqa: BLE001 - soundfile cannot read m4a / aac / opus-in-mp4 and others: PyAV does
        try:
            seconds = _duration_av(path)
        except OSError:  # locked or offline just now: not remembered
            return 0.0
        except Exception:  # noqa: BLE001
            seconds = 0.0
    _durations.put(key, seconds)
    return seconds


def _peaks_soundfile(path: Path, bins: int) -> tuple[np.ndarray, np.ndarray, float]:
    import soundfile as sf

    with sf.SoundFile(str(path)) as f:
        frames, rate = f.frames, f.samplerate
        if frames <= 0 or frames >= UNKNOWN_FRAMES:  # PyAV then counts them
            raise ValueError("empty audio, or no stored length")
        block = max(1, math.ceil(frames / bins))
        lo, hi = [], []
        # 16-bit files are read as they are: the same values as float32 gives, without converting every sample
        dtype, full = ("int16", 32768.0) if f.subtype == "PCM_16" else ("float32", 1.0)
        for _ in range(bins):
            data = f.read(block, dtype=dtype, always_2d=True)
            if data.shape[0] == 0:
                break
            lo.append(float(data.min()) / full)
            hi.append(float(data.max()) / full)
    return np.array(lo), np.array(hi), frames / rate


def _peaks_av(path: Path, bins: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Per-frame min and max of the decoded audio, re-binned to `bins` bins by sample position."""
    import av

    mins, maxs, sizes = [], [], []
    rate = 0
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        rate = stream.rate or 0
        for frame in container.decode(stream):
            arr = frame.to_ndarray()
            if arr.dtype.kind in "iu":
                arr = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
            if arr.size == 0:
                continue
            mins.append(float(arr.min()))
            maxs.append(float(arr.max()))
            sizes.append(frame.samples)
    if not sizes:
        raise ValueError("no audio decoded")
    total = sum(sizes)
    edges = np.cumsum(sizes) - np.array(sizes) / 2.0  # the middle of each frame
    which = np.minimum((edges / total * bins).astype(int), bins - 1)
    lo = np.zeros(bins)
    hi = np.zeros(bins)
    seen = np.zeros(bins, dtype=bool)
    for i, b in enumerate(which):
        lo[b] = mins[i] if not seen[b] else min(lo[b], mins[i])
        hi[b] = maxs[i] if not seen[b] else max(hi[b], maxs[i])
        seen[b] = True
    return lo[seen], hi[seen], total / rate if rate else 0.0


def compute_peaks(path: str | Path, bins: int = PEAK_BINS) -> dict:
    """`{"peaks": [[min, max], ...], "duration": seconds}` with up to `bins` pairs (fewer for a very short file),
    scaled so the loudest sample is 1.0. Memoised by path, size and mtime. Raises ValueError for a missing or
    unreadable file ("File missing: ..." or "Could not read ...").
    Slow for a long file: call it from a worker thread (nicegui `run.io_bound`)."""
    path = Path(path)
    try:
        key = _stamp(path) + (bins,)
    except FileNotFoundError as e:
        raise ValueError(f"File missing: {path.name}") from e
    except OSError as e:
        raise ValueError(f"Could not read {path.name}: {e.strerror or type(e).__name__}") from e
    hit = _peaks.get(key)
    if hit is not None:
        return hit
    try:
        lo, hi, seconds = _peaks_soundfile(path, bins)
    except Exception:  # noqa: BLE001
        try:
            lo, hi, seconds = _peaks_av(path, bins)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"cannot read audio from {path.name}: {e}") from e
    scale = max(float(np.abs(lo).max()), float(np.abs(hi).max()), 1e-9)
    result = {"peaks": [[round(float(a) / scale, 3), round(float(b) / scale, 3)] for a, b in zip(lo, hi)],
              "duration": round(float(seconds), 3)}
    _peaks.put(key, result)
    return result


# ----------------------------------------------------------------------------------------------------------------
# Which files the audio route serves
# ----------------------------------------------------------------------------------------------------------------

def root_key(folder: str | Path) -> str:
    return hashlib.sha1(str(Path(folder).resolve()).encode("utf-8")).hexdigest()[:12]


class AudioRoots:
    """The folders the audio route may serve from."""

    def __init__(self) -> None:
        self._roots: dict[str, Path] = {}
        self._lock = threading.Lock()

    def add(self, folder: str | Path) -> str:
        resolved = Path(folder).resolve()
        key = root_key(resolved)
        with self._lock:
            self._roots[key] = resolved
        return key

    def clear(self) -> None:
        with self._lock:
            self._roots.clear()

    def resolve(self, key: str, rel: str) -> Path | None:
        """The audio file `rel` under the root `key`, or None for anything else: an unknown root, a path that leaves
        the root (".." or an absolute path), a hidden file or folder, a file that is not an audio file."""
        with self._lock:
            root = self._roots.get(key)
        if root is None or not rel or "\x00" in rel:
            return None
        rel_path = Path(rel.replace("\\", "/"))
        if rel_path.is_absolute() or rel_path.drive or any(part in ("", ".", "..") or part.startswith(".")
                                                         for part in rel_path.parts):
            return None
        if rel_path.suffix.lower() not in AUDIO_EXTS:
            return None
        try:
            target = (root / rel_path).resolve()
            target.relative_to(root)
        except (ValueError, OSError):
            return None
        return target if target.is_file() else None

    def url(self, folder: str | Path, file: str | Path) -> str:
        """The route URL of `file` under the registered root `folder` (registers the folder)."""
        from urllib.parse import quote

        key = self.add(folder)
        rel = Path(file).resolve().relative_to(Path(folder).resolve()).as_posix()
        return f"{AUDIO_ROUTE}/{key}/{quote(rel)}"


ROOTS = AudioRoots()
