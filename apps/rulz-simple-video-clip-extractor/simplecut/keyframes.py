"""A video's keyframe scan (probe.scan_keyframes), kept on disk like its scene cuts and its sound (npzcache.py): the
scan reads the whole file, so a video that is opened again would wait for it again.

A lossless cut is worked out from these numbers. So they are stored exactly as found, and only when the scan got to
the end of the video; they count for the same file (size and date) and the same ffprobe alone.
"""
from __future__ import annotations

import os
import shutil

import numpy as np

from .npzcache import cache_dir, cache_path, clean_dir, load_npz, save_npz
from .probe import KeyframeTimes, VideoInfo, avi_reordered, needs_clock_check

KEYFRAME_VERSION = 1    # raise it when the scan finds something else than before
END_SLACK = 1.0         # seconds (or three frames): how far before its end a video's last frame may be

_ARRAYS = ("key_pts", "key_dts", "hidden", "cut_pts", "cut_at", "one", "how")


def keyframes_dir() -> str:
    return cache_dir("keyframes")


def keyframes_path(video: str) -> str:
    return cache_path(keyframes_dir(), video)


def _how(info: VideoInfo) -> str:
    """How the file is scanned, and by which ffprobe: another version may see other times. "" when that can't be
    told."""
    exe = shutil.which("ffprobe")
    try:
        st = os.stat(exe) if exe else None
    except OSError:
        st = None
    return f"{needs_clock_check(info)} {avi_reordered(info)} {st.st_size} {st.st_mtime_ns} {exe}" if st else ""


def _worth_keeping(info: VideoInfo, found: KeyframeTimes) -> bool:
    """Not a scan that may have missed something, which the next one would find: ffprobe doesn't say when a drive
    or the network failed half way, its list is just shorter. Joined recordings have no clock that tells the end. In
    an H.264 or HEVC AVI ffmpeg finds the open GOPs, and not whether it could."""
    if found.last_pts is None or found.clock_jumps or avi_reordered(info) in ("h264", "hevc"):
        return False
    return info.duration > 0 and found.last_pts >= info.end_time - max(END_SLACK, 3 * info.frame_duration)


def save_keyframes(info: VideoInfo, kfs: list[float], found: KeyframeTimes, stamp: tuple[int, float] | None) -> bool:
    """Keep what the scan of this video found. info: as probe_streams() gave it. stamp: the file's size and date when
    the scan began. False when nothing was written."""
    how = _how(info)
    if not how or stamp is None or not _worth_keeping(info, found):
        return False
    one = [found.hidden_end, found.last_pts, found.min_gap, float(found.steady_clock)]
    lists = {"key_pts": list(found), "key_dts": list(found.values()), "hidden": list(found.keys() - set(kfs)),
             "cut_pts": list(found.open_cuts), "cut_at": list(found.open_cuts.values()),
             "one": [np.nan if v is None else v for v in one]}
    return save_npz(keyframes_path(info.path), info.path, KEYFRAME_VERSION,
                    {**{k: np.array(v, dtype=np.float64) for k, v in lists.items()}, "how": np.array(how)}, stamp)


def load_keyframes(info: VideoInfo) -> tuple[list[float], KeyframeTimes] | None:
    """What scan_keyframes() would find in this video, or None (never stored, another file of that name since, another
    ffprobe, or unreadable)."""
    z = load_npz(keyframes_path(info.path), info.path, KEYFRAME_VERSION, _ARRAYS)
    if z is None:
        return None
    try:
        if str(z.pop("how")) != _how(info) or any(a.ndim != 1 or a.dtype != np.float64 for a in z.values()):
            return None
        pts, dts, hidden, cut_pts, cut_at, one = (z[k].tolist() for k in _ARRAYS[:-1])
        found = KeyframeTimes()
        found.update(zip(pts, dts, strict=True))
        found.open_cuts = dict(zip(cut_pts, cut_at, strict=True))
        found.hidden_end, found.last_pts, found.min_gap, steady = (None if v != v else v for v in one)
        found.steady_clock = bool(steady)
        return sorted(found.keys() - set(hidden)), found
    except (TypeError, ValueError):
        return None


def clean_keyframes(now: float | None = None):
    """Delete the stored scans of videos that no longer exist, as scenes.clean_scores() does."""
    clean_dir(keyframes_dir(), now)
