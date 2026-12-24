"""Hide the last displayed frame of a finished MP4/MOV with the video track's edit list.

A lossless cut that ends in front of an open-GOP keyframe has to keep that keyframe, because the
frames shown just before it can't be decoded without it. MP4 and MOV can keep a frame in the file
without showing it: the edit list says which stretch of the track is played.

Only box headers and the moov box are read, and a few duration fields are overwritten in place."""
from __future__ import annotations

import os
import struct

import numpy as np

MAX_SAMPLES = 50_000_000             # more frames than any real clip: a damaged table
COVER_ART = (b"jpeg", b"mjpa", b"mjpb", b"png ")   # sample formats of a cover picture's "video" track
ROUNDING = 1                         # movie-clock ticks two durations may differ by


class _Refused(Exception):
    """Something in the file is not understood: leave it alone."""


def hide_last_frame(path: str) -> bool:
    """End the video track's edit just before its last displayed frame, which must be a keyframe.

    True: the frame is hidden (or was already). False: nothing was changed, because the file isn't
    the plain kind ffmpeg writes (see _plan) or can't be read or written."""
    try:
        with open(path, "r+b") as f:
            pos, moov = _read_moov(f)
            edits = _plan(moov)          # everything is worked out before the first write
            try:
                for off, new in edits:
                    f.seek(pos + off)
                    f.write(new)
                f.flush()
            except OSError:
                for off, new in edits:   # (a half-changed header: put back every old value we can)
                    try:
                        f.seek(pos + off)
                        f.write(moov[off:off + len(new)])
                    except OSError:
                        pass
                raise
        return True
    except Exception:  # noqa: BLE001 - whatever went wrong, the clip itself is complete
        return False


def last_frame_is_hidden(path: str) -> bool:
    """The file's edit list already ends just before its last keyframe, the way hide_last_frame does it."""
    try:
        with open(path, "rb") as f:
            return not _plan(_read_moov(f)[1])
    except Exception:  # noqa: BLE001 - not a file of that kind
        return False


def _header(head: bytes, room: int) -> tuple[bytes, int, int]:
    """(type, header size, box size) of the box whose first bytes are `head`; room: bytes left."""
    if len(head) < 8:
        raise _Refused("truncated box header")
    size, kind = struct.unpack(">I4s", head[:8])
    n = 8
    if size == 1:
        if len(head) < 16:
            raise _Refused("truncated box header")
        size, n = struct.unpack(">Q", head[8:16])[0], 16
    elif size == 0:
        size = room                      # up to the end
    if not n <= size <= room:
        raise _Refused("bad box size")
    return kind, n, size


def _read_moov(f) -> tuple[int, bytes]:
    """The moov box's contents and where in the file they start."""
    total = f.seek(0, os.SEEK_END)
    pos, found = 0, None
    while pos < total:
        f.seek(pos)
        kind, n, size = _header(f.read(16), total - pos)
        if kind == b"moof" or (kind == b"moov" and found is not None):
            raise _Refused("fragmented, or more than one moov")
        if kind == b"moov":
            found = pos + n, size - n
        pos += size
    if found is None:
        raise _Refused("no moov")
    f.seek(found[0])
    moov = f.read(found[1])
    if len(moov) != found[1]:
        raise _Refused("truncated moov")
    return found[0], moov


def _children(b: bytes, span: tuple[int, int]) -> list[tuple[bytes, tuple[int, int]]]:
    """(type, (start, end) of the contents) of each box inside `span`."""
    pos, end = span
    out = []
    while pos < end:
        kind, n, size = _header(b[pos:min(pos + 16, end)], end - pos)
        out.append((kind, (pos + n, pos + size)))
        pos += size
    return out


def _find(b: bytes, span: tuple[int, int], *kinds: bytes, optional: bool = False):
    """The contents of the only box of that type, going down one level per type."""
    for kind in kinds:
        spans = [s for k, s in _children(b, span) if k == kind]
        if len(spans) != 1:
            if optional and not spans:
                return None
            raise _Refused(f"{len(spans)} {kind!r} boxes")
        span = spans[0]
    return span


def _get(b: bytes, span: tuple[int, int], off: int, fmt: str):
    """One big-endian value at `off` inside the box."""
    if span[0] + off + struct.calcsize(fmt) > span[1]:
        raise _Refused("truncated box")
    return struct.unpack_from(">" + fmt, b, span[0] + off)[0]


def _version(b: bytes, span: tuple[int, int]) -> int:
    v = _get(b, span, 0, "B")
    if v > 1:
        raise _Refused("unknown box version")
    return v


def _table(b: bytes, span: tuple[int, int], dtype: list | str, count_at: int = 4) -> np.ndarray:
    """The entries after a table's entry count."""
    dt = np.dtype(dtype)
    n = _get(b, span, count_at, "I")
    start = span[0] + count_at + 4
    if start + n * dt.itemsize > span[1]:
        raise _Refused("truncated table")
    return np.frombuffer(b, dt, n, start)


def _per_sample(b: bytes, span: tuple[int, int], value: str, samples: int) -> np.ndarray:
    """A run-length table (stts, ctts) as one value per sample."""
    _version(b, span)
    t = _table(b, span, [("n", ">u4"), ("v", value)])
    if int(t["n"].astype(np.int64).sum()) != samples:
        raise _Refused("the tables disagree on the number of samples")
    return np.repeat(t["v"].astype(np.int64), t["n"].astype(np.int64))


def _plan(moov: bytes) -> list[tuple[int, bytes]]:
    """The (offset in moov, new bytes) writes that hide the frame, [] when it is hidden already.

    Refuses everything but one video track (cover art aside) with at most one empty edit in front
    of one normal edit, whose last displayed sample is a keyframe."""
    top = (0, len(moov))
    kinds = [k for k, _ in _children(moov, top)]
    if b"mvex" in kinds or b"cmov" in kinds:
        raise _Refused("fragmented or compressed")
    mvhd = _find(moov, top, b"mvhd")
    movie_v1 = _version(moov, mvhd)
    movie_scale = _get(moov, mvhd, 20 if movie_v1 else 12, "I")

    video, track_ends = None, []         # the video track; (offset, format, duration) of each tkhd
    for kind, trak in _children(moov, top):
        if kind != b"trak":
            continue
        tkhd = _find(moov, trak, b"tkhd")
        off, fmt = (28, "Q") if _version(moov, tkhd) else (20, "I")
        track_ends.append((tkhd[0] + off, fmt, _get(moov, tkhd, off, fmt)))
        if _get(moov, _find(moov, trak, b"mdia", b"hdlr"), 8, "4s") != b"vide":
            continue
        stbl = _find(moov, trak, b"mdia", b"minf", b"stbl")
        stsz = _find(moov, stbl, b"stsz")
        samples = _get(moov, stsz, 8, "I")
        if not _get(moov, stsz, 4, "I"):
            _table(moov, stsz, ">u4", 8)     # (a size per sample: they must all be there)
        if samples == 1 and _get(moov, _find(moov, stbl, b"stsd"), 12, "4s") in COVER_ART:
            continue
        if video is not None:
            raise _Refused("more than one video track")
        video = trak, stbl, samples, len(track_ends) - 1
    if video is None or not movie_scale:
        raise _Refused("no video track")
    trak, stbl, samples, index = video
    if not 2 <= samples <= MAX_SAMPLES:
        raise _Refused("unexpected number of samples")

    # when each sample is shown, on the track's clock
    steps = _per_sample(moov, _find(moov, stbl, b"stts"), ">u4", samples)
    # (signed in both versions: QuickTime and ffmpeg use negative offsets in version 0 as well)
    shown = np.cumsum(steps) - steps + _per_sample(moov, _find(moov, stbl, b"ctts"), ">i4", samples)
    last = int(shown.argmax())
    last_time = int(shown[last])
    before = int(np.delete(shown, last).max())
    # stps: the open-GOP keyframes of MPEG-2 in MOV
    sync = [_find(moov, stbl, k, optional=True) for k in (b"stss", b"stps")]
    if any(sync) and not any(s and (_table(moov, s, ">u4") == last + 1).any() for s in sync):
        raise _Refused("the last displayed frame is no keyframe")

    elst = _find(moov, trak, b"edts", b"elst")
    v1 = _version(moov, elst)
    entries = _table(moov, elst, [("dur", ">u8" if v1 else ">u4"), ("time", ">i8" if v1 else ">i4"),
                                  ("rate", ">u4")])
    n = len(entries)
    if n not in (1, 2) or (n == 2 and entries["time"][0] != -1) or entries["time"][-1] < 0:
        raise _Refused("not a single plain edit")
    if entries["rate"][-1] != 0x10000:
        raise _Refused("not played at normal speed")
    delay = int(entries["dur"][0]) if n == 2 else 0
    old, start = int(entries["dur"][-1]), int(entries["time"][-1])
    mdhd = _find(moov, trak, b"mdia", b"mdhd")
    scale = _get(moov, mdhd, 20 if _version(moov, mdhd) else 12, "I")
    if not scale:
        raise _Refused("no track clock")
    new = (last_time - start) * movie_scale // scale     # rounded down: ends at or before that frame
    if not 0 < new or before < start or not (before - start) * movie_scale < min(new, old) * scale:
        raise _Refused("the frame before it would be hidden too")
    if new >= old:
        return []

    edits = []

    def put(off: int, fmt: str, value: int):
        edits.append((off, struct.pack(">" + fmt, value)))

    ends = [d for _, _, d in track_ends]
    movie_off, movie_fmt = (24, "Q") if movie_v1 else (16, "I")
    movie_end = _get(moov, mvhd, movie_off, movie_fmt)
    movie_is_longest = abs(movie_end - max(ends)) <= ROUNDING
    if abs(ends[index] - (delay + old)) <= ROUNDING:
        ends[index] = delay + new
        put(*track_ends[index][:2], ends[index])
    if movie_is_longest and max(ends) < movie_end:
        put(mvhd[0] + movie_off, movie_fmt, max(ends))
    # The edit itself goes last: until it is written the file plays as before.
    put(elst[0] + 8 + (n - 1) * entries.dtype.itemsize, "Q" if v1 else "I", new)
    return edits


def shown_times(path: str) -> tuple[np.ndarray, np.ndarray, bool, float]:
    """Of a finished MP4's only video track: when each frame in the file is shown (seconds, in stored order), which
    of them the edit list lets through, whether the first one stored is a keyframe, and how many seconds pass
    before the first is shown. Only the header is read.
    Raises for a file that isn't the plain kind ffmpeg writes."""
    with open(path, "rb") as f:
        moov = _read_moov(f)[1]
    top = (0, len(moov))
    if any(k in (b"mvex", b"cmov") for k, _ in _children(moov, top)):
        raise _Refused("fragmented or compressed")
    tracks = [s for k, s in _children(moov, top)
              if k == b"trak" and _get(moov, _find(moov, s, b"mdia", b"hdlr"), 8, "4s") == b"vide"]
    if len(tracks) != 1:
        raise _Refused(f"{len(tracks)} video tracks")
    trak = tracks[0]
    stbl = _find(moov, trak, b"mdia", b"minf", b"stbl")
    samples = _get(moov, _find(moov, stbl, b"stsz"), 8, "I")
    if not 1 <= samples <= MAX_SAMPLES:
        raise _Refused("unexpected number of samples")
    steps = _per_sample(moov, _find(moov, stbl, b"stts"), ">u4", samples)
    shown = np.cumsum(steps) - steps
    ctts = _find(moov, stbl, b"ctts", optional=True)     # (none without B-frames)
    if ctts is not None:
        shown = shown + _per_sample(moov, ctts, ">i4", samples)
    stss = _find(moov, stbl, b"stss", optional=True)     # (none when every frame is a keyframe)
    starts_on_key = stss is None or bool((_table(moov, stss, ">u4") == 1).any())
    mdhd = _find(moov, trak, b"mdia", b"mdhd")
    scale = _get(moov, mdhd, 20 if _version(moov, mdhd) else 12, "I")
    mvhd = _find(moov, top, b"mvhd")
    movie_scale = _get(moov, mvhd, 20 if _version(moov, mvhd) else 12, "I")
    if not scale or not movie_scale:
        raise _Refused("no clock")
    seen, wait = np.ones(samples, bool), 0.0
    elst = _find(moov, trak, b"edts", b"elst", optional=True)
    if elst is not None:
        v1 = _version(moov, elst)
        entries = _table(moov, elst, [("dur", ">u8" if v1 else ">u4"), ("time", ">i8" if v1 else ">i4"),
                                      ("rate", ">u4")])
        seen[:] = False
        if len(entries) and entries["time"][0] < 0:
            wait = int(entries["dur"][0]) / movie_scale
        for dur, time in zip(entries["dur"].tolist(), entries["time"].tolist()):
            if time >= 0:            # (-1: nothing is shown for that long)
                seen |= (shown >= time) & ((shown - time) * movie_scale < dur * scale)
    return shown / scale, seen, starts_on_key, wait
