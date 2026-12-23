"""Videos: opening them, taking frames out, their length, date and position, and turning the faces seen in the frames
into appearances (no Qt and no library here; ``scanner.py`` drives it).

Video files are only ever read. They are decoded on the processor, never on a graphics card, by the FFmpeg that comes
with OpenCV. Seeking in a video can land seconds after the time that was asked for, but the time of a frame that was
read is always right: so everything here goes by the times of the frames, never by the time that was asked for.

Dates and positions come from a small reader of the MP4/MOV format. A file can claim anything, so it never trusts a
size it reads: any damage means "no date", never an error or a long wait.
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import struct
from dataclasses import dataclass, field
from datetime import datetime
from typing import BinaryIO, Callable, Iterator

import cv2
import numpy as np
from PIL import Image

from . import config, imaging

VIDEO_EXTS = frozenset({
    ".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".wmv", ".mpg", ".mpeg", ".mts", ".m2ts", ".3gp", ".3g2",
})  # not .ts: that is mostly TypeScript
_TS_EXTS = {".mts", ".m2ts"}  # .mts is a TypeScript module as well: looked into before it counts (is_video_file)
_MP4_EXTS = {".mp4", ".m4v", ".mov", ".3gp", ".3g2"}

MAX_MS = 1000 * 3600 * 1000     # 1,000 hours: a longer length, or a later frame, is damage
LEAD_MS = 10_000                # going on in the middle of a video starts this much earlier, at a whole frame


class NotAVideo(Exception):
    """The file can be read, but no picture can be got out of it. The text is for the user."""


class Stopped(Exception):
    """``should_stop`` said so."""


def _never() -> bool:
    return False


def _ext(path: str) -> str:
    return os.path.splitext(path)[1].lower()


def is_video(path: str) -> bool:
    """By its name."""
    return _ext(path) in VIDEO_EXTS


def is_video_file(path: str) -> bool:
    """A video by its name, and for the two endings other files have too also by how it starts (a camera's .mts is made
    of packets of 188 bytes, or 192 with a time in front, that begin with "G"). OSError when that can't be read."""
    ext = _ext(path)
    if ext not in _TS_EXTS:
        return ext in VIDEO_EXTS
    with open(path, "rb") as f:
        head = f.read(200)
    return any(len(head) > start and head[start] == 0x47 and (len(head) <= start + step or head[start + step] == 0x47)
               for start, step in ((0, 188), (4, 192)))


def clock(ms: float | None) -> str:
    """"0:42", "12:30", "1:02:03"; "" when it isn't known."""
    if ms is None:
        return ""
    s = max(0, int(ms)) // 1000
    h, m, s = s // 3600, s // 60 % 60, s % 60
    return f"{h}:{m:02}:{s:02}" if h else f"{m}:{s:02}"


# ---- what an MP4 or MOV file says about itself ---------------------------------------------------------------------
@dataclass
class Mp4Info:
    duration_ms: int | None = None
    taken_at: float | None = None
    position: tuple[float, float] | None = None


class _Damaged(Exception):
    pass


class _Atoms:
    """Walks the atoms (boxes) of a file, with a limit on how many and how much is read."""

    def __init__(self, f: BinaryIO, atoms: int = 4000, read: int = 1 << 20):
        self.f, self.atoms, self.left = f, atoms, read

    def read(self, pos: int, n: int) -> bytes:
        self.left -= max(0, n)
        if n < 0 or self.left < 0:
            raise _Damaged
        self.f.seek(pos)
        data = self.f.read(n)
        if len(data) != n:
            raise _Damaged
        return data

    def children(self, start: int, end: int, top: bool = False) -> Iterator[tuple[bytes, int, int]]:
        """(type, where its content starts, where it ends) of each atom between two places in the file."""
        pos = start
        while end - pos >= 8:
            self.atoms -= 1
            if self.atoms < 0:
                raise _Damaged
            size, kind = struct.unpack(">I4s", self.read(pos, 8))
            body = pos + 8
            if size == 1:  # the size didn't fit
                size, body = struct.unpack(">Q", self.read(pos + 8, 8))[0], pos + 16
            elif size == 0:
                if not top:
                    return  # the zero some programs end a list with
                size = end - pos
            if size < body - pos or size > end - pos:
                raise _Damaged
            yield kind, body, pos + size
            pos += size


def read_mp4(path: str) -> Mp4Info:
    """Length, date and position from an MP4 or MOV file. Everything is None for another format, a damaged file, or
    one that doesn't say. OSError when the file can't be read at the moment."""
    if _ext(path) not in _MP4_EXTS:
        return Mp4Info()
    with open(path, "rb") as f:
        return _parse(f, os.fstat(f.fileno()).st_size)


def _parse(f: BinaryIO, size: int) -> Mp4Info:
    try:
        return _read_moov(_Atoms(f), size)
    except (_Damaged, struct.error, ValueError, OverflowError):
        return Mp4Info()


def _read_moov(a: _Atoms, size: int) -> Mp4Info:
    info = Mp4Info()
    moov = next(((b, e) for kind, b, e in a.children(0, size, top=True) if kind == b"moov"), None)
    if moov is None:
        return info
    created = said = None  # mvhd's date, and the one with the time of day where it was taken
    scale = 0

    def apple(b: int, e: int) -> None:
        nonlocal said
        keys = _apple_keys(a, b, e)
        info.position = _iso6709(keys.get("com.apple.quicktime.location.ISO6709", b"")) or info.position
        at = _apple_date(keys.get("com.apple.quicktime.creationdate", b""))
        said = at if at is not None else said

    for kind, b, e in a.children(*moov):
        if kind == b"mvhd":
            created, info.duration_ms, scale = _mvhd(a, b)
        elif kind == b"mvex" and info.duration_ms is None:  # written in pieces: the length is here, if anywhere
            for k, b2, _ in a.children(b, e):
                if k == b"mehd":
                    long = a.read(b2, 1)[0] == 1
                    info.duration_ms = _length(int.from_bytes(a.read(b2 + 4, 8 if long else 4), "big"), scale, long)
        elif kind == b"udta":
            for k, b2, e2 in a.children(b, e):
                if k == b"\xa9xyz" and info.position is None and e2 - b2 > 4:
                    n = struct.unpack(">H", a.read(b2, 2))[0]
                    info.position = _iso6709(a.read(b2 + 4, min(n, e2 - b2 - 4, 200)))
                elif k == b"meta":  # some programs copy what the iPhone wrote to here
                    apple(b2, e2)
        elif kind == b"meta":
            apple(b, e)
    info.taken_at = said if said is not None else created
    return info


_EPOCH_1904 = 2_082_844_800                  # seconds from 1904 to 1970
_LATEST = 4_102_444_800                      # 2100


def _mvhd(a: _Atoms, start: int) -> tuple[float | None, int | None, int]:
    long = a.read(start, 1)[0] == 1
    body = a.read(start + 4, 28 if long else 16)
    created, _, scale, duration = struct.unpack(">QQIQ" if long else ">IIII", body)
    # In UTC, counted from 1904. Many programs write 0; before 1970 there were no such files.
    at = created - _EPOCH_1904
    return float(at) if 86400 < at < _LATEST else None, _length(duration, scale, long), scale


def _length(duration: int, scale: int, long: bool) -> int | None:
    if not duration or not scale or duration == (1 << (64 if long else 32)) - 1:  # all ones: not known
        return None
    ms = duration * 1000 // scale
    return ms if 0 < ms <= MAX_MS else None


def _apple_keys(a: _Atoms, start: int, end: int) -> dict[str, bytes]:
    """The named values iPhones write. ``meta`` starts with four more bytes in an MP4 than in a MOV."""
    if end - start >= 12 and a.read(start + 4, 4) != b"hdlr":
        start += 4
    names: list[str] = []
    out: dict[str, bytes] = {}
    for kind, b, e in a.children(start, end):
        if kind == b"keys":
            pos = b + 8
            for _ in range(min(struct.unpack(">I", a.read(b + 4, 4))[0], 500)):
                size = struct.unpack(">I", a.read(pos, 4))[0]
                if not 8 <= size <= min(e - pos, 1000):
                    raise _Damaged
                names.append(a.read(pos + 8, size - 8).decode("utf-8", "replace"))
                pos += size
        elif kind == b"ilst":
            for k, b2, e2 in a.children(b, e):
                n = int.from_bytes(k, "big")
                if not 1 <= n <= len(names) or not names[n - 1].startswith("com.apple.quicktime."):
                    continue
                for k3, b3, e3 in a.children(b2, e2):
                    if k3 == b"data" and 8 < e3 - b3 <= 1000:
                        out.setdefault(names[n - 1], a.read(b3 + 8, e3 - b3 - 8))
    return out


def _apple_date(value: bytes) -> float | None:
    """"2024-06-01T18:30:00+0200". The time of day where it was taken counts, as for a photo (its EXIF has no other):
    so a video from a trip stands between the photos taken just before and after it."""
    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", value.decode("ascii", "replace").strip())
    if m is None:
        return None
    try:
        dt = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return None
    if not 1800 <= dt.year < 2100 or (dt.year, dt.month, dt.day) in ((1904, 1, 1), (1970, 1, 1)):
        return None
    return imaging.local_timestamp(dt)


_ISO6709 = re.compile(r"([+-])(\d{1,6})(\.\d+)?([+-])(\d{1,7})(\.\d+)?", re.ASCII)


def _iso6709(value: bytes) -> tuple[float, float] | None:
    """"+48.8577+002.2950+035/" (degrees), also with minutes and seconds in the number (+4851.46, +485127.7). 0, 0 is
    what is written without a fix, not a place."""
    m = _ISO6709.match(value.decode("ascii", "replace").strip())
    if m is None:
        return None

    def degrees(sign: str, digits: str, part: str | None, whole: int) -> float | None:
        small = len(digits) - whole  # digits after the degrees: 2 for minutes, 4 for minutes and seconds
        if small <= 0:
            return float(sign + digits + (part or ""))
        if small not in (2, 4):
            return None
        d, rest = int(digits[:whole]), digits[whole:]
        minutes = float(rest + (part or "")) if small == 2 else int(rest[:2]) + float(rest[2:] + (part or "")) / 60
        return (d + minutes / 60) * (-1 if sign == "-" else 1)

    lat, lon = degrees(m[1], m[2], m[3], 2), degrees(m[4], m[5], m[6], 3)
    if lat is None or lon is None or abs(lat) > 90 or abs(lon) > 180 or (abs(lat) < 1e-6 and abs(lon) < 1e-6):
        return None
    return lat, lon


def read_taken_at(path: str) -> float | None:
    """The date the video was taken, from the file now (None: it has none, or it can't be read)."""
    try:
        return read_mp4(path).taken_at
    except OSError:
        return None


# ---- frames --------------------------------------------------------------------------------------------------------
def open_capture(path: str) -> cv2.VideoCapture:
    """The video, for reading its frames: always FFmpeg, always on the processor. ``isOpened()`` says if it worked;
    the caller releases it."""
    return cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])


def _open(path: str):
    """An open capture. OSError: the file can't be read at the moment; NotAVideo: it can, but it is no video."""
    for _ in range(2):  # again, in case only the drive hesitated
        with open(path, "rb") as f:
            head = f.read(512)
        # Only text: FFmpeg would take some of those for a list of videos, and read other files for it.
        if not any(b < 9 or 13 < b < 27 for b in head):
            break
        try:
            cap = open_capture(path)
        except cv2.error as e:
            raise NotAVideo("This isn't a video RulZ can read") from e
        if cap.isOpened():
            return cap
        cap.release()
    raise NotAVideo("This isn't a video RulZ can read")


def _grab(cap) -> bool:
    try:
        return bool(cap.grab())
    except cv2.error:
        return False


def _time(cap) -> int | None:
    """The time of the frame that was just grabbed."""
    ms = cap.get(cv2.CAP_PROP_POS_MSEC)
    return max(0, round(ms)) if math.isfinite(ms) and ms <= MAX_MS else None


def _shown_size(cap, w: float, h: float) -> tuple[int, int]:
    """The size a picture of ``w`` x ``h`` stored pixels is shown at. The pixels of camcorders and DVDs aren't square
    (1440 x 1080 is shown as 1920 x 1080), and OpenCV gives them as they are stored."""
    num, den = cap.get(cv2.CAP_PROP_SAR_NUM), cap.get(cv2.CAP_PROP_SAR_DEN)
    if num > 0 and den > 0 and num != den and 0.25 <= num / den <= 4:  # anything else is damage
        if cap.get(cv2.CAP_PROP_ORIENTATION_META) % 180 == 90:  # FFmpeg turned it: their width is the height now
            h *= num / den
        else:
            w *= num / den
    return round(w), round(h)


def _picture(cap, max_side: int | None) -> np.ndarray | None:
    """The frame that was just grabbed (BGR, turned the right way up by FFmpeg, in the shape it is shown in), at most
    ``max_side`` on its longer side. None: it is damaged."""
    try:
        ok, img = cap.retrieve()
        if not ok or img is None or img.size == 0:
            return None
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        to_w, to_h = _shown_size(cap, w, h)
        if max_side and max(to_h, to_w) > max_side:
            k = max_side / max(to_h, to_w)
            to_w, to_h = round(to_w * k), round(to_h * k)
        if (to_w, to_h) != (w, h):
            smaller = to_w <= w and to_h <= h
            img = cv2.resize(img, (max(1, to_w), max(1, to_h)),
                             interpolation=cv2.INTER_AREA if smaller else cv2.INTER_LINEAR)
        return img
    except cv2.error:
        return None


def _open_before(path: str, ms: int, leads: tuple[int, ...], clean: int = 0):
    """``(capture, time of the frame it has grabbed)`` at some frame at or before ``ms``. Where the jump lands is only
    known from the frame read after it, so one that is too late is tried again from further back, and at last the
    video is read from its start. ``clean``: land at least this much earlier (the first frames after a jump can be
    damaged)."""
    for lead in leads:
        if ms - lead <= 0:
            break
        cap = _open(path)
        cap.set(cv2.CAP_PROP_POS_MSEC, float(ms - lead))
        at = _time(cap) if _grab(cap) else None
        if at is not None and 0 < at <= ms - clean:  # 0 after a jump: it doesn't know where it is
            return cap, at
        cap.release()
    cap = _open(path)
    if _grab(cap):
        return cap, _time(cap)
    cap.release()
    return None, None


class Sampler:
    """One frame of the video every ``every_ms``, read from start to end: ``for ms, bgr in Sampler(...)``.

    Time is cut into pieces of ``every_ms``, and the first good frame of each piece is the one given. So which frames
    are given only depends on the video, and going on ``after_ms`` (the time of the last frame that was given) gives
    exactly the frames that reading on would have given. ``last_ms``: how far the video was read."""

    def __init__(self, path: str, every_ms: int = config.VIDEO_EVERY_MS, should_stop: Callable[[], bool] = _never,
                 after_ms: int | None = None, max_side: int | None = config.DETECT_MAX_SIDE):
        self.path, self.every, self.should_stop = path, every_ms, should_stop
        self.after, self.max_side = after_ms, max_side
        self.last_ms = after_ms or 0

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        if self.should_stop():
            raise Stopped
        if self.after is None:
            cap, want = _open(self.path), 0
            if not _grab(cap):
                cap.release()
                return
            ms = _time(cap)
        else:
            cap, ms = _open_before(self.path, self.after, (LEAD_MS, 6 * LEAD_MS), clean=1000)
            if cap is None:
                return
            want = (self.after // self.every + 1) * self.every
        try:
            while True:
                if ms is not None:
                    self.last_ms = max(self.last_ms, ms)
                    if ms >= want:
                        img = _picture(cap, self.max_side)
                        if img is not None:
                            want = (ms // self.every + 1) * self.every
                            yield ms, img
                            del img
                if self.should_stop():
                    raise Stopped
                if not _grab(cap):
                    return
                ms = _time(cap)
        finally:
            cap.release()


def sample(path: str, every_ms: int = config.VIDEO_EVERY_MS, should_stop: Callable[[], bool] = _never,
           after_ms: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """(time, BGR picture at detection size) of one frame every ``every_ms``: see ``Sampler``."""
    return iter(Sampler(path, every_ms, should_stop, after_ms))


def to_image(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def frame_at(path: str, ms: int, max_side: int | None = None,
             should_stop: Callable[[], bool] = _never) -> Image.Image | None:
    """The frame at ``ms``: the first one at or after it, or the last one of the video. None when the file can't be
    read or shows nothing there."""
    try:
        for _ in range(2):
            cap, at = _open_before(path, ms, (1000, LEAD_MS, 6 * LEAD_MS))
            if cap is None:
                return None
            last = 0
            try:
                while True:
                    if at is not None:
                        last = max(last, at)
                        if at >= ms:
                            img = _picture(cap, max_side)
                            if img is not None:
                                return to_image(img)
                    if should_stop():
                        return None
                    if not _grab(cap):
                        break
                    at = _time(cap)
            finally:
                cap.release()
            if last >= ms:  # only damaged frames from there on
                return None
            ms = last  # past the end: the last frame there is
    except (OSError, NotAVideo):
        pass
    return None


@dataclass
class VideoInfo:
    duration_ms: int | None
    width: int
    height: int
    taken_at: float | None
    position: tuple[float, float] | None


def info(path: str) -> VideoInfo:
    """Length, size as it is shown, date and position. OSError or NotAVideo when there are none."""
    cap = _open(path)
    try:
        return _info(path, cap)
    finally:
        cap.release()


def _info(path: str, cap) -> VideoInfo:
    said = read_mp4(path)
    duration = said.duration_ms
    if duration is None:
        fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if math.isfinite(fps) and math.isfinite(n) and fps > 0 and 0 < n / fps * 1000 <= MAX_MS:
            duration = max(1, round(n / fps * 1000))
    w, h = _shown_size(cap, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    return VideoInfo(duration, max(0, w), max(0, h), said.taken_at, said.position)


def look(path: str, should_stop: Callable[[], bool] = _never) -> tuple[VideoInfo, Image.Image]:
    """What the pages show of a video: ``info`` and a picture, a frame about a tenth into it that isn't black. OSError
    or NotAVideo when there are none; Stopped."""
    cap = _open(path)
    try:
        about = _info(path, cap)
        best, best_light = None, -1.0

        def good() -> bool:
            """Look at the frame that was just grabbed; True when it will do."""
            nonlocal best, best_light
            img = _picture(cap, config.DETECT_MAX_SIDE)
            if img is None:
                return False
            small = cv2.cvtColor(cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            light = float(small.mean())
            if light > best_light:
                best, best_light = img, light
            return light > 20 and float(small.std()) > 6

        found = False
        for part in (0.1, 0.25, 0.5, 0.75) if about.duration_ms else ():
            if should_stop():
                raise Stopped
            cap.set(cv2.CAP_PROP_POS_MSEC, about.duration_ms * part)
            if _grab(cap) and good():
                found = True
                break
        if not found:  # no length, or it can't jump, or dark at each of those: the first seconds
            cap.release()
            cap = _open(path)
            want = 0
            for _ in range(400):
                if should_stop():
                    raise Stopped
                if not _grab(cap):
                    break
                ms = _time(cap)
                if ms is not None and ms >= want:
                    if good() or ms >= 3000 and best is not None:
                        break
                    want = ms + (500 if best is not None else 0)
        if best is None:
            raise NotAVideo("RulZ can't get a picture out of this video")
        if not about.width or not about.height:
            about.height, about.width = best.shape[:2]
        return about, to_image(best)
    finally:
        cap.release()


# ---- faces: from frames to appearances -----------------------------------------------------------------------------
LINK_EXTRA = 0.05           # how much more alike than a match two faces must be to count as one appearance
GAP_MS = 10_000             # not seen for this long: the appearance is over
ONE_LOOK_PX = 64            # an appearance seen in one frame only is kept when the face is this big ...
ONE_LOOK_SHARP = 0.015      # ... and this sharp (a soft or moved face of 64 pixels has less)
_SHARP_ENOUGH = 0.06        # sharper than this makes a face no better


def sharpness(bgr: np.ndarray, box) -> float:
    """How sharp a face is (box normalized to the picture), whatever its light and contrast: about 0.07 and up for a
    sharp one of 64 pixels, under 0.015 for a soft one."""
    H, W = bgr.shape[:2]
    x, y = max(0, int(box[0] * W)), max(0, int(box[1] * H))
    part = bgr[y:max(y + 1, int((box[1] + box[3]) * H)), x:max(x + 1, int((box[0] + box[2]) * W))]
    if part.size == 0:
        return 0.0
    smaller = part.shape[0] > 96 and part.shape[1] > 96
    gray = cv2.cvtColor(cv2.resize(part, (96, 96), interpolation=cv2.INTER_AREA if smaller else cv2.INTER_LINEAR),
                        cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var() / (gray.var() + 25))


@dataclass
class Sighting:
    """A face in one frame."""
    ms: int
    box: tuple[float, float, float, float]
    score: float
    embedding: np.ndarray
    px: float                          # the shorter side of the box, at detection size
    sharp: float
    crop: bytes                        # the picture of it the pages show, as a JPEG
    expression: str | None = None
    expr_conf: float | None = None
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    pose: str | None = None
    arms_up: bool = False

    @property
    def quality(self) -> float:
        """How good a picture of the person it is."""
        frontal = max(0.2, 1 - abs(self.yaw or 0.0))
        return self.score * self.px * max(0.05, min(1.0, self.sharp / _SHARP_ENOUGH)) * frontal


@dataclass
class Appearance:
    """Someone being in the video for a while."""
    best: Sighting
    from_ms: int
    to_ms: int
    looks: int = 1                     # in how many of the frames

    @property
    def worth_keeping(self) -> bool:
        return self.looks > 1 or (self.best.px >= ONE_LOOK_PX and self.best.sharp >= ONE_LOOK_SHARP)


_VERSION = 1


@dataclass
class Tracker:
    """Puts the faces of one frame after another together into appearances. ``threshold`` is the match threshold of the
    library when the video was begun: it stays the same until the video is done."""
    threshold: float
    open: list[Appearance] = field(default_factory=list)
    done: list[Appearance] = field(default_factory=list)
    looked: bool = False               # the detector worked on a frame, whether there was a face in it or not

    def add(self, ms: int, faces: list[Sighting]) -> None:
        """The faces of the next frame. Each goes to the appearance whose best face it looks like, the best pairs
        first; one appearance takes one face of a frame. The others begin a new one: cutting someone's stay in two
        costs nothing, but two people in one appearance would lose one of them."""
        self.looked = True
        still = []
        for a in self.open:
            if ms - a.to_ms <= GAP_MS:
                still.append(a)
            elif a.worth_keeping:  # the others would only be carried along (their pictures too) and dropped at the end
                self.done.append(a)
        self.open = still
        free = set(range(len(faces)))
        if faces and still:
            sims = np.stack([f.embedding for f in faces]) @ np.stack([a.best.embedding for a in still]).T
            pairs = [(float(sims[i, j]), int(i), int(j))
                     for i, j in zip(*np.nonzero(sims >= self.threshold + LINK_EXTRA))]
            taken: set[int] = set()
            for _, i, j in sorted(pairs, key=lambda t: (-t[0], t[1], t[2])):
                if i not in free or j in taken:
                    continue
                free.discard(i)
                taken.add(j)
                a, f = still[j], faces[i]
                a.to_ms = ms
                a.looks += 1
                if f.quality > a.best.quality:
                    a.best = f
        self.open += [Appearance(faces[i], ms, ms) for i in sorted(free)]

    def finish(self) -> list[Appearance]:
        """Every appearance worth keeping, in the order they begin."""
        kept = [a for a in self.done + self.open if a.worth_keeping]
        return sorted(kept, key=lambda a: (a.from_ms, a.best.box[0], a.to_ms))

    # A video that isn't done yet is kept in the library as JSON (video_state.data).
    def dump(self) -> str:
        def b64(data: bytes) -> str:
            return base64.b64encode(data).decode("ascii")

        def number(v) -> float | None:
            return None if v is None else float(v)

        def row(a: Appearance) -> list:
            b = a.best
            return [int(a.from_ms), int(a.to_ms), int(a.looks), int(b.ms), [float(v) for v in b.box], float(b.score),
                    b64(np.asarray(b.embedding, np.float32).tobytes()), float(b.px), float(b.sharp), b64(b.crop),
                    b.expression, *map(number, (b.expr_conf, b.yaw, b.pitch, b.roll)), b.pose, bool(b.arms_up)]

        return json.dumps({"v": _VERSION, "threshold": float(self.threshold), "looked": self.looked,
                           "open": [row(a) for a in self.open], "done": [row(a) for a in self.done]}, separators=(",", ":"))

    @classmethod
    def load(cls, text: str) -> "Tracker | None":
        """What ``dump`` wrote, exactly; None when it can't be read (the video is begun again then)."""
        def appearance(r: list) -> Appearance:
            start, end, looks, ms, box, score, emb, px, sharp, crop, expression, conf, yaw, pitch, roll, pose, arms = r
            vec = np.frombuffer(base64.b64decode(emb, validate=True), np.float32)
            x, y, w, h = map(float, box)
            if vec.size == 0 or not np.isfinite(vec).all() or not all(map(math.isfinite, (x, y, w, h))):
                raise ValueError
            best = Sighting(int(ms), (x, y, w, h), float(score), vec, float(px), float(sharp),
                            base64.b64decode(crop, validate=True), expression, conf, yaw, pitch, roll, pose, bool(arms))
            return Appearance(best, int(start), int(end), int(looks))

        try:
            d = json.loads(text)
            if d["v"] != _VERSION:
                return None
            out = cls(float(d["threshold"]), [appearance(r) for r in d["open"]], [appearance(r) for r in d["done"]],
                      bool(d["looked"]))
            sizes = {a.best.embedding.size for a in out.open + out.done}
            return out if len(sizes) <= 1 else None
        except (ValueError, TypeError, KeyError, AttributeError):  # binascii and JSON errors are ValueErrors
            return None
