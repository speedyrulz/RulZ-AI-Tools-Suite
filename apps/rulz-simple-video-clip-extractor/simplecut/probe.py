"""Probe a video with ffprobe: stream info + list of keyframe timestamps."""
from __future__ import annotations

import json
import os
import shutil
import time
from bisect import bisect_left, bisect_right
import subprocess
from dataclasses import dataclass, field
from fractions import Fraction

import av

CREATE_NO_WINDOW = 0x08000000  # keep console windows from popping up on Windows


def _run(args: list[str], on_start=None) -> str:
    """Run ffprobe and return its output. on_start(proc) receives the process, so another thread
    can kill a long scan; a killed scan raises RuntimeError like any failure."""
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            creationflags=CREATE_NO_WINDOW, encoding="utf-8", errors="replace")
    if on_start is not None:
        on_start(proc)
    out, err = proc.communicate()
    if proc.returncode != 0:
        # ffprobe's own message ("Invalid data found when processing input", ...) says what's wrong
        msg = (err or "").strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"ffprobe failed: {msg}")
    return out


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@dataclass
class VideoInfo:
    path: str
    width: int = 0
    height: int = 0
    fps: float = 30.0
    duration: float = 0.0          # seconds
    start_time: float = 0.0        # first video pts in seconds
    fmt_start_time: float = 0.0    # container start time; ffmpeg input -ss is relative to this
    codec: str = ""
    container: str = ""
    has_audio: bool = False
    audio_codec: str = ""
    rotation: int = 0              # clockwise degrees the source asks players to apply
    has_b_frames: int = 0          # decoder reorder delay (frames); 0 = no B-frames
    rate: str = ""                 # exact frame rate as ffprobe gives it, e.g. "30000/1001"
    pix_fmt: str = ""
    color_space: str = ""          # colour tags ("" when the file has none), ffmpeg names
    color_range: str = ""
    color_primaries: str = ""
    color_transfer: str = ""
    keyframes: list[float] = field(default_factory=list)  # sorted pts seconds
    keyframe_dts: dict[float, float] = field(default_factory=dict)  # pts -> dts seconds

    @property
    def frame_duration(self) -> float:
        return 1.0 / self.fps if self.fps > 0 else 1 / 30

    @property
    def end_time(self) -> float:
        return self.start_time + self.duration

    # --- keyframe helpers (binary search: `keyframes` is sorted) ------------
    def is_keyframe_time(self, t: float) -> bool:
        return self.keyframe_at(t) is not None

    def keyframe_at(self, t: float) -> float | None:
        """The first keyframe within half a frame of t."""
        tol = self.frame_duration / 2
        kfs = self.keyframes
        i = bisect_left(kfs, t - tol)
        if i < len(kfs) and kfs[i] <= t + tol:
            return kfs[i]
        return None

    def next_keyframe(self, t: float) -> float | None:
        tol = self.frame_duration / 2
        i = bisect_right(self.keyframes, t + tol)
        return self.keyframes[i] if i < len(self.keyframes) else None

    def prev_keyframe(self, t: float) -> float | None:
        tol = self.frame_duration / 2
        i = bisect_left(self.keyframes, t - tol)
        return self.keyframes[i - 1] if i > 0 else None


def probe(path: str) -> VideoInfo:
    """Stream info and keyframes. The app calls the two halves separately so the video can be
    shown before the (slower) keyframe scan finishes."""
    info = probe_streams(path)
    info.keyframes, info.keyframe_dts = scan_keyframes(path)
    return info


def probe_streams(path: str) -> VideoInfo:
    """Container and stream info (fast: reads the header only)."""
    info = VideoInfo(path=path)

    fmt = json.loads(_run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", path,
    ]))
    info.container = fmt.get("format", {}).get("format_name", "")
    info.fmt_start_time = float(fmt.get("format", {}).get("start_time", 0) or 0)
    info.duration = float(fmt.get("format", {}).get("duration", 0) or 0)

    vstream = None
    for s in fmt.get("streams", []):
        if s.get("codec_type") == "video" and vstream is None:
            vstream = s
        elif s.get("codec_type") == "audio" and not info.has_audio:
            info.has_audio = True
            info.audio_codec = s.get("codec_name", "")
    if vstream is None:
        raise ValueError("No video stream found")

    info.width = int(vstream.get("width", 0))
    info.height = int(vstream.get("height", 0))
    info.codec = vstream.get("codec_name", "")
    info.has_b_frames = int(vstream.get("has_b_frames", 0) or 0)
    rate = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "30/1"
    try:
        fr = Fraction(rate)
        info.fps = float(fr) if fr > 0 else 30.0
        info.rate = f"{fr.numerator}/{fr.denominator}" if fr > 0 else ""
    except (ValueError, ZeroDivisionError):
        info.fps = 30.0
    info.pix_fmt = vstream.get("pix_fmt", "") or ""
    for key in ("color_space", "color_range", "color_primaries", "color_transfer"):
        v = vstream.get(key, "") or ""
        setattr(info, key, "" if v in ("unknown", "reserved", "unspecified") else v)
    info.start_time = float(vstream.get("start_time", 0) or 0)
    if vstream.get("duration"):
        info.duration = float(vstream["duration"])
    else:
        # Matroska/WebM store no stream duration, only a per-track DURATION tag; the container's
        # duration runs to the end of the longest track, so audio that runs past the video would
        # put the end of the video in a stretch with no frames. ffmpeg's tag is where the track
        # ends (5.0 for 3 s of video starting at 2.0); mkvmerge's statistics tags (written with
        # _STATISTICS_WRITING_APP) hold its length instead.
        tags = vstream.get("tags") or {}
        tag = _tag_seconds(tags, "DURATION")
        if tag:
            is_length = any(k.upper().split("-")[0] == "_STATISTICS_WRITING_APP" for k in tags)
            end = info.start_time + tag if is_length else tag
            if end > info.start_time and (not info.duration or end <= info.duration + 0.5):
                info.duration = end - info.start_time
    for sd in vstream.get("side_data_list", []) or []:
        if "rotation" in sd:
            # ffprobe reports counter-clockwise-positive; we keep clockwise.
            info.rotation = int(round(-float(sd["rotation"]))) % 360
    return info


def _tag_seconds(tags: dict, name: str) -> float | None:
    """A Matroska duration tag ("00:00:03.000000000"; the key may carry a language, DURATION-eng)
    in seconds, or None."""
    for key, value in tags.items():
        if key.upper().split("-")[0] != name:
            continue
        try:
            h, m, s = str(value).strip().split(":")
            secs = int(h) * 3600 + int(m) * 60 + float(s)
        except ValueError:
            return None
        return secs if secs > 0 else None
    return None


# Top-level boxes that mean an MP4/MOV is fragmented (its index is spread over the file, so a
# seek only knows the pieces read so far) or carries a streaming index we do not walk.
_FRAGMENT_BOXES = (b"moof", b"mfra", b"sidx", b"ssix", b"styp", b"emsg")


def _is_plain_mov(path: str) -> bool:
    """True when `path` is an unfragmented MP4/MOV: a complete moov index, no movie fragments.
    Reads a few box headers only (the size field of each box says where the next one starts)."""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        pos, seen_moov = 0, False

        def header(at: int, limit: int):
            f.seek(at)
            h = f.read(16)
            if len(h) < 8:
                return None
            n, kind, hl = int.from_bytes(h[:4], "big"), h[4:8], 8
            if n == 1:
                if len(h) < 16:
                    return None
                n, hl = int.from_bytes(h[8:16], "big"), 16
            elif n == 0:
                n = limit - at
            return (n, kind, hl) if hl <= n <= limit - at else None

        for _ in range(100000):
            if pos >= size:
                break
            box = header(pos, size)
            if box is None:
                return False
            n, kind, hl = box
            if kind in _FRAGMENT_BOXES:
                return False
            if kind == b"moov":
                seen_moov = True
                at, end = pos + hl, pos + n
                for _ in range(100000):
                    if at >= end:
                        break
                    child = header(at, end)
                    if child is None:
                        return False
                    if child[1] == b"mvex":
                        return False
                    at += child[0]
                else:
                    return False
            pos += n
        else:
            return False
        return seen_moov and pos == size


class KeyframeScanCancelled(Exception):
    """scan_keyframes() was stopped by its `cancelled` callback."""


WALK_BUDGET = 10.0   # seconds: an index walk expected to take longer than this (a dense index, such
                     # as all-intra video) is left to ffprobe; measured warm, 2+ seeks per
                     # keyframe at 5,700 keyframes/s (GOP 1, H.264) to 25,000/s (ProRes), so about
                     # 57,000+ keyframes (30+ minutes of all-intra at 30 fps) go to ffprobe
WALK_CHECK_EVERY = 64   # keyframes between looks at the projected time


def _keyframes_from_index(path: str, cancelled=None) -> tuple[list[float], dict[float, float]] | None:
    """The keyframes of an unfragmented MP4/MOV read from the container's own index, without
    reading the file's packets. A seek (forward, to a keyframe) lands on the first keyframe whose
    index time is at least the one asked for. That index time is not the keyframe's pts or dts (it
    is shifted by the edit list and the B-frame delay, by a different amount in different files),
    so it is found by searching: the times that land on keyframe N are an unbroken range ending at
    its index time T, and one step past T lands on keyframe N + 1. Each T is searched for starting
    from the length of the last range, which for a regular GOP takes two seeks per keyframe.
    Times are rounded to six decimals like ffprobe prints them. None when the file is not one
    this is known to give the same list for. A walk that cannot be shown complete (a seek that
    failed before the end, or one expected to take over WALK_BUDGET seconds) gives None too.
    cancelled() returning True raises KeyframeScanCancelled."""
    if not _is_plain_mov(path):
        return None
    with av.open(path) as c:
        if not {"mov", "mp4"} & set(c.format.name.split(",")):
            return None
        st = c.streams.video[0]
        tb = st.time_base
        q = tb.numerator / tb.denominator   # (the double ffprobe multiplies by)
        seeks = 0

        def packet_at(ts=None):
            """(pts, dts, is keyframe) of the first packet of the stream, after a seek to `ts`
            (none: from the start); None when there is no keyframe to land on."""
            nonlocal seeks
            if cancelled is not None and cancelled():
                raise KeyframeScanCancelled
            if ts is not None:
                seeks += 1
                if seeks > 400_000:
                    raise ValueError("too many seeks")
                try:
                    c.seek(ts, stream=st, backward=False, any_frame=False)
                except av.error.FFmpegError:
                    return None
            pk = next((p for p in c.demux(st) if p.size), None)
            if pk is None:
                return None
            pts, dts = pk.pts, pk.dts
            if pts is None and dts is None:
                raise ValueError("a keyframe without a timestamp")
            if pts is None:
                pts = dts
            return pts, (pts if dts is None else dts), pk.is_keyframe

        first = packet_at()
        if first is None or not first[2]:
            return None
        cur = first
        lo = min(cur[0], cur[1]) - 1     # a time that lands on the first keyframe (checked below)
        if packet_at(lo) != cur:
            return None
        probe = max(cur[0], lo)
        kfs: dict[float, float] = {}
        first_pts, began = cur[0], time.monotonic()
        length = (st.duration * q if st.duration else (c.duration or 0) / 1_000_000)
        for _ in range(10_000_000):
            n = len(kfs)
            if n >= WALK_CHECK_EVERY and n % WALK_CHECK_EVERY == 0:
                spent = time.monotonic() - began
                spacing = (cur[0] - first_pts) * q / n
                if spent > WALK_BUDGET or (spacing > 0 and length > 0 and spent / n * (length / spacing) > WALK_BUDGET):
                    return None      # (too many keyframes to walk: ffprobe reads the file in about that time)
            kfs[float(f"{cur[0] * q:.6f}")] = float(f"{cur[1] * q:.6f}")
            seen: dict[int, tuple | None] = {}

            def lands_on_cur(ts: int) -> bool:
                seen[ts] = packet_at(ts)
                return seen[ts] == cur

            # lo lands on `cur`: find the first time that does not, hi
            start = lo
            if probe > lo and not lands_on_cur(probe):
                hi = probe
            else:
                if probe > lo:
                    lo = probe
                step = 1
                while True:
                    if lands_on_cur(lo + step):
                        lo += step
                        step *= 2
                        if step > 2 ** 40:
                            raise ValueError("no end to a keyframe's range")
                    else:
                        hi = lo + step
                        break
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if lands_on_cur(mid):
                    lo = mid
                else:
                    hi = mid
            nxt = seen[hi]
            if nxt is None:      # nothing after this keyframe: it was the last
                break
            if not nxt[2] or nxt[0] <= cur[0] or nxt[1] <= cur[1]:
                raise ValueError("the index does not step from keyframe to keyframe")
            probe = hi + (hi - start) - 1   # (the next keyframe's range is probably as long as this one's)
            lo, cur = hi, nxt
        else:
            return None
        # Complete? A seek back from past the end must land on the last keyframe found; a seek
        # that failed before the end would have cut the list short.
        packet_at_end = None
        try:
            c.seek(max(cur[0], cur[1]) + 2 ** 40, stream=st, backward=True, any_frame=False)
            packet_at_end = packet_at()
        except av.error.FFmpegError:
            return None
        if packet_at_end != cur:
            return None
        if st.duration and tb:
            end = float(f"{(st.start_time or 0) * q:.6f}") + st.duration * q
            if max(kfs) > end + 1.0:   # a keyframe past the end of the video: the index is not to be trusted
                return None
    return sorted(kfs), kfs


def scan_keyframes(path: str, on_start=None, cancelled=None) -> tuple[list[float], dict[float, float]]:
    """Keyframe timestamps of the first video stream.

    Returns the sorted keyframe pts and a pts -> dts map. An unfragmented MP4/MOV gives them from
    its index at once; any other file (or one the index does not give a sane list for) has its
    packets walked by ffprobe, which reads the whole file. -fflags +genpts fills in pts that the
    container doesn't store (AVI with B-frames), the same way the decoder labels those frames;
    files that do store pts give the same list either way.

    cancelled() returning True stops the index walk with KeyframeScanCancelled, and ffprobe is
    not started after that (on_start(proc) still lets a caller kill a running ffprobe).
    """
    try:
        found = _keyframes_from_index(path, cancelled)
    except KeyframeScanCancelled:
        raise
    except Exception:  # noqa: BLE001  (any trouble with the index: ffprobe has the last word)
        found = None
    if found is not None and found[0]:
        return found
    if cancelled is not None and cancelled():
        raise KeyframeScanCancelled
    return _scan_keyframes_ffprobe(path, on_start)


def _scan_keyframes_ffprobe(path: str, on_start=None) -> tuple[list[float], dict[float, float]]:
    out = _run([
        "ffprobe", "-v", "error", "-fflags", "+genpts", "-select_streams", "v:0",
        "-show_entries", "packet=pts_time,dts_time,flags",
        "-of", "csv=p=0", path,
    ], on_start)
    kfs: dict[float, float] = {}
    for line in out.splitlines():
        parts = line.strip().split(",")
        if len(parts) < 3:
            continue
        pts, dts, flags = parts[0], parts[1], parts[2]
        if "K" not in flags:
            continue
        has_pts, has_dts = pts not in ("", "N/A"), dts not in ("", "N/A")
        if not (has_pts or has_dts):
            continue
        p = float(pts) if has_pts else float(dts)
        kfs[p] = float(dts) if has_dts else p
    return sorted(kfs), kfs
