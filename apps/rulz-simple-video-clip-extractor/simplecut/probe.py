"""Probe a video with ffprobe: stream info + list of keyframe timestamps."""
from __future__ import annotations

import json
import shutil
from array import array
from bisect import bisect_left, bisect_right
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

CREATE_NO_WINDOW = 0x08000000  # keep console windows from popping up on Windows
# A picture track's clock stepping back or ahead by more than this (seconds) is where joined recordings
# meet (joins.py splits a file there).
JOIN_BACK = 0.1
JOIN_AHEAD = 10.0


def _run(args: list[str], on_start=None) -> str:
    """Run ffprobe and return its output. on_start(proc) receives the process, so another thread
    can kill a long scan; a killed scan raises RuntimeError like any failure."""
    try:
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                creationflags=CREATE_NO_WINDOW, encoding="utf-8", errors="replace")
    except FileNotFoundError as e:   # (its own text reads as if the video was missing)
        raise RuntimeError(f"{args[0]} was not found. Install ffmpeg (e.g. winget install Gyan.FFmpeg) "
                           "and start the app again.") from e
    if on_start is not None:
        on_start(proc)
    out, err = proc.communicate()
    if proc.returncode != 0:
        # ffprobe's own message ("Invalid data found when processing input", ...) says what's wrong
        msg = (err or "").strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"ffprobe failed: {msg}")
    return out


LINE_BLOCK = 1 << 16   # characters of a listing split into lines at a time


def each_line(out: str) -> Iterator[str]:
    """The lines of a packet listing that hold anything, one at a time: a two-hour video has hundreds of
    thousands, and a list of them takes several times the memory of the text. (Split in blocks, which is
    as fast as splitting it whole.)"""
    a = 0
    while a < len(out):
        b = out.find("\n", a + LINE_BLOCK) + 1 or len(out)
        yield from filter(None, out[a:b].splitlines())
        a = b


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
    audio_start_time: float | None = None   # first pts of the audio in seconds (None: not known)
    audio_rate: int = 0            # Hz of the first audio track (0: not known)
    rotation: int = 0              # clockwise degrees the source asks players to apply
    mirrored: bool = False         # the source also asks them to flip the picture (display matrix)
    has_b_frames: int = 0          # decoder reorder delay (frames); 0 = no B-frames
    rate: str = ""                 # exact frame rate as ffprobe gives it, e.g. "30000/1001"
    pix_fmt: str = ""
    color_space: str = ""          # colour tags ("" when the file has none), ffmpeg names
    color_range: str = ""
    color_primaries: str = ""
    color_transfer: str = ""
    keyframes: list[float] = field(default_factory=list)  # sorted pts seconds
    keyframe_dts: dict[float, float] = field(default_factory=dict)  # pts -> dts seconds
    # keyframe pts -> where (dts seconds) a lossless cut that ends there must stop to keep the frames
    # shown before that keyframe but stored after it; only keyframes with such frames (open GOPs)
    open_cuts: dict[float, float] = field(default_factory=dict)
    hidden_end: float | None = None   # pts of the keyframe an MP4's edit list hides at its end
    steady_clock: bool = False        # scanned, and neither picture nor sound jumps in time (.mpg, .vob only)
    # scanned, and the picture's clock steps back or far ahead somewhere (recordings joined into one file,
    # see joins.py); the limits are the ones that decide where a recording ends there
    clock_jumps: bool = False
    duration_is_files: bool = False   # `duration` is the whole file's: the video track gave none of its own
    # What the scan saw of the shown frames: the largest pts and the smallest step between two of them. None
    # before the scan, and for an H.264 or HEVC AVI, where the pts of the scan are in no proper order.
    last_pts: float | None = None
    min_gap: float | None = None

    def set_keyframes(self, kfs: list[float], dts: dict[float, float]):
        """Take what scan_keyframes() found."""
        self.keyframes, self.keyframe_dts = kfs, dts
        self.open_cuts = getattr(dts, "open_cuts", {})
        self.hidden_end = getattr(dts, "hidden_end", None)
        self.steady_clock = getattr(dts, "steady_clock", False)
        self.clock_jumps = getattr(dts, "clock_jumps", False)
        self.last_pts = getattr(dts, "last_pts", None)
        self.min_gap = getattr(dts, "min_gap", None)
        if self.hidden_end is not None and self.hidden_end > self.start_time:
            # (the stream's own duration still counts the hidden frame)
            self.duration = min(self.duration, self.hidden_end - self.start_time)
        if self.last_pts is not None and not self.clock_jumps:
            # Some .mpg and AVI files say they end at or before their last frame's time, and a clip to the end
            # would lose that frame. An FLV only knows how long the file is, and sound that runs past the
            # picture leaves a stretch with no frames. (A last frame that is shown longer or shorter than the
            # others is right as it is.)
            length = self.last_pts + self.frame_duration - self.start_time
            if self.end_time <= self.last_pts + 1e-3 or (self.duration_is_files and length < self.duration):
                self.duration = length

    @property
    def frame_duration(self) -> float:
        return 1.0 / self.fps if self.fps > 0 else 1 / 30

    @property
    def end_time(self) -> float:
        return self.start_time + self.duration

    @property
    def keyframe_tolerance(self) -> float:
        """How far from a keyframe (seconds) a time still counts as being on it: half a frame. With a
        variable frame rate the average frame can span several real ones, so there it is half the smallest
        step between two frames (at least 1 ms, for times a container rounds to that)."""
        fd = self.frame_duration
        if self.min_gap is not None and self.min_gap < 0.75 * fd:
            return min(max(self.min_gap / 2, 0.001), fd / 2)
        return fd / 2

    # --- keyframe helpers (binary search: `keyframes` is sorted) ------------
    def is_keyframe_time(self, t: float) -> bool:
        return self.keyframe_at(t) is not None

    def keyframe_at(self, t: float) -> float | None:
        """The first keyframe within half a frame of t."""
        tol = self.keyframe_tolerance
        kfs = self.keyframes
        i = bisect_left(kfs, t - tol)
        if i < len(kfs) and kfs[i] <= t + tol:
            return kfs[i]
        return None

    def next_keyframe(self, t: float) -> float | None:
        tol = self.keyframe_tolerance
        i = bisect_right(self.keyframes, t + tol)
        return self.keyframes[i] if i < len(self.keyframes) else None

    def prev_keyframe(self, t: float) -> float | None:
        tol = self.keyframe_tolerance
        i = bisect_left(self.keyframes, t - tol)
        return self.keyframes[i - 1] if i > 0 else None


def probe(path: str) -> VideoInfo:
    """Stream info and keyframes. The app calls the two halves separately so the video can be
    shown before the (slower) keyframe scan finishes."""
    info = probe_streams(path)
    info.set_keyframes(*scan_keyframes(path, clock=needs_clock_check(info), avi=avi_reordered(info)))
    return info


def is_dash_manifest(path: str) -> bool:
    """A DASH manifest (XML), whatever its name: ffprobe would open every file it points to, a network share
    included, and the app can't decode it anyway."""
    try:
        with open(path, "rb") as f:
            head = f.read(1 << 20)
    except OSError:
        return False   # (ffprobe reports it)
    return b"<mpd" in head.split(b"\0", 1)[0].lower()   # (ffmpeg takes any letter case)


def probe_streams(path: str, on_start=None) -> VideoInfo:
    """Container and stream info (fast: reads the header only). on_start: see _run(); a file on a sleeping
    disk or in a cloud folder can still take many seconds."""
    if is_dash_manifest(path):
        raise ValueError("This is a streaming playlist (DASH) that points to other files, not a video. "
                         "Open the video file itself.")
    info = VideoInfo(path=path)

    fmt = json.loads(_run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", path,
    ], on_start))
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
            info.audio_rate = int(s.get("sample_rate", 0) or 0)
            if s.get("start_time") not in (None, "", "N/A"):
                info.audio_start_time = float(s["start_time"])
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
        info.duration_is_files = not tag
    for sd in vstream.get("side_data_list", []) or []:
        if "rotation" in sd:
            # ffprobe reports counter-clockwise-positive; we keep clockwise.
            info.rotation = int(round(-float(sd["rotation"]))) % 360
        if "displaymatrix" in sd:
            info.mirrored = _is_mirror(sd["displaymatrix"])
    return info


def _is_mirror(matrix: str) -> bool:
    """Whether a display matrix as ffprobe prints it (three lines, "00000000: a b u") flips the picture
    besides turning it: its determinant is negative then."""
    try:
        rows = [row.split(":")[1].split() for row in matrix.splitlines() if ":" in row]
        (a, b), (c, d) = ([int(x) for x in row[:2]] for row in rows[:2])
    except (ValueError, IndexError):
        return False
    return a * d - b * c < 0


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


class KeyframeScanCancelled(Exception):
    """scan_keyframes() was stopped by its `cancelled` callback."""


class KeyframeTimes(dict):
    """The pts -> dts map of scan_keyframes(), with what else the same pass found (see VideoInfo)."""

    def __init__(self):
        super().__init__()
        self.open_cuts: dict[float, float] = {}
        self.hidden_end: float | None = None
        self.steady_clock = False
        self.clock_jumps = False
        self.last_pts: float | None = None
        self.min_gap: float | None = None
        self.packets: list[str] = []                 # (an AVI) dts of every picture packet, as written
        self.places: list[tuple[int, float]] = []    # (number of its packet, pts) of each keyframe


def needs_clock_check(info: VideoInfo) -> bool:
    """Whether a re-encode wants to know if the file's clock jumps (MPEG-PS, see reencode_input)."""
    return "mpeg" in info.container.split(",")


NO_TIME = -(2 ** 63)     # ffmpeg's number for a time that isn't known


def avi_reordered(info: VideoInfo) -> str:
    """The codec of an AVI whose frames are stored in another order than shown, else "". An AVI stores no
    pts, so the scan has to find out more about those (see scan_keyframes)."""
    return info.codec if "avi" in info.container.split(",") and info.has_b_frames > 0 else ""


# Xvid and DivX store a B-frame in one packet with the frame it needs, and a placeholder of a few bytes
# where the next frame would be. It may carry the keyframe's flag. The placeholder is a frame header alone,
# at most 7 bytes; a real B-frame in which nothing moves has a bit more per 16x16 block (8 bytes at 32x32).
PLACEHOLDER_BYTES = 7


def scan_keyframes(path: str, on_start=None, cancelled=None,
                   clock: bool = False, avi: str = "") -> tuple[list[float], dict[float, float]]:
    """Keyframe timestamps: walk the packets of the first video stream (reads the whole file).

    Returns the sorted keyframe pts and a pts -> dts map (a KeyframeTimes). -fflags +genpts fills
    in pts that the container doesn't store (AVI with B-frames), the same way the decoder labels
    those frames; files that do store pts give the same list either way.

    cancelled() returning True before ffprobe starts raises KeyframeScanCancelled (on_start(proc)
    still lets a caller kill a running ffprobe). clock: also see if the times jump (steady_clock).
    avi: what avi_reordered() says. The pts +genpts makes up have the right order for MPEG-2 and MPEG-4
    Part 2 only, so for H.264 and HEVC a second pass finds the open GOPs in the video itself.
    """
    if cancelled is not None and cancelled():
        raise KeyframeScanCancelled
    kfs, found = _scan_keyframes_ffprobe(path, on_start, clock, avi)
    if avi in ("h264", "hevc"):
        if cancelled is not None and cancelled():
            raise KeyframeScanCancelled
        found.open_cuts = _open_cuts_from_video(path, found.places, found.packets, on_start)
    found.packets, found.places = [], []       # (one entry per frame, and the video keeps this object)
    return kfs, found


def _open_cuts_from_video(path: str, keys: list[tuple[int, float]], packets: list[str],
                          on_start=None) -> dict[float, float]:
    """VideoInfo.open_cuts of an H.264 or HEVC AVI. keys: (number of its packet, pts) of each keyframe;
    packets: the dts of every picture packet, as ffprobe wrote them.

    ffmpeg's dts2pts filter reads the frames' order from the video. {} when this ffmpeg can't (HEVC needs
    a newer one than H.264): cuts then stop in front of the Out keyframe. Some of the last packets of a
    file get a guess, with a dts of the filter's own or no pts: those aren't taken for leading packets."""
    try:
        out = _run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-map", "0:v:0", "-c", "copy",
                    "-copyts", "-bsf:v", "dts2pts", "-f", "framecrc", "-"], on_start)
    except (RuntimeError, OSError):
        return {}
    lines = out.splitlines()
    scale = next((Fraction(x.split(":")[1].strip()) for x in lines if x.startswith("#tb 0:")), None)
    lines = [x for x in lines if x and not x.startswith("#")]
    if scale is None or len(lines) != len(packets) or "N/A" in packets:
        return {}

    def shown(n: int) -> int | None:
        """The pts of packet n, None for a guess."""
        d, p = (int(x) for x in lines[n].split(",")[1:3])
        return p if p != NO_TIME and abs(float(d * scale) - float(packets[n])) < 1e-5 else None

    cuts = {}
    for n, k in keys:
        key, end = shown(n), n + 1
        while key is not None and end < len(lines) and (p := shown(end)) is not None and p < key:
            end += 1
        if end > n + 1:
            # halfway to the next packet, as in the scan; or half a frame on when nothing follows
            last = float(packets[end - 1])
            after = float(packets[end]) if end < len(packets) else 2 * last - float(packets[end - 2])
            cuts[k] = (last + after) / 2
    return cuts


def _video_packets(out: str, found: KeyframeTimes) -> Iterator[str]:
    """The first video stream's packets, without their first two fields, of a listing of all packets
    ("type,stream,pts,dts,flags"). After the last one, found.steady_clock says whether its times and the
    first sound track's run on steadily.
    ffmpeg corrects a step of 0.1 s back or 10 s ahead in a track, or 10 s between the tracks where one
    starts. The limits here are tighter: a steady file called unsteady is only exported the older way."""
    tracks = {tuple(r[:2]) for x in each_line(out) if len(r := x.split(",", 2)) == 3}
    first = {kind: min((int(n) for k, n in tracks if k == kind and n.isdigit()), default=None)
             for kind in ("video", "audio")}
    kinds = {(k, n): k for k, n in tracks if k in first and n.isdigit() and int(n) == first[k]}
    steady = True
    last: dict[str, float] = {}      # per track
    before = None                    # the packet before, of either
    for x in each_line(out):
        kind, _, rest = x.partition(",")
        stream, _, rest = rest.partition(",")
        if (kind := kinds.get((kind, stream))) is None or not rest:
            continue
        if kind == "video":
            yield rest
        dts = rest.split(",")[1]
        if dts in ("", "N/A"):
            continue
        t = float(dts)
        if kind in last:
            steady = steady and -0.05 <= t - last[kind] <= 5
        elif before is not None:
            steady = steady and abs(t - before) <= 5
        last[kind] = before = t
    found.steady_clock = steady


def _scan_keyframes_ffprobe(path: str, on_start=None, clock: bool = False,
                            avi: str = "") -> tuple[list[float], dict[float, float]]:
    out = _run([
        "ffprobe", "-v", "error", "-fflags", "+genpts", *([] if clock else ["-select_streams", "v:0"]),
        "-show_entries", f"packet={'codec_type,stream_index,' if clock else ''}pts_time,dts_time,flags{',size' if avi == 'mpeg4' else ''}",
        "-of", "csv=p=0", path,
    ], on_start)
    kfs = KeyframeTimes()
    packed = avi == "mpeg4"
    lines = _video_packets(out, kfs) if clock else each_line(out)
    # The keyframe whose leading packets (stored after it, shown before it) are being read, and the
    # dts of the last one seen. They follow their keyframe directly; the first packet after them
    # ends the run. A packet without the time needed ends it too, with nothing recorded.
    lead_key = lead_dts = past_lead = None
    # The dts of the previous picture packet (see clock_jumps): a step back by more than 0.1 s or ahead
    # by more than 10 s, the limits joins.plan() splits a file at. Seen here for every file and every
    # container, so the scan costs no second run of ffprobe.
    last_dts = None
    # Packets an edit list hides (D flag), as (pts, is a keyframe), until a later packet is shown
    # after them: what is left at the end of the file lies past the visible end.
    hidden: list[tuple[float, bool]] = []
    shown = False
    times = array("d")           # pts of the shown frames
    for line in lines:
        parts = line.strip().split(",")
        if len(parts) < 3:
            continue
        pts, dts, flags = parts[0], parts[1], parts[2]
        if packed:
            size, flags = parts[2], parts[3]
            if int(size) <= PLACEHOLDER_BYTES:
                # No frame of its own. After leading packets it goes with them: the decoder gives out
                # the last of them only when it comes. (Right after the keyframe: that one's packet
                # holds the only leading frame.)
                if lead_key is not None and dts not in ("", "N/A"):
                    lead_dts = float(dts)
                    past_lead = 2 * lead_dts - last_dts if last_dts is not None else lead_dts
                continue
        is_key, is_hidden = "K" in flags, "D" in flags
        if dts not in ("", "N/A"):
            if last_dts is not None and not -JOIN_BACK <= float(dts) - last_dts <= JOIN_AHEAD:
                kfs.clock_jumps = True
            last_dts = float(dts)
        if avi:
            kfs.packets.append(dts)
        shown = shown or not is_hidden
        if not is_hidden and pts not in ("", "N/A"):
            times.append(float(pts))
        if not (is_key or is_hidden or hidden or lead_key is not None):
            continue
        has_pts, has_dts = pts not in ("", "N/A"), dts not in ("", "N/A")
        p = float(pts) if has_pts else None
        d = float(dts) if has_dts else None
        if lead_key is not None:
            if p is not None and p < lead_key and d is not None:
                lead_dts = lead_dts if is_hidden else d   # (a frame the edit list hides isn't missed)
            else:
                if lead_dts is not None and p is not None and p > lead_key and d is not None:
                    # halfway to this packet, so that rounding can't let it through as well
                    kfs.open_cuts[lead_key] = (lead_dts + d) / 2
                lead_key = lead_dts = None
        if p is not None:
            if is_hidden:
                hidden.append((p, is_key))
            elif hidden:
                hidden = [h for h in hidden if h[0] > p]
        if not is_key or (p is None and d is None):
            continue
        k = p if p is not None else d
        kfs[k] = d if d is not None else k
        if avi:
            kfs.places.append((len(kfs.packets) - 1, k))
        if p is not None and d is not None:
            lead_key = p
    if lead_dts is not None and lead_dts < lead_key:
        kfs.open_cuts[lead_key] = lead_key   # nothing follows the leading packets
    elif lead_dts is not None and packed:
        kfs.open_cuts[lead_key] = past_lead   # (the placeholder after them is the last packet)
    if times and avi not in ("h264", "hevc"):
        shown_at = np.sort(np.frombuffer(times))
        kfs.last_pts = float(shown_at[-1])
        gaps = np.diff(shown_at)
        gaps = gaps[gaps > 0]
        kfs.min_gap = float(gaps.min()) if len(gaps) else None
    # A keyframe hidden there (the Out keyframe of a lossless cut, see mp4edit.py) is no frame to
    # go to, so it isn't listed; the maps keep it, for a cut to the end of this video.
    past_end = {p for p, is_key in hidden if is_key} if shown else set()
    if len(past_end) == len(hidden) == 1:
        kfs.hidden_end = hidden[0][0]
    return sorted(kfs.keys() - past_end), kfs
