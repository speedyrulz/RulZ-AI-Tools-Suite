"""Build and run ffmpeg export commands (lossless stream copy or NVENC re-encode)."""
from __future__ import annotations

import math
import os
import re
from bisect import bisect_left
from dataclasses import dataclass, replace
from fractions import Fraction

import av
from PySide6.QtCore import QObject, QProcess, Signal

from .framegrid import rate_text, same_rate
from .mp4edit import hide_last_frame, last_frame_is_hidden
from .probe import VideoInfo

NVENC_CODECS = {
    "H.264 (h264_nvenc)": "h264_nvenc",
    "HEVC / H.265 (hevc_nvenc)": "hevc_nvenc",
    "AV1 (av1_nvenc)": "av1_nvenc",
}

ROTATE_FILTERS = {90: "transpose=1", 180: "transpose=1,transpose=1", 270: "transpose=2"}

# Label -> exact ffmpeg rate. NTSC rates are stored as fractions, not rounded decimals.
FPS_PRESETS = {
    "Same as source": None,
    "23.976 (24000/1001)": "24000/1001",
    "24": "24",
    "25": "25",
    "29.97 (30000/1001)": "30000/1001",
    "30": "30",
    "50": "50",
    "59.94 (60000/1001)": "60000/1001",
    "60": "60",
    "120": "120",
}


def parse_fps(text: str) -> str | None:
    """Turn a preset label or a typed value like '48', '23.976' or '24000/1001' into an ffmpeg rate."""
    text = text.strip()
    if not text or text in FPS_PRESETS:
        return FPS_PRESETS.get(text)
    token = re.sub(r"\s*/\s*", "/", text).split()[0]      # ("24000 / 1001" is one rate, "30 fps" is 30)
    if "/" in token:
        num, den = token.split("/", 1)
        if num.strip().isdigit() and den.strip().isdigit() and int(num) > 0 and int(den) > 0:
            return f"{int(num)}/{int(den)}"
        raise ValueError(f"Bad frame rate: {text}")
    try:
        v = float(token)
    except ValueError as e:
        raise ValueError(f"Bad frame rate: {text}") from e
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"Bad frame rate: {text}")
    return f"{v:g}"


COPYABLE_AUDIO_IN_MP4 = ("aac", "mp3", "ac3", "eac3", "opus", "alac")
MP4_MP3_MIN_RATE = 16000        # ffmpeg writes no MP3 below this into an MP4 (old camera and screen recordings)


@dataclass
class ExportSettings:
    """Export options. The field defaults are THE default export settings: the
    export dialog starts from them and Quick export uses them as-is."""
    mode: str = "lossless"          # "lossless" | "nvenc"
    codec: str = "h264_nvenc"
    cq: int = 18                    # constant-quality value for NVENC (lower = better)
    preset: str = "p5"
    audio: str = "copy"             # "copy" | "aac" | "none"
    rotation: int = 0               # extra clockwise rotation chosen in the app (0/90/180/270)
    hflip: bool = False             # mirror horizontally (applied after rotation)
    fps: str | None = "24"          # output frame rate for re-encode, e.g. "30" or "24000/1001"; None = source
    crop: tuple[int, int, int, int] | None = None   # (x, y, w, h) in the rotated frame
    out_size: tuple[int, int] | None = None         # scale the (cropped) video to (w, h)
    lut_path: str | None = None                     # 1D .cube colour correction (skin-tone match)
    # Distortion repair (simplecut.repair.export.RepairExport), re-encode only. With it the export
    # runs through Python (make_export_job), and crop is in the corrected frame.
    repair: object | None = None
    # Exactly this many frames in the finished clip, whatever the range's own length rounds to
    # (re-encodes with fps set only, see exact_frames).
    frames: int | None = None


def exact_frames(s: ExportSettings) -> int | None:
    """The frame count a re-encode has to give, or None. A lossless cut keeps the source's frames."""
    return s.frames if s.mode != "lossless" and s.frames and s.fps else None


def reencode_end(start: float, end: float, s: ExportSettings) -> float:
    """Where a re-encode stops reading. For an exact count that is half an output frame after its end: the
    frame-rate filter lays the frames on a grid counted from the keyframe, so the last one can come up to a
    frame after start + (frames - 1) / fps. That can let one more through, which -frames:v stops."""
    n = exact_frames(s)
    return end if n is None else start + float((n + Fraction(1, 2)) / Fraction(s.fps))


def under_a_frame(length: float, rate: str) -> bool:
    """Whether a clip of this many seconds is shorter than one frame at an output rate (an ffmpeg one). The
    frame-rate filter then only writes a frame when its grid happens to have a place in the clip."""
    return length * float(Fraction(rate)) < 1 - 1e-4


def gop_frames(info: VideoInfo, s: ExportSettings) -> int:
    """One keyframe per second of output, so exported clips step and cut cleanly later.

    NVENC's default is one keyframe every 250 frames, which makes frame stepping
    slow and leaves almost no lossless cut points.
    """
    fps = info.fps
    if s.fps:
        try:
            fps = float(Fraction(s.fps))
        except (ValueError, ZeroDivisionError):
            pass
    return max(1, round(fps))


# Demuxers that seek by decode timestamp (no AVFMT_SEEK_TO_PTS). For them ffmpeg aims an input
# -ss 3/23 s early whenever the video has B-frames, which lands on the keyframe before In.
DTS_SEEKING_FORMATS = ("matroska", "flv", "avi")
DTS_SEEK_HEURISTIC = 3 / 23


ROTATION_FLAG_FORMATS = ("mov", "mp4", "matroska", "webm")       # ffprobe format names
ROTATION_FLAG_EXTS = (".mp4", ".m4v", ".mov", ".qt", ".3gp", ".mkv", ".mk3d", ".webm")

# ffmpeg picks the output format by the file's extension, and a lossless cut keeps the source's. For .m4v it
# takes one that holds no HEVC or Opus, and these others it doesn't know at all.
MUXER_BY_EXT = {".m4v": "mp4", ".tp": "mpegts", ".trp": "mpegts", ".divx": "avi", ".qt": "mov",
                ".mpe": "vob", ".mod": "vob", ".m2p": "vob", ".mk3d": "matroska"}


def keeps_rotation_flag(container: str, out_path: str | None = None) -> bool:
    """Whether a lossless cut can store a display rotation: MP4/MOV and Matroska/WebM do;
    MPEG-TS, AVI and FLV silently drop ffmpeg's -display_rotation. out_path: the file being
    written, when it is known (its extension picks the container)."""
    if out_path is not None:
        return os.path.splitext(out_path)[1].lower() in ROTATION_FLAG_EXTS
    return any(f in container.split(",") for f in ROTATION_FLAG_FORMATS)


def ends_with_video(info: VideoInfo, end: float) -> bool:
    """An exclusive end inside the last frame (or past it) includes the last frame: nothing
    follows it to cut off. A fixed-length clip of 2.01 s at 30 fps moved to the end ends there."""
    return end > info.end_time - info.frame_duration + 1e-4


def end_keyframe(info: VideoInfo, end: float) -> float | None:
    """The keyframe a lossless cut ending at `end` stops in front of, when that ends the clip
    exactly: a keyframe at the end or up to half a frame after it (less with a variable frame rate, see
    keyframe_tolerance: the clip's last frame could fall in between). A keyframe just *before* an
    exclusive end is the clip's own last frame (a 2.01 s box at 30 fps that ends 0.01 s after a
    keyframe holds it), and cutting there would lose it. A tenth of a frame before still counts,
    for timestamps rounded by the container (Matroska stores milliseconds)."""
    tol = info.keyframe_tolerance
    kfs = info.keyframes
    i = bisect_left(kfs, end - min(info.frame_duration / 10, tol))
    if i < len(kfs) and kfs[i] <= end + tol:
        return kfs[i]
    return None


def lossless_start_ok(info: VideoInfo, start: float) -> bool:
    """A stream copy can start exactly here: on a keyframe, or at the first frame. Only at the first frame
    in a WMV/ASF with B-frames: its times are a frame off there."""
    if start <= info.start_time + 1e-4:
        return True
    return info.is_keyframe_time(start) and not ("asf" in info.container.split(",") and info.has_b_frames)


def seeks_too_early(info: VideoInfo) -> bool:
    """Whether an input seek can land one or more keyframes before the In keyframe, which a stream copy would
    then keep: WMV/ASF and Ogg."""
    return any(f in info.container.split(",") for f in ("asf", "ogg")) and not info.has_b_frames


def lossless_end_ok(info: VideoInfo, end: float) -> bool:
    """A stream copy can end exactly here: in front of a keyframe, or with the video's last frame."""
    return ends_with_video(info, end) or end_keyframe(info, end) is not None


def lossless_can_rotate(info: VideoInfo) -> bool:
    """Whether a rotated lossless cut can be written. The rotation goes in the container's
    display matrix, and files whose container has none are cut to MKV instead; but an AVI with
    B-frames stores no presentation timestamps, and ffmpeg can't write its packets to MKV
    ("unknown timestamp"). -fflags +genpts rebuilds them for MPEG-4 Part 2 but puts H.264's
    B-pyramid frames out of order, so rotating such a file needs a re-encode. (MPEG-1/2 in an MPEG-PS
    does take +genpts, see build_command.)"""
    return keeps_rotation_flag(info.container) or not (
        "avi" in info.container.split(",") and info.has_b_frames)


def lossless_seek_nudge(info: VideoInfo, start: float | None = None) -> float:
    """Seconds to add to a lossless input -ss so ffmpeg's own early aim lands on the In keyframe
    (at `start`) again. 1 ms extra keeps it from falling just short of it.

    FLV and AVI are searched by dts, which is earlier than the keyframe's pts: an aim at the pts
    lands on the next keyframe when that one is only a few frames on. (Matroska's index has pts.)"""
    container = info.container.split(",")
    if not (info.has_b_frames and any(f in container for f in DTS_SEEKING_FORMATS)):
        return 0.0
    k = info.keyframe_at(start) if start is not None and "matroska" not in container else None
    ahead = max(start - info.keyframe_dts.get(k, k), 0.0) if k is not None else 0.0
    return DTS_SEEK_HEURISTIC + 0.001 - ahead


def ts_seek_shift(info: VideoInfo, start: float) -> float:
    """Seconds to take off a lossless input -ss (and add to -t) so an MPEG-TS cut doesn't start a
    GOP late.

    An MPEG-TS seek lands on the last video packet whose dts is not past the aim, and the copy then
    waits for a keyframe. ffmpeg aims 3/23 s before -ss when the video has B-frames, which is
    enough while the In keyframe's dts is at most that far ahead of its pts. With more reordering
    (HEVC from x265) the aim falls behind the keyframe and the next one starts the clip. Then aim
    1 ms past the keyframe's dts, which lands on the keyframe itself."""
    if "mpegts" not in info.container.split(","):
        return 0.0
    k = info.keyframe_at(start)
    if k is None:
        return 0.0
    late = start - info.keyframe_dts.get(k, k) - (DTS_SEEK_HEURISTIC if info.has_b_frames else 0.0)
    return max(late - 0.001, 0.0)


def out_keyframe(info: VideoInfo, end: float) -> float | None:
    """The keyframe a lossless cut ending at `end` has to stop at: the one at Out, or at the end of
    the video the one its edit list hides there (an exported MP4 opened again). None: no limit."""
    return info.hidden_end if ends_with_video(info, end) else end_keyframe(info, end)


def open_cut(info: VideoInfo, end: float) -> float | None:
    """Where (dts) a lossless cut ending at `end` has to stop when its Out keyframe must stay in the
    file: the frames shown just before that keyframe are stored after it and need it to decode
    (open GOPs: HEVC from x265, some H.264, MPEG-2). None when nothing is stored like that.

    AVI stores no pts. For MPEG-2 and MPEG-4 Part 2 the ones ffprobe makes up show these frames correctly,
    for H.264 and HEVC the scan finds them in the video itself (probe.scan_keyframes)."""
    if "avi" in info.container.split(",") and info.codec not in ("mpeg2video", "mpeg4", "h264", "hevc"):
        return None
    k = out_keyframe(info, end)
    return None if k is None else info.open_cuts.get(k)


def has_extra_frame(info: VideoInfo, end: float) -> bool:
    """A lossless cut ending here holds one frame too many at its end, the Out keyframe.

    A cut to the end of the video is possible before the keyframe scan is done. The source's own
    edit list then tells whether it ends with a hidden frame, which the copy would show."""
    if not info.keyframes and ends_with_video(info, end):
        return "mov" in info.container.split(",") and last_frame_is_hidden(info.path)
    return open_cut(info, end) is not None


# Output types whose extra last frame is hidden with an edit list (mp4edit.py)
HIDES_FRAME_EXTS = (".mp4", ".m4v", ".mov", ".qt", ".3gp")


def exact_lossless_ok(info: VideoInfo, start: float, end: float, fps: str) -> bool:
    """Whether a lossless cut of this range also has the frame count asked for at `fps`. That the cut itself is
    possible is for lossless_start_ok and lossless_end_ok to tell. Not with an extra last frame, even a hidden
    one (it is still in the file's frame count), nor where the video ends first or its frame rate varies. Nor for
    a single frame, which some containers' cuts leave out. A frame missing from the source doesn't show here: the
    finished file is counted for that."""
    fd = info.frame_duration
    return ((end - start) * float(Fraction(fps)) >= 1.5
            and same_rate(info.fps, fps, end - start) and end <= info.end_time + fd / 2
            and (info.min_gap is None or info.min_gap >= 0.75 * fd)
            and not has_extra_frame(info, end))


def can_hide_frame(out_path: str) -> bool:
    return os.path.splitext(out_path)[1].lower() in HIDES_FRAME_EXTS


def seek_keyframe(info: VideoInfo, start: float) -> float:
    """Output time 0 of a re-encode: the keyframe at or before the clip start. The output -ss trims
    from there to the start exactly.

    In an MP4 or MOV whose edit list hides the frames before its start (trimmed on a phone, or a lossless cut) the
    keyframe can be one of those. ffmpeg drops them and counts from the first frame that is shown, so that is
    output time 0: counted from the keyframe, the clip would begin that much late."""
    k = info.keyframe_at(start)
    if k is None:
        k = info.prev_keyframe(start)
    if k is None or "mov" in info.container.split(",") and k < info.start_time - info.keyframe_tolerance:
        k = info.start_time
    return min(k, start)


def keeps_own_clock(info: VideoInfo) -> bool:
    """Whether ffmpeg has to be kept from correcting the file's clock (-copyts). In an MPEG-PS (.mpg, .vob)
    the first sound packets after a seek get wrong times. ffmpeg takes that for a jump in the file and
    shifts everything after it, 0.14 s for instance: the clip loses its last frames or starts early. A file
    whose clock really jumps (joined recordings) needs the correction, so this is only for files the
    keyframe scan found no jump in."""
    return "mpeg" in info.container.split(",") and bool(info.keyframes) and info.steady_clock


def lacks_pts(info: VideoInfo) -> bool:
    """An AVI or ASF/WMV with H.264 or HEVC without B-frames. It stores no pts, and ffmpeg alone starts it at
    0; with +genpts it starts a frame later, which is how the preview and the keyframe scan number it."""
    return (any(f in info.container.split(",") for f in ("avi", "asf")) and info.codec in ("h264", "hevc")
            and not info.has_b_frames)


def made_up_lag(info: VideoInfo) -> float:
    """How much later (seconds) than its real time +genpts puts the picture: a frame. The sound keeps the
    real times, so a command that reads both has to move the picture back by this."""
    return info.frame_duration if lacks_pts(info) else 0.0


def picture_start(info: VideoInfo, start: float) -> float:
    """Where a re-encode from `start` begins. With made-up times the first frame comes a frame after the file's
    start: counted from there, the clip would run a frame past Out once the picture is moved back."""
    return max(start, info.keyframes[0]) if lacks_pts(info) and info.keyframes else start


def upright_input(info: VideoInfo) -> list[str]:
    """Options in front of a re-encode's source whose display matrix holds a flip. The preview only turns such
    a video, while ffmpeg would mirror it too: replace the matrix with the turn alone. (-noautorotate would
    copy the matrix into the clip.)"""
    return ["-display_rotation", str(-info.rotation)] if info.mirrored else []


def reencode_input(info: VideoInfo, start: float, video: bool = True, audio: bool = False) -> list[str]:
    """The options in front of a re-encode's `-i <source>`: the input seek, and a clock shift when
    ffmpeg wouldn't count from the keyframe. video, audio: what the command reads from this input.

    The output side (-ss start - seek_keyframe, -t) trims exactly, so aiming early is harmless, but
    aiming late loses a whole GOP: decoding then starts at the next keyframe. Output time 0 has to
    stay on the keyframe (the fps filter lays its frames on a grid counted from there), so
    -itsoffset makes up for an aim that moved. Two kinds of file need an earlier one:
    - FLV and AVI can land on the second keyframe when the clip is in the first GOP. Read those
      clips from the start of the file, with no seek.
    - MPEG-TS lands on the last packet whose dts is not past the aim. With a lot of reordering (HEVC
      from x265, open-GOP H.264, at 30 fps or less) the keyframe's dts is further before its pts
      than ffmpeg's own early aim, so the seek lands just after the keyframe. Aim a frame before
      its dts. ffmpeg counts an MPEG-TS from -ss or from the first packet of the tracks the command
      reads, whichever is later; sound and picture can start seconds apart (a lossless cut).

    For an MPEG-PS (see keeps_own_clock) -copyts keeps the file's own clock, which -itsoffset puts at 0
    on the keyframe. (-noaccurate_seek: the input side would trim by the unshifted clock and drop
    everything. -stats_period: with -copyts ffmpeg reports progress counted from its first report, so
    have that one early.)"""
    genpts = ["-fflags", "+genpts"] if lacks_pts(info) else []
    k = info.keyframe_at(start)
    if k is None:
        k = seek_keyframe(info, start)
    # (k is the value info.keyframes holds, the key of keyframe_dts: a frame's own time differs from
    # it in the last decimals.)
    container = info.container.split(",")
    fmt0 = info.fmt_start_time
    zero = max(seek_keyframe(info, start) - fmt0, 0.0)    # output time 0, on -ss's clock
    if audio:
        zero = max(zero - made_up_lag(info), 0.0)
    if "flv" in container or "avi" in container or lacks_pts(info):
        first = info.keyframes[0] if info.keyframes else info.start_time
        if k <= max(first, info.start_time) + 1e-4:
            return [*genpts, *(["-itsoffset", f"{-zero:.6f}"] if zero > 1e-6 else [])]
    ss = counts_from = zero
    late = k - info.keyframe_dts.get(k, k) - (DTS_SEEK_HEURISTIC if info.has_b_frames else 0.0)
    early = max(zero - max(late + info.frame_duration, 0.0), 0.0)
    if keeps_own_clock(info):
        return ["-copyts", "-stats_period", "0.1", "-noaccurate_seek", "-itsoffset", f"{-(zero + fmt0):.6f}",
                *(["-ss", f"{early:.6f}"] if early > 0 else [])]
    if "mpegts" in container:
        ss = early
        if not info.keyframes:
            ss = 0.0      # not scanned yet: the dts isn't known, and the clip is read from the start anyway
        starts = [info.start_time] if video else []
        if audio:
            starts.append(fmt0 if info.audio_start_time is None else info.audio_start_time)
        counts_from = max(ss, min(starts) - fmt0)
    shift = counts_from - zero
    seek = ["-ss", f"{ss:.6f}"]
    if "mpegts" in container and ss <= 0:
        seek = []     # (even -ss 0 is a seek, and at a low frame rate it lands after the first keyframe)
    return [*genpts, *(["-itsoffset", f"{shift:.6f}"] if abs(shift) > 1e-6 else []), *seek]


# Decoding on the GPU, ffmpeg keeps one more frame in graphics memory for each of its decoder threads (up to 16;
# 12 MB each at 4K, 24 MB in 10-bit). Measured on an RTX 5070 with 32 processor threads: 8 decode as fast as 16
# and give the same frames, with 96 MB less (192 MB in 10-bit); 4 seemed slower in 10-bit.
GPU_DECODER_THREADS = 8
GPU_FRAME_THREADED = {"h264": ("yuv420p", "yuvj420p"), "hevc": ("yuv420p", "yuvj420p", "yuv420p10le")}


def gpu_decoding(info: VideoInfo) -> list[str]:
    """The input options for decoding on the GPU. Only what the GPU surely takes gets fewer threads: for the
    rest ffmpeg may go on with the processor by itself, which needs them all."""
    cmd = ["-hwaccel", "cuda"]
    # (without the option ffmpeg takes one thread more than the processor has: never ask for more than that)
    if info.pix_fmt in GPU_FRAME_THREADED.get(info.codec, ()) and (os.cpu_count() or 1) >= GPU_DECODER_THREADS:
        cmd += ["-threads", str(GPU_DECODER_THREADS)]
    return cmd


def build_command(info: VideoInfo, start: float, end: float,
                  out_path: str, s: ExportSettings, hwaccel: bool = False,
                  copy_all: bool = True) -> list[str]:
    """hwaccel: decode the source on the GPU (NVDEC) for re-encodes. Frames are copied back to
    system memory, so every filter below works unchanged.

    copy_all: a lossless cut copies every track (subtitles, data, chapters' timecode tracks);
    False copies only the video and audio tracks, for an output container that can't hold the
    others (ASS subtitles into MP4, an iPhone metadata track).

    Paths are made absolute: with a colour LUT ffmpeg runs in the LUT's folder (command_cwd)."""
    src = os.path.abspath(info.path)
    out_path = os.path.abspath(out_path)
    duration = max(end - start, 0.0)
    if s.mode == "lossless":
        # ffmpeg stops stream-copying when a packet's *decode* timestamp reaches
        # the cut point; with B-frames the Out keyframe's dts is earlier than its
        # pts, so cut at the keyframe's dts to end exactly before it. (An open GOP's
        # keyframe stays in, for the frames that need it: see open_cut.)
        k = out_keyframe(info, end)
        if k is not None:
            cut = info.keyframe_dts.get(k, k)
            open_gop = open_cut(info, end)
            if open_gop is not None:
                cut = open_gop
            elif "avi" in info.container.split(","):
                # AVI stores no pts; ffmpeg's running dts there is a frame later than the
                # index says, so the keyframe's own dts still lets it through. Half a frame
                # earlier ends before it and keeps the frame before.
                cut -= info.frame_duration / 2
            elif "mpeg" in info.container.split(","):
                cut -= 0.001       # (times rounded to a microsecond can let the keyframe through)
            elif "matroska" not in info.container.split(","):
                cut -= 5e-6        # (the same rounding, of -ss and -t; Matroska's times are whole milliseconds)
            duration = max(cut - start, 0.0)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-nostats", "-progress", "pipe:1"]
    total_rot = (info.rotation + s.rotation) % 360
    if s.mode == "lossless" and s.rotation:
        # Pixels are copied untouched; store the rotation in the container's
        # display matrix (negative = clockwise), replacing the source's flag.
        cmd += ["-display_rotation", str(-total_rot)]
        if "mpeg" in info.container.split(",") and info.codec in ("mpeg1video", "mpeg2video"):
            # The clip becomes an MKV, which needs a pts on every picture; an MPEG-PS leaves some out
            # (several small pictures in one packet).
            cmd += ["-fflags", "+genpts"]
    # ffmpeg's input -ss counts from the container's start time, while our
    # marks are absolute pts, so subtract it.
    fmt0 = info.fmt_start_time
    if s.mode == "lossless":
        # start is on a keyframe (or the file start): the input seek lands exactly there
        ss = start - fmt0
        if start <= info.start_time + 1e-4:
            # From the first frame: no seek at all. (An FLV seek to its start can land on the
            # second keyframe.) Without -ss the output clock starts at the file start, so -t
            # grows by the same amount.
            cmd += ["-i", src, "-t", f"{duration + max(ss, 0.0):.6f}"]
        elif seeks_too_early(info):
            # Read from the start and drop what comes before In on the output side. Half a frame early, so
            # that rounded times can't drop the In keyframe or let the Out keyframe through. By dts: H.264
            # in an ASF has no pts, and its keyframe's dts is a frame before In.
            k = info.keyframe_at(start)
            ahead = start - info.keyframe_dts.get(k, k) if k is not None else 0.0
            first = max(ss - ahead - info.frame_duration / 2, 0.0)
            cmd += ["-i", src, "-ss", f"{first:.6f}", "-t", f"{duration + ahead:.6f}"]
        else:
            nudge = lossless_seek_nudge(info, start) - ts_seek_shift(info, start)
            if keeps_own_clock(info):     # (the same options as for a re-encode, see reencode_input)
                cmd += ["-copyts", "-stats_period", "0.1", "-noaccurate_seek", "-itsoffset", f"{-start:.6f}"]
            elif nudge > 0:
                # Time 0 stays at In. (Taking it off -t instead makes that negative for a very short clip.)
                cmd += ["-itsoffset", f"{nudge:.6f}"]
                duration += nudge
            cmd += ["-ss", f"{ss + nudge:.6f}", "-i", src, "-t", f"{duration - nudge:.6f}"]
    else:
        # Seek the input only to the keyframe at/before the start (fast; see reencode_input), then trim
        # precisely on the output side. Trimming on the output side also drops
        # stream-copied audio packets before the start; an input-only seek would
        # keep every audio packet from the keyframe onward and hide them with an
        # edit list, which some players (MPC-HC, Explorer) report as extra length.
        start = picture_start(info, start)
        duration = max(reencode_end(start, end, s) - start, 0.0)
        k = seek_keyframe(info, start)
        if hwaccel:
            cmd += gpu_decoding(info)
        sound = s.audio != "none" and info.has_audio
        cmd += [*upright_input(info), *reencode_input(info, start, audio=sound), "-i", src,
                "-ss", f"{max(start - k, 0.0):.6f}", "-t", f"{duration:.6f}"]

    if s.mode == "lossless":
        cmd += ["-map", "0"] if copy_all else ["-map", "0:v", "-map", "0:a?"]
        cmd += ["-c", "copy", "-avoid_negative_ts", "make_zero"]
        if out_path.lower().endswith(".mp4"):
            cmd += ["-movflags", "+faststart"]
        muxer = MUXER_BY_EXT.get(os.path.splitext(out_path)[1].lower())
        if muxer:
            cmd += ["-f", muxer]
    else:
        n = exact_frames(s)
        cmd += ["-map", "0:v:0", *(["-frames:v", str(n)] if n else []), "-c:v", s.codec, "-preset", s.preset,
                "-rc", "vbr", "-cq", str(s.cq), "-b:v", "0", "-pix_fmt", "yuv420p",
                "-g", str(gop_frames(info, s))]
        if s.codec == "hevc_nvenc":
            cmd += ["-tag:v", "hvc1"]
        filters = video_filters(info, s)
        skip_to_start(filters, start - k)
        if s.fps:
            filters.insert(0, trim_before_fps(start - k + duration))
        lag = made_up_lag(info) if sound else 0.0
        if lag > 0:
            filters.insert(0, f"setpts=PTS-{lag:.6f}/TB")
        if filters:
            cmd += ["-vf", ",".join(filters)]
        if not sound:
            cmd += ["-an"]
        else:
            cmd += ["-map", "0:a:0?"]
            if copies_sound(info, s):
                cmd += ["-c:a", "copy"]
            else:
                cmd += ["-c:a", "aac", "-b:a", "192k"]
        cmd += ["-movflags", "+faststart"]
    cmd.append(out_path)
    return cmd


def copies_sound(info: VideoInfo, s: ExportSettings) -> bool:
    """Whether a re-encode copies the sound as it is ("Copy if MP4-compatible"), else it becomes AAC."""
    if s.audio != "copy" or info.audio_codec not in COPYABLE_AUDIO_IN_MP4:
        return False
    return info.audio_codec != "mp3" or not 0 < info.audio_rate < MP4_MP3_MIN_RATE     # (0: not known)


def trim_before_fps(end: float) -> str:
    """The filter that goes before the frame-rate filter: that one moves frames to the nearest place on its
    grid, so the Out frame could land just before Out, where the output -t (it comes after the filters) lets
    it through. end: Out on the filters' clock, which counts from seek_keyframe()."""
    return f"trim=end={max(end - 0.001, 0.0):.6f}"


def skip_to_start(filters: list[str], offset: float) -> None:
    """Put a trim in the chain that drops the frames between the keyframe and the clip start, so the steps
    after it don't work on frames nobody sees (the output -ss drops them only after the last filter).
    offset: the clip start on the filters' clock. A millisecond early: the output -ss makes the exact cut.
    It goes behind the frame-rate filter, which lays its frames by the ones before the start."""
    at = next((i + 1 for i, f in enumerate(filters) if f.startswith("fps=")), 0)
    if offset > 0.002 and at < len(filters):
        filters.insert(at, f"trim=start={offset - 0.001:.6f}")


def adds_no_frames(info: VideoInfo, rate: str) -> bool:
    """Whether the output rate is the source's or below it: the fps filter then goes first, so the steps
    after it skip the dropped frames and the ones before the clip start (see skip_to_start)."""
    try:
        return float(Fraction(rate)) <= info.fps + 1e-3
    except (ValueError, ZeroDivisionError):
        return False


def video_filters(info: VideoInfo, s: ExportSettings) -> list[str]:
    """The re-encode filter chain. Cheap steps go first so the costly ones see fewer pixels:
    dropping frames when the rate goes down, then crop, run before the colour LUT (an RGB
    round trip per pixel) and the lanczos scale. Every step works on single frames, so the
    order doesn't change the pixels (4K60 cropped to 1080x1920 at 24 fps with a LUT: 4.3 s of
    filtering became 0.9 s)."""
    # ffmpeg auto-applies the source's own rotation flag when re-encoding,
    # so only the app-chosen rotation needs a filter.
    filters = []
    fps_early = bool(s.fps) and adds_no_frames(info, s.fps)
    if fps_early:
        filters.append(f"fps={s.fps}")
    if s.rotation:
        filters.append(ROTATE_FILTERS[s.rotation])
    if s.hflip:
        filters.append("hflip")
    if s.crop:
        x, y, w, h = s.crop
        filters.append(f"crop={w}:{h}:{x}:{y}")
    if s.lut_path:
        # (Untagged HD is left alone: tagging it BT.709 here with setparams made ffmpeg convert
        # back to YUV with a different matrix than the tag says, shifting greens by ~20 levels.)
        from .colormatch import ffmpeg_lut_filter
        filters.append(ffmpeg_lut_filter(s.lut_path))
    if s.out_size:
        w, h = s.out_size
        filters.append(f"scale={w}:{h}:flags=lanczos")
    if s.fps and not fps_early:
        filters.append(f"fps={s.fps}")
    return filters


def build_commands(info: VideoInfo, start: float, end: float,
                   out_path: str, s: ExportSettings) -> list[list[str]]:
    """Commands to try in order: re-encodes first with GPU decoding (2-4x faster on 4K), then,
    if that fails (no CUDA device, a format NVDEC can't take), the same without it. Lossless
    cuts copy every track first, then (when the output container refuses one) only the video
    and audio."""
    if s.mode == "lossless":
        return [build_command(info, start, end, out_path, s),
                build_command(info, start, end, out_path, s, copy_all=False)]
    return [build_command(info, start, end, out_path, s, hwaccel=True),
            build_command(info, start, end, out_path, s)]


# ------------------------------------------------------------- every frame as PNG
# One PNG per source frame of a clip, with the picture settings of a clip export. No frame-rate
# filter and -fps_mode passthrough: Quick export's 24 fps default would drop or repeat frames,
# and variable-rate video must give every decoded frame, in order. CPU decoding only.
def frames_start_number(info: VideoInfo, start: float) -> int:
    """The video's own frame number of the first frame written (as the S key names its PNG)."""
    return max(round((start - info.start_time) * info.fps), 0)


def frames_pattern(out_dir: str, stem: str) -> str:
    """image2 output pattern <out_dir>/<stem>_f%06d.png. A literal % in a name is doubled."""
    def esc(t: str) -> str:
        return t.replace("%", "%%")
    return os.path.join(esc(os.path.abspath(out_dir)), esc(stem) + "_f%06d.png")


def frames_file_re(stem: str) -> "re.Pattern[str]":
    """File names a frames export writes (and nothing else)."""
    return re.compile(re.escape(stem) + r"_f\d{6,}\.png", re.IGNORECASE)


def frames_settings(s: ExportSettings) -> ExportSettings:
    """The settings of a frames export: the picture options as they are, no rate change, no audio."""
    return replace(s, mode="nvenc", fps=None, audio="none", frames=None)   # (mode: command_cwd and the repair route)


def is_rgb_source(info: VideoInfo) -> bool:
    return info.pix_fmt.startswith(("rgb", "bgr", "gbr", "argb", "abgr", "0rgb", "0bgr", "pal8"))


def rgb_png_filters(info: VideoInfo) -> list[str]:
    """Full-range RGB for the PNG, converted with the source's own matrix and range like the S key
    and the piped export do. ffmpeg's default YUV -> RGB is always BT.601."""
    if is_rgb_source(info):
        return ["format=rgb24"]
    rng = "full" if full_range(info) else "limited"
    return [f"scale=flags=accurate_rnd+full_chroma_int:in_color_matrix={colour_matrix(info)}"
            f":in_range={rng}:out_range=full", "format=rgb24"]


def frames_filters(info: VideoInfo, s: ExportSettings) -> list[str]:
    """video_filters with the RGB conversion of rgb_png_filters. With a colour LUT the conversion
    goes just before lut1d: the preview applies its colour tables to RGB made with the source's
    matrix, while ffmpeg's own conversion in front of lut1d would use BT.601 for untagged HD."""
    filters = video_filters(info, s)
    to_rgb = rgb_png_filters(info)
    lut = next((i for i, f in enumerate(filters) if f.startswith("lut1d")), None)
    if lut is None:
        return filters + to_rgb
    return filters[:lut] + to_rgb + filters[lut:] + ["format=rgb24"]


def build_frames_command(info: VideoInfo, start: float, end: float, out_dir: str, stem: str,
                         s: ExportSettings) -> list[str]:
    """ffmpeg command writing every frame of start..end (end exclusive) as <stem>_f<number>.png in
    out_dir, numbered by the frame's place in the video. Seeks like the re-encode path of
    build_command (input to the keyframe, exact trim on the output side). Paths are absolute: with
    a colour LUT ffmpeg runs in the LUT's folder (command_cwd)."""
    s = frames_settings(s)
    src = os.path.abspath(info.path)
    k = seek_keyframe(info, start)
    duration = max(end - start, 0.0)
    filters = frames_filters(info, s)
    skip_to_start(filters, start - k)
    return ["ffmpeg", "-y", "-hide_banner", "-nostats", "-progress", "pipe:1",
            *upright_input(info), *reencode_input(info, start), "-i", src,
            "-ss", f"{max(start - k, 0.0):.6f}", "-t", f"{duration:.6f}",
            "-map", "0:v:0", "-an", "-vf", ",".join(filters),
            "-fps_mode", "passthrough", "-start_number", str(frames_start_number(info, start)),
            "-c:v", "png", "-f", "image2", frames_pattern(out_dir, stem)]


def make_frames_job(info: VideoInfo, start: float, end: float, out_dir: str, stem: str,
                    s: ExportSettings, parent=None):
    """The job writing one clip's frames: ffmpeg alone, or the piped job when distortion repair is on."""
    s = frames_settings(s)
    if s.repair is not None:
        from .repair.export import PipedExportJob
        return PipedExportJob(info, start, end, frames_pattern(out_dir, stem), s, parent,
                              start_number=frames_start_number(info, start))
    return ExportJob([build_frames_command(info, start, end, out_dir, stem, s)], end - start, parent,
                     cwd=command_cwd(s))


GPU_RETRY_NOTE = "(the GPU-decoding attempt failed; this log is from the retry that decodes on the CPU)"
TRACKS_RETRY_NOTE = ("(copying every track failed; this log is from the retry that copies only the video "
                     "and audio)")
TRACKS_DROPPED = ("Only the video and audio were copied: the output format can't hold the source's "
                  "other tracks (subtitles or data).")
EXTRA_FRAME = ("The clip ends with one extra frame: the frames just before Out can't be shown without it, "
               "and it could not be hidden in this file.")


def command_cwd(s: ExportSettings) -> str | None:
    """Folder ffmpeg has to run in: the colour LUT is passed by file name only."""
    if s.mode != "lossless" and s.lut_path:
        return os.path.dirname(os.path.abspath(s.lut_path))
    return None


def command_text(cmd: list[str]) -> str:
    return " ".join(f'"{c}"' if " " in c else c for c in cmd)


# ------------------------------------------------------------- piped export (distortion repair)
# Distortion repair is a per-pixel remap (plus an optional blur) that ffmpeg's filters can't do,
# so those exports run two ffmpeg processes with Python in between:
#   decoder  seek and trim exactly like the NVENC command, the base rotation/flip, the frame
#            rate, then raw RGB on stdout
#   Python   the corrections and any later rotation/flip on every frame (repair/export.py)
#   encoder  raw RGB on stdin plus the source's audio -> crop, colour LUT, scale -> NVENC MP4

# ffprobe colour_space tag -> swscale matrix name
SWS_MATRIX = {"bt709": "bt709", "smpte170m": "bt601", "bt470bg": "bt601", "bt2020nc": "bt2020",
              "bt2020c": "bt2020", "smpte240m": "smpte240m", "fcc": "fcc"}


# swscale matrix name -> the frame colour-space name setparams takes
SETPARAMS_MATRIX = {"bt601": "smpte170m", "bt2020": "bt2020nc"}


def colour_matrix(info: VideoInfo) -> str:
    """The YUV<->RGB matrix for the RGB round trip: the file's own tag, else what players
    assume for untagged video (BT.709 from 720 lines up). The preview uses the same rule."""
    return SWS_MATRIX.get(info.color_space) or ("bt709" if info.height >= 720 else "bt601")


def full_range(info: VideoInfo) -> bool:
    return info.color_range == "pc" or info.pix_fmt.startswith("yuvj")


def output_rate(info: VideoInfo, s: ExportSettings) -> str:
    """Exact frame rate of the exported clip. 'Same as source' becomes the source's average
    rate here: raw frames carry no timestamps, so variable-rate video comes out constant-rate."""
    if s.fps:
        return s.fps
    if info.rate:
        return info.rate
    fr = Fraction(info.fps).limit_denominator(1001)
    return f"{fr.numerator}/{fr.denominator}"


def colour_tags(info: VideoInfo) -> list[str]:
    """Tag the output like the source. Untagged in, untagged out (as the plain NVENC export)."""
    if info.color_space not in SWS_MATRIX:
        return []
    tags = ["-colorspace", info.color_space, "-color_range", "tv"]
    if info.color_primaries:
        tags += ["-color_primaries", info.color_primaries]
    if info.color_transfer:
        tags += ["-color_trc", info.color_transfer]
    return tags


def encoder_filters(s: ExportSettings, matrix: str, yuv: bool = False) -> list[str]:
    """The piped encoder's chain on the corrected frames: crop, LUT, scale, to YUV 4:2:0.

    yuv: the frames are already limited-range yuv420p in the source's matrix; they go to RGB
    only for a LUT and are otherwise scaled (when asked) without any colour conversion."""
    filters = []
    if yuv:
        # Raw frames carry no colour metadata. An RGB -> YUV conversion would tag them with its
        # matrix, which ends up in the file; without one, a cropped HD clip under 720 lines
        # would play back with the SD matrix (reds ~10 levels off).
        filters.append(f"setparams=colorspace={SETPARAMS_MATRIX.get(matrix, matrix)}:range=tv")
    if s.crop:
        x, y, w, h = s.crop
        filters.append(f"crop={w}:{h}:{x}:{y}")
    if yuv and not s.lut_path:
        if s.out_size:
            w, h = s.out_size
            filters.append(f"scale={w}:{h}:flags=lanczos+accurate_rnd+full_chroma_int"
                           f":in_color_matrix={matrix}:out_color_matrix={matrix}:in_range=limited:out_range=limited")
        filters.append("format=yuv420p")
        return filters
    if yuv:
        filters.append(f"scale=flags=accurate_rnd+full_chroma_int:in_color_matrix={matrix}"
                       f":in_range=limited:out_range=full")
        filters.append("format=rgb24")
    if s.lut_path:
        from .colormatch import ffmpeg_lut_filter
        filters.append(ffmpeg_lut_filter(s.lut_path))
    # accurate_rnd: swscale's fast rounding darkens an RGB round trip by up to ~1.6 levels (green)
    to_yuv = f"out_color_matrix={matrix}:out_range=limited"
    if s.out_size:
        w, h = s.out_size
        filters.append(f"scale={w}:{h}:flags=lanczos+accurate_rnd+full_chroma_int:{to_yuv}")
    else:
        filters.append(f"scale=flags=accurate_rnd+full_chroma_int:{to_yuv}")
    filters.append("format=yuv420p")
    return filters


def frames_encoder_filters(s: ExportSettings) -> list[str]:
    """The piped PNG writer's chain on the corrected RGB frames: crop, colour LUT, scale."""
    filters = []
    if s.crop:
        x, y, w, h = s.crop
        filters.append(f"crop={w}:{h}:{x}:{y}")
    if s.lut_path:
        from .colormatch import ffmpeg_lut_filter
        filters.append(ffmpeg_lut_filter(s.lut_path))
    if s.out_size:
        w, h = s.out_size
        filters.append(f"scale={w}:{h}:flags=lanczos+accurate_rnd+full_chroma_int")
    filters.append("format=rgb24")
    return filters


def build_piped_commands(info: VideoInfo, start: float, end: float, out_path: str, s: ExportSettings,
                         base_rotation: int, base_flip: bool, in_size: tuple[int, int],
                         out_size: tuple[int, int], yuv: bool = False,
                         start_number: int | None = None) -> list[tuple[list[str], list[str]]]:
    """(decoder, encoder) command pairs to try in order: GPU decoding first, then without.

    start_number: write every frame as PNG instead (frames_pattern is out_path, numbered from
    here): no frame-rate filter, RGB frames only, CPU decoding only, no audio, one pair.

    base_rotation/base_flip: the orientation the repair adjustments were made in (the decoder
    applies it; Python applies the corrections and anything rotated or flipped since).
    in_size: the decoder's frame size; out_size: the corrected frames Python writes.
    yuv: frames travel as limited-range yuv420p in the source's own matrix instead of RGB,
    which spares both colour conversions and half the bytes."""
    frames = start_number is not None
    if frames and yuv:
        raise ValueError("PNG frames are written from RGB")
    src = os.path.abspath(info.path)
    out_path = out_path if frames else os.path.abspath(out_path)   # (a frames pattern is made absolute already)
    start = picture_start(info, start)
    exact = None if frames else exact_frames(s)
    duration = max((reencode_end(start, end, s) if exact else end) - start, 0.0)
    k = seek_keyframe(info, start)
    offset = max(start - k, 0.0)
    rate = output_rate(info, s)
    matrix = colour_matrix(info)

    # Every frame of the source as it comes: for PNGs, and for a clip that the frame-rate filter could leave
    # empty (make_export_job gives such a clip the source's rate, but one with a variable rate has shorter frames).
    as_is = frames or under_a_frame(duration, rate)
    dec_filters = [] if as_is else [trim_before_fps(offset + duration)]
    fps_early = not as_is and adds_no_frames(info, rate)
    if fps_early:
        dec_filters.append(f"fps={rate}")
    if base_rotation:
        dec_filters.append(ROTATE_FILTERS[base_rotation])
    if base_flip:
        dec_filters.append("hflip")
    if not as_is and not fps_early:
        dec_filters.append(f"fps={rate}")
    # The explicit size makes the raw frames exactly what Python expects to read.
    in_range = "full" if full_range(info) else "limited"
    if yuv:
        # (same matrix in and out: only a range or bit-depth change, or none, so usually a pass-through)
        dec_filters.append(f"scale={in_size[0]}:{in_size[1]}:flags=accurate_rnd+full_chroma_int"
                           f":in_color_matrix={matrix}:out_color_matrix={matrix}"
                           f":in_range={in_range}:out_range=limited")
    else:
        dec_filters.append(f"scale={in_size[0]}:{in_size[1]}:flags=accurate_rnd+full_chroma_int"
                           f":in_color_matrix={matrix}:in_range={in_range}:out_range=full")
    raw_fmt = "yuv420p" if yuv else "rgb24"
    dec_filters.append(f"format={raw_fmt}")
    skip_to_start(dec_filters, offset)

    def decoder(hwaccel: bool) -> list[str]:
        cmd = ["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "error"]
        if hwaccel:
            cmd += gpu_decoding(info)
        cmd += [*upright_input(info), *reencode_input(info, start), "-i", src,
                "-ss", f"{offset:.6f}", "-t", f"{duration:.6f}",
                "-map", "0:v:0", "-vf", ",".join(dec_filters), "-fps_mode", "passthrough",
                "-f", "rawvideo", "-pix_fmt", raw_fmt, "pipe:1"]
        return cmd

    w, h = in_size
    ow, oh = out_size
    if (w, h) == (0, 0):
        raise ValueError("unknown frame size")
    if frames:
        # The corrected RGB frames, cropped / colour matched / scaled, straight to numbered PNGs.
        enc = ["ffmpeg", "-y", "-hide_banner", "-nostats", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ow}x{oh}", "-framerate", rate,
               "-i", "pipe:0", "-map", "0:v:0", "-an", "-vf", ",".join(frames_encoder_filters(s)),
               "-fps_mode", "passthrough", "-start_number", str(start_number),
               "-c:v", "png", "-f", "image2", out_path]
        return [(decoder(False), enc)]
    audio = s.audio != "none" and info.has_audio
    enc = ["ffmpeg", "-y", "-hide_banner", "-nostats", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", raw_fmt, "-s", f"{ow}x{oh}", "-framerate", rate]
    if audio:
        # The source's audio counts from the same keyframe (reencode_input) and is trimmed on the
        # output side, like build_command does (so copied audio holds only the clip). The video already starts
        # exactly at the clip start, so it is shifted to begin where that trim begins; the extra
        # half millisecond keeps its first frame from rounding to just before the trim point. (Both are rounded
        # to a whole frame at `rate`: where that half millisecond alone tips the first frame into the next one,
        # it is left out, or the picture would start a frame late.)
        frame, tipped = (math.floor(Fraction(f"{t:.6f}") * Fraction(rate) + Fraction(1, 2))
                         for t in (offset, offset + 0.0005))
        enc += ["-itsoffset", f"{offset if tipped > frame else offset + 0.0005:.6f}"]
    enc += ["-i", "pipe:0"]
    if audio:
        enc += [*reencode_input(info, start, video=False, audio=True), "-i", src, "-ss", f"{offset:.6f}", "-t", f"{duration:.6f}"]
    enc += ["-map", "0:v:0", *(["-frames:v", str(exact)] if exact else []), "-c:v", s.codec, "-preset", s.preset,
            "-rc", "vbr", "-cq", str(s.cq), "-b:v", "0", "-pix_fmt", "yuv420p",
            "-g", str(gop_frames(info, s))]
    if s.codec == "hevc_nvenc":
        enc += ["-tag:v", "hvc1"]
    enc += ["-vf", ",".join(encoder_filters(s, matrix, yuv))]
    enc += colour_tags(info)
    if audio:
        enc += ["-map", "1:a:0?"]
        if copies_sound(info, s):
            enc += ["-c:a", "copy"]
        else:
            enc += ["-c:a", "aac", "-b:a", "192k"]
    else:
        enc += ["-an"]
    enc += ["-movflags", "+faststart", out_path]
    return [(decoder(True), enc), (decoder(False), enc)]


def make_export_job(info: VideoInfo, start: float, end: float, out_path: str, s: ExportSettings,
                    parent=None):
    """The job for one export: ffmpeg alone, or the piped job when distortion repair is on."""
    note = ""
    if s.mode != "lossless" and s.fps and under_a_frame(reencode_end(start, end, s) - start, s.fps):
        if not same_rate(info.fps, s.fps, 1.0):
            note = (f"The clip is shorter than one frame at {rate_text(s.fps)} fps, so it was saved at the video's "
                    f"own frame rate.")
        s = replace(s, fps=None)
    if s.mode != "lossless" and s.repair is not None:
        from .repair.export import PipedExportJob
        job = PipedExportJob(info, start, end, out_path, s, parent)
        job.warning = note
        return job
    if s.mode == "lossless":
        if s.frames and s.fps:   # (exact_lossless_ok let it through: there is no extra frame to hide)
            finish = lambda: lossless_frames_off(out_path, s.frames)  # noqa: E731
        else:
            finish = (lambda: hide_extra_frame(out_path)) if has_extra_frame(info, end) else None
        return ExportJob(build_commands(info, start, end, out_path, s), end - start, parent,
                         retry_note=TRACKS_RETRY_NOTE, fallback_warning=TRACKS_DROPPED, finish=finish)
    n = exact_frames(s)
    finish = (lambda: frames_off(out_path, n)) if n else (lambda: note) if note else None
    return ExportJob(build_commands(info, start, end, out_path, s), end - start, parent, cwd=command_cwd(s),
                     finish=finish)


# What the warning about a clip without the exact frame count it should have starts with: the clip list and
# the batch look for it (one about dropped tracks can stand before it).
FRAMES_OFF_PREFIX = "The clip has "


def count_frames(path: str) -> int:
    """The video frames in a file: as its header says, else (Matroska has no count) its packets."""
    with av.open(path) as c:
        if not c.streams.video:    # (an MP4 no picture was written to)
            return 0
        st = c.streams.video[0]
        return st.frames or sum(1 for p in c.demux(st) if p.size)


def has_no_picture(path: str) -> bool:
    """Whether a finished clip surely holds no video frame. ffmpeg calls such a file a success."""
    try:
        with av.open(path) as c:
            st = next(iter(c.streams.video), None)
            # (up to the first picture: counting them all reads a long Matroska file from end to end)
            return st is None or not (st.frames or any(p.size for p in c.demux(st)))
    except EOFError:       # (a Matroska file that ends after its header)
        return True
    except Exception:  # noqa: BLE001 - whatever stops the check, the export itself went well
        return False


def frames_off(out_path: str, wanted: int) -> str:
    """The warning for a finished clip that doesn't have the frames it should ('' when it does)."""
    try:
        n = count_frames(out_path)
    except Exception:  # noqa: BLE001 - whatever stops the check, the export itself went well
        return f"{FRAMES_OFF_PREFIX}been saved, but its frames could not be counted ({wanted} expected)."
    return "" if n == wanted else f"{FRAMES_OFF_PREFIX}{n} frame{'s' if n != 1 else ''} instead of {wanted}."


def lossless_frames_off(out_path: str, wanted: int) -> str:
    """The same for a lossless cut, which can only have the frames that the source has there."""
    text = frames_off(out_path, wanted)
    return f"{text} A re-encode gives the exact count." if text else ""


def hide_extra_frame(out_path: str) -> str:
    """Hide a finished lossless cut's extra last frame; the warning to show when that can't be done."""
    return "" if can_hide_frame(out_path) and hide_last_frame(out_path) else EXTRA_FRAME


NO_PICTURE = ("No picture was written: the video holds none between In and Out. It may be damaged or cut short, "
              "or it was changed since it was opened.")


class ExportJob(QObject):
    """Runs ffmpeg asynchronously via QProcess and reports progress in [0,1].

    `cmd` is one command or a list of them: when one fails (and wasn't cancelled) the next is
    tried; `finished` reports the last attempt. retry_note ends the log of a retry;
    fallback_warning becomes `warning` when a retry is what succeeded (empty otherwise).
    finish() runs once the file is complete, before `finished`; a text it returns is added to
    `warning`."""
    progress = Signal(float)
    finished = Signal(bool, str)   # ok, stderr tail

    def __init__(self, cmd: list[str] | list[list[str]], duration: float, parent=None,
                 cwd: str | None = None, retry_note: str = GPU_RETRY_NOTE, fallback_warning: str = "",
                 finish=None):
        super().__init__(parent)
        self.cmds = [cmd] if cmd and isinstance(cmd[0], str) else list(cmd)
        self.cmd = self.cmds[0]
        self.retry_note = retry_note
        self.fallback_warning = fallback_warning
        self.finish = finish
        self.warning = ""  # something the user should know about a successful export
        self.reason = ""   # why the export failed, when it isn't an error of ffmpeg's own
        self._frames: int | None = None   # pictures written so far; None: ffmpeg hasn't said
        self.duration = max(duration, 1e-6)
        self.proc = QProcess(self)
        if cwd:
            self.proc.setWorkingDirectory(cwd)  # see command_cwd()
        self.proc.setProcessChannelMode(QProcess.SeparateChannels)
        self.proc.readyReadStandardOutput.connect(self._on_stdout)
        self.proc.readyReadStandardError.connect(self._on_stderr)
        self.proc.finished.connect(self._on_finished)
        self.proc.errorOccurred.connect(self._on_error)
        self._err_tail: list[str] = []
        self._out = b""    # the start of a progress line whose end hasn't arrived
        self._attempt = 0
        self._started = False
        self._no_start = False   # ffmpeg itself couldn't be started: another command can't either
        self.cancelled = False
        self.done = False

    @property
    def cmd_text(self) -> str:
        """The command line of the current (or last) attempt."""
        return command_text(self.cmd)

    def start(self):
        self.cmd = self.cmds[self._attempt]
        self._err_tail = []
        self._out = b""
        self._frames = None
        self._started = True
        self.proc.start(self.cmd[0], self.cmd[1:])

    def cancel(self):
        self.cancelled = True
        if self.proc.state() != QProcess.NotRunning:
            self.proc.kill()
        elif self._started:
            self._end(False)     # (nothing runs that could still report; no effect on a finished job)

    def wait(self, msecs: int = 5000) -> bool:
        """Block until the process has exited (its `finished` is emitted before this returns)."""
        if self.proc.state() == QProcess.NotRunning:
            return True
        return self.proc.waitForFinished(msecs)

    def _on_error(self, err):
        # A process that never started emits no `finished`; report it here or the caller waits forever.
        if err == QProcess.FailedToStart:
            self._err_tail.append(f"Could not start {self.cmd[0]}: {self.proc.errorString()}")
            # (Starting the next command from inside this signal would also never report anything.)
            self._no_start = True
            self._end(False)

    def _on_stdout(self):
        lines, nl, self._out = (self._out + bytes(self.proc.readAllStandardOutput())).rpartition(b"\n")
        data = lines.decode("utf-8", "replace")
        for m in re.finditer(r"out_time_us=(\d+)", data):
            us = int(m.group(1))
            if us < 2 ** 62:     # (with -copyts ffmpeg writes "no time yet" as a huge number)
                self.progress.emit(min(us / 1e6 / self.duration, 1.0))
        for m in re.finditer(r"^frame=\s*(\d+)", data, re.M):
            self._frames = int(m.group(1))
        if "progress=end" in data:
            self.progress.emit(1.0)

    def _on_stderr(self):
        data = bytes(self.proc.readAllStandardError()).decode("utf-8", "replace")
        self._err_tail.extend(data.splitlines())
        self._err_tail = self._err_tail[-40:]

    def _on_finished(self, code: int, status):
        ok = code == 0 and status == QProcess.NormalExit
        self.reason = ""
        if ok and self._frames == 0:
            # ffmpeg calls an empty file a success, and it would replace a good clip of that name
            self.reason = NO_PICTURE
            self._err_tail.append(NO_PICTURE)
            ok = False
        self._end(ok)

    def _end(self, ok: bool):
        if self.done:
            return
        if not ok and not self.cancelled and not self._no_start and self._attempt + 1 < len(self.cmds):
            self._attempt += 1
            self.progress.emit(0.0)
            self.start()  # e.g. GPU decoding unavailable: same export, decoded on the CPU
            return
        self.done = True
        log = self._err_tail[:]
        if self._attempt:
            # (added here, not before the retry: the 40-line tail would push it out)
            log.append(self.retry_note)
            if ok:
                self.warning = self.fallback_warning
        if ok and self.finish is not None:
            # (also after a late Cancel: the file is complete, and Quick export keeps it)
            self.warning = " ".join(t for t in (self.warning, self.finish()) if t)
        self.finished.emit(ok, "\n".join(log))


def default_output_path(info: VideoInfo, start: float, end: float, mode: str,
                        out_dir: str | None = None, cropped: bool = False,
                        whole: bool = False, repaired: bool = False, rotation: int = 0) -> str:
    """Default clip path: <out_dir or source folder>/<source name>_clip_<in>-<out>.<ext>
    (or _clip_full for the whole video), plus _repair / _crop when those are on.

    In and Out are named as the app shows them, from the video's first frame (MPEG-TS and some
    MP4s start their clock at 1.4 s, or hours in). A lossless cut keeps the source's container,
    except a rotated one that can't store the rotation flag (MPEG-TS, AVI, FLV): that is MKV."""
    base, ext = os.path.splitext(info.path)
    if out_dir:
        base = os.path.join(out_dir, os.path.basename(base))
    t0 = info.start_time
    tag = "full" if whole else f"{max(start - t0, 0.0):.2f}-{max(end - t0, 0.0):.2f}".replace(".", "_")
    if repaired:
        tag += "_repair"
    if cropped:
        tag += "_crop"
    if mode == "lossless":
        # keep the source container so any codec can be copied as-is
        # (the name counts too: ffmpeg picks the format by it, and an MP4 can be named .avi)
        if not ext or (rotation and not (keeps_rotation_flag(info.container)
                                         and keeps_rotation_flag(info.container, "x" + ext))):
            ext = ".mkv"
        return f"{base}_clip_{tag}{ext}"
    return f"{base}_clip_{tag}.mp4"


def unique_path(path: str, taken=()) -> str:
    """Append _1, _2, ... if the file already exists (or is in `taken`: files being written)."""
    def free(p):
        return not os.path.exists(p) and p not in taken
    if free(path):
        return path
    base, ext = os.path.splitext(path)
    n = 1
    while not free(f"{base}_{n}{ext}"):
        n += 1
    return f"{base}_{n}{ext}"


def bad_name_chars(path: str) -> bool:
    """Whether a typed Windows path holds a character no file or folder name can have. A colon is the worst one:
    "scene 1:23.mp4" would put the clip into a hidden stream of a file called "scene 1"."""
    rest = re.sub(r'^(\\\\[?.]\\)?([A-Za-z]:(?=[\\/]))?', "", path)
    return any(c in '<>:"|?*' for c in rest)
