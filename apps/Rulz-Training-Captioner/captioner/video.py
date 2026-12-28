"""Video clips (2.0.0): still frames pulled out of a clip with ffmpeg. No Qt here.

The model reads pictures, so a clip is captioned from a few evenly spaced stills sent together in one request.
This one module cuts the frames for the caption request, the grid thumbnail and the large preview, so the
preview shows exactly what the model is sent. ffmpeg and ffprobe are found on PATH, as the Simple Video Clip
Extractor finds them; without them clips are still listed, and only captioning one fails (with MISSING_MSG).
"""
import base64
import json
import os
import shutil
import subprocess
import threading
from collections import OrderedDict
from dataclasses import dataclass

from .config import VIDEO_EXTS

MISSING_MSG = ("ffmpeg and ffprobe were not found on PATH. Install them (winget install Gyan.FFmpeg) "
               "and restart.")
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0  # keep console windows from popping up on Windows
FRAME_TIMEOUT = 60.0   # seconds for one ffmpeg run (a frame, or the probe)
PROBE_TIMEOUT = 30.0
MIN_FRAMES, MAX_FRAMES = 1, 8


class Cancelled(Exception):
    """The job was stopped while frames were being cut."""


@dataclass
class Info:
    duration: float = 0.0  # seconds; 0 when unknown
    width: int = 0
    height: int = 0


def is_video(path):
    return os.path.splitext(str(path))[1].lower() in VIDEO_EXTS


def split_clips(items, path_of=str):
    """(the items that are not video clips, how many clips were left out). For the features that need the
    pixels of one picture (Compare prompts, Caption on vast.ai); `path_of(item)` gives an item's path."""
    kept = [x for x in items if not is_video(path_of(x))]
    return kept, len(items) - len(kept)


def have_ffmpeg():
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def clamp_frames(n, default=4):
    """Frames per clip as a whole number from 1 to 8 (a bad stored value gives the default)."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = default
    return max(MIN_FRAMES, min(MAX_FRAMES, n))


# --------------------------------------------------------------------------- running ffmpeg
_live = {}        # live Popen -> tag, so another thread can kill them (Stop, closing the window)
_killed = set()   # processes kill_all() killed: their failure is a stop, not an error
_lock = threading.Lock()
# Stop must also catch a process that is being started: every kill_all() bumps a counter, and a run that
# began before the bump kills its own process the moment it is registered (a later run of the same tag
# takes a new stamp, so a Stop never poisons it).
_stops_all = 0
_stops = {}
_shutdown = False  # the app is closing: nothing new may start


def _stamp(tag):
    with _lock:
        return _stops_all, _stops.get(tag, 0)


def shutdown():
    """The app is closing: kill every process and refuse to start any more (waiting thumbnail jobs return
    a null image instead)."""
    global _shutdown
    with _lock:
        _shutdown = True
    kill_all()


def restart():
    """Allow processes again after shutdown() (for tests)."""
    global _shutdown
    with _lock:
        _shutdown = False


def kill_all(tag=None):
    """Kill the ffmpeg/ffprobe processes running now: those started with `tag`, or all of them. A run of that
    tag that began before this call and has not registered its process yet is killed when it does."""
    global _stops_all
    with _lock:
        if tag is None:
            _stops_all += 1
        else:
            _stops[tag] = _stops.get(tag, 0) + 1
        procs = [p for p, t in _live.items() if tag is None or t == tag]
        _killed.update(procs)
    for p in procs:
        try:
            p.kill()
        except Exception:  # noqa: BLE001  (already gone)
            pass


def _cancelled(cancel):
    if cancel is None:
        return False
    return bool(cancel() if callable(cancel) else cancel.is_set())


def _run(args, timeout, tag="", stamp=None):
    """(returncode, stdout bytes, stderr text) of one run. Raises Cancelled when kill_all() killed it (or was
    called since `stamp`, taken when the caller began) and RuntimeError when it timed out (killed)."""
    if stamp is None:
        stamp = _stamp(tag)
    with _lock:
        if _shutdown or stamp != (_stops_all, _stops.get(tag, 0)):
            raise Cancelled()
    proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=CREATE_NO_WINDOW)
    with _lock:
        _live[proc] = tag
        if _shutdown or stamp != (_stops_all, _stops.get(tag, 0)):  # a Stop came while it was starting
            _killed.add(proc)
            late = True
        else:
            late = False
    if late:
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass
    try:
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.communicate(timeout=5)
            except Exception:  # noqa: BLE001
                pass
            raise RuntimeError(f"{os.path.basename(args[0])} took longer than {timeout:g} seconds and was stopped.")
        with _lock:
            killed = proc in _killed
        if killed:
            raise Cancelled()
        return proc.returncode, out or b"", (err or b"").decode("utf-8", "replace").strip()
    finally:
        with _lock:
            _live.pop(proc, None)
            _killed.discard(proc)


# --------------------------------------------------------------------------- probing
def _float(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return f if f > 0 and f != float("inf") else 0.0  # "N/A", "nan", negative


def _rate(v):
    """A frame rate such as "30000/1001" or "25" as a number (0 when missing)."""
    try:
        a, _, b = str(v).partition("/")
        return float(a) / float(b) if b else float(a)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def _tag_duration(tags):
    """Seconds of a stream's DURATION tag, "00:00:02.003000000"; 0 when missing or odd. DURATION-eng (mkvmerge) counts
    only without one: ffmpeg copies it from the source as it is and writes its own DURATION next to it."""
    plain, named = 0.0, 0.0
    for k, v in (tags or {}).items():
        k = k.lower()
        if k == "duration" or k.startswith("duration-"):
            try:
                h, m, s = str(v).split(":")
                sec = _float(int(h) * 3600 + int(m) * 60 + float(s))
            except ValueError:
                continue
            if k == "duration":
                plain = sec
            else:
                named = max(named, sec)
    return plain or named


def parse_probe(data):
    """Info from ffprobe's JSON. The video stream's duration is preferred (the container's can be longer
    than the picture), then the stream's DURATION tag (mkv and webm only have that), then the container's,
    then frame count / frame rate."""
    st = (data.get("streams") or [{}])[0] or {}
    dur = _float(st.get("duration"))
    if not dur:  # the smaller one: a tag copied from a longer original can be stale
        known = (_tag_duration(st.get("tags")), _float((data.get("format") or {}).get("duration")))
        dur = min((d for d in known if d), default=0.0)
    if not dur:
        n, fps = _float(st.get("nb_frames")), _rate(st.get("avg_frame_rate"))
        dur = n / fps if n and fps else 0.0
    return Info(dur, int(_float(st.get("width"))), int(_float(st.get("height"))))


def probe(path, timeout=PROBE_TIMEOUT, tag="probe", stamp=None):
    """Duration (seconds, 0 when unknown) and picture size of a clip, through ffprobe."""
    if not have_ffmpeg():
        raise RuntimeError(MISSING_MSG)
    args = [shutil.which("ffprobe"), "-v", "error", "-select_streams", "v:0",
            "-show_entries", "format=duration:stream=duration,width,height,nb_frames,avg_frame_rate:stream_tags",
            "-of", "json", "-i", str(path)]
    code, out, err = _run(args, timeout, tag, stamp)
    if code != 0:
        raise RuntimeError(f"ffprobe could not read {os.path.basename(str(path))}: {err or 'exit code ' + str(code)}")
    try:
        return parse_probe(json.loads(out.decode("utf-8", "replace") or "{}"))
    except ValueError:
        raise RuntimeError(f"ffprobe gave no usable answer for {os.path.basename(str(path))}.")


# What the probe said about the clips looked at last. One clip is cut again and again: for its thumbnail, the
# preview, the caption request and the review.
PROBES_KEPT = 4096
_probed = OrderedDict()  # (path, size, time written) -> Info, oldest first


def _probe_once(path, tag, stamp):
    """probe(), run once per clip for as long as its file stays as it is."""
    try:
        st = os.stat(path)  # (before the probe: a clip that changes meanwhile is probed again next time)
    except OSError:
        return probe(path, tag=tag, stamp=stamp)  # ffprobe says what is wrong with it
    key = str(path), st.st_size, st.st_mtime_ns
    with _lock:
        info = _probed.get(key)
    if info is None:
        info = probe(path, tag=tag, stamp=stamp)
        with _lock:
            _probed[key] = info
            while len(_probed) > PROBES_KEPT:
                _probed.popitem(last=False)
    return info


def frame_times(duration, n):
    """Seconds of `n` evenly spaced frames: the middle of each of n equal parts of the clip (never the very
    end). An unknown or zero duration gives just the first frame."""
    n = clamp_frames(n)
    if not duration or duration <= 0:
        return [0.0]
    return [(i + 0.5) / n * duration for i in range(n)]


# --------------------------------------------------------------------------- frames
def _scale(max_side):
    m = max(16, int(max_side))
    # long side at most m, never upscaled, even sizes; ffmpeg turns the clip upright by itself
    return (f"scale='if(gt(iw,ih),min(iw,{m}),-2)':'if(gt(iw,ih),-2,min(ih,{m}))',format=yuvj420p")


def _grab(path, t, max_side, tag, stamp=None):
    """One JPEG at `t` seconds: (bytes, stderr text). Empty bytes when ffmpeg found no frame there."""
    args = [shutil.which("ffmpeg"), "-nostdin", "-loglevel", "error", "-ss", f"{max(0.0, t):.3f}", "-i", str(path),
            "-an", "-sn", "-dn", "-frames:v", "1", "-vf", _scale(max_side),
            "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "3", "-"]
    code, out, err = _run(args, FRAME_TIMEOUT, tag, stamp)
    return (out if code == 0 else b""), err


def extract_frames(path, n, max_side, cancel=None, tag="frames"):
    """`n` JPEG frames (bytes) of the clip at `path`, in time order, the long side at most `max_side`. A frame
    ffmpeg cannot give (a seek at the very end can exit 0 with nothing) is tried a bit earlier; frames that
    come out the same as an earlier one are dropped (a clip with fewer pictures than `n`). Raises RuntimeError
    (ffmpeg's text) when no frame could be read, and Cancelled when `cancel` (a callable or an Event) says stop
    or kill_all() killed the run."""
    if not have_ffmpeg():
        raise RuntimeError(MISSING_MSG)
    n = clamp_frames(n)
    stamp = _stamp(tag)  # a Stop after this point kills whatever is started, even a process still starting
    if _cancelled(cancel):
        raise Cancelled()
    info = _probe_once(path, tag, stamp)
    frames, seen, last_err = [], set(), ""
    for t in frame_times(info.duration, n):
        if _cancelled(cancel):
            raise Cancelled()
        data = b""
        for at in (t, t * 0.9, 0.0):
            data, err = _grab(path, at, max_side, tag, stamp)
            last_err = err or last_err
            if data:
                break
            if at == 0.0 or _cancelled(cancel):
                break
        if data and data not in seen:
            seen.add(data)
            frames.append((at, data))
    if not frames:
        raise RuntimeError(f"No picture could be read from {os.path.basename(str(path))}"
                           + (f": {last_err}" if last_err else "."))
    return [data for _, data in sorted(frames, key=lambda f: f[0])]  # one tried earlier can come before the others


def frames_b64(path, n, max_side, cancel=None):
    """extract_frames() as base64 strings, ready for the chat request."""
    return [base64.b64encode(f).decode("ascii") for f in extract_frames(path, n, max_side, cancel)]


# Thumbnails: at most this many ffmpeg runs at once, so a folder of 500 clips doesn't start 500 processes.
THUMB_SLOTS = 2
thumb_gate = threading.BoundedSemaphore(THUMB_SLOTS)


def middle_frame(path, max_side):
    """JPEG bytes of the frame in the middle of the clip (the grid thumbnail), at most THUMB_SLOTS at a time."""
    with thumb_gate:
        if _shutdown:  # the app closed while this waited for its turn
            raise Cancelled()
        return extract_frames(path, 1, max_side, tag="thumb")[0]
