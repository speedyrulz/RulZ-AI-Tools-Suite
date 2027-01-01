"""Looking at videos and pictures, and writing them. OpenCV and ffmpeg only: nothing here needs WanGP or a graphics card.

Colours. ffmpeg's quick conversion loses a little light every time, and a video is read and saved two or three times on
its way through a render, so every step here uses the exact conversion (found by Morpho's author, 28 Dec 2026). The YUV
numbers of a file are taken as BT.601 on the way in and on the way out, whatever the file says: that keeps the numbers as
they are, except for the very strongest BT.709 colours. What they really mean is written on the finished file (`colour_tags`)."""
import dataclasses
import os
import re
import shutil
import struct
import subprocess
import threading
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from os import remove, replace  # taken before wangp.protect() puts its guard up: results may go into a folder it only reads
from pathlib import Path

import cv2
import numpy as np

from . import timing
from .errors import NO_SPACE, UserError
from .timing import rate

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
VIDEO_EXTENSIONS = (".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".mpg", ".mpeg", ".ts", ".m2ts", ".wmv", ".flv", ".gif")
COUNTED = (".avi", ".mts", ".vob", ".ts", ".m2ts", ".mpg", ".mpeg")  # kinds where a jump to a time can end at a frame beside it
PIECES = (".ts", ".m2ts", ".mpg", ".mpeg")  # kinds that can be stuck together, each piece with a clock of its own
LEAP = 10.0  # seconds: ffmpeg takes a longer gap between two pictures of these for a new clock too
EXACT = "flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp"
TO_YUV = f"scale=out_color_matrix=bt601:out_range=tv:{EXACT}"
# HDR (PQ or HLG) to normal colours. npl: the brightness that becomes white.
FROM_HDR = ("zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
            "zscale=t=bt709:m=bt709:r=tv,format=yuv420p")
WHOLE_PICTURES = "bwdif=mode=send_frame:deint=interlaced"  # for tapes, DVDs and camcorders: two half pictures become one
QUICK = 48  # pictures: enough to know a video's speed
HDR_TRANSFERS = ("smpte2084", "arib-std-b67")
_HIDE = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}

_wangp = None
_running = set()
_running_lock = threading.Lock()


def use_wangp(folder):
    """Prefer the ffmpeg that comes with this WanGP."""
    global _wangp
    _wangp = Path(folder) if folder else None


def ffmpeg():
    name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    if _wangp is not None:
        for own in (_wangp / "ffmpeg_bins" / name, _wangp / name):
            if own.is_file():
                return str(own)
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        found = shutil.which("ffmpeg")
        if found:
            return found
    raise UserError("ffmpeg is missing. Set the engine up again on the Engine page, then try again.")


def run(args, check=lambda: None):
    """One ffmpeg run -> (it worked, what it said). check: asked while it runs; when it raises, ffmpeg is ended."""
    process = start(["-nostdin", "-y", *args], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        while True:
            try:
                said = process.communicate(timeout=0.25)[1].decode("utf-8", "replace").strip()
                break
            except subprocess.TimeoutExpired:
                check()
    except BaseException:
        process.kill()
        process.communicate()
        raise
    finally:
        ended(process)
    if process.returncode and "No space left" in said:
        raise UserError(NO_SPACE)
    if process.returncode:
        print(f"[ffmpeg] {said[-600:]}")
    return process.returncode == 0, said


def start(args, **pipes):
    process = subprocess.Popen([ffmpeg(), "-hide_banner", "-loglevel", "error", *args], **pipes, **_HIDE)
    with _running_lock:
        _running.add(process)
    return process


def ended(process):
    with _running_lock:
        _running.discard(process)


def end_all():
    """The engine is closing: nothing it started stays behind."""
    with _running_lock:
        processes = list(_running)
    for process in processes:
        try:
            process.kill()
        except OSError:
            pass


# ---- what a file is ----

@dataclasses.dataclass(frozen=True)
class Clip:
    """A video as the engine reads it. Sides are even. `frames`, `fps`, `start` and `steady` are what the file says until
    somebody looked at its pictures (`measured`)."""
    path: str
    width: int
    height: int
    frames: int
    fps: float
    zero: float = 0.0  # the earliest time in the file: a piece of a recording may start at 5 seconds
    start: float = 0.0  # when its first picture is shown, in seconds after `zero`: the sound may start earlier
    steady: bool = True  # else it is read as if it were, see timing.clock
    interlaced: bool = False
    hdr: bool = False
    # (matrix, primaries, transfer) as numbers for a finished file made from it
    tags: tuple = (1, 1, 1)
    audio: bool = False
    codec: str = ""
    pixels: str = ""


def stamp_of(path):
    """Tells a changed file from the one we knew."""
    try:
        facts = os.stat(path)
    except OSError:
        raise UserError(f"{os.path.basename(str(path))} is not there any more.") from None
    return f"{os.path.basename(path)}|{facts.st_size}|{int(facts.st_mtime)}"


def refuse_lists(path):
    """ffmpeg goes by what is in a file, and some files are only a list of others, which it would then open: a video from a stranger
    could pull pictures out of other folders. Such lists are text, and every real video has a zero near its start."""
    try:
        with open(path, "rb") as file:
            start = file.read(1 << 20)
    except OSError:
        return  # whoever reads it next says what is wrong
    words = start.split(b"\0", 1)[0].lower()
    if start and (len(words) >= min(len(start), 4096) or words.lstrip(b"\xef\xbb\xbf \t\r\n").startswith((b"ffconcat", b"#extm3u", b"<")) or b"<mpd" in words or b"c=in " in words):
        raise UserError(f"Could not read {os.path.basename(str(path))}. It is a text or a list of other files, not a video. Open the video itself.")


def is_image(path):
    return os.path.splitext(str(path))[1].lower() in IMAGE_EXTENSIONS


_MATRIX = {"bt709": 1, "fcc": 4, "bt470bg": 5, "smpte170m": 6, "smpte240m": 7, "bt2020nc": 9, "bt2020c": 10}
_PRIMARIES = {"bt709": 1, "bt470m": 4, "bt470bg": 5, "smpte170m": 6, "smpte240m": 7, "film": 8, "bt2020": 9, "smpte432": 12, "smpte431": 11}
_TRANSFER = {"bt709": 1, "bt470m": 4, "gamma22": 4, "bt470bg": 5, "gamma28": 5, "smpte170m": 6, "smpte240m": 7, "linear": 8, "iec61966-2-1": 13,
             "bt2020-10": 14, "bt2020-12": 15}


def colour_tags(pixels, height):
    """What to write on a file whose YUV numbers came from a stream described as `pixels` ("yuv420p(tv, bt709, progressive)").
    A file that says nothing gets what players assume for its size, so it still looks the same at another size."""
    inside = re.search(r"\(([^)]*)\)", pixels)
    if re.match(r"(gbr|rgb|bgr|argb|abgr|0rgb|pal8|gray|mono|ya8|ya16)", pixels):
        return 6, 1, 13  # we made the YUV numbers ourselves, out of RGB
    for part in (inside.group(1).split(",") if inside else []):
        names = part.strip().split("/")
        if len(names) == 1:
            names *= 3
        if len(names) == 3 and names[0] in _MATRIX:
            matrix = _MATRIX[names[0]]
            return matrix, _PRIMARIES.get(names[1], 6 if matrix in (5, 6) else 1), _TRANSFER.get(names[2], 6 if matrix in (5, 6) else 1)
    return (6, 6, 6) if height < 720 else (1, 1, 1)


def _describe(path):
    """ffmpeg's own description of a file: {"video": line, "audio": the codec of every sound track, "seconds": float,
    "start": the earliest time in it, "ticks": per second, or None}."""
    try:
        done = subprocess.run([ffmpeg(), "-hide_banner", "-nostdin", "-i", str(path)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE, timeout=60, **_HIDE)
    except subprocess.TimeoutExpired:
        return {"video": "", "audio": [], "seconds": 0.0, "start": 0.0, "ticks": None}
    said = done.stderr.decode("utf-8", "replace")
    said = said.split("Input #0", 1)[-1]
    video, audio = "", []
    for line in said.splitlines():
        if not re.match(r"\s*Stream #0:", line):
            continue
        if " Video: " in line and not video and "(attached pic)" not in line:
            video = line.split(" Video: ", 1)[1].strip()
        if " Audio: " in line:
            audio.append(re.match(r"\w*", line.split(" Audio: ", 1)[1]).group(0))
    start = re.search(r"Duration: .*start: (-?[\d.]+)", said)
    length = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", said)
    seconds = sum(float(part) * unit for part, unit in zip(length.groups(), (3600, 60, 1))) if length else 0.0
    ticks = re.search(r"([\d.]+)(k?) tbn", video)
    return {"video": video, "audio": audio, "seconds": seconds, "start": float(start.group(1)) if start else 0.0,
            "ticks": round(float(ticks.group(1)) * (1000 if ticks.group(2) else 1)) or None if ticks else None}


def _steady(fps):
    """29.97 -> 30000/1001: ffmpeg prints two digits only."""
    for whole in (24, 30, 48, 60, 120):
        if abs(fps - whole / 1.001) < 0.006:
            return whole / 1.001
    return fps


def probe(path):
    """-> Clip, as the file describes itself. Reads the first picture, so a file that opens but cannot be read is found here."""
    name = os.path.basename(str(path))
    if not os.path.isfile(path):
        raise UserError(f"{name} is not there any more.")
    refuse_lists(path)
    seen = _describe(path)
    line = seen["video"]
    codec = re.match(r"\w+", line)
    pixels = next((part.strip() for part in re.split(r",(?![^(]*\))", line)[1:2]), "")
    width = height = frames = 0
    fps = 0.0
    cap = cv2.VideoCapture(str(path))
    try:
        if cap.isOpened():
            ok, first = cap.read()
            if ok:
                height, width = first.shape[:2]
                fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    if not width:  # OpenCV cannot read it (AV1 for example), ffmpeg may
        size = re.search(r"[ ,](\d{2,5})x(\d{2,5})", line)
        if size:
            width, height = int(size.group(1)), int(size.group(2))
    if not 1 <= fps <= 240:
        said = re.search(r"([\d.]+) fps", line) or re.search(r"([\d.]+) tbr", line)
        fps = _steady(float(said.group(1))) if said else 0.0
    if not 1 <= fps <= 240:
        fps = 24.0
    shape = re.search(r"SAR (\d+):(\d+)", line)
    if shape and int(shape.group(2)) and int(shape.group(1)) != int(shape.group(2)):  # pixels that are not square
        width = round(width * int(shape.group(1)) / int(shape.group(2)))
    width, height = width // 2 * 2, height // 2 * 2
    if width < 32 or height < 32:
        raise UserError(f"Could not read {name}. It may be damaged, or of a kind that cannot be read here.")
    clip = Clip(str(path), width, height, max(frames or round(seen["seconds"] * fps), 1), fps, seen["start"],
                hdr=any(word in line for word in HDR_TRANSFERS), tags=colour_tags(pixels, height), audio=bool(seen["audio"]),
                codec=codec.group(0) if codec else "", pixels=pixels)
    if clip.hdr:
        clip = dataclasses.replace(clip, tags=(1, 1, 1))
    if next(frames_of(clip, count=1), None) is None:
        raise UserError(f"Could not read {name}. It may be damaged, or of a kind that cannot be read here.")
    return clip


def look(clip, count=None, see=lambda small: None, size=(48, 27)):
    """Read the pictures of a video, all or the first `count`, and hand a small BGR copy of each to `see`.
    -> (the clip as it really is, the number of the picture that belongs to each of its frames). For a steady video those are
    0, 1, 2 ...; `frames_of` and `picture_at` give the same pictures for the same frames."""
    chain = f"showinfo=checksum=0,idet,scale={size[0]}:{size[1]}:flags=area,format=bgr24"
    reader = start(["-loglevel", "info", "-nostats", "-nostdin", "-copyts", "-i", clip.path, "-map", "0:v:0", "-fps_mode", "passthrough",
                    *(["-frames:v", str(count)] if count else []), "-vf", chain, "-f", "rawvideo", "-"],
                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ticks, facts, combed = Fraction(1), [], False

    def listen():
        nonlocal ticks, combed
        for line in iter(reader.stderr.readline, b""):
            line = line.decode("utf-8", "replace")
            unit = re.search(r"config in time_base: (\d+)/(\d+)", line)
            if unit:
                ticks = Fraction(int(unit.group(1)), int(unit.group(2)) or 1)
            fact = re.search(r"\bn: *\d+ pts: *(\S+) .*?duration: *(\S+) .*? i:(\w)", line)
            if fact:
                facts.append((*(int(part) if re.fullmatch(r"-?\d+", part) else None for part in fact.groups()[:2]), fact.group(3) in "TB"))
            kinds = re.search(r"Multi frame detection: TFF: *(\d+) BFF: *(\d+) Progressive: *(\d+)", line)
            if kinds:  # many camcorders mark whole pictures as halves. Where little moves, few pictures give it away
                combed = int(kinds.group(1)) + int(kinds.group(2)) > int(kinds.group(3)) / 50

    listener = threading.Thread(target=listen, daemon=True)
    listener.start()
    read, bytes_each = 0, size[0] * size[1] * 3
    try:
        while True:
            data = reader.stdout.read(bytes_each)
            if len(data) < bytes_each:
                break
            read += 1
            see(np.frombuffer(data, np.uint8).reshape(size[1], size[0], 3))
        listener.join(10)
    finally:
        reader.stdout.close()
        reader.kill()
        reader.wait()
        listener.join(1)
        reader.stderr.close()
        ended(reader)
    facts = facts[:read]
    if not facts:
        raise UserError(f"Could not read {os.path.basename(clip.path)}. It may be damaged, or of a kind that cannot be read here.")
    times, usual = [], 1 / clip.fps
    for at, _, _ in facts:  # one without a time follows the one before
        times.append(float(at * ticks) - clip.zero if at is not None else times[-1] + usual if times else 0.0)
    fps, first, steady = timing.clock(times, clip.fps)
    shown = np.arange(len(times)) if steady else timing.held(times, fps, float((facts[-1][1] or 0) * ticks))
    return dataclasses.replace(clip, frames=len(shown), fps=fps, start=first if first > 0.002 else 0.0, steady=steady,
                               interlaced=combed and sum(half for _, _, half in facts) * 2 > len(facts)), shown


def packets(path):
    """The number of pictures in a file that does not say how long it is, without looking at them."""
    said = start(["-loglevel", "info", "-nostdin", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "null", "-"], stdin=subprocess.DEVNULL,
                 stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        found = re.findall(r"frame= *(\d+)", said.communicate()[1].decode("utf-8", "replace"))
    finally:
        ended(said)
    return int(found[-1]) if found else 0


def clock_leaps(path):
    """Whether the clock of a recording goes back, or far ahead, on its way: pieces that were stuck together, or a broadcast
    with a break. Reads the file without looking at the pictures."""
    reader = start(["-nostdin", "-copyts", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "framecrc", "-"], stdin=subprocess.DEVNULL,
                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    ticks, before, stuck = Fraction(1, 90000), None, 0
    try:
        for line in iter(reader.stdout.readline, b""):
            unit = re.match(rb"#tb 0: (\d+)/(\d+)", line)
            if unit:
                ticks = Fraction(int(unit.group(1)), int(unit.group(2)))
            packet = re.match(rb"0, *(-?\d+),", line)
            if packet:
                at = int(packet.group(1))
                stuck = stuck + 1 if at == before else 0  # ffmpeg writes no time that goes back: it holds the last one
                if stuck > 2 or before is not None and (at - before) * ticks > LEAP:
                    return True
                before = at
        return False
    finally:
        reader.stdout.close()
        reader.kill()
        reader.wait()
        ended(reader)


def with_one_clock(path, target):
    """A copy of such a recording, not encoded again, in which ffmpeg put the pieces one after the other."""
    part = f"{os.path.splitext(target)[0]}.part.mkv"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    try:
        for sound in ("copy", "pcm_s24le"):  # MKV does not take the sound of every disc as it is
            if run(["-fflags", "+genpts", "-i", str(path), "-map", "0:v:0", "-map", "0:a?", "-c:v", "copy", "-c:a", sound, part])[0]:
                replace(part, target)
                return target
    finally:
        if os.path.isfile(part):
            remove(part)
    return str(path)


def playable(clip):
    """Chromium, which draws the app's window, plays this file itself, and at the times the engine counts by."""
    if clip.zero * clip.fps >= 0.25:  # Chromium keeps the file's own times, and only moves those before 0
        return False
    kind = os.path.splitext(clip.path)[1].lower()
    plain = clip.pixels.startswith(("yuv420p(", "yuvj420p")) or clip.pixels == "yuv420p"
    if clip.hdr or not plain:
        return False
    return (clip.codec == "h264" and kind in (".mp4", ".m4v", ".mov")) or (clip.codec in ("vp8", "vp9", "av1") and kind in (".webm", ".mp4"))


def quick_look(path):
    """-> Clip, from its first second or two. Its length is what the file says: only `look` at all of it tells for sure."""
    clip = probe(path)
    seen, shown = look(clip, QUICK)
    if shown[-1] + 1 < QUICK:
        return seen  # that was all of it
    seconds = _describe(path)["seconds"]
    if not seconds:
        frames = packets(path)
    elif abs(seen.fps / clip.fps - 1) < 0.01:
        frames = clip.frames
    else:
        frames = round((seconds - seen.start) * seen.fps)
    return dataclasses.replace(seen, frames=max(frames, seen.frames))


def describe(path, clip=None, counted=False):
    """The `source` of the protocol. clip: the video. counted: somebody looked at all of it."""
    path = os.path.abspath(path)
    stamp = stamp_of(path)
    facts = {"path": path, "name": os.path.basename(path), "bytes": os.path.getsize(path), "stamp": stamp, "counted": True, "start": 0.0}
    if is_image(path):
        height, width = read_image(path).shape[:2]
        return {**facts, "kind": "image", "width": width, "height": height, "frames": 1, "fps": 24.0, "seconds": 0.0, "audio": False,
                "hdr": False, "playable": os.path.splitext(path)[1].lower() not in (".tif", ".tiff")}
    clip = clip or quick_look(path)
    return {**facts, "kind": "video", "width": clip.width, "height": clip.height, **clock_facts(clip), "counted": counted,
            "audio": clip.audio, "hdr": clip.hdr, "playable": playable(clip)}


def clock_facts(clip):
    return {"frames": clip.frames, "fps": round(clip.fps, 5), "start": round(clip.start, 4), "seconds": round(clip.frames / clip.fps, 3)}


# ---- pictures ----

def read_image(path):
    """A picture file as BGR, 8 bits, the right way up, see-through parts on white. Any file name works, also on Windows."""
    name = os.path.basename(str(path))
    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        raise UserError(f"{name} is not there any more.") from None
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None  # turned by its EXIF note
    if image is None:
        raise UserError(f"Could not read {name}. It may be damaged, or of a kind that cannot be read here.")
    whole = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if name.lower().endswith((".png", ".webp", ".tif", ".tiff")) else None
    if whole is not None and whole.ndim == 3 and whole.shape[2] == 4 and whole.shape[:2] == image.shape[:2]:
        top = float(np.iinfo(whole.dtype).max) if whole.dtype.kind == "u" else 1.0
        cover = whole[..., 3:].astype(np.float32) / top
        if cover.min() < 1:
            image = (whole[..., :3].astype(np.float32) / top * 255 * cover + 255 * (1 - cover)).round().clip(0, 255).astype(np.uint8)
    return image


def save_image(image, path, comment=None):
    """Written beside its place first, so a half file is never taken for a finished one. comment: a note in a PNG."""
    path = Path(path)
    ok, data = cv2.imencode(path.suffix, image, [cv2.IMWRITE_JPEG_QUALITY, 88] if path.suffix == ".jpg" else [])
    if not ok:
        raise UserError(f"Could not write {path.name}.")
    data = data.tobytes()
    if comment:
        note = b"tEXtComment\0" + comment.encode("latin-1", "replace")
        data = data[:33] + struct.pack(">I", len(note) - 4) + note + struct.pack(">I", zlib.crc32(note)) + data[33:]  # after the 33 bytes every PNG starts with
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.stem}.part{path.suffix}")
    try:
        with open(part, "wb") as file:  # numpy's own way does not say when the drive is full
            file.write(data)
        replace(part, path)
    finally:
        if part.is_file():
            remove(part)
    return str(path)


# ---- frames in and out ----

def _read(clip, before=(), count=None, clock="", last=None, shape=None, check=None):
    """Its pictures as ffmpeg gives them, whole ones and with exact colours. last: another last step than the one to BGR, whose
    pictures have this shape. check: asked while it runs, also during the long wait for a picture far back; when it raises, this ends."""
    shape = shape or (clip.height, clip.width, 3)
    size = int(np.prod(shape))
    chain = [WHOLE_PICTURES] if clip.interlaced else []
    chain += [clock] if clock else []
    chain += [FROM_HDR] if clip.hdr else []
    chain.append(last or f"scale={clip.width}:{clip.height}:in_color_matrix=bt601:out_range=pc:{EXACT},format=bgr24")
    reader = start([*before, "-nostdin", "-i", clip.path, "-map", "0:v:0", "-fps_mode", "passthrough",
                    *(["-frames:v", str(count)] if count else []), "-vf", ",".join(chain), "-f", "rawvideo", "-"],
                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=size)
    over, why = threading.Event(), []

    def watch():
        try:
            check()
            while not over.wait(0.25):
                check()
        except BaseException as error:
            why.append(error)
            reader.kill()
    if check:
        threading.Thread(target=watch, daemon=True).start()
    try:
        while True:
            data = reader.stdout.read(size)
            if why:
                raise why[0]
            if len(data) < size:
                break
            yield np.frombuffer(data, np.uint8).reshape(shape)
    finally:
        over.set()
        reader.stdout.close()
        reader.kill()
        reader.wait()
        ended(reader)


def picture_at(clip, frame, last=None, shape=None, check=None):
    """One picture of a video, by its number, without reading all that comes before: the last one shown before the middle of
    that frame's time."""
    end = clip.start + (frame + 0.502) / clip.fps  # a bit more than the middle: ffmpeg rounds it, and an AVI knows whole frames only
    for back in (max(2 / clip.fps, 0.25), 3.0, 10.0, end):  # a picture can stand still for long, and TS files are entered late
        begin = max(end - back, 0.0)
        picture = None
        for picture in _read(clip, ["-copyts", *(["-ss", f"{begin:.6f}"] if begin else [])], clock=f"trim=end={end + clip.zero:.6f}", last=last, shape=shape, check=check):
            pass
        if picture is not None or not begin or frame >= clip.frames:
            return picture
    return None


def frames_of(clip, count=None):
    """Every frame of a video in order, as height x width x 3 (BGR). A video that is not steady is read by a steady clock."""
    seen, last = 0, None
    count = count if clip.steady else min(count or clip.frames, clip.frames)
    clock = "" if clip.steady else f"setpts=PTS-STARTPTS,fps={rate(clip.fps)}"
    pictures = _read(clip, (), count, clock)
    try:
        for last in pictures:
            seen += 1
            yield last
            if seen == count:
                return
    finally:
        pictures.close()
    if seen and not clip.steady and seen < count:  # the last picture stays for a while, and ffmpeg may have left it out
        ending = picture_at(clip, clip.frames - 1)
        for _ in range(count - seen):
            yield last if ending is None else ending


def finds_frames(clip):
    """Whether a start inside this video finds its frame at once. In the others all frames before it are counted."""
    return clip.steady and os.path.splitext(clip.path)[1].lower() not in COUNTED


def _some(clip, start, count, last, shape, check=None):
    """`count` pictures from frame `start` on, in another form. The last one stays when the file has fewer."""
    before, clock = [], [] if clip.steady else [f"setpts=PTS-STARTPTS,fps={rate(clip.fps)}"]
    if start and finds_frames(clip):
        before = ["-ss", f"{max(clip.start + (start - 0.5) / clip.fps, 0):.6f}"]
    elif start:  # such a file is entered late, or its frames are not where they should be: count them
        clock.append(f"trim=start_frame={start},setpts=PTS-STARTPTS")
    seen, picture = 0, None
    pictures = _read(clip, before, count, ",".join(clock), last, shape, check)
    try:
        for picture in pictures:
            seen += 1
            yield picture
    finally:
        pictures.close()
    if picture is None:
        raise UserError(f"Could not read {os.path.basename(clip.path)}. It may be damaged, or shorter than it says.")
    for _ in range(count - seen):
        yield picture


MATRICES = {1: "bt709", 4: "fcc", 7: "smpte240m", 9: "bt2020", 10: "bt2020"}  # the others are BT.601


def small_frames(clip, width, height, start, count, tags=None, check=None):
    """Some pictures as RGB at another size, softened properly when they get smaller. tags: what the file's numbers mean, when
    the file itself does not say it."""
    return _some(clip, start, count, _small(width, height, tags or clip.tags), (height, width, 3), check)


def _small(width, height, tags):
    return f"scale={width}:{height}:in_color_matrix={MATRICES.get(tags[0], 'bt601')}:out_range=pc:flags=area+accurate_rnd+full_chroma_int+full_chroma_inp,format=rgb24"


def few_frames(clip, start, count, check=None):
    """A handful of pictures as RGB, at once. Where frames have to be counted, each is looked up by its time instead."""
    if finds_frames(clip) or start < 100:
        return list(small_frames(clip, clip.width, clip.height, start, count, check=check))
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda frame: picture_at(clip, frame, _small(clip.width, clip.height, clip.tags), (clip.height, clip.width, 3), check), range(start, start + count)))
    there = [picture for picture in found if picture is not None]
    if not there:
        raise UserError(f"Could not read {os.path.basename(clip.path)}. It may be damaged, or shorter than it says.")
    return [there[0] if picture is None else picture for picture in found]


def yuv_frames(clip, start, count):
    """Some pictures as they are in the file: one block with the light on top and the two colours, a quarter each, below."""
    return _some(clip, start, count, f"scale={clip.width}:{clip.height}:in_color_matrix=bt601:out_color_matrix=bt601:out_range=tv:{EXACT},format=yuv420p",
                 (clip.height * 3 // 2, clip.width))


def resize(image, width, height):
    if image.shape[1] == width and image.shape[0] == height:
        return image
    grow = width > image.shape[1]
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LANCZOS4 if grow else cv2.INTER_AREA)


WRITTEN = (6, 2, 2)  # the colour note of what Writer makes: BT.601 numbers, the rest not said


class Writer:
    """Pictures in, an H.264 file without sound out. The file gets its name only when it is complete. yuv: the pictures are
    those of `yuv_frames`, and their numbers go into the file as they are."""

    def __init__(self, target, width, height, fps, crf=10, preset="medium", yuv=False):
        self.target, self.part = str(target), f"{os.path.splitext(str(target))[0]}.part.mp4"
        os.makedirs(os.path.dirname(self.target), exist_ok=True)
        self.shape = (height * 3 // 2, width) if yuv else (height, width, 3)
        self.count = 0
        self.process = start(["-nostats", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p" if yuv else "bgr24", "-s", f"{width}x{height}", "-r", rate(fps), "-i", "-",
                              *([] if yuv else ["-vf", TO_YUV]), "-c:v", "libx264", "-crf", str(crf), "-preset", preset, "-pix_fmt", "yuv420p",
                              "-bsf:v", f"h264_metadata=matrix_coefficients={WRITTEN[0]}", self.part],
                             stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.said = b""
        self.listener = threading.Thread(target=self._listen, daemon=True)
        self.listener.start()

    def _listen(self):
        for piece in iter(lambda: self.process.stderr.read(4096), b""):
            self.said = (self.said + piece)[-4000:]

    def write(self, frame):
        assert frame.shape == self.shape, (frame.shape, self.shape)
        try:
            self.process.stdin.write(np.ascontiguousarray(frame).data)
        except OSError:
            self._fail()
        self.count += 1

    def _end(self):
        try:
            self.process.stdin.close()
        except OSError:
            pass
        self.process.wait()
        self.listener.join(5)
        ended(self.process)

    def _fail(self):
        self.cancel()
        said = self.said.decode("utf-8", "replace")
        print(f"[ffmpeg] {said[-600:]}")
        raise UserError(NO_SPACE if "No space left" in said else f"Could not write {os.path.basename(self.target)}. The log on the Engine page says why.")

    def close(self):
        self._end()
        if self.process.returncode or not os.path.isfile(self.part) or not self.count:
            self._fail()
        replace(self.part, self.target)
        return self.target

    def cancel(self):
        try:
            self.process.kill()
        except OSError:
            pass
        self._end()
        try:
            remove(self.part)
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        if kind is None:
            self.close()
        else:
            self.cancel()


IN_MP4 = ("aac", "mp3", "ac3", "eac3", "alac")  # sound that goes into an MP4 as it is and that Windows plays there


def seal(video, target, source, fps, tags=None, sound=True, start=0.0, sound_from=None, seconds=None, made_at=None, tell=lambda text: None, drawn_by="LTX-2.5",
         comment=None):
    """The last step: the finished pictures (not encoded again) with the sound of the original, the original's frame rate and
    the right colour note. start: when the first picture is shown, counted from the start of the source, so that a sound that
    starts earlier or later stays in its place. sound_from, seconds: only that part of the sound. made_at: the frame rate the
    pictures were saved at, when it is not the original's. tell: hears a sentence when sound had to be left out or got fewer channels.
    drawn_by: the model, named in the file's own note. comment: another note than that. WanGP's notes, with folder names in them, are left out."""
    target = str(target)
    part = f"{os.path.splitext(target)[0]}.part.mp4"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    steps = []
    if made_at and rate(made_at) != rate(fps):  # the same pictures by another clock, one fine enough that no time is rounded
        ticks = _describe(video)["ticks"] or 90000
        slower = (Fraction(rate(made_at)) / Fraction(rate(fps))).limit_denominator(max(int(10 ** 9 * min(fps, 1) / ticks), 1))
        times = f"{slower.numerator}/{slower.denominator}"
        steps.append(f"setts=time_base=1/{ticks * slower.denominator}:prescale=1:pts=PTS*{times}:dts=DTS*{times}"
                     f":duration=DURATION*{times}")
        start /= slower  # the clock above slows this down as well
    base = ["-copyts", "-itsoffset", f"{start:.6f}", "-i", str(video)]
    note = ["-map_metadata", "-1", "-map_chapters", "-1", "-metadata", f"comment={comment or f'Upscaled with AI (RulZ Video Upscaler, WanGP, {drawn_by})'}",
            "-movflags", "+faststart"]
    if tags:
        steps.append(f"h264_metadata=matrix_coefficients={tags[0]}:colour_primaries={tags[1]}:transfer_characteristics={tags[2]}"
                     ":video_full_range_flag=0")
    else:
        note += ["-tag:v", "hvc1"]
    if steps:
        note += ["-bsf:v", ",".join(steps)]
    seen = _describe(source) if sound else {"audio": []}
    tracks = [(track, codec, "") for track, codec in enumerate(seen["audio"])]

    def write(tracks, copy):
        args = [*base]
        if tracks and sound_from is None:
            args += ["-itsoffset", f"{-seen['start']:.6f}", "-i", str(source)]
        elif tracks:
            args += ["-ss", f"{sound_from:.6f}", "-t", f"{seconds:.6f}", "-i", str(source)]
        args += ["-map", "0:v:0", "-c:v", "copy"]
        for place, (track, codec, fewer) in enumerate(tracks):
            kept = copy and codec in IN_MP4 and sound_from is None and not fewer
            chain = [f"asetpts=PTS-{sound_from + seen['start']:.6f}/TB"] if sound_from is not None else []
            chain += [fewer] if fewer else []
            args += ["-map", f"1:a:{track}", f"-c:a:{place}", *(["copy"] if kept else ["aac", f"-b:a:{place}", "256k"])]
            args += [f"-filter:a:{place}", ",".join(chain)] if chain else []
        return run([*args, *note, part])[0] and os.path.isfile(part) and os.path.getsize(part)

    def way(track):
        """How a sound track can be written: as it is, as two channels, only its first one, or not at all (None)."""
        return next((fewer for fewer in ("", "aformat=channel_layouts=stereo", "pan=mono|c0=c0")
                     if run(["-t", "1", "-i", str(source), "-map", f"0:a:{track}", *(["-af", fewer] if fewer else []), "-c:a", "aac", "-f", "null", "-"])[0]), None)

    try:
        worked = write(tracks, True) or tracks and write(tracks, False)
        if not worked and tracks:  # one of them may be of a kind nobody reads, like the second one of new iPhones, or have 16 channels
            tracks = [(track, codec, fewer) for track, codec, _ in tracks for fewer in [way(track)] if fewer is not None]
            worked = tracks and (write(tracks, True) or write(tracks, False))
            if not worked:
                tracks = []
                worked = write([], False)
        if worked:
            lost = len(seen["audio"]) - len(tracks)
            if lost:
                tell("The sound could not be read, so the result has none." if not tracks else
                     f"{lost} of the {lost + len(tracks)} sound tracks could not be read. The result has the others." if len(tracks) > 1 or lost > 1
                     else "One of the two sound tracks could not be read. The result has the other one.")
            if any(fewer for _, _, fewer in tracks):
                tell("The sound has more channels than the result can hold, so it has fewer there.")
            replace(part, target)
            return target
    finally:
        if os.path.isfile(part):
            remove(part)
    raise UserError(f"Could not write {os.path.basename(target)}. The log on the Engine page says why.")


# ---- small pictures and the copy for the window ----

def thumbs(path, frames, width, folder, clip=None):
    """One JPEG per frame asked for, None where there is none. Made once. clip: the video, when it is one."""
    width = int(min(max(int(width), 32), 1920))
    wanted = [max(int(frame), 0) for frame in frames][:400]
    files = [os.path.join(folder, f"{frame:07d}_{width}.jpg") for frame in wanted]

    def keep(image, target):
        save_image(resize(image, width, max(round(image.shape[0] * width / image.shape[1]), 2)), target)
    if is_image(path):
        if not all(os.path.isfile(file) for file in files):
            image = read_image(path)
            for file in set(files):
                keep(image, file)
        return files
    todo = sorted({frame: file for frame, file in zip(wanted, files) if not os.path.isfile(file)}.items())
    if todo:
        clip = clip or probe(path)
        # OpenCV is quicker, but it finds a frame by the rate the file names
        slow = clip.hdr or clip.interlaced or not clip.steady or clip.start * clip.fps > 0.4 or os.path.splitext(clip.path)[1].lower() in PIECES
        cap = None if slow else cv2.VideoCapture(clip.path)
        try:
            if cap is not None and abs((cap.get(cv2.CAP_PROP_FPS) or 0) / clip.fps - 1) > 0.002:
                cap.release()
                cap = None
            for frame, file in todo:
                image = None
                if cap is not None and cap.isOpened():
                    if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, image = cap.read()
                    image = resize(image, clip.width, clip.height) if ok else None
                if image is None:
                    image = picture_at(clip, frame)
                if image is not None:
                    keep(image, file)
        finally:
            if cap is not None:
                cap.release()
    return [file if os.path.isfile(file) else None for file in files]


def preview(path, target, check=lambda: None, clip=None):
    """A small H.264 copy with the same pictures at the same times, for a file the window cannot play."""
    if os.path.isfile(target):
        return target
    if is_image(path):
        image = read_image(path)
        share = min(1.0, 2560 / max(image.shape[:2]))
        return save_image(resize(image, max(round(image.shape[1] * share), 1), max(round(image.shape[0] * share), 1)), target)
    clip = clip or quick_look(path)
    share = min(1.0, 1920 / max(clip.width, clip.height))
    width, height = round(clip.width * share / 2) * 2, round(clip.height * share / 2) * 2
    matrix, primaries, transfer = clip.tags
    chain = (f"{WHOLE_PICTURES}," if clip.interlaced else "") + (f"{FROM_HDR}," if clip.hdr else "") + \
        f"scale={width}:{height}:in_color_matrix=bt601:out_color_matrix=bt601:out_range=tv:{EXACT},format=yuv420p"
    part = f"{os.path.splitext(target)[0]}.{threading.get_ident()}.part.mp4"  # an ended one may still hold its file for a moment
    os.makedirs(os.path.dirname(target), exist_ok=True)
    common = ["-copyts", "-itsoffset", f"{-clip.zero:.6f}", "-i", clip.path, "-map", "0:v:0", "-fps_mode", "passthrough", "-vf", chain,
              "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
              "-g", "24", "-bsf:v", f"h264_metadata=matrix_coefficients={matrix}:colour_primaries={primaries}:transfer_characteristics={transfer}",
              "-map_metadata", "-1", "-movflags", "+faststart"]
    try:
        for sound in (["-map", "0:a:0?", "-c:a", "aac", "-b:a", "160k"], ["-an"]):
            if run([*common, *sound, part], check)[0]:
                replace(part, target)
                return target
    finally:
        if os.path.isfile(part):
            remove(part)
    raise UserError(f"Could not make a preview of {os.path.basename(clip.path)}.")
