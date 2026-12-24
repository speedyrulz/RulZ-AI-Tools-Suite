"""The sound of a clip as a WAV file: 16-bit PCM with the source's own sample rate and channels, exactly as long as
the clip, and every sample where it is heard with the picture.

write_sound()  one clip's sound (no Qt)
SoundJob       the same in a thread, reporting as an export job does
SoundRun       writes the sound of several clips in the background

The sound is decoded here (PyAV) and placed by its own times, which are on the same clock as the video frames'. A
stretch without sound is silence, so what follows it stays in its place.
"""
from __future__ import annotations

import itertools
import math
import os
import struct
import threading
from collections import deque
from dataclasses import dataclass
from fractions import Fraction

import av
import numpy as np
from PySide6.QtCore import QObject, Qt, Signal

from .cliplist import ClipEntry
from .export import default_output_path, made_up_lag, picture_start, unique_path
from .filesrun import FilesRun, discard, make_partial, name_new
from .npzcache import Cancelled
from .probe import VideoInfo
from .waveform import _samples

H3_SECONDS = Fraction(362, 24)      # what MiniMax H3 training uses of a sound file: 362 frames at 24 fps
BACK = (2.0, 10.0, 60.0)            # seconds before In to look for the sound from, until that is early enough
WARM_UP = 0.25                      # seconds a decoder may need before its sound is right (AAC, MP3)
APART = 30.0                        # seconds the picture may be ahead of its sound in a file
JITTER = 0.010                      # seconds a frame may be off from where the one before ended. More is a gap: the
                                    # shortest one, a lost packet, is 20 ms; the times of a recording can waver by
                                    # a few ms, and following them would make it crackle
LOOK_AHEAD = 24                     # frames that are asked whether a jump in the times is real (half a second of AAC)
PAST = LOOK_AHEAD                   # frames past Out that end the reading
MAX_BYTES = 0xFFFFFFFF - 1024       # a WAV file counts its bytes in 32 bits


# ------------------------------------------------------------------ reading
def _time(packet) -> float | None:
    t = packet.dts if packet.dts is not None else packet.pts
    return None if t is None or packet.time_base is None else float(t * packet.time_base)


def _packets_from(path: str, t: float):
    """(container, its first audio stream, packets of that and the picture, whether they come from the start of the
    file) from a place early enough to have the sound at t. The caller closes the container."""
    c = av.open(path)
    try:
        for back in (*BACK, None):
            if back is None or t - back <= 0:
                break
            try:
                c.seek(round((t - back) * av.time_base), backward=True)
            except av.error.FFmpegError:
                continue
            stream = c.streams.audio[0]
            packets = c.demux(stream, *c.streams.video[:1])
            # Some seeks land later than they were aimed. The first packet with a time tells.
            read = []
            for p in packets:
                read.append(p)
                if _time(p) is not None:
                    break
            if read and _time(read[-1]) is not None and _time(read[-1]) <= t - WARM_UP:
                return c, stream, itertools.chain(read, packets), False
        c.close()
        c = av.open(path)       # (no seek at all: one to the start can miss it)
        stream = c.streams.audio[0]
        return c, stream, c.demux(stream, *c.streams.video[:1]), True
    except BaseException:
        c.close()
        raise


def _frames(stream, packets, from_start: bool, end: float, cancelled=None):
    """(time, frame) of the decoded sound, until `end` is passed. A packet that can't be decoded (a damaged spot)
    leaves a gap; when none can, the last one's error is raised."""
    error, any_frames, past = None, False, 0
    # where a frame without a time of its own goes: after the one before
    follows = None
    if from_start:
        follows = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0
    for packet in packets:
        if cancelled is not None and cancelled():
            raise Cancelled
        if packet.stream.index != stream.index:
            t = _time(packet)
            if t is not None and t > end + APART:
                break           # (the sound has ended before the picture)
            continue
        try:
            frames = packet.decode()
        except av.error.FFmpegError as e:   # (not only InvalidDataError: AAC and AC-3 have codes of their own)
            error = e
            continue
        for f in frames:
            if not f.samples or not f.sample_rate:
                continue
            any_frames = True
            t = follows if f.pts is None or f.time_base is None else float(f.pts * f.time_base)
            if t is None:
                continue        # (just after a seek, well before In)
            follows = t + f.samples / f.sample_rate
            past = past + 1 if t >= end else 0
            yield t, f
        if past >= PAST:
            return
    if error is not None and not any_frames:
        raise error


def _settled(frames):
    """The (time, frame) pairs with stray times put right: a jump is only a gap when no frame after it is back where
    the sound was going. In an MPEG-PS two packets can carry the time of the second one, and after a change of the
    sample rate the times of a TS go on at the old rate until the next one that the file holds."""
    ahead, frames = deque(), iter(frames)
    follows = None
    while True:
        ahead.extend(itertools.islice(frames, LOOK_AHEAD + 1 - len(ahead)))
        if not ahead:
            return
        # how far each frame is from where it would be without a gap, counted from this one
        off, at = [], ahead[0][0] if follows is None else follows
        for t, f in ahead:
            off.append(t - at)
            at += f.samples / f.sample_rate
        t, f = ahead.popleft()
        if follows is None:
            if len(off) > 1 and all(abs(o) > JITTER for o in off[1:]):
                t += off[1]                 # (the very first one is the stray)
        elif any(abs(o) <= JITTER for o in off):
            t = follows
        follows = t + f.samples / f.sample_rate
        yield t, f


def _pcm16(x: np.ndarray) -> np.ndarray:
    """(channels, n) samples of any type as 16-bit ones, (n, channels)."""
    if x.dtype.kind == "f":
        x = np.clip(np.rint(np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0) * 32768.0), -32768, 32767)
    elif x.dtype == np.uint8:
        x = (x.astype(np.int16) - 128) << 8
    elif x.dtype != np.int16:
        x = x >> (x.dtype.itemsize * 8 - 16)
    return np.ascontiguousarray(x.T.astype("<i2"))


class _Even:
    """The frames of a track as 16-bit samples of one rate and channel layout: that of its first frame. (A broadcast
    can change both between two programmes.)"""

    def __init__(self, first):
        self.rate, self.layout = first.sample_rate, first.layout.name
        self.channels = _samples(first).shape[0]
        self._of = self._resampler = None

    def take(self, frame) -> tuple[np.ndarray, np.ndarray]:
        """(what was still to come of the frames before, this frame's samples)"""
        rest = np.zeros((0, self.channels), "<i2")
        x = _samples(frame)
        same = frame.sample_rate == self.rate and x.shape[0] == self.channels
        of = None if same else (frame.format.name, frame.layout.name, frame.sample_rate)
        if of != self._of:
            rest = self.rest()
            self._of = of
            if not same:
                self._resampler = av.AudioResampler(format="s16", layout=self.layout, rate=self.rate)
        if same:
            return rest, _pcm16(x)
        frame.pts = None        # (the place is worked out from the samples, see write_sound)
        return rest, self._joined(self._resampler.resample(frame))

    def rest(self) -> np.ndarray:
        """What the converter holds back until it knows that nothing follows."""
        r, self._resampler, self._of = self._resampler, None, None
        return self._joined(r.resample(None) if r is not None else [])

    def _joined(self, frames) -> np.ndarray:
        parts = [f.to_ndarray().reshape(-1, self.channels) for f in frames if f is not None and f.samples]
        return np.concatenate(parts).astype("<i2") if parts else np.zeros((0, self.channels), "<i2")


# ------------------------------------------------------------------ writing
class _Wav:
    """A WAV file of exactly n samples (per channel), filled from the start; what is left out is silence."""

    def __init__(self, f, rate: int, channels: int, n: int):
        size = n * channels * 2
        if size > MAX_BYTES:
            raise ValueError("this clip is too long for a WAV file, which can hold 4 GB of sound.")
        self.f, self.n, self.at, self.channels = f, n, 0, channels
        f.write(struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + size, b"WAVE", b"fmt ", 16, 1, channels, rate,
                            rate * channels * 2, channels * 2, 16, b"data", size))

    def silence(self, to: int):
        block = 1 << 16
        while self.at < min(to, self.n):
            k = min(block, min(to, self.n) - self.at)
            self.f.write(bytes(k * self.channels * 2))
            self.at += k

    def put(self, at: int, x: np.ndarray) -> bool:
        """Samples x from sample `at` on; the part before the file, or over what is there already, is left out.
        Whether any of it went in."""
        self.silence(at)
        x = x[max(self.at - at, 0):][:self.n - self.at]
        if not len(x):
            return False
        self.f.write(x.tobytes())
        self.at += len(x)
        return True


def sound_length(e: ClipEntry) -> Fraction:
    """How long a clip's sound is, in seconds: a clip made for a video model lasts its frames, exactly."""
    if e.out_frames and e.out_fps:
        return e.out_frames / Fraction(e.out_fps)
    return Fraction(e.end) - Fraction(e.start)


def write_sound(info: VideoInfo, start: float, length: Fraction, path: str, progress=None, cancelled=None) -> bool:
    """Write `length` seconds of the first audio track to `path` (a WAV file whatever its name), from the sound heard
    with the picture at `start`. False when the video has no sound at all there: the file is silent.
    progress(fraction) is called now and then; cancelled() returning True stops with Cancelled."""
    # (times that +genpts makes up for the picture are late by this much; the sound's are real)
    t0 = picture_start(info, start) - made_up_lag(info)
    end = t0 + float(length)
    c, stream, packets, from_start = _packets_from(info.path, t0)
    with c, open(path, "wb") as f:
        cc = stream.codec_context
        if cc is None:
            raise ValueError("its format can't be decoded.")
        # The sound before In only warms the decoder up. (So the first frame with sound of the clip is placed by its
        # own time, and says what the file is like.)
        frames = itertools.dropwhile(lambda tf: tf[0] + tf[1].samples / tf[1].sample_rate <= t0,
                                     _settled(_frames(stream, packets, from_start, end, cancelled)))
        head = next(frames, None)
        if head is None:
            even, rate, channels = None, cc.sample_rate or info.audio_rate or 48000, cc.channels or 2
        else:
            even = _Even(head[1])
            rate, channels = even.rate, even.channels
            frames = itertools.chain([head], frames)
        out = _Wav(f, rate, channels, round(length * rate))
        any_sound = False
        follows = None                     # where the sound so far ends, in samples from In
        for t, frame in frames:
            rest, x = even.take(frame)
            if len(rest):
                any_sound = out.put(follows, rest) or any_sound
                follows += len(rest)
            at = round((t - t0) * rate)
            if follows is None or abs(at - follows) > JITTER * rate:
                follows = at
            any_sound = out.put(follows, x) or any_sound
            follows += len(x)
            if progress is not None and out.n:
                progress(out.at / out.n)
            if out.at >= out.n:
                break
        rest = even.rest() if even is not None else ()
        if len(rest):
            any_sound = out.put(follows, rest) or any_sound
        out.silence(out.n)
    return any_sound


# ------------------------------------------------------------------ in the background
class SoundJob(QObject):
    """write_sound() in a thread, with the interface of export.ExportJob."""
    progress = Signal(float)
    finished = Signal(bool, str)
    _progress_q = Signal(float)            # worker thread -> this object's thread
    _ended_q = Signal(bool)
    cmd_text = ""                          # (there is no command to show)

    def __init__(self, info: VideoInfo, start: float, length: Fraction, path: str, parent=None):
        super().__init__(parent)
        self._args = info, start, length, path
        self.cancelled = self.done = False
        self.silent = False                # the video has no sound there
        self.reason = ""                   # why it failed
        self._result: bool | None = None
        self._last = -1.0
        self._thread: threading.Thread | None = None
        self._progress_q.connect(self._on_progress, Qt.QueuedConnection)
        self._ended_q.connect(self._end, Qt.QueuedConnection)

    def start(self):
        self._thread = threading.Thread(target=self._run, name="save-sound", daemon=True)
        self._thread.start()

    def cancel(self):
        self.cancelled = True

    def wait(self, msecs: int = 30000) -> bool:
        """Block until the worker has stopped; `finished` is emitted before this returns."""
        if self._thread is not None:
            self._thread.join(msecs / 1000)
            if self._thread.is_alive():
                return False
        if self._result is not None:
            self._end(self._result)
        return True

    def _run(self):                        # (worker thread)
        ok = False
        try:
            self.silent = not write_sound(*self._args, self._report, lambda: self.cancelled)
            ok = True
        except Cancelled:
            pass
        except Exception as e:  # noqa: BLE001 - reported in the message box at the end
            self.reason = f"The sound could not be saved: {str(e) or type(e).__name__}"
        self._result = ok
        self._ended_q.emit(ok)

    def _report(self, f: float):
        if f - self._last >= 0.01:
            self._last = f
            self._progress_q.emit(f)

    def _on_progress(self, f: float):
        if not self.done:
            self.progress.emit(f)

    def _end(self, ok: bool):
        if self.done:
            return
        self.done = True
        self.finished.emit(ok, "")


def wav_name(info: VideoInfo, e: ClipEntry) -> str:
    """The file name for a clip's sound: the clip's own default name, without what only tells about its picture."""
    return os.path.splitext(os.path.basename(default_output_path(info, e.start, e.end, "nvenc")))[0] + ".wav"


def is_long(e: ClipEntry) -> bool:
    """Longer than what MiniMax H3 training uses. (By less than a tenth of a millisecond doesn't count: marks are
    not on whole samples.)"""
    return sound_length(e) > H3_SECONDS + Fraction(1, 10000)


@dataclass(eq=False)
class SoundItem:
    """One clip's sound to write (the entry is a copy, or made for the selection)."""
    info: VideoInfo
    entry: ClipEntry


class SoundRun(FilesRun):
    """Writes the clips' sound into out_dir."""

    def __init__(self, items: list[SoundItem], out_dir: str, parent=None):
        super().__init__(items, out_dir, parent)
        self._partial = self._final = ""
        self.long = 0                      # files longer than H3_SECONDS
        self.silent = 0                    # files of a stretch without sound

    def _begin(self, it: SoundItem):
        self._final, taken = os.path.join(self.out_dir, wav_name(it.info, it.entry)), set()
        while True:
            name = unique_path(self._final, taken)
            try:
                self._partial = make_partial(name)
                break
            except FileExistsError:        # (another window is writing that one, or was cut off doing so)
                taken.add(name)
        return os.path.basename(name), SoundJob(it.info, it.entry.start, sound_length(it.entry), self._partial, self)

    def _complete(self, it: SoundItem, job):
        name = name_new(self._partial, self._final)
        self._partial = ""
        self.long += is_long(it.entry)
        self.silent += job.silent
        return os.path.basename(name)

    def _clean(self):
        if self._partial:
            discard(self._partial)
            self._partial = ""
