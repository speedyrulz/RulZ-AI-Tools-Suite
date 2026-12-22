"""Playing a video: Qt Multimedia behind a small class, so that the viewer (and its tests) never touch Qt Multimedia.

The sound and the pictures come from QMediaPlayer with FFmpeg, decoding on the processor only (never the graphics
card). The pictures come through a QVideoSink, and are turned into a QImage here: Qt's own ``toImage()`` gives nothing
for 10-bit video (what phones record) when there is no graphics card to help, and a 4K picture would be black. The
planes are read from the frame, shrunk to the size they are shown at, and converted with the frame's own colour space
and range.

A frame is never queued. The sink hands each new frame over (on the window's thread: a callback made on the decoder's
own thread would deadlock Python with Qt), and a thread of its own converts the newest one it has; frames that arrive
while it is busy are dropped, so a slow window never makes a backlog of 4K pictures.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QImage

# The weights of red and blue in the brightness of each colour space (ITU-R BT.601, BT.709 and BT.2020).
SPACES = {"bt601": (0.299, 0.114), "bt709": (0.2126, 0.0722), "bt2020": (0.2627, 0.0593)}


class PlayerUnavailable(Exception):
    """Qt Multimedia can't be used here. The text says why (it is shown to the user)."""


_mm = None            # the QtMultimedia module once it is imported, False when it can't be
_mm_problem = ""


def multimedia():
    """Qt Multimedia, imported when the first video is played (the app starts faster without it), or None when this
    install has none. Software decoding is chosen before it is first used."""
    global _mm, _mm_problem
    if _mm is None:
        os.environ["QT_FFMPEG_DECODING_HW_DEVICE_TYPES"] = ","  # none: the graphics card is never used for video
        os.environ.setdefault("QT_MEDIA_BACKEND", "ffmpeg")
        try:
            from PySide6 import QtMultimedia

            _mm = QtMultimedia
        except ImportError as e:
            _mm, _mm_problem = False, str(e)
    return _mm or None


# ---- frames to pictures (no Qt Multimedia: the tests feed it arrays) ----------------------------------------------
@dataclass(frozen=True)
class Layout:
    """How the planes of a pixel format are stored."""
    planes: int            # 3: Y, U, V apart; 2: Y, then U and V interleaved
    chroma_rows: int       # the colour planes have height / this many rows (2: 4:2:0, 1: 4:2:2)
    shift: int             # bits to drop to get 8 bits: 0, 2 (10 bits in the low bits), 8 (16-bit words)
    swap: bool = False     # V comes before U


LAYOUTS = {
    "Format_YUV420P": Layout(3, 2, 0), "Format_YV12": Layout(3, 2, 0, True),
    "Format_YUV422P": Layout(3, 1, 0),
    "Format_NV12": Layout(2, 2, 0), "Format_NV21": Layout(2, 2, 0, True),
    "Format_YUV420P10": Layout(3, 2, 2),
    "Format_P010": Layout(2, 2, 8), "Format_P016": Layout(2, 2, 8),
}


def yuv_matrix(space: str, full_range: bool) -> np.ndarray:
    """The 3 x 4 matrix that turns (Y, U, V) bytes into (R, G, B)."""
    kr, kb = SPACES[space]
    kg = 1 - kr - kb
    ky, kc, y0 = (1.0, 1.0, 0.0) if full_range else (255 / 219, 255 / 224, 16.0)
    # B and R follow the colour differences; G is what is left of the brightness
    rv, bu = 2 * (1 - kr) * kc, 2 * (1 - kb) * kc
    gu, gv = 2 * kb * (1 - kb) / kg * kc, 2 * kr * (1 - kr) / kg * kc
    return np.array([[ky, 0, rv, -ky * y0 - 128 * rv],
                     [ky, -gu, -gv, -ky * y0 + 128 * (gu + gv)],
                     [ky, bu, 0, -ky * y0 - 128 * bu]], np.float32)


def colour_space(name: str, height: int) -> str:
    """"bt601" / "bt709" / "bt2020" from Qt's name of the colour space; a video that doesn't say is taken as HD from
    720 lines up (as players do)."""
    name = name.lower()
    if "2020" in name:
        return "bt2020"
    if "709" in name:
        return "bt709"
    if "601" in name:
        return "bt601"
    return "bt709" if height >= 720 else "bt601"


def _shrink(plane: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    h, w = plane.shape[:2]
    if (w, h) == size:
        return np.ascontiguousarray(plane)
    return cv2.resize(plane, size, interpolation=cv2.INTER_AREA if size[0] <= w and size[1] <= h
                      else cv2.INTER_LINEAR)


def convert(layout: Layout, planes: list[np.ndarray], width: int, height: int, *, space: str = "bt709",
            full_range: bool = False, rotation: int = 0, mirrored: bool = False,
            fit: tuple[int, int] | None = None) -> np.ndarray:
    """RGB picture (rows, columns, 3, bytes) of a frame.

    ``planes`` are the rows of each plane as stored, with the padding of a row still in (the width a plane has in
    memory is more than the picture's), as 8-bit or, for ``shift`` > 0, 16-bit values. ``fit``: the largest size
    wanted, after the rotation; the picture is only ever made smaller. The planes are shrunk before they are
    converted, so a 4K picture costs little more than the small one shown."""
    turned = rotation % 180 == 90
    shown_w, shown_h = (height, width) if turned else (width, height)
    scale = 1.0
    if fit is not None:
        scale = min(1.0, fit[0] / shown_w, fit[1] / shown_h)
    out = (max(1, round(width * scale)), max(1, round(height * scale)))
    cw, ch = (width + 1) // 2, (height + layout.chroma_rows - 1) // layout.chroma_rows
    wide = layout.shift > 0
    y = _plane(planes[0], width, height, wide)
    if layout.planes == 3:
        u, v = _plane(planes[1], cw, ch, wide), _plane(planes[2], cw, ch, wide)
    else:
        uv = _plane(planes[1], cw * 2, ch, wide).reshape(ch, cw, 2)
        u, v = uv[:, :, 0], uv[:, :, 1]
    if layout.swap:
        u, v = v, u
    # shrunk first and brought to 8 bits after: the 16-bit planes of a 4K picture are big
    yuv = cv2.merge([_shift(_shrink(p, out), layout.shift) for p in (y, u, v)])
    rgb = cv2.transform(yuv, yuv_matrix(space, full_range))
    if mirrored:
        rgb = cv2.flip(rgb, 1)  # before the turn, as the frame says
    turn = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rotation % 360)
    if turn is not None:
        rgb = cv2.rotate(rgb, turn)
    return np.ascontiguousarray(rgb)


def _plane(rows: np.ndarray, width: int, height: int, wide: bool) -> np.ndarray:
    """The picture part of a plane: the padding of each row cut off, 16-bit words read as numbers when ``wide``."""
    if wide:
        rows = np.ascontiguousarray(rows).view("<u2")
    return rows[:height, :width]


def _shift(a: np.ndarray, shift: int) -> np.ndarray:
    if not shift:
        return a
    return (a >> shift).astype(np.uint8)


def to_qimage(rgb: np.ndarray) -> QImage:
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()  # QImage only borrows the array until copy()


def frame_image(frame, fit: tuple[int, int] | None = None) -> QImage | None:
    """A QImage of a QVideoFrame, no bigger than ``fit`` (pixels), or None when it can't be read. The planes are
    mapped and read here; Qt's own conversion is used for the formats this does not know."""
    layout = LAYOUTS.get(frame.pixelFormat().name)
    if layout is not None and frame.map(multimedia().QVideoFrame.MapMode.ReadOnly):
        try:
            fmt = frame.surfaceFormat()
            w, h = frame.width(), frame.height()
            rows = [h] + [(h + layout.chroma_rows - 1) // layout.chroma_rows] * (layout.planes - 1)
            planes = []
            for i, n in enumerate(rows):
                stride = frame.bytesPerLine(i)
                planes.append(np.frombuffer(frame.bits(i), np.uint8, stride * n).reshape(n, stride))
            full = fmt.colorRange().name.endswith("Full")
            rotation = int(frame.rotation().value) or int(fmt.rotation().value)
            mirrored = bool(frame.mirrored() or fmt.isMirrored())
            rgb = convert(layout, planes, w, h, space=colour_space(fmt.colorSpace().name, h), full_range=full,
                          rotation=rotation, mirrored=mirrored, fit=fit)
            planes = None  # nothing may point into the frame's memory once it is unmapped
        except (ValueError, TypeError, AttributeError, cv2.error):
            rgb = None
        finally:
            frame.unmap()  # also after an error: a mapped frame holds its buffer
        if rgb is not None:
            return to_qimage(rgb)
    img = frame.toImage()  # applies the rotation itself
    if img.isNull():
        return None
    if fit is not None and (img.width() > fit[0] or img.height() > fit[1]):
        img = img.scaled(fit[0], fit[1], Qt.KeepAspectRatio, Qt.SmoothTransformation)
    return img


# ---- the player -----------------------------------------------------------------------------------------------
class _Converter(threading.Thread):
    """Turns the newest frame it was given into a picture, on a thread of its own. Anything newer replaces a frame
    that has not been taken yet: a frame is dropped, never queued."""

    def __init__(self, owner: "Player", sid: int):
        super().__init__(name="video-frames", daemon=True)
        self.owner, self.sid = owner, sid
        self.cond = threading.Condition()
        self.latest = None
        self.last = None          # the frame on screen: converted again when the size on screen changes
        self.fit: tuple[int, int] | None = None
        self.stopped = False
        self.dropped = 0

    def offer(self, frame) -> None:
        with self.cond:
            if self.latest is not None:
                self.dropped += 1
            self.latest = self.last = frame
            self.cond.notify()

    def resize(self, fit: tuple[int, int]) -> None:
        with self.cond:
            self.fit = fit
            if self.latest is None and self.last is not None:
                self.latest = self.last
            self.cond.notify()

    def stop(self) -> None:
        with self.cond:
            self.stopped = True
            self.latest = self.last = None
            self.cond.notify()

    def run(self) -> None:
        while True:
            with self.cond:
                while self.latest is None and not self.stopped:
                    self.cond.wait()
                if self.stopped:
                    return
                frame, fit = self.latest, self.fit
                self.latest = None
            began = time.perf_counter()
            try:
                img = frame_image(frame, fit)
                ms = max(0, int(frame.startTime() // 1000))
            except Exception:  # noqa: BLE001 - a frame that can't be read is a frame lost, not a dead thread
                img = None
            frame = None  # let go of the decoder's buffer
            if img is not None and not self.stopped:
                self.owner._converted(self.sid, img, ms, time.perf_counter() - began)


class _Session:
    """What one video needs: its player, picture sink and sound output, made new for each video and thrown away
    after it, so nothing of one video can reach the next."""

    def __init__(self, sid: int):
        self.sid = sid
        self.media = self.sink = self.audio = None
        self.converter: _Converter | None = None
        self.ended = False
        self.seek_to: int | None = None   # a position to go to once the video is loaded


class Player(QObject):
    """One video at a time. Every signal starts with the number ``load`` was given, so that a late one of an earlier
    video can be told from the current one.

    ``frame(load, QImage, ms)``: a picture to show and the time of the frame in the video.
    ``position_changed`` / ``duration_changed`` (ms), ``state_changed`` ("playing", "paused" or "ended" at the
    last frame) and ``failed(load, why)`` as they happen."""

    frame = Signal(int, object, int)
    position_changed = Signal(int, int)
    duration_changed = Signal(int, int)
    state_changed = Signal(int, str)
    failed = Signal(int, str)
    _ready = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        if multimedia() is None:
            raise PlayerUnavailable("This copy of RulZ was built without video playback"
                                    + (f" ({_mm_problem})" if _mm_problem else "") + ".")
        self._sid = 0                    # which session is current
        self._load = 0                   # what the viewer called it
        self._s: _Session | None = None
        self._muted, self._volume = False, 1.0
        self._fit: tuple[int, int] | None = None
        self._lock = threading.Lock()
        self._out: tuple[int, QImage, int] | None = None   # the newest picture, waiting for the window's thread
        self._waiting = False            # a wake-up for the window's thread is on its way
        self._ready.connect(self._deliver)
        self.frames_in = self.frames_out = 0
        self.convert_seconds = 0.0
        self._gone: list = []            # objects of earlier videos, deleted when the event loop is next free

    # ---- loading and letting go ------------------------------------------------------------------
    def load(self, path: str, load: int, start_ms: int = 0) -> None:
        """Open a video, paused at ``start_ms``, showing the frame there. Anything playing is let go of first."""
        self.release()
        mm = multimedia()
        self._load = load
        self._sid += 1
        s = self._s = _Session(self._sid)
        sid = s.sid
        s.media, s.sink, s.audio = mm.QMediaPlayer(), mm.QVideoSink(), mm.QAudioOutput()
        s.audio.setMuted(self._muted)
        s.audio.setVolume(self._volume)
        s.media.setAudioOutput(s.audio)
        s.media.setVideoSink(s.sink)
        s.converter = _Converter(self, sid)
        s.converter.fit = self._fit
        s.converter.start()
        s.seek_to = start_ms if start_ms > 0 else None
        s.sink.videoFrameChanged.connect(lambda fr, sid=sid: self._on_frame(sid, fr))
        s.media.positionChanged.connect(lambda ms, sid=sid: self._on_position(sid, ms))
        s.media.durationChanged.connect(lambda ms, sid=sid: self._on_duration(sid, ms))
        s.media.playbackStateChanged.connect(lambda st, sid=sid: self._on_state(sid, st))
        s.media.mediaStatusChanged.connect(lambda st, sid=sid: self._on_status(sid, st))
        s.media.errorOccurred.connect(lambda err, msg, sid=sid: self._on_error(sid, err, msg))
        s.media.setSource(QUrl.fromLocalFile(os.path.abspath(path)))
        s.media.pause()  # shows the first frame without playing

    def release(self) -> None:
        """Stop and let go of the file at once (Windows will not move or rename a file that is still open)."""
        s, self._s = self._s, None
        self._sid += 1
        with self._lock:
            self._out = None
        if s is None:
            return
        if s.converter is not None:
            s.converter.stop()
        try:
            s.media.stop()
            s.media.setSource(QUrl())  # the file is closed here
            s.media.setVideoSink(None)
            s.media.setAudioOutput(None)
        except RuntimeError:  # already deleted
            pass
        for obj in (s.media, s.sink, s.audio):
            if obj is not None:
                obj.deleteLater()

    def close(self) -> None:
        self.release()

    # ---- what the viewer asks -------------------------------------------------------------------
    def play(self) -> None:
        s = self._s
        if s is not None:
            s.ended = False
            s.media.play()  # at the end of the video this starts over

    def pause(self) -> None:
        if self._s is not None:
            self._s.media.pause()

    def toggle(self) -> None:
        if self.playing():
            self.pause()
        else:
            self.play()

    def seek(self, ms: int) -> None:
        """Go to a time and show the frame there. A video that was playing goes on playing."""
        s = self._s
        if s is None:
            return
        mm = multimedia()
        top = max(0, s.media.duration() - 1)
        ms = max(0, min(int(ms), top)) if top else max(0, int(ms))
        if s.media.playbackState() == mm.QMediaPlayer.PlaybackState.StoppedState:
            s.ended = False
            s.media.pause()  # a stopped player shows no frame after a jump
        status = mm.QMediaPlayer.MediaStatus
        # Still loading: this is where to go once it is loaded (Qt ignores a position it is given before that).
        if s.seek_to is not None or s.media.mediaStatus() in (status.NoMedia, status.LoadingMedia):
            s.seek_to = ms
        s.media.setPosition(ms)

    def position(self) -> int:
        return self._s.media.position() if self._s is not None else 0

    def duration(self) -> int:
        return max(0, self._s.media.duration()) if self._s is not None else 0

    def playing(self) -> bool:
        s = self._s
        return s is not None and s.media.playbackState() == multimedia().QMediaPlayer.PlaybackState.PlayingState

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        if self._s is not None:
            self._s.audio.setMuted(self._muted)

    def muted(self) -> bool:
        return self._muted

    def set_volume(self, volume: float) -> None:
        """0 to 1, as the loudness heard (the sound output wants it as a power)."""
        self._volume = max(0.0, min(1.0, float(volume))) ** 2
        if self._s is not None:
            self._s.audio.setVolume(self._volume)

    def volume(self) -> float:
        return self._volume ** 0.5

    def set_target_size(self, width: int, height: int) -> None:
        """The size the pictures are shown at, in pixels: frames are made no bigger than this."""
        fit = (max(16, int(width)), max(16, int(height)))
        if fit == self._fit:
            return
        self._fit = fit
        s = self._s
        if s is not None and s.converter is not None:
            s.converter.resize(fit)

    # ---- from Qt Multimedia (the window's thread) -----------------------------------------------------
    def _current(self, sid: int) -> _Session | None:
        s = self._s
        return s if s is not None and s.sid == sid else None

    def _on_frame(self, sid: int, frame) -> None:
        s = self._current(sid)
        if s is None or not frame.isValid():  # an invalid frame is the end of the stream: the last picture stays
            return
        self.frames_in += 1
        s.converter.offer(frame)

    def _on_position(self, sid: int, ms: int) -> None:
        if self._current(sid) is not None:
            self.position_changed.emit(self._load, ms)

    def _on_duration(self, sid: int, ms: int) -> None:
        if self._current(sid) is not None:
            self.duration_changed.emit(self._load, ms)

    def _on_state(self, sid: int, state) -> None:
        if self._current(sid) is None:
            return
        name = state.name
        self.state_changed.emit(self._load, "playing" if name == "PlayingState" else "paused")

    def _on_status(self, sid: int, status) -> None:
        s = self._current(sid)
        if s is None:
            return
        name = status.name
        if name == "EndOfMedia":
            s.ended = True
            self.position_changed.emit(self._load, self.duration())
            self.state_changed.emit(self._load, "ended")
        elif name in ("LoadedMedia", "BufferedMedia") and s.seek_to is not None:
            at, s.seek_to = s.seek_to, None
            s.media.setPosition(at)
        elif name == "InvalidMedia":
            pass  # errorOccurred says why

    def _on_error(self, sid: int, err, message: str) -> None:
        if self._current(sid) is not None:
            self.failed.emit(self._load, message or err.name)

    # ---- from the converter's thread -------------------------------------------------------------
    def _converted(self, sid: int, img: QImage, ms: int, seconds: float) -> None:
        with self._lock:
            if sid != self._sid:
                return
            self._out = (sid, img, ms)
            self.convert_seconds += seconds
            wake, self._waiting = not self._waiting, True
        if wake:
            self._ready.emit()  # queued to the window's thread

    @Slot()
    def _deliver(self) -> None:
        with self._lock:
            out, self._out = self._out, None
            self._waiting = False
        if out is None or out[0] != self._sid:
            return
        self.frames_out += 1
        self.frame.emit(self._load, out[1], out[2])


def create_player(parent=None) -> Player:
    """The viewer's factory (tests give it another): raises PlayerUnavailable when videos can't be played here."""
    return Player(parent)


# ---- a check of the built app ----------------------------------------------------------------------------------------
SELF_TEST_RESULT = "video-self-test.txt"


def self_test(folder: str, limit: float = 30.0) -> int:
    """``--self-test-video <folder>``: write a tiny clip into the folder, read a frame of it back with OpenCV, play it
    (muted) with the real player until a picture arrives, and remove the clip. 0 only when all of that worked. No
    window and no library are opened. The answer is written to ``video-self-test.txt`` in the folder as well (the
    windowed app has no console)."""
    import sys
    import tempfile

    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    folder = os.path.abspath(folder)
    clip = ""
    steps: list[str] = []

    def say(text: str) -> None:
        steps.append(text)
        if sys.stdout is not None:
            try:
                print(text, flush=True)
            except (OSError, ValueError):
                pass

    def finish(code: int) -> int:
        try:
            with open(os.path.join(folder, SELF_TEST_RESULT), "w", encoding="utf-8") as f:
                f.write(("passed" if code == 0 else "failed") + "\n" + "\n".join(steps) + "\n")
        except OSError:
            pass
        return code

    if not os.path.isdir(folder):
        say("refused: not a folder")
        return 2
    try:
        from .. import video

        # A new file under a name of its own: nothing that is in the folder is ever written over or removed.
        fd, clip = tempfile.mkstemp(".mp4", "rulz-selftest-", folder)
        os.close(fd)
        writer = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (160, 120))
        if not writer.isOpened():
            say("failed: OpenCV could not write a clip")
            return finish(1)
        for i in range(48):
            img = np.zeros((120, 160, 3), np.uint8)
            img[:, :] = (40 + i * 3, 160, 220 - i * 3)
            cv2.rectangle(img, (20 + i, 30), (60 + i, 90), (255, 255, 255), -1)
            writer.write(img)
        writer.release()
        say("clip written")
        pil = video.frame_at(clip, 500, 160)
        if pil is None or pil.size[0] < 16:
            say("failed: no frame could be read back with OpenCV")
            return finish(1)
        say("frame read with OpenCV")

        app = QApplication.instance() or QApplication([sys.argv[0]])
        p = Player()
        got: dict = {}
        loop = QEventLoop()

        def frame(load, img, ms):
            if img is not None and not img.isNull() and img.width() > 0:
                got["image"] = img
                loop.quit()

        p.frame.connect(frame)
        p.failed.connect(lambda load, why: (got.setdefault("error", why), loop.quit()))
        p.set_muted(True)  # a computer without a sound device must pass too
        p.set_target_size(160, 120)
        p.load(clip, 1, 0)
        p.play()
        QTimer.singleShot(int(limit * 1000), loop.quit)
        loop.exec()
        p.release()
        p.close()
        app.processEvents(QEventLoop.AllEvents, 50)
        if "image" not in got:
            say("failed: no picture arrived from the player" + (f" ({got['error']})" if "error" in got else ""))
            return finish(1)
        say(f"played: a {got['image'].width()}x{got['image'].height()} picture arrived")
        return finish(0)
    except PlayerUnavailable as e:
        say(f"failed: Qt Multimedia is not usable ({e})")
        return finish(1)
    except Exception as e:  # noqa: BLE001 - the exit code is the answer
        say(f"failed: {type(e).__name__}: {e}")
        return finish(1)
    finally:
        if clip:
            try:
                os.remove(clip)
            except OSError:
                pass
