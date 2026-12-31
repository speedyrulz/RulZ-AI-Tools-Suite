"""RulZ Simple Video Clip Extractor: frame/keyframe-accurate trimming with lossless or NVENC export."""
from __future__ import annotations

import functools
import math
import os
import shutil
from bisect import bisect_left, bisect_right
import sys
import threading
import time
import traceback
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import NamedTuple

import av
import numpy as np
try:
    import cv2
except ImportError:  # OpenCV is optional (an old source-install .venv): numpy does the colour tables then
    cv2 = None
from PySide6.QtCore import QBuffer, QSize, Qt, QTimer, QThread, Signal, QRect, QEvent, QUrl, QElapsedTimer, QIODevice, QRectF, QSaveFile
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
from PySide6.QtGui import QImage, QKeySequence, QAction, QActionGroup, QShortcut, QTransform
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QFileDialog, QMessageBox, QDialog, QDialogButtonBox,
    QComboBox, QSpinBox, QDoubleSpinBox, QRadioButton, QLineEdit,
    QProgressBar, QStyle, QFrame, QSlider, QBoxLayout,
)

from .probe import VideoInfo, needs_clock_check, avi_reordered, probe_streams, scan_keyframes, have_ffmpeg
from .decoder import Decoder, rgb_reformat_args
from .timeline import Timeline
from .cropview import VideoView, carry_box, even, explains
from .export import (FPS_PRESETS, ExportSettings, ExportJob, exact_lossless_ok, parse_fps,
                     make_export_job, default_output_path, unique_path, keeps_rotation_flag,
                     lossless_can_rotate, lossless_end_ok, lossless_start_ok, has_extra_frame, can_hide_frame,
                     bad_name_chars, lacks_pts, made_up_lag)
from . import joins, theme
from .cliplist import (BatchExport, ClipEntry, ClipList, ClipListPanel, clean_store, next_settings,
                       _file_stamp, _remove as remove_partial, shared_repair, video_key,
                       DONE, FAILED, NO_REPAIR, PENDING, QUEUED, RUNNING)
from .dataset import DatasetItem, DatasetRun, caption, usable_prefix
from .datasetdialog import DatasetDialog, NoteDialog
from .filesrun import FilesRun
from .fill import SKIPS, FillDialog, Planner
from .framegrid import MODELS, FrameModel, frames_that_fit, model, rate_text, same_rate, seconds, snap, snap_down, valid
from .frames import (FramesItem, FramesRun, estimate_bytes, fmt_bytes, frame_count, unique_dir)
from .keyframes import clean_keyframes, load_keyframes, save_keyframes
from .colormatch import ColorMatchDialog, apply_tables, clean_temp, write_cube_1d
from .scenes import (DEFAULT_SENSITIVITY, SENSITIVITY, SENSITIVITY_LABELS, SceneScanThread, SceneScores,
                     clean_scores, load_scores, scenes_between)
from .skip import BLACK, SILENCE, Stretches, black_stretches, silent_stretches
from .sound import H3_SECONDS, SoundItem, SoundRun
from .waveform import (DEFAULT_SPAN, EMPTY, FAILED as WAVE_FAILED, IDLE, NO_SOUND, READY, Envelope,
                       WaveformReadThread, WaveformStrip, clean_envelopes, load_envelope)
try:
    from .repair.export import RepairExport
    from .repair.pipeline import RepairSettings, RepairState, describe as describe_repair, orient
    REPAIR_UNAVAILABLE = ""
except ImportError as _e:  # OpenCV missing (a source install whose .venv predates it): the rest still works
    RepairExport = RepairSettings = RepairState = describe_repair = orient = None
    REPAIR_UNAVAILABLE = (f"Distortion repair needs OpenCV ({_e}). Install it with:\n"
                          f"    .venv\\Scripts\\python -m pip install -r requirements.txt")
from .defaults import (EncodeForm, background_mode, ASPECT_PRESETS, settings,
                       parse_aspect, load_export_defaults, load_ui_defaults,
                       PreferencesDialog, load_quick_defaults, prefer_lossless,
                       quick_lossless_when_possible, save_theme, ensure_theme_chosen,
                       MAX_MODEL_FRAMES, load_frame_model, save_frame_model, load_keep_setup, save_keep_setup,
                       load_loop, save_loop, load_dataset, save_dataset)
from .playlist import DIALOG_FILTER, Place, Playlist, path_key

# The keys that work a control once Tab has reached it, though they are shortcuts of the window
CONTROL_KEYS = (
    (QPushButton, {Qt.Key_Space}),
    (QRadioButton, {Qt.Key_Space, Qt.Key_Left, Qt.Key_Right}),
    (QSlider, {Qt.Key_Left, Qt.Key_Right, Qt.Key_Home, Qt.Key_End, Qt.Key_PageUp, Qt.Key_PageDown}),
    (QComboBox, {Qt.Key_Space, Qt.Key_Home, Qt.Key_End}),
)


def output_dir() -> str | None:
    """User-chosen default folder for clips and images, or None for 'next to the source'."""
    d = settings().value("output_dir", "", type=str)
    return d if d and os.path.isdir(d) else None


def same_file(a: str, b: str) -> bool:
    """True when the two paths name one file. Windows paths ignore letter case, and links or
    short (8.3) names can differ in spelling, so plain string comparison is not enough."""
    try:
        if os.path.exists(a) and os.path.exists(b):
            return os.path.samefile(a, b)
    except OSError:
        pass
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def save_png(img: QImage, path: str) -> bool:
    """Write a PNG. False when it isn't complete (a full disk), and then no file is left: QImage.save()
    by itself can miss an error at the very end. Nothing appears in the folder before the picture is encoded."""
    data = QBuffer()
    if not data.open(QIODevice.OpenModeFlag.WriteOnly) or not img.save(data, "PNG"):
        return False
    f = QSaveFile(path)
    if not f.open(QIODevice.OpenModeFlag.WriteOnly):
        return False
    if f.write(data.data()) != data.size():
        f.cancelWriting()
        return False
    return f.commit()


def reads_video(slot):
    """For the window's slots that decode: a video that can't be read any more (drive unplugged, network share
    gone) is reported in the status bar. In a slot the error would only end up in a console nobody sees."""
    n = slot.__code__.co_argcount - 1

    @functools.wraps(slot)
    def run(self, *args):
        try:
            return slot(self, *args[:n])   # (Qt also hands over a button's "checked" when a slot takes any arguments)
        except (OSError, av.error.FFmpegError) as e:
            self._read_failed(e)
    return run


# Extensions kept as typed in the export dialog; after anything else ("my clip", "clip v1.2") the default
# one is added, because ffmpeg picks the format by it.
OUTPUT_EXTS = frozenset(".mp4 .m4v .mov .qt .3gp .3g2 .f4v .mkv .mk3d .webm .avi .divx .ts .m2ts .mts .m2t .mpg "
                        ".mpeg .vob .m2v .flv .wmv .asf .mxf .ogv .ogg .nut .gif".split())


def partial_name(out: str) -> str:
    """The temp name an export is written under: 'clip.mp4' -> 'clip.partial.mp4' (the real
    extension stays, ffmpeg picks the format by it). A name that is only an extension ('.mp4':
    splitext sees no extension there) becomes '.partial.mp4' in the same folder."""
    stem, ext = os.path.splitext(out)
    base = os.path.basename(out)
    if not ext and base.startswith(".") and "." not in base[1:]:
        return os.path.join(os.path.dirname(out), f".partial{base}")
    return f"{stem}.partial{ext}"


def replace_file(src: str, dst: str, tries: int = 5, pause: float = 0.15) -> bool:
    """Move a finished export over the file it replaces. Windows refuses while a player (or a
    virus scanner) has the old file open, so it tries a few times. False if it still failed."""
    for i in range(tries):
        try:
            os.replace(src, dst)
            return True
        except OSError:
            if i + 1 < tries:
                time.sleep(pause)
    return False


def clean_stale_files():
    """Start-up clean-up: the clip lists, scene and keyframe scans and sound envelopes of videos gone for
    months. Runs in a background thread: checking whether a video on an unreachable network
    share still exists takes about 21 s per entry. Each one on its own, so one that fails does
    not stop the others; they only delete stale files. (The colour-match temp files are cleaned
    before the window opens instead: they are local, and a LUT taken into use again while a
    background clean-up looked at its old date could be deleted under an export.)"""
    for clean in (clean_store, clean_scores, clean_envelopes, clean_keyframes):
        try:
            clean()
        except Exception:  # noqa: BLE001
            pass


def lut_bgra(buf: np.ndarray, tables: np.ndarray) -> np.ndarray:
    """The colour tables ((3, 256): R, G, B) applied to a BGRA/BGRX image whose rows are `buf`
    (h, bytes per line; any padding goes through the tables too and is never shown).
    Returns a new contiguous array of the same shape."""
    h, stride = buf.shape
    px = buf.reshape(h, stride // 4, 4)
    t = np.asarray(tables, dtype=np.uint8)
    if cv2 is not None and px.size:
        lut = np.empty((256, 1, 4), np.uint8)
        lut[:, 0, 0], lut[:, 0, 1], lut[:, 0, 2] = t[2], t[1], t[0]
        lut[:, 0, 3] = np.arange(256, dtype=np.uint8)
        return cv2.LUT(px, lut).reshape(h, stride)
    out = np.empty_like(px)
    out[..., 0], out[..., 1], out[..., 2] = t[2][px[..., 0]], t[1][px[..., 1]], t[0][px[..., 2]]
    out[..., 3] = px[..., 3]
    return out.reshape(h, stride)


def custom_rate(text: str) -> str:
    """The frame rate typed for the "Custom" frame count, as ffmpeg takes it. ValueError when it can't be used
    (unlike an export's frame rate there is no "same as source", and a clip's length is counted from it)."""
    fps = parse_fps(text)
    if fps is None or not 1 <= Fraction(fps) <= 1000:
        raise ValueError(f"Bad frame rate: {text}")
    return fps


def fmt_time(t: float) -> str:
    t = max(round(t, 3), 0.0)  # (rounded first: 59.9996 would show as 00:00:60.000)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def length_text(t: float) -> str:
    """Seconds to the millisecond, halves up as the length box rounds them (81 frames at 16 fps: 5.063 s)."""
    return f"{t + 1e-9:.3f} s"


class _ProcThread(QThread):
    """A worker that runs an ffprobe/ffmpeg process; cancel() (another file was opened, or the app
    closes) kills it."""

    def __init__(self, token: int):
        super().__init__()
        self.token = token   # which question this answers; a newer one makes it stale
        self._proc = None
        self._cancelled = False

    def cancel(self):
        self._cancelled = True
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass

    def _started(self, proc):
        self._proc = proc
        if self._cancelled:
            self.cancel()


class ProbeThread(_ProcThread):
    """Reads the stream info (fast) and reports it, then scans the keyframes (reads the whole
    file: about a second per 400 MB; or takes what an earlier scan found) and reports those, so
    the video shows before the scan ends."""
    done = Signal(object, int)                # info, token
    failed = Signal(str, int)                 # message, token
    keyframes = Signal(object, object, int)   # sorted keyframe pts, pts -> dts, token
    keyframes_failed = Signal(str, int)       # message, token

    def __init__(self, path, token: int = 0):
        super().__init__(token)
        self.path = path

    def run(self):
        try:
            stamp = _file_stamp(self.path)
            info = probe_streams(self.path, self._started)
        except (RuntimeError, ValueError, OSError) as e:   # (what a file that is no usable video gives)
            if self._cancelled:
                return     # (its ffprobe was killed: that says nothing about the file)
            self.failed.emit(f"{os.path.basename(self.path) or self.path} can't be opened:\n\n{e}", self.token)
            return
        except Exception as e:  # noqa: BLE001 - a bug: with the details to report
            self.failed.emit(f"{e}\n{traceback.format_exc()}", self.token)
            return
        self.done.emit(info, self.token)
        if self._cancelled:
            return
        try:
            stored = load_keyframes(info)
            kfs, dts = stored or scan_keyframes(self.path, self._started, lambda: self._cancelled,
                                                needs_clock_check(info), avi_reordered(info))
            if stored is None and not self._cancelled:     # (a scan that was stopped is not whole)
                save_keyframes(info, kfs, dts, stamp)
        except Exception as e:  # noqa: BLE001
            if not self._cancelled:
                self.keyframes_failed.emit(str(e), self.token)
            return
        if not self._cancelled:
            self.keyframes.emit(kfs, dts, self.token)


class JoinThread(_ProcThread):
    """Runs one job of joins.py that reads a whole file off the UI thread: planning the copy of joined
    recordings, or checking the finished copy. job(on_start, cancelled) returns the answer; a cancelled
    thread (its ffprobe killed) reports nothing."""
    done = Signal(object, int)     # the answer, token
    failed = Signal(str, int)      # message, token

    def __init__(self, job, token: int):
        super().__init__(token)
        self.job = job
        self.result = None   # the answer, also when nobody wants it any more (a cancelled check may have
                             # renamed its file just before)

    def run(self):
        try:
            self.result = self.job(self._started, lambda: self._cancelled)
        except Exception as e:  # noqa: BLE001
            if not self._cancelled:
                self.failed.emit(str(e), self.token)
            return
        if not self._cancelled:
            self.done.emit(self.result, self.token)


class FixedCopy:
    """A fixed copy of joined recordings being made: ffmpeg first, then the check of what it wrote."""

    def __init__(self, src: str, plan, final: str, partial: str, serial: int):
        self.src, self.plan, self.final, self.partial, self.serial = src, plan, final, partial, serial
        self.job: ExportJob | None = None          # ffmpeg, until it has ended
        self.checker: JoinThread | None = None     # the check, from then on
        self.cancelled = False
        self.note = ""                             # what the user should know about the copy
        self.ok = False                            # the copy passed the check and has its name


@dataclass
class KeptSetup:
    """What "Keep crop and length for the next video" carries from the video that is left."""
    fixed: bool                                  # Fixed length was on (its length and model stay by themselves)
    box: QRectF | None = None                    # the crop box, in `frame`; None: no crop to carry
    frame: tuple[int, int] = (0, 0)
    aspect: float | None = None                  # what the box is locked to
    out_size: tuple[int, int] | None = None      # "Scale to"
    choice: str = ""                             # the Aspect box, and what is typed beside it
    custom: str = ""
    note: str = ""                               # why a crop that was on is not carried (status bar)


@dataclass
class VideoStep:
    """A step to the next or previous video whose file has not opened yet."""
    direction: int               # 1: next, -1: previous
    place: Place                 # what is being opened
    skipped: list[str]           # the files passed over on the way, which could not be opened


class WrapRow(QFrame):
    """A row of controls in two parts: side by side while there is room, else the second under the first, both from
    the left. The row is only as wide as its wider part at the least, so the window fits a small or scaled screen."""

    def __init__(self, first: QHBoxLayout, second: QHBoxLayout, flush: bool = False):
        """flush: no margins above and below (a row straight in the window's layout)."""
        super().__init__()
        self._parts = first, second
        box = QBoxLayout(QBoxLayout.LeftToRight, self)
        v = 0 if flush else -1   # (-1: the style's own; none at the sides, so that all rows are in line)
        box.setContentsMargins(0, v, 0, v)
        # (a second part pushed to the right by a stretch needs one at its end too, to start at the left below)
        self._pushed = second.stretch(0) > 0
        if self._pushed:
            second.addStretch(0)
        box.addLayout(first)
        box.addLayout(second, 1)

    def minimumSizeHint(self) -> QSize:
        box = self.layout()
        m = box.contentsMargins()
        return QSize(max(p.minimumSize().width() for p in self._parts) + m.left() + m.right(),
                     box.minimumSize().height())

    def _arrange(self):
        box = self.layout()
        m = box.contentsMargins()
        need = sum(p.minimumSize().width() for p in self._parts) + box.spacing() + m.left() + m.right()
        way = QBoxLayout.TopToBottom if self.width() < need else QBoxLayout.LeftToRight
        if way != box.direction():
            box.setDirection(way)
            if self._pushed:
                second, under = self._parts[1], way == QBoxLayout.TopToBottom
                second.setStretch(0, 0 if under else 1)
                second.setStretch(second.count() - 1, 1 if under else 0)
            self.updateGeometry()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._arrange()

    def event(self, ev):
        done = super().event(ev)
        if ev.type() == QEvent.LayoutRequest:   # (a label grew, a box appeared)
            self._arrange()
        return done


class LoopRange(NamedTuple):
    """What Loop plays, in absolute seconds."""
    start: float                 # a seek here finds the first frame
    last: float                  # no frame after this time belongs to it
    end: float                   # when its last frame has been shown for its time


MS_CONTAINERS = {"matroska", "webm", "flv", "asf"}   # (ffprobe's names) frame times in whole milliseconds
SCENE_EPS = 1e-4   # seconds: a decoded frame's time and a scene cut's are the same frame times
NO_FFMPEG = ("ffmpeg / ffprobe were not found on PATH. Install them, for example with this command:\n\n"
             "winget install Gyan.FFmpeg")
BATCH_BUSY = "The clip list is being exported; wait for it to finish or cancel it first."
FRAMES_BUSY = "PNG frames are being written; wait for them to finish or cancel them first."
DATASET_BUSY = "A dataset is being written; wait for it to finish or cancel it first."
SOUND_BUSY = "WAV files are being written; wait for them to finish or cancel them first."
JOIN_BUSY = "A fixed copy is being made; wait for it to finish or cancel it first."
KEYFRAMES_BUSY = "The keyframes of this video are still being read; try again in a moment."
NO_SOUND_HERE = "This video has no sound"
SOUND_TIP = "Save the sound of the selection as a WAV file in the output folder"
NO_SELECTION = "Set an In or Out mark first, or enable Fixed length."
JOINABLE = {"mpegts", "mpeg"}   # containers whose joined recordings the fixed copy can repair


# ----------------------------------------------------------------------------
class ExportDialog(QDialog):
    exported = Signal(str)   # path of the file that was written
    def __init__(self, info: VideoInfo, start: float, end: float,
                 lossless_ok: bool, rotation: int = 0,
                 crop: tuple[int, int, int, int] | None = None,
                 out_size: tuple[int, int] | None = None, hflip: bool = False,
                 lut_path: str | None = None, parent=None, repair: RepairExport | None = None,
                 out_fps: str | None = None, out_frames: int | None = None):
        """out_fps and out_frames (both or neither): the clip gets exactly that many frames at that rate."""
        super().__init__(parent)
        self.setWindowTitle("Export clip")
        self.info, self.start, self.end = info, start, end
        self.rotation = rotation
        self.hflip = hflip
        self.crop = crop
        self.out_size = out_size
        self.lut_path = lut_path
        self.repair = repair
        self.out_fps, self.out_frames = out_fps, out_frames
        needs_reencode = (crop is not None or out_size is not None or hflip or lut_path is not None
                          or repair is not None)
        count_ok = not out_frames or exact_lossless_ok(info, start, end, out_fps)
        self.lossless_ok = lossless_ok and not needs_reencode and count_ok

        lay = QVBoxLayout(self)
        if out_frames:
            length = f"{out_frames} frame{'s' if out_frames != 1 else ''} at {rate_text(out_fps)} fps"
        else:   # (the frame rate below can change how many the clip gets)
            n = max(1, math.ceil((end - start) * info.fps - 1e-6))
            length = f"{n} source frame{'s' if n != 1 else ''}"
        t0 = info.start_time   # times as the main window shows them, from the first frame
        lay.addWidget(QLabel(
            f"Clip: {fmt_time(start - t0)}  →  {fmt_time(end - t0)}   "
            f"({length_text(end - start)}, {length})"))
        if crop:
            x, y, w, h = crop
            txt = f"Crop: {w}×{h} at ({x}, {y})"
            if out_size:
                txt += f"  →  scaled to {out_size[0]}×{out_size[1]}"
            lay.addWidget(QLabel(txt))
        elif out_size:
            lay.addWidget(QLabel(f"Scaled to {out_size[0]}×{out_size[1]}"))

        self.rb_lossless = QRadioButton("Lossless (stream copy, no re-encode)")
        self.rb_nvenc = QRadioButton("Re-encode to MP4 with NVENC")
        self.rb_lossless.setEnabled(self.lossless_ok)
        if self.lossless_ok:
            (self.rb_lossless if prefer_lossless() else self.rb_nvenc).setChecked(True)
        else:
            self.rb_nvenc.setChecked(True)
            if repair is not None:
                why = "distortion repair requires re-encoding"
            elif lut_path:
                why = "colour correction requires re-encoding"
            elif hflip:
                why = "horizontal flip requires re-encoding"
            elif needs_reencode:
                why = "crop / scale require re-encoding"
            elif out_frames and not same_rate(info.fps, out_fps, end - start):
                why = f"the source is {rate_text(str(info.fps))} fps, not {rate_text(out_fps)}"
            elif rotation and not lossless_can_rotate(info):
                why = "this AVI has B-frames and can't be rotated without re-encoding"
            elif lossless_ok and not count_ok:
                why = f"it would not have exactly {out_frames} frames"
            else:
                why = "In and Out must both be on keyframes"
            self.rb_lossless.setText(f"Lossless (unavailable: {why})")
        lay.addWidget(self.rb_lossless)
        if rotation and self.lossless_ok:
            text = f"      Rotation {rotation}° is stored as a metadata flag (players honor it; pixels are untouched)."
            if not keeps_rotation_flag(info.container):
                text += "\n      This file type has no such flag, so the lossless clip is saved as MKV."
            note = QLabel(text)
            note.setObjectName("note")
            lay.addWidget(note)
        # (a clip from an AVI keeps the frame in an MP4 as well: its frames have no times of their own to hide it by)
        self._extra_stays = "avi" in info.container.split(",")
        self.extra_note = QLabel("      The clip will end with one extra frame: the frames just before Out can't be\n"
                                 "      shown without it." + (" Re-encode with NVENC for an exact end." if self._extra_stays
                                                              else " Saved as .mp4 or .mov, that frame is hidden."))
        self.extra_note.setObjectName("note")
        self.extra_note.setVisible(False)   # (see _update_extra_note)
        lay.addWidget(self.extra_note)
        lay.addWidget(self.rb_nvenc)
        if repair is not None:
            note = QLabel("      Distortion repair is applied (each frame is corrected, so this export is slower).")
            note.setObjectName("note")
            note.setToolTip(describe_repair(repair.state.settings.corrections))
            lay.addWidget(note)
        if lut_path:
            note = QLabel("      Skin-tone colour correction is applied.")
            note.setObjectName("note")
            lay.addWidget(note)
        if rotation or hflip:
            what = " and ".join(([f"rotation {rotation}°"] if rotation else [])
                                + (["horizontal flip"] if hflip else []))
            note = QLabel(f"      {what[0].upper() + what[1:]} baked into the re-encoded video.")
            note.setObjectName("note")
            lay.addWidget(note)

        form = self.form_widget = EncodeForm(margins=True)
        form.load(load_export_defaults())
        self.codec, self.cq, self.preset, self.audio, self.fps = form.codec, form.cq, form.preset, form.audio, form.fps
        self.fps.setToolTip(f"Source is {info.fps:.3f} fps. Pick a rate or type one (e.g. 48 or 24000/1001). "
                            "Frames are duplicated or dropped to hit the new rate.")
        if out_frames:   # (both boxes are the main window's to change)
            self.fps.setCurrentText(next((k for k, v in FPS_PRESETS.items() if v == out_fps), out_fps))
            self.fps.setEnabled(False)
            self.fps.setToolTip(f"The clip gets exactly {out_frames} frames at this rate. Change it with "
                                "\"Frames for\" in the main window.")
        lay.addWidget(self.form_widget)

        row = QHBoxLayout()
        self.out_path = QLineEdit()
        self.out_path.setAccessibleName("Output file")
        self.out_path.textChanged.connect(self._update_extra_note)
        browse = self.browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row.addWidget(QLabel("Output"))
        row.addWidget(self.out_path, 1)
        row.addWidget(browse)
        lay.addLayout(row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setVisible(False)
        lay.addWidget(self.progress)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Export")
        self.buttons.accepted.connect(self._export)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)

        self.rb_lossless.toggled.connect(self._mode_changed)
        self._suggested = ""   # the last name _mode_changed filled in
        self._mode_changed()
        self.job: ExportJob | None = None
        self._replace_ok: str | None = None
        self._tmp: str | None = None   # what ffmpeg writes; moved over the output name once complete
        self.resize(560, self.sizeHint().height())

    def _mode(self) -> str:
        return "lossless" if self.rb_lossless.isChecked() else "nvenc"

    def _mode_changed(self):
        mode = self._mode()
        self.form_widget.setEnabled(mode == "nvenc")
        # never suggest the name of a clip exported earlier: ffmpeg runs with -y
        new = unique_path(default_output_path(self.info, self.start, self.end, mode,
                                              output_dir(), cropped=self.crop is not None,
                                              repaired=self.repair is not None, rotation=self.rotation))
        cur = self.out_path.text().strip()
        root, ext = os.path.splitext(cur)
        if not cur or cur == self._suggested:
            self.out_path.setText(new)
        elif ext.lower() == os.path.splitext(self._suggested)[1].lower():
            # a folder or name the user chose stays; only the suggested file type follows the mode
            self.out_path.setText(root + os.path.splitext(new)[1])
        self._suggested = new
        self._update_extra_note()

    def _update_extra_note(self):
        """Whether a lossless cut ends with an extra frame depends on the type of file it is saved as."""
        self.extra_note.setVisible(self._mode() == "lossless" and has_extra_frame(self.info, self.end)
                                   and (self._extra_stays or not can_hide_frame(self.out_path.text().strip())))

    def _browse(self):
        filt = "MP4 video (*.mp4)" if self._mode() == "nvenc" else "Video (*.*)"
        p, _ = QFileDialog.getSaveFileName(self, "Save clip as", self.out_path.text(), filt)
        if p:
            self.out_path.setText(p)
            self._replace_ok = p  # the save dialog has asked about replacing it already

    def settings(self) -> ExportSettings:
        # (a lossless cut ignores the encode settings, so a frame rate typed wrong must not stop it)
        s = self.form_widget.read() if self._mode() == "nvenc" else ExportSettings()
        s.mode = self._mode()
        s.rotation = self.rotation
        if self.out_frames:
            s.fps, s.frames = self.out_fps, self.out_frames   # (a lossless cut ignores them)
        if s.mode == "nvenc":
            s.hflip = self.hflip
            s.lut_path = self.lut_path
            s.crop = self.crop
            s.out_size = self.out_size
            s.repair = self.repair
        return s

    def _export(self):
        out = self.out_path.text().strip()
        if not out:
            QMessageBox.warning(self, "Export", "Choose an output file.")
            return
        if os.name == "nt" and bad_name_chars(out):
            QMessageBox.warning(self, "Export", "A file or folder name can't contain any of these characters:\n"
                                '<  >  :  "  |  ?  *')
            return
        if not os.path.isabs(out):
            # a bare name goes where the suggested one does, not to the folder the app was started in
            out = os.path.abspath(os.path.join(
                output_dir() or os.path.dirname(os.path.abspath(self.info.path)), out))
        if not os.path.basename(out) or os.path.isdir(out):
            QMessageBox.warning(self, "Export", "Choose an output file: this is a folder.")
            return
        if not os.path.isdir(os.path.dirname(out)):
            QMessageBox.warning(self, "Export", f"This folder doesn't exist:\n{os.path.dirname(out)}")
            return
        # ("x": splitext sees no extension in a name that is only one, such as ".mp4")
        ext = os.path.splitext("x" + os.path.basename(out))[1].lower()
        if ext not in OUTPUT_EXTS and (ext in ("", ".") or ext != os.path.splitext(self.info.path)[1].lower()):
            out = out.rstrip(".") + os.path.splitext(default_output_path(
                self.info, self.start, self.end, self._mode(), rotation=self.rotation))[1]
        if out != self.out_path.text():
            self.out_path.setText(out)   # (the questions below are about this name)
        if same_file(out, self.info.path):
            QMessageBox.warning(self, "Export", "Output must differ from the source file.")
            return
        if self._mode() == "lossless" and self.rotation and not keeps_rotation_flag(self.info.container, out):
            QMessageBox.warning(self, "Export", "This file type can't store a rotation flag, so a lossless cut "
                                "would come out unrotated. Save as .mp4, .mov or .mkv, or re-encode with NVENC.")
            return
        if os.path.exists(out) and out != self._replace_ok:
            if QMessageBox.question(self, "Export", f"{out}\n\nalready exists. Replace it?",
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            self._replace_ok = out
        try:
            st = self.settings()
        except ValueError as e:
            QMessageBox.warning(self, "Export", str(e))
            return
        if not have_ffmpeg():
            QMessageBox.critical(self, "Export", NO_FFMPEG)
            return
        self._out = out
        # ffmpeg (-y) writes a temp file beside the output, so a file being replaced stays whole
        # until the new one is complete: Cancel or a failure used to leave it deleted or broken.
        # It keeps the real extension: ffmpeg picks the format (and +faststart, the rotation
        # flag) by it.
        tmp = unique_path(partial_name(out))
        try:
            self.job = make_export_job(self.info, self.start, self.end, tmp, st, self)
        except ValueError as e:
            QMessageBox.warning(self, "Export", str(e))
            return
        self._tmp = tmp
        self.job.progress.connect(lambda f: self.progress.setValue(int(f * 1000)))
        self.job.finished.connect(self._done)
        self.progress.setVisible(True)
        self._set_inputs_enabled(False)
        self.job.start()

    def _set_inputs_enabled(self, on: bool):
        """While ffmpeg writes self._out, the settings and the output name can't change under it
        (a mode switch used to rename the field, so "Saved:" and Open last export named another file)."""
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(on)
        for w in (self.out_path, self.browse, self.rb_nvenc):
            w.setEnabled(on)
        self.rb_lossless.setEnabled(on and self.lossless_ok)
        self.form_widget.setEnabled(on and self._mode() == "nvenc")

    @property
    def cmd_text(self) -> str:
        return self.job.cmd_text if self.job else ""

    def _done(self, ok: bool, log: str):
        self._set_inputs_enabled(True)
        tmp, self._tmp = self._tmp, None
        if self.job is not None and self.job.cancelled:
            remove_partial(tmp)  # cancelled: no error box, no half-written clip; the old file stays
            return
        if not ok:
            remove_partial(tmp)
        if ok:
            self.progress.setValue(1000)
            warning = getattr(self.job, "warning", "")
            if tmp is not None and not replace_file(tmp, self._out):
                # (the old clip is open in a player, say): never delete a finished export
                self.exported.emit(tmp)
                QMessageBox.warning(self, "Export",
                                    f"The clip was exported, but it could not replace\n{self._out}\n"
                                    f"(another program may have that file open).\n\n"
                                    f"The new clip is saved as:\n{tmp}" + (f"\n\n{warning}" if warning else ""))
                self.accept()
                return
            self.exported.emit(self._out)
            QMessageBox.information(self, "Export", f"Saved:\n{self._out}" + (f"\n\n{warning}" if warning else ""))
            self.accept()
        else:
            QMessageBox.critical(self, "Export failed",
                                 f"{getattr(self.job, 'reason', '') or 'ffmpeg failed.'}\n\n"
                                 f"Command:\n{self.cmd_text}\n\nLog:\n{log}")

    def reject(self):
        """Cancel, Esc and the close button: stop a running export first."""
        if self.job is not None and not self.job.done:
            self.job.cancel()
            self.job.wait()  # delivers `finished` (-> _done, which deletes the partial file) now
        super().reject()


# ----------------------------------------------------------------------------
class MainWindow(QMainWindow):
    _frame_saved = Signal(str, bool)   # path, ok: a frame PNG written by a background thread

    def __init__(self):
        super().__init__()
        self.setWindowTitle(theme.APP_NAME)
        self.setWindowIcon(theme.app_icon())
        self.resize(1200, 820)
        self.setAcceptDrops(True)

        self.info: VideoInfo | None = None
        self.dec: Decoder | None = None
        self._shown_frame = None        # the decoded frame _show_current drew last
        self.mark_in: float | None = None
        self.mark_out: float | None = None
        # Screen transform = hflip^flip o rotate(rotation) o rotate(source flag).
        self.rotation = 0  # clockwise degrees added by the user, on top of the source flag
        self.flip = False  # mirror horizontally, applied after rotation
        self.color_tables = None       # (3, 256) uint8 lookup tables from the skin-tone match, or None
        self.color_desc = ""
        # Distortion repair adjustments saved for the open video (None = off). Screen transform
        # with them = D o corrections o base orientation; see repair/pipeline.py.
        self.repair: RepairState | None = None
        self._probe_thread: ProbeThread | None = None  # the newest one
        self._probe_threads: list[ProbeThread] = []    # every one still running, kept referenced
        self._probe_token = 0                          # bumped per open/close; stale probe results are dropped
        self._video_token: int | None = None           # the token of the video on screen (its keyframes)
        self._opening = False                          # a file is being probed to be opened (until it is, or fails)
        # Next and previous video (see "next and previous video" below)
        self._videos: Playlist | None = None           # what they step through
        self._new_videos: Playlist | None = None       # the list of the file being opened, if it brings one
        self._place: Place | None = None               # where the open video (or the one closed last) stands in it
        self._step: VideoStep | None = None            # the step under way
        self._stepped = False                          # the open video was reached by a step
        self._skip_note = ""                           # the files passed over on the way to it (status bar)
        self._keyframes_note = ""                      # what the status line says about its keyframes
        # Joined recordings (see "joined recordings" below)
        self._join_token = 0                           # numbers each question to the worker; stale answers are dropped
        self._join_threads: list[JoinThread] = []      # the readers still running, kept referenced
        self._join_plan: joins.Plan | None = None      # the open video's recordings, once read
        self._join_plan_video: int | None = None       # the _video_token that plan belongs to
        self._join_pending = False                     # an offer waits for the window to be free
        self._join_explicit = False                    # the question was asked from the menu: always answer
        self._join_declined: set[str] = set()          # files whose offer was turned down this session
        self._join_box: QMessageBox | None = None      # the offer on screen
        self._join_ask = QTimer(self, singleShot=True, interval=500, timeout=self._join_offer_when_free)
        self._copy: FixedCopy | None = None            # the fixed copy being made
        self._copy_serial = 0
        self._copy_threads: list[JoinThread] = []      # the checks still running, kept referenced
        try:
            clean_temp()  # colour-match LUTs / reference images left by earlier sessions (local, quick)
        except Exception:  # noqa: BLE001 - only stale temp files
            pass
        # The clip lists, scene scans and sound envelopes of videos gone for months: in the
        # background (an entry of a video on an unreachable network share held the window up
        # for ~21 s).
        self._cleanup_thread = threading.Thread(target=clean_stale_files, name="clean-up", daemon=True)
        self._cleanup_thread.start()
        # Scene cuts of the open video: the scan's scores (stored per video) and the cuts picked
        # from them at the chosen sensitivity.
        self.scene_scores: SceneScores | None = None
        self.scene_cuts: list[float] = []
        self._scene_thread: SceneScanThread | None = None   # the open video's scan, while it runs
        self._scene_threads: list[SceneScanThread] = []     # every one still running, kept referenced
        self._scene_serial = 0   # numbers each scan: only _scene_thread's reports are taken
        self._scene_error = ""   # why the open video's last scan failed
        sens = settings().value("scene_sensitivity", DEFAULT_SENSITIVITY, type=str)
        self.scene_sensitivity = sens if sens in SENSITIVITY else DEFAULT_SENSITIVITY
        # The sound strip under the timeline: the open video's envelope, read in the background
        # like the scene cuts (but by itself, as soon as a video with sound opens). What was read is kept here,
        # shown or not: Fill with clips uses it too, and can ask for the read while the strip is hidden.
        self.envelope: Envelope | None = None
        self.wave_shown = settings().value("show_waveform", True, type=bool)
        self._wave_thread: WaveformReadThread | None = None   # the open video's read, while it runs
        self._wave_threads: list[WaveformReadThread] = []     # every one still running, kept referenced
        self._wave_serial = 0   # numbers each read: only _wave_thread's reports are taken
        self._wave_asked = False   # the Fill dialog wants it: hiding the strip doesn't stop it
        self._fill_news = None     # called when what the open Fill dialog can use has changed
        self._fill_known: dict[str, tuple[tuple, Stretches]] = {}   # by kind: _fill_gone() and what that is from
        self.clips: ClipList | None = None             # the open video's clip list
        # Every list opened this session, by video: a batch that is still exporting a video's
        # clips and the panel showing that video again work on the same entries.
        self._clip_lists: dict[str, ClipList] = {}
        self._clip_note = ""    # what the open video's stored list could not bring back (status bar)
        self.batch = BatchExport(self)
        self._saving: set[str] = set()                 # frame PNGs being written in the background
        self._save_threads: list[threading.Thread] = []
        self._frame_saved.connect(self._frame_save_done)

        # fixed-length selection mode
        self.fixed = False
        ui = load_ui_defaults()
        self.fixed_unit = ui.fixed_unit  # which spinbox the user last edited
        self.fixed_seconds = ui.fixed_seconds
        self.fixed_frames = ui.fixed_frames
        # the length the user chose; a video shorter than it shrinks it for that video only
        self._fixed_wanted = (ui.fixed_seconds, ui.fixed_frames)
        # "Frames for": a video model the fixed length is counted for, in frames of the exported clip. The
        # length above stays as it is meanwhile, and counts again when the model is off ("").
        self.frame_model, self.model_frames, self.custom_fps = load_frame_model()
        try:
            custom_rate(self.custom_fps)
        except ValueError:
            self.custom_fps = "24"
        self._model_wanted = (self.frame_model, self.model_frames)   # (as _fixed_wanted)
        self._fit_note = ""    # what a video too short for them did to these (status bar)
        self.sel_start = 0.0
        self._kept: KeptSetup | None = None   # the setup of the video closed last, until the next one opens
        self._kept_note = ""   # why the open video did not get the last one's crop (status bar)

        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._play_tick)

        # Audio: QMediaPlayer plays the file's sound and acts as the master clock
        # during playback; the frame decoder follows it. Files without audio (or
        # ones the player cannot open) fall back to a wall clock.
        self.audio_out = QAudioOutput(self)
        self.player = QMediaPlayer(self)
        self.player.setAudioOutput(self.audio_out)
        self.player.mediaStatusChanged.connect(self._audio_status)
        self.player.errorOccurred.connect(lambda err, msg: self._audio_failed(msg))
        self._audio_ok = False
        self._wall = QElapsedTimer()
        self._wall_origin = 0.0
        # The player's position moves in steps of ~50 ms; between them the clock runs on the wall
        # clock from the last step (see _clock), or playback would judder at 20 Hz.
        self._audio_step: tuple[int, int] | None = None   # (player ms, wall ms when it changed)
        self._audio_landed = False      # the player has reached the place playback was started at
        self._audio_stale: set[int] = set()   # positions (ms) it reported before it could be there
        self._audio_before: float | None = None   # where it was before (absolute seconds), if that was elsewhere
        self._wall_lag = 0.0            # seconds the clock is behind the wall clock (it waited for the sound)
        self.audio_out.setVolume(settings().value("volume", 80, type=int) / 100)
        self.audio_out.setMuted(settings().value("muted", False, type=bool))

        # --- widgets
        self.view = VideoView()
        self.view.setAccessibleName("Video")
        self.view.cropChanged.connect(self._crop_changed)
        # Fixed-length mode shows a second, look-only view to the right of the main one: the last
        # frame of the clip as it is selected now. It has a decoder of its own, so finding that
        # frame never moves the playhead or empties the main decoder's cache of nearby frames.
        self.end_view = VideoView(interactive=False)
        self.end_view.setFocusPolicy(Qt.NoFocus)
        self.end_view.setVisible(False)
        self.end_dec: Decoder | None = None
        self._end_key: tuple | None = None   # what the end view shows (see _end_wanted); None = stale
        self._end_timer = QTimer(self, singleShot=True, interval=0, timeout=self._render_end_view)
        self.timeline = Timeline()
        self.timeline.seekRequested.connect(self.seek_to)
        self.timeline.selectionMoveRequested.connect(self._move_selection)
        self.timeline.scrubFinished.connect(self._scrub_finished)
        self._scrub_t: float | None = None  # exact position still owed after a fast scrub
        span = settings().value("waveform_span", DEFAULT_SPAN, type=float)
        self.wave = WaveformStrip(self.timeline, span if math.isfinite(span) else DEFAULT_SPAN)
        self.wave.seekRequested.connect(self.seek_to)
        self.wave.scrubFinished.connect(self._scrub_finished)
        self.wave.spanChanged.connect(lambda s: settings().setValue("waveform_span", s))
        self.wave.setVisible(self.wave_shown)

        self.time_label = QLabel("--:--:--.--- / --:--:--.---")
        self.frame_label = QLabel("")
        self.kf_label = QLabel("")
        self.status = self.statusBar()
        self._player_icons: dict[QPushButton, QStyle.StandardPixmap] = {}   # drawn again on a theme switch
        self.b_mute = QPushButton()
        self.b_mute.setCheckable(True)
        self.b_mute.setChecked(self.audio_out.isMuted())
        self.b_mute.setToolTip("Mute (M)")
        self.b_mute.setAccessibleName("Mute")
        self.b_mute.toggled.connect(self._set_muted)
        self._update_mute_icon()
        self.b_loop = QPushButton("Loop  [P]")
        self.b_loop.setCheckable(True)
        self.b_loop.setChecked(load_loop())
        self.b_loop.setToolTip("Play the clip over and over: the Fixed length clip, else what is marked with In and "
                               "Out, else the whole video")
        self.b_loop.toggled.connect(save_loop)
        self.vol_slider = QSlider(Qt.Horizontal)
        self.vol_slider.setRange(0, 100)
        self.vol_slider.setValue(int(round(self.audio_out.volume() * 100)))
        self.vol_slider.setFixedWidth(110)
        self.vol_slider.setToolTip("Volume")
        self.vol_slider.setAccessibleName("Volume")
        self.vol_slider.valueChanged.connect(self._set_volume)

        def btn(text, tip, slot, icon=None, checkable=False):
            b = QPushButton(text)
            if icon == QStyle.SP_DialogSaveButton:   # (it has colours of its own)
                b.setIcon(self.style().standardIcon(icon))
            elif icon is not None:
                self._set_player_icon(b, icon)
            b.setToolTip(tip)
            if len(text) < 3:   # an icon or arrows: its name is what the tooltip says, without the key
                b.setAccessibleName(tip.split(" (")[0])
            b.setCheckable(checkable)
            if checkable:
                b.toggled.connect(slot)
            else:
                b.clicked.connect(slot)
            return b

        self.b_start = btn("", "Go to start (Home)", self.go_start, QStyle.SP_MediaSkipBackward)
        self.b_prev_kf = btn("◀K", "Previous keyframe (Shift+Left)", self.prev_keyframe)
        self.b_prev = btn("◀", "Previous frame (Left)", self.step_back)
        self.b_play = btn("", "Play / pause (Space)", self.toggle_play, QStyle.SP_MediaPlay)
        self.b_play.setAccessibleName("Play")
        self.b_next = btn("▶", "Next frame (Right)", self.step_forward)
        self.b_next_kf = btn("K▶", "Next keyframe (Shift+Right)", self.next_keyframe)
        self.b_end = btn("", "Go to end (End)", self.go_end, QStyle.SP_MediaSkipForward)
        self.b_prev_scene = btn("◀S", "Previous scene cut (Page Up); in Fixed length, moves the clip there",
                                self.prev_scene)
        self.b_next_scene = btn("S▶", "Next scene cut (Page Down); in Fixed length, moves the clip there",
                                self.next_scene)
        self.b_scenes = btn("Scene cuts  [X]", "Find the scene cuts of this video (read once in the background "
                            "and kept for next time); they show as lines on the timeline", self.find_scene_cuts)

        self.b_in = btn("Mark In  [I]", "Set clip start at current frame", self.set_in)
        self.b_out = btn("Mark Out  [O]", "Set clip end at current frame (exclusive)", self.set_out)
        self.b_clear = btn("Clear", "Clear In/Out marks", self.clear_marks)
        self.b_export = btn("Export…  [Ctrl+E]", "Export the marked clip", self.export_clip)
        self.b_quick = btn("Quick export  [Ctrl+Shift+E]",
                           "Export the selection, or the whole video if nothing is selected, straight to the "
                           "output folder with the default NVENC settings (no dialog)", self.quick_export)
        self.quick_job: ExportJob | None = None
        self.frames_run: FramesRun | None = None   # "Frames as PNG", while it writes
        self.files_run: FilesRun | None = None     # a dataset or WAV files, while they are written
        self.b_frames = btn("Frames as PNG…  [Ctrl+P]",
                            "Write every frame of the selection as a PNG into a folder of its own in the "
                            "output folder, with the rotation, flip, crop, scale, colour match and "
                            "distortion repair as they are now", self.save_all_frames)
        self.b_export.setObjectName("primary")
        self.b_add = btn("Add to list  [A]", "Keep this selection, with the rotation, flip, crop, colour match "
                         "and distortion repair as they are now, in the clip list for a batch export",
                         self.add_to_list)
        self.clip_panel = ClipListPanel()
        self.clip_panel.setVisible(False)
        self.clip_panel.goRequested.connect(self.goto_clip)
        self.clip_panel.loadRequested.connect(self.load_clip)
        self.clip_panel.replaceRequested.connect(self.replace_clip)
        self.clip_panel.removeRequested.connect(self._ask_remove_clips)
        self.clip_panel.resetRequested.connect(self._reset_clips)
        self.clip_panel.clearRequested.connect(self._clear_clips)
        self.clip_panel.exportRequested.connect(self.export_list)
        self.clip_panel.framesRequested.connect(self.export_entry_frames)
        self.clip_panel.noteRequested.connect(self.edit_note)
        self.clip_panel.datasetRequested.connect(self.export_dataset)
        self.clip_panel.soundRequested.connect(self.save_entry_sound)
        self.batch.changed.connect(self._refresh_clips)
        self.batch.clip_started.connect(self._batch_clip_started)
        self.batch.progress.connect(self._batch_progress)
        self.batch.exported.connect(self._note_export)
        self.batch.finished.connect(self._batch_finished)
        self.b_last = btn("Open last export", "Close the current video and open the most recently exported file",
                          self.open_last_export)
        self.last_export: str | None = settings().value("last_export", "", type=str) or None
        self._quick_cancelled = False
        self.qx_label = QLabel("")
        self.qx_progress = QProgressBar()
        self.qx_progress.setRange(0, 1000)
        self.qx_progress.setFixedWidth(180)
        self.qx_cancel = QPushButton("Cancel")
        self.qx_cancel.clicked.connect(self._quick_cancel)
        # the scene-cut search has its own progress (it can run beside an export)
        self.sc_label = QLabel("Finding scene cuts")
        self.sc_progress = QProgressBar()
        self.sc_progress.setRange(0, 1000)
        self.sc_progress.setFixedWidth(120)
        self.sc_cancel = QPushButton("Stop")
        self.sc_cancel.setToolTip("Stop finding scene cuts")
        self.sc_cancel.clicked.connect(self._scene_cancel)
        for wdg in (self.sc_label, self.sc_progress, self.sc_cancel,
                    self.qx_label, self.qx_progress, self.qx_cancel):
            wdg.setVisible(False)
            self.status.addPermanentWidget(wdg)
        self.b_export.setEnabled(False)
        self.b_frames.setEnabled(False)
        self.b_snap = btn("Save frame PNG  [S]", "Save the current frame as a PNG to the output folder",
                          self.save_frame, QStyle.SP_DialogSaveButton)
        self.b_rotate = btn("Rotate 90° ⟳  [R]", "Rotate the view 90° clockwise per press; exports keep it",
                            self.rotate)
        self.b_flip = btn("Flip ↔  [F]", "Mirror the view horizontally; exports keep it",
                          self.flip_h)
        self.rot_label = QLabel("")
        self.rot_label.setMinimumWidth(70)

        # crop controls
        self.b_crop = btn("Crop  [C]", "Toggle crop box. Drag inside to move, drag edges/corners to resize, "
                          "drag outside to draw a new box. With the keyboard (focus on the video): Alt+arrows move "
                          "it, Alt+Shift+arrows resize it.", self._toggle_crop, checkable=True)
        self._aspect_pick_expands = True   # off only while Preferences re-applies the default
        self.aspect_combo = QComboBox()
        self.aspect_combo.addItems(list(ASPECT_PRESETS.keys()))
        self.aspect_combo.currentTextChanged.connect(self._aspect_changed)
        self.aspect_edit = QLineEdit()
        self.aspect_edit.setPlaceholderText("W:H e.g. 5:4")
        self.aspect_edit.setMaximumWidth(90)
        self.aspect_edit.setVisible(False)
        self.aspect_edit.editingFinished.connect(self._custom_aspect_entered)
        self.rb_native = QRadioButton("Crop size")
        self.rb_scale = QRadioButton("Scale to")
        self.rb_native.setChecked(True)
        self.rb_scale.toggled.connect(self._scale_toggled)
        self.out_w = QSpinBox()
        self.out_h = QSpinBox()
        for sb in (self.out_w, self.out_h):
            sb.setRange(2, 16384)
            sb.setSingleStep(2)
            sb.setEnabled(False)
            sb.setKeyboardTracking(False)
        self.out_w.valueChanged.connect(lambda _: self._out_size_edited("w"))
        self.out_h.valueChanged.connect(lambda _: self._out_size_edited("h"))
        self.b_crop_reset = btn("Reset box", "Reset the crop box to the full frame", self.view.reset_crop)
        self.b_match = btn("Match colour…  [B]", "Colour-balance and relight this video so a person's skin tone "
                           "matches a reference photo", self.match_color)
        self.b_match_clear = btn("Clear", "Remove the colour correction", self.clear_color)
        self.b_match_clear.setEnabled(False)
        self.color_label = QLabel("")
        self.color_label.setObjectName("accent")
        self.color_label.hide()   # (empty, it would still take room in its row)
        self.b_repair = btn("Distortion repair…  [D]", "Open the RulZ Image Distortion Repair adjustments "
                            "(lens distortion, perspective, horizon, reshape, crop, miniature effect) on this "
                            "frame. Saved adjustments apply to the preview, frame PNGs and every export.",
                            self.open_repair)
        if REPAIR_UNAVAILABLE:
            self.b_repair.setToolTip(REPAIR_UNAVAILABLE)
        self.b_repair_clear = btn("Clear", "Remove the distortion repair adjustments", self.clear_repair)
        self.b_repair_clear.setEnabled(False)
        self.repair_label = QLabel("")
        self.repair_label.setObjectName("accent")
        self.repair_label.hide()
        self.crop_label = QLabel("")

        # fixed-length controls
        self.b_fixed = btn("Fixed length  [L]", "Select a clip of fixed length; drag the box on the timeline "
                           "to position it. Playback and stepping stay inside it.",
                           self._toggle_fixed, checkable=True)
        self.len_sec = QDoubleSpinBox()
        self.len_sec.setDecimals(2)
        self.len_sec.setRange(0.01, 1e6)
        self.len_sec.setSingleStep(0.5)
        self.len_sec.setSuffix(" s")
        self.len_sec.setValue(self.fixed_seconds)
        self.len_sec.setKeyboardTracking(False)
        self.len_sec.valueChanged.connect(self._len_seconds_edited)
        self.len_frames = QSpinBox()
        self.len_frames.setRange(1, 10_000_000)
        self.len_frames.setSuffix(" frames")
        self.len_frames.setValue(self.fixed_frames)
        self.len_frames.setKeyboardTracking(False)
        self.len_frames.valueChanged.connect(self._len_frames_edited)
        self.model_combo = QComboBox()
        self.model_combo.addItem("Source video", "")
        for m in MODELS:
            self.model_combo.addItem(m.label, m.key)
        self.model_combo.setToolTip("Count the clip's length in the frames a video model takes: the exported clip "
                                    "has exactly that many, at the model's frame rate")
        # (activated, not currentIndexChanged: only what the user picks is remembered)
        self.model_combo.activated.connect(self._model_picked)
        self.model_rate = QLineEdit(self.custom_fps)
        self.model_rate.setMaximumWidth(100)
        self.model_rate.setPlaceholderText("fps")
        self.model_rate.setToolTip("Frame rate of the exported clip (e.g. 24 or 24000/1001)")
        self.model_rate.setVisible(False)
        self.model_rate.editingFinished.connect(self._custom_rate_entered)
        for box, name in ((self.aspect_combo, "Aspect"), (self.aspect_edit, "Custom aspect"),
                          (self.out_w, "Output width"), (self.out_h, "Output height"),
                          (self.len_sec, "Fixed length in seconds"), (self.len_frames, "Fixed length in frames"),
                          (self.model_combo, "Frames for"), (self.model_rate, "Frame rate")):
            box.setAccessibleName(name)
        self.sel_label = QLabel("")
        # move the fixed-length selection box (mirrors the playback buttons)
        self.b_sel_start = btn("", "Move clip to start of video (Ctrl+Home)",
                               self.sel_to_start, QStyle.SP_MediaSkipBackward)
        self.b_sel_prev_kf = btn("◀K", "Move clip start to previous keyframe (Ctrl+Shift+Left)",
                                 lambda: self.sel_move_keyframe(-1))
        self.b_sel_prev = btn("◀", "Move clip back one frame (Ctrl+Left)",
                              lambda: self.sel_move_frames(-1))
        self.b_sel_next = btn("▶", "Move clip forward one frame (Ctrl+Right)",
                              lambda: self.sel_move_frames(1))
        self.b_sel_next_kf = btn("K▶", "Move clip start to next keyframe (Ctrl+Shift+Right)",
                                 lambda: self.sel_move_keyframe(1))
        self.b_sel_end = btn("", "Move clip to end of video (Ctrl+End)",
                             self.sel_to_end, QStyle.SP_MediaSkipForward)
        self.b_sel_here = btn("Start at playhead  [I]", "Move the clip so it starts at the current frame",
                              self.sel_start_here)
        self.b_sel_next_clip = btn("Next clip  [N]", "Move the clip to start right after the current one "
                                   "(no overlap, no gap)", self.sel_next_clip)
        self.b_sel_rewind = btn("Playhead to clip start  [Home]", "Jump the playhead to the first frame of the clip",
                                self.playhead_to_sel_start)

        self.in_label = QLabel("In: —")
        self.out_label = QLabel("Out: —")
        # (as wide as the widest text each one gets, so that a row doesn't move when a time is filled in)
        for lab, widest in ((self.time_label, "00:00:00.000 / 00:00:00.000"),
                            (self.in_label, "In: 00:00:00.000 (not keyframe)"),
                            (self.out_label, "Out: 00:00:00.000 (not keyframe)")):
            lab.setMinimumWidth(lab.fontMetrics().horizontalAdvance(widest))
        for lab in (self.frame_label, self.kf_label):
            lab.setMinimumWidth(90)

        # Each control row is two parts, one under the other when the window is too narrow for both (WrapRow)
        controls = QHBoxLayout()
        for b in (self.b_start, self.b_prev_scene, self.b_prev_kf, self.b_prev, self.b_play,
                  self.b_next, self.b_next_kf, self.b_next_scene, self.b_end):
            controls.addWidget(b)
        controls.addSpacing(24)
        controls.addWidget(self.time_label)
        controls.addWidget(self.frame_label)
        controls.addWidget(self.kf_label)
        controls.addSpacing(12)
        controls.addWidget(self.b_mute)
        controls.addWidget(self.vol_slider)
        controls.addWidget(self.b_loop)
        controls.addStretch(1)
        frame_tools = QHBoxLayout()
        frame_tools.addStretch(1)
        frame_tools.addWidget(self.b_rotate)
        frame_tools.addWidget(self.b_flip)
        frame_tools.addWidget(self.rot_label)
        frame_tools.addWidget(self.b_snap)
        frame_tools.addWidget(self.b_add)

        marks = QHBoxLayout()
        marks.addWidget(self.b_in)
        marks.addWidget(self.in_label)
        marks.addSpacing(16)
        marks.addWidget(self.b_out)
        marks.addWidget(self.out_label)
        marks.addSpacing(16)
        marks.addWidget(self.b_clear)
        marks.addSpacing(16)
        marks.addWidget(self.b_fixed)
        marks.addWidget(self.len_sec)
        marks.addWidget(self.len_frames)
        marks.addStretch(1)
        exports = QHBoxLayout()
        exports.addStretch(1)
        exports.addWidget(self.b_last)
        exports.addWidget(self.b_frames)
        exports.addWidget(self.b_quick)
        exports.addWidget(self.b_export)

        crop_row = QHBoxLayout()
        crop_row.addWidget(self.b_crop)
        crop_row.addSpacing(8)
        crop_row.addWidget(QLabel("Aspect"))
        crop_row.addWidget(self.aspect_combo)
        crop_row.addWidget(self.aspect_edit)
        crop_row.addSpacing(8)
        crop_row.addWidget(QLabel("Output"))
        crop_row.addWidget(self.rb_native)
        crop_row.addWidget(self.rb_scale)
        crop_row.addWidget(self.out_w)
        crop_row.addWidget(QLabel("×"))
        crop_row.addWidget(self.out_h)
        crop_row.addSpacing(8)
        crop_row.addWidget(self.b_crop_reset)
        crop_row.addSpacing(8)
        crop_row.addWidget(self.crop_label)
        crop_row.addStretch(1)
        picture_tools = QHBoxLayout()
        picture_tools.addStretch(1)
        # (in this row, not beside ◀S S▶: the playback row has enough)
        picture_tools.addWidget(self.b_scenes)
        picture_tools.addSpacing(12)
        picture_tools.addWidget(self.b_repair)
        picture_tools.addWidget(self.repair_label)
        picture_tools.addWidget(self.b_repair_clear)
        picture_tools.addSpacing(12)
        picture_tools.addWidget(self.b_match)
        picture_tools.addWidget(self.color_label)
        picture_tools.addWidget(self.b_match_clear)
        self.crop_panel = WrapRow(crop_row, picture_tools)

        root = QWidget()
        lay = QVBoxLayout(root)
        views = QHBoxLayout()
        views.setSpacing(6)
        views.addWidget(self.view, 1)
        views.addWidget(self.end_view, 1)   # hidden outside fixed-length mode
        views.addWidget(self.clip_panel)    # hidden while the clip list is empty
        lay.addLayout(views, 1)
        bars = QVBoxLayout()
        bars.setSpacing(0)   # (the strip adds its own height to the window's smallest, nothing more)
        bars.addWidget(self.timeline)
        bars.addWidget(self.wave)
        lay.addLayout(bars)
        lay.addWidget(WrapRow(controls, frame_tools, flush=True))
        lay.addWidget(WrapRow(marks, exports, flush=True))
        sel_row = QHBoxLayout()
        sel_row.addWidget(QLabel("Move clip"))
        sel_row.addSpacing(8)
        for b in (self.b_sel_start, self.b_sel_prev_kf, self.b_sel_prev, self.b_sel_next,
                  self.b_sel_next_kf, self.b_sel_end):
            sel_row.addWidget(b)
        sel_row.addSpacing(12)
        sel_row.addWidget(self.b_sel_here)
        sel_row.addWidget(self.b_sel_next_clip)
        sel_row.addWidget(self.b_sel_rewind)
        sel_row.addStretch(1)   # (under each other, the buttons stay as wide as they are side by side)
        sel_row.addSpacing(16)
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Frames for"))
        model_row.addWidget(self.model_combo)
        model_row.addWidget(self.model_rate)
        model_row.addSpacing(16)
        model_row.addWidget(QLabel("Selection:"))
        model_row.addWidget(self.sel_label)
        model_row.addStretch(1)
        self.sel_panel = WrapRow(sel_row, model_row)
        self.sel_panel.setVisible(False)
        lay.addWidget(self.sel_panel)
        lay.addWidget(self.crop_panel)
        self.setCentralWidget(root)

        # --- menu + shortcuts
        m = self.menuBar().addMenu("&File")
        a_open = QAction("&Open…", self, shortcut=QKeySequence.Open, triggered=self.open_dialog)
        a_next = QAction("&Next video", self, shortcut="Ctrl+PgDown", triggered=self.next_video)
        a_next.setToolTip("Open the next video of this folder, or of the files that were dropped together")
        a_prev = QAction("Pre&vious video", self, shortcut="Ctrl+PgUp", triggered=self.prev_video)
        a_prev.setToolTip("Open the previous video of this folder, or of the files that were dropped together")
        for a in (a_next, a_prev):
            a.setAutoRepeat(False)   # (a key held down would start a probe for every video it runs past)
        a_export = QAction("&Export clip…", self, shortcut="Ctrl+E", triggered=self.export_clip)
        a_frames = QAction("Save every frame as &PNG…", self, shortcut="Ctrl+P", triggered=self.save_all_frames)
        self.a_sound = QAction("Save so&und as WAV", self, triggered=self.save_sound)
        self.a_last = QAction("Open &last export", self, shortcut="Ctrl+Shift+O", triggered=self.open_last_export)
        self.a_close = QAction("&Close video", self, shortcut="Ctrl+W", triggered=self.close_video)
        self.a_close.setEnabled(False)
        a_quit = QAction("&Quit", self, shortcut="Ctrl+Q", triggered=self.close)
        a_add_clip = QAction("&Add selection to clip list", self, shortcut="A", triggered=self.add_to_list)
        a_export_list = QAction("Export clip l&ist", self, shortcut="Ctrl+Shift+A", triggered=self.export_list)
        a_dataset = QAction("Export list as da&taset\u2026", self, triggered=lambda: self.export_dataset())
        a_dataset.setToolTip("Every clip of the list as a numbered MP4 with a caption file, for training a video model")
        self.a_fixed = QAction("Make a &fixed copy\u2026", self, triggered=self.make_fixed_copy)
        self.a_fixed.setToolTip("Save a copy of this file, made of joined recordings, with one continuous time")
        self.a_fixed.setEnabled(False)
        theme.show_own_tooltips(m)
        m.addAction(a_open)
        m.addAction(a_next)
        m.addAction(a_prev)
        m.addAction(a_export)
        m.addAction(a_frames)
        m.addAction(self.a_sound)
        m.addAction(a_add_clip)
        m.addAction(a_export_list)
        m.addAction(a_dataset)
        m.addAction(self.a_fixed)
        m.addAction(self.a_last)
        m.addAction(self.a_close)
        self._refresh_last_export()
        self._refresh_sound_action()
        m.addSeparator()
        m.addAction(a_quit)
        scm = self.menuBar().addMenu("Sc&enes")
        for text, key, slot in (("&Find scene cuts", "X", self.find_scene_cuts),
                                ("&Previous scene cut", "PgUp", self.prev_scene),
                                ("&Next scene cut", "PgDown", self.next_scene),
                                ("&Select this scene", "Shift+X", self.select_scene),
                                ("&Add scenes to clip list", "Ctrl+Shift+X", self.add_scenes_to_list),
                                ("Fi&ll with clips…", "Ctrl+Shift+F", self.fill_with_clips)):
            scm.addAction(QAction(text, self, shortcut=key, triggered=slot))
        scm.addSeparator()
        sens_menu = scm.addMenu("Se&nsitivity")
        sens_group = QActionGroup(self)
        self.sens_actions: dict[str, QAction] = {}
        for key in ("low", "normal", "high"):
            a = QAction(SENSITIVITY_LABELS[key], self, checkable=True)
            a.setChecked(key == self.scene_sensitivity)
            a.triggered.connect(lambda _=False, k=key: self.set_scene_sensitivity(k))
            sens_group.addAction(a)
            sens_menu.addAction(a)
            self.sens_actions[key] = a
        vm = self.menuBar().addMenu("&View")
        self.a_wave = QAction("Show sound &waveform", self, shortcut="W", checkable=True)
        self.a_wave.setChecked(self.wave_shown)
        self.a_wave.setToolTip("Draw the sound around the playhead under the timeline")
        self.a_wave.toggled.connect(self.show_waveform)
        vm.addAction(self.a_wave)
        sm = self.menuBar().addMenu("&Settings")
        self.a_outdir = QAction("", self, triggered=self.choose_output_dir)
        a_outdir_reset = QAction("Save next to source video", self, triggered=self.reset_output_dir)
        a_open_outdir = QAction("Open output folder", self, triggered=self.open_output_dir)
        sm.addAction(self.a_outdir)
        sm.addAction(a_outdir_reset)
        sm.addSeparator()
        sm.addAction(a_open_outdir)
        sm.addSeparator()
        self.a_keep = QAction("&Keep crop and length for the next video", self, checkable=True)
        self.a_keep.setChecked(load_keep_setup())
        self.a_keep.setToolTip("The next video opens with this one's crop box, \"Scale to\" size and Fixed length. "
                               "Rotation, flip, colour match and distortion repair are not carried over")
        self.a_keep.toggled.connect(save_keep_setup)
        theme.show_own_tooltips(sm)
        sm.addAction(self.a_keep)
        self.a_light = QAction("Light mode", self, checkable=True)
        self.a_light.setChecked(theme.is_light())
        self.a_light.setToolTip("Switch between the dark and the light look")
        self.a_light.toggled.connect(lambda on: self.set_theme(theme.LIGHT if on else theme.DARK))
        sm.addAction(self.a_light)
        sm.addSeparator()
        a_prefs = QAction("&Preferences…", self, shortcut="Ctrl+,", triggered=self.edit_preferences)
        a_prefs.setMenuRole(QAction.PreferencesRole)
        sm.addAction(a_prefs)
        logo = self.brand_logo = QLabel(self.menuBar())
        logo.setPixmap(theme.logo_pixmap(22))
        logo.setContentsMargins(0, 2, 10, 2)
        logo.setToolTip(theme.APP_NAME)
        self.menuBar().setCornerWidget(logo, Qt.TopRightCorner)
        self._refresh_outdir_action()
        self._apply_ui_defaults()

        for key, slot in (
            ("Space", self.toggle_play), ("Left", self.step_back), ("Right", self.step_forward),
            ("Shift+Left", self.prev_keyframe), ("Shift+Right", self.next_keyframe),
            ("Home", self.go_start), ("End", self.go_end),
            ("I", self.set_in), ("O", self.set_out), ("S", self.save_frame), ("R", self.rotate),
            ("F", self.flip_h), ("M", lambda: self.b_mute.toggle()),
            ("P", lambda: self.b_loop.toggle()),
            ("Ctrl+Shift+E", self.quick_export), ("B", self.match_color), ("D", self.open_repair),
            ("Ctrl+Left", lambda: self.sel_move_frames(-1)), ("Ctrl+Right", lambda: self.sel_move_frames(1)),
            ("Ctrl+Shift+Left", lambda: self.sel_move_keyframe(-1)),
            ("Ctrl+Shift+Right", lambda: self.sel_move_keyframe(1)),
            ("Ctrl+Home", self.sel_to_start), ("Ctrl+End", self.sel_to_end),
            ("N", self.sel_next_clip),
            # (a disabled button would still toggle: with no video, C and L changed state anyway)
            ("C", lambda: self.b_crop.isEnabled() and self.b_crop.toggle()),
            ("L", lambda: self.b_fixed.isEnabled() and self.b_fixed.toggle()),
        ):
            QShortcut(QKeySequence(key), self, activated=slot)

        self._set_enabled(False)
        self._crop_panel_enabled(False)
        self._setup_focus()
        if not have_ffmpeg():
            QMessageBox.warning(self, "ffmpeg not found", NO_FFMPEG)

    # ------------------------------------------------------------------ open
    # ------------------------------------------------------------------ focus
    def _setup_focus(self):
        """Keep keyboard focus on the video so the single-key shortcuts keep working.

        Text/number fields only take focus when clicked or reached with Tab, and hand it back as soon
        as the user finishes editing (Enter, Escape, picking a combo entry). Buttons, radio buttons and
        the volume take it from Tab alone; Escape hands it back.
        """
        self._tabbed = None   # the control the focus is on, when Tab brought it there
        self.view.setFocusPolicy(Qt.StrongFocus)
        self.timeline.setFocusPolicy(Qt.ClickFocus)
        self._inputs = (self.aspect_combo, self.aspect_edit, self.out_w, self.out_h,
                        self.len_sec, self.len_frames, self.model_combo, self.model_rate)
        for wdg in self._inputs:
            wdg.setFocusPolicy(Qt.ClickFocus | Qt.TabFocus)
            wdg.installEventFilter(self)
        for sb in (self.out_w, self.out_h, self.len_sec, self.len_frames, self.aspect_edit, self.model_rate):
            sb.editingFinished.connect(functools.partial(self._edited, sb))
        for combo in (self.aspect_combo, self.model_combo):
            combo.activated.connect(functools.partial(self._picked, combo))
        # a click doesn't ring a button; Tab still reaches it
        for w in (*self.findChildren(QPushButton), self.rb_native, self.rb_scale, self.vol_slider):
            w.setFocusPolicy(Qt.TabFocus)
            w.installEventFilter(self)
        self.clip_panel.tree.installEventFilter(self)
        self.view.setFocus()
        # A paused frame is scaled for the view's size: render it again after a resize (maximize),
        # or it stays upscaled and blurry until the next step.
        self._resize_timer = QTimer(self, singleShot=True, interval=120, timeout=self._rerender_paused)
        self.view.installEventFilter(self)
        self.end_view.installEventFilter(self)

    def _release_focus(self):
        self.view.setFocus()

    def _edited(self, box, *_):
        """Enter in a field, or the focus left it: not back to the video when it went on to another control."""
        now = QApplication.focusWidget()
        if now is None or now is box or now.window() is not self:
            self._release_focus()

    def _picked(self, combo, *_):
        """An entry was picked. (The arrow keys pick one with every press: after Tab the focus stays. "Custom…"
        has already given it to the box for the ratio.)"""
        if self._tabbed is not combo and not self.aspect_edit.hasFocus():
            self._release_focus()

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.ShortcutOverride and not ev.modifiers() & ~Qt.KeypadModifier:
            # these keys work the control that has the focus; everywhere else they play and step
            for kind, keys in CONTROL_KEYS:
                if isinstance(obj, kind) and ev.key() in keys:
                    ev.accept()
                    return True
        if ev.type() == QEvent.FocusIn and ev.reason() not in (Qt.PopupFocusReason, Qt.ActiveWindowFocusReason):
            self._tabbed = obj if ev.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason) else None
        if ev.type() == QEvent.FocusOut and self.isVisible() and not (obj.isVisible() and obj.isEnabled()):
            QTimer.singleShot(0, self._release_focus)   # (Qt would move on to whatever control comes next)
        if ev.type() == QEvent.KeyPress and ev.key() in (Qt.Key_Return, Qt.Key_Enter) and isinstance(obj, QPushButton):
            if not ev.isAutoRepeat():
                obj.click()
            return True
        if (ev.type() == QEvent.ShortcutOverride and obj in self._inputs
                and ev.key() in (Qt.Key_PageUp, Qt.Key_PageDown) and not ev.modifiers() & Qt.ControlModifier):
            # a number box steps by 10 on Page Up/Down; the scene-cut keys wait (with Ctrl: next and previous video)
            ev.accept()
            return True
        if ev.type() == QEvent.KeyPress and ev.key() == Qt.Key_Escape and obj is not self.view:
            self._release_focus()
            return True
        if ev.type() == QEvent.Resize and (obj is self.view or obj is self.end_view):
            self._resize_timer.start()
        return super().eventFilter(obj, ev)

    def _rerender_paused(self):
        if self.dec is not None and self.dec.current is not None and not self.play_timer.isActive():
            self._show_current()
        self._queue_end_view()   # (its frame never changes during playback: also while playing)

    def _set_enabled(self, on: bool):
        for b in (self.b_start, self.b_prev, self.b_play, self.b_next,
                  self.b_end, self.b_in, self.b_out, self.b_clear, self.b_snap,
                  self.b_rotate, self.b_flip, self.b_crop, self.b_fixed, self.len_sec,
                  self.len_frames, self.model_combo, self.model_rate, self.b_add, self.b_scenes):
            b.setEnabled(on)
        self._set_keyframe_buttons(on)
        self._set_scene_buttons(on)
        self.b_quick.setEnabled(on and not self._exporting())
        self.b_match.setEnabled(on)
        self.b_repair.setEnabled(on and not REPAIR_UNAVAILABLE)
        self.a_close.setEnabled(on)

    def _set_keyframe_buttons(self, on: bool = True):
        """Keyframe stepping waits for the keyframe scan (without it ◀K jumped to the start)."""
        ok = on and self.info is not None and bool(self.info.keyframes)
        for b in (self.b_prev_kf, self.b_next_kf):
            b.setEnabled(ok)

    def _keyframes_known(self) -> bool:
        if self.info is not None and self.info.keyframes:
            return True
        if self.info is not None:
            self.status.showMessage("The keyframes aren't known yet (the scan is still running or failed).", 4000)
        return False

    # ----------------------------------------------------------- colour match
    def match_color(self):
        if not self.dec or self.dec.current is None or self._opening:   # (the next video would get the result)
            return
        self.stop()
        # Show the frame as it is on screen (rotated/flipped) but without any current correction,
        # so the fit is measured against the original pixels.
        saved = self.color_tables
        self.color_tables = None
        frame = self._frame_image(self.dec.current)
        self.color_tables = saved
        dlg = ColorMatchDialog(frame, self)
        del frame   # (the dialog works on a smaller copy: 33 MB less on 4K while it is open)
        accepted = dlg.exec() == QDialog.Accepted
        tables, desc = dlg.tables, (dlg.correction.describe() if dlg.correction is not None else "")
        dlg.deleteLater()   # (parented dialogs otherwise stay alive with their images until exit)
        if accepted and tables is not None:
            if np.array_equal(tables, np.tile(np.arange(256, dtype=np.uint8), (3, 1))):
                # strength 0 (or nothing to change): not a correction, and it would block lossless cuts
                self._set_color(None, "")
                self.status.showMessage("The colour match changes nothing, so no correction is applied.", 6000)
                return
            self._set_color(tables, desc)
            self.status.showMessage("Colour correction applied; it is used by the preview, frame PNGs and exports.", 6000)

    def clear_color(self):
        self._set_color(None, "")

    def _set_color(self, tables, desc: str, show: bool = True):
        """show=False: the caller draws the frame itself afterwards (opening a video)."""
        self.color_tables = tables
        self.color_desc = desc
        self.color_label.setText("colour matched" if tables is not None else "")
        self.color_label.setVisible(tables is not None)
        self.color_label.setToolTip(desc)
        self.b_match_clear.setEnabled(tables is not None)
        self._end_key = None
        if show and self.dec is not None and self.dec.current is not None:
            self._show_current()
        self._selection_changed()

    # -------------------------------------------------------- distortion repair
    def open_repair(self):
        """Open the Distortion repair window on the current frame; Save applies the adjustments."""
        if not self.dec or self.dec.current is None or not self.info or self._opening:
            return   # (while a file is opening, the next video would get the result)
        if REPAIR_UNAVAILABLE:
            QMessageBox.information(self, "Distortion repair", REPAIR_UNAVAILABLE)
            return
        from .repair.window import AdjustmentsWindow  # the editor's widgets load on first use
        self.stop()
        if self.repair is not None:
            # edit the saved adjustments on the frame as it was when they were made
            settings = self.repair.settings
            rot, flip, corrections = settings.base_rotation, settings.base_flip, settings.corrections
        else:
            rot, flip, corrections = self.rotation, self.flip, None
        f = self.dec.current
        rgb = np.ascontiguousarray(orient(self._frame_rgb(f), (self.info.rotation + rot) % 360, flip))
        t = (f.time or 0.0) - self.info.start_time
        note = (f"Frame {fmt_time(t)}. Saved adjustments apply to the whole video: the preview, "
                f"frame PNGs and every export.")
        if self.repair is not None and (rot, flip) != (self.rotation, self.flip):
            note += (" The frame is shown the way it was turned when you made them; "
                     "the rotation or flip you added since is applied after them.")
        dlg = AdjustmentsWindow(rgb, corrections, note, self)
        accepted = dlg.exec() == QDialog.Accepted
        result = dlg.result
        dlg.deleteLater()   # it holds the full-size frame and its render caches
        if accepted and result is not None:
            try:
                self._set_repair(RepairSettings(result, rot, flip))
            except Exception as e:  # noqa: BLE001 - adjustments that can't be computed: the earlier repair stays
                QMessageBox.critical(self, "Distortion repair",
                                     f"These adjustments can't be applied, so nothing was changed.\n\n"
                                     f"{type(e).__name__}: {e}")
                self.view.setFocus()
                return
            if self.repair is not None:
                self.status.showMessage("Distortion repair saved; the preview, frame PNGs and exports use it.", 6000)
            else:
                self.status.showMessage("Distortion repair is off: the saved adjustments change nothing.", 6000)
        self.view.setFocus()

    def clear_repair(self):
        self._set_repair(None)

    def _set_repair(self, settings: RepairSettings | None, show: bool = True):
        """show=False: the caller draws the frame itself afterwards (opening a video)."""
        state = None
        if settings is not None and self.info:
            state = RepairState.build(settings, self.info.width, self.info.height, self.info.rotation)
        self._use_repair(state, show)

    def _use_repair(self, state: RepairState | None, show: bool = True):
        """Take adjustments worked out for the open video into use."""
        if state is not None and state.pipeline.changes_nothing:
            state = None
        self.repair = state
        self.repair_label.setText("distortion repaired" if state else "")
        self.repair_label.setVisible(bool(state))
        self.repair_label.setToolTip(describe_repair(state.settings.corrections) if state else "")
        self.b_repair_clear.setEnabled(state is not None)
        self._end_key = None
        if show and self.dec is not None and self.dec.current is not None:
            self._show_current()   # the frame size can change (the repair's crop): the crop box refits
        self._crop_changed()

    def _repair_export(self) -> RepairExport | None:
        if self.repair is None or not self.info:
            return None
        return RepairExport(self.repair, self.rotation, self.flip, self.info.rotation,
                            (self.info.width, self.info.height))

    # --------------------------------------------------------------- defaults
    def edit_preferences(self, start_tab: int = 0):
        dlg = PreferencesDialog(self, start_tab)
        accepted = dlg.exec() == QDialog.Accepted
        light = dlg.rb_light.isChecked()
        dlg.deleteLater()
        if accepted:
            self._apply_ui_defaults()
            self._refresh_outdir_action()
            self.set_theme(theme.LIGHT if light else theme.DARK)
            self.status.showMessage("Preferences saved.", 4000)

    # ------------------------------------------------------------------ theme
    def set_theme(self, mode: str):
        """Switch Dark/Light live and remember it (Settings > Light mode, Preferences > Appearance)."""
        save_theme(mode)
        if self.a_light.isChecked() != (mode == theme.LIGHT):
            self.a_light.blockSignals(True)
            self.a_light.setChecked(mode == theme.LIGHT)
            self.a_light.blockSignals(False)
        if theme.mode() == mode:
            return
        theme.apply_mode(QApplication.instance(), mode)
        for b, icon in self._player_icons.items():
            self._set_player_icon(b, icon)
        self.brand_logo.setPixmap(theme.logo_pixmap(22))
        self.timeline.update()
        self.wave.update()
        self.view.update()
        self.end_view.update()

    def _apply_ui_defaults(self):
        """Push the stored crop-aspect and fixed-length defaults into the controls."""
        ui = load_ui_defaults()
        if ASPECT_PRESETS.get(ui.aspect) == "custom":
            self.aspect_edit.setText(ui.custom_aspect)
        # Saving Preferences puts the default aspect back: that refits a box already drawn, but
        # must not blow it up to the largest size the way a pick in the Aspect box does.
        self._aspect_pick_expands = False
        try:
            self.aspect_combo.setCurrentText(ui.aspect)
        finally:
            self._aspect_pick_expands = True
        if ASPECT_PRESETS.get(ui.aspect) == "custom":
            self._apply_aspect()
        self.fixed_unit = ui.fixed_unit
        self.fixed_seconds = ui.fixed_seconds
        self.fixed_frames = ui.fixed_frames
        self._fixed_wanted = (ui.fixed_seconds, ui.fixed_frames)
        self.len_sec.blockSignals(True)
        self.len_frames.blockSignals(True)
        self.len_sec.setValue(ui.fixed_seconds)
        self.len_frames.setValue(ui.fixed_frames)
        self.len_sec.blockSignals(False)
        self.len_frames.blockSignals(False)
        self._sync_length_boxes()   # (a frame model stays on, with its own count)
        self._fixed_length_changed()

    # ------------------------------------------------------------ last export
    def _note_export(self, path: str):
        self.last_export = path
        settings().setValue("last_export", path)
        self._refresh_last_export()

    def _refresh_last_export(self):
        ok = bool(self.last_export) and os.path.isfile(self.last_export)
        self.b_last.setEnabled(ok)
        self.a_last.setEnabled(ok)
        tip = f"Close the current video and open:\n{self.last_export}" if ok else "No export yet"
        self.b_last.setToolTip(tip)
        self.a_last.setToolTip(tip)

    def open_last_export(self):
        if not self.last_export or not os.path.isfile(self.last_export):
            self.status.showMessage("No exported file to open.", 4000)
            self._refresh_last_export()
            return
        if self.info:
            self.close_video()
        self.open_file(self.last_export)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [p for p in (u.toLocalFile() for u in e.mimeData().urls()) if p]   # (a web link has none)
        if len(paths) == 1 and not os.path.isdir(paths[0]):
            self.open_file(paths[0])
        elif paths:
            videos = Playlist.of_dropped(paths, OUTPUT_EXTS)
            if videos is None:
                self.status.showMessage("There is no video in the dropped folder.", 5000)
                return
            self.open_file(videos.first, videos)

    def open_dialog(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open video", "", DIALOG_FILTER)
        if p:
            self.open_file(p)

    def open_file(self, path: str, videos: Playlist | None = None):
        """Open a video. `videos`: the list that Next and Previous video go through from it (once it has opened);
        None: the videos of its folder."""
        if not path:
            return
        self._step, self._new_videos = None, videos
        self._start_open(path)

    def _start_open(self, path: str):
        self.stop()
        self.status.showMessage(f"Probing {os.path.basename(path)}…")
        self._set_enabled(False)
        # Earlier opens still probing lose; the open video's keyframe scan keeps going, so a file
        # that fails to open leaves it as it was.
        self._cancel_probes(keep=self._video_token)
        self._probe_token += 1
        self._opening = True
        t = ProbeThread(path, self._probe_token)
        t.done.connect(self._probed)
        t.failed.connect(self._probe_failed)
        t.keyframes.connect(self._keyframes_found)
        t.keyframes_failed.connect(self._keyframes_failed)
        t.finished.connect(self._probe_thread_finished)
        self._probe_thread = t
        self._probe_threads.append(t)  # a QThread dropped while running crashes the app
        t.start()

    def _cancel_probes(self, keep: int | None = None):
        for t in self._probe_threads:
            if keep is None or t.token != keep:
                t.cancel()

    def _probe_thread_finished(self):
        self._probe_threads = [t for t in self._probe_threads if t.isRunning()]

    def _probe_failed(self, msg: str, token: int):
        if token != self._probe_token:
            return  # another file was opened meanwhile
        self._open_failed("", msg)

    def _open_failed(self, path: str, msg: str):
        """The video that was open (if any) stays open and usable; its keyframe scan was left running."""
        self._opening = False
        self._cancel_probes(keep=self._video_token)   # (the failed file's own scan, if it started)
        dropped = self._new_videos
        if self._step is None and dropped is not None and dropped.dropped and dropped is not self._videos:
            # the first of several dropped files: the others follow, as in any step
            places = dropped.places(dropped.first)
            if len(places) > 1:
                self._step = VideoStep(1, dropped.locate(places, dropped.first), [])
        if self._step is not None:
            self._pass_over()
            return
        self._new_videos = None
        if self.info:
            self._set_enabled(True)
            self.status.showMessage(f"Could not open {os.path.basename(path)}" if path else "Could not open the file",
                                    6000)
        else:
            self.status.clearMessage()
        QMessageBox.critical(self, "Open failed", msg)

    def _probed(self, info: VideoInfo, token: int = 0):
        if token != self._probe_token:
            return  # a newer open (or close) wins over this slower probe
        self.stop()   # (Space pressed while it was probing must not carry over)
        dec = None
        try:
            dec = Decoder(info.path, info.keyframes)
            # The first seek is part of opening: raw .h264/.hevc streams can't seek at all.
            if dec.seek(info.start_time) is None:
                raise ValueError("no video frame could be decoded")
        except Exception as e:  # noqa: BLE001
            if dec is not None:
                dec.close()
            self._open_failed(info.path, f"{os.path.basename(info.path)} can't be opened for frame-accurate "
                                         f"editing: {e}\n\nA raw video stream (.h264, .hevc) can be put in an "
                                         f"MP4 or MKV first, e.g.  ffmpeg -i in.h264 -c copy out.mkv")
            return
        if self.info is not None:   # (else the last video was closed, and close_video took its setup)
            self._kept = self._current_setup()
        kept, self._kept = self._kept if self.a_keep.isChecked() else None, None
        if self.dec:
            self.dec.close()
        self.dec = dec
        self._close_end_view()   # (it reads the previous file; Fixed length is switched off below)
        self._video_token = token
        self._opening = False
        self._cancel_probes(keep=token)   # the previous video's scan, if it was still running
        self._restore_fixed_length()
        self.info = info
        self._join_forget()
        self._refresh_sound_action()
        self.rotation = 0
        self.flip = False
        # (the frame is drawn once, at the end: each of these drew the same first frame again)
        self._set_color(None, "", show=False)
        self._set_repair(None, show=False)
        self._update_rot_label()
        self.view.crop = None
        self.view._drag = None   # (a box still being dragged belonged to the previous video)
        if self.b_crop.isChecked():
            self.b_crop.setChecked(False)
        if self.b_fixed.isChecked():
            self.b_fixed.setChecked(False)
        self.clear_marks()
        self._audio_ok = False
        self.player.stop()
        # (cleared first: setting the URL that is already loaded reports no new media status, so
        # re-opening the same file left _audio_ok False and played it silently)
        self.player.setSource(QUrl())
        self.player.setSource(QUrl.fromLocalFile(info.path) if info.has_audio else QUrl())
        self.timeline.set_range(info.start_time, info.end_time)
        self.timeline.set_keyframes(info.keyframes)
        self._take_place()
        self._open_clip_list()   # (before the status line, which mentions a list that was not loaded)
        self._open_scenes()
        self._open_waveform()
        self._set_enabled(True)
        self._sync_length_boxes()
        self._show_current()
        self._kept_note = ""
        if kept is not None:
            self._apply_setup(kept)
        self._show_info_status("finding keyframes…")   # (last: a carried setup can have notes of its own)
        self.view.setFocus()

    def _current_setup(self) -> KeptSetup:
        """The crop and Fixed length as they are now. Taken from every video that is left: whether the next one
        gets them is decided when it opens."""
        if self.a_keep.isChecked():
            self._commit_typed()   # (otherwise a number that is still being typed is dropped, as ever)
        kept = KeptSetup(self.fixed)
        if self.view.crop_rect_int() is None:
            return kept
        turned = [what for what, on in (("rotated", self.rotation), ("flipped", self.flip),
                                        ("repaired", self.repair is not None)) if on]
        if turned:   # (the next video opens without them, and the box would lie over another part)
            kept.note = f"the crop was not carried over (the last video's picture was {' and '.join(turned)})"
            return kept
        kept.box, kept.frame, kept.aspect = QRectF(self.view.crop), self.view.frame_size, self.view.aspect
        if self.rb_scale.isChecked():   # (as typed: an export rounds an odd number down by itself)
            kept.out_size = (self.out_w.value(), self.out_h.value())
        kept.choice, kept.custom = self.aspect_combo.currentText(), self.aspect_edit.text()
        return kept

    def _apply_setup(self, kept: KeptSetup):
        """Give the video that was just opened (its first frame is drawn) the last one's crop and Fixed length."""
        self._kept_note = kept.note
        if kept.box is not None:
            frame = self.view.frame_size
            # (a locked box by its lock, not by its own pixels: scaled, it must have the output's shape)
            aspect = kept.out_size[0] / kept.out_size[1] if kept.out_size else kept.aspect
            box = carry_box(kept.box, kept.frame, frame, aspect)
            self.aspect_edit.setText(kept.custom)
            self._put_crop(box or QRectF(0, 0, *frame), kept.out_size, kept.choice, aspect)
            if box is None:
                self.view.reset_crop()
        if kept.fixed:
            self.b_fixed.setChecked(True)

    def _restore_fixed_length(self):
        """Back to the length the user chose (the last video may have shrunk it to fit)."""
        self.fixed_seconds, self.fixed_frames = self._fixed_wanted
        self.frame_model, self.model_frames = self._model_wanted
        self._fit_note = ""

    def _show_info_status(self, keyframes: str):
        info = self.info
        self._keyframes_note = keyframes
        # (a video reached by a step is not asked about, see _keyframes_found)
        joined = ("it looks like joined recordings, see File \u25b8 Make a fixed copy\u2026"
                  if self._stepped and self._join_wanted() else "")
        notes = [n for n in (self._skip_note, joined, self._clip_note, self._kept_note,
                             self._fit_note if self.fixed else "") if n]
        self.status.showMessage(
            f"{info.width}x{info.height}  {info.fps:.3f} fps  {info.codec}  "
            f"{keyframes}  audio: {info.audio_codec or 'none'}"
            + (f"   —   Note: {'; '.join(notes)}." if notes else ""))

    def _keyframes_found(self, kfs: list, dts: dict, token: int):
        # (by the video's token, not the newest open's: a file still probing may yet fail)
        if token != self._video_token or not self.info:
            return
        info, old_end = self.info, self.info.end_time
        info.set_keyframes(kfs, dts)
        if info.end_time != old_end:   # (the scan knows better where the last frame is)
            self.timeline.set_range(info.start_time, info.end_time)
            last = info.end_time if info.last_pts is None else info.last_pts
            if self.mark_out is not None and (abs(self.mark_out - old_end) < SCENE_EPS
                                              or self.mark_out >= last - SCENE_EPS):
                self.mark_out = info.end_time   # (set while the scan was still running)
            if self.fixed:
                self._commit_typed()            # (a length being typed right now counts)
                self._restore_fixed_length()    # (it may have been shrunk to fit the old length)
                self._sync_length_boxes()
                self._set_sel_start(self.sel_start, seek=False)
            self._show_current()
        if self.dec:
            self.dec.keyframes = kfs
        if self.end_dec:
            self.end_dec.keyframes = kfs
        self.timeline.set_keyframes(kfs)
        self._show_info_status(f"{len(kfs)} keyframes")
        self._set_keyframe_buttons(self.b_play.isEnabled())
        self._selection_changed()  # lossless export may be possible now
        self._update_keyframe_label()
        self._refresh_join_action()
        # (going through a folder the question would come up again and again: the status line has a note instead)
        if self._join_wanted() and self._join_plan_video != token and not self._stepped:
            self._join_read(explicit=False)

    def _keyframes_failed(self, msg: str, token: int):
        if token == self._video_token and self.info:
            last = msg.strip().splitlines()[-1] if msg.strip() else "scan failed"
            self._show_info_status(f"keyframes unknown ({last})")

    def close_video(self):
        """Unload the current video and return to the empty state."""
        self.stop()
        if self.info is not None:
            self._kept = self._current_setup()   # (for the next video, see _probed)
        self._cancel_probes()
        self._probe_token += 1  # a probe still running must not open its file afterwards
        self._opening = False
        self._step = self._new_videos = None   # (the list stays: Next goes on from the video that was closed)
        self._video_token = None
        if self.dec:
            self.dec.close()
            self.dec = self._shown_frame = None
        self._close_end_view()
        self.player.stop()
        self.player.setSource(QUrl())
        self._audio_ok = False
        self.info = None
        self._join_forget()
        self._refresh_sound_action()
        self.clips = None   # (a batch still exporting this video's clips keeps its own hold on them)
        self._refresh_clips()
        self._close_scenes()
        self._close_waveform()
        self.rotation = 0
        self.flip = False
        self._set_color(None, "")
        self._set_repair(None)
        self.mark_in = self.mark_out = None
        self.fixed = False
        for b in (self.b_crop, self.b_fixed):
            b.blockSignals(True)
            b.setChecked(False)
            b.blockSignals(False)
        self.view.clear()
        self.timeline.set_range(0.0, 1.0)
        self.timeline.set_keyframes([])
        self.timeline.set_marks(None, None)
        self.timeline.set_selection(None)
        self.timeline.set_position(0.0)
        self.time_label.setText("--:--:--.--- / --:--:--.---")
        self.frame_label.setText("")
        self.kf_label.setText("")
        self.kf_label.setStyleSheet("")
        self.rot_label.setText("")
        self.sel_label.setText("")
        self.sel_panel.setVisible(False)
        self.crop_label.setText("")
        self.in_label.setText("In: \u2014")
        self.out_label.setText("Out: \u2014")
        self.b_export.setEnabled(False)
        self.b_frames.setEnabled(False)
        self.b_export.setText("Export\u2026  [Ctrl+E]")
        self._set_enabled(False)
        self._crop_panel_enabled(False)
        self.setWindowTitle(theme.APP_NAME)
        self.status.clearMessage()

    # ------------------------------------------------- next and previous video
    # The list (playlist.py) is the folder of the file that was opened, or the files that were dropped together.
    # A step counts from the last one asked for, so three quick presses go three videos on although the first two
    # never finished opening. Until a video has opened, the one on screen stays, its keyframe scan included.
    def next_video(self):
        self._step_video(1)

    def prev_video(self):
        self._step_video(-1)

    def _stepping(self) -> Playlist:
        """The list a step goes through: that of the files dropped last while none of them has opened yet."""
        return self._new_videos or self._videos

    def _step_video(self, direction: int):
        if self._videos is None:
            self.status.showMessage("Still opening the video…" if self._opening else "Open a video first.", 4000)
            return
        step = self._step
        if self._opening and step is None:
            return   # (a file that was picked or dropped is on its way: a step must not throw it away)
        videos = self._stepping()
        places = videos.places(self.info.path if self.info else step.place.path if step else self._place.path)
        place = videos.step(places, step.place if step else self._place, direction)
        if place is None:
            which = "last" if direction > 0 else "first"
            self.status.showMessage(f"This is the {which} video of the dropped files." if videos.dropped
                                    else f"This is the {which} video in the folder.", 5000)
            return
        self._open_step(place, direction, step.skipped if step and step.direction == direction else [])

    def _open_step(self, place: Place, direction: int, skipped: list[str]):
        if self.info is not None and self._new_videos is None and path_key(self.info.path) in place.keys:
            # back at the open video before another one had opened: it simply stays
            self._skip_note = self._skipped_text(skipped)
            self._probe_token += 1
            self._cancel_probes(keep=self._video_token)
            self._opening, self._step = False, None
            self._set_enabled(True)
            self._show_info_status(self._keyframes_note)
            return
        self._step = VideoStep(direction, place, skipped)
        self._start_open(place.path)

    def _pass_over(self):
        """The file a step went to can't be opened: on to the one after it, or stay when there is none."""
        step = self._step
        skipped = step.skipped + [os.path.basename(step.place.path)]
        videos = self._stepping()
        places = videos.places(self.info.path if self.info else step.place.path)
        place = videos.step(places, step.place, step.direction)
        if place is not None:
            self._open_step(place, step.direction, skipped)
            return
        self._step = self._new_videos = None
        self._skip_note = self._skipped_text(skipped)   # (the keyframe message can replace the one below)
        if self.info:
            self._set_enabled(True)
        side, them = "after" if step.direction > 0 else "before", "it" if len(skipped) == 1 else "them"
        self.status.showMessage(f"{self._skipped_text(skipped)}, and there is no other video {side} {them}.", 10000)

    @staticmethod
    def _skipped_text(names: list[str]) -> str:
        if not names:
            return ""
        return f"{', '.join(names) if len(names) <= 3 else f'{len(names)} files'} could not be opened"

    def _take_place(self):
        """A video has just opened: where it stands in the list, and the window title that tells."""
        step, self._step = self._step, None
        videos, self._new_videos = self._new_videos, None
        self._stepped = step is not None
        self._skip_note = self._skipped_text(step.skipped) if step else ""
        path = self.info.path
        if step is None or videos is not None:
            self._videos = videos or Playlist(path)
        places = self._videos.places(path)
        self._place = self._videos.locate(places, path)
        i = self._videos.index(places, self._place)
        count = f"  ({i + 1} of {len(places)})" if i is not None and len(places) > 1 else ""
        self.setWindowTitle(f"{os.path.basename(path)}{count} — {theme.APP_NAME}")

    # ---------------------------------------------------------------- settings
    def _refresh_outdir_action(self):
        d = output_dir()
        self.a_outdir.setText(f"Output folder: {d}…" if d else "Output folder: (next to source video)…")

    def choose_output_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Default folder for clips and images",
                                             output_dir() or "")
        if d:
            settings().setValue("output_dir", d)
            self._refresh_outdir_action()

    def reset_output_dir(self):
        settings().remove("output_dir")
        self._refresh_outdir_action()

    def _effective_output_dir(self) -> str:
        d = output_dir()
        if d:
            return d
        if self.info:
            return os.path.dirname(os.path.abspath(self.info.path))
        return os.path.expanduser("~")

    def open_output_dir(self):
        os.startfile(self._effective_output_dir())

    # ---------------------------------------------------------------- rotation
    @property
    def total_rotation(self) -> int:
        return ((self.info.rotation if self.info else 0) + self.rotation) % 360

    def rotate(self):
        """Turn what is on screen 90 deg clockwise.

        Screen = H^flip o R(rotation). Composing a clockwise turn on the left gives
        R90 o H = H o R270, so with the mirror on the stored rotation goes backwards
        while the picture still turns clockwise on screen.
        """
        if not self.dec:
            return
        _, old_h = self.view.frame_size
        self.rotation = (self.rotation + (270 if self.flip else 90)) % 360
        self.view.rotate_crop_cw(old_h)
        self._update_rot_label()
        self._show_current()
        if self.view.crop is not None:   # (without a box nothing was turned)
            self._sync_aspect_combo_from_view()
        self._crop_changed()

    def flip_h(self):
        """Mirror what is on screen left-to-right."""
        if not self.dec:
            return
        self.flip = not self.flip
        self.view.flip_crop_h()
        self._update_rot_label()
        self._show_current()
        self._crop_changed()

    def _update_rot_label(self):
        parts = []
        if self.rotation:
            parts.append(f"+{self.rotation}°")
        if self.flip:
            parts.append("↔ mirrored")
        if self.info and self.info.rotation:
            parts.append(f"(source {self.info.rotation}°)")
        self.rot_label.setText(" ".join(parts))

    def _frame_rgb(self, f, width: int | None = None, height: int | None = None) -> np.ndarray:
        """A decoded frame as an RGB array (not rotated), optionally scaled, colour correction applied."""
        kw = {"format": "rgb24", **rgb_reformat_args(f)}
        if width and height:
            kw.update(width=width, height=height)
        rgb = f.reformat(**kw)
        plane = rgb.planes[0]
        buf = np.frombuffer(plane, dtype=np.uint8).reshape(rgb.height, plane.line_size)
        arr = buf[:, :rgb.width * 3].reshape(rgb.height, rgb.width, 3)
        if self.color_tables is not None:
            return apply_tables(arr, self.color_tables)
        return arr.copy()

    def _frame_image(self, f, width: int | None = None, height: int | None = None) -> QImage:
        """Convert a decoded frame to a QImage, optionally scaled, with rotation applied
        (and the distortion repair, when it is on: full quality when not scaled)."""
        if self.repair is not None:
            out = self.repair.screen_frame(self._frame_rgb(f, width, height), self.info.rotation,
                                           self.rotation, self.flip, full=not (width and height))
            h, w = out.shape[:2]
            return QImage(out.data, w, h, w * 3, QImage.Format_RGB888).copy()
        # The frame is converted straight to 32-bit BGRX, Qt's own RGB32 layout: an RGB888 image
        # was converted again by every QPixmap.fromImage (6-13 ms a frame at preview sizes). A
        # colour correction goes through the same layout (its tables in B, G, R order): the
        # rgb24 conversion it used was the slow one (1080p 8.4 -> 5.8 ms, 4K 21 -> 14 ms).
        kw = {"format": "bgra", **rgb_reformat_args(f)}
        if width and height:
            kw.update(width=width, height=height)
            if width <= f.width and height <= f.height and (width, height) != (f.width, f.height):
                # The on-screen preview, scaled down: an area filter is faster than the default
                # bilinear one (4K to 946x532: 7.9 -> 4.8 ms) and averages every source pixel.
                kw["interpolation"] = "AREA"
        rgb = f.reformat(**kw)
        plane = rgb.planes[0]
        # Wrap the plane's memory without copying it (no bytes(plane)); the one .copy() below
        # gives the QImage its own pixels before the frame is freed.
        buf = np.frombuffer(plane, dtype=np.uint8).reshape(rgb.height, plane.line_size)
        if self.color_tables is not None:
            buf = lut_bgra(buf, self.color_tables)
        img = QImage(buf.data, rgb.width, rgb.height, plane.line_size, QImage.Format_RGB32).copy()
        del rgb, plane, buf   # (turning the picture makes more full-size copies)
        rot = self.total_rotation
        if rot:
            img = img.transformed(QTransform().rotate(rot))
        if self.flip:
            # (flipped() came in Qt 6.9 and replaces mirrored(), which newer versions may drop)
            img = img.flipped(Qt.Horizontal) if hasattr(img, "flipped") else img.mirrored(True, False)
        return img

    def _rotated_frame_size(self) -> tuple[int, int]:
        """Full-resolution size of the frame as shown: the crop box works in these pixels."""
        if self.repair is not None:
            return self.repair.output_size(self.rotation, self.flip)
        w, h = self.info.width, self.info.height
        return (h, w) if self.total_rotation in (90, 270) else (w, h)

    # -------------------------------------------------------------------- crop
    def _crop_panel_enabled(self, on: bool):
        for w in (self.aspect_combo, self.aspect_edit, self.rb_native, self.rb_scale,
                  self.b_crop_reset):
            w.setEnabled(on)
        self.out_w.setEnabled(on and self.rb_scale.isChecked())
        self.out_h.setEnabled(on and self.rb_scale.isChecked())

    def _toggle_crop(self, on: bool):
        fresh = self.view.crop is None   # the first box on this video; a later one keeps the typed size
        self.view.set_crop_enabled(on)
        self._crop_panel_enabled(on)
        if on and fresh and self.rb_scale.isChecked():
            self._seed_out_size()
        self._crop_changed()

    def _current_aspect(self) -> float | None:
        """Aspect the crop box is locked to: output WxH when scaling, else the preset."""
        if self.rb_scale.isChecked():
            return self.out_w.value() / self.out_h.value()
        return self._preset_aspect()

    def _aspect_changed(self, key: str):
        self.aspect_edit.setVisible(ASPECT_PRESETS.get(key) == "custom")
        if ASPECT_PRESETS.get(key) == "custom" and not self.aspect_edit.text():
            self.aspect_edit.setFocus()
            return
        self._apply_aspect(expand=self._aspect_pick_expands)

    def _custom_aspect_entered(self):
        if not self.aspect_edit.isModified() and QApplication.focusWidget() not in (None, self.aspect_edit):
            return   # (Tab only passed through: applying the ratio again could move a typed output size)
        try:
            parse_aspect(self.aspect_edit.text())
        except ValueError:
            self.status.showMessage("Aspect must look like 16:9 or 1.78", 4000)
            return
        # Only a ratio that was typed is a pick. Enter on untouched text (the field also holds
        # text the app wrote: the rounded "1:2.333" after a rotation, the stored default) must
        # not grow a box sized by hand, and under "Scale to" the box's shape is no guide: it
        # follows the typed output size, which can differ from the ratio by a few pixels.
        typed = self.aspect_edit.isModified()
        self.aspect_edit.setModified(False)
        self._apply_aspect(expand=typed)

    def _apply_aspect(self, expand: bool = False):
        """Lock the crop box to the chosen shape. expand is for a ratio the user just picked in
        the Aspect box: the crop box then grows to the largest one of that shape (see
        VideoView.set_aspect) instead of keeping its width and shrinking."""
        a = self._current_aspect()
        if self.rb_scale.isChecked():
            preset = self._preset_aspect()
            if preset:
                # a new preset with scaling on: keep width, derive height
                self._block_out(True)
                self.out_h.setValue(even(self.out_w.value() / preset))
                self._block_out(False)
                a = self.out_w.value() / self.out_h.value()
        self.view.set_aspect(a, expand=expand)

    def _preset_aspect(self) -> float | None:
        v = ASPECT_PRESETS.get(self.aspect_combo.currentText())
        if v == "custom":
            try:
                return parse_aspect(self.aspect_edit.text())
            except ValueError:
                return None
        return v

    def _sync_aspect_combo_from_view(self):
        """After a rotation the locked aspect is inverted; reflect that in the combo. With "Scale to" on
        the view is locked to the output size's shape, not to the choice in the combo: that one is
        inverted itself then (Free stays Free)."""
        scaled = self.rb_scale.isChecked()
        if scaled:
            preset = self._preset_aspect()
            a = 1 / preset if preset else None
        else:
            a = self.view.aspect
        if a is not None:
            self.aspect_combo.blockSignals(True)
            for key, v in ASPECT_PRESETS.items():
                if isinstance(v, float) and abs(v - a) < 1e-3:
                    self.aspect_combo.setCurrentText(key)
                    self.aspect_edit.setVisible(False)
                    break
            else:
                self.aspect_combo.setCurrentText("Custom…")
                self.aspect_edit.setVisible(True)
                self.aspect_edit.setText(f"{a:.4g}:1" if a >= 1 else f"1:{1 / a:.4g}")
            self.aspect_combo.blockSignals(False)
        if scaled:
            self._block_out(True)
            w, h = self.out_w.value(), self.out_h.value()
            self.out_w.setValue(h)
            self.out_h.setValue(w)
            self._block_out(False)

    def _block_out(self, on: bool):
        self.out_w.blockSignals(on)
        self.out_h.blockSignals(on)

    def _seed_out_size(self):
        r = self.view.crop_rect_int()
        if r:
            self._block_out(True)
            self.out_w.setValue(r[2])
            self.out_h.setValue(r[3])
            self._block_out(False)

    def _scale_toggled(self, on: bool):
        self.out_w.setEnabled(on)
        self.out_h.setEnabled(on)
        if on:
            self._seed_out_size()
        self._apply_aspect()

    def _out_size_edited(self, which: str):
        preset = self._preset_aspect()
        if preset:
            self._block_out(True)
            if which == "w":
                self.out_h.setValue(even(self.out_w.value() / preset))
            else:
                self.out_w.setValue(even(self.out_h.value() * preset))
            self._block_out(False)
        self.view.set_aspect(self.out_w.value() / self.out_h.value())

    def _crop_changed(self):
        # The same box over the clip's last frame. Right after a rotation or a repair the end view
        # still shows the frame at its old size until its redraw (queued): the new box would be
        # drawn against the old frame, so it waits for that redraw, which mirrors the box itself.
        if self.end_dec is not None and self.end_view.frame_size == self.view.frame_size:
            self.end_view.mirror_crop(self.view)
        r = self.view.crop_rect_int()
        if not r:
            self.crop_label.setText("")
        else:
            txt = f"{r[2]}×{r[3]} at ({r[0]}, {r[1]})"
            if self.rb_scale.isChecked():
                txt += f"  →  {self.out_w.value()}×{self.out_h.value()}"
            self.crop_label.setText(txt)
        self._selection_changed()

    def _export_geometry(self):
        crop = self.view.crop_rect_int()
        out_size = None
        if crop and self.rb_scale.isChecked():
            out_size = (even(self.out_w.value()), even(self.out_h.value()))
        return crop, out_size

    def _put_crop(self, box: QRectF | None, out_size: tuple[int, int] | None = None, choice: str = "",
                  aspect: float | None = None):
        """Put a crop box and output size into the window exactly as they are, where a click on the same
        controls would refit the box or start from another size. The view must show the box's frame already.
        choice is the entry of the Aspect box and aspect the shape it stands for (with an output size the box
        is locked to that one's). None for the box: the crop is off, as when a video opens."""
        on = box is not None
        if on:
            self.aspect_combo.blockSignals(True)
            self.aspect_combo.setCurrentText(choice)
            self.aspect_combo.blockSignals(False)
            self.aspect_edit.setVisible(ASPECT_PRESETS.get(choice) == "custom")
            self.rb_scale.blockSignals(True)
            (self.rb_scale if out_size else self.rb_native).setChecked(True)
            self.rb_scale.blockSignals(False)
            if out_size:
                self._block_out(True)
                self.out_w.setValue(out_size[0])
                self.out_h.setValue(out_size[1])
                self._block_out(False)
                aspect = out_size[0] / out_size[1]
        self.b_crop.blockSignals(True)
        self.b_crop.setChecked(on)
        self.b_crop.blockSignals(False)
        self._crop_panel_enabled(on)
        self.view.put_crop(box, aspect if on else self.view.aspect)

    # ------------------------------------------------------------ fixed length
    def _model(self) -> FrameModel | None:
        """The video model the fixed length is counted for; None: the length is one of the source."""
        return model(self.frame_model)

    def _model_fps(self) -> str:
        return self._model().fps or self.custom_fps

    def _out_frames(self) -> tuple[str, int] | None:
        """(rate, exact frame count) an export of the selection has to have, or None."""
        return (self._model_fps(), self.model_frames) if self.fixed and self._model() is not None else None

    def _fixed_duration(self) -> float:
        if self._model() is not None:
            return seconds(self.model_frames, self._model_fps())
        if self.fixed_unit == "frames":
            return self.fixed_frames * self.info.frame_duration
        return self.fixed_seconds

    def _fixed_cut_length(self) -> float:
        """The length of a fixed-length clip as it is given to an export. With frame times in whole
        milliseconds it is 1 ms less, which keeps the frame after the clip out, but at least 2 ms past the
        last frame, for a length that holds only a sliver of it. Not for a video model: the export itself
        stops at the exact count."""
        length = self._fixed_duration()
        if self._model() is not None or not self._ms_times():
            return length
        fd = self.info.frame_duration
        return max(length, (self._fixed_nframes() - 1) * fd + min(0.0032, fd / 2)) - 0.001

    def _source_frames(self, n: int, fps: str) -> int:
        """How many of the video's own frames a clip of n frames at `fps` is made from."""
        return min(max(1, math.ceil(seconds(n, fps) * self.info.fps - 1e-6)), self._video_frames())

    def _fixed_nframes(self) -> int:
        """The fixed length in frames of the source video."""
        if self._model() is not None:
            return self._source_frames(self.model_frames, self._model_fps())
        if self.fixed_unit == "frames":
            return self.fixed_frames
        return max(1, math.ceil(self.fixed_seconds * self.info.fps - 1e-6))

    @property
    def sel_end(self) -> float:
        return self.sel_start + self._fixed_duration()

    @property
    def sel_last_frame(self) -> float:
        return self.sel_start + (self._fixed_nframes() - 1) * self.info.frame_duration

    def _snap(self, t: float) -> float:
        fd = self.info.frame_duration
        return self.info.start_time + round((t - self.info.start_time) / fd) * fd

    def _ms_times(self) -> bool:
        return bool(MS_CONTAINERS & set(self.info.container.split(",")))

    def _cut_time(self, t: float) -> float:
        """A time on the clip box's frame grid as it is given to a seek or an export. Matroska, WebM,
        FLV and WMV store frame times rounded to a millisecond, so the frame may be stamped just before
        its place on the grid and a seek or cut there would miss it. The millisecond at or before the
        grid time is never after the frame's stamp, also when the video's start is a rounded time."""
        if not self._ms_times():
            return t
        return math.floor(t * 1000 + 1e-3) / 1000

    def _commit_typed(self):
        """Take in a number that was typed but not confirmed with Enter: a click on a button doesn't
        take the focus from the box, which would go on showing a value that isn't used."""
        for sb in (self.len_sec, self.len_frames, self.out_w, self.out_h):
            sb.interpretText()   # (reports a change only when there is one)
        if self.frame_model == "custom":
            self._custom_rate_entered()

    def _sync_length_boxes(self):
        """Keep seconds and frames displays consistent with the authoritative value."""
        m = self._model()
        self.model_combo.setCurrentIndex(self.model_combo.findData(self.frame_model))
        self.model_rate.setVisible(self.frame_model == "custom")
        self.model_rate.setText(self.custom_fps)
        self.len_sec.blockSignals(True)
        self.len_frames.blockSignals(True)
        # For a model the boxes hold what is exported: milliseconds, as 81 frames at 16 fps are 5.063 s (with
        # a smaller top value, so that the box is no wider), and steps from one valid count to the next.
        self.len_sec.setDecimals(2 if m is None else 3)
        self.len_sec.setRange(*((0.01, 1e6) if m is None else (0.001, 99999.0)))
        self.len_sec.setSingleStep(0.5 if m is None else seconds(m.step, self._model_fps()))
        self.len_frames.setSingleStep(1 if m is None else m.step)
        self.len_frames.setMinimumWidth(0)
        self.len_frames.setSuffix(" frames")
        if m is not None:
            # The longer text must not make the window's smallest width larger (this row sets it). There is
            # room for it: the box is wide enough for eight digits.
            self.len_frames.setMinimumWidth(self.len_frames.sizeHint().width())
            self.len_frames.setSuffix(f" frames @ {rate_text(self._model_fps())}")
        if m is not None:
            self.len_frames.setValue(self.model_frames)
            self.len_sec.setValue(self._fixed_duration())
        elif not self.info:   # (only the box that counts can be told; the other is as good as any)
            self.len_frames.setValue(self.fixed_frames)
            self.len_sec.setValue(self.fixed_seconds)
        elif self.fixed_unit == "frames":
            self.len_frames.setValue(self.fixed_frames)
            self.len_sec.setValue(self.fixed_frames * self.info.frame_duration)
        else:
            self.len_sec.setValue(self.fixed_seconds)
            self.len_frames.setValue(self._fixed_nframes())
        self.len_sec.blockSignals(False)
        self.len_frames.blockSignals(False)

    def _set_model_frames(self, n: int):
        """A length was typed or stepped to while a model is on: the nearest count the model takes."""
        m = self._model()
        self.model_frames = min(snap(m, n), snap_down(m, MAX_MODEL_FRAMES))
        self._model_wanted = (self.frame_model, self.model_frames)
        self._model_changed()

    def _model_changed(self):
        """The model, its count or its rate is another one: remember it and show it."""
        save_frame_model(*self._model_wanted, self.custom_fps)
        self._fit_note = ""
        self._sync_length_boxes()
        self._fixed_length_changed()

    def _model_picked(self, index: int):
        """Frames for: count the fixed length for a video model, or ("Source video") the way it was before."""
        key, frames = self.model_combo.itemData(index), self._model_wanted[1]
        m = model(key)
        self._model_wanted = (key, frames if m is None else snap(m, frames))
        self._restore_fixed_length()
        self._model_changed()

    def _custom_rate_entered(self):
        try:
            fps = custom_rate(self.model_rate.text())
        except ValueError:
            self.status.showMessage("The frame rate must be from 1 to 1000, like 24 or 24000/1001.", 5000)
            self.model_rate.setText(self.custom_fps)   # (the rate that is used)
            return
        if fps == self.custom_fps:
            self.model_rate.setText(fps)
            return
        self.custom_fps = fps
        self._restore_fixed_length()   # (the count can fit at this rate)
        self._model_changed()

    def _fit_model(self):
        """The video is too short for the model's frame count: the longest one it holds, or no model when it
        holds none. For this video only, see _restore_fixed_length."""
        m, fps, n = self._model(), self._model_fps(), self.model_frames
        fits = frames_that_fit(m, fps, self.info.duration)
        if fits is not None and fits >= n:
            return
        if fits is None:
            self.frame_model = ""
            self._fit_note = (f"this video is too short for {m.label} ({m.minimum} frames at {rate_text(fps)} fps at "
                              f"least), so \"Frames for\" is off")
        else:
            self.model_frames = fits
            self._fit_note = (f"this video is too short for {n} frames at {rate_text(fps)} fps, so the clip "
                              f"length is {fits}")
        self._sync_length_boxes()
        self.status.showMessage(f"{self._fit_note[0].upper()}{self._fit_note[1:]}.", 8000)

    def _len_seconds_edited(self, v: float):
        if self._model() is not None:
            self._set_model_frames(round(v * Fraction(self._model_fps())))
            return
        self.fixed_unit = "seconds"
        self.fixed_seconds = v
        self._fixed_wanted = (v, self._fixed_wanted[1])
        self._sync_length_boxes()
        self._fixed_length_changed()

    def _len_frames_edited(self, v: int):
        if self._model() is not None:
            self._set_model_frames(v)
            return
        self.fixed_unit = "frames"
        self.fixed_frames = v
        self._fixed_wanted = (self._fixed_wanted[0], v)
        self._sync_length_boxes()
        self._fixed_length_changed()

    def _fixed_length_changed(self):
        if self.fixed and self.info:
            self._set_sel_start(self.sel_start, seek=False)

    def _toggle_fixed(self, on: bool):
        if on:
            self._commit_typed()   # (this also sets which of the two boxes counts)
        self.fixed = on
        if not self.info:
            return
        self.sel_panel.setVisible(on)
        if on:
            self.stop()
            self._open_end_view()
            self._set_sel_start(self.dec.time if self.dec else self.info.start_time, seek=True)
        else:
            self._close_end_view()
            self.timeline.set_selection(None)
            self.sel_label.setText("")
            self._selection_changed()

    # --- the second view: the clip's last frame (fixed-length mode only)
    def _open_end_view(self):
        self._close_end_view()
        try:
            self.end_dec = Decoder(self.info.path, self.info.keyframes)
        except Exception as e:  # noqa: BLE001  (the file was moved or locked since it was opened)
            self.status.showMessage(f"The clip's last frame can't be shown: {e}", 6000)
            return
        self.end_view.mirror_crop(self.view)
        self.end_view.setVisible(True)

    def _close_end_view(self):
        self._end_timer.stop()
        if self.end_dec is not None:
            self.end_dec.close()
            self.end_dec = None
        self._end_key = None
        self.end_view.setVisible(False)
        self.end_view.clear()
        self.end_view.set_caption("")

    def _end_wanted(self) -> tuple:
        """Everything the end view's picture depends on, apart from the colour match and the
        repair (those reset _end_key when they change): the frame, how it is turned, the size it
        is drawn at."""
        return (self._cut_time(self.sel_last_frame), self.rotation, self.flip,
                self.end_view.width(), self.end_view.height(), self.end_view.devicePixelRatioF())

    def _queue_end_view(self):
        """Bring the end view up to date once the event loop is idle. Cheap when nothing changed:
        _show_current calls this for every frame played. Deferred, so a drag of the clip box on
        the timeline moves the main view first and the end view follows between mouse moves."""
        if self.fixed and self.info and self.end_dec is not None and self._end_wanted() != self._end_key:
            self._end_timer.start()

    def _render_end_view(self):
        if not (self.fixed and self.info and self.end_dec is not None):
            return
        key = self._end_wanted()
        t = key[0]
        # Like the main view: while the mouse drags the timeline, video whose exact seeks are slow
        # (4K) shows the keyframe before the frame; _scrub_finished asks again for the exact one.
        try:
            if self._scrubbing():
                f, exact = self.end_dec.scrub(t)
            else:
                f, exact = self.end_dec.seek(t), True
        except Exception:  # noqa: BLE001  (a damaged stretch of the file, or it was removed)
            f, exact = None, True
        if f is None:
            # Keep what is shown and remember the request as answered: _show_current asks again
            # for every frame played, and a seek that fails must not be retried for each of them.
            self.end_view.set_caption("The clip's last frame can't be decoded")
            self._end_key = key
            return
        self._render_frame(self.end_view, f)
        self.end_view.mirror_crop(self.view)
        info = self.info
        ft = f.time if f.time is not None else t
        self.end_view.set_caption(f"Last frame of clip   {fmt_time(ft - info.start_time)}   "
                                  f"frame {round((ft - info.start_time) * info.fps)}")
        self._end_key = key if exact else None

    # --- moving the selection box (fixed-length mode only)
    def sel_move_frames(self, n: int):
        if self.fixed and self.info:
            self._set_sel_start(self.sel_start + n * self.info.frame_duration, seek=True)

    def sel_move_keyframe(self, direction: int):
        if not (self.fixed and self.info):
            return
        info = self.info
        if not self._keyframes_known():
            return
        # (With a variable frame rate the box's place on the frame grid can be a bit before or after the
        # keyframe it was moved to: go on to one that really moves it.)
        if direction > 0:
            k = info.next_keyframe(self.sel_start)
            while k is not None and self._snap(k) <= self.sel_start + 1e-6:
                k = info.next_keyframe(k)
        else:
            k = info.prev_keyframe(self.sel_start)
            while k is not None and self._snap(k) >= self.sel_start - 1e-6:
                k = info.prev_keyframe(k)
        if k is None:
            k = info.end_time if direction > 0 else info.start_time
        self._set_sel_start(k, seek=True)

    def sel_start_here(self):
        """Start the clip at the current frame (same as Mark In in fixed-length mode)."""
        if not (self.fixed and self.dec):
            return
        self._set_sel_start(self.dec.time, seek=False)
        # If the clip had to be clamped at the end of the video the playhead may now
        # sit past the clip; bring it back inside.
        if self.dec.time > self.sel_last_frame + self.info.frame_duration * 0.25:
            self.seek_to(self.sel_start)

    def playhead_to_sel_start(self):
        if self.fixed and self.dec:
            self.seek_to(self.sel_start)

    def sel_next_clip(self):
        """Advance the clip to begin on the first frame the current clip does not include."""
        if not (self.fixed and self.info):
            return
        self._commit_typed()
        info = self.info
        nxt = self.sel_start + self._fixed_nframes() * info.frame_duration
        # (in whole frames, as _set_sel_start clamps it)
        last_possible = info.start_time + max(0, self._video_frames() - self._fixed_nframes()) * info.frame_duration
        if nxt > last_possible + info.frame_duration * 0.25:
            self.status.showMessage("No room for another full clip; moved to the end of the video.", 5000)
        self._set_sel_start(nxt, seek=True)

    def sel_to_start(self):
        if self.fixed and self.info:
            self._set_sel_start(self.info.start_time, seek=True)

    def sel_to_end(self):
        if self.fixed and self.info:
            self._set_sel_start(self.info.end_time, seek=True)

    def _video_frames(self) -> int:
        """Frames in the video, from its duration (ffprobe's 6 decimals can land a hair short of
        a whole frame: 10.009999 s at 29.97 fps is 300 frames, not 299; Matroska keeps milliseconds:
        3.333 s at 30 fps is 100 frames)."""
        fps = self.info.fps
        return max(1, int(self.info.duration * fps + min(0.0011 * fps, 0.25) + 1e-3))

    def _box_start(self, t: float) -> float:
        """Where the fixed-length box starts when it is asked to start at t: on the frame grid, inside the video."""
        # The latest start whose last frame is still in the video, in whole frames. (Snapping
        # end - length to the nearest frame could start a frame late: one frame short at the end.)
        info = self.info
        last = info.start_time + max(0, self._video_frames() - self._fixed_nframes()) * info.frame_duration
        return max(info.start_time, min(self._snap(t), last))

    def _set_sel_start(self, t: float, seek: bool):
        info = self.info
        if self._model() is not None:
            self._fit_model()   # (can turn it off, and then the length is the user's own)
        if self._model() is None and self._fixed_duration() > info.duration:
            # clip longer than the video: shrink to fit (this video only, see _restore_fixed_length)
            if self.fixed_unit == "frames":
                self.fixed_frames = self._video_frames()
            else:
                # Rounded down to what the box can show, if that still holds every frame. (Rounded to
                # the nearest it could be longer than the video, one frame more than there are.)
                n = self._video_frames()
                self.fixed_seconds = math.floor(info.duration * 100 + 1e-6) / 100
                if self._fixed_nframes() != n or self.fixed_seconds <= 0:
                    self.fixed_seconds = min(n * info.frame_duration, info.duration)
            self._sync_length_boxes()
        self.sel_start = self._box_start(t)
        self.timeline.set_selection((self.sel_start, self.sel_end))
        self.sel_label.setText(
            f"{fmt_time(self.sel_start - info.start_time)} → {fmt_time(self.sel_end - info.start_time)}")
        self._selection_changed()
        # (while a loop plays it goes on, in the box where it is now: the next tick sees to that)
        if seek and self.dec and not (self.play_timer.isActive() and self.b_loop.isChecked()):
            self.stop()
            self._seek_and_show(self._cut_time(self.sel_start))
        self._queue_end_view()

    def _move_selection(self, start: float):
        if self.fixed and self.info:
            self._set_sel_start(start, seek=True)

    def _clamp_to_selection(self, t: float) -> float:
        return max(self._cut_time(self.sel_start), min(t, self._cut_time(self.sel_last_frame)))

    def _at_selection_end(self) -> bool:
        # (not from sel_end: a length that isn't whole source frames can hold only a sliver of the last one)
        return self.dec.time >= self.sel_last_frame - self.info.frame_duration * 0.25

    # ------------------------------------------------------------- display
    def _show_current(self):
        if not self.dec or self.dec.current is None:
            return
        f = self.dec.current
        self._render_frame(self.view, f)
        self._queue_end_view()   # (rotation, flip, colour or repair changed: its picture too)

        t = f.time or 0.0
        info = self.info
        self.timeline.set_position(t)
        self.time_label.setText(f"{fmt_time(t - info.start_time)} / {fmt_time(info.duration)}")
        self.frame_label.setText(f"  frame {round((t - info.start_time) * info.fps)}")
        self._update_keyframe_label()
        self._shown_frame = f

    def _render_frame(self, view: VideoView, f):
        """Draw a decoded frame in a view, scaled for the view's size."""
        # Scale in the decoder (swscale) so we never push huge RGB buffers to Qt. The target is
        # in device pixels, so the picture stays sharp with display scaling above 100%.
        dpr = view.devicePixelRatioF()
        turned = self.total_rotation in (90, 270)
        fw, fh = self._rotated_frame_size()
        if self.repair is None:
            # Exactly the size the view paints it at (it was rounded down to even sizes, and
            # Qt stretched 946x532 over 948x533, slightly blurred, at every paint). Never larger
            # than the frame: a view bigger than the video is filled by the paint instead.
            w, h = view.paint_size(fw, fh)
            if turned:
                w, h = h, w
            if w <= f.width and h <= f.height:
                view.set_frame(self._frame_image(f, w, h), fw, fh)
                return
        vw, vh = max(view.width(), 64) * dpr, max(view.height(), 64) * dpr
        if turned:
            vw, vh = vh, vw
        scale = min(vw / f.width, vh / f.height, 1.0)
        w, h = max(int(f.width * scale) & ~1, 2), max(int(f.height * scale) & ~1, 2)
        view.set_frame(self._frame_image(f, w, h), fw, fh)

    def _update_keyframe_label(self):
        f = self.dec.current if self.dec else None
        if f is None or not self.info:
            return
        on_kf = bool(f.key_frame) or self.info.is_keyframe_time(f.time or 0.0)
        if self.kf_label.text() != ("  ● keyframe" if on_kf else ""):
            # (only on a change: a style sheet re-polishes the label, and this runs per frame)
            self.kf_label.setText("  ● keyframe" if on_kf else "")
            self.kf_label.setStyleSheet(f"color:{theme.ACCENT_TEXT};font-weight:bold" if on_kf else "")

    # ------------------------------------------------------------ playback
    def _read_failed(self, e: Exception):
        self.stop()
        if self.dec is not None and self.dec.current is not None and self.dec.current is not self._shown_frame:
            self._show_current()   # (the read got part of the way: marks go by the frame the decoder holds)
        self.status.showMessage(f"The video can't be read ({e}). Is its drive or network folder still there?", 10000)

    def _read_again(self):
        """After a failed read, start afresh at the frame on screen (raises again while the file is gone). Without
        it the failure would look like the end of the video."""
        if self.dec.failed:
            self.dec.seek(self.dec.time)

    @reads_video
    def toggle_play(self):
        if not self.dec:
            return
        if self.play_timer.isActive():
            self.stop()
            return
        self._read_again()
        loop = self._loop_range()
        if loop is not None:
            nxt = self.dec.next_time()
            if self._outside(loop) or nxt is None or nxt > loop.last or self._on_last_frame():
                self.dec.seek(loop.start)
                self._show_current()
        elif self.fixed:
            eps = self.info.frame_duration * 0.25
            if self.dec.time < self.sel_start - eps or self._at_selection_end() or self._on_last_frame():
                self.dec.seek(self._cut_time(self.sel_start))
                self._show_current()
        elif self._on_last_frame():
            # on the last frame: play from the start (fixed-length mode replays the clip the same way)
            self.dec.seek(self.info.start_time)
            self._show_current()
        self._start_clock(self.dec.time)
        # tick at twice the frame rate so frames land close to the audio clock
        self.play_timer.start(max(int(500 / self.info.fps), 4))
        self._set_player_icon(self.b_play, QStyle.SP_MediaPause)
        self.b_play.setAccessibleName("Pause")

    def stop(self):
        self.play_timer.stop()
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        self._set_player_icon(self.b_play, QStyle.SP_MediaPlay)
        self.b_play.setAccessibleName("Play")

    # --- audio / clock
    def _audio_status(self, st):
        if st in (QMediaPlayer.LoadedMedia, QMediaPlayer.BufferedMedia, QMediaPlayer.BufferingMedia):
            self._audio_ok = True
        elif st in (QMediaPlayer.InvalidMedia, QMediaPlayer.NoMedia):
            self._audio_ok = False

    def _audio_failed(self, msg: str):
        self._audio_ok = False
        self.status.showMessage(f"Audio unavailable: {msg}", 6000)

    def _set_muted(self, on: bool):
        self.audio_out.setMuted(on)
        settings().setValue("muted", on)
        self._update_mute_icon()

    def _update_mute_icon(self):
        self._set_player_icon(self.b_mute,
                              QStyle.SP_MediaVolumeMuted if self.b_mute.isChecked() else QStyle.SP_MediaVolume)

    def _set_player_icon(self, b: QPushButton, icon: QStyle.StandardPixmap):
        self._player_icons[b] = icon
        b.setIcon(theme.tinted_icon(self.style().standardIcon(icon)))

    def _set_volume(self, v: int):
        self.audio_out.setVolume(v / 100)
        settings().setValue("volume", v)

    def _start_clock(self, t: float):
        """Begin playback timing at absolute pts t."""
        self._wall_origin = t
        self._wall_lag = 0.0
        self._wall.start()
        self._audio_step = None
        self._audio_landed = False
        self._audio_stale = set()
        self._audio_before = None
        if self._audio_ok:
            before = self.player.position()
            self.player.setPosition(int(max(t - self.info.fmt_start_time, 0.0) * 1000))
            self.player.play()
            self._audio_stale = {ms for ms in (before, self.player.position())
                                 if abs(ms / 1000 + self.info.fmt_start_time - t) > self.AUDIO_NEAR}
            if before in self._audio_stale:
                self._audio_before = before / 1000 + self.info.fmt_start_time

    AUDIO_STEP_MAX_MS = 120   # never run on past the last position update by more than this
    AUDIO_NEAR = 0.05         # seconds a position may be off the place playback was started at
    AUDIO_LEAD = 0.3          # ... and how far ahead of it one still counts that is clearly not from before
    AUDIO_WAIT = 1.0          # seconds to wait for the player to get there

    def _landed(self, ms: int, wall: float) -> bool:
        """This position (ms) is one of the playback started `wall` seconds ago, not of the one before it."""
        at = ms / 1000 + self.info.fmt_start_time
        if ms in self._audio_stale or at < self._wall_origin - self.AUDIO_NEAR:
            return False

        def off(start: float) -> float:   # how far from anything a playback begun there can have reached by now
            return max(start - at, at - (start + wall), 0.0)
        lead = off(self._wall_origin)
        if lead <= self.AUDIO_NEAR:
            return True
        # A player can start a little ahead of the place it was asked for, and stay there. Waiting for it to
        # come nearer would hold the picture for nothing.
        return ((lead <= self.AUDIO_LEAD or wall >= self.AUDIO_WAIT)
                and (self._audio_before is None or lead < off(self._audio_before)))

    def _clock(self) -> float:
        """Current playback time in absolute pts seconds (audio clock when available).

        The player reports its position in steps of about 50 ms; frames shown only on those steps
        move at 20 Hz. So the clock is the last step plus the wall time since it, capped."""
        origin, wall = self._wall_origin, self._wall.elapsed() / 1000
        if self._audio_ok and self.player.playbackState() == QMediaPlayer.PlayingState:
            ms, now = self.player.position(), self._wall.elapsed()
            if self._audio_step is None or ms != self._audio_step[0]:
                self._audio_step = (ms, now)
            if not self._audio_landed:
                # Until the player's seek lands, its position may still be the one from before, lower or higher
                # (the end of the loop it is to play again).
                self._audio_landed = self._landed(ms, wall)
            if self._audio_landed:
                since = min(now - self._audio_step[1], self.AUDIO_STEP_MAX_MS)
                pos = max((ms + since) / 1000 + self.info.fmt_start_time, origin)
                self._wall_lag = origin + wall - pos
                return pos
            if wall < self.AUDIO_WAIT:   # hold (after that the wall clock goes on from here)
                self._wall_lag = wall
                return origin
        # (where the sound ends before the picture, on from where it was: no frame is skipped or cut short)
        return origin + wall - self._wall_lag

    # --- loop
    LOOP_HOLD_MAX = 10.0   # seconds the video's last frame is held at most, however long the file says it is

    def _loop_range(self) -> LoopRange | None:
        """What is played over and over, as it is selected now; None with Loop off."""
        if not self.b_loop.isChecked():
            return None
        info, fd = self.info, self.info.frame_duration
        if self.fixed:
            last = self.sel_last_frame
            return LoopRange(self._cut_time(self.sel_start), last + fd * 0.25, last + fd)
        start, end = self._export_range() or (info.start_time, info.end_time)
        # (to the end: every frame there is, whatever the file says about its length)
        return LoopRange(start, math.inf if self.mark_out is None else end - SCENE_EPS, end)

    def _outside(self, loop: LoopRange) -> bool:
        return not loop.start - SCENE_EPS <= self.dec.time <= loop.last

    def _loop_over(self, loop: LoopRange, now: float, nxt: float | None) -> bool:
        """The range's last frame is on screen, and has been for its time. (nxt: the time of the frame after it)"""
        if nxt is not None:
            return nxt > loop.last and now >= loop.end - 1e-6
        # The video's last frame: it can be held longer than the others, but a damaged file can also say that
        # it goes on for an hour.
        t = self.dec.time
        return now >= min(max(loop.end, t + self.info.frame_duration), t + self.LOOP_HOLD_MAX) - 1e-6

    def _loop_again(self, loop: LoopRange):
        """Back to the first frame of the range, and on from there. (Or the end of playback: a single frame is
        not played over and over, and a damaged file may have none there.)"""
        before = self.dec.time
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()   # (no sound from after the range while the decoder seeks)
        self.dec.seek(loop.start)
        self._show_current()
        if self.dec.time == before or self._outside(loop):
            self.stop()
            return
        self._start_clock(self.dec.time)

    @reads_video
    def _play_tick(self):
        info = self.info
        fd = info.frame_duration
        loop = self._loop_range()   # (read every time: the marks and the clip box can change meanwhile)
        if loop is not None and self._outside(loop):
            self._loop_again(loop)
            return
        now = self._clock()
        target = min(now, self.sel_last_frame) if self.fixed else now
        latest = target + fd * 0.25   # the time of the last frame to show now
        if loop is not None:
            target, latest = min(target, loop.last), min(latest, loop.last)
        moved = False
        # A frame stays on screen until the next one's own time (they can be seconds apart in
        # variable-frame-rate video), not for one average frame.
        nxt = self.dec.next_time()
        # Far behind (slow decode or a stall): jump instead of stepping through everything.
        if target - self.dec.time > 1.0 and nxt is not None and nxt <= target:
            self.dec.seek(target)
            if self.dec.time > (target + fd * 1.5 if loop is None else min(target + fd * 1.5, loop.last)):
                self.dec.step_back()   # (into a gap: the frame before it is the one still shown)
            moved = True
            nxt = self.dec.next_time()
        steps = 0
        while nxt is not None and nxt <= latest and steps < 12:
            self.dec.step_forward()
            steps += 1
            moved = True
            nxt = self.dec.next_time()
        if loop is not None:
            if moved:   # (also when it is late: the last frame is seen before the first one comes again)
                self._show_current()
            elif self._loop_over(loop, now, nxt):
                self._loop_again(loop)
            return
        if nxt is None and self.dec.time + fd <= latest:
            self.stop()
        if moved:
            self._show_current()
        if self.fixed and now >= self.sel_last_frame + fd * 0.75:
            self.stop()

    def seek_to(self, t: float):
        if not self.dec:
            return
        self.stop()
        if self.fixed:
            t = self._clamp_to_selection(t)
        self._seek_and_show(t)

    @reads_video
    def _seek_and_show(self, t: float):
        """Seek, and draw the frame unless it is the one on screen already (mouse moves within one
        frame's width on the timeline)."""
        self._decoder_seek(t)
        # Not "did the decoder move": a seek that failed on the way moved it without a drawing.
        if self.dec.current is not self._shown_frame:
            self._show_current()

    def _decoder_seek(self, t: float):
        """Seek for the timeline. While the mouse drags it, video whose exact seeks are slow (4K)
        shows the keyframe at or before t; the exact frame follows when the mouse is released."""
        if self._scrubbing():
            _, exact = self.dec.scrub(t)
            self._scrub_t = None if exact else t
        else:
            self._scrub_t = None
            self.dec.seek(t)

    def _scrubbing(self) -> bool:
        """The mouse is dragging the playhead on the timeline or the sound strip."""
        return self.timeline.scrubbing or self.wave.scrubbing

    @reads_video
    def _scrub_finished(self):
        t, self._scrub_t = self._scrub_t, None
        if t is not None and self.dec:
            self.dec.seek(t)
            self._show_current()
        self._queue_end_view()   # (the exact last frame, if the drag left a keyframe there)

    @reads_video
    def step_forward(self):
        if not self.dec:
            return
        self.stop()
        self._read_again()
        if self.fixed:
            if self.dec.time < self.sel_start - self.info.frame_duration * 0.25:
                self.seek_to(self.sel_start)
                return
            if self._at_selection_end():
                return
        if self.dec.step_forward() is not None:
            self._show_current()

    @reads_video
    def step_back(self):
        if not self.dec:
            return
        self.stop()
        self._read_again()
        if self.fixed:
            if self.dec.time <= self.sel_start + self.info.frame_duration * 0.25:
                return
            if self.dec.time > self.sel_last_frame + self.info.frame_duration * 0.25:
                self.seek_to(self.sel_last_frame)
                return
        self.dec.step_back()
        self._show_current()

    def next_keyframe(self):
        if not self.dec or not self._keyframes_known():
            return
        k = self.info.next_keyframe(self.dec.time)
        if self.fixed:
            eps = self.info.frame_duration * 0.25
            if k is None or k > self.sel_last_frame + eps:
                self.seek_to(self.sel_last_frame)
                return
        if k is not None:
            self.seek_to(k)

    def prev_keyframe(self):
        if not self.dec or not self._keyframes_known():
            return
        k = self.info.prev_keyframe(self.dec.time)
        if self.fixed:
            eps = self.info.frame_duration * 0.25
            if k is None or k < self.sel_start - eps:
                self.seek_to(self.sel_start)
                return
        self.seek_to(k if k is not None else self.info.start_time)

    def go_start(self):
        if self.dec:
            self.seek_to(self.sel_start if self.fixed else self.info.start_time)

    @reads_video
    def go_end(self):
        if not self.dec:
            return
        self.stop()
        if self.fixed:
            self.seek_to(self.sel_last_frame)
            return
        self.dec.seek_last(self.info.end_time)
        self._show_current()

    # --------------------------------------------------------------- marks
    def _on_last_frame(self) -> bool:
        """The playhead stands on the video's last frame. Not measured from the end of the video: the
        last frame can be held longer than the others, and an FLV's sound can outlast its picture."""
        last = self.info.last_pts
        return (last is not None and self.dec.time >= last - SCENE_EPS) or not self.dec.has_next()

    def set_in(self):
        if not self.dec:
            return
        if self.fixed:
            self._set_sel_start(self.dec.time, seek=False)
            return
        self.mark_in = self.dec.time
        if self.mark_out is not None and self.mark_out <= self.mark_in:
            self.mark_out = None
        self._selection_changed()

    @reads_video
    def set_out(self):
        if not self.dec:
            return
        self._read_again()
        t = self.dec.time
        if self.fixed:
            # Out is exclusive: the selection's last frame is the one before the current frame.
            # Counted in whole frames, so a length that isn't (2.01 s at 30 fps = 61 frames)
            # doesn't take the current frame in.
            fd = self.info.frame_duration
            end = t + fd if self._on_last_frame() else t
            self._set_sel_start(end - self._fixed_nframes() * fd, seek=False)
            return
        # Marking Out on the very last frame means "through the end of the video".
        out = self.info.end_time if self._on_last_frame() else t
        if out <= self.info.start_time + SCENE_EPS:
            # (an empty range counted as nothing marked: Quick export wrote the whole video)
            self.status.showMessage("Out is exclusive: nothing lies before the first frame.", 5000)
            return
        self.mark_out = out
        if self.mark_in is not None and self.mark_in >= self.mark_out:
            self.mark_in = None
        self._selection_changed()

    def clear_marks(self):
        self.mark_in = self.mark_out = None
        self._selection_changed()

    def _export_range(self) -> tuple[float, float] | None:
        info = self.info
        if not info:
            return None
        if self.fixed:
            return self._box_range(self.sel_start)
        if self.mark_in is None and self.mark_out is None:
            return None
        # A lone In runs to the end and a lone Out from the start, as the timeline shades them.
        a = self.mark_in if self.mark_in is not None else info.start_time
        b = self.mark_out if self.mark_out is not None else info.end_time
        return (a, b) if b > a else None

    def _box_range(self, sel_start: float) -> tuple[float, float]:
        """The range an export of the fixed-length box takes when the box starts here (on its frame grid)."""
        if not self._ms_times():
            return sel_start, sel_start + self._fixed_duration()
        # ffmpeg counts the length from the stamp of the first frame, and the frame after the clip can
        # be stamped up to 1 ms closer to it than on the grid, see _fixed_cut_length(). A keyframe is
        # known to the microsecond, and a lossless cut has to start exactly on it.
        start = self._cut_time(sel_start)
        k = self.info.keyframe_at(start)
        if k is not None:
            start = k
        return start, start + self._fixed_cut_length()

    def _png_range(self, start: float, n: int, fps: str) -> tuple[float, float]:
        """The range for PNG frames of a clip of n frames at a model's rate. They are the source's own frames,
        all that the clip is made from, so nothing stops them at a count: the range must hold no more."""
        length = self._source_frames(n, fps) * self.info.frame_duration
        return start, start + length - (0.001 if self._ms_times() else 0.0)

    def _cuts_losslessly(self, rng: tuple[float, float], count: bool = True) -> bool:
        """A stream copy can cut exactly this range, with the current rotation (and has the frame count a
        video model takes, when it is for one; not looked at without `count`)."""
        info, exact = self.info, self._out_frames() if count else None
        return (lossless_start_ok(info, rng[0]) and lossless_end_ok(info, rng[1])
                and (not self.rotation or lossless_can_rotate(info))
                and (exact is None or exact_lossless_ok(info, *rng, exact[0])))

    def _lossless_possible(self, count: bool = True) -> bool:
        rng = self._export_range()
        if (not rng or not self.info or self.view.crop_rect_int() or self.flip or self.color_tables is not None
                or self.repair is not None):
            return False
        return self._cuts_losslessly(rng, count)

    def _selection_changed(self):
        self.timeline.set_marks(self.mark_in, self.mark_out)
        info = self.info

        def lab(name, t):
            if t is None or not info:
                return f"{name}: —"
            ok = lossless_start_ok(info, t) if name == "In" else lossless_end_ok(info, t)
            return f"{name}: {fmt_time(t - info.start_time)} {'● K' if ok else '(not keyframe)'}"

        self.in_label.setText(lab("In", self.mark_in))
        self.out_label.setText(lab("Out", self.mark_out))
        ready = self._export_range() is not None
        self.b_export.setEnabled(ready and not self.batch.running)
        self.b_frames.setEnabled(ready)   # (a run in progress is refused with a message, as Quick export is)
        if ready:
            self.b_export.setText("Export (lossless)…  [Ctrl+E]" if self._lossless_possible()
                                  else "Export (NVENC)…  [Ctrl+E]")
        else:
            self.b_export.setText("Export…  [Ctrl+E]")

    # ---------------------------------------------------------------- snapshot
    def save_frame(self):
        """Write the current frame straight to the output folder, honoring rotation and crop."""
        if not self.dec or self.dec.current is None:
            return
        f = self.dec.current
        img = self._frame_image(f)
        crop, out_size = self._export_geometry()
        if crop:
            size = self._rotated_frame_size()   # (the box is in these pixels; a recording can change size halfway)
            if (img.width(), img.height()) != tuple(size):
                img = img.scaled(*size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            img = img.copy(QRect(*crop))
            if out_size:
                img = img.scaled(out_size[0], out_size[1], Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        stem = os.path.splitext(os.path.basename(self.info.path))[0]
        t = (f.time or 0.0) - self.info.start_time
        frame_no = round(t * self.info.fps)
        tags = ("_repair" if self.repair is not None else "") + ("_crop" if crop else "")
        name = f"{stem}_{fmt_time(t).replace(':', '-')}_f{frame_no}{tags}.png"
        # (names being written count as taken, so pressing S twice can't give one name twice)
        path = unique_path(os.path.join(self._effective_output_dir(), name), taken=self._saving)
        # PNG compression of a 4K frame takes seconds: it runs in the background, the UI stays live.
        self._saving.add(path)
        self.status.showMessage(f"Saving frame: {path}…")
        th = threading.Thread(target=lambda: self._frame_saved.emit(path, save_png(img, path)),
                              name="save-frame", daemon=True)
        self._save_threads = [x for x in self._save_threads if x.is_alive()] + [th]
        th.start()

    def _frame_save_done(self, path: str, ok: bool):
        self._saving.discard(path)
        if ok:
            self.status.showMessage(f"Saved frame: {path}", 6000)
        else:
            QMessageBox.critical(self, "Save frame", f"Could not write:\n{path}")

    # -------------------------------------------------------------- export
    def _source_changed(self, title: str) -> bool:
        """The file on disk is not the one that was opened (replaced, or still being recorded), and the user
        would rather not export from it."""
        if self.clips is None or self.clips.stamp is None or self.clips.matches_file():
            return False
        info = self.info
        answer = QMessageBox.question(self, title, "The video file was changed or replaced since it was opened, so the "
                                      "clip may not hold what the preview shows.\n\nExport anyway?",
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        # (another video can finish opening behind the question: the marks read before it are not that one's)
        return answer != QMessageBox.Yes or self.info is not info

    def quick_export(self):
        """Export the selection (or the whole video) with the default settings, no dialog."""
        if not self.info or self.quick_job is not None:
            return
        if self._frames_blocked("Quick export"):
            return
        self.stop()
        self._commit_typed()
        rng = self._export_range()
        whole = rng is None
        if whole:
            rng = (self.info.start_time, self.info.end_time)
        crop, out_size = self._export_geometry()
        try:
            lut = self._lut_for_export()
        except OSError as e:
            self._lut_failed("Quick export", e)
            return
        if self._source_changed("Quick export"):
            return
        s = load_quick_defaults()
        lossless = (quick_lossless_when_possible() and crop is None and out_size is None
                    and not self.flip and self.color_tables is None and self.repair is None
                    and self._cuts_losslessly(rng))
        mode = "lossless" if lossless else "nvenc"
        s.mode, s.rotation, s.hflip, s.crop, s.out_size = mode, self.rotation, self.flip, crop, out_size
        s.lut_path = lut
        s.repair = self._repair_export() if mode == "nvenc" else None
        if self._out_frames() is not None:
            s.fps, s.frames = self._out_frames()
        out = unique_path(default_output_path(self.info, rng[0], rng[1], mode, output_dir(),
                                              cropped=crop is not None, whole=whole,
                                              repaired=s.repair is not None, rotation=self.rotation))
        self._quick_out = out
        self._quick_cancelled = False
        try:
            self.quick_job = make_export_job(self.info, rng[0], rng[1], out, s, self)
        except ValueError as e:
            QMessageBox.warning(self, "Quick export", str(e))
            return
        self.quick_job.progress.connect(lambda f: self.qx_progress.setValue(int(f * 1000)))
        self.quick_job.finished.connect(self._quick_done)
        self.qx_label.setText(f"Exporting {'whole video' if whole else 'clip'} \u2192 {os.path.basename(out)}")
        self._show_export_progress(True)
        self.b_quick.setEnabled(False)
        self.quick_job.start()

    def _show_export_progress(self, on: bool):
        if on:
            self.qx_progress.setValue(0)
        for wdg in (self.qx_label, self.qx_progress, self.qx_cancel):
            wdg.setVisible(on)

    def _quick_cancel(self):
        if self.batch.running:   # (the status bar's Cancel button serves them all)
            self.batch.cancel()
            return
        if self.frames_run is not None:
            self.frames_run.cancel()
            return
        if self.files_run is not None:
            self.files_run.cancel()
            return
        if self._copy is not None:
            self._copy_cancel()
            return
        if self.quick_job is not None:
            self._quick_cancelled = True
            self.quick_job.cancel()

    def _quick_done(self, ok: bool, log: str):
        self._show_export_progress(False)
        job = self.quick_job
        cmd_text = job.cmd_text if job else ""
        warning, reason = getattr(job, "warning", ""), getattr(job, "reason", "")
        self.quick_job = None
        if job is not None:
            job.deleteLater()   # (a repair job holds the full-size remap tables)
        # (b_play, not self.info: while another file is being opened the controls are off)
        self.b_quick.setEnabled(self.b_play.isEnabled() and not self._exporting())
        if ok:
            # (also when Cancel came just after the clip was complete: it is whole, so it is
            # kept, as the clip list does)
            self.status.showMessage(f"Saved: {self._quick_out}" + (f"  ({warning})" if warning else ""), 10000)
            self._note_export(self._quick_out)
        elif self._quick_cancelled:
            remove_partial(self._quick_out)
            self.status.showMessage("Export cancelled.", 5000)
        else:
            remove_partial(self._quick_out)   # (its name was free before: unique_path)
            QMessageBox.critical(self, "Quick export failed",
                                 f"{reason or 'ffmpeg failed.'}\n\nCommand:\n{cmd_text}\n\nLog:\n{log}")

    # ---------------------------------------------------------- every frame as PNG
    def _frames_name(self, start: float, repaired: bool, cropped: bool) -> str:
        """Folder name of one clip's frames: <video>_<In timecode>_f<In frame>[_repair][_crop]_frames
        (the S key names a single frame's PNG the same way)."""
        stem = os.path.splitext(os.path.basename(self.info.path))[0]
        t = max(start - self.info.start_time, 0.0)
        tags = ("_repair" if repaired else "") + ("_crop" if cropped else "")
        return f"{stem}_{fmt_time(t).replace(':', '-')}_f{round(t * self.info.fps)}{tags}_frames"

    def _export_running(self) -> bool:
        """The clip list, a PNG frames export, a dataset, WAV files or a fixed copy is being written: says so."""
        busy = (BATCH_BUSY if self.batch.running else FRAMES_BUSY if self.frames_run is not None
                else (DATASET_BUSY if isinstance(self.files_run, DatasetRun) else SOUND_BUSY)
                if self.files_run is not None else JOIN_BUSY if self._copy is not None else "")
        if busy:
            self.status.showMessage(busy, 5000)
        return bool(busy)

    def _frames_blocked(self, title: str) -> bool:
        """Refuse (and say why) while another export runs or ffmpeg is missing."""
        if self.quick_job is not None:
            self.status.showMessage("Wait for the export that is running to finish.", 5000)
        elif self._export_running():
            pass
        elif not have_ffmpeg():
            QMessageBox.critical(self, title, NO_FFMPEG)
        else:
            return False
        return True

    def save_all_frames(self):
        """Write every frame of the selection as a PNG, with the picture settings a clip export uses."""
        self._commit_typed()
        rng = self._export_range()
        if not self.info or rng is None:
            QMessageBox.information(self, "Frames as PNG", "Set an In or Out mark first, or enable Fixed length.")
            return
        if self._frames_blocked("Frames as PNG"):
            return
        self.stop()
        crop, out_size = self._export_geometry()
        try:
            lut = self._lut_for_export()
        except OSError as e:
            self._lut_failed("Frames as PNG", e)
            return
        if self._source_changed("Frames as PNG"):
            return
        s = ExportSettings(mode="nvenc", rotation=self.rotation, hflip=self.flip, crop=crop, out_size=out_size,
                           lut_path=lut, repair=self._repair_export())
        if self._out_frames() is not None:
            fps, n = self._out_frames()
            rng = self._png_range(rng[0], n, fps)
        name = self._frames_name(rng[0], s.repair is not None, crop is not None)
        self._start_frames([FramesItem(self.info, rng[0], rng[1], s, name)])

    def export_entry_frames(self, entries):
        """Clip list > Export frames as PNG: each selected clip with its own stored picture settings.
        The clips' export statuses (the clip files) are not touched."""
        if not self.info or self.clips is None or not entries:
            return
        if self._frames_blocked("Frames as PNG"):
            return
        if self._keyframes_wanted():
            return
        if self._source_changed("Frames as PNG"):
            return
        self.stop()
        chosen = {id(e) for e in entries}
        items, skipped = [], []
        reuse = None
        for e in self.clips.entries:   # (in list order)
            if id(e) not in chosen:
                continue
            try:
                s = next_settings(reuse, self.info, e, ExportSettings(), False)
                s.repair, reuse = shared_repair(reuse, self.info, e, s.repair)
            except Exception as err:  # noqa: BLE001 - e.g. a repair that needs OpenCV: that clip is left out
                skipped.append(str(err) or type(err).__name__)
                continue
            rng = self._png_range(e.start, e.out_frames, e.out_fps) if e.out_frames else (e.start, e.end)
            items.append(FramesItem(self.info, *rng, s,
                                    self._frames_name(e.start, s.repair is not None, e.crop is not None)))
        note = f"{len(skipped)} clip{'s' if len(skipped) != 1 else ''} left out: {skipped[0]}" if skipped else ""
        if not items:
            QMessageBox.warning(self, "Frames as PNG", note or "Nothing to write.")
            return
        self._start_frames(items, note)

    def _keyframes_wanted(self) -> bool:
        """The keyframes of the open video are still being read, which an export of listed clips waits for: says so."""
        if self.info.keyframes or not any(t.token == self._video_token and t.isRunning() for t in self._probe_threads):
            return False
        self.status.showMessage(KEYFRAMES_BUSY, 5000)
        return True

    def _start_frames(self, items: list[FramesItem], note: str = ""):
        """Ask (frame count, disk size, folder), then write the items' frames in the background."""
        out_dir = self._effective_output_dir()
        frames = sum(frame_count(it.info, it.start, it.end) for it in items)
        size = sum(estimate_bytes(it.info, it.start, it.end, it.s) for it in items)
        if len(items) == 1:
            where = f"into the new folder\n{unique_dir(os.path.join(out_dir, items[0].folder))}"
        else:
            where = f"from {len(items)} clips, a new folder each, into\n{out_dir}"
        text = (f"Write {frames:,} frame{'s' if frames != 1 else ''} as PNG {where}\n\n"
                f"Roughly {fmt_bytes(size)} of disk space (an estimate; sharp or noisy video takes more).")
        try:
            free = shutil.disk_usage(out_dir).free
        except OSError:
            free = None
        if free is not None and size > free:
            text += f"\n\nOnly {fmt_bytes(free)} is free on that drive."
        if note:
            text += f"\n\n{note}"
        box = QMessageBox(QMessageBox.Warning if free is not None and size > free else QMessageBox.Question,
                          "Frames as PNG", text, QMessageBox.Ok | QMessageBox.Cancel, self)
        box.setDefaultButton(QMessageBox.Ok)
        answer = box.exec()
        box.deleteLater()   # (the window, its parent, would keep it)
        if answer != QMessageBox.Ok:
            return
        run = self.frames_run = FramesRun(items, out_dir, self)
        run.clip_started.connect(self._frames_clip_started)
        run.progress.connect(lambda f: self.qx_progress.setValue(int(f * 1000)))
        run.finished.connect(self._frames_done)
        self.b_quick.setEnabled(False)
        run.start()

    def _frames_clip_started(self, name: str, n: int, total: int):
        self.qx_label.setText(("Writing frames" if total == 1 else f"Writing frames, clip {n} of {total}")
                              + f" → {name}")
        self._show_export_progress(True)

    def _frames_done(self, frames: int, failed: int, cancelled: bool):
        self._show_export_progress(False)
        run = self.frames_run
        self.frames_run = None
        self.b_quick.setEnabled(self.b_play.isEnabled() and not self._exporting())
        if run is None:
            return
        run.deleteLater()   # (a repair job's remap tables go with it)
        if cancelled:
            self.status.showMessage("Frames export cancelled" + (f" ({frames:,} frames of finished clips kept)."
                                                                   if frames else "."), 8000)
            return
        if run.clips_saved:
            where = run.last_folder if run.total == 1 else f"{run.clips_saved} folders in {run.out_dir}"
            self.status.showMessage(f"Saved {frames:,} frame{'s' if frames != 1 else ''}: {where}", 10000)
        if failed:
            QMessageBox.critical(self, "Frames as PNG",
                                 f"{failed} clip{'s' if failed != 1 else ''} could not be written (its folder was "
                                 f"removed). The first one:\n\n{run.first_failure}")

    # ---------------------------------------------------------- a dataset, and WAV files
    def edit_note(self, entries):
        """Clip list > Note: write what the selected clips show, for their captions. It says nothing about how a clip
        is exported, so it can be changed while the list is being exported."""
        clips = self.clips
        chosen = self._listed_ones(entries)
        if not chosen:
            return
        differ = any(e.note != chosen[0].note for e in chosen)
        dlg = NoteDialog("" if differ else chosen[0].note, len(chosen), differ, self)
        accepted, text = dlg.exec() == QDialog.Accepted, dlg.text()
        dlg.deleteLater()
        # (another video can have finished opening behind the dialog: the note still belongs to these clips. Unless
        # their list has been given up for another one, as after their file was replaced.)
        if not accepted or self._clip_lists.get(video_key(clips.video)) is not clips:
            return
        here = {id(e) for e in clips.entries}
        chosen = [e for e in chosen if id(e) in here and e.note != text]
        if not chosen:
            return
        for e in chosen:
            e.note = text
        saved = clips.save()
        self._refresh_clips()
        many = f"{len(chosen)} clips" if len(chosen) > 1 else "the clip"
        self.status.showMessage(f"Note {'saved' if text else 'removed'} for {many}." if saved else
                                f"The clip list could not be saved ({clips.save_error}); it is kept until the app "
                                f"closes.", 6000)

    def _listed_ones(self, entries) -> list[ClipEntry]:
        """Those of the entries that are in the open video's list, in its order. (Another video can have been
        opened while the menu they were picked in was on screen.)"""
        chosen = {id(e) for e in entries}
        return [e for e in self.clips.entries if id(e) in chosen] if self.info and self.clips is not None else []

    def export_dataset(self, entries=None):
        """File > Export list as dataset (every clip), or the clip list's menu (the selected ones): numbered MP4s
        with caption files. The clips' export statuses are not touched."""
        title = "Export as dataset"
        if entries is None and (not self.info or self.clips is None or not self.clips.entries):
            self.status.showMessage("The clip list is empty (press A to add the selection).", 5000)
            return
        entries = self._listed_ones(self.clips.entries if entries is None else entries)
        if not entries or self._frames_blocked(title) or self._keyframes_wanted() or self._source_changed(title):
            return
        self.stop()
        info, out_dir = self.info, self._effective_output_dir()
        stamp = _file_stamp(info.path)
        folder, prefix, trigger = load_dataset()
        stem = os.path.splitext(os.path.basename(info.path))[0]
        dlg = DatasetDialog([e.note for e in entries], folder or os.path.join(out_dir, "dataset"),
                            prefix or usable_prefix(stem), trigger, out_dir, self)
        accepted = dlg.exec() == QDialog.Accepted
        folder, prefix, trigger = dlg.choice()
        dlg.deleteLater()
        if not accepted:
            return
        save_dataset(folder, prefix, trigger)
        if _file_stamp(info.path) != stamp:
            QMessageBox.warning(self, title, "The video file was changed, replaced or removed while the window was "
                                             "open. Nothing was exported.")
            return
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError as e:
            QMessageBox.critical(self, title, f"The folder could not be made:\n{folder}\n\n{e.strerror or e}")
            return
        # (copies: the list can be changed, and another video opened, while they are written)
        items = [DatasetItem(info, replace(e), caption(trigger, e.note)) for e in entries]
        self._start_files(DatasetRun(items, folder, prefix, load_quick_defaults(), quick_lossless_when_possible(),
                                     self))

    def _refresh_sound_action(self):
        """The sound of a video that has none can't be saved (and there is nothing to save without a video)."""
        silent = self.info is not None and not self.info.has_audio
        self.a_sound.setEnabled(self.info is not None and not silent)
        self.a_sound.setToolTip(NO_SOUND_HERE if silent else SOUND_TIP)
        self.clip_panel.has_sound = not silent

    def save_sound(self):
        """File > Save sound as WAV: the sound of the selection."""
        title = "Save sound as WAV"
        self._commit_typed()
        rng = self._export_range()
        if not self.info or rng is None:
            QMessageBox.information(self, title, NO_SELECTION)
            return
        if self._sound_blocked(title):
            return
        self._start_sound([self._make_entry(*rng)])

    def save_entry_sound(self, entries):
        """Clip list > Save sound as WAV: that of each selected clip."""
        entries = self._listed_ones(entries)
        if entries and not self._sound_blocked("Save sound as WAV"):
            self._start_sound([replace(e) for e in entries])

    def _sound_blocked(self, title: str) -> bool:
        if not self.info.has_audio:
            self.status.showMessage(f"{NO_SOUND_HERE}.", 5000)
            return True
        # (only a file without times of its own needs the keyframes, see write_sound)
        return (self._frames_blocked(title) or lacks_pts(self.info) and self._keyframes_wanted()
                or self._source_changed(title))

    def _start_sound(self, entries: list[ClipEntry]):
        self.stop()
        self._start_files(SoundRun([SoundItem(self.info, e) for e in entries], self._effective_output_dir(), self))

    def _start_files(self, run: FilesRun):
        self.files_run = run
        run.clip_started.connect(self._files_clip_started)
        run.progress.connect(lambda f: self.qx_progress.setValue(int(f * 1000)))
        run.finished.connect(self._files_done)
        self.b_quick.setEnabled(False)
        run.start()

    def _files_clip_started(self, name: str, n: int, total: int):
        what = "Writing dataset" if isinstance(self.files_run, DatasetRun) else "Saving sound"
        self.qx_label.setText(what + (f", clip {n} of {total}" if total > 1 else "") + f" \u2192 {name}")
        self._show_export_progress(True)

    def _files_done(self, saved: int, failed: int, cancelled: bool):
        self._show_export_progress(False)
        run = self.files_run
        self.files_run = None
        self.b_quick.setEnabled(self.b_play.isEnabled() and not self._exporting())
        if run is None:
            return
        run.deleteLater()
        dataset = isinstance(run, DatasetRun)
        notes = self._dataset_notes(run) if dataset else self._sound_notes(run)
        clips = f"{saved} clip{'s' if saved != 1 else ''}"
        if cancelled:
            text = f"{'Dataset export' if dataset else 'Saving sound'} cancelled ({clips} saved before that)."
        elif saved and not dataset and run.total == 1:
            text = f"Saved sound: {os.path.join(run.out_dir, run.names[0])}"
        else:
            files = "" if not saved else f" ({run.names[0]}" + (f" to {run.names[-1]}" if saved > 1 else "") + ")"
            text = (f"Dataset: {clips} saved{files}" if dataset else f"Sound of {clips} saved") + (
                f", {failed} failed" if failed else "") + f": {run.out_dir}"
        self.status.showMessage("  ".join([text, *notes]), 15000 if notes else 10000)
        if failed and not cancelled:
            QMessageBox.critical(self, "Export as dataset" if dataset else "Save sound as WAV",
                                 f"{failed} clip{'s' if failed != 1 else ''} could not be written. The first one:\n\n"
                                 f"{run.first_failure}")

    @staticmethod
    def _dataset_notes(run: DatasetRun) -> list[str]:
        return [f"{run.warned} to check: {run.first_warning}"] if run.warned else []

    @staticmethod
    def _sound_notes(run: SoundRun) -> list[str]:
        """What to know about the files that were saved."""
        notes, limit = [], f"MiniMax H3 training uses only the first {float(H3_SECONDS):.3f} s of a sound file."
        if run.silent:
            notes.append("The video has no sound there, so the file is silent." if run.total == 1 else
                         f"{run.silent} without any sound there (silent file{'s' if run.silent != 1 else ''}).")
        if run.long:
            notes.append(limit if run.total == 1 else
                         f"{run.long} {'are' if run.long != 1 else 'is'} longer than {float(H3_SECONDS):.3f} s: {limit}")
        return notes

    # ------------------------------------------------- joined recordings (a fixed copy)
    # A .ts, .m2ts, .mpg or .vob made of recordings put one after the other has a clock that jumps at
    # each join (joins.py). When the keyframe scan notes such a jump, the file is read once more in
    # the background to see where its parts are; a file of two or more parts is offered a copy with one
    # continuous clock, saved next to it. The original is never changed.
    def _join_key(self, path: str) -> str:
        return path_key(path)

    def _join_candidate(self) -> bool:
        """Whether the open video is an MPEG file whose clock jumps (known once its scan is done)."""
        info = self.info
        return info is not None and info.clock_jumps and bool(JOINABLE & set(info.container.split(",")))

    def _join_wanted(self) -> bool:
        """The open video looks like joined recordings, and nobody said to leave it as it is."""
        return self._join_candidate() and self._join_key(self.info.path) not in self._join_declined

    def _refresh_join_action(self):
        self.a_fixed.setEnabled(self._join_candidate())

    def _join_forget(self):
        """The open video changed (or none is open): what was found or asked about it no longer counts.
        A copy being made goes on, it belongs to its file."""
        self._join_token += 1
        for t in self._join_threads:
            t.cancel()
        self._join_plan = self._join_plan_video = None
        self._join_pending = self._join_explicit = False
        self._join_ask.stop()
        self._join_close_box()
        self._refresh_join_action()

    def _join_close_box(self):
        box, self._join_box = self._join_box, None
        if box is not None:
            box.close()     # (_join_answered ignores a box that is not the current one)

    def _join_read(self, explicit: bool):
        """Read the open file's packets in the background and plan its copy (see _join_planned)."""
        path = self.info.path
        for t in self._join_threads:
            t.cancel()     # (an earlier reading of this file, if any)
        self._join_explicit = explicit
        self._join_token += 1
        t = JoinThread(lambda on_start, cancelled: joins.analyse(path, on_start, cancelled),
                       self._join_token)
        t.done.connect(self._join_planned)
        t.failed.connect(self._join_read_failed)
        t.finished.connect(self._join_thread_finished)
        self._join_threads.append(t)   # a QThread dropped while running crashes the app
        t.start()

    def _join_thread_finished(self):
        self._join_threads = [t for t in self._join_threads if t.isRunning()]

    def _join_read_failed(self, msg: str, token: int):
        if token == self._join_token and self._join_explicit:
            self.status.showMessage("Could not read this file for joins.", 6000)

    def _join_planned(self, plan, token: int):
        if token != self._join_token or not self._join_candidate():
            return   # another video (or another question) since
        self._join_plan, self._join_plan_video = plan, self._video_token
        self._join_have_plan(explicit=self._join_explicit)

    def _join_usable(self) -> bool:
        """Whether the plan of the open video is worth a copy: two or more parts, and a command line
        ffmpeg can take (a file with hundreds of joins is left alone)."""
        plan = self._join_plan
        if plan is None or plan.parts < 2 or plan.unsure:
            return False
        out = partial_name(self._join_name(self.info.path))[:-4] + "_999.mkv"   # (the longest it can get)
        return not any(joins.too_long(c) for c in joins.commands(self.info.path, out, plan))

    def _join_have_plan(self, explicit: bool):
        if not self._join_usable():
            if explicit and self._join_plan is not None and self._join_plan.unsure:
                self.status.showMessage("This file can't be fixed safely: its sound can't be matched to its "
                                        "pictures where the recordings join.", 8000)
            elif explicit:
                self.status.showMessage("Nothing to fix: the time of this file doesn't jump at a join, or it "
                                        "has too many joins to fix here.", 6000)
            return
        if explicit:
            self._join_pending = False
            self._join_show_offer()
        else:
            self._join_pending = True
            self._join_ask.start()

    def _join_busy(self) -> bool:
        """Something is going on that an offer must wait for: another window, an export, playing,
        dragging, or another video being opened."""
        return (QApplication.activeModalWidget() is not None or QApplication.activePopupWidget() is not None
                or self._exporting() or self.play_timer.isActive() or self._scrubbing()
                or self._opening)

    def _join_offer_when_free(self):
        """(timer) Show the offer once nothing is in the way, if that video is still open."""
        if not self._join_pending or not self._join_usable() or self._join_plan_video != self._video_token:
            self._join_pending = False
            return
        if self._join_busy():
            self._join_ask.start()
            return
        self._join_pending = False
        self._join_show_offer()

    @staticmethod
    def _join_name(src: str) -> str:
        """Where a new fixed copy of `src` goes: next to it, under the first free name. (An earlier copy
        of this very file is found by the worker that plans the copy, joins.find_copy; any other file of
        that name is left alone.)"""
        return unique_path(joins.copy_stem(src) + ".mkv")

    def _join_show_offer(self):
        """Ask whether to make the copy. The box is opened and left: the scan's slot, an off-screen test
        and the main window all go on while it is up."""
        if self._join_box is not None or not self._join_usable():
            return
        if self._exporting():
            self.status.showMessage("Wait for the export that is running to finish.", 5000)
            return
        src, plan = self.info.path, self._join_plan
        joins.check_copy(plan)
        out = plan.existing or self._join_name(src)
        existing = plan.existing is not None
        what = (f"This file looks like {plan.parts} recordings joined together. Its time jumps where they "
                f"join, so some pictures can't be reached and clips can lose frames.")
        if plan.pauses:
            what += " If it is one recording with long pauses, the copy leaves the pauses out."
        free = None
        if existing:
            text = (f"{what}\n\nA copy with continuous time is already saved next to it as "
                    f"\"{os.path.basename(out)}\". Open it instead? The original is not changed.")
            buttons = ("Open fixed copy", "Keep original")
        else:
            try:
                size = os.path.getsize(src)
            except OSError:
                return
            text = (f"{what}\n\nA copy with continuous time can be saved next to it as "
                    f"\"{os.path.basename(out)}\". It loses no quality and takes about {fmt_bytes(size)}. "
                    f"The original is not changed.")
            if plan.extra_tracks:
                text += "\n\nOnly the first picture track and the sound tracks are kept in the copy."
            try:
                free = shutil.disk_usage(os.path.dirname(os.path.abspath(out))).free
            except OSError:
                free = None
            if free is not None and size > free:
                text += f"\n\nOnly {fmt_bytes(free)} is free on that drive."
            else:
                free = None
            buttons = ("Make fixed copy", "Keep original")
        box = QMessageBox(QMessageBox.Warning if free is not None else QMessageBox.Question,
                          "Joined recordings", text, QMessageBox.NoButton, self)
        box.setTextFormat(Qt.PlainText)    # (a file name may hold & or <)
        yes = box.addButton(buttons[0], QMessageBox.AcceptRole)
        no = box.addButton(buttons[1], QMessageBox.RejectRole)
        box.setDefaultButton(yes)
        box.setEscapeButton(no)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.finished.connect(lambda _code, b=box, y=yes: self._join_answered(b, b.clickedButton() is y,
                                                                              src, plan, out, existing))
        self._join_box = box
        self.stop()
        box.open()

    def _join_answered(self, box, accepted: bool, src: str, plan, out: str, existing: bool):
        if box is not self._join_box:
            return   # closed by the program (another video, closing the app), not answered
        self._join_box = None
        if not accepted:
            self._join_declined.add(self._join_key(src))
            return
        if existing:
            self._open_copy(src, out)
        else:
            self._start_fixed_copy(src, plan, out)

    def _open_copy(self, src: str, copy: str):
        """Open a fixed copy of the open video: it stands in for it in the list of videos, which stays."""
        self._videos.use_copy(src, copy)
        self.open_file(copy, self._videos)

    @staticmethod
    def _make_partial(out: str) -> str | None:
        """Create the file the copy is written under, and keep it: made exclusively, so no other window
        or program can have the same name (ffmpeg overwrites our own empty file). None when nothing can
        be created next to `out`."""
        for _ in range(1000):
            name = unique_path(partial_name(out))
            try:
                with open(name, "xb"):
                    pass
                return name
            except FileExistsError:
                continue         # (taken a moment ago: the next free name)
            except OSError:
                return None
        return None

    @staticmethod
    def _discard(path: str, tries: int = 8, pause: float = 0.15) -> bool:
        """Delete a file this window created. A virus scanner may hold it for a moment, so it tries for a
        short while; False if it is still there."""
        for i in range(tries):
            try:
                os.remove(path)
                return True
            except FileNotFoundError:
                return True
            except OSError:
                if i < tries - 1:
                    time.sleep(pause)
        return False

    def _ask_copy_place(self, out: str) -> str | None:
        """The folder of the original can't be written to: ask for another place, with the save dialog
        the app uses elsewhere. A name that is taken gets the next free one, nothing is replaced."""
        start = os.path.join(output_dir() or os.path.expanduser("~"), os.path.basename(out))
        p, _ = QFileDialog.getSaveFileName(self, "Save fixed copy as", start, "Matroska video (*.mkv)",
                                           options=QFileDialog.DontConfirmOverwrite)
        if not p:
            return None
        if os.path.splitext(p)[1].lower() != ".mkv":
            p = os.path.splitext(p)[0] + ".mkv"
        return unique_path(p)

    def _start_fixed_copy(self, src: str, plan, out: str):
        if self._exporting():
            self.status.showMessage("Wait for the export that is running to finish.", 5000)
            return
        if not have_ffmpeg():
            QMessageBox.critical(self, "Fixed copy", NO_FFMPEG)
            return
        partial = self._make_partial(out)
        if partial is None:
            out = self._ask_copy_place(out)
            if out is None:
                return
            partial = self._make_partial(out)
            if partial is None:
                QMessageBox.warning(self, "Fixed copy", f"Nothing can be saved in\n{os.path.dirname(out)}")
                return
        cmds = joins.commands(src, partial, plan)
        if any(joins.too_long(c) for c in cmds):
            self._discard(partial)
            self.status.showMessage("This file has too many joins for a fixed copy.", 6000)
            return
        self._copy_serial += 1
        run = self._copy = FixedCopy(src, plan, out, partial, self._copy_serial)
        run.job = ExportJob(cmds, plan.duration, self, retry_note="Trying again without the broken sound at the joins.",
                                  fallback_warning="Broken sound at the joins was left out (about 0.1 s each).")
        run.job.progress.connect(lambda f: self.qx_progress.setValue(int(f * 1000)))
        run.job.finished.connect(lambda ok, log, r=run: self._copy_job_done(r, ok, log))
        self.qx_label.setText(f"Making a fixed copy \u2192 {os.path.basename(out)}")
        self._show_export_progress(True)
        self.b_quick.setEnabled(False)
        run.job.start()

    def _copy_cancel(self):
        """Cancel (the button, or the app closing): stop ffmpeg or the check, and leave no file."""
        run = self._copy
        if run is None or run.cancelled:
            return
        run.cancelled = True
        if run.checker is not None:
            run.checker.cancel()
            run.checker.wait()        # (killing ffprobe is quick)
            self._copy_end(run, "Fixed copy cancelled.")
        elif run.job is not None:
            run.job.cancel()          # its `finished` comes next (see _copy_job_done)

    def _copy_stop(self):
        """The app closes: have no copy running, and no partial file left."""
        run = self._copy
        if run is None:
            return
        self._copy_cancel()
        if self._copy is run and run.job is not None:
            run.job.wait()

    def _copy_end(self, run: "FixedCopy", message: str):
        """The copy is over (made or not): the status bar and the buttons go back, files that must not stay
        are removed. `message` is shown in the status bar unless empty."""
        self._show_export_progress(False)
        self._copy = None
        if run.job is not None:
            run.job.deleteLater()
        stuck = []
        if run.checker is not None and run.checker.result and run.checker.result[1] and run.cancelled:
            if not self._discard(run.checker.result[1]):      # (finished renaming just as Cancel came)
                stuck.append(run.checker.result[1])
        if (run.cancelled or not run.ok) and not self._discard(run.partial):
            stuck.append(run.partial)
        if stuck:
            message = f"{message} " if message else ""
            message += f"The unfinished file {stuck[0]} could not be deleted; delete it yourself."
        self.b_quick.setEnabled(self.b_play.isEnabled() and not self._exporting())
        if message:
            self.status.showMessage(message, 10000)

    def _copy_job_done(self, run: "FixedCopy", ok: bool, log: str):
        if run is not self._copy:
            return
        if run.cancelled:
            self._copy_end(run, "Fixed copy cancelled.")
            return
        if not ok:
            cmd_text = run.job.cmd_text
            self._copy_end(run, "")
            QMessageBox.critical(self, "Fixed copy failed",
                                 f"The fixed copy could not be made. The original is unchanged.\n\n"
                                 f"Command:\n{cmd_text}\n\nLog:\n{log}")
            return
        run.note = run.job.warning
        # ffmpeg is done; the copy is read back before it gets its real name (a worker thread: it reads
        # the whole file)
        self.qx_label.setText("Checking the fixed copy")
        self.qx_progress.setValue(1000)
        run.job.deleteLater()
        run.job = None
        plan, partial, final = run.plan, run.partial, run.final
        t = run.checker = JoinThread(lambda on_start, cancelled: joins.finish(plan, partial, final, on_start,
                                                                              cancelled), run.serial)
        t.done.connect(self._copy_checked)
        t.failed.connect(lambda msg, token: self._copy_checked((f"the copy could not be checked ({msg})", ""),
                                                               token))
        t.finished.connect(self._copy_thread_finished)
        self._copy_threads.append(t)   # (kept until it has ended, whatever became of the copy)
        t.start()

    def _copy_thread_finished(self):
        self._copy_threads = [t for t in self._copy_threads if t.isRunning()]

    def _copy_checked(self, result, token: int):
        run = self._copy
        if run is None or token != run.serial or run.cancelled:
            return
        problem, name = result
        run.ok = not problem
        if problem:
            self._copy_end(run, "")
            QMessageBox.critical(self, "Fixed copy failed",
                                 f"The fixed copy could not be made: {problem}. The original is unchanged.")
            return
        self._copy_end(run, f"Saved the fixed copy: {name}")
        if os.path.dirname(os.path.abspath(name)) == os.path.dirname(os.path.abspath(run.src)):
            joins.note_copy(run.plan, name)      # (asking again from the menu offers to open it)
        if self._videos is not None:
            self._videos.use_copy(run.src, name)   # (also when another video is open by now)
        if (self.info is not None and same_file(self.info.path, run.src) and not self._opening
                and not self._exporting() and QApplication.activeModalWidget() is None):
            self._open_copy(run.src, name)
        if run.note:
            self.status.showMessage(f"Saved the fixed copy: {name}. {run.note}", 20000)

    def make_fixed_copy(self):
        """File > Make a fixed copy: ask again (also after "Keep original"), whatever the plan says."""
        if not self._join_candidate():
            return
        self.stop()
        self._join_declined.discard(self._join_key(self.info.path))
        if self._join_box is not None:
            return
        if self._join_plan_video == self._video_token:
            self._join_have_plan(explicit=True)
        elif any(t.isRunning() for t in self._join_threads):
            self._join_explicit = True    # (the reading that is under way answers)
            self.status.showMessage("Looking for the joins in this file\u2026", 4000)
        else:
            self.status.showMessage("Looking for the joins in this file\u2026", 4000)
            self._join_read(explicit=True)

    # ------------------------------------------------------------ clip list
    def _exporting(self) -> bool:
        """Quick export, the clip list, a PNG frames export, a dataset, WAV files or a fixed copy is being written
        (one export runs at a time)."""
        return (self.quick_job is not None or self.batch.running or self.frames_run is not None
                or self.files_run is not None or self._copy is not None)

    def _open_clip_list(self):
        """Attach the opened video's stored clip list."""
        key = video_key(self.info.path)
        self._clip_note = ""
        lst = self._clip_lists.get(key)
        if lst is not None and not lst.busy() and not lst.matches_file():
            lst = None   # the file was replaced since: its list is checked against the new one
        if lst is None:
            try:
                lst = ClipList.load(self.info.path)
                self._clip_note = lst.note()
            except Exception as e:  # noqa: BLE001 - a stored list must never stop a video from opening
                lst = ClipList(self.info.path)
                self._clip_note = f"the stored clip list could not be read ({e})"
            self._clip_lists[key] = lst
        self.clips = lst
        self._refresh_clips()

    def _refresh_clips(self):
        """The panel and the strip above the timeline bar follow the open video's list."""
        entries = self.clips.entries if self.clips is not None and self.info else []
        self.clip_panel.set_clips(entries, self.info.start_time if self.info else 0.0)
        self.clip_panel.setVisible(bool(entries))
        self.timeline.set_clips([(e.start, e.end, e.status == DONE) for e in entries])

    def _save_clips(self):
        if self.clips is not None and not self.clips.save():
            self.status.showMessage(f"The clip list could not be saved ({self.clips.save_error}); it is kept "
                                    f"until the app closes.", 8000)

    def add_to_list(self):
        """Keep the selection for a batch export, with the picture settings as they are now."""
        if not self.info or self.clips is None:
            return
        self._commit_typed()
        rng = self._export_range()
        if rng is None:
            self.status.showMessage(NO_SELECTION, 5000)
            return
        entry = self._make_entry(*rng)
        old = self.clips.find(entry, self._same_time())
        if old is None:
            self.clips.entries.append(entry)
            msg = f"Added clip {len(self.clips)} to the list."
        elif old.status in (DONE, FAILED):
            old.status, old.error = PENDING, ""
            msg = "That clip is in the list already; it will be exported again."
        else:
            msg = "That clip is in the list already."
        self._save_clips()
        self._refresh_clips()
        self.status.showMessage(msg, 5000)

    def _make_entry(self, start: float, end: float) -> ClipEntry:
        """A clip-list entry for start..end with the picture settings as they are now."""
        crop, out_size = self._export_geometry()
        entry = ClipEntry(start, end, self.rotation, self.flip, crop, out_size)
        if self._out_frames() is not None:
            entry.out_fps, entry.out_frames = self._out_frames()
        if self.color_tables is not None:
            entry.color_tables = np.array(self.color_tables, dtype=np.uint8)
            entry.color_desc = self.color_desc
        if self.repair is not None:
            s = self.repair.settings
            entry.repair = RepairSettings(s.corrections, s.base_rotation, s.base_flip)   # (its own copy)
        return entry

    # ------------------------------------------------------------- the sound strip
    def show_waveform(self, on: bool):
        """View > Show sound waveform. Hidden, nothing is read (unless Fill with clips asks for it)."""
        self.wave_shown = on
        settings().setValue("show_waveform", on)
        if self.a_wave.isChecked() != on:
            self.a_wave.blockSignals(True)
            self.a_wave.setChecked(on)
            self.a_wave.blockSignals(False)
        self.wave.setVisible(on)
        if on:
            self._read_waveform()
        else:
            self._stop_waveform_read()

    def _open_waveform(self):
        """The opened video's sound: stored from an earlier read of this very file, or read now."""
        self._close_waveform()
        self._read_waveform()

    def _read_waveform(self, asked: bool = False):
        """Read the open video's sound if the strip is shown (or Fill with clips has asked) and it isn't there or
        being read yet. The strip has the state of it also while it is hidden."""
        info = self.info
        if info is None or not (self.wave_shown or asked):
            return
        if self._wave_thread is not None:
            self._wave_asked = self._wave_asked or asked
            return
        if self.wave.state in (READY, NO_SOUND):
            return
        if not info.has_audio:
            self.wave.set_state(NO_SOUND, "No sound in this video")
            return
        if self._load_sound():
            return
        self._wave_asked = asked
        self._wave_serial += 1
        t = WaveformReadThread(info.path, self._wave_serial)
        t.progress.connect(self._wave_progress)
        t.done.connect(self._wave_read)
        t.failed.connect(self._wave_failed)
        t.finished.connect(self._wave_thread_finished)
        self._wave_thread = t
        self._wave_threads.append(t)   # (a QThread dropped while running crashes the app)
        self.wave.set_progress(0.0)
        t.start()
        self._tell_fill()

    def _load_sound(self) -> bool:
        """The open video's sound as an earlier read stored it; False when there is none."""
        env = load_envelope(self.info.path)
        if env is not None:
            self.envelope = env
            self.wave.set_envelope(env)
        return env is not None

    def _stop_waveform_read(self):
        """The strip was hidden: stop a read that is still going, unless it is not only for the strip. Shown again,
        the strip starts it over."""
        if self._wave_asked:
            return
        for t in self._wave_threads:
            t.cancel()
        if self._wave_thread is not None:
            self._wave_thread = None
            self.wave.set_state(IDLE)
            self._tell_fill()

    def _close_waveform(self):
        """Forget the sound on screen and stop a read that is still going."""
        for t in self._wave_threads:
            t.cancel()
        self._wave_thread = None
        self._wave_asked = False
        self.envelope = None
        self.wave.set_state(IDLE if self.info else EMPTY)

    def _current_wave_read(self, token: int) -> bool:
        return self._wave_thread is not None and token == self._wave_thread.token and self.info is not None

    def _wave_progress(self, f: float, token: int):
        if self._current_wave_read(token):
            self.wave.set_progress(f)
            self._tell_fill()

    def _wave_read(self, env: Envelope | None, token: int):
        if not self._current_wave_read(token):
            return
        self._wave_thread = None
        self._wave_asked = False
        self.envelope = env
        if env is None:
            self.wave.set_state(NO_SOUND, "No sound in this video")
        else:
            self.wave.set_envelope(env)
        self._tell_fill()

    def _wave_failed(self, msg: str, token: int):
        if not self._current_wave_read(token):
            return
        self._wave_thread = None
        self._wave_asked = False
        first = msg.strip().splitlines()[0] if msg.strip() else "unknown error"
        self.wave.set_state(WAVE_FAILED, f"The sound could not be read: {first[:120]}")
        self._tell_fill()

    def _wave_thread_finished(self):
        self._wave_threads = [t for t in self._wave_threads if t.isRunning()]

    # ------------------------------------------------------------- scene cuts
    def _open_scenes(self):
        """The opened video's scene cuts, when an earlier scan of this very file was kept."""
        self._close_scenes()
        self.scene_scores = load_scores(self.info.path)
        self._refresh_scenes()

    def _close_scenes(self):
        """Forget the scene cuts on screen and stop a search that is still reading the video."""
        for t in self._scene_threads:
            t.cancel()
        self._scene_thread = None
        self._show_scene_progress(False)
        self._scene_error = ""
        self.scene_scores = None
        self._fill_known.clear()
        self._refresh_scenes()

    def _refresh_scenes(self):
        s = self.scene_scores
        self.scene_cuts = s.cuts(self.scene_sensitivity) if s is not None and self.info else []
        self.timeline.set_scene_cuts(self.scene_cuts)
        self._set_scene_buttons(self.b_play.isEnabled())

    def _set_scene_buttons(self, on: bool = True):
        ok = on and bool(self.scene_cuts)
        for b in (self.b_prev_scene, self.b_next_scene):
            b.setEnabled(ok)

    def _show_scene_progress(self, on: bool):
        if on:
            self.sc_progress.setValue(0)
        for wdg in (self.sc_label, self.sc_progress, self.sc_cancel):
            wdg.setVisible(on)

    def _scene_scan_running(self) -> bool:
        t = self._scene_thread
        return t is not None and t.isRunning() and not t.cancelled

    def find_scene_cuts(self):
        """Read the video once in the background and mark where its scenes change."""
        if not self.info or not self.dec:
            return
        if self._scene_scan_running():
            self.status.showMessage("The scene cuts are being found; the progress is in the status bar.", 4000)
            return
        if self.scene_scores is None:
            # (a scan stopped just as it finished may have stored its result after all)
            self.scene_scores = load_scores(self.info.path)
            self._refresh_scenes()
        if self.scene_scores is not None:
            self.status.showMessage(self._scene_summary() + " Change the sensitivity in the Scenes menu.", 6000)
            return
        self._scan_scenes()

    def _scan_scenes(self):
        """Start reading the open video's pictures. Scene cuts that are known already stay until it is done."""
        self._scene_error = ""
        self._scene_serial += 1
        t = SceneScanThread(self.info.path, self._scene_serial)
        t.progress.connect(self._scene_progress)
        t.done.connect(self._scene_found)
        t.failed.connect(self._scene_failed)
        t.finished.connect(self._scene_thread_finished)
        self._scene_thread = t
        self._scene_threads.append(t)   # (a QThread dropped while running crashes the app)
        self._show_scene_progress(True)
        t.start()
        self._tell_fill()

    def _read_brightness(self):
        """For Fill with clips: know how bright the open video's frames are, which scans before 1.19.0 did not
        store. That takes a new scan, which finds the same cuts."""
        if self._scene_thread is not None:
            return
        stored = load_scores(self.info.path)   # (as in find_scene_cuts)
        if stored is not None and stored.has_brightness:
            self.scene_scores = stored
            self._refresh_scenes()
        else:
            self._scan_scenes()

    def _scene_summary(self) -> str:
        n = len(self.scene_cuts)
        label = SENSITIVITY_LABELS[self.scene_sensitivity]
        if not n:
            more = " Try a higher one in the Scenes menu." if self.scene_sensitivity != "high" else ""
            return f"No scene cuts found at sensitivity {label}.{more}"
        return f"{n} scene cut{'s' if n != 1 else ''} at sensitivity {label} ({n + 1} scenes)."

    def _current_scan(self, token: int) -> bool:
        """A report from the search on screen (not one that was stopped, or of another video:
        closing or opening a video lets its search go)."""
        return self._scene_thread is not None and token == self._scene_thread.token and self.info is not None

    def _scene_progress(self, f: float, token: int):
        if self._current_scan(token):
            self.sc_progress.setValue(int(f * 1000))
            self._tell_fill()

    def _scene_found(self, scores: SceneScores, token: int):
        if not self._current_scan(token):
            return
        self._scene_thread = None
        self._show_scene_progress(False)
        self.scene_scores = scores
        self._refresh_scenes()
        self._tell_fill()
        self.status.showMessage(self._scene_summary(), 8000)

    def _scene_failed(self, msg: str, token: int):
        if not self._current_scan(token):
            return
        self._scene_thread = None
        self._show_scene_progress(False)
        last = msg.strip().splitlines()[0] if msg.strip() else "unknown error"
        self._scene_error = last
        self.status.showMessage(f"The scene cuts could not be found: {last}", 10000)
        self._tell_fill()

    def _scene_cancel(self):
        if self._scene_thread is not None:
            self._scene_thread.cancel()
        self._scene_thread = None
        self._show_scene_progress(False)
        self.status.showMessage("Stopped finding scene cuts.", 4000)
        self._tell_fill()

    def _scene_thread_finished(self):
        self._scene_threads = [t for t in self._scene_threads if t.isRunning()]

    def set_scene_sensitivity(self, key: str):
        if key not in SENSITIVITY:
            return
        self.scene_sensitivity = key
        settings().setValue("scene_sensitivity", key)
        self.sens_actions[key].setChecked(True)
        self._refresh_scenes()
        if self.scene_scores is not None:
            self.status.showMessage(self._scene_summary(), 6000)

    def _scenes_known(self) -> bool:
        """The open video's scene cuts have been found (there may be none); says why not otherwise."""
        if self.scene_scores is not None:
            return True
        if self._scene_scan_running():
            self.status.showMessage("The scene cuts are still being found.", 4000)
        else:
            self.status.showMessage("Find the scene cuts first (X, or Scene cuts).", 5000)
        return False

    def next_scene(self):
        self._jump_scene(1)

    def prev_scene(self):
        self._jump_scene(-1)

    def _jump_scene(self, direction: int):
        """Playhead to the next / previous scene cut; in Fixed length the clip box moves there."""
        if not self.dec or not self._scenes_known():
            return
        info = self.info
        # The playhead stands exactly on a frame time, as the cuts do. The clip box's start is
        # rounded to the frame grid of the average frame rate, which is up to half a frame off
        # a cut in variable-frame-rate video.
        ref = self.sel_start if self.fixed else self.dec.time
        eps = info.frame_duration / 2 if self.fixed else SCENE_EPS
        cuts = self.scene_cuts
        if direction > 0:
            i = bisect_right(cuts, ref + eps)
            t = cuts[i] if i < len(cuts) else None
            if t is None:
                self.status.showMessage("No scene cut after this one.", 3000)
                return
        else:
            i = bisect_left(cuts, ref - eps)
            t = cuts[i - 1] if i > 0 else info.start_time
        if self.fixed:
            self._set_sel_start(t, seek=True)
            if self.sel_start < t - info.frame_duration / 2:
                self.status.showMessage(f"The clip doesn't fit after the cut at {fmt_time(t - info.start_time)}; "
                                        f"it is at the end of the video.", 5000)
        else:
            self.seek_to(t)

    def _scene_around(self, t: float) -> tuple[float, float]:
        """The scene the frame at t (a decoded frame's time) belongs to: (its first frame, its
        end), end exclusive."""
        info = self.info
        eps = SCENE_EPS
        cuts = self.scene_cuts
        i = bisect_right(cuts, t + eps)
        start = cuts[i - 1] if i > 0 else info.start_time
        end = cuts[i] if i < len(cuts) else info.end_time
        return start, end

    def select_scene(self):
        """Mark the scene under the playhead (In on its first frame, Out where the next one starts);
        in Fixed length the clip box moves to its start."""
        if not self.dec or not self._scenes_known():
            return
        start, end = self._scene_around(self.dec.time)
        if self.fixed:
            self._set_sel_start(start, seek=True)
            return
        self.mark_in, self.mark_out = start, end
        self._selection_changed()

    def add_scenes_to_list(self):
        """Every scene, or the scenes between In and Out, as clips of the list. In Fixed length, a
        clip of that length at the start of each scene that is long enough for one."""
        if not self.info or self.clips is None or self._opening or not self._scenes_known():
            return
        self._commit_typed()
        info = self.info
        fd = info.frame_duration
        if self.fixed:
            lo, hi = info.start_time, info.end_time
        else:
            lo, hi = self._export_range() or (info.start_time, info.end_time)
        scenes = scenes_between(self.scene_cuts, lo, hi)
        ranges: list[tuple[float, float]] = []
        if self.fixed:
            length = self._fixed_cut_length()
            # (whole source frames for a video model: its length can end just inside the next scene's first)
            least = length if self._model() is None else self._fixed_nframes() * fd
            ranges = [(a, a + length) for a, b in scenes if b - a >= least - fd / 4]
            why = "shorter than the clip length"
        else:
            ranges = [(a, b) for a, b in scenes if b - a >= 3 * fd - fd / 4]
            why = "shorter than 3 frames"
        skipped = len(scenes) - len(ranges)
        new = [e for e in (self._make_entry(a, b) for a, b in ranges) if not self._listed(e)]
        if not new:
            msg = "Every scene is in the clip list already." if ranges else f"Every scene is {why}."
            self.status.showMessage(msg, 5000)
            return
        if len(new) > 25 and QMessageBox.question(
                self, "Clip list", f"Add {len(new)} scenes to the clip list?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) != QMessageBox.Yes:
            return
        self.clips.entries.extend(new)
        self._save_clips()
        self._refresh_clips()
        msg = f"Added {len(new)} scene{'s' if len(new) != 1 else ''} to the clip list."
        if len(ranges) > len(new):
            msg += f" {len(ranges) - len(new)} already there."
        if skipped:
            msg += f" {skipped} left out ({why})."
        self.status.showMessage(msg, 8000)

    def _same_time(self) -> float:
        """How far apart the times of one clip can be: the list can hold a scene cut's own time or the one an
        export is given, and those differ by the millisecond a container rounds to."""
        return min(0.0015, self.info.frame_duration / 4) if self._ms_times() else SCENE_EPS

    def _listed(self, entry: ClipEntry) -> bool:
        """The clip list holds this clip, made with the picture settings as they are now."""
        return self.clips.find(entry, self._same_time()) is not None

    # ---- fill with clips
    def _fill_ranges(self, source: str) -> list[tuple[int, int]]:
        """What Fill can fill, as [first, end) places on the clip box's frame grid: every scene, the marked
        range or the whole video."""
        info, total = self.info, self._video_frames()
        if source == "scenes":
            times = scenes_between(self.scene_cuts, info.start_time, info.end_time)
        elif source == "marks":   # (a lone In or Out as in _export_range, which is the clip box here)
            times = [(self.mark_in if self.mark_in is not None else info.start_time,
                      self.mark_out if self.mark_out is not None else info.end_time)]
        else:
            return [(0, total)]
        slack = self._grid_slack()

        def place(t: float) -> float:
            return (t - info.start_time) * info.fps

        return [(max(math.ceil(place(a) - slack), 0),
                 total if b >= info.end_time else min(math.floor(place(b) + slack), total)) for a, b in times]

    def _grid_slack(self) -> float:
        """How far (in frames) a frame's time can be from its place on the clip box's grid: there it is a whole
        number but for a container's rounding (as in _video_frames). With a variable frame rate it can be anywhere
        between two: then a range's inside counts."""
        return min(0.0011 * self.info.fps, 0.25) + 1e-3

    def _fill_taken(self) -> set[int]:
        """The places on the frame grid where the clip list holds the very clip that Fill would make there.
        Found from the entries, so that counting stays quick with thousands of clips on either side."""
        info, taken = self.info, set()
        near = self._same_time()
        for e in self.clips.entries:
            i = round((e.start - info.start_time) * info.fps)
            for k in (i, i - 1, i + 1):
                a, b = self._box_range(info.start_time + k * info.frame_duration)
                if abs(a - e.start) <= near and abs(b - e.end) <= near:
                    if e.same_clip(self._make_entry(e.start, e.end)):
                        taken.add(k)
                    break
        return taken

    def _fill_planner(self) -> Planner:
        """Plans the clips for the video, length and list as they are now."""
        ranges = {key: self._fill_ranges(key) for key in ("scenes", "marks", "video")}
        return Planner(ranges, self._fixed_nframes(), self._fill_taken(), self._fill_gone())

    def _fill_gone(self) -> dict[str, Stretches]:
        """What Fill can skip in the open video, by kind. Looked for once, when it is first ticked, and again only
        when what it is found in has changed."""
        info, scores, env, lag = self.info, self.scene_scores, self.envelope, made_up_lag(self.info)
        grid = (info.start_time, info.fps, self._grid_slack(), 0.001 if self._ms_times() else 0.0)
        finds = {}
        if scores is not None and scores.has_brightness:
            finds[BLACK] = (scores, functools.partial(black_stretches, scores, info.end_time))
        if env is not None:
            finds[SILENCE] = (env, functools.partial(silent_stretches, env, info.start_time, info.end_time, lag))
        known = self._fill_known
        for kind, (data, find) in finds.items():
            made_from = (id(data), info.end_time, lag, grid)   # (`find` holds the data: no other one gets its id)
            if kind not in known or known[kind][0] != made_from:
                known[kind] = made_from, Stretches(find, *grid)
        return {kind: known[kind][1] for kind in finds}

    def _skip_state(self, kind: str) -> tuple[bool, str, bool]:
        """(it can be skipped in the open video, else why not, whether reading the video or its sound helps)"""
        if kind == BLACK:
            if self.scene_scores is not None and self.scene_scores.has_brightness:
                return True, "", False
            if self._scene_thread is not None:
                return False, f"Reading the video… {self.sc_progress.value() // 10} %", False
            if self._scene_error:
                return False, f"The video could not be read: {self._scene_error[:120]}", True
            if self.scene_scores is not None:
                return False, "The video has to be read once more: the last read didn't note its brightness", True
            return False, "The video has to be read for this first", True
        if not self.info.has_audio or self.wave.state == NO_SOUND:
            return False, NO_SOUND_HERE, False
        if self.envelope is not None:
            return True, "", False
        if self._wave_thread is not None or self.wave.state == WAVE_FAILED:
            return False, self.wave.message, self._wave_thread is None
        return False, "The sound has to be read for this first", True

    def _read_for_fill(self, kind: str):
        """A button of the Fill dialog. The read goes on when the dialog is closed."""
        if kind == BLACK:
            self._read_brightness()
        else:
            self._read_waveform(asked=True)
        self._tell_fill()   # (also when there was nothing left to read)

    def _tell_fill(self):
        if self._fill_news is not None:
            self._fill_news()

    def _fill_sources(self) -> list[tuple[str, str, bool, str]]:
        info = self.info
        n = len(self.scene_cuts) + 1
        why = ("the scene cuts are still being found" if self._scene_scan_running()
               else "find the scene cuts first (X)")
        marked = self.mark_in is not None or self.mark_out is not None
        a, b = (t if t is not None else end for t, end in ((self.mark_in, info.start_time),
                                                           (self.mark_out, info.end_time)))
        span = f"  ({fmt_time(a - info.start_time)} → {fmt_time(b - info.start_time)})" if marked else ""
        return [("scenes", f"Every scene  ({n})" if self.scene_scores is not None else "Every scene",
                 self.scene_scores is not None, why),
                ("marks", f"The marked range{span}", marked, "set an In or Out mark first, with Fixed length off"),
                ("video", "The whole video", True, "")]

    def fill_with_clips(self):
        """Scenes > Fill with clips: back-to-back clips of the fixed length for the clip list."""
        if not self.info or not self.dec or self.clips is None or self._opening:
            return
        self.stop()
        self._commit_typed()
        turned_on, playhead = not self.fixed, self.dec.time
        if turned_on:
            self.b_fixed.setChecked(True)   # (this also fits the length to the video)
        exact, length = self._out_frames(), length_text(self._fixed_duration())
        if exact is not None:
            text = f"{exact[1]} frame{'s' if exact[1] != 1 else ''} at {rate_text(exact[0])} fps ({length})"
        elif self.fixed_unit == "frames":
            text = f"{self.fixed_frames} source frame{'s' if self.fixed_frames != 1 else ''} ({length})"
        else:
            text = f"{self.fixed_seconds:.2f} s"
        if self.envelope is None and self.info.has_audio and self._wave_thread is None:
            self._load_sound()   # (with the strip hidden nobody has looked for it yet)
        plan, known = self._fill_planner(), (self.scene_scores, self.envelope)

        def count(source: str, gap: int, limit: int, skip: frozenset = frozenset()) -> tuple[int, int, int]:
            new, already, short = plan(source, gap, limit, skip)
            return len(new), short, already

        clips, token = self.clips, self._video_token

        def same_video() -> bool:   # (another one can be opened behind the dialog, which is not about it)
            return self.clips is clips and self._video_token == token

        def left_out(source: str, skip: frozenset) -> str:
            return plan.left_out(source, skip)

        def read(kind: str):
            if same_video():
                self._read_for_fill(kind)

        def news():
            nonlocal plan, known
            if not same_video():
                return
            now = (self.scene_scores, self.envelope)
            changed = any(a is not b for a, b in zip(now, known))
            if changed:
                plan, known = self._fill_planner(), now
            dlg.set_sources(self._fill_sources())
            for kind in SKIPS:
                dlg.set_skip(kind, *self._skip_state(kind))
            if changed:
                dlg.recount()

        dlg = FillDialog(self._fill_sources(), count, text, self, left_out, read)
        self._fill_news = news
        try:
            news()
            accepted = dlg.exec() == QDialog.Accepted
        finally:
            self._fill_news = None
        (source, gap, limit), skip = dlg.choice(), dlg.skip()
        dlg.deleteLater()
        if not same_video() or self._opening:
            return
        if not accepted:
            if turned_on:   # as it was before
                self.b_fixed.setChecked(False)
                self._seek_and_show(playhead)
            return
        # (planned again: a keyframe scan that ended behind the dialog can have moved the cut times)
        info = self.info
        plan = self._fill_planner()
        new, already, short = plan(source, gap, limit, skip)
        clips.entries.extend(self._make_entry(*self._box_range(info.start_time + i * info.frame_duration))
                             for i in new)
        self._save_clips()
        self._refresh_clips()
        msg = f"Added {len(new)} clip{'s' if len(new) != 1 else ''} to the clip list{plan.left_out(source, skip)}."
        if already:
            msg += f" {already} already there."
        if short:
            what = "scene" if source == "scenes" else "range"
            why = "too short for a clip" if skip else "shorter than the clip length"
            msg += f" {short} {what}{'s' if short != 1 else ''} left out ({why})."
        self.status.showMessage(msg, 8000)

    def goto_clip(self, entry: ClipEntry):
        """Show a clip of the list: the marks (or the fixed-length box) and the playhead go to it."""
        if not self.info or not self.dec:
            return
        self.stop()
        if not self.fixed:
            self._mark_clip(entry)
            return
        self._set_sel_start(entry.start, seek=True)
        box = self._make_entry(*self._export_range())
        if not box.same_frames(entry, self._same_time()):
            n = self._clip_number(entry)
            name = f"Clip {n}" if n else "That clip"

            def length(e: ClipEntry) -> str:
                text = f"{e.end - e.start:.2f} s"   # (as the list shows it)
                if not e.out_frames:
                    return text
                return f"{e.out_frames} frame{'s' if e.out_frames != 1 else ''} at {rate_text(e.out_fps)} fps ({text})"
            if length(entry) != length(box):
                what, back = f"{name} is {length(entry)}, but the clip box is {length(box)}.", "length"
            else:   # (uneven frame times: the box is on an even grid)
                what, back = f"{name} does not start or end exactly where the clip box does.", "range"
            self.status.showMessage(f"{what} To get the clip's own {back} back, right-click it > Load this clip's "
                                    f"settings.", 10000)

    def _mark_clip(self, entry: ClipEntry):
        """In, Out and the playhead go to a clip of the list."""
        self.mark_in, self.mark_out = entry.start, entry.end
        self._selection_changed()
        self.seek_to(entry.start)

    # ---- change a listed clip
    def _clip_number(self, entry: ClipEntry) -> int | None:
        """The clip's number in the list of the open video; None when it isn't in it (any more)."""
        entries = self.clips.entries if self.clips is not None else []
        return next((i for i, e in enumerate(entries, 1) if e is entry), None)

    def _clip_to_change(self, entry: ClipEntry) -> int | None:
        """The number of a clip picked in the list's menu, or None when it can't be used: another video was
        opened (or is being opened) while the menu was on screen."""
        return self._clip_number(entry) if self.info and self.dec and not self._opening else None

    @reads_video
    def load_clip(self, entry: ClipEntry):
        """Bring a listed clip back into the window, range and picture settings, so that it can be changed.
        Right afterwards the window's selection is that very clip."""
        n = self._clip_to_change(entry)
        if n is None:
            return
        self.stop()
        # The repair first: it is what can fail, and then nothing may have changed.
        repair = None
        try:
            if entry.repair is not None:
                s, info = entry.repair, self.info
                repair = RepairState.build(RepairSettings(s.corrections, s.base_rotation, s.base_flip),   # (a copy)
                                           info.width, info.height, info.rotation)
            elif entry.repair_data is not None:
                raise ValueError(NO_REPAIR)
        except Exception as e:  # noqa: BLE001 - adjustments that can't be computed
            self.status.showMessage(f"Clip {n}'s settings can't be loaded, so nothing was changed. "
                                    f"{str(e) or type(e).__name__}", 10000)
            return
        self.dec.seek(entry.start)   # (so can reading the video: not after half of the settings are in)
        self._commit_typed()   # (now: a number typed earlier must not come in over the clip's)
        self.view.crop = None   # (or it would be refitted to the clip's frame)
        self.rotation, self.flip = entry.rotation, entry.hflip
        tables = entry.color_tables
        self._set_color(None if tables is None else np.array(tables, dtype=np.uint8), entry.color_desc, show=False)
        self._use_repair(repair, show=False)
        self._update_rot_label()
        self._shown_frame = None   # (the seek below draws the frame as it is turned now, even if it is this one)
        self._load_range(entry)
        if entry.crop is None:
            self._put_crop(None)
        else:
            aspect, choice = self._preset_aspect(), self.aspect_combo.currentText()
            if not aspect or not explains(aspect, *(entry.out_size or entry.crop[2:])):
                aspect, choice = None, "Free"
            self._put_crop(QRectF(*entry.crop), entry.out_size, choice, aspect)
        if self._make_entry(*self._export_range()).same_clip(entry, self._same_time()):
            msg = (f"Clip {n}'s settings are loaded. Change what you need, then right-click it > Replace with "
                   f"current selection.")
        else:   # (a video with uneven frame times, or a list written by hand)
            msg = (f"Clip {n}'s settings are loaded, but not every one could be set exactly. Check the range and "
                   f"the crop before you replace the clip.")
        self.status.showMessage(msg, 10000)

    def _load_range(self, entry: ClipEntry):
        """Select a listed clip's range: with the fixed-length box when it has an exact frame count, or when the
        box as it is set gives this range, else with In and Out. The playhead goes to its start."""
        if entry.out_frames:
            key = self._model_for(entry.out_fps, entry.out_frames)
            if key == "custom":
                self.custom_fps = entry.out_fps
            self._model_wanted = (key, entry.out_frames)   # (from here on as if it had been picked)
            self._restore_fixed_length()
            self._model_changed()
            if not self.fixed:
                self.dec.seek(entry.start)   # (the box opens at the playhead)
                self.b_fixed.setChecked(True)
            self._set_sel_start(entry.start, seek=True)
            return
        if self.fixed and self._model() is None and ClipEntry(
                *self._box_range(self._box_start(entry.start))).same_frames(entry, self._same_time()):
            self._set_sel_start(entry.start, seek=True)
            return
        self.b_fixed.setChecked(False)
        self._mark_clip(entry)

    def _model_for(self, fps: str, frames: int) -> str:
        """The "Frames for" entry for a clip of this many frames at this rate: the one in use if it can be, else
        the first that takes them, else Custom."""
        rate, used = Fraction(fps), self._model()
        if used is not None and Fraction(self._model_fps()) == rate and valid(used, frames):
            return used.key
        return next((m.key for m in MODELS if m.fps and Fraction(m.fps) == rate and valid(m, frames)), "custom")

    def replace_clip(self, entry: ClipEntry):
        """Put the selection, with the picture settings as they are now, in a listed clip's place."""
        n = self._clip_to_change(entry)
        if n is None:
            return
        self._commit_typed()
        rng = self._export_range()
        if rng is None:
            self.status.showMessage(NO_SELECTION, 5000)
            return
        if entry.status in (QUEUED, RUNNING):   # (the export can have started while the menu was open)
            self.status.showMessage(f"Clip {n} is being exported or waits for it, so it can't be replaced now.", 6000)
            return
        new, near = self._make_entry(*rng), self._same_time()
        if entry.same_clip(new, near):
            self.status.showMessage(f"Clip {n} is the current selection already; nothing was changed.", 6000)
            return
        other = self.clips.find(new, near)
        if other is not None:
            self.status.showMessage(f"The current selection is in the list already, as clip "
                                    f"{self._clip_number(other)}; clip {n} was not changed.", 8000)
            return
        new.note = entry.note
        self.clips.entries[n - 1] = new
        self._refresh_clips()
        self.clip_panel.select(new)
        msg = f"Clip {n} replaced."
        if entry.status == DONE:
            msg += " It will be exported again; the file saved earlier is kept."
        self.status.showMessage(msg, 8000)
        self._save_clips()   # (last: its message, that the list could not be saved, matters more)
        self._refresh_clips()   # (again: the save can bring in clips added in another window of the app)

    def _remove_clips(self, entries):
        if self.clips is None:
            return
        entries = [e for e in entries if e.status != RUNNING]   # the one being written finishes first
        self.batch.discard(entries)
        gone = {id(e) for e in entries}
        self.clips.entries = [e for e in self.clips.entries if id(e) not in gone]
        self._save_clips()
        self._refresh_clips()

    def _ask_remove_clips(self, entries):
        """Remove, or Delete on the list. There is no undo: several clips, or a typed note, are asked about first.
        One clip without a note is quick to mark again."""
        clips = self.clips
        gone = [e for e in entries if e.status != RUNNING]
        notes = sum(bool(e.note) for e in gone)
        if clips is None or not gone:
            return
        if len(gone) > 1 or notes:
            if len(gone) == 1:
                what = "the clip and its note"
            else:
                what = f"{len(gone)} clips" + (f" and {notes} note{'s' if notes != 1 else ''}" if notes else "")
            if not self._confirm_removal(what) or self.clips is not clips:
                return
        self._remove_clips(gone)   # (not a clip whose export ended while the question was open: it was not named)

    def _confirm_removal(self, what: str) -> bool:
        return QMessageBox.question(self, "Clip list", f"Remove {what} from the list?\n\nFiles already exported "
                                    "are kept.", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def _clear_clips(self):
        if self.clips is None or not self.clips.entries:
            return
        clips = self.clips
        n = len(clips)
        notes = sum(bool(e.note) for e in clips.entries)
        what = f"all {n} clips" if n > 1 else "the clip"
        if notes:
            what += f" and {notes} note{'s' if notes != 1 else ''}" if n > 1 else " and its note"
        if not self._confirm_removal(what):
            return
        if self.clips is not clips:
            return   # another video finished opening behind the question, which was not about its list
        self._remove_clips(list(self.clips.entries))

    def _reset_clips(self, entries):
        """Export again: saved or failed clips wait for the next "Export list"."""
        for e in entries:
            if e.status in (DONE, FAILED):
                e.status, e.error = PENDING, ""
        self._save_clips()
        self._refresh_clips()

    def export_list(self):
        """Export every clip of the list that is not saved yet, in the background, one by one."""
        if not self.info or self.clips is None:
            return
        if (self.quick_job is not None or self.frames_run is not None or self.files_run is not None
                or self._copy is not None):
            self.status.showMessage("Wait for the export that is running to finish.", 5000)
            return
        waiting = self.clips.waiting()
        if not waiting:
            self.status.showMessage("Nothing in the clip list is waiting to be exported "
                                    "(press A to add the selection).", 5000)
            return
        if not have_ffmpeg():
            QMessageBox.critical(self, "Clip list", NO_FFMPEG)
            return
        if not self.info.keyframes and any(t.token == self._video_token and t.isRunning()
                                           for t in self._probe_threads):
            # (the batch keeps this video's details as they are now: without the keyframes every
            # clip would be re-encoded, and each one would seek from the start of the file)
            self.status.showMessage("The keyframes of this video are still being read; try again in a moment.",
                                    5000)
            return
        # The encode settings are Quick export's, as they are now, for every clip queued here.
        self.batch.add(self.info, self.clips, waiting, load_quick_defaults(), quick_lossless_when_possible(),
                       output_dir())

    def _batch_clip_started(self, name: str, n: int, total: int):
        self.qx_label.setText(f"Exporting clip {n} of {total} → {name}")
        self._show_export_progress(True)
        self.b_quick.setEnabled(False)
        self.b_export.setEnabled(False)

    def _batch_progress(self, f: float):
        self.qx_progress.setValue(int(f * 1000))
        self.clip_panel.update_status()

    def _batch_finished(self, saved: int, failed: int, cancelled: bool):
        self._show_export_progress(False)
        self.b_quick.setEnabled(self.b_play.isEnabled() and not self._exporting())
        self._selection_changed()   # (the Export button is available again)
        # (read here: a cancelled run with clips still queued starts again, and clears it, as
        # soon as this returns)
        save_error = self.batch.save_error
        if save_error:
            QMessageBox.warning(self, "Clip list export",
                                f"The clip list could not be saved during the export ({save_error}).\n\n"
                                f"The clips' statuses are kept for this session only: after a restart "
                                f"the clips that were saved would show as not exported.")
        clips = f"{saved} clip{'s' if saved != 1 else ''}"
        warned = self.batch.warned
        check = (f" {warned} to check (\"saved, check\" in the list): {self.batch.first_warning}" if warned else "")
        if cancelled:
            self.status.showMessage(f"Clip list export cancelled ({clips} saved before that).{check}", 10000)
            return
        self.status.showMessage(f"Clip list exported: {clips} saved" + (f", {failed} failed" if failed else "")
                                + f".{check}", 10000)
        if failed:
            QMessageBox.critical(self, "Clip list export",
                                 f"{failed} clip{'s' if failed != 1 else ''} could not be exported (marked "
                                 f"\"failed\" in the list). The first one:\n\n{self.batch.first_failure}")

    def _lut_for_export(self) -> str | None:
        """The colour LUT file, written again if needed: it lives in the temp folder, where another
        instance's clean-up may have removed it after a day."""
        if self.color_tables is None:
            return None
        return write_cube_1d(self.color_tables)

    def _lut_failed(self, title: str, e: OSError):
        QMessageBox.critical(self, title, f"The colour match could not be written to the temp folder, so nothing "
                                          f"was exported.\n\n{e}")

    def export_clip(self):
        self._commit_typed()
        rng = self._export_range()
        if not self.info or rng is None:
            QMessageBox.information(self, "Export", "Set an In or Out mark first, or enable Fixed length.")
            return
        if self._export_running():
            return
        self.stop()
        try:
            lut = self._lut_for_export()
        except OSError as e:
            self._lut_failed("Export", e)
            return
        if self._source_changed("Export"):
            return
        crop, out_size = self._export_geometry()
        out_fps, out_frames = self._out_frames() or (None, None)
        # (the dialog looks at the frame count itself, to say when that is what rules lossless out)
        dlg = ExportDialog(self.info, rng[0], rng[1], self._lossless_possible(count=False),
                           self.rotation, crop, out_size, self.flip, lut, self,
                           repair=self._repair_export(), out_fps=out_fps, out_frames=out_frames)
        dlg.exported.connect(self._note_export)
        dlg.exec()
        dlg.deleteLater()   # (it and its job hold the export's remap tables and frames otherwise)

    def closeEvent(self, e):
        if self._exporting() and QMessageBox.question(
                self, "Quit", "An export or copy is still running. Quitting stops it, and the file being written is "
                "removed.\n\nQuit and stop it?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            e.ignore()
            return
        self.stop()
        if self.batch.running:   # the clips not written yet stay in their lists for next time
            self.batch.cancel()
            self.batch.wait()
        if self.frames_run is not None:   # (its partial PNGs are removed as it ends)
            self.frames_run.cancel()
            self.frames_run.wait()
        if self.files_run is not None:    # (so is the partial file of a dataset clip or a WAV)
            self.files_run.cancel()
            self.files_run.wait()
        if self.quick_job is not None:  # don't leave ffmpeg running and a half-written clip behind
            self._quick_cancel()
            self.quick_job.wait()
        self._copy_stop()   # (no partial copy stays)
        self._join_ask.stop()
        self._join_close_box()
        self._join_token += 1
        self._probe_token += 1
        self._cancel_probes()
        for t in list(self._scene_threads) + list(self._wave_threads):
            t.cancel()
        for t in self._join_threads:
            t.cancel()
        for t in (list(self._probe_threads) + list(self._scene_threads) + list(self._wave_threads)
                  + list(self._join_threads) + list(self._copy_threads)):
            t.wait()  # a QThread destroyed while running takes the process down with it
        for t in self._save_threads:
            t.join(30)  # frame PNGs still being written: finish them, don't leave half files
        if self.dec:
            self.dec.close()
        self._close_end_view()
        super().closeEvent(e)


def main():
    app = QApplication(sys.argv)
    theme.apply(app)
    # first run: "Choose your look" (Dark/Light); afterwards the saved choice
    theme.apply_mode(app, ensure_theme_chosen(app))
    w = MainWindow()
    w.showMinimized() if background_mode() else w.show()
    if len(sys.argv) > 1:   # (a missing file gets the usual "Open failed"; absolute, so "-clip.mp4" is no option)
        w.open_file(os.path.abspath(sys.argv[1]))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
