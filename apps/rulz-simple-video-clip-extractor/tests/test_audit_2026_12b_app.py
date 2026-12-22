"""Audit 2026-12b, the main window: the video's last frame, frame times rounded to a millisecond (MKV, WebM,
FLV), the fixed-length box, variable-frame-rate playback, crop and aspect, the export dialog's file name.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import os
import subprocess
import time
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest

from test_core import APP, make_video  # noqa: F401  (sets up Qt, the settings file and sys.path)

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QImage, QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox  # noqa: E402

from simplecut import app as appmod  # noqa: E402
from simplecut.cliplist import ClipEntry  # noqa: E402
from simplecut.cropview import VideoView  # noqa: E402
from simplecut.export import ExportSettings, build_command, build_frames_command  # noqa: E402
from simplecut.probe import VideoInfo, have_ffmpeg  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not on PATH")
pytestmark = needs_ffmpeg
NTSC = Fraction(30000, 1001)


def _wait(cond, timeout=30):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        APP.processEvents()
        time.sleep(0.005)
    return cond()


@pytest.fixture(autouse=True)
def boxes(tmp_path, monkeypatch):
    """The user's clip lists stay untouched; no message box can block (each one answers Yes)."""
    for var in ("APPDATA", "LOCALAPPDATA"):
        (tmp_path / var.lower()).mkdir()
        monkeypatch.setenv(var, str(tmp_path / var.lower()))
    seen = []
    for name in ("question", "information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name,
                            staticmethod(lambda *a, _n=name, **k: (seen.append((_n, a)), QMessageBox.Yes)[1]))
    return seen


@pytest.fixture
def window(monkeypatch):
    for name in ("clean_temp", "clean_store", "clean_scores", "clean_envelopes"):
        monkeypatch.setattr(appmod, name, lambda *a, **k: 0)
    monkeypatch.setattr(appmod, "output_dir", lambda: None)
    w = appmod.MainWindow()
    yield w
    w.close()
    w.deleteLater()
    APP.processEvents()


def _open(w, path, scanned=True):
    before = w._video_token
    w.open_file(path)
    assert _wait(lambda: w._video_token != before and w.info is not None and w.dec is not None
                 and w.dec.current is not None)
    if scanned:
        assert _wait(lambda: bool(w.info.keyframes))


def _shade(i):
    return 16 + (i % 100) * 2      # (each frame of a test video has a grey of its own)


def make_timed(path, times, last=None, codec="mpeg4"):
    """A video whose frames are shown at these times (seconds); the last one until `last`."""
    with av.open(path, "w") as out:
        st = out.add_stream(codec, rate=30)
        st.width, st.height, st.pix_fmt = 64, 48, "yuv420p"
        st.codec_context.time_base = Fraction(1, 600)
        st.codec_context.gop_size = 12
        ends = list(times[1:]) + [last if last is not None else times[-1] + 1 / 30]
        for i, (t, e) in enumerate(zip(times, ends)):
            f = av.VideoFrame.from_ndarray(np.full((72, 64), _shade(i), np.uint8), format="yuv420p")
            f.pts, f.time_base = round(t * 600), Fraction(1, 600)
            for pkt in st.encode(f):
                pkt.duration = round((e - t) * 600)
                out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)
    return path


@pytest.fixture(scope="module")
def shades(tmp_path_factory):
    """shades(ext, rate, n, *extra): n frames at `rate`, the i-th one a flat grey of its own."""
    d, made = tmp_path_factory.mktemp("shades"), {}

    def get(ext, rate, n, *extra):
        key = (ext, str(rate), n, extra)
        if key not in made:
            p = str(d / f"v{len(made)}.{ext}")
            raw = b"".join(bytes([_shade(i)]) * (64 * 48) + b"\x80" * (64 * 24) for i in range(n))
            inputs = [e for e in extra if e != "-an"]
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "64x48",
                            "-r", str(rate), "-i", "-", *inputs, "-c:v", "libx264", "-qp", "0", "-g", "15",
                            "-bf", "0", p], input=raw, check=True)
            made[key] = p
        return made[key]
    return get


def _numbers(path, n):
    """Which frames of a `shades` video a file holds."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
    grey = np.frombuffer(raw, np.uint8).reshape(-1, 72 * 64)[:, :48 * 64].mean(axis=1)
    want = np.array([_shade(i) for i in range(n)])
    return [int(np.abs(want - g).argmin()) for g in grey]


# ------------------------------------------------------------------ frame times in whole milliseconds
@pytest.mark.parametrize("ext,rate", [("mkv", 60), ("mkv", NTSC), ("webm", 30), ("flv", 60), ("mp4", 60),
                                      ("mp4", NTSC), ("ts", NTSC)])
def test_the_fixed_length_box_holds_exactly_its_frames(window, shades, tmp_path, ext, rate):
    w, n = window, 60
    if ext == "webm":      # (the same container as .mkv under its other name; H.264 needs the .mkv muxer)
        src = str(tmp_path / "v.webm")
        with open(shades("mkv", rate, n), "rb") as a, open(src, "wb") as b:
            b.write(a.read())
    else:
        src = shades(ext, rate, n)
    _open(w, src)
    w._len_frames_edited(7)
    w.b_fixed.setChecked(True)
    w.sel_to_start()
    fd, t0 = w.info.frame_duration, w.info.start_time
    for k in range(6):
        first = 7 * k
        assert round((w.dec.time - t0) / fd) == first            # the playhead stands on the clip's first frame
        assert abs(w.dec.time - t0 - first * fd) < 0.0011
        w._render_end_view()
        assert abs(w.end_dec.time - t0 - (first + 6) * fd) < 0.0011
        w.go_end()
        assert abs(w.dec.time - t0 - (first + 6) * fd) < 0.0011
        a, b = w._export_range()
        assert b - a == pytest.approx(7 * fd, abs=0.0011)
        out = str(tmp_path / f"o{k}.mkv")
        cmd = build_command(w.info, a, b, out, ExportSettings(mode="nvenc", fps=None, audio="none"))
        i, j = cmd.index("-c:v"), cmd.index("-pix_fmt")
        cmd[i:j] = ["-c:v", "libx264", "-qp", "0"]
        subprocess.run(cmd, check=True, capture_output=True)
        assert _numbers(out, n) == list(range(first, first + 7)), (k, a, b)
        w.sel_next_clip()
    w._set_sel_start(t0 + 14 * fd, seek=True)
    a, b = w._export_range()
    subprocess.run(build_frames_command(w.info, a, b, str(tmp_path), "p", ExportSettings()), check=True,
                   capture_output=True)
    assert len([f for f in os.listdir(tmp_path) if f.endswith(".png")]) == 7
    # a stored clip brings the box and the marks back to the same frame
    w.sel_to_start()
    w.goto_clip(ClipEntry(a, b))
    assert round((w.dec.time - t0) / fd) == 14 and w._export_range() == (a, b)
    w.b_fixed.setChecked(False)
    w.goto_clip(ClipEntry(a, b))
    assert round((w.dec.time - t0) / fd) == 14


@pytest.mark.parametrize("ext", ["mkv", "flv"])
def test_a_fixed_length_lossless_cut_starts_on_its_keyframe(window, shades, tmp_path, ext):
    """The start given to the export is rounded down to a millisecond, which could be before the keyframe."""
    w, n = window, 90
    _open(w, shades(ext, NTSC, n))
    w._len_frames_edited(15)
    w.b_fixed.setChecked(True)
    for first in (0, 15, 30, 45, 60):
        w._set_sel_start(w.info.start_time + first * w.info.frame_duration, seek=True)
        assert w._lossless_possible()
        a, b = w._export_range()
        out = str(tmp_path / f"o.{ext}")
        subprocess.run(build_command(w.info, a, b, out, ExportSettings(mode="lossless")), check=True,
                       capture_output=True)
        assert _numbers(out, n) == list(range(first, first + 15)), first


def test_a_scene_clip_with_a_sliver_of_its_last_frame_holds_that_frame(window, shades, tmp_path, monkeypatch):
    w = window
    _open(w, shades("mkv", 24, 60))
    w._len_seconds_edited(0.21)          # 5.04 frames: 6
    w.b_fixed.setChecked(True)
    monkeypatch.setattr(w, "_scenes_known", lambda: True)
    for first in (4, 15, 25):
        w.scene_cuts = [round(first / 24, 3)]
        w.clips.entries.clear()
        w.add_scenes_to_list()
        e, out = w.clips.entries[-1], str(tmp_path / "o.mkv")
        cmd = build_command(w.info, e.start, e.end, out, ExportSettings(mode="nvenc", fps=None, audio="none"))
        i, j = cmd.index("-c:v"), cmd.index("-pix_fmt")
        cmd[i:j] = ["-c:v", "libx264", "-qp", "0"]
        subprocess.run(cmd, check=True, capture_output=True)
        assert _numbers(out, 60) == list(range(first, first + 6)), first


def test_the_keyframe_buttons_never_get_stuck_on_a_variable_rate_video(window, tmp_path):
    times, t = [], 0.0                   # a 30 fps screen recording: some frames dropped, one early
    for i in range(200):
        times.append(t)
        t += 1 / 15 if i % 31 == 7 else 1 / 60 if i == 50 else 1 / 30
    w = window
    _open(w, make_timed(str(tmp_path / "v.mp4"), times))
    w._len_frames_edited(10)
    w.b_fixed.setChecked(True)
    kfs = [k for k in w.info.keyframes if k < w.info.end_time - 0.5]
    assert len(kfs) > 5
    for direction, go, order in ((1, w.sel_to_start, kfs[1:]), (-1, w.sel_to_end, kfs[::-1])):
        go()
        seen = []
        for _ in range(len(kfs) + 2):
            before = w.sel_start
            w.sel_move_keyframe(direction)
            if w.sel_start != before:
                assert (w.sel_start > before) == (direction > 0)
                seen.append(w.sel_start)
        for k in order:                  # every one was visited
            assert min(abs(s - k) for s in seen) <= w.info.frame_duration / 2 + 1e-6, (direction, k)


def test_a_length_typed_during_the_scan_survives_its_end(window, shades):
    w = window
    _open(w, shades("flv", 25, 50, "-f", "lavfi", "-i", "sine=d=3", "-c:a", "aac"))
    kfs, dts = w.info.keyframes, w.info.keyframe_dts
    w.b_fixed.setChecked(True)
    _type(w.len_sec, "1.3")
    w.info.duration += 1.0               # as before the scan: the length of the sound
    w._keyframes_found(kfs, dts, w._video_token)
    assert w.len_sec.value() == pytest.approx(1.3) and w._fixed_duration() == pytest.approx(1.3)


def test_turning_fixed_length_on_keeps_the_frame(window, shades):
    w = window
    _open(w, shades("mkv", 60, 60))
    w._len_frames_edited(5)
    for _ in range(12):
        w.step_forward()
        t = w.dec.time
        w.b_fixed.setChecked(True)
        assert w.dec.time == t
        w.b_fixed.setChecked(False)


@pytest.mark.parametrize("ext,rate,n", [("mkv", 30, 100), ("mkv", NTSC, 100), ("mkv", 30, 101), ("mkv", 60, 60),
                                        ("mp4", 30, 100), ("mp4", 60, 60)])
def test_the_box_reaches_the_last_frame(window, shades, ext, rate, n):
    w = window
    _open(w, shades(ext, rate, n))
    assert w._video_frames() == n
    w._len_frames_edited(10)
    w.b_fixed.setChecked(True)
    w.sel_to_end()
    w.go_end()
    assert not w.dec.has_next()
    assert w.dec.time - w.info.start_time == pytest.approx((n - 1) / float(rate), abs=0.0011)


# ------------------------------------------------------------------ the last frame
def test_out_near_the_end_of_a_variable_rate_video(window, tmp_path):
    times = [i / 30 for i in range(16)] + [5 + i / 30 for i in range(16)]
    w = window
    _open(w, make_timed(str(tmp_path / "v.mp4"), times))
    for k in (2, 3, 4):
        w.clear_marks()
        w.seek_to(times[-k])
        w.set_out()
        assert w.mark_out == pytest.approx(times[-k], abs=2e-3)      # was the end: frames left out came back
    w.go_end()
    w.set_out()
    assert w.mark_out == w.info.end_time


def test_a_last_frame_that_is_held_longer_is_the_last_one(window, tmp_path):
    w = window
    _open(w, make_timed(str(tmp_path / "v.mp4"), [i / 30 for i in range(40)], last=2.0))
    assert w.info.end_time > w.info.start_time + 1.8
    w.go_end()
    w.set_out()
    assert w.mark_out == w.info.end_time
    w.toggle_play()                                                 # Space there plays from the start
    assert w.play_timer.isActive() and w.dec.time == pytest.approx(w.info.start_time)
    w.stop()


@pytest.mark.parametrize("scanned", (False, True))
def test_the_last_frame_of_an_flv_with_longer_sound(window, shades, monkeypatch, scanned):
    path = shades("flv", 25, 50, "-f", "lavfi", "-i", "sine=d=3", "-c:a", "aac")
    w = window
    if not scanned:
        monkeypatch.setattr(appmod, "scan_keyframes", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no scan")))
    _open(w, path, scanned)
    w.go_end()
    w.set_out()
    assert w.mark_out == w.info.end_time > w.dec.time
    w.toggle_play()
    assert w.play_timer.isActive() and w.dec.time == pytest.approx(w.info.start_time)
    w.stop()


def test_the_scan_can_move_the_end_either_way(window, tmp_path):
    w = window
    _open(w, make_video(str(tmp_path / "v.mp4"), n=50, fps=25))
    kfs, dts, end = w.info.keyframes, w.info.keyframe_dts, w.info.end_time
    real = w.info.set_keyframes

    def scan(change):
        def set_keyframes(*a):
            real(*a)
            w.info.duration += change
        w.info.set_keyframes = set_keyframes
        w._keyframes_found(kfs, dts, w._video_token)

    w.mark_in, w.mark_out = w.info.start_time, end
    scan(+0.4)
    assert w.mark_out == w.timeline.end == w.info.end_time == pytest.approx(end + 0.4)
    scan(-0.4)
    assert w.mark_out == w.timeline.end == w.info.end_time == pytest.approx(end)
    w.mark_out = w.info.start_time + 1.0
    scan(-0.4)
    assert w.mark_out == w.info.start_time + 1.0                    # (a mark elsewhere stays)
    w._len_seconds_edited(1.8)                                      # longer than the 1.6 s that are left
    w.b_fixed.setChecked(True)
    assert w.sel_end <= w.info.end_time + 1e-6
    scan(+0.4)
    assert w._fixed_duration() == 1.8                               # the chosen length is back, it fits now


def test_out_on_the_first_frame_is_refused(window, tmp_path):
    w = window
    _open(w, make_video(str(tmp_path / "v.mp4"), n=50, fps=25))
    w.set_out()
    assert w.mark_out is None and "first frame" in w.status.currentMessage()
    w.set_in()
    w.set_out()
    assert w.mark_in == w.info.start_time and w.mark_out is None    # (the In mark was dropped)


# ------------------------------------------------------------------ playback across a gap
def test_playback_waits_for_the_next_frames_own_time(window, tmp_path, monkeypatch):
    times = [i / 30 for i in range(31)] + [5 + i / 30 for i in range(16)]
    w = window
    _open(w, make_timed(str(tmp_path / "v.mp4"), times))
    now = [0.0]
    monkeypatch.setattr(w, "_clock", lambda: now[0])
    w.seek_to(times[25])
    w.play_timer.start(10 ** 6)        # (playing; the ticks are made by hand)
    shown = []
    for t in (0.9, 1.0, 1.1, 1.5, 3.0, 4.9, 5.0, 5.2):
        now[0] = t
        w._play_tick()
        shown.append(round(w.dec.time, 2))
    assert shown == [0.9, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0, 5.2]
    assert w.play_timer.isActive()
    now[0] = 5.6
    w._play_tick()
    assert not w.play_timer.isActive() and w.dec.time == pytest.approx(5.5, abs=2e-3)
    # far behind, and the clock is inside the gap: the frame before the gap, not the one after it
    w.seek_to(0.0)
    w.play_timer.start(10 ** 6)
    now[0] = 3.0
    w._play_tick()
    assert w.dec.time == pytest.approx(1.0, abs=2e-3)
    w.stop()


# ------------------------------------------------------------------ the fixed length
def test_the_seconds_box_with_the_focus_does_not_change_the_length(window, tmp_path):
    w = window
    _open(w, make_video(str(tmp_path / "v.mp4"), n=150, fps=30, gop=30))
    w._len_frames_edited(48)
    monkey_focus = w.len_sec.hasFocus
    try:
        w.len_sec.hasFocus = lambda: True      # (an off-screen window may never get the real focus)
        w.b_fixed.click()
    finally:
        w.len_sec.hasFocus = monkey_focus
    assert w.sel_end - w.sel_start == pytest.approx(1.6) and w.len_frames.value() == 48


def _type(box, text):
    box.selectAll()
    QTest.keyClicks(box, text)


def test_a_length_that_was_typed_but_not_confirmed_counts(window, tmp_path):
    w = window
    _open(w, make_video(str(tmp_path / "v.mp4"), n=240, fps=30, gop=30))
    _type(w.len_sec, "5")
    w.b_fixed.click()
    assert w.sel_end - w.sel_start == pytest.approx(5.0) and w.len_frames.value() == 150
    _type(w.len_sec, "3")
    w.b_add.click()
    assert w.clips.entries[-1].end - w.clips.entries[-1].start == pytest.approx(3.0)
    _type(w.len_frames, "30")
    w.sel_next_clip()
    assert w.sel_start - w.info.start_time == pytest.approx(1.0)
    _type(w.len_frames, "45")
    w.export_clip = None
    ranges = []
    w._start_frames = lambda items, note="": ranges.append(items[0].end - items[0].start)
    w.save_all_frames()
    assert ranges == [pytest.approx(1.5)]


@pytest.mark.parametrize("n,rate", [(62, NTSC), (41, NTSC), (99, 120), (50, 25), (199, 240)])
def test_a_length_shrunk_to_the_video_has_no_frame_too_many(window, tmp_path, n, rate):
    w = window
    _open(w, make_video(str(tmp_path / "v.mp4"), n=n, fps=rate))
    w._len_seconds_edited(9.0)
    w.b_fixed.setChecked(True)
    assert w._fixed_nframes() == w.len_frames.value() == n
    assert w.sel_end <= w.info.end_time + 1e-6
    assert w.sel_last_frame - w.info.start_time == pytest.approx((n - 1) / float(rate), abs=1e-4)


def test_next_clip_says_when_no_full_clip_fits(window, tmp_path):
    w = window
    _open(w, make_video(str(tmp_path / "v.mp4"), n=49, fps=24))
    w._len_seconds_edited(1.01)                                     # 25 frames
    w.b_fixed.setChecked(True)
    w.sel_to_start()
    w.status.clearMessage()
    w.sel_next_clip()
    assert "No room" in w.status.currentMessage()
    w._len_seconds_edited(1.0)
    w.sel_to_start()
    w.status.clearMessage()
    w.sel_next_clip()
    assert not w.status.currentMessage() and w.sel_start == pytest.approx(w.info.start_time + 1.0)


# ------------------------------------------------------------------ crop and aspect
def _mouse(view, kind, x, y):
    p = QPointF(x, y)
    held = Qt.NoButton if kind == QEvent.MouseButtonRelease else Qt.LeftButton
    e = QMouseEvent(kind, p, p, Qt.LeftButton if kind != QEvent.MouseMove else Qt.NoButton, held, Qt.NoModifier)
    {QEvent.MouseButtonPress: view.mousePressEvent, QEvent.MouseMove: view.mouseMoveEvent,
     QEvent.MouseButtonRelease: view.mouseReleaseEvent}[kind](e)


@pytest.mark.parametrize("change", ("rotate", "flip", "frame", "off"))
def test_a_change_under_a_drag_ends_the_drag(change):
    v = VideoView()
    v.resize(320, 180)
    v.set_frame(QImage(320, 180, QImage.Format_RGB32), 320, 180)
    v.set_crop_enabled(True)
    v.crop = QRectF(10, 40, 300, 100)
    _mouse(v, QEvent.MouseButtonPress, 100, 90)
    _mouse(v, QEvent.MouseMove, 105, 92)
    if change == "rotate":
        v.rotate_crop_cw(180)
        v.set_frame(QImage(180, 320, QImage.Format_RGB32), 180, 320)
    elif change == "flip":
        v.flip_crop_h()
    elif change == "frame":
        v.set_frame(QImage(200, 100, QImage.Format_RGB32), 200, 100)
    else:
        v.set_crop_enabled(False)
    before = QRectF(v.crop)
    _mouse(v, QEvent.MouseMove, 90, 80)
    _mouse(v, QEvent.MouseButtonRelease, 90, 80)
    assert v.crop == before
    assert QRectF(0, 0, *v.frame_size).contains(v.crop)
    v.deleteLater()


def test_a_new_video_ends_the_drag(window, tmp_path):
    w = window
    p = make_video(str(tmp_path / "v.mp4"), n=20, fps=25)
    _open(w, p)
    w.b_crop.setChecked(True)
    w.view._drag = ("move", QPointF(5, 5), QRectF(0, 0, 50, 50))
    _open(w, p)
    assert w.view._drag is None and w.view.crop is None


@pytest.fixture
def cropping(window, tmp_path):
    w = window
    _open(w, make_video(str(tmp_path / "v.mp4"), n=20, fps=25))
    w.aspect_combo.setCurrentText("Free")
    w.rb_native.setChecked(True)
    w.b_crop.setChecked(True)
    return w


def _preset(value):
    return next(k for k, v in appmod.ASPECT_PRESETS.items() if isinstance(v, float) and abs(v - value) < 1e-3)


def test_crop_off_and_on_keeps_the_typed_output_size(cropping, tmp_path):
    w = cropping
    w.rb_scale.setChecked(True)
    w.out_w.setValue(1920)
    w.out_h.setValue(1080)
    w.b_crop.setChecked(False)
    w.b_crop.setChecked(True)
    assert w._export_geometry()[1] == (1920, 1080)
    _open(w, make_video(str(tmp_path / "v2.mp4"), n=20, fps=25))     # a new video starts from its own size
    w.rotate()                                                      # (no box yet: nothing to turn in the panel)
    w.b_crop.setChecked(True)
    crop, size = w._export_geometry()
    assert size == crop[2:]


def test_rotating_with_scale_to_keeps_the_chosen_aspect(cropping):
    w = cropping
    w.rb_scale.setChecked(True)
    w.out_w.setValue(640)
    w.out_h.setValue(480)
    for size in ((480, 640), (640, 480)):
        w.rotate()
        assert w.aspect_combo.currentText() == "Free" and w._export_geometry()[1] == size
    w.aspect_combo.setCurrentText(_preset(16 / 9))
    w.out_w.setValue(500)
    assert w._export_geometry()[1] == (500, 280)
    w.rotate()
    assert w.aspect_combo.currentText() == _preset(9 / 16) and w._export_geometry()[1] == (280, 500)


@pytest.mark.parametrize("scale", (False, True))
def test_the_ratio_field_goes_away_with_the_custom_aspect(cropping, scale):
    w = cropping
    w.aspect_combo.setCurrentText(_preset(21 / 9))
    if scale:
        w.rb_scale.setChecked(True)
    w.rotate()
    assert w.aspect_edit.isVisibleTo(w) and w.aspect_edit.text() == "1:2.333"
    w.rotate()
    assert w.aspect_combo.currentText() == _preset(21 / 9) and not w.aspect_edit.isVisibleTo(w)


# ------------------------------------------------------------------ dialogs
def _dialog(tmp_path, monkeypatch, typed, mode="nvenc"):
    outs = []

    def job(info, start, end, out, st, parent=None):
        outs.append(out)
        raise ValueError("stop here")
    monkeypatch.setattr(appmod, "make_export_job", job)
    (tmp_path / "src").mkdir(exist_ok=True)
    src = tmp_path / "src" / "v.mkv"
    src.write_bytes(b"source")
    info = VideoInfo(path=str(src), width=160, height=96, fps=25.0, duration=10.0, container="matroska,webm")
    dlg = appmod.ExportDialog(info, 1.0, 2.0, lossless_ok=True)
    (dlg.rb_lossless if mode == "lossless" else dlg.rb_nvenc).setChecked(True)
    dlg.out_path.setText(typed)
    dlg._export()
    shown = dlg.out_path.text()
    dlg.deleteLater()
    return outs, shown


@pytest.mark.parametrize("typed,mode,name", [
    ("my clip.mp4", "nvenc", "my clip.mp4"), ("my clip", "nvenc", "my clip.mp4"),
    ("my clip", "lossless", "my clip.mkv"),
    ("clip v1.2", "nvenc", "clip v1.2.mp4"), ("my clip.", "nvenc", "my clip.mp4"), ("a.MOV", "lossless", "a.MOV"),
    (".mp4", "nvenc", ".mp4")])
def test_a_bare_output_name_goes_beside_the_source_with_an_extension(tmp_path, monkeypatch, typed, mode, name):
    outs, shown = _dialog(tmp_path, monkeypatch, typed, mode)
    assert shown == str(tmp_path / "src" / name)
    assert outs == [appmod.partial_name(shown)]


def test_a_bare_output_name_goes_to_the_output_folder(tmp_path, monkeypatch, boxes):
    monkeypatch.setattr(appmod, "output_dir", lambda: str(tmp_path / "out"))
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "x.mp4").write_bytes(b"old")
    _, shown = _dialog(tmp_path, monkeypatch, "x")
    assert shown == str(tmp_path / "out" / "x.mp4")
    assert [b[0] for b in boxes][:1] == ["question"]                 # the file with the added extension exists


def test_a_folder_is_no_output_name(tmp_path, monkeypatch, boxes):
    (tmp_path / "out").mkdir()
    outs, _ = _dialog(tmp_path, monkeypatch, str(tmp_path / "out"))
    assert outs == [] and [b[0] for b in boxes] == ["warning"]


def test_a_clear_answered_after_another_video_opened_clears_nothing(window, tmp_path, monkeypatch):
    w = window
    _open(w, make_video(str(tmp_path / "a.mp4"), n=20, fps=25))
    w.clips.entries.append(ClipEntry(0.0, 0.4))
    first, other = w.clips, SimpleNamespace(entries=[ClipEntry(0.0, 0.2)], save=lambda: True, save_error="")

    def answer(*a, **k):
        w.clips = other
        return QMessageBox.Yes
    monkeypatch.setattr(QMessageBox, "question", staticmethod(answer))
    w._clear_clips()
    assert len(other.entries) == 1 and len(first.entries) == 1


def test_nothing_that_ends_up_on_the_next_video_starts_while_it_opens(window, tmp_path, monkeypatch):
    w = window
    _open(w, make_video(str(tmp_path / "a.mp4"), n=20, fps=25))

    def refuse(*a, **k):
        raise AssertionError("opened a dialog")
    monkeypatch.setattr(appmod, "ColorMatchDialog", refuse)
    monkeypatch.setattr(w, "_frame_rgb", refuse)
    monkeypatch.setattr(w, "_frame_image", refuse)
    monkeypatch.setattr(w, "_scenes_known", refuse)
    w._opening = True
    w.match_color()
    w.open_repair()
    w.add_scenes_to_list()
    w._opening = False


@pytest.mark.skipif(bool(appmod.REPAIR_UNAVAILABLE), reason="needs OpenCV")
def test_adjustments_that_cannot_be_computed_keep_the_earlier_repair(window, tmp_path, monkeypatch, boxes):
    from simplecut.repair import window as repair_window
    from simplecut.repair.pipeline import Corrections
    w = window
    _open(w, make_video(str(tmp_path / "a.mp4"), n=20, fps=25))
    earlier = w.repair
    dlg = SimpleNamespace(exec=lambda: QDialog.Accepted, result=Corrections(), deleteLater=lambda: None)
    monkeypatch.setattr(repair_window, "AdjustmentsWindow", lambda *a, **k: dlg)

    def build(*a, **k):
        raise TypeError("bad lines")
    monkeypatch.setattr(appmod, "RepairState", SimpleNamespace(build=build))
    w.open_repair()
    assert w.repair is earlier
    assert [b[0] for b in boxes] == ["critical"] and "bad lines" in boxes[0][1][2]


def test_the_open_dialog_lists_every_supported_type(window, monkeypatch):
    asked = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (asked.append(a[3]), ("", ""))[1]))
    window.open_dialog()
    videos = asked[0].split(";;")[0]
    for ext in "mp4 mkv mov avi ts m2ts mts webm flv wmv m4v 3gp mpg mpeg vob".split():
        assert f"*.{ext} " in videos.replace(")", " ")
