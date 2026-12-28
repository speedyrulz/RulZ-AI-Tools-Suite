"""Clips for video models in the main window: "Frames for" and the fixed length counted in exported frames, what
each way of exporting makes of it (dialog, Quick export, clip list, PNG frames), and Fill with clips.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
CPU only: libx264 stands in for the NVENC encoder.
"""
import os
import subprocess
import time
from fractions import Fraction

import av
import numpy as np
import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QDialog, QMessageBox  # noqa: E402

from simplecut import app as appmod, cliplist, defaults, theme  # noqa: E402
from simplecut.cliplist import DONE, ClipEntry, ClipList  # noqa: E402
from simplecut.export import FRAMES_OFF_PREFIX, ExportJob, ExportSettings, count_frames, make_export_job  # noqa: E402
from simplecut.framegrid import MODELS, model, seconds, valid  # noqa: E402
from simplecut.probe import have_ffmpeg  # noqa: E402
from simplecut.scenes import SceneScores  # noqa: E402

pytestmark = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not on PATH")
NTSC = "30000/1001"
FILM = "24000/1001"


# ------------------------------------------------------------------ set-up
@pytest.fixture(autouse=True)
def own_settings(tmp_path, monkeypatch):
    """Settings and clip lists of this test alone."""
    monkeypatch.setenv(defaults.SETTINGS_ENV, str(tmp_path / "settings.ini"))
    for var in ("APPDATA", "LOCALAPPDATA"):
        (tmp_path / var.lower()).mkdir()
        monkeypatch.setenv(var, str(tmp_path / var.lower()))


@pytest.fixture(autouse=True)
def boxes(monkeypatch):
    """No message box can block (each one answers Yes)."""
    seen = []
    for name in ("question", "information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name,
                            staticmethod(lambda *a, _n=name, **k: (seen.append((_n, a)), QMessageBox.Yes)[1]))
    return seen


@pytest.fixture
def make_window(monkeypatch):
    for name in ("clean_temp", "clean_store", "clean_scores", "clean_envelopes"):
        monkeypatch.setattr(appmod, name, lambda *a, **k: 0)
    monkeypatch.setattr(appmod, "output_dir", lambda: None)
    made = []

    def make():
        made.append(appmod.MainWindow())
        return made[-1]
    yield make
    for w in made:
        w.close()
        w.deleteLater()
    APP.processEvents()


@pytest.fixture
def window(make_window):
    return make_window()


def _wait(cond, timeout=30):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        APP.processEvents()
        time.sleep(0.005)
    return cond()


def _open(w, path):
    before = w._video_token
    w.open_file(path)
    assert _wait(lambda: w._video_token != before and w.info is not None and w.dec is not None
                 and w.dec.current is not None and bool(w.info.keyframes))


def _shade(i):
    return 16 + (i % 100) * 2      # (each frame of a test video has a grey of its own)


@pytest.fixture(scope="module")
def shades(tmp_path_factory):
    """shades(ext, rate, n, gop): n frames at `rate`, the i-th one a flat grey of its own."""
    d, made = tmp_path_factory.mktemp("shades"), {}

    def get(ext, rate, n, gop=15):
        key = ext, str(rate), n, gop
        if key not in made:
            p = str(d / f"v{len(made)}.{ext}")
            raw = b"".join(bytes([_shade(i)]) * (64 * 48) + b"\x80" * (64 * 24) for i in range(n))
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "64x48",
                            "-r", str(rate), "-i", "-", "-c:v", "libx264", "-qp", "0", "-g", str(gop),
                            "-keyint_min", str(gop), "-sc_threshold", "0", "-bf", "0", p], input=raw, check=True)
            made[key] = p
        return made[key]
    return get


@pytest.fixture
def on_cpu(monkeypatch):
    """The app's own export jobs, encoding with libx264; (the settings of each one)."""
    made = []

    def make(info, start, end, out, s, parent=None):
        made.append(s)
        job = make_export_job(info, start, end, out, s, parent)
        assert isinstance(job, ExportJob)
        if s.mode != "lossless":
            c = job.cmds[-1]
            i = c.index("-c:v")
            job.cmds = [c[:i] + ["-c:v", "libx264", "-qp", "0"] + c[c.index("-pix_fmt", i):]]
        return job
    monkeypatch.setattr(appmod, "make_export_job", make)
    monkeypatch.setattr(cliplist, "make_export_job", make)
    return made


def _pick(w, key):
    """Choose an entry of "Frames for" as a click does."""
    i = w.model_combo.findData(key)
    w.model_combo.setCurrentIndex(i)
    w.model_combo.activated.emit(i)


def _type(box, text):
    """Type a value and confirm it with Enter."""
    box.lineEdit().setText(text) if hasattr(box, "lineEdit") else box.setText(text)
    QTest.keyClick(box, Qt.Key_Return)


def _shown(w):
    return w.len_sec.text(), w.len_frames.text()


def _own(w):
    return w.fixed_unit, w.fixed_seconds, w.fixed_frames


def _scenes(w, *frames):
    """Scene cuts at these frames, as a finished search leaves them."""
    info = w.info
    n = w._video_frames()
    times = [info.start_time + i * info.frame_duration for i in range(n)]
    score = np.zeros(n, np.float32)
    score[list(frames)] = 90
    w.scene_scores = SceneScores(np.asarray(times), score, score.copy())
    w._refresh_scenes()
    assert [round((t - info.start_time) * info.fps) for t in w.scene_cuts] == list(frames)


def _fill(monkeypatch, w, source=None, gap=0, limit=0, accept=True, during=None):
    """Run Fill with clips with these choices; what the dialog showed: (count text, sources, clip text)."""
    seen = {}

    def run(dlg):
        if source is not None:
            assert dlg.radios[source].isEnabled()
            dlg.radios[source].setChecked(True)
        dlg.gap.setValue(gap)
        dlg.limit.setValue(limit)
        labels = [lab.text() for lab in dlg.findChildren(appmod.QLabel)]
        seen.update(ok=dlg.ok_btn.text(), usable=dlg.ok_btn.isEnabled(), summary=dlg.summary.text(), labels=labels,
                    sources={k: rb.isEnabled() for k, rb in dlg.radios.items()}, first=source or dlg.choice()[0],
                    fixed=w.fixed)
        if during is not None:
            during()
        return QDialog.Accepted if accept else QDialog.Rejected
    monkeypatch.setattr(appmod.FillDialog, "exec", run)
    w.fill_with_clips()
    return seen


def _places(w):
    """The listed clips' first frames, counted in the source."""
    return [round((e.start - w.info.start_time) * w.info.fps) for e in w.clips.entries]


def _numbers(path, n):
    """Which frames of a `shades` video a file holds (n: how many the video has, at most 100)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
    grey = np.frombuffer(raw, np.uint8).reshape(-1, 72 * 64)[:, :48 * 64].mean(axis=1)
    want = np.array([_shade(i) for i in range(n)])
    return [int(np.abs(want - g).argmin()) for g in grey]


def _decoded(path):
    with av.open(path) as c:
        return sum(1 for _ in c.decode(video=0))


# ------------------------------------------------------------------ the length and its boxes
def test_the_menu_holds_the_models_and_is_off_at_first(window):
    c = window.model_combo
    assert [c.itemText(i) for i in range(c.count())] == ["Source video"] + [m.label for m in MODELS]
    assert c.currentData() == "" and window._model() is None
    assert _shown(window)[1].endswith(" frames") and not window.model_rate.isVisibleTo(window)


@pytest.mark.parametrize("rate", ["24", "25", NTSC, "30", "60"])
def test_the_length_is_the_models_frames_at_its_rate(window, shades, rate):
    w = window
    _open(w, shades("mp4", rate, 90))
    w.b_fixed.setChecked(True)
    for key, frames in (("wan22_14b", 21), ("wan22_5b", 33), ("ltx", 17), ("h3", 22), ("custom", 7)):
        _pick(w, key)
        _type(w.len_frames, str(frames))
        fps = model(key).fps or "24"
        assert (w.frame_model, w.model_frames) == (key, frames)
        assert w._fixed_duration() == pytest.approx(frames / float(fps), abs=1e-12)
        # (counted exactly: how many source frames begin inside the clip)
        exact = Fraction(frames) / Fraction(fps) * Fraction(rate)
        assert w._fixed_nframes() == -(-exact.numerator // exact.denominator)
        a, b = w._export_range()
        assert b - a == pytest.approx(seconds(frames, fps), abs=1e-9)
        assert _shown(w) == (f"{frames / float(fps) + 1e-9:.3f} s", f"{frames} frames @ {fps}")


def test_typed_and_stepped_lengths_snap_to_valid_counts(window, shades):
    w = window
    _open(w, shades("mp4", 30, 90))
    w.b_fixed.setChecked(True)
    _pick(w, "wan22_14b")
    for typed, got in (("20", 21), ("22", 21), ("23", 25), ("1", 5), ("25", 25)):
        _type(w.len_frames, typed)
        assert w.model_frames == got and w.len_frames.value() == got
    w.len_frames.stepUp()
    assert w.model_frames == 29
    w.len_frames.stepDown()
    w.len_frames.stepDown()
    assert w.model_frames == 21
    _type(w.len_sec, "2")                       # 32 frames: 33 is nearest
    assert w.model_frames == 33 and w.len_sec.text() == "2.063 s"
    _pick(w, "h3")                              # (33 is no count of 17n+5)
    assert w.model_frames == 39
    w.len_sec.stepUp()
    assert w.model_frames == 56
    w.len_sec.stepDown()
    assert w.model_frames == 39
    assert valid(model("h3"), w.model_frames)


@pytest.mark.parametrize("fps", ["1", "23.976", "60", "240", "1000"])
def test_the_seconds_box_steps_one_count_at_a_time(window, fps):
    w = window
    w.frame_model, w.custom_fps, w.model_frames = "custom", fps, 3
    w._sync_length_boxes()
    for want in (4, 5, 6, 7, 6, 5, 4, 3, 2, 1, 1):
        w.len_sec.stepUp() if want > w.model_frames else w.len_sec.stepDown()
        assert w.model_frames == want


def test_the_largest_length_stays_within_the_box(window):
    w = window
    _pick(w, "wan22_14b")
    w.len_frames.setValue(10_000_000)
    assert valid(model("wan22_14b"), w.model_frames) and w.len_frames.value() == w.model_frames


def test_turning_the_model_off_brings_the_own_length_back(window, shades):
    w = window
    _open(w, shades("mp4", 30, 90))
    w.b_fixed.setChecked(True)
    _type(w.len_sec, "1.27")
    before, shown = _own(w), _shown(w)
    _pick(w, "ltx")
    _type(w.len_frames, "41")
    _type(w.len_sec, "1")
    assert _own(w) == before
    _pick(w, "")
    assert _own(w) == before and _shown(w) == shown and w._out_frames() is None
    assert w.len_frames.singleStep() == 1 and w.len_sec.singleStep() == 0.5
    _type(w.len_frames, "12")
    _pick(w, "ltx")
    assert w.model_frames == 25                 # (the model's own last count)
    _pick(w, "")
    assert w._fixed_nframes() == 12 and w.fixed_unit == "frames"


def test_the_custom_rate_is_checked(window, shades):
    w = window
    _open(w, shades("mp4", 30, 90))
    w.b_fixed.setChecked(True)
    _pick(w, "custom")
    assert w.model_rate.isVisibleTo(w.sel_panel) and w.model_rate.text() == "24"
    _type(w.len_frames, "12")
    _type(w.model_rate, "12")
    assert w._out_frames() == ("12", 12) and w._fixed_duration() == 1.0
    for bad in ("", "abc", "0", "0.5", "1001", "1/0", "Same as source"):
        _type(w.model_rate, bad)
        assert w.custom_fps == "12" and w.model_rate.text() == "12"
        assert "frame rate" in w.status.currentMessage()
    # typed, not confirmed: a button takes it in
    w.model_rate.setText("24000 / 1001")
    w.add_to_list()
    assert (w.clips.entries[0].out_fps, w.clips.entries[0].out_frames) == (FILM, 12)
    assert w.len_frames.text() == "12 frames @ 23.976"
    _pick(w, "ltx")
    assert not w.model_rate.isVisibleTo(w.sel_panel) and w._out_frames()[0] == "24"


def test_a_video_too_short_lowers_the_count_for_that_video_only(window, shades):
    w = window
    _pick(w, "wan22_14b")
    w.len_frames.setValue(81)                   # 5.06 s
    _open(w, shades("mp4", 30, 90))             # 3 s
    assert w.model_frames == 81
    w.b_fixed.setChecked(True)
    assert w.model_frames == 45 and w.frame_model == "wan22_14b"
    assert w.len_frames.text() == "45 frames @ 16"
    assert "81 frames at 16 fps" in w.status.currentMessage()
    a, b = w._export_range()
    assert a == w.info.start_time and b <= w.info.end_time + 0.001
    _open(w, shades("mp4", 30, 180))            # 6 s
    w.b_fixed.setChecked(True)
    assert w.model_frames == 81 and w.len_frames.text() == "81 frames @ 16"
    assert defaults.load_frame_model()[:2] == ("wan22_14b", 81)


def test_a_video_shorter_than_every_count_turns_the_model_off_for_it(window, shades):
    w = window
    _open(w, shades("mp4", 30, 90))
    w.b_fixed.setChecked(True)
    _type(w.len_frames, "6")
    _pick(w, "ltx")
    _type(w.len_frames, "49")
    _open(w, shades("mp4", 30, 8))              # 0.27 s; LTX takes 9 frames = 0.375 s
    w.b_fixed.setChecked(True)
    assert w.frame_model == "" and w.model_combo.currentData() == "" and w._fixed_nframes() == 6
    assert "too short for LTX" in w.status.currentMessage()
    w.add_to_list()
    assert w.clips.entries[0].out_frames is None
    _pick(w, "ltx")                             # (asked again: the same answer)
    assert w.frame_model == "" and "too short for LTX" in w.status.currentMessage()
    _open(w, shades("mp4", 30, 90))
    w.b_fixed.setChecked(True)
    assert w._out_frames() == ("24", 49) and w.model_combo.currentData() == "ltx"
    assert defaults.load_frame_model()[:2] == ("ltx", 49)


def test_a_model_off_for_one_video_stays_off_when_the_user_says_so(window, shades):
    w = window
    _pick(w, "ltx")
    _open(w, shades("mp4", 30, 8))
    w.b_fixed.setChecked(True)
    assert w.frame_model == ""
    _pick(w, "")
    _open(w, shades("mp4", 30, 90))
    w.b_fixed.setChecked(True)
    assert w._out_frames() is None and defaults.load_frame_model()[0] == ""


def test_the_model_is_remembered(make_window, shades):
    w = make_window()
    _open(w, shades("mp4", 30, 90))
    w.b_fixed.setChecked(True)
    _pick(w, "custom")
    _type(w.model_rate, "12.5")
    _type(w.len_frames, "10")
    _open(w, shades("mp4", 25, 60))
    w.b_fixed.setChecked(True)
    assert w._out_frames() == ("12.5", 10)
    w2 = make_window()
    assert (w2.frame_model, w2.model_frames, w2.custom_fps) == ("custom", 10, "12.5")
    assert _shown(w2) == ("0.800 s", "10 frames @ 12.5") and w2.model_rate.isVisibleTo(w2.sel_panel)


def test_a_stored_rate_that_cannot_be_used_is_replaced(make_window):
    defaults.save_frame_model("custom", 81, "1e-300")
    w = make_window()
    assert w.custom_fps == "24" and w.len_frames.text() == "81 frames @ 24"


@pytest.mark.parametrize("with_video", [True, False])
def test_saving_preferences_leaves_the_model_alone(window, shades, monkeypatch, with_video):
    w = window
    if with_video:
        _open(w, shades("mp4", 30, 90))
        w.b_fixed.setChecked(True)
    _pick(w, "wan22_5b")
    w.len_frames.setValue(33)                   # (the box takes no keys while no video is open)

    def save(dlg):
        ui = defaults.load_ui_defaults()
        ui.fixed_unit, ui.fixed_seconds, ui.fixed_frames = "seconds", 1.5, 40
        defaults.save_ui_defaults(ui)
        return QDialog.Accepted
    monkeypatch.setattr(appmod.PreferencesDialog, "exec", save)
    w.edit_preferences()
    assert (w.frame_model, w.model_frames) == ("wan22_5b", 33) and w.len_frames.text() == "33 frames @ 24"
    assert defaults.load_frame_model()[:2] == ("wan22_5b", 33)
    _pick(w, "")
    assert _own(w) == ("seconds", 1.5, 40) and w.len_sec.text() == "1.50 s"


def test_the_keyframe_scan_keeps_the_model(window, shades):
    w = window
    _open(w, shades("mp4", 30, 90))
    w.b_fixed.setChecked(True)
    _pick(w, "wan22_14b")
    assert w.model_frames == 45
    info = w.info
    kfs, dts = list(info.keyframes), dict(info.keyframe_dts)
    info.duration = 2.0                         # (as if the scan found the video to be longer)
    w._restore_fixed_length()
    w._set_sel_start(info.start_time, seek=False)
    assert w.model_frames == 29
    info.last_pts = None

    class Dts(dict):
        last_pts = info.start_time + 89 / 30
    w._keyframes_found(kfs, Dts(dts), w._video_token)
    assert info.duration == pytest.approx(3.0) and w.model_frames == 45
    assert "too short for 81 frames" in w.status.currentMessage()   # (not wiped by the scan's own message)


def test_the_new_boxes_follow_the_windows_focus_rules(window, shades):
    w = window
    boxes = (w.model_combo, w.model_rate)
    assert all(b.focusPolicy() == Qt.ClickFocus | Qt.TabFocus and not b.isEnabled() for b in boxes)
    _open(w, shades("mp4", 30, 90))
    assert all(b.isEnabled() for b in boxes)
    w.show()
    w.b_fixed.setChecked(True)
    _pick(w, "custom")
    for b in boxes:
        b.setFocus()
        ev = QKeyEvent(QEvent.ShortcutOverride, Qt.Key_PageDown, Qt.NoModifier)
        assert w.eventFilter(b, ev) and ev.isAccepted()
        assert w.eventFilter(b, QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
        assert not b.hasFocus()
    w.close_video()
    assert not any(b.isEnabled() for b in boxes)


@pytest.mark.parametrize("mode", [theme.DARK, theme.LIGHT])
def test_a_model_does_not_widen_the_window(window, shades, mode):
    w = window
    theme.apply(APP)
    theme.apply_mode(APP, mode)
    try:
        _open(w, shades("mp4", 30, 90))
        w.b_fixed.setChecked(True)
        APP.processEvents()
        before = w.minimumSizeHint().width()
        assert w.sel_panel.minimumSizeHint().width() < before   # (another row sets it, as before)
        for m in MODELS:
            _pick(w, m.key)
            APP.processEvents()
            assert w.minimumSizeHint().width() <= before
            assert w.sel_panel.minimumSizeHint().width() < before
    finally:
        APP.setStyleSheet("")


# ------------------------------------------------------------------ the box
@pytest.mark.parametrize("rate,key,frames", [(25, "wan22_5b", 25), (30, "wan22_14b", 33), (30, "wan22_5b", 41),
                                             (NTSC, "wan22_5b", 41)])
def test_stepping_and_playing_reach_the_clips_last_frame(window, shades, rate, key, frames):
    """(25 frames at 24 fps are 26.04 frames at 25 fps: only a sliver of the last one)"""
    w = window
    _open(w, shades("mp4", rate, 90))
    w.b_fixed.setChecked(True)
    _pick(w, key)
    _type(w.len_frames, str(frames))
    w._set_sel_start(w.info.start_time + 5 * w.info.frame_duration, seek=True)
    last = 5 + w._fixed_nframes() - 1
    for _ in range(80):
        w.step_forward()
    assert round((w.dec.time - w.info.start_time) * w.info.fps) == last
    w.go_end()
    assert round((w.dec.time - w.info.start_time) * w.info.fps) == last
    w._clock = lambda: w.sel_last_frame + 0.5 * w.info.frame_duration
    w.play_timer.start(1000)
    w._play_tick()
    assert w.play_timer.isActive()              # (the last frame stays up for its time)
    w._clock = lambda: w.sel_last_frame + w.info.frame_duration
    w._play_tick()
    assert not w.play_timer.isActive()


def test_next_clip_goes_on_with_the_first_frame_not_in_the_clip(window, shades):
    w = window
    _open(w, shades("mp4", 30, 90))
    w.b_fixed.setChecked(True)
    _pick(w, "wan22_14b")
    _type(w.len_frames, "13")                   # 24.4 source frames
    w.sel_to_start()
    w.sel_next_clip()
    assert w.sel_start == pytest.approx(w.info.start_time + 25 / 30)
    w.sel_to_end()
    assert w.sel_start == pytest.approx(w.info.start_time + 65 / 30)


# ------------------------------------------------------------------ the clip list
def test_a_listed_clip_carries_the_count_only_in_fixed_length(window, shades):
    w = window
    _open(w, shades("mp4", 30, 90))
    _pick(w, "wan22_14b")
    _type(w.len_frames, "13")
    w.mark_in, w.mark_out = w.info.start_time, w.info.start_time + 1.0
    w._selection_changed()
    w.add_to_list()
    w.b_fixed.setChecked(True)
    w.sel_to_start()
    w.add_to_list()
    _pick(w, "")
    w.add_to_list()
    plain, exact, own = w.clips.entries
    assert (plain.out_fps, plain.out_frames) == (own.out_fps, own.out_frames) == (None, None)
    assert (exact.out_fps, exact.out_frames) == ("16", 13)
    assert exact.end - exact.start == pytest.approx(13 / 16, abs=1e-9)
    kept = ClipList.load(w.info.path).entries
    assert [(e.out_fps, e.out_frames) for e in kept] == [(None, None), ("16", 13), (None, None)]


def test_add_scenes_carries_the_count(window, shades):
    w = window
    _open(w, shades("mp4", 30, 90))
    _scenes(w, 40, 60)                          # scenes of 40, 20 and 30 frames
    w.b_fixed.setChecked(True)
    _pick(w, "wan22_14b")
    _type(w.len_frames, "13")                   # 24.4 source frames
    w.add_scenes_to_list()
    assert _places(w) == [0, 60]
    assert all((e.out_fps, e.out_frames) == ("16", 13) for e in w.clips.entries)
    assert all(e.end - e.start == pytest.approx(13 / 16) for e in w.clips.entries)
    assert "1 left out" in w.status.currentMessage()


@pytest.mark.parametrize("ext,rate,key,frames", [("mp4", 30, "wan22_14b", 21), ("mkv", 25, "wan22_5b", 33),
                                                 ("mkv", NTSC, "wan22_14b", 17), ("mp4", 60, "h3", 22)])
def test_a_listed_clip_is_exported_with_exactly_its_frames(window, shades, on_cpu, ext, rate, key, frames):
    w = window
    _open(w, shades(ext, rate, 90))
    w.b_fixed.setChecked(True)
    _pick(w, key)
    _type(w.len_frames, str(frames))
    w._set_sel_start(w.info.start_time + 7 * w.info.frame_duration, seek=False)
    w.add_to_list()
    first, last = 7, 7 + w._fixed_nframes() - 1
    w.export_list()
    assert _wait(lambda: not w.batch.running and w.clips.entries[0].status == DONE, 60)
    e = w.clips.entries[0]
    assert e.error == "" and _decoded(e.out_path) == count_frames(e.out_path) == frames
    got = _numbers(e.out_path, 90)
    # (at another rate the first frame can be one up to an output frame on; never one from outside the clip)
    assert first <= got[0] < first + w.info.fps / float(model(key).fps) and got[-1] <= last
    assert got == sorted(got)
    with av.open(e.out_path) as c:
        assert c.streams.video[0].average_rate == Fraction(model(key).fps)
    assert (on_cpu[0].fps, on_cpu[0].frames) == (model(key).fps, frames)


def test_the_end_message_names_the_clips_to_check(window, shades, on_cpu):
    w = window
    _open(w, shades("mp4", 30, 90))
    t0, fine = w.info.start_time, 13 / 16
    w.clips.entries += [ClipEntry(t0, t0 + fine, out_fps="16", out_frames=13),
                        ClipEntry(t0 + 2.5, t0 + 2.5 + 2 * fine, out_fps="16", out_frames=26)]   # (past the end)
    w._refresh_clips()
    w.export_list()
    assert _wait(lambda: not w.batch.running and all(e.status == DONE for e in w.clips.entries), 60)
    msg = w.status.currentMessage()
    assert msg.startswith("Clip list exported: 2 clips saved. 1 to check") and FRAMES_OFF_PREFIX in msg
    assert "instead of 26" in msg


# ------------------------------------------------------------------ Export dialog, Quick export, PNG frames
def _dialog(monkeypatch, w):
    got = []

    class Seen(appmod.ExportDialog):
        def exec(self):
            got.append((self.settings(), self.rb_lossless.isEnabled(), self.rb_lossless.text(),
                        [lab.text() for lab in self.findChildren(appmod.QLabel)][0],
                        self.fps.isEnabledTo(self.form_widget),
                        self.fps.currentText()))
    monkeypatch.setattr(appmod, "ExportDialog", Seen)
    w.export_clip()
    return got[0]


def test_the_export_dialog_is_fixed_to_the_count(window, shades, monkeypatch):
    w = window
    _open(w, shades("mp4", 30, 90))
    w.b_fixed.setChecked(True)
    _pick(w, "wan22_14b")
    _type(w.len_frames, "13")
    w.sel_to_start()
    assert "NVENC" in w.b_export.text()
    s, lossless, why, text, free, fps = _dialog(monkeypatch, w)
    assert (s.mode, s.fps, s.frames) == ("nvenc", "16", 13)
    assert not lossless and "the source is 30 fps, not 16" in why
    assert "13 frames at 16 fps" in text and "0.813 s" in text and not free and fps == "16"


def test_the_export_dialog_without_a_model_counts_source_frames(window, shades, monkeypatch):
    w = window
    _open(w, shades("mp4", 30, 90))
    w.b_fixed.setChecked(True)
    _type(w.len_frames, "30")
    s, lossless, _why, text, free, _fps = _dialog(monkeypatch, w)
    assert "30 source frames" in text and free and lossless and s.frames is None


@pytest.mark.parametrize("out_fps,label", [(FILM, "23.976 (24000/1001)"), ("24", "24"), ("12.5", "12.5")])
def test_the_dialogs_rate_box_shows_the_rate(window, shades, out_fps, label):
    w = window
    _open(w, shades("mp4", 30, 90))
    dlg = appmod.ExportDialog(w.info, 0.0, seconds(12, out_fps), True, out_fps=out_fps, out_frames=12)
    try:
        assert dlg.fps.currentText() == label and dlg.settings().fps == out_fps and dlg.settings().frames == 12
        dlg._set_inputs_enabled(True)
        assert not dlg.fps.isEnabled()
    finally:
        dlg.deleteLater()


def test_lossless_needs_the_models_rate(window, shades, monkeypatch, on_cpu):
    """25 frames at 24 fps: a 24 fps video with a keyframe there can be cut, a 30 fps one can't."""
    w = window
    for rate, start, can in ((24, 0, True), (FILM, 25, True), (30, 0, False), (24, 3, False)):
        _open(w, shades("mp4", rate, 90, 25))
        w.b_fixed.setChecked(True)
        _pick(w, "wan22_5b")
        _type(w.len_frames, "25")
        w._set_sel_start(w.info.start_time + start * w.info.frame_duration, seek=False)
        assert w._lossless_possible() is can, (rate, start)
        assert ("lossless" in w.b_export.text()) is can
        monkeypatch.setattr(appmod, "quick_lossless_when_possible", lambda: True)
        on_cpu.clear()
        w.quick_export()
        assert _wait(lambda: w.quick_job is None, 60)
        assert on_cpu[0].mode == ("lossless" if can else "nvenc")
        assert _decoded(w._quick_out) == 25


def test_quick_export_gives_the_count_and_the_rate(window, shades, on_cpu, monkeypatch):
    w = window
    monkeypatch.setattr(appmod, "load_quick_defaults", lambda: ExportSettings(fps="30"))
    _open(w, shades("mp4", NTSC, 90))
    w.b_fixed.setChecked(True)
    _pick(w, "wan22_14b")
    _type(w.len_frames, "17")
    w.quick_export()
    assert _wait(lambda: w.quick_job is None, 60)
    assert (on_cpu[0].mode, on_cpu[0].fps, on_cpu[0].frames) == ("nvenc", "16", 17)
    assert _decoded(w._quick_out) == 17 and "The clip has" not in w.status.currentMessage()
    w.b_fixed.setChecked(False)                 # the whole video: the model is not for that
    w.quick_export()
    assert _wait(lambda: w.quick_job is None, 60)
    assert (on_cpu[1].fps, on_cpu[1].frames) == ("30", None)


@pytest.mark.parametrize("ext,rate,frames", [("mkv", 24, 25), ("mkv", 60, 25), ("mp4", 30, 41), ("mkv", NTSC, 33)])
def test_png_frames_are_the_source_frames_of_the_clip(window, shades, monkeypatch, tmp_path, ext, rate, frames):
    w = window
    _open(w, shades(ext, rate, 90))
    w.b_fixed.setChecked(True)
    _pick(w, "wan22_5b")
    _type(w.len_frames, str(frames))
    w._set_sel_start(w.info.start_time + 4 * w.info.frame_duration, seek=False)
    w.add_to_list()
    items = []
    monkeypatch.setattr(w, "_start_frames", lambda its, note="": items.extend(its))
    w.save_all_frames()
    w.export_entry_frames(w.clips.entries)
    n = w._fixed_nframes()
    for i, it in enumerate(items):
        assert appmod.frame_count(it.info, it.start, it.end) == n
        out = tmp_path / f"png{i}"
        out.mkdir()
        job = _frames_job(it, str(out))
        done = []
        job.finished.connect(lambda ok, log: done.append(ok))
        job.start()
        assert _wait(lambda: bool(done), 60) and done == [True]
        assert len(os.listdir(out)) == n
    assert len(items) == 2


def _frames_job(it, out):
    from simplecut.export import make_frames_job
    return make_frames_job(it.info, it.start, it.end, out, "x", it.s)


# ------------------------------------------------------------------ Fill with clips
def test_fill_offers_what_there_is(window, shades, monkeypatch):
    w = window
    w.fill_with_clips()                         # (no video: nothing happens)
    _open(w, shades("mp4", 30, 90))
    seen = _fill(monkeypatch, w, accept=False)
    assert seen["sources"] == {"scenes": False, "marks": False, "video": True} and seen["first"] == "video"
    assert any("find the scene cuts first (X)" in t for t in seen["labels"])
    assert seen["fixed"] and not w.fixed and not w.b_fixed.isChecked()     # (on for the dialog only)
    assert not w.clips.entries
    _scenes(w, 40)
    w.mark_in = w.info.start_time + 1.0
    assert _fill(monkeypatch, w, accept=False)["sources"] == {"scenes": True, "marks": True, "video": True}


def test_fill_the_whole_video(window, shades, monkeypatch):
    w = window
    _open(w, shades("mp4", 30, 90))
    _pick(w, "wan22_14b")
    _type(w.len_frames, "13")                   # 24.4 source frames
    seen = _fill(monkeypatch, w, "video")
    assert any("13 frames at 16 fps (0.813 s)" in t for t in seen["labels"])
    assert seen["ok"] == "Add 3 clips" and _places(w) == [0, 25, 50]
    assert w.fixed and w.b_fixed.isChecked()
    assert all((e.out_fps, e.out_frames) == ("16", 13) for e in w.clips.entries)
    assert all(e.end <= w.info.end_time + 1e-6 for e in w.clips.entries)
    assert w.status.currentMessage().startswith("Added 3 clips")
    assert [e.out_frames for e in ClipList.load(w.info.path).entries] == [13] * 3


def test_fill_scenes_keeps_clips_off_the_cuts(window, shades, monkeypatch, on_cpu):
    w = window
    _open(w, shades("mp4", 30, 90))
    _scenes(w, 37, 53)                          # scenes of 37, 16 and 37 frames
    w.b_fixed.setChecked(True)
    _pick(w, "wan22_14b")
    _type(w.len_frames, "9")                    # 16.9 source frames
    seen = _fill(monkeypatch, w, "scenes")
    assert seen["summary"] == "Adds 4 clips (1 scene is too short)" and _places(w) == [0, 17, 53, 70]
    assert "1 scene left out" in w.status.currentMessage()
    w.export_list()
    assert _wait(lambda: not w.batch.running and all(e.status == DONE for e in w.clips.entries), 60)
    for e, first in zip(w.clips.entries, (0, 17, 53, 70)):
        got = _numbers(e.out_path, 90)
        assert len(got) == 9 and first <= got[0] <= first + 1 and got[-1] < first + 17


def test_fill_the_marked_range_with_a_gap_and_a_limit(window, shades, monkeypatch):
    w = window
    _open(w, shades("mp4", 30, 90))
    w.mark_in = w.info.start_time + 10 / 30
    w.mark_out = w.info.start_time + 71 / 30
    w.b_fixed.setChecked(True)
    _type(w.len_frames, "20")
    seen = _fill(monkeypatch, w, "marks")
    assert any("20 source frames (0.667 s)" in t for t in seen["labels"])
    assert _places(w) == [10, 30, 50]
    w._clear_clips()
    _fill(monkeypatch, w, "marks", gap=1)
    assert _places(w) == [10, 31]
    w._clear_clips()
    _fill(monkeypatch, w, "marks", limit=1)
    assert _places(w) == [10]
    w._clear_clips()
    w.mark_out = None                           # a lone In: to the end
    _fill(monkeypatch, w, "marks")
    assert _places(w) == [10, 30, 50, 70]
    assert all(e.out_frames is None for e in w.clips.entries)
    w._clear_clips()
    _type(w.len_sec, "2")
    w.mark_in, w.mark_out = None, w.info.start_time + 60 / 30
    assert any("2.00 s" in t for t in _fill(monkeypatch, w, "marks")["labels"]) and _places(w) == [0]


@pytest.mark.parametrize("ext,rate", [("mp4", 30), ("mp4", NTSC), ("mkv", NTSC), ("mkv", 60)])
def test_fill_adds_nothing_twice(window, shades, monkeypatch, ext, rate):
    w = window
    _open(w, shades(ext, rate, 90))
    _scenes(w, 31)
    w.b_fixed.setChecked(True)
    _pick(w, "wan22_5b")
    _type(w.len_frames, "9")
    w.sel_start_here()
    w.add_to_list()                             # the clip at the start
    w.add_scenes_to_list()                      # and the one at the cut
    assert _places(w) == [0, 31]
    total = sum(min(2, n // w._fixed_nframes()) for n in (31, 59))
    seen = _fill(monkeypatch, w, "scenes", limit=2)
    assert seen["ok"] == f"Add {total - 2} clip{'s' if total > 3 else ''}" and len(w.clips) == total
    assert "2 already there" in w.status.currentMessage()
    again = _fill(monkeypatch, w, "scenes", limit=2, accept=False)
    assert again["ok"] == "Add 0 clips" and not again["usable"]
    w.flip_h()                                  # other picture settings: other clips
    assert _fill(monkeypatch, w, "scenes", limit=2, accept=False)["ok"] == f"Add {total} clips"
    w.flip_h()
    _type(w.len_frames, "5")                    # another length too
    assert _fill(monkeypatch, w, "scenes", limit=1, accept=False)["ok"] == "Add 2 clips"


@pytest.mark.parametrize("rate", [30, NTSC, 60])
def test_fill_gives_a_matroska_the_times_the_box_has(window, shades, monkeypatch, on_cpu, rate):
    w = window
    _open(w, shades("mkv", rate, 90))
    _pick(w, "wan22_14b")
    _type(w.len_frames, "9")
    _fill(monkeypatch, w, "video")
    n = w._fixed_nframes()
    assert _places(w) == list(range(0, 90 - n + 1, n))
    for i, e in zip(_places(w), w.clips.entries):
        w._set_sel_start(w.info.start_time + i * w.info.frame_duration, seek=False)
        assert (e.start, e.end) == w._export_range()
    w.export_list()
    assert _wait(lambda: not w.batch.running and all(e.status == DONE for e in w.clips.entries), 60)
    for i, e in zip(_places(w), w.clips.entries):
        got = _numbers(e.out_path, 90)
        assert len(got) == 9 and i <= got[0] < i + w.info.fps / 16 and got[-1] < i + n and e.error == ""


def test_a_cancelled_fill_leaves_everything_as_it_was(window, shades, monkeypatch):
    w = window
    _open(w, shades("mp4", 30, 90))
    w.go_end()
    t = w.dec.time
    _fill(monkeypatch, w, "video", accept=False)
    assert not w.fixed and w.dec.time == t and not w.clips.entries
    w.b_fixed.setChecked(True)
    _fill(monkeypatch, w, "video", accept=False)
    assert w.fixed


def test_fill_is_dropped_when_another_video_opened_behind_it(window, shades, monkeypatch):
    w = window
    _open(w, shades("mp4", 30, 90))
    first = w.clips
    _fill(monkeypatch, w, "video", during=lambda: _open(w, shades("mp4", 25, 60)))
    assert not first.entries and not w.clips.entries
    _fill(monkeypatch, w, "video", during=w.close_video)
    assert not w.fixed and w.info is None


def test_fill_stays_quick_with_thousands_of_clips(window, shades, monkeypatch):
    w = window
    _open(w, shades("mp4", 30, 90))
    info = w.info
    monkeypatch.setattr(w, "_video_frames", lambda: 200_000)       # (a video of two hours)
    w.fixed_unit, w.fixed_frames = "frames", 20
    w.fixed = True
    w.clips.entries = [w._make_entry(*w._box_range(info.start_time + i * info.frame_duration))
                       for i in range(0, 100_000, 20)]
    t = time.perf_counter()
    plan = w._fill_planner()
    assert time.perf_counter() - t < 3
    t = time.perf_counter()
    new, already, _short = plan("video", 0, 0)
    assert (len(new), already) == (5000, 5000) and time.perf_counter() - t < 0.5
    w.clips.entries = []


@pytest.mark.parametrize("ext,rate", [("mp4", NTSC), ("mkv", NTSC), ("mkv", FILM), ("mkv", 30)])
def test_add_scenes_after_fill_adds_nothing_twice(window, shades, monkeypatch, ext, rate):
    w = window
    _open(w, shades(ext, rate, 90))
    _scenes(w, 20, 41, 67)
    w.b_fixed.setChecked(True)
    _pick(w, "wan22_5b")
    _type(w.len_frames, "9")
    _fill(monkeypatch, w, "scenes", limit=1)
    assert len(w.clips) == 4
    w.add_scenes_to_list()
    assert len(w.clips) == 4 and "already" in w.status.currentMessage()
    w.flip_h()                                  # other picture settings: other clips
    w.add_scenes_to_list()
    assert len(w.clips) == 8


def test_add_scenes_leaves_out_a_scene_the_clip_would_run_out_of(window, shades):
    w = window
    _open(w, shades("mp4", 25, 90))
    _scenes(w, 20, 71)                          # the middle one has 51 frames
    w.b_fixed.setChecked(True)
    _pick(w, "wan22_5b")
    _type(w.len_frames, "49")                   # 51.04 source frames
    assert w._fixed_nframes() == 52
    w.add_scenes_to_list()
    assert _places(w) == []
    _type(w.len_frames, "45")
    w.add_scenes_to_list()
    assert _places(w) == [20]


def test_the_export_dialog_says_when_the_count_rules_lossless_out(window, shades, monkeypatch):
    w = window
    _open(w, shades("mp4", 24, 90, 25))
    w.b_fixed.setChecked(True)
    _pick(w, "wan22_5b")
    _type(w.len_frames, "25")
    w.sel_to_start()
    assert _wait(lambda: w._lossless_possible())
    monkeypatch.setattr(appmod, "exact_lossless_ok", lambda *a: False)      # (as with an extra last frame)
    assert not w._lossless_possible()
    _s, lossless, why, *_ = _dialog(monkeypatch, w)
    assert not lossless and "it would not have exactly 25 frames" in why
