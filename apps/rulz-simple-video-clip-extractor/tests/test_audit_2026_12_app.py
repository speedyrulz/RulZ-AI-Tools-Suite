"""Audit 2026-12, the main window and the export dialog: replacing a file in the export dialog,
quick-export clean-up, clip-list save failures, start-up clean-ups in the background, and the
preview's speed (area downscale, colour match on BGRA, one render on open, exact paint size).

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import os
import shutil
import threading
import time

import numpy as np
import pytest

from test_core import APP, SAMPLE, make_video  # noqa: F401  (sets up Qt, the settings file and sys.path)

from PySide6.QtCore import QObject, QTimer, Signal  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QMessageBox  # noqa: E402

from simplecut import app as appmod  # noqa: E402
from simplecut.decoder import rgb_reformat_args  # noqa: E402
from simplecut.probe import VideoInfo, have_ffmpeg, probe_streams  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not on PATH")


def _wait(cond, timeout=30):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        APP.processEvents()
        time.sleep(0.01)
    return cond()


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """The user's clip lists, scans and envelopes stay untouched; no message box can block."""
    for var in ("APPDATA", "LOCALAPPDATA"):
        d = tmp_path / var.lower()
        d.mkdir()
        monkeypatch.setenv(var, str(d))
    boxes = []
    for name in ("question", "information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name,
                            staticmethod(lambda *a, _n=name, **k: (boxes.append((_n, a)), QMessageBox.Yes)[1]))
    return boxes


@pytest.fixture
def window(monkeypatch):
    for name in ("clean_temp", "clean_store", "clean_scores", "clean_envelopes"):
        monkeypatch.setattr(appmod, name, lambda *a, **k: 0)
    w = appmod.MainWindow()
    yield w
    w.close()
    w.deleteLater()
    APP.processEvents()


def _open(w, path):
    before = w._video_token
    w.open_file(path)
    assert _wait(lambda: w._video_token != before and w.info is not None and w.dec is not None
                 and w.dec.current is not None)


# ------------------------------------------------------------------ B1: replacing a file in the dialog
class FakeJob(QObject):
    """Stands in for ExportJob: writes the path it was given at start, like ffmpeg -y does.
    ok=None keeps it running until it is cancelled."""
    progress = Signal(float)
    finished = Signal(bool, str)

    def __init__(self, path, ok, data=b"NEW CLIP"):
        super().__init__()
        self.path, self.ok, self.data = path, ok, data
        self.cancelled = self.done = False
        self.cmd_text, self.warning = "fake ffmpeg", ""

    def start(self):
        with open(self.path, "wb") as fh:
            fh.write(self.data[:3])          # half-written so far
        if self.ok is not None:
            QTimer.singleShot(0, lambda: self._end(self.ok))

    def _end(self, ok):
        if self.done:
            return
        if ok:
            with open(self.path, "wb") as fh:
                fh.write(self.data)
        self.done = True
        self.finished.emit(ok, "fake log")

    def cancel(self):
        self.cancelled = True
        self._end(False)

    def wait(self, msecs=0):
        return True


def _dialog(tmp_path, monkeypatch, ok, jobs):
    monkeypatch.setattr(appmod, "have_ffmpeg", lambda: True)
    monkeypatch.setattr(appmod, "make_export_job",
                        lambda info, s, e, out, st, parent=None: jobs.append(FakeJob(out, ok)) or jobs[-1])
    src = tmp_path / "src" / "v.mp4"
    src.parent.mkdir()
    src.write_bytes(b"source")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    final = out_dir / "clip.mp4"
    final.write_bytes(b"ORIGINAL")
    info = VideoInfo(path=str(src), width=160, height=96, fps=25.0, duration=10.0)
    dlg = appmod.ExportDialog(info, 1.0, 2.0, lossless_ok=True)
    dlg.out_path.setText(str(final))
    got = []
    dlg.exported.connect(got.append)
    return dlg, final, out_dir, got


def test_cancelling_a_replace_keeps_the_original_file(tmp_path, monkeypatch, isolated):
    jobs = []
    dlg, final, out_dir, got = _dialog(tmp_path, monkeypatch, None, jobs)
    try:
        dlg._export()
        assert [b[0] for b in isolated] == ["question"]      # "Replace it?" -> Yes
        assert jobs and os.path.normcase(jobs[0].path) != os.path.normcase(str(final))
        assert final.read_bytes() == b"ORIGINAL"             # ffmpeg writes elsewhere meanwhile
        dlg.reject()
        assert final.read_bytes() == b"ORIGINAL"             # was deleted by the cancel
        assert os.listdir(out_dir) == ["clip.mp4"]           # and no temp file is left
        assert got == []
    finally:
        dlg.deleteLater()


def test_a_failed_replace_keeps_the_original_file(tmp_path, monkeypatch, isolated):
    jobs = []
    dlg, final, out_dir, got = _dialog(tmp_path, monkeypatch, False, jobs)
    try:
        dlg._export()
        assert _wait(lambda: jobs[0].done)
        APP.processEvents()
        assert final.read_bytes() == b"ORIGINAL"             # was left half-written
        assert os.listdir(out_dir) == ["clip.mp4"]
        assert isolated[-1][0] == "critical" and got == []
    finally:
        dlg.deleteLater()


def test_a_finished_replace_swaps_the_file_in(tmp_path, monkeypatch, isolated):
    jobs = []
    dlg, final, out_dir, got = _dialog(tmp_path, monkeypatch, True, jobs)
    try:
        dlg._export()
        assert _wait(lambda: jobs[0].done)
        APP.processEvents()
        assert final.read_bytes() == b"NEW CLIP"
        assert os.listdir(out_dir) == ["clip.mp4"]
        assert got == [str(final)]                           # the final name, not the temp one
        kind, args = isolated[-1]
        assert kind == "information" and str(final) in args[2]
    finally:
        dlg.deleteLater()


def test_a_replace_the_system_refuses_keeps_the_finished_clip(tmp_path, monkeypatch, isolated):
    jobs = []
    dlg, final, out_dir, got = _dialog(tmp_path, monkeypatch, True, jobs)
    monkeypatch.setattr(appmod.os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError("in use")))
    monkeypatch.setattr(appmod.time, "sleep", lambda s: None)
    try:
        dlg._export()
        assert _wait(lambda: jobs[0].done)
        APP.processEvents()
        assert final.read_bytes() == b"ORIGINAL"
        (tmp,) = [n for n in os.listdir(out_dir) if n != "clip.mp4"]
        assert (out_dir / tmp).read_bytes() == b"NEW CLIP"   # never delete a finished export
        assert tmp.endswith(".mp4")                          # (the muxer goes by the extension)
        kind, args = isolated[-1]
        assert str(final) in args[2] and str(out_dir / tmp) in args[2]
        assert got == [str(out_dir / tmp)]                   # Open last export opens the real file
    finally:
        dlg.deleteLater()


@needs_ffmpeg
def test_a_real_lossless_cut_replaces_an_existing_file(tmp_path, isolated):
    info = probe_streams(SAMPLE)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    final = out_dir / "clip.mp4"
    final.write_bytes(b"ORIGINAL")
    dlg = appmod.ExportDialog(info, info.start_time, info.start_time + 2.0, lossless_ok=True)
    try:
        dlg.rb_lossless.setChecked(True)
        dlg.out_path.setText(str(final))
        dlg._export()
        assert _wait(lambda: dlg.job is not None and dlg.job.done, 60)
        APP.processEvents()
        assert os.listdir(out_dir) == ["clip.mp4"]
        assert probe_streams(str(final)).duration == pytest.approx(2.0, abs=0.2)
    finally:
        dlg.deleteLater()


# ------------------------------------------------------------------ B6 / B2: quick export clean-up
def test_quick_export_keeps_a_finished_clip_when_cancel_came_late(window, tmp_path):
    w = window
    out = tmp_path / "quick.mp4"
    out.write_bytes(b"complete clip")
    w._quick_out, w._quick_cancelled, w.quick_job = str(out), True, None
    w._quick_done(True, "")
    assert out.read_bytes() == b"complete clip"
    assert "Saved" in w.status.currentMessage()


def test_quick_export_failure_removes_its_half_written_clip(window, tmp_path, isolated):
    w = window
    out = tmp_path / "quick.mp4"
    out.write_bytes(b"half")
    w._quick_out, w._quick_cancelled, w.quick_job = str(out), False, None
    w._quick_done(False, "log")
    assert not out.exists()
    assert isolated[-1][0] == "critical"


# ------------------------------------------------------------------ B7: a clip list that could not be saved
@pytest.mark.parametrize("cancelled", [False, True])
def test_a_clip_list_save_failure_during_a_batch_is_reported(window, isolated, cancelled):
    w = window
    w.batch.save_error = "disk full"
    w._batch_finished(1, 0, cancelled)
    warnings = [a for kind, a in isolated if kind == "warning"]
    assert len(warnings) == 1
    text = warnings[0][2]
    assert "disk full" in text and "restart" in text


def test_no_save_warning_when_the_list_was_saved(window, isolated):
    window.batch.save_error = ""
    window._batch_finished(1, 0, False)
    assert not [kind for kind, _ in isolated if kind == "warning"]


# ------------------------------------------------------------------ P1 / B3: clean-ups off the UI thread
def test_start_up_clean_ups_run_in_the_background(monkeypatch):
    called, release = [], threading.Event()

    def slow(*a, **k):
        release.wait(2.0)        # a stale entry on an unreachable network share
        called.append("store")

    monkeypatch.setattr(appmod, "clean_store", slow)
    for name in ("clean_temp", "clean_scores", "clean_envelopes"):
        monkeypatch.setattr(appmod, name, lambda *a, _n=name, **k: called.append(_n))
    t0 = time.perf_counter()
    w = appmod.MainWindow()
    took = time.perf_counter() - t0
    try:
        assert took < 1.0                                    # was 2 s: it waited for the share
        assert "clean_temp" in called     # (local temp files: done before the window opens, see app.py)
        release.set()
        w._cleanup_thread.join(5)
        assert sorted(called) == ["clean_envelopes", "clean_scores", "clean_temp", "store"]
    finally:
        release.set()
        w.close()
        w.deleteLater()
        APP.processEvents()


def test_one_failing_clean_up_does_not_stop_the_others(monkeypatch):
    called = []
    monkeypatch.setattr(appmod, "clean_store", lambda *a, **k: 1 / 0)
    for name in ("clean_scores", "clean_envelopes"):
        monkeypatch.setattr(appmod, name, lambda *a, _n=name, **k: called.append(_n))
    appmod.clean_stale_files()
    assert called == ["clean_scores", "clean_envelopes"]


# ------------------------------------------------------------------ P11: one render on open
def test_opening_a_video_renders_its_first_frame_once(window, tmp_path):
    w = window
    clip = make_video(str(tmp_path / "c.mp4"), n=30, fps=30, gop=30)
    drawn = []
    real = w._render_frame
    w._render_frame = lambda view, f: (drawn.append(view), real(view, f))[1]
    _open(w, clip)
    assert drawn == [w.view]                                 # was 3: _set_color and _set_repair drew too
    assert w.view._pix is not None and w.view.frame_size == (160, 96)


# ------------------------------------------------------------------ P7: colour match on BGRA
def _bytes(img: QImage) -> np.ndarray:
    img = img.convertToFormat(QImage.Format_RGB32)    # (the matched preview was RGB888)
    buf = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())
    return buf[:, :img.width() * 4].reshape(img.height(), img.width(), 4).copy()


TABLES = np.stack([np.clip((np.arange(256) ** 0.9) * 1.1, 0, 255).astype(np.uint8),      # R
                   np.clip(np.arange(256) * 1.03, 0, 255).astype(np.uint8),              # G
                   (255 - np.arange(256)).astype(np.uint8)])                              # B


@pytest.mark.parametrize("use_cv2", [True, False])
@pytest.mark.parametrize("size", [None, (640, 360), (333, 187)])
def test_the_colour_matched_preview_applies_each_table_to_its_channel(window, monkeypatch, use_cv2, size):
    w = window
    _open(w, SAMPLE)
    if not use_cv2:
        monkeypatch.setattr(appmod, "cv2", None)
    f = w.dec.current
    args = size or ()
    w.color_tables = None
    plain = w._frame_image(f, *args)
    w.color_tables = np.tile(np.arange(256, dtype=np.uint8), (3, 1))
    same = w._frame_image(f, *args)
    assert same.format() == QImage.Format_RGB32                       # was RGB888 (the slow path)
    assert np.array_equal(_bytes(same), _bytes(plain))                # identity tables: no change at all
    w.color_tables = TABLES
    got = _bytes(w._frame_image(f, *args))
    p = _bytes(plain)
    assert np.array_equal(got[..., 0], TABLES[2][p[..., 0]])          # B
    assert np.array_equal(got[..., 1], TABLES[1][p[..., 1]])          # G
    assert np.array_equal(got[..., 2], TABLES[0][p[..., 2]])          # R


# ------------------------------------------------------------------ P6: area downscale for the preview only
def _reformat(f, **kw):
    out = f.reformat(format="bgra", **rgb_reformat_args(f), **kw)
    pl = out.planes[0]
    buf = np.frombuffer(pl, np.uint8).reshape(out.height, pl.line_size)
    return buf[:, :out.width * 4].reshape(out.height, out.width, 4).copy()


def test_the_preview_is_downscaled_with_an_area_filter_and_nothing_else_is(window):
    w = window
    _open(w, SAMPLE)
    f = w.dec.current
    small = _bytes(w._frame_image(f, 640, 360))
    area = _reformat(f, width=640, height=360, interpolation="AREA")
    plain = _reformat(f, width=640, height=360)
    assert not np.array_equal(area[..., :3], plain[..., :3])          # (the test can tell them apart)
    assert np.array_equal(small[..., :3], area[..., :3])
    full = _bytes(w._frame_image(f))                                   # frame PNGs, colour match
    assert np.array_equal(full[..., :3], _reformat(f)[..., :3])
    big = _bytes(w._frame_image(f, 1920, 1080))                        # an upscale keeps its filter
    assert np.array_equal(big[..., :3], _reformat(f, width=1920, height=1080)[..., :3])


# ------------------------------------------------------------------ P12: rendered at the size it is drawn
def _drawn(view):
    r = view._disp.toRect()
    dpr = view.devicePixelRatioF()
    return round(r.width() * dpr), round(r.height() * dpr)


@pytest.mark.parametrize("size", [(951, 533), (948, 533), (700, 641), (320, 180)])
def test_the_preview_is_rendered_at_the_size_it_is_painted(window, size):
    w = window
    _open(w, SAMPLE)
    f = w.dec.current
    for view in (w.view, w.end_view):
        view.resize(*size)
        w._render_frame(view, f)
        assert view._pix.size().toTuple() == _drawn(view), view
    w.rotate()                                                         # 90 deg: portrait in the same box
    w.view.resize(*size)
    w._render_frame(w.view, w.dec.current)
    assert w.view.frame_size == (720, 1280)
    assert w.view._pix.size().toTuple() == _drawn(w.view)


def test_a_view_larger_than_the_frame_does_not_upscale_it(window):
    w = window
    _open(w, SAMPLE)
    w.view.resize(1900, 1100)
    w._render_frame(w.view, w.dec.current)
    assert w.view._pix.size().toTuple() == (1280, 720)


def test_the_export_temp_name_keeps_the_extension_even_for_a_dot_name(tmp_path):
    folder = str(tmp_path)
    assert appmod.partial_name(os.path.join(folder, "clip.mp4")) == os.path.join(folder, "clip.partial.mp4")
    assert appmod.partial_name(os.path.join(folder, "a.b.mov")) == os.path.join(folder, "a.b.partial.mov")
    dot = appmod.partial_name(os.path.join(folder, ".mp4"))
    assert dot.endswith(".mp4") and os.path.splitext(dot)[1] == ".mp4"
    assert os.path.dirname(dot) == folder
