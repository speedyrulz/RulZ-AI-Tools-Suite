"""Stability and security audit 2026-12f: failures are reported and leave nothing half done (full disks, a video
that vanishes or changes, ffmpeg missing, damaged settings, files that are no video).

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import json
import os
import shutil
import subprocess
import sys
import time

import av
import numpy as np
import pytest

from test_core import APP, _run_job, make_video  # noqa: F401  (sets up Qt, the settings file and sys.path)
from test_audit_2026_12b_app import _open, _wait, boxes, window  # noqa: F401  (fixtures)

from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox  # noqa: E402

from simplecut import app as appmod  # noqa: E402
from simplecut import colormatch, defaults, probe, scenes  # noqa: E402
from simplecut.cropview import VideoView  # noqa: E402
from simplecut.decoder import Decoder  # noqa: E402
from simplecut.export import (NO_PICTURE, ExportJob, ExportSettings, build_command, build_commands,  # noqa: E402
                              default_output_path)
from simplecut.probe import VideoInfo, have_ffmpeg, probe_streams  # noqa: E402
from simplecut.repair.core.geometry import Frame, perspective_homography  # noqa: E402
from simplecut.repair.core.params import Corrections  # noqa: E402
from simplecut.repair.export import RepairExport  # noqa: E402
from simplecut.repair.pipeline import RepairSettings, RepairState, from_json, to_json  # noqa: E402
from simplecut.repair.window import AdjustmentsWindow  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not on PATH")
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """4 s at 30 fps, a keyframe every 30 frames."""
    if not have_ffmpeg():
        pytest.skip("ffmpeg not on PATH")
    return make_video(str(tmp_path_factory.mktemp("stab") / "v.mp4"), n=120, fps=30, gop=30)


@pytest.fixture
def store():
    """The app's settings; the keys a test sets are put back afterwards."""
    st, old = defaults.settings(), {}

    def put(key, value):
        old.setdefault(key, st.value(key) if st.contains(key) else None)
        st.setValue(key, value)
    yield put
    for key, value in old.items():
        st.remove(key) if value is None else st.setValue(key, value)


def cpu(cmd):
    """The same command with a software encoder."""
    out, skip = [], {"-preset", "-rc", "-cq"}
    it = iter(cmd)
    for a in it:
        if a in skip:
            next(it)
        else:
            out.append("mpeg4" if a.endswith("_nvenc") else a)
    return out


# ------------------------------------------------------------------ exports
@needs_ffmpeg
def test_an_export_without_a_picture_fails(video, tmp_path):
    info = probe.probe(video)
    out = str(tmp_path / "o.mp4")
    job = ExportJob(cpu(build_command(info, 30.0, 31.0, out, ExportSettings(mode="nvenc", fps=None))), 1.0)
    [(ok, log)] = _run_job(job)
    assert not ok and job.reason == NO_PICTURE and NO_PICTURE in log
    job = ExportJob(cpu(build_command(info, 1.0, 2.0, out, ExportSettings(mode="nvenc", fps=None))), 1.0)
    assert _run_job(job)[0][0] and job.reason == ""


@needs_ffmpeg
def test_an_empty_export_does_not_replace_a_good_clip(video, tmp_path, boxes, monkeypatch):  # noqa: F811
    good = tmp_path / "good.mp4"
    good.write_bytes(b"the good clip")
    info = probe.probe(video)
    monkeypatch.setattr(appmod, "make_export_job", lambda i, a, b, out, s, parent: ExportJob(
        cpu(build_command(i, a, b, out, ExportSettings(mode="nvenc", fps=None))), b - a, parent))
    dlg = appmod.ExportDialog(info, 30.0, 31.0, lossless_ok=False)
    try:
        dlg.out_path.setText(str(good))
        dlg._export()
        assert _wait(lambda: dlg.job.done)
        assert good.read_bytes() == b"the good clip" and sorted(os.listdir(tmp_path / "")) == ["appdata", "good.mp4", "localappdata"]
        kind, args = boxes[-1]
        assert kind == "critical" and args[2].startswith(NO_PICTURE)
    finally:
        dlg.deleteLater()


def test_only_mpeg_video_from_a_ps_gets_made_up_times_for_a_rotated_cut(tmp_path):
    def cmd(container, codec, rotation):
        info = VideoInfo(path="v.vob", width=64, height=48, fps=25, duration=9, container=container, codec=codec)
        info.set_keyframes([0.0, 2.0, 4.0], {})
        return build_command(info, 2.0, 4.0, str(tmp_path / "o.mkv"), ExportSettings(rotation=rotation))
    assert "+genpts" in cmd("mpeg", "mpeg2video", 90)
    assert "+genpts" not in cmd("mpeg", "mpeg2video", 0) + cmd("mpeg", "h264", 90) + cmd("mpegts", "mpeg2video", 90)


@needs_ffmpeg
def test_a_rotated_cut_of_a_low_bitrate_vob_is_written(tmp_path):
    src, out = str(tmp_path / "low.vob"), str(tmp_path / "o.mkv")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=720x576:r=25:d=8", "-c:v",
                    "mpeg2video", "-b:v", "300k", "-g", "12", "-bf", "2", src], check=True)
    info = probe.probe(src)
    a, b = info.keyframes[1], info.keyframes[10]
    [(ok, log)] = _run_job(ExportJob(build_commands(info, a, b, out, ExportSettings(rotation=90)), b - a))
    assert ok, log
    with av.open(out) as c:
        n = sum(1 for _ in c.decode(video=0))
    assert abs(n - round((b - a) * 25)) <= 1      # (one more with an open GOP's Out keyframe)


@pytest.mark.parametrize("name, container, ext", [
    ("mis.avi", "mov,mp4,m4a,3gp,3g2,mj2", ".mkv"), ("a.mp4", "mov,mp4,m4a,3gp,3g2,mj2", ".mp4"),
    ("a.MKV", "matroska,webm", ".MKV"), ("a.ts", "mpegts", ".mkv")])
def test_a_rotated_lossless_clip_gets_a_type_that_stores_the_rotation(name, container, ext):
    info = VideoInfo(path=name, duration=9, container=container)
    assert default_output_path(info, 1, 2, "lossless", rotation=90).endswith(ext)
    assert default_output_path(info, 1, 2, "lossless").endswith(os.path.splitext(name)[1])


# ------------------------------------------------------------------ the export dialog
@pytest.fixture
def dialog(video):
    info = probe.probe(video)
    dlg = appmod.ExportDialog(info, info.keyframes[1], info.keyframes[2], lossless_ok=True)
    dlg.rb_lossless.setChecked(True)
    yield dlg
    dlg.deleteLater()


def test_switching_the_mode_keeps_the_chosen_name(dialog, tmp_path):
    first = dialog.out_path.text()
    dialog.rb_nvenc.setChecked(True)
    dialog.rb_lossless.setChecked(True)
    assert dialog.out_path.text() == first                  # nothing chosen: the suggestion
    dialog.out_path.setText(str(tmp_path / "my clip.mp4"))
    dialog.rb_nvenc.setChecked(True)
    assert dialog.out_path.text() == str(tmp_path / "my clip.mp4")
    dialog.out_path.setText(str(tmp_path / "my clip.mkv"))   # a type of the user's own stays as well
    dialog.rb_lossless.setChecked(True)
    assert dialog.out_path.text() == str(tmp_path / "my clip.mkv")


def test_the_suggested_type_follows_the_mode(tmp_path):
    info = VideoInfo(path=str(tmp_path / "v.mkv"), duration=9, container="matroska,webm")
    dlg = appmod.ExportDialog(info, 1, 2, lossless_ok=True)
    try:
        dlg.rb_lossless.setChecked(True)
        dlg.out_path.setText(str(tmp_path / "mine.mkv"))
        dlg.rb_nvenc.setChecked(True)
        assert dlg.out_path.text() == str(tmp_path / "mine.mp4")
        dlg.rb_lossless.setChecked(True)
        assert dlg.out_path.text() == str(tmp_path / "mine.mkv")
    finally:
        dlg.deleteLater()


def test_a_missing_folder_is_named(dialog, tmp_path, boxes):  # noqa: F811
    dialog.out_path.setText(str(tmp_path / "nowhere" / "x.mp4"))
    dialog._export()
    assert dialog.job is None and "doesn't exist" in boxes[-1][1][2] and "nowhere" in boxes[-1][1][2]


@pytest.mark.parametrize("path, bad", [
    (r"C:\v\clip.mp4", False), (r"\\server\share\clip.mp4", False), (r"\\?\C:\v\clip.mp4", False), ("clip.mp4", False),
    ("D:/v/clip.mp4", False), (r"C:\v\scene 1:23.mp4", True), ("1:23.mp4", True), (r"C:\v\why?.mp4", True),
    (r"C:\a|b\clip.mp4", True), (r"\\?\C:\v\1:2.mp4", True)])
def test_names_windows_can_not_store(path, bad):
    assert appmod.bad_name_chars(path) is bad


@pytest.mark.skipif(os.name != "nt", reason="file streams are a Windows thing")
def test_a_colon_in_the_name_is_refused(dialog, tmp_path, boxes):  # noqa: F811
    dialog.out_path.setText(str(tmp_path / "scene 1:23.mp4"))
    dialog._export()
    assert dialog.job is None and "can't contain" in boxes[-1][1][2]
    assert not [n for n in os.listdir(tmp_path) if n.startswith("scene")]


def test_the_note_about_the_extra_frame_stays_for_an_avi(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "has_extra_frame", lambda info, end: True)
    for container, shown in (("avi", True), ("matroska,webm", False)):
        info = VideoInfo(path=str(tmp_path / "v.avi"), duration=9, container=container)
        dlg = appmod.ExportDialog(info, 1, 2, lossless_ok=True)
        dlg.rb_lossless.setChecked(True)
        dlg.out_path.setText(str(tmp_path / "o.mp4"))
        assert dlg.extra_note.isHidden() is not shown
        assert ("hidden" in dlg.extra_note.text()) is not shown
        dlg.deleteLater()


# ------------------------------------------------------------------ the main window
@needs_ffmpeg
def test_exports_ask_when_the_file_changed_on_disk(window, video, tmp_path, boxes, monkeypatch):  # noqa: F811
    src = str(tmp_path / "live.mp4")
    shutil.copy(video, src)
    _open(window, src)
    started = []
    monkeypatch.setattr(appmod, "make_export_job", lambda *a: started.append(a) or (_ for _ in ()).throw(ValueError("x")))
    window.quick_export()
    assert len(started) == 1 and not any("changed" in b[1][2] for b in boxes)
    with open(src, "ab") as f:
        f.write(b"more")
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: (boxes.append(("question", a)), QMessageBox.No)[1]))
    window.mark_in, window.mark_out = 1.0, 2.0
    window.quick_export()
    window.export_clip()
    window.save_all_frames()
    assert [b[0] for b in boxes[-3:]] == ["question"] * 3 and "changed" in boxes[-1][1][2]
    assert len(started) == 1 and window.quick_job is None and window.frames_run is None


@needs_ffmpeg
def test_a_colour_match_on_a_full_temp_drive(window, video, boxes, monkeypatch):  # noqa: F811
    _open(window, video)
    window.mark_in, window.mark_out = 1.0, 2.0

    def full(*a, **k):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(colormatch.tempfile, "mkstemp", full)
    # (tables of this run's own: a table written before is used again)
    tables = np.random.default_rng(os.getpid() + time.time_ns()).integers(0, 255, (3, 256), dtype=np.uint8)
    window._set_color(tables, "test")
    assert window.b_match_clear.isEnabled() and window.color_label.text()      # it can be cleared
    for run in (window.quick_export, window.export_clip, window.save_all_frames):
        boxes.clear()
        run()
        assert boxes and boxes[-1][0] == "critical" and "temp folder" in boxes[-1][1][2]
    assert window.quick_job is None
    monkeypatch.undo()
    # (the quick export that follows never copies the picture without the correction)
    monkeypatch.setattr(appmod, "quick_lossless_when_possible", lambda: True)
    modes = []
    monkeypatch.setattr(appmod, "make_export_job",
                        lambda i, a, b, o, s, p: modes.append((s.mode, s.lut_path)) or (_ for _ in ()).throw(ValueError("x")))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    window.quick_export()
    assert modes and modes[0][0] == "nvenc" and os.path.isfile(modes[0][1])


@needs_ffmpeg
def test_a_video_that_can_not_be_read_any_more_is_reported(window, video, monkeypatch):  # noqa: F811
    w = window
    _open(w, video)
    w.seek_to(1.3)
    w.dec.has_next()
    real, gone = av.container.InputContainer.demux, []

    def broken(container, stream):
        if gone:
            raise OSError(5, "Input/output error")
        for packet in container.demux(stream):
            if gone:
                raise OSError(5, "Input/output error")
            try:
                yield from packet.decode()
            except av.error.FFmpegError:
                continue
    monkeypatch.setattr("simplecut.decoder.decoded_frames", broken)
    w.seek_to(0.0)
    w.seek_to(1.3)
    shown = w.dec.time
    gone.append(1)
    for step in (w.go_end, w.step_forward, w.set_out, w.toggle_play, lambda: w.seek_to(3.0)):
        w.status.clearMessage()
        step()
        assert "can't be read" in w.status.currentMessage(), step
        assert not w.play_timer.isActive()
    assert w.mark_out is None
    gone.clear()                       # the drive is back
    w.status.clearMessage()
    w.seek_to(shown)
    w.set_out()
    assert w.mark_out == pytest.approx(shown, abs=1e-3) and not w.status.currentMessage()
    assert real is av.container.InputContainer.demux


@needs_ffmpeg
def test_loading_a_listed_clip_of_a_video_that_is_gone_changes_nothing(window, video, monkeypatch):  # noqa: F811
    w = window
    _open(w, video)
    entry = w._make_entry(3.0, 3.5)
    entry.rotation, entry.crop = 90, (10, 10, 40, 40)
    w.clips.entries.append(entry)
    w._refresh_clips()

    def gone(container, stream):
        raise OSError(5, "Input/output error")
        yield
    monkeypatch.setattr("simplecut.decoder.decoded_frames", gone)
    before = w.rotation, w.mark_in, w.mark_out, w.b_crop.isChecked(), w.fixed
    w.load_clip(entry)
    assert "can't be read" in w.status.currentMessage()
    assert (w.rotation, w.mark_in, w.mark_out, w.b_crop.isChecked(), w.fixed) == before


@needs_ffmpeg
def test_playing_on_after_a_failed_read_does_not_need_a_seek(video, monkeypatch):
    d = Decoder(video)
    d.seek(1.0)
    while d._ahead:
        d.step_forward()
    at = d.time

    def fail():
        raise OSError(5, "Input/output error")
        yield
    d._gen = fail()
    for _ in range(2):                 # (the second try must not say "no more frames")
        with pytest.raises(OSError):
            d.has_next()
    assert d.failed
    d.seek(at)
    assert not d.failed and d.time == pytest.approx(at) and d.has_next()
    d.close()


@needs_ffmpeg
@pytest.mark.parametrize("name, codec", [("d.avi", "msmpeg4"), ("d.avi", "h263")])
def test_a_damaged_frame_is_skipped_in_every_codec(tmp_path, name, codec):
    path = str(tmp_path / name)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=352x288:r=25:d=3", "-c:v", codec,
                    "-g", "1", path], check=True)
    with av.open(path) as c:
        packets = [(p.pos, p.size) for p in c.demux(video=0) if p.size]
    with open(path, "r+b") as f:
        f.seek(packets[30][0] + 8)     # (behind the chunk's own name and size)
        f.write(b"\0" * (packets[30][1] - 8))
    d = Decoder(path)
    d.seek(0.0)
    n = 1
    while d.step_forward() is not None:
        n += 1
    d.close()
    assert n >= 74
    scenes.scan(path, lambda f: None, lambda: False)


@needs_ffmpeg
def test_a_video_that_opens_behind_the_question_is_not_exported(window, video, tmp_path, monkeypatch):  # noqa: F811
    a, b = str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")
    for p in (a, b):
        shutil.copy(video, p)
    _open(window, a)
    window.mark_in, window.mark_out = 1.0, 2.0
    with open(a, "ab") as f:
        f.write(b"more")

    def answer(*args, **k):
        _open(window, b)
        return QMessageBox.Yes
    monkeypatch.setattr(QMessageBox, "question", staticmethod(answer))
    monkeypatch.setattr(appmod, "make_export_job", lambda *args: pytest.fail("exported"))
    window.quick_export()
    assert window.info.path == b and window.quick_job is None


# ------------------------------------------------------------------ frame PNGs
def test_a_png_that_is_not_complete_is_not_kept(tmp_path, monkeypatch):
    img = QImage(64, 48, QImage.Format_RGB888)
    img.fill(QColor("#336699"))
    folder = tmp_path / "out"
    folder.mkdir()
    path = str(folder / "f.png")
    assert appmod.save_png(img, path) and QImage(path).size() == img.size()
    os.remove(path)

    class Full(appmod.QSaveFile):
        def commit(self):       # (as when the last bytes don't fit any more)
            self.cancelWriting()
            return super().commit()
    monkeypatch.setattr(appmod, "QSaveFile", Full)
    assert not appmod.save_png(img, path) and os.listdir(folder) == []
    assert not appmod.save_png(img, str(tmp_path / "missing" / "f.png"))


@needs_ffmpeg
def test_a_cropped_png_follows_the_preview_where_the_picture_size_changes(window, tmp_path, monkeypatch):  # noqa: F811
    parts = []
    for i, size in enumerate(("320x240", "640x480")):
        p = str(tmp_path / f"{i}.ts")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc=s={size}:r=25:d=2", "-c:v", "mpeg2video",
                        "-q:v", "2", "-output_ts_offset", str(i * 2), p], check=True)
        with open(p, "rb") as f:
            parts.append(f.read())
    path = str(tmp_path / "res.ts")
    with open(path, "wb") as f:
        f.write(b"".join(parts))
    _open(window, path)
    window.go_end()
    assert window.dec.current.width == 640 and window._rotated_frame_size() == (320, 240)
    monkeypatch.setattr(window, "_export_geometry", lambda: ((0, 0, 320, 240), None))
    saved = []
    monkeypatch.setattr(appmod, "save_png", lambda img, p: saved.append(img) or True)
    window.save_frame()
    assert _wait(lambda: saved)
    whole = window._frame_image(window.dec.current).scaled(320, 240)
    a, b = (np.frombuffer(i.convertToFormat(QImage.Format_RGB888).constBits(), np.uint8).astype(int)
            for i in (saved[0], whole))
    assert a.size == b.size and np.abs(a - b).mean() < 12


def test_a_banner_crop_is_never_larger_than_the_frame():
    v = VideoView()
    v._frame_w, v._frame_h = 640, 360
    for aspect in (50, 1 / 50, 16 / 9):
        for sx, sy in ((1, 1), (-1, -1), (1, -1)):
            r = v._grow_from_anchor(5, 8, sx, sy, 10, 10, aspect)
            assert 0 <= r.left() and 0 <= r.top() and r.right() <= 640 + 1e-6 and r.bottom() <= 360 + 1e-6
            assert r.width() / r.height() == pytest.approx(aspect)


# ------------------------------------------------------------------ opening
def test_a_file_that_is_no_video_gives_a_short_message(window, tmp_path, boxes):  # noqa: F811
    path = tmp_path / "notes.mp4"
    path.write_bytes(b"just text")
    for p in (str(path), str(tmp_path / "missing.mp4")):
        boxes.clear()
        window.open_file(p)
        assert _wait(lambda: boxes)
        text = " ".join(str(a) for a in boxes[-1][1][1:])
        assert os.path.basename(p) in text and "Traceback" not in text


def test_a_missing_ffprobe_is_named(monkeypatch):
    def gone(*a, **k):
        raise FileNotFoundError(2, "The system cannot find the file specified")
    monkeypatch.setattr(probe.subprocess, "Popen", gone)
    with pytest.raises(RuntimeError, match="ffprobe was not found.*Install ffmpeg"):
        probe_streams("v.mp4")


def test_a_dash_manifest_is_not_handed_to_ffprobe(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "_run", lambda *a, **k: pytest.fail("ffprobe was started"))
    path = tmp_path / "holiday.mp4"
    for start, tag in (("", "MPD"), ("\ufeff", "mpd"), ("<!--" + "x" * 9000 + "-->", "MPD")):
        path.write_text(f"{start}<?xml version='1.0'?><{tag}><BaseURL>//server/share/a.mp4</BaseURL></{tag}>", encoding="utf-8")
        with pytest.raises(ValueError, match="DASH"):
            probe_streams(str(path))
    path.write_bytes(b"\0\0\0\x20ftypisom<MPD")
    assert not probe.is_dash_manifest(str(path)) and not probe.is_dash_manifest(str(tmp_path))


@pytest.mark.skipif(os.name != "nt", reason="run.bat is for Windows")
@pytest.mark.parametrize("arg, want", [('"my clip & more.mp4"', "my clip & more.mp4"), (None, None),
                                       ("a,b=c;d.mp4", "a,b=c;d.mp4")])
def test_run_bat_passes_the_video_of_the_folder_it_is_called_from(tmp_path, arg, want):
    home, here = tmp_path / "the app", tmp_path / "videos"
    (home / "simplecut").mkdir(parents=True)
    here.mkdir()
    shutil.copy(os.path.join(APP_DIR, "run.bat"), home)
    (home / "requirements.txt").write_text("x")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(home / ".venv")], check=True)
    (home / ".venv" / "requirements.installed").write_text("x")
    (home / "simplecut" / "__init__.py").write_text("")
    (home / "simplecut" / "app.py").write_text(
        "import json, os, sys\nopen('args.tmp', 'w').write(json.dumps(sys.argv[1:]))\nos.replace('args.tmp', 'args.json')\n")
    line = f'call "{home / "run.bat"}"' + (f" {arg}" if arg else "")
    caller = tmp_path / "caller.bat"
    caller.write_text("@echo off\n" + line + "\n")
    subprocess.run(["cmd", "/c", str(caller)], cwd=here, check=True, timeout=60)
    out, end = home / "args.json", time.time() + 30
    while not out.exists() and time.time() < end:
        time.sleep(0.1)
    assert json.loads(out.read_text()) == ([] if want is None else [str(here / want)] if arg.startswith('"') else [want])


# ------------------------------------------------------------------ settings
@pytest.mark.parametrize("text", ["nan", "inf", "1e400", "nan:1", "inf:1", "1:inf", "0", "-2"])
def test_an_aspect_has_to_be_a_real_ratio(text):
    with pytest.raises(ValueError):
        defaults.parse_aspect(text)
    assert defaults.parse_aspect("2.39:1") == pytest.approx(2.39) and defaults.parse_aspect("1.5") == 1.5


def test_damaged_lengths_fall_back(store):
    for bad in ("inf", "nan", "1e300", "0"):
        store("defaults/fixed_seconds", bad)
        assert defaults.load_ui_defaults().fixed_seconds == defaults.BUILTIN_FIXED_SECONDS
    store("defaults/fixed_frames", 2_000_000_000)
    assert defaults.load_ui_defaults().fixed_frames == defaults.BUILTIN_FIXED_FRAMES


def test_a_damaged_waveform_span_falls_back(store, monkeypatch):
    store("waveform_span", "nan")
    for name in ("clean_temp", "clean_store", "clean_scores", "clean_envelopes"):
        monkeypatch.setattr(appmod, name, lambda *a, **k: 0)
    w = appmod.MainWindow()
    assert w.wave.span == appmod.DEFAULT_SPAN
    w.close()
    w.deleteLater()


# ------------------------------------------------------------------ distortion repair
@pytest.fixture
def editor():
    w = AdjustmentsWindow(np.full((180, 320, 3), 120, np.uint8))
    yield w
    w.done(0)
    w.deleteLater()


@pytest.mark.parametrize("bad", ["abc", "", "40.0", ["1", "2"], "99999999999"])
def test_damaged_settings_do_not_keep_the_repair_window_shut(store, bad):
    store("repair/crop_opacity", bad)
    store("repair/colors/grid", ["a", "b"])
    store("repair/colors/tilt", "no colour")
    w = AdjustmentsWindow(np.full((180, 320, 3), 120, np.uint8))
    assert w.panes["crop"].opacity.value() == (100 if bad == "99999999999" else 40)
    assert w.grid_color == QColor("#ed030f") and w.tilt_color == QColor("#ffffff")
    w.done(0)
    w.deleteLater()


def test_guides_that_can_not_be_straightened_change_nothing():
    rng = np.random.default_rng(3)
    frame = Frame(1280, 720)
    c = Corrections()
    p = c.perspective
    p.enabled, p.mode, p.intensity = True, "verticals", 100
    for _ in range(400):
        y, x0, x1 = rng.random(3)
        p.lines = [[[x0, y], [x1, y]], [[.8, .2], [.75, .9]]]      # (a level line can't become upright)
        h = perspective_homography(p, frame, 1.2)
        assert h is None or np.linalg.cond(h) < 1e9
    p.lines = [[[.2, .2], [.25, .9]], [[.8, .2], [.75, .9]]]
    assert not np.allclose(perspective_homography(p, frame, 1.2), np.eye(3))


def test_a_failed_preset_save_keeps_the_old_file(editor, tmp_path, boxes, monkeypatch):  # noqa: F811
    path = tmp_path / "p.json"
    path.write_text("the old preset")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(path), "")))
    monkeypatch.setattr("simplecut.repair.window.os.replace",
                        lambda *a: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    editor.save_file()
    assert path.read_text() == "the old preset" and boxes[-1][0] == "warning"
    assert [n for n in os.listdir(tmp_path) if n.endswith(".tmp")] == []
    monkeypatch.undo()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(path), "")))
    editor.save_file()
    from_json(path.read_text(encoding="utf-8"))


def test_loading_something_that_is_no_preset(editor, tmp_path, boxes, monkeypatch):  # noqa: F811
    path = tmp_path / "x.json"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(path), "")))
    for data in (b"\xff\xfe{\0", b"\x00\x80\x81video", b"[" * 200_000, b" " * (5 << 20)):
        path.write_bytes(data)
        boxes.clear()
        editor.load_file()
        assert boxes and "settings file" in boxes[-1][1][2] and "codec" not in boxes[-1][1][2]
    c = Corrections()
    c.horizon.enabled, c.horizon.angle = True, 3.0
    path.write_bytes(b"\xef\xbb\xbf" + to_json(c).encode())       # (saved again by Notepad)
    boxes.clear()
    editor.load_file()
    assert not boxes and editor.c.horizon.angle == 3.0


@pytest.mark.parametrize("text, ratio", [("2.39", 2.39), ("2.39:1", 2.39), ("3/2", 1.5), ("abc", None), ("inf/1", None),
                                         ("1920/1", None), ("0", None), ("-3/2", None), ("1/2/3", None)])
def test_a_typed_crop_ratio(editor, text, ratio, boxes, monkeypatch):  # noqa: F811
    panel = editor.dock.panels["crop"]
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: (text, True)))
    panel.aspect.setCurrentIndex(panel.aspect.findData("add_custom"))
    if ratio is None:
        assert boxes and text in boxes[-1][1][2] and panel.p.aspect != "custom"
    else:
        assert not boxes and panel.p.custom_ratio == pytest.approx(ratio)


@needs_ffmpeg
def test_a_repaired_export_without_ffmpeg_says_so(video, tmp_path, monkeypatch):
    from simplecut.export import make_export_job
    info = probe.probe(video)
    c = Corrections()
    c.horizon.enabled, c.horizon.angle = True, 3.0
    rx = RepairExport(RepairState.build(RepairSettings(c, 0, False), info.width, info.height, 0), 0, False, 0,
                      (info.width, info.height))
    job = make_export_job(info, 1.0, 2.0, str(tmp_path / "o.mp4"), ExportSettings(mode="nvenc", repair=rx))
    monkeypatch.setattr("simplecut.repair.export.subprocess.Popen",
                        lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError(2, "no such file")))
    done = []
    job.finished.connect(lambda ok, log: done.append((ok, log)))
    job.start()
    assert _wait(lambda: done)
    assert not done[0][0] and done[0][1].startswith("Could not start ffmpeg") and "Traceback" not in done[0][1]
    assert "GPU" not in done[0][1]
