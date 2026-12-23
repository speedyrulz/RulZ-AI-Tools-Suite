"""Audit 2026-12, second round: stored clip lists of unplugged drives, a source replaced during a batch, the
colour match (photo, warning, LUT), Preferences, the first-run dialog, reading the sound, joined files.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import os
import shutil
import subprocess
import time
from types import SimpleNamespace

import av
import numpy as np
import pytest

from test_core import APP, make_video  # noqa: F401  (sets up Qt, the settings file and sys.path)
from test_audit_2026_12_data import FakeJob, fake_jobs  # noqa: F401

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage, QImageReader  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from simplecut import cliplist, colormatch, joins, theme, waveform  # noqa: E402
from simplecut.cliplist import (BatchExport, ClipEntry, ClipList, DONE, FAILED, clean_store, store_dir,  # noqa: E402
                                store_path)
from simplecut.defaults import (ChooseLookDialog, PreferencesDialog, load_quick_defaults,  # noqa: E402
                                settings)
from simplecut.export import ExportSettings  # noqa: E402
from simplecut.probe import VideoInfo, have_ffmpeg  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg / ffprobe not on PATH")
NO_WINDOW = 0x08000000 if os.name == "nt" else 0
DAY = 86400


@pytest.fixture(autouse=True)
def clean_profile():
    shutil.rmtree(store_dir(), ignore_errors=True)
    settings().clear()
    yield
    shutil.rmtree(store_dir(), ignore_errors=True)
    settings().clear()


@pytest.fixture
def clip(tmp_path):
    return make_video(str(tmp_path / "c.mp4"), n=30, fps=30, gop=30)


# ------------------------------------------------------------------ clip lists of unplugged drives
def _stored(video, age_days):
    lst = ClipList.load(video)
    lst.entries.append(ClipEntry(0.0, 0.5))
    assert lst.save()
    p = store_path(video)
    old = time.time() - age_days * DAY
    os.utime(p, (old, old))
    return p


def test_an_old_list_outlives_a_start_with_its_drive_unplugged(clip):
    p = _stored(clip, 100)
    clean_store()                                   # the drive is there
    os.rename(clip, clip + ".away")
    now = time.time()
    clean_store(now)
    clean_store(now + 80 * DAY)
    assert os.path.exists(p)
    os.rename(clip + ".away", clip)                 # plugged in again: the days start over
    clean_store(now + 85 * DAY)
    os.rename(clip, clip + ".away")
    clean_store(now + 100 * DAY)
    clean_store(now + 180 * DAY)
    assert os.path.exists(p)
    clean_store(now + 191 * DAY)                    # gone for 91 days
    assert os.listdir(store_dir()) == []            # the list, and nothing left beside it


def test_opening_the_video_ends_the_days_it_was_missing(clip):
    """The drive may be plugged in only after the start, so clean_store() never sees the video."""
    p = _stored(clip, 100)
    os.rename(clip, clip + ".away")
    now = time.time()
    clean_store(now)
    os.rename(clip + ".away", clip)
    assert len(ClipList.load(clip)) == 1
    os.rename(clip, clip + ".away")
    clean_store(now + 91 * DAY)
    assert os.path.exists(p)


# ------------------------------------------------------------------ the source replaced during a batch
def test_clips_queued_on_a_file_that_is_replaced_fail(clip, tmp_path, fake_jobs):  # noqa: F811
    info = VideoInfo(path=clip, width=160, height=96, fps=30.0, duration=1.0)
    lst = ClipList(clip)
    lst.entries += [ClipEntry(0.0, 0.3, crop=(0, 0, 80, 48)), ClipEntry(0.4, 0.7, crop=(0, 0, 80, 48))]
    batch = BatchExport()
    batch.add(info, lst, lst.entries, ExportSettings(mode="nvenc"), False, str(tmp_path))
    with open(clip, "ab") as f:
        f.write(b"another file")
    fake_jobs[0].end(True)
    assert len(fake_jobs) == 1 and [e.status for e in lst] == [DONE, FAILED]
    assert "replaced" in lst.entries[1].error and not batch.running


# ------------------------------------------------------------------ colour match
def _dialog(rgb=(200, 150, 120)):
    img = QImage(64, 64, QImage.Format_RGB32)
    img.fill(QColor(*rgb))
    d = colormatch.ColorMatchDialog(img)
    d.ref_rgb = colormatch.qimage_to_rgb(img)
    d.r_view.set_image(d.ref_rgb)
    d._recompute()
    return d


def test_no_skin_warning_when_the_skin_filter_is_off():
    d = _dialog()
    assert "too few" not in d.stats_label.text()
    d.cb_skin.setChecked(False)
    assert "RGB(" in d.stats_label.text() and "too few" not in d.stats_label.text()
    blue = _dialog((20, 40, 220))                   # filter on, and really no skin
    assert "too few" in blue.stats_label.text()


def test_an_unreadable_photo_in_an_accented_folder_is_just_not_read(tmp_path, monkeypatch):
    photo = tmp_path / "x.heic"
    photo.write_bytes(b"not an image")

    def run(cmd, **k):                              # Windows with a Western code page: 0x81 is no character
        err = "Error opening C:\\\u00c1ngel\\x.heic".encode("utf-8")
        if k.get("text"):
            err = err.decode(k.get("encoding") or "cp1252", k.get("errors") or "strict")
        return subprocess.CompletedProcess(cmd, 1, "", err)
    monkeypatch.setattr(colormatch.subprocess, "run", run)
    assert colormatch.load_image(str(photo)) is None


@needs_ffmpeg
def test_a_photo_ffmpeg_refuses_in_a_real_accented_folder(tmp_path):
    folder = tmp_path / "\u00c1ngel"                # (its UTF-8 holds the 0x81 above, in ffmpeg's own message)
    folder.mkdir()
    photo = folder / "x.heic"
    photo.write_bytes(b"not an image")
    assert colormatch.load_image(str(photo)) is None


def test_a_photo_over_qts_own_size_limit_is_read(tmp_path):
    photo = str(tmp_path / "big.png")
    img = QImage(1000, 800, QImage.Format_RGB32)    # 3 MB, with the limit set to 1 (it is 256 by default)
    img.fill(QColor(200, 150, 120))
    assert img.save(photo)
    before = QImageReader.allocationLimit()
    QImageReader.setAllocationLimit(1)
    try:
        back = colormatch.load_image(photo)
        assert back is not None and back.width() == 1000
        assert 1000 < QImageReader.allocationLimit()   # 200 MP phone photos fit, and it is still a limit
    finally:
        QImageReader.setAllocationLimit(before)


@needs_ffmpeg
def test_the_exported_lut_gives_exactly_the_preview(tmp_path, monkeypatch):
    monkeypatch.setattr(colormatch, "temp_dir", lambda: str(tmp_path))
    ramp = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2).repeat(2, axis=0)
    for corr in (colormatch.Correction((1.4, 0.8, 0.6), 1.3), colormatch.Correction((1.0, 1.0, 1.0), 1.0)):
        tables = colormatch.build_tables(corr)
        path = colormatch.write_cube_1d(tables)
        out = subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "256x2", "-i", "-",
                              "-vf", colormatch.ffmpeg_lut_filter(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             input=ramp.tobytes(), capture_output=True, check=True, cwd=str(tmp_path),
                             creationflags=NO_WINDOW).stdout
        got = np.frombuffer(out, np.uint8).reshape(2, 256, 3)
        assert np.array_equal(got, colormatch.apply_tables(ramp, tables))


# ------------------------------------------------------------------ Preferences, first run
def test_the_quick_form_follows_export_while_it_uses_the_same_settings():
    d = PreferencesDialog()
    assert d.cb_same.isChecked()
    d.exp_form.cq.setValue(30)
    d.tabs.setCurrentIndex(1)
    assert d.quick_form.cq.value() == 30            # what the greyed form shows
    d.exp_form.cq.setValue(31)
    d.cb_same.setChecked(False)
    assert d.quick_form.cq.value() == 31            # ...and what unticking starts from
    d.quick_form.cq.setValue(12)                    # settings of its own from here on
    d.tabs.setCurrentIndex(0)
    d.tabs.setCurrentIndex(1)
    assert d.quick_form.cq.value() == 12
    d._save()
    assert load_quick_defaults().cq == 12
    d = PreferencesDialog()                         # stored apart: opening the dialog keeps them
    assert not d.cb_same.isChecked() and (d.exp_form.cq.value(), d.quick_form.cq.value()) == (31, 12)


def test_the_arrow_keys_switch_the_look():
    mode = theme.mode()
    d = ChooseLookDialog(APP)
    try:
        d.show()
        d.activateWindow()
        APP.processEvents()
        for key, choice in ((Qt.Key_Right, theme.LIGHT), (Qt.Key_Left, theme.DARK)):
            QTest.keyClick(d.b_continue, key)
            assert d.choice == choice
    finally:
        d.close()
        theme.apply_mode(APP, mode)


# ------------------------------------------------------------------ reading the sound
@needs_ffmpeg
def test_a_sound_read_can_be_stopped_after_the_sound_has_ended(tmp_path):
    path = str(tmp_path / "v.mkv")                  # half a second of sound, 20 s of picture
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=64x36:r=25:d=20",
                    "-f", "lavfi", "-i", "sine=440:r=48000:d=0.5", "-c:v", "mpeg4", "-c:a", "pcm_s16le", path],
                   check=True, creationflags=NO_WINDOW)
    env = waveform.read_envelope(path)
    assert 95 <= len(env) <= 105
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 300
    with pytest.raises(waveform.Cancelled):
        waveform.read_envelope(path, cancelled=stop)


def _packets(results, index=1):
    """A container and its sound stream: a packet per result, which is its frames or the error it gives."""
    def decode(r):
        if isinstance(r, Exception):
            raise r
        return r
    sound = SimpleNamespace(index=index)
    packets = [SimpleNamespace(stream=sound, decode=lambda r=r: decode(r)) for r in results]
    return SimpleNamespace(demux=lambda *s: iter(packets), streams=SimpleNamespace(video=())), sound


def test_a_packet_with_the_decoders_own_error_is_skipped():
    # (the AAC decoder answers some damaged packets with EPERM, or with a code no name is known for)
    results = [["a"], av.error.PermissionError(1, "Operation not permitted"), ["b"],
               av.error.UndefinedError(50531338, "unknown"), av.error.InvalidDataError(1094995529, "bad"), ["c"]]
    assert list(waveform._frames(*_packets(results))) == ["a", "b", "c"]


def test_a_sound_track_that_does_not_decode_at_all_is_an_error():
    """(It was taken for a video without sound, and stored as that.)"""
    results = [av.error.InvalidDataError(1094995529, "bad"), [], av.error.InvalidDataError(1094995529, "last")]
    with pytest.raises(av.error.InvalidDataError, match="last"):
        list(waveform._frames(*_packets(results)))
    assert list(waveform._frames(*_packets([[], []]))) == []    # no packet failed: no sound, no error


# ------------------------------------------------------------------ joined files
def test_the_second_try_leaves_out_the_sound_until_the_parser_has_found_its_feet():
    """Where the first recording was cut off at any byte, broken packets were found up to the 7th of the
    new part."""
    plan = joins.Plan(runs={0: [(0, 0.0), (100, 4.0)], 1: [(0, 0.0), (200, 4.0)]}, duration=8.0, video=0, sound=[1],
                      counts={0: 200, 1: 400}, tracks={1: joins.Track(1, "aac")})
    skipped = plan.fragments(1)
    assert set(range(196, 207)) <= set(skipped) and len(skipped) <= 16
