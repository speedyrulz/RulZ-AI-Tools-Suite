"""Fill with clips without black, faded and silent parts, in the dialog and in the main window: what the boxes need
and how they get it, the clips that come out, and the reads behind it.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import os
import subprocess
import threading
import time

import numpy as np
import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)

from PySide6.QtWidgets import QDialog, QMessageBox  # noqa: E402

from simplecut import app as appmod, defaults, scenes, waveform  # noqa: E402
from simplecut.fill import FillDialog  # noqa: E402
from simplecut.probe import have_ffmpeg  # noqa: E402
from simplecut.scenes import SceneScores  # noqa: E402
from simplecut.skip import BLACK, SILENCE  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not on PATH")
NTSC = "30000/1001"
VIDEO_FIRST, SOUND_FIRST = "The video has to be read for this first", "The sound has to be read for this first"

# The picture, frame by frame (a flat grey): black, a fade, a scene, a hard cut to a dark one, black, a last scene.
GREYS = ([16] * 30 + [16 + 8 * i for i in range(15)] + [136] * 75 + [50] * 60 + [16] * 20 + [180] * 100)
GONE = [0 <= i < 45 or 180 <= i < 200 for i in range(300)]
CUTS = [120, 200]            # (what is black between 180 and 200 belongs to the second scene here)
QUIET = (7.0, 8.5)           # seconds without sound: frames 210 to 255


# ------------------------------------------------------------------ the dialog
SOURCES = [("scenes", "Every scene", False, "find the scene cuts first (X)"), ("video", "The whole video", True, "")]


@pytest.fixture
def dialog():
    asked, reads = [], []

    def count(*a):
        asked.append(a)
        return (7, 0) if len(a) == 3 else (5, 2)
    dlg = FillDialog(SOURCES, count, "20 frames", None, lambda key, skip: f", leaving out {'+'.join(sorted(skip))}",
                     reads.append)
    dlg.asked, dlg.reads = asked, reads
    return dlg


def test_the_boxes_are_off_and_change_nothing_at_first(dialog):
    assert [b.text() for b in dialog.boxes.values()] == ["Skip black and faded parts", "Skip silent parts"]
    assert all(b.toolTip() for b in dialog.boxes.values())
    for kind in dialog.boxes:
        dialog.set_skip(kind, True)
    assert not dialog.skip() and dialog.asked == [("video", 0, 0)]
    assert dialog.summary.text() == "Adds 7 clips"


def test_a_tick_counts_again_and_says_what_is_left_out(dialog):
    dialog.set_skip(BLACK, True)
    dialog.boxes[BLACK].setChecked(True)
    assert dialog.asked[-1] == ("video", 0, 0, frozenset([BLACK])) and dialog.skip() == {BLACK}
    assert dialog.summary.text() == "Adds 5 clips (2 ranges are too short), leaving out black"
    assert dialog.ok_btn.text() == "Add 5 clips"
    dialog.boxes[BLACK].setChecked(False)
    assert dialog.summary.text() == "Adds 7 clips"


def test_a_box_without_its_data(dialog):
    box, btn, note = dialog.boxes[BLACK], dialog.read_btns[BLACK], dialog.skip_notes[BLACK]
    dialog.set_skip(BLACK, False, VIDEO_FIRST, True)
    assert not box.isEnabled() and btn.isVisibleTo(dialog) and btn.text() == "Read the video"
    assert note.isVisibleTo(dialog) and note.text() == VIDEO_FIRST and note.objectName() == "note"
    assert not btn.autoDefault()
    btn.click()
    assert dialog.reads == [BLACK]
    dialog.set_skip(BLACK, False, "Reading the video… 12 %")
    assert not btn.isVisibleTo(dialog) and not box.isEnabled() and not box.isChecked()
    dialog.set_skip(BLACK, True)
    assert box.isEnabled() and box.isChecked() and not note.isVisibleTo(dialog)
    box.setChecked(False)
    dialog.set_skip(BLACK, True)          # (told again: the user's own choice stays)
    assert not box.isChecked()


def test_a_box_that_nobody_asked_for_is_not_ticked(dialog):
    dialog.set_skip(SILENCE, False, "Reading the sound… 12 %")
    dialog.set_skip(SILENCE, True)
    assert dialog.boxes[SILENCE].isEnabled() and not dialog.boxes[SILENCE].isChecked()
    # and a read that failed after the button was pressed is not wanted any more
    dialog.set_skip(BLACK, False, VIDEO_FIRST, True)
    dialog.read_btns[BLACK].click()
    dialog.set_skip(BLACK, False, "The video could not be read: x", True)
    dialog.set_skip(BLACK, True)
    assert not dialog.boxes[BLACK].isChecked()


def test_the_dialog_grows_with_its_texts(dialog):
    dialog.show()
    for kind in dialog.boxes:
        dialog.set_skip(kind, False, "The video could not be read: " + "a long reason " * 8, True)
    APP.processEvents()
    assert dialog.height() >= dialog.layout().totalHeightForWidth(dialog.width())
    for note in dialog.skip_notes.values():
        assert note.height() >= note.heightForWidth(note.width())
    dialog.close()


# ------------------------------------------------------------------ the window
@pytest.fixture(autouse=True)
def own_settings(tmp_path, monkeypatch):
    """Settings, clip lists and stored reads of this test alone."""
    monkeypatch.setenv(defaults.SETTINGS_ENV, str(tmp_path / "settings.ini"))
    for var in ("APPDATA", "LOCALAPPDATA"):
        (tmp_path / var.lower()).mkdir()
        monkeypatch.setenv(var, str(tmp_path / var.lower()))
    for name in ("question", "information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Yes))
    for name in ("clean_temp", "clean_store", "clean_scores", "clean_envelopes"):
        monkeypatch.setattr(appmod, name, lambda *a, **k: 0)
    monkeypatch.setattr(appmod, "output_dir", lambda: None)


@pytest.fixture
def window():
    """A window without the sound strip: nothing is read by itself."""
    w = appmod.MainWindow()
    w.show_waveform(False)
    yield w
    w.close()
    w.deleteLater()
    APP.processEvents()


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """video(ext, rate, sound): the picture of GREYS with a tone that stops in QUIET."""
    d, made = tmp_path_factory.mktemp("skip"), {}

    def get(ext="mp4", rate=30, sound=True):
        key = ext, str(rate), sound
        if key not in made:
            p = str(d / f"v{len(made)}.{ext}")
            raw = b"".join(bytes([g]) * (64 * 48) + b"\x80" * (64 * 24) for g in GREYS)
            tone = f"aevalsrc=exprs='if(between(t,{QUIET[0]},{QUIET[1]}),0,0.4*sin(2500*t))':s=48000:d=10"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "64x48",
                            "-r", str(rate), "-i", "-", *(["-f", "lavfi", "-i", tone] if sound else []),
                            "-c:v", "libx264", "-qp", "0", "-g", "15", "-bf", "0", "-weightp", "0",
                            *(["-c:a", "pcm_s16le" if ext in ("avi", "mkv") else "aac"] if sound else []), p],
                           input=raw, check=True)
            made[key] = p
        return made[key]
    return get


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


def _length(w, frames):
    w.fixed_unit, w.fixed_frames = "frames", frames
    w._fixed_wanted = w.fixed_seconds, frames


def _fill(monkeypatch, w, act, accept=True):
    """Run Fill with clips; act(dialog) is what happens while it is open."""
    def run(dlg):
        dlg.show()
        act(dlg)
        dlg.hide()
        return QDialog.Accepted if accept else QDialog.Rejected
    monkeypatch.setattr(appmod.FillDialog, "exec", run)
    w.fill_with_clips()


def _known(w):
    """Both reads done, as earlier ones left them."""
    w.scene_scores = scenes.scan(w.info.path)
    w._refresh_scenes()
    env = waveform.read_envelope(w.info.path)
    assert env is None or waveform.save_envelope(w.info.path, env)


def _places(w):
    return [round((e.start - w.info.start_time) * w.info.fps) for e in w.clips.entries]


def _tick(dlg, *kinds, source="video", gap=0, limit=0):
    dlg.radios[source].setChecked(True)
    dlg.gap.setValue(gap)
    dlg.limit.setValue(limit)
    for kind in kinds:
        assert dlg.boxes[kind].isEnabled() and not dlg.boxes[kind].isChecked()
        dlg.boxes[kind].setChecked(True)


def _notes(dlg):
    return [n.text() if n.isVisibleTo(dlg) else "" for n in dlg.skip_notes.values()]


def _buttons(dlg):
    return [b.isVisibleTo(dlg) for b in dlg.read_btns.values()]


@needs_ffmpeg
@pytest.mark.parametrize("ext, rate", [("mp4", 30), ("mp4", NTSC), ("mkv", 30), ("mkv", NTSC), ("ts", 30),
                                       ("avi", 30)])
@pytest.mark.parametrize("length", [7, 10])
def test_no_clip_has_a_black_or_faded_frame_or_silence(window, video, monkeypatch, ext, rate, length):
    w = window
    _open(w, video(ext, rate))
    _known(w)
    _length(w, length)
    seen = []
    _fill(monkeypatch, w, lambda dlg: (_tick(dlg, BLACK, SILENCE), seen.append(dlg.summary.text())))
    times = w.scene_scores.times
    assert len(times) == 300
    lag = appmod.made_up_lag(w.info)
    assert (lag > 0) == (ext == "avi")
    fd = w.info.frame_duration
    zero = 0.0 if ext != "ts" else w.info.start_time      # (the sound's clock begins with the picture's)
    ((a, b),) = w._fill_gone()[SILENCE].seconds
    assert (a - lag - zero, b - lag - zero) == pytest.approx((QUIET[0] + 0.05, QUIET[1] - 0.05), abs=0.03)
    firsts = []
    for e in w.clips.entries:
        inside = [i for i, t in enumerate(times) if e.start - 1e-4 <= t < e.end - 1e-4]
        assert len(inside) == length and not any(GONE[i] for i in inside)
        firsts.append(inside[0])
        a, b = e.start - lag - zero, e.end - lag - zero
        assert b <= QUIET[0] + 0.06 + fd or a >= QUIET[1] - 0.06 - fd
    assert firsts[0] in (45, 46)                          # the first frame after the fade
    assert 200 in firsts                                  # and after a hard cut from black
    assert len(firsts) >= (135 + 9 + 43) // length - 4
    # 45 frames, 20 frames, and the pause less what stays beside the sound
    assert seen[0].startswith(f"Adds {len(firsts)} clips, leaving out 2.") and "s of black and 1.4 s of" in seen[0]
    left_out = seen[0].split(" clips")[1]
    assert w.status.currentMessage() == f"Added {len(firsts)} clips to the clip list{left_out}."


@needs_ffmpeg
def test_scenes_limits_and_gaps_with_a_skipped_part(window, video, monkeypatch):
    w = window
    _open(w, video())
    _known(w)
    w.scene_cuts = [c / 30 for c in CUTS]
    seen = []

    def act(*kinds, **k):
        def run(dlg):
            _tick(dlg, *kinds, source="scenes", **k)
            seen.append(dlg.summary.text())
        return run
    _length(w, 60)
    _fill(monkeypatch, w, act(BLACK))                       # 75, 60 and 100 frames are left
    assert _places(w) == [45, 120, 200] and seen[-1].startswith("Adds 3 clips, leaving out 2.2 s of black")
    w._clear_clips()
    _length(w, 76)
    _fill(monkeypatch, w, act())
    assert _places(w) == [0, 120, 200] and seen[-1] == "Adds 3 clips"
    w._clear_clips()
    _fill(monkeypatch, w, act(BLACK))
    assert _places(w) == [200] and seen[-1] == "Adds 1 clip (2 scenes are too short), leaving out 2.2 s of black"
    assert w.status.currentMessage() == ("Added 1 clip to the clip list, leaving out 2.2 s of black. 2 scenes left "
                                         "out (too short for a clip).")
    w._clear_clips()
    _length(w, 8)
    _fill(monkeypatch, w, act(SILENCE, limit=2, gap=60))    # the last scene: 200 to 211, 254 to 300
    assert _places(w) == [0, 68, 120, 188, 200, 268]
    assert "1.4 s of silence" in seen[-1] and "black" not in seen[-1]


@needs_ffmpeg
def test_the_boxes_are_off_again_next_time(window, video, monkeypatch):
    w = window
    _open(w, video())
    _known(w)
    _fill(monkeypatch, w, lambda dlg: _tick(dlg, BLACK, SILENCE))
    assert len(w.clips)
    seen = []
    _fill(monkeypatch, w, lambda dlg: seen.append(dlg.skip()), accept=False)
    assert seen == [frozenset()]


@needs_ffmpeg
def test_the_buttons_read_what_is_missing_and_tick_the_boxes(window, video, monkeypatch):
    w = window
    _open(w, video())
    _length(w, 20)

    def act(dlg):
        assert _notes(dlg) == [VIDEO_FIRST, SOUND_FIRST] and _buttons(dlg) == [True, True]
        assert not dlg.radios["scenes"].isEnabled() and w.envelope is None
        assert not w._wave_threads and not w._scene_threads
        for btn in dlg.read_btns.values():
            btn.click()
        assert _buttons(dlg) == [False, False]
        assert _notes(dlg)[0].startswith("Reading the video… ") and w.sc_progress.isVisibleTo(w)
        assert _notes(dlg)[1].startswith("Reading the sound… ")
        assert _wait(lambda: all(b.isChecked() for b in dlg.boxes.values()))
        assert _notes(dlg) == ["", ""] and "of black and 1.4 s of silence" in dlg.summary.text()
        assert dlg.radios["scenes"].isEnabled() and w.scene_scores.has_brightness   # (that read finds these too)
        assert not w.sc_progress.isVisibleTo(w)
    _fill(monkeypatch, w, act)
    assert w.wave.isHidden() and w.envelope is not None and len(w.clips)
    # next time all of it is there, the sound from the moment the dialog opens
    path = w.info.path
    w.close_video()
    assert w.envelope is None
    _open(w, path)
    assert w.envelope is None and not w._wave_threads
    _fill(monkeypatch, w, lambda dlg: _tick(dlg, BLACK, SILENCE), accept=False)
    assert w.envelope is not None and w.wave.isHidden() and not w._wave_threads and not w._scene_threads
    w.show_waveform(True)
    assert w.wave.state == waveform.READY and w.wave.envelope is w.envelope and not w._wave_threads


class Held:
    """A read that waits until it is let go."""

    def __init__(self, real):
        self.real, self.go, self.runs, self.fail = real, threading.Event(), 0, None

    def __call__(self, path, progress=None, cancelled=None):
        self.runs += 1
        progress(0.42)
        while not self.go.wait(0.005):
            if cancelled():
                raise waveform.Cancelled
        if self.fail:
            raise ValueError(self.fail)
        return self.real(path, None, cancelled)


@pytest.fixture
def held(monkeypatch):
    """The two reads, each held until its go is set."""
    both = Held(scenes.scan), Held(waveform.read_envelope)
    monkeypatch.setattr(scenes, "scan", both[0])
    monkeypatch.setattr(waveform, "read_envelope", both[1])
    yield both
    for h in both:
        h.go.set()


@needs_ffmpeg
def test_progress_and_reads_that_go_on_after_the_dialog(window, video, monkeypatch, held):
    w = window
    _open(w, video())

    def act(dlg):
        for btn in dlg.read_btns.values():
            btn.click()
        assert _wait(lambda: _notes(dlg) == ["Reading the video… 42 %", "Reading the sound… 42 %"])
        assert not any(b.isEnabled() for b in dlg.boxes.values())
        assert w.sc_progress.value() == 420
        w.find_scene_cuts()
        assert "are being found" in w.status.currentMessage()
    _fill(monkeypatch, w, act, accept=False)
    _fill(monkeypatch, w, lambda dlg: (_wait(lambda: False, 0.05), _notes(dlg)[0].index("42 %")), accept=False)
    assert [h.runs for h in held] == [1, 1]
    w.show_waveform(True)          # the strip shows the read that is running, and doesn't start another ...
    assert w.wave.state == waveform.READING
    w.show_waveform(False)         # ... and hidden again it doesn't stop it
    assert w._wave_thread is not None and not w._wave_thread.cancelled
    for h in held:
        h.go.set()
    assert _wait(lambda: w.envelope is not None and w.scene_scores is not None)
    assert w.wave.isHidden() and [h.runs for h in held] == [1, 1]
    assert _wait(lambda: not w._wave_threads and not w._scene_threads)
    assert os.path.exists(waveform.waves_path(w.info.path)) and os.path.exists(scenes.scores_path(w.info.path))


@needs_ffmpeg
def test_the_strips_own_read_serves_the_dialog(video, monkeypatch, held):
    w = appmod.MainWindow()        # (with the strip)
    try:
        _open(w, video())
        assert w._wave_thread is not None

        def act(dlg):
            assert _wait(lambda: _notes(dlg)[1] == "Reading the sound… 42 %") and _buttons(dlg) == [True, False]
            held[1].go.set()
            assert _wait(lambda: dlg.boxes[SILENCE].isEnabled())
            assert not dlg.boxes[SILENCE].isChecked()      # (nobody asked for it)
        _fill(monkeypatch, w, act, accept=False)
        assert held[1].runs == 1 and w.wave.state == waveform.READY and w.wave.envelope is w.envelope
        # hidden and shown again: not read again
        w.show_waveform(False)
        w.show_waveform(True)
        assert held[1].runs == 1 and w.wave.state == waveform.READY
        w.close_video()
        assert w.envelope is None and w.wave.envelope is None
    finally:
        w.close()
        w.deleteLater()
        APP.processEvents()


@needs_ffmpeg
def test_hiding_the_strip_still_stops_its_own_read(video, held):
    w = appmod.MainWindow()
    try:
        _open(w, video())
        t = w._wave_thread
        w.show_waveform(False)
        assert t.cancelled and w._wave_thread is None and w.wave.state == waveform.IDLE
    finally:
        w.close()
        w.deleteLater()
        APP.processEvents()


@needs_ffmpeg
def test_a_scan_of_an_older_version_is_read_again_only_when_asked(window, video, monkeypatch, held):
    w = window
    s = held[0].real(video())
    assert scenes.save_scores(video(), SceneScores(s.times, s.score, s.settle))
    _open(w, video())
    cuts = list(w.scene_cuts)
    assert cuts and not w.scene_scores.has_brightness
    w.find_scene_cuts()
    assert held[0].runs == 0 and "scene cut" in w.status.currentMessage()

    def act(dlg):
        assert dlg.radios["scenes"].isEnabled() and _buttons(dlg)[0]
        assert _notes(dlg)[0] == "The video has to be read once more: the last read didn't note its brightness"
        dlg.read_btns[BLACK].click()
        assert dlg.radios["scenes"].isEnabled() and w.scene_cuts == cuts
    _fill(monkeypatch, w, act, accept=False)
    assert _wait(lambda: held[0].runs == 1)     # (its thread may only be starting)
    assert w.scene_cuts == cuts and w.b_next_scene.isEnabled()
    w.next_scene()
    assert w.dec.time == pytest.approx(cuts[0], abs=1e-3)
    held[0].go.set()
    assert _wait(lambda: w.scene_scores.has_brightness)
    assert w.scene_cuts == cuts
    assert _wait(lambda: not w._scene_threads)
    back = scenes.load_scores(video())
    assert back.has_brightness and back.cuts() == cuts


@needs_ffmpeg
def test_stopping_or_failing_a_read_brings_the_button_back(window, video, monkeypatch, held):
    w = window
    _open(w, video())

    def act(dlg):
        dlg.read_btns[BLACK].click()
        assert _buttons(dlg)[0] is False
        w._scene_cancel()
        assert _notes(dlg)[0] == VIDEO_FIRST and _buttons(dlg)[0]
        for h in held:
            h.fail = "Invalid data"
            h.go.set()
        for btn in dlg.read_btns.values():
            btn.click()
        assert _wait(lambda: _buttons(dlg) == [True, True])
        assert _notes(dlg) == ["The video could not be read: Invalid data", "The sound could not be read: Invalid data"]
        assert dlg.ok_btn.isEnabled() and not any(b.isEnabled() for b in dlg.boxes.values())
        for h in held:
            h.fail = None
        for btn in dlg.read_btns.values():
            btn.click()
        assert _wait(lambda: dlg.skip() == {BLACK, SILENCE})
    _fill(monkeypatch, w, act, accept=False)


@needs_ffmpeg
def test_a_video_without_sound(window, video, monkeypatch):
    w = window
    _open(w, video(sound=False))

    def act(dlg):
        assert _notes(dlg)[1] == "This video has no sound" and _buttons(dlg) == [True, False]
        assert not dlg.boxes[SILENCE].isEnabled()
    _fill(monkeypatch, w, act, accept=False)


@needs_ffmpeg
def test_a_dialog_whose_video_was_replaced_starts_and_shows_nothing(window, video, monkeypatch, held):
    w = window
    _open(w, video())

    def act(dlg):
        w.close_video()
        for btn in dlg.read_btns.values():
            btn.click()
        _open(w, video("mkv"))
        for btn in dlg.read_btns.values():
            btn.click()
        w.find_scene_cuts()
        _wait(lambda: False, 0.05)
        assert _notes(dlg) == [VIDEO_FIRST, SOUND_FIRST] and dlg.gap.setValue(3) is None
    _fill(monkeypatch, w, act)
    assert not w.clips.entries and held[1].runs == 0 and held[0].runs == 1


@needs_ffmpeg
def test_counting_is_quick_with_thousands_of_clips(window, video, monkeypatch):
    w = window
    _open(w, video())
    info, n = w.info, 432_000
    monkeypatch.setattr(w, "_video_frames", lambda: n)
    info.duration = n / 30
    t = np.arange(n) / 30
    dark = np.arange(n) % 1000 < 30
    z = np.zeros(n, np.float32)
    w.scene_scores = SceneScores(t, z, z, np.where(dark, 0, 50).astype(np.float32),
                                 np.where(dark, 0, 90).astype(np.float32))
    w.envelope = waveform.Envelope(0, np.full(n, 0.3, np.float32), np.full(n, 0.3, np.float32))
    w.envelope.rms[:] = np.where(np.arange(n) % 2000 < 400, 0, 0.3)
    w.envelope.peak[:] = w.envelope.rms
    w.fixed, w.fixed_unit, w.fixed_frames = True, "frames", 20
    w.clips.entries = [w._make_entry(*w._box_range(info.start_time + i * info.frame_duration))
                       for i in range(0, 100_000, 20)]
    plan, both = w._fill_planner(), frozenset((BLACK, SILENCE))
    first = plan("video", 0, 0, both)
    t0 = time.perf_counter()
    assert plan("video", 0, 0, both) == first and plan.left_out("video", both)
    assert time.perf_counter() - t0 < 0.1
    assert w._fill_planner()._gone[BLACK] is plan._gone[BLACK]       # (found once per video)
    w.clips.entries = []
