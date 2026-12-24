"""Changing a clip that is in the list already: "Load this clip's settings" brings it back into the window,
"Replace with current selection" puts the window's selection in its place, and "Go to clip" tells when the
fixed-length box is not the clip's own length.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import os
import subprocess

import numpy as np
import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)
from test_frame_model_window import (_open, _pick, _type, _wait, boxes, make_window, on_cpu,  # noqa: F401
                                     own_settings, window)

from PySide6.QtCore import QRectF  # noqa: E402
from PySide6.QtWidgets import QMenu  # noqa: E402

from simplecut import app as appmod, cliplist, defaults  # noqa: E402
from simplecut.cliplist import DONE, FAILED, NO_REPAIR, PENDING, QUEUED, RUNNING, ClipEntry, ClipList  # noqa: E402
from simplecut.cropview import explains  # noqa: E402
from simplecut.probe import have_ffmpeg  # noqa: E402

pytestmark = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not on PATH")
LOADED = "settings are loaded. Change what you need"


# ------------------------------------------------------------------ set-up
@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """video(ext, rate, size, seconds): a test picture that changes with every frame."""
    d, made = tmp_path_factory.mktemp("clips"), {}

    def get(ext="mp4", rate="30000/1001", size="320x180", seconds=4):
        key = ext, rate, size, seconds
        if key not in made:
            p = str(d / f"v{len(made)}.{ext}")
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                            f"testsrc2=s={size}:r={rate}:d={seconds}", "-c:v", "libx264", "-preset", "ultrafast",
                            "-pix_fmt", "yuv420p", "-g", "15", p], check=True)
            made[key] = p
        return made[key]
    return get


def _tables(add=10):
    t = np.tile(np.arange(256, dtype=np.uint8), (3, 1))
    t[0] = np.clip(t[0].astype(int) + add, 0, 255)
    return t


def _repair(angle=4.0, rotation=0, flip=False):
    pytest.importorskip("cv2")
    from simplecut.repair.core.params import Corrections
    from simplecut.repair.pipeline import RepairSettings
    c = Corrections()
    c.horizon.enabled, c.horizon.angle = True, angle
    return RepairSettings(c, rotation, flip)


def _at(w, i):
    return w.info.start_time + i * w.info.frame_duration


def _mark(w, a, b):
    """In on frame a, Out on frame b, set the way the keys do."""
    w.b_fixed.setChecked(False)
    w.seek_to(w._cut_time(_at(w, a)))
    w.set_in()
    w.seek_to(w._cut_time(_at(w, b)))
    w.set_out()


def _drag(w, x, y, bw, bh):
    """A crop box as the mouse leaves it: anywhere between the pixels."""
    if not w.b_crop.isChecked():
        w.b_crop.setChecked(True)
    w.view.crop = QRectF(x, y, bw, bh)
    w.view.set_aspect(w.view.aspect)


def _fixed_at(w, i):
    w.b_fixed.setChecked(True)
    w._set_sel_start(_at(w, i), seek=True)


# Each makes one kind of clip with the window's own controls.
def _plain(w):
    _mark(w, 20, 55)


def _to_the_end(w):
    w.b_fixed.setChecked(False)
    w.seek_to(w._cut_time(_at(w, 31)))
    w.set_in()


def _cropped(w):
    _plain(w)
    _drag(w, 31.4, 17.7, 201.3, 99.8)


def _cropped_locked(w):
    _plain(w)
    w.aspect_combo.setCurrentText("9:16")
    _drag(w, 151.2, 10, 71, 126)


def _scaled(w):
    _plain(w)
    w.aspect_combo.setCurrentText("9:16")
    w.b_crop.setChecked(True)
    w.rb_scale.setChecked(True)
    _type(w.out_h, "1920")


def _scaled_free(w):
    _plain(w)
    _drag(w, 40, 20, 150, 90)
    w.rb_scale.setChecked(True)
    _type(w.out_w, "200")
    _type(w.out_h, "174")


def _rotated(w):
    _plain(w)
    w.rotate()
    _drag(w, 12.5, 90.5, 101, 177)


def _flipped(w):
    _plain(w)
    _drag(w, 30, 20, 100, 80)
    w.flip_h()


def _turned_all(w):
    _plain(w)
    w.flip_h()
    w.rotate()
    w.rotate()
    w.rotate()


def _coloured(w):
    _plain(w)
    w._set_color(_tables(), "warmer")


def _repaired(w):
    _plain(w)
    w._set_repair(_repair())
    _drag(w, 20, 15, 120, 90)


def _repaired_then_turned(w):
    _plain(w)
    w.rotate()
    w._set_repair(_repair(3.0, w.rotation, w.flip))
    w.rotate()
    w.flip_h()
    _drag(w, 9, 11, 130, 70)


def _fixed_seconds(w):
    _type(w.len_sec, "1.27")
    _fixed_at(w, 17)


def _fixed_frames(w):
    _type(w.len_frames, "24")
    _fixed_at(w, 40)


def _wan(w):
    _pick(w, "wan22_14b")
    _type(w.len_frames, "33")
    _fixed_at(w, 23)


def _ltx_cropped(w):
    _pick(w, "ltx")
    _type(w.len_frames, "41")
    _fixed_at(w, 11)
    w.flip_h()
    w.aspect_combo.setCurrentText("1:1")
    w.b_crop.setChecked(True)
    w.rb_scale.setChecked(True)
    _type(w.out_w, "512")


def _custom_model(w):
    _pick(w, "custom")
    _type(w.model_rate, "12.5")
    _type(w.len_frames, "20")
    _fixed_at(w, 30)


def _model_at_the_end(w):
    _pick(w, "h3")
    _type(w.len_frames, "22")
    w.b_fixed.setChecked(True)
    w.sel_to_end()


KINDS = [_plain, _to_the_end, _cropped, _cropped_locked, _scaled, _scaled_free, _rotated, _flipped, _turned_all,
         _coloured, _repaired, _repaired_then_turned, _fixed_seconds, _fixed_frames, _wan, _ltx_cropped,
         _custom_model, _model_at_the_end]


def _tidy(w):
    """The window as it is after opening a video, with its own length."""
    if w.fixed:
        w.b_fixed.setChecked(False)
    _pick(w, "")
    w.clear_marks()
    w._set_color(None, "")
    w._set_repair(None)
    while w.rotation:
        w.rotate()
    if w.flip:
        w.flip_h()
    w.b_crop.setChecked(False)
    w.view.crop = None
    w.rb_native.setChecked(True)
    w.aspect_combo.setCurrentText("Free")


def _scramble(w):
    """Every setting something else than any of the clips above has."""
    _tidy(w)
    w.rotate()
    w.flip_h()
    w.rotate()
    w.rotate()
    w._set_color(_tables(33), "colder")
    w.aspect_combo.setCurrentText("21:9")
    w.b_crop.setChecked(True)
    w.rb_scale.setChecked(True)
    _type(w.out_w, "640")
    _mark(w, 3, 9)


def _made(w):
    return w._make_entry(*w._export_range())


def _add(w, kind):
    kind(w)
    w.add_to_list()
    return w.clips.entries[-1]


def _same(w, e):
    """The window's selection is this clip: the very same, but for a container's rounded times."""
    made = _made(w)
    near = w._same_time() if w._ms_times() else 1e-4
    return (abs(made.start - e.start) <= near and abs(made.end - e.end) <= near
            and ClipEntry.same_clip(made, e, near) and made.color_desc == e.color_desc)


def _state(w):
    """Everything a load can change."""
    return (w.rotation, w.flip, w.color_desc, w.repair, w.fixed, w.sel_start, w.mark_in, w.mark_out,
            w._export_geometry(), w.b_crop.isChecked(), w.view.aspect, w.aspect_combo.currentText(),
            w.frame_model, w.model_frames, w.custom_fps, w._model_wanted, w._fixed_wanted, w.dec.time)


# ------------------------------------------------------------------ loading
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
@pytest.mark.parametrize("kind", KINDS, ids=lambda k: k.__name__.strip("_"))
def test_a_loaded_clip_is_the_selection(make_window, video, ext, kind):
    w = make_window()
    _open(w, video(ext))
    e = _add(w, kind)
    for before in (_tidy, _scramble, lambda w: _fixed_at(w, 5), lambda w: None):
        before(w)
        w.load_clip(e)
        assert _same(w, e), (_made(w), e)
        assert f"Clip 1's {LOADED}" in w.status.currentMessage()
        # the frame on screen is the clip's first one, as big as the clip's settings make it
        assert w.dec.time == pytest.approx(e.start, abs=0.0015) and w._shown_frame is w.dec.current
        assert w.view.frame_size == w._rotated_frame_size()
        assert w.b_crop.isChecked() == w.view.crop_enabled == (e.crop is not None) == w.rb_scale.isEnabled()
        assert (w.color_label.text() != "") == (e.color_tables is not None) == w.b_match_clear.isEnabled()
        assert (w.repair_label.text() != "") == (e.repair is not None) == w.b_repair_clear.isEnabled()
        # nothing is refitted by what the window does by itself afterwards
        w._show_current()
        APP.processEvents()
        assert _same(w, e)
    # and the same from the stored list, in another session
    w.close()
    w = make_window()
    _open(w, video(ext))
    e = w.clips.entries[0]
    w.load_clip(e)
    assert _same(w, e)
    cliplist._remove(cliplist.store_path(video(ext)))


def test_a_scene_added_in_fixed_length_loads_as_that_clip(window, video):
    from test_frame_model_window import _scenes
    w = window
    _open(w, video("mkv", "30"))
    for model in ("", "wan22_14b"):
        _pick(w, model)
        _type(w.len_frames, "21")
        _scenes(w, 41)
        w.b_fixed.setChecked(True)
        w.add_scenes_to_list()
    assert len(w.clips) == 4
    for e in w.clips.entries:
        w.load_clip(e)
        assert _same(w, e)


def test_a_loaded_clip_shows_its_picture(window, video):
    w = window
    _open(w, video())
    e = _add(w, _turned_all)
    w.seek_to(e.start)
    want = w.view._pix.toImage()
    _tidy(w)
    w.seek_to(e.start)
    assert w.view._pix.toImage() != want
    w.load_clip(e)          # (the playhead is on the clip's first frame already)
    assert w.view._pix.toImage() == want and "+90°" in w.rot_label.text() and "mirrored" in w.rot_label.text()


def test_the_clip_keeps_its_own_copies(window, video):
    w = window
    _open(w, video())
    e = _add(w, _repaired)
    e.color_tables, e.color_desc = _tables(), "warmer"
    w.load_clip(e)
    assert w.color_tables is not e.color_tables and w.repair.settings is not e.repair
    assert w.repair.settings.corrections is not e.repair.corrections
    w.color_tables[:] = 0
    w.repair.settings.corrections.horizon.angle = 9
    assert np.array_equal(e.color_tables, _tables()) and e.repair.corrections.horizon.angle == 4.0


def test_the_aspect_choice_stays_only_when_it_explains_the_crop(window, video):
    w = window
    _open(w, video())
    e = _add(w, _cropped_locked)
    for choice, want in (("9:16", "9:16"), ("16:9", "Free"), ("Free", "Free")):
        w.aspect_combo.setCurrentText(choice)
        w.load_clip(e)
        assert w.aspect_combo.currentText() == want and _same(w, e)
        assert w.view.aspect == (9 / 16 if want == "9:16" else None)
    w.aspect_combo.setCurrentText("Custom…")
    _type(w.aspect_edit, "9:16")
    w.load_clip(e)
    assert w.aspect_combo.currentText() == "Custom…" and w.view.aspect == 9 / 16 and w.aspect_edit.isVisibleTo(w)
    _type(w.aspect_edit, "2:1")
    w.load_clip(e)
    assert w.aspect_combo.currentText() == "Free" and not w.aspect_edit.isVisibleTo(w) and _same(w, e)
    # with "Scale to" the output's shape counts, and the box is locked to it
    w.clips.entries.clear()
    _tidy(w)
    e = _add(w, _scaled)
    w.load_clip(e)
    assert w.aspect_combo.currentText() == "9:16" and w.view.aspect == e.out_size[0] / e.out_size[1]
    assert explains(9 / 16, 606, 1080) and not explains(9 / 16, 610, 1080)


def test_a_clip_without_a_crop_leaves_the_next_box_fresh(window, video):
    w = window
    _open(w, video())
    e = _add(w, _plain)
    _drag(w, 40, 40, 100, 60)
    w.load_clip(e)
    assert not w.b_crop.isChecked() and w.view.crop is None and not w.aspect_combo.isEnabled()
    w.b_crop.setChecked(True)
    assert w.view.crop_rect_int() == (0, 0, 320, 180)


def test_a_plain_clip_keeps_fixed_length_only_when_the_box_gives_it(window, video):
    w = window
    _open(w, video("mkv"))
    e, other = _add(w, _fixed_frames), _add(w, _plain)
    w.sel_to_start()
    own = w._fixed_wanted, w.fixed_unit
    w.b_fixed.setChecked(True)
    w.load_clip(e)
    assert w.fixed and w.end_view.isVisibleTo(w) and _same(w, e)
    w.load_clip(other)
    assert not w.fixed and not w.b_fixed.isChecked() and w.end_dec is None and _same(w, other)
    assert not w.sel_panel.isVisibleTo(w)
    w.load_clip(e)              # Fixed length is off: In and Out do as well
    assert not w.fixed and _same(w, e)
    # a model on: its clips are not plain ones
    _pick(w, "ltx")
    w.b_fixed.setChecked(True)
    before = w._model_wanted
    w.load_clip(e)
    assert not w.fixed and _same(w, e) and w._model_wanted == before and w.frame_model == "ltx"
    assert (w._fixed_wanted, w.fixed_unit) == own


def test_the_model_of_a_loaded_clip(window, video):
    w = window
    _open(w, video())
    e = _add(w, _custom_model)

    def load(fps, frames):
        e.out_fps, e.out_frames, e.end = fps, frames, e.start + appmod.seconds(frames, fps)
        w.load_clip(e)
        assert _same(w, e) and w.fixed and w.b_fixed.isChecked()
        assert defaults.load_frame_model() == (w.frame_model, frames, w.custom_fps)    # remembered
        assert w._model_wanted == (w.frame_model, frames)
        return w.frame_model, w.custom_fps
    assert load("12.5", 20) == ("custom", "12.5")
    assert load("16", 21) == ("wan22_14b", "12.5")        # the first that takes it
    assert load("16", 22) == ("custom", "16")             # no count of Wan's
    assert load("16", 21) == ("custom", "16")             # the one in use can be it
    _pick(w, "ltx")
    assert load("24", 33) == ("ltx", "16")
    assert load("24", 29) == ("wan22_5b", "16")
    assert load("24", 22) == ("h3", "16")
    assert load("24/1", 41) == ("wan22_5b", "16")         # (a rate, not a text)
    assert load("24000/1001", 41) == ("custom", "24000/1001")
    assert w.len_frames.text() == "41 frames @ 23.976" and w.model_rate.text() == "24000/1001"


def test_a_number_still_being_typed_does_not_come_in_over_the_clip(window, video):
    w = window
    _open(w, video())
    e = _add(w, _wan)
    s = _add(w, _scaled_free)
    w.load_clip(e)
    w.len_frames.lineEdit().setText("5")
    w.load_clip(e)
    assert _same(w, e)
    w.load_clip(s)
    w.out_w.lineEdit().setText("90")
    w.load_clip(s)
    assert _same(w, s) and w.out_w.text() == "200"


def test_a_clip_whose_repair_cannot_be_used_changes_nothing(window, video, monkeypatch):
    w = window
    _open(w, video())
    e = _add(w, _repaired)
    _scramble(w)
    before = _state(w)
    monkeypatch.setattr(appmod.RepairState, "build", lambda *a: (_ for _ in ()).throw(ValueError("no such lens")))
    w.load_clip(e)
    assert _state(w) == before and "Clip 1" in w.status.currentMessage()
    assert "nothing was changed" in w.status.currentMessage() and "no such lens" in w.status.currentMessage()
    e.repair, e.repair_data = None, e._repair_dict()       # (as it is without OpenCV)
    w.load_clip(e)
    assert _state(w) == before and NO_REPAIR in w.status.currentMessage()


def test_a_clip_the_window_cannot_hold_says_so(window, video):
    w = window
    _open(w, video())
    e = _add(w, _wan)
    e.start += 0.4 * w.info.frame_duration      # (between two frames: a video with uneven frame times)
    e.end += 0.4 * w.info.frame_duration
    w.load_clip(e)
    assert w._out_frames() == ("16", 33) and "not every one could be set exactly" in w.status.currentMessage()


def test_loading_stops_playback_and_reads_a_clip_that_is_being_exported(window, video):
    w = window
    _open(w, video())
    e = _add(w, _cropped)
    _tidy(w)
    e.status = RUNNING
    w.toggle_play()
    assert w.play_timer.isActive()
    w.load_clip(e)
    assert not w.play_timer.isActive() and _same(w, e) and e.status == RUNNING


# ------------------------------------------------------------------ guards
def test_a_clip_of_another_video_is_left_alone(window, video):
    w = window
    _open(w, video())
    e = _add(w, _cropped)
    w._opening = True           # another file is being probed while the menu is open
    before = _state(w)
    for act in (w.load_clip, w.replace_clip):
        act(e)
    w._opening = False
    assert _state(w) == before and w.clips.entries == [e]
    twin = ClipEntry.from_dict(e.to_dict())         # (the same settings, but not the listed object)
    _scramble(w)
    before = _state(w)
    for act in (w.load_clip, w.replace_clip):
        act(twin)
    assert _state(w) == before and w.clips.entries == [e]
    _open(w, video("mkv"))
    before = _state(w)
    for act in (w.load_clip, w.replace_clip):
        act(e)
    assert _state(w) == before and w.clips.entries == []
    w.close_video()
    for act in (w.load_clip, w.replace_clip):
        act(e)
    assert w.info is None and w.rotation == 0


# ------------------------------------------------------------------ replacing
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
@pytest.mark.parametrize("status", [PENDING, DONE, FAILED])
def test_the_selection_takes_a_clips_place(window, video, tmp_path, ext, status):
    w = window
    _open(w, video(ext))
    first, e, last = _add(w, _plain), _add(w, _wan), _add(w, _cropped)
    out = tmp_path / "saved.mp4"
    out.write_bytes(b"x")
    e.status, e.out_path, e.error = status, str(out) if status == DONE else "", "oops" if status == FAILED else ""
    w.load_clip(e)
    w.flip_h()
    _type(w.len_frames, "29")
    w.replace_clip(e)
    new = w.clips.entries[1]
    assert w.clips.entries == [first, new, last] and new is not e
    assert _same(w, new) and new.hflip and new.out_frames == 29
    assert (new.status, new.out_path, new.error) == (PENDING, "", "")
    assert w.clip_panel.selected() == [new]
    msg = w.status.currentMessage()
    assert msg.startswith("Clip 2 replaced.")
    assert ("exported again" in msg and "is kept" in msg) == (status == DONE)
    assert out.read_bytes() == b"x"
    stored = ClipList.load(w.info.path).entries
    assert len(stored) == 3 and stored[1].same_clip(new)
    assert w.timeline.clips[1] == (new.start, new.end, False)


def test_replacing_takes_in_a_typed_length_and_needs_a_selection(window, video):
    w = window
    _open(w, video())
    e = _add(w, _wan)
    w.len_frames.lineEdit().setText("21")
    w.replace_clip(e)
    assert w.clips.entries[0].out_frames == 21
    e = w.clips.entries[0]
    w.b_fixed.setChecked(False)
    w.clear_marks()
    w.replace_clip(e)
    assert w.clips.entries == [e] and w.status.currentMessage() == appmod.NO_SELECTION
    w.add_to_list()
    assert w.status.currentMessage() == appmod.NO_SELECTION


@pytest.mark.parametrize("status", [QUEUED, RUNNING])
def test_a_clip_being_exported_is_not_replaced(window, video, status):
    w = window
    _open(w, video())
    e = _add(w, _plain)
    w.flip_h()
    e.status = status
    w.replace_clip(e)
    assert w.clips.entries == [e] and e.status == status and not e.hflip
    assert "being exported" in w.status.currentMessage()


@pytest.mark.parametrize("ext", ["mp4", "mkv"])
def test_nothing_changes_when_the_clip_is_there_already(window, video, ext):
    w = window
    _open(w, video(ext))
    e, other = _add(w, _plain), _add(w, _fixed_seconds)
    e.status = DONE
    if ext == "mkv":
        other.start += 0.0006       # (as a cut found before the keyframes were known)
    w.load_clip(e)
    w.replace_clip(e)
    assert w.clips.entries == [e, other] and e.status == DONE
    assert w.status.currentMessage() == "Clip 1 is the current selection already; nothing was changed."
    w.load_clip(other)
    w.replace_clip(e)
    assert w.clips.entries == [e, other] and e.status == DONE
    assert "already, as clip 2; clip 1 was not changed" in w.status.currentMessage()


def test_a_list_that_cannot_be_saved_is_told(window, video, monkeypatch):
    w = window
    _open(w, video())
    e = _add(w, _plain)
    w.flip_h()
    monkeypatch.setattr(cliplist.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    w.replace_clip(e)
    assert w.clips.entries[0].hflip and "disk full" in w.status.currentMessage()


def test_a_replaced_clip_is_exported_as_it_is_now(window, video, on_cpu, monkeypatch):  # noqa: F811
    w = window
    _open(w, video())
    e = _add(w, _wan)
    w.export_list()
    assert _wait(lambda: e.status in (DONE, FAILED) and not w.batch.running) and e.status == DONE, e.error
    saved = e.out_path
    w.load_clip(e)
    _type(w.len_frames, "9")
    w.replace_clip(e)
    new = w.clips.entries[0]
    assert os.path.exists(saved) and w.clip_panel.b_export.isEnabled()
    w.export_list()
    assert _wait(lambda: new.status in (DONE, FAILED) and not w.batch.running) and new.status == DONE, new.error
    assert on_cpu[-1].frames == 9 and new.out_path != saved and os.path.exists(saved)
    os.remove(saved)
    os.remove(new.out_path)


# ------------------------------------------------------------------ go to clip
def test_going_to_a_clip_tells_when_the_box_is_another_length(window, video):
    w = window
    _open(w, video())
    model, plain = _add(w, _wan), _add(w, _plain)
    w.b_fixed.setChecked(True)
    w.status.clearMessage()
    w.goto_clip(model)                      # (the box still is what made it)
    assert w.status.currentMessage() == ""
    w.goto_clip(plain)
    msg = w.status.currentMessage()
    assert msg.startswith("Clip 2 is 1.17 s, but the clip box is 33 frames at 16 fps (2.06 s).")
    assert "Load this clip's settings" in msg and w.fixed
    _pick(w, "")
    _type(w.len_sec, "2")
    w.goto_clip(model)
    assert w.status.currentMessage().startswith(
        "Clip 1 is 33 frames at 16 fps (2.06 s), but the clip box is 2.00 s.")
    w.b_fixed.setChecked(False)
    w.status.clearMessage()
    w.goto_clip(model)
    assert w.status.currentMessage() == "" and (w.mark_in, w.mark_out) == (model.start, model.end)


# ------------------------------------------------------------------ the menu
def _menu(monkeypatch, panel, row, pick=None):
    """Right-click a row; {text: (enabled, tooltip)} of the menu, after choosing `pick`."""
    seen = {}

    class Menu(QMenu):
        def exec(self, *a):
            seen.update({a.text(): (a.isEnabled(), a.toolTip()) for a in self.actions()})
            for a in self.actions():   # (a tooltip only where it says more than the label)
                self.hovered.emit(a)
                assert self.toolTipsVisible() == (a.toolTip() != a.text())
            return next((a for a in self.actions() if a.text() == pick), None)
    monkeypatch.setattr(cliplist, "QMenu", Menu)
    panel._menu(panel.tree.visualItemRect(panel.tree.topLevelItem(row)).center())
    return seen


def test_the_menu_loads_and_replaces_the_clicked_clip(window, video, monkeypatch):
    w = window
    w.show()
    _open(w, video())
    one, two = _add(w, _plain), _add(w, _cropped)
    APP.processEvents()
    p = w.clip_panel
    load, swap = "Load this clip's settings", "Replace with current selection"
    seen = _menu(monkeypatch, p, 0, load)
    assert list(seen)[:3] == ["Go to clip", load, swap]
    assert seen[load][0] and seen[swap][0] and "crop" in seen[load][1] and "kept" in seen[swap][1]
    assert _same(w, one)
    w.flip_h()
    _menu(monkeypatch, p, 0, swap)
    assert w.clips.entries[0].hflip and w.clips.entries[1] is two
    for status, ok in ((QUEUED, False), (RUNNING, False), (DONE, True), (FAILED, True), (PENDING, True)):
        two.status = status
        seen = _menu(monkeypatch, p, 1)
        assert seen[load][0] and seen[swap][0] == ok
    p.tree.selectAll()
    seen = _menu(monkeypatch, p, 1)
    assert not seen[load][0] and not seen[swap][0] and seen["Go to clip"][0]


@pytest.mark.parametrize("ext", ["mp4", "mkv"])
def test_adding_a_loaded_clip_again_adds_nothing(window, video, ext):
    """Its times can be stored up to a millisecond away from the ones the window makes (a scene's own time)."""
    w = window
    _open(w, video(ext))
    e = _add(w, _fixed_frames)
    if w._ms_times():
        e.start, e.end = e.start + 0.0008, e.end + 0.0008
    w.load_clip(e)
    w.add_to_list()
    assert w.clips.entries == [e] and "in the list already" in w.status.currentMessage()
