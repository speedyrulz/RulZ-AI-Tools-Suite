"""Settings > Keep crop and length for the next video: the crop box, "Scale to" size and Fixed length of the video
that is left are given to the one that opens next.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import subprocess

import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)
from test_edit_listed_clip import _drag, _repair, video  # noqa: F401
from test_frame_model_window import _open, _pick, _type, _wait, boxes, make_window, own_settings, window  # noqa: F401

from PySide6.QtCore import QRectF  # noqa: E402
from PySide6.QtWidgets import QMenu  # noqa: E402

from simplecut import app as appmod, defaults  # noqa: E402
from simplecut.cropview import MIN_SIZE, carry_box, even  # noqa: E402
from simplecut.probe import have_ffmpeg  # noqa: E402

HD, UHD, SD43, TALL = (1920, 1080), (3840, 2160), (640, 480), (1080, 1920)
needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not on PATH")


def _box(r):
    return r.x(), r.y(), r.width(), r.height()


# ------------------------------------------------------------------ the geometry
def test_the_same_frame_keeps_the_very_same_box():
    for aspect in (None, 9 / 16):
        r = QRectF(100.3, 7.1, 333.3, 592.5)
        assert _box(carry_box(r, HD, HD, aspect)) == _box(r)
    tiny = QRectF(3, 4, 5, 6)
    assert _box(carry_box(tiny, HD, HD, None)) == _box(tiny)


def test_a_larger_frame_of_the_same_shape_scales_the_box():
    assert _box(carry_box(QRectF(200, 100, 300, 200), HD, UHD, None)) == (400, 200, 600, 400)
    assert _box(carry_box(QRectF(400, 200, 600, 400), UHD, HD, None)) == (200, 100, 300, 200)
    r = carry_box(QRectF(656.25, 0, 607.5, 1080), HD, UHD, 9 / 16)
    assert _box(r) == (1312.5, 0, 1215, 2160)


@pytest.mark.parametrize("aspect", [None, 16 / 9, 9 / 16, 1.0, 2.39])
@pytest.mark.parametrize("new", [UHD, SD43, TALL, (1919, 1079), (320, 180), (400, 400)])
def test_the_shape_the_share_and_the_place_are_kept(aspect, new):
    W, H = new
    for w, cx, cy in ((900, 700, 500), (400, 210, 880), (300, 1700, 200), (250, 960, 540)):
        a = aspect or 1.37
        old = QRectF(cx - w / 2, cy - w / a / 2, w, w / a)
        if not QRectF(0, 0, *HD).contains(old):
            continue
        r = carry_box(old, HD, new, aspect)
        most = {f: min(f[0], f[1] * a) for f in (HD, new)}
        share = w / most[HD]
        if share * min(most[new], most[new] / a) < MIN_SIZE:
            assert r is None
            continue
        assert r.width() / r.height() == pytest.approx(a, rel=1e-6)
        assert r.width() == pytest.approx(share * most[new], rel=1e-6)
        assert r.x() >= 0 and r.y() >= 0 and r.right() <= W + 1e-6 and r.bottom() <= H + 1e-6
        for c, size, got, half in ((cx / HD[0], W, r.center().x(), r.width() / 2),
                                   (cy / HD[1], H, r.center().y(), r.height() / 2)):
            assert got == pytest.approx(min(max(c * size, half), size - half), abs=1e-5)


def test_a_box_that_filled_the_frame_fills_the_next_one():
    for new in (UHD, SD43, TALL, (1919, 1079)):
        assert _box(carry_box(QRectF(0, 0, 1920, 1080), HD, new, None)) == (0, 0, *new)
        # locked: the largest of its shape, to the last pixel, also from a box cut down to even pixels
        for box in (QRectF(656.25, 0, 607.5, 1080), QRectF(656, 0, 606, 1080)):
            r = carry_box(box, HD, new, 9 / 16)
            assert r.width() == new[0] or r.height() == new[1]
    assert _box(carry_box(QRectF(0, 0, 1918, 1078), (1919, 1079), HD, None)) == (0, 0, 1920, 1080)
    # full height, free, at the right edge
    r = carry_box(QRectF(1220, 0, 700, 1080), HD, UHD, None)
    assert _box(r) == (2440, 0, 1400, 2160)


def test_no_pixel_is_lost_to_a_rounding_error():
    for w in range(20, 1920, 26):
        for h in range(20, 1080, 34):
            r = carry_box(QRectF(0, 0, w, h), HD, UHD, None)
            assert (even(r.width()), even(r.height())) == (2 * w, 2 * h)


def test_a_box_too_small_for_the_frame_is_none():
    assert carry_box(QRectF(5, 5, 16, 16), HD, (320, 180), None) is None
    assert carry_box(QRectF(5, 5, 20, 200), HD, (640, 360), None) is None


# ------------------------------------------------------------------ the switch
def test_the_switch_is_off_at_first_and_remembered(make_window):
    w = make_window()
    assert not w.a_keep.isChecked() and not defaults.load_keep_setup()
    menu = next(m for m in w.menuBar().findChildren(QMenu) if m.title() == "&Settings")
    assert w.a_keep in menu.actions() and w.a_keep.text() == "&Keep crop and length for the next video"
    letters = [t[t.index("&") + 1].lower() for t in (a.text() for a in menu.actions()) if "&" in t]
    assert len(letters) == len(set(letters))
    for word in ("crop box", "Scale to", "Fixed length", "Rotation, flip, colour match and distortion repair are not"):
        assert word in w.a_keep.toolTip()
    for a in menu.actions():   # (the other entries would only repeat their label)
        menu.hovered.emit(a)
        assert menu.toolTipsVisible() == (a is w.a_keep or a is w.a_light)
    w.a_keep.trigger()
    assert defaults.load_keep_setup() and make_window().a_keep.isChecked()
    w.a_keep.trigger()
    assert not defaults.load_keep_setup() and not make_window().a_keep.isChecked()


@pytest.mark.parametrize("value", ["", "abc", "1,2", "@Invalid()", "yes", "17", "@ByteArray(\\x1\\x2)"])
def test_a_damaged_switch_reads_as_off(tmp_path, value):
    (tmp_path / "settings.ini").write_text(f"[General]\nkeep_setup={value}\n")
    assert defaults.load_keep_setup() is False


# ------------------------------------------------------------------ carrying it
def _leave(w, path, how):
    if how == "close":
        w.close_video()
        assert w.info is None and not w.b_crop.isChecked() and not w.fixed
    _open(w, path)


def _reset(w):
    """What a video opens with today."""
    return (not w.b_crop.isChecked() and w.view.crop is None and not w.view.crop_enabled and not w.fixed
            and not w.b_fixed.isChecked() and not w.end_view.isVisibleTo(w) and w.end_dec is None)


@needs_ffmpeg
@pytest.mark.parametrize("how", ["open", "close"])
def test_the_same_size_gets_the_same_setup(window, video, how):  # noqa: F811
    w = window
    w.a_keep.setChecked(True)
    _open(w, video("mp4"))
    w.aspect_combo.setCurrentText("9:16")
    _drag(w, 100.4, 20.3, 63.7, 113.2)
    w.rb_scale.setChecked(True)
    _type(w.out_h, "1920")
    _type(w.len_sec, "1.5")
    w.b_fixed.setChecked(True)
    w.seek_to(1.0)
    want = w.view.crop_rect_int(), w._export_geometry(), QRectF(w.view.crop), w.view.aspect
    assert want[1][1] == (1080, 1920)
    _leave(w, video("mkv"), how)
    assert (w.view.crop_rect_int(), w._export_geometry(), w.view.crop, w.view.aspect) == want
    assert w.b_crop.isChecked() and w.rb_scale.isEnabled() and w.out_w.isEnabled() and w.b_crop_reset.isEnabled()
    assert w.aspect_combo.currentText() == "9:16" and w.fixed_seconds == 1.5
    # Fixed length, at the start of the new video, whose last frame the end view shows
    assert w.fixed and w.b_fixed.isChecked() and w.sel_panel.isVisibleTo(w)
    assert w.sel_start == w.info.start_time and w.end_view.isVisibleTo(w)
    assert w.end_dec is not None and w.end_dec.container.name == w.info.path
    assert _wait(lambda: w._end_key is not None) and w.end_view.crop == w.view.crop
    assert "Note" not in w.status.currentMessage() and "keyframes" in w.status.currentMessage()


@needs_ffmpeg
@pytest.mark.parametrize("size", ["640x360", "160x120", "180x320", "162x90"])
@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("choice", ["Free", "9:16", "1:1"])
def test_another_size_gets_the_same_shape(window, video, size, scale, choice):  # noqa: F811
    w = window
    w.a_keep.setChecked(True)
    _open(w, video())
    w.aspect_combo.setCurrentText(choice)
    _drag(w, 200, 10, 80, 160 if choice != "1:1" else 80)
    if scale:
        w.rb_scale.setChecked(True)
        _type(w.out_h, "512")
    shape, out = w.view.aspect or 80 / 160, w._export_geometry()[1]
    _open(w, video("mp4", "30000/1001", size))
    W, H = map(int, size.split("x"))
    assert w.view.frame_size == (W, H)
    (x, y, bw, bh), got = w._export_geometry()
    assert got == out and w.aspect_combo.currentText() == choice and w.rb_scale.isChecked() == scale
    assert bw / (bh + 2) < shape < (bw + 2) / bh               # (not stretched: the shape, on even pixels)
    if scale:
        assert w.view.aspect == out[0] / out[1]
    assert 0 <= x and 0 <= y and x + bw <= W and y + bh <= H
    if bw >= MIN_SIZE:                                          # (else it is the default box, in the middle)
        assert x + bw / 2 > W / 2                              # (it was in the right half)
    assert not w.fixed


@needs_ffmpeg
def test_a_box_too_small_for_the_next_video_is_the_default_one(window, video):  # noqa: F811
    w = window
    w.a_keep.setChecked(True)
    for choice, want in (("Free", (0, 0, 160, 120)), ("1:1", (20, 0, 120, 120))):
        _open(w, video())
        w.aspect_combo.setCurrentText(choice)
        _drag(w, 50, 50, 20, 20)
        w.rb_native.setChecked(True)
        _open(w, video("mp4", "30000/1001", "160x120"))
        assert w.b_crop.isChecked() and w.view.crop_rect_int() == want


@needs_ffmpeg
@pytest.mark.parametrize("how", ["open", "close"])
def test_with_the_switch_off_a_video_opens_as_ever(window, video, how):  # noqa: F811
    w = window
    _open(w, video())
    _drag(w, 40, 20, 100, 90)
    w.b_fixed.setChecked(True)
    before = w._fixed_wanted
    w.len_sec.lineEdit().setText("3.21")        # (typed, not confirmed: dropped)
    _leave(w, video("mkv"), how)
    assert _reset(w) and w._fixed_wanted == before and "Note" not in w.status.currentMessage()


@needs_ffmpeg
def test_the_switch_counts_when_the_next_video_opens(window, video):  # noqa: F811
    w = window
    _open(w, video())
    _drag(w, 40, 20, 100, 90)
    w.b_fixed.setChecked(True)
    w.close_video()
    w.a_keep.setChecked(True)
    _open(w, video())
    assert w.view.crop_rect_int() == (40, 20, 100, 90) and w.fixed
    w.close_video()
    w.a_keep.setChecked(False)
    _open(w, video())
    assert _reset(w)
    w.close_video()
    w.a_keep.setChecked(True)
    _open(w, video())                           # (what was dropped does not come back)
    assert _reset(w)


@needs_ffmpeg
def test_nothing_is_kept_for_another_window(make_window, video):  # noqa: F811
    w = make_window()
    w.a_keep.setChecked(True)
    _open(w, video())
    _drag(w, 40, 20, 100, 90)
    w.b_fixed.setChecked(True)
    w.close()
    w = make_window()
    assert w.a_keep.isChecked()
    _open(w, video())
    assert _reset(w)


@needs_ffmpeg
def test_a_typed_number_counts(window, video):  # noqa: F811
    w = window
    w.a_keep.setChecked(True)
    _open(w, video())
    _drag(w, 40, 20, 100, 50)
    w.rb_scale.setChecked(True)
    w.b_fixed.setChecked(True)
    for how in ("open", "close"):
        n = "300" if how == "open" else "400"
        w.out_w.lineEdit().setText(n)
        w.len_frames.lineEdit().setText(n[:2])
        _leave(w, video(), how)
        assert w.out_w.value() == int(n) and w.fixed_frames == int(n[:2]) and w.fixed_unit == "frames"


@needs_ffmpeg
def test_turned_or_repaired_crops_are_not_carried(window, video):  # noqa: F811
    w = window
    w.a_keep.setChecked(True)

    def turn(*what):
        _drag(w, 20, 20, 60, 60)
        for do in what:
            do()
        w.b_fixed.setChecked(True)

    def left(note):
        assert not w.b_crop.isChecked() and w.view.crop is None and w.fixed      # (the length is carried)
        assert (w.rotation, w.flip, w.repair, w.color_tables) == (0, False, None, None)
        # still told once the keyframes are read (the second status line)
        msg = w.status.currentMessage()
        assert "keyframes" in msg and "finding" not in msg
        assert f"Note: the crop was not carried over (the last video's picture was {note})." in msg
    _open(w, video())
    turn(w.rotate)
    _open(w, video())
    left("rotated")
    turn(w.rotate, w.flip_h)
    w.close_video()
    _open(w, video())
    left("rotated and flipped")
    turn(lambda: w._set_repair(_repair()))
    _open(w, video())
    left("repaired")
    # with no crop there is nothing to tell, and the note is that one video's
    w.rotate()
    _open(w, video())
    assert "Note" not in w.status.currentMessage()


@needs_ffmpeg
def test_a_failed_open_leaves_the_video_and_its_setup(window, video, tmp_path, boxes):  # noqa: F811
    w = window
    w.a_keep.setChecked(True)
    _open(w, video())
    _drag(w, 40, 20, 100, 90)
    w.b_fixed.setChecked(True)
    w.seek_to(0.5)
    before = w.view.crop_rect_int(), w.fixed, w.sel_start, w.dec.time, w.info.path
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")
    raw = tmp_path / "raw.h264"                 # (this one is probed, but can't be decoded from a place)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video(), "-c", "copy", "-bsf:v", "h264_mp4toannexb",
                    str(raw)], check=True)
    for bad in (junk, raw):
        boxes.clear()
        w.open_file(str(bad))
        assert _wait(lambda: not w._opening) and boxes and boxes[-1][0] == "critical"
        assert (w.view.crop_rect_int(), w.fixed, w.sel_start, w.dec.time, w.info.path) == before
        assert w.b_crop.isChecked() and w.b_crop.isEnabled() and w._kept is None
    # nor is a closed video's setup lost
    w.close_video()
    w.open_file(str(junk))
    assert _wait(lambda: not w._opening)
    _open(w, video())
    assert w.view.crop_rect_int() == before[0] and w.fixed


@needs_ffmpeg
def test_a_video_too_short_for_the_carried_length(window, video):  # noqa: F811
    w = window
    w.a_keep.setChecked(True)
    _open(w, video())
    _pick(w, "wan22_14b")
    _type(w.len_frames, "49")                   # 3.06 s
    w.b_fixed.setChecked(True)
    _open(w, video("mp4", "30", "320x180", 1))
    assert w.fixed and w.model_frames == 13 and w._model_wanted == ("wan22_14b", 49)
    assert "Note: this video is too short for 49 frames at 16 fps, so the clip length is 13." in (
        w.status.currentMessage())
    _open(w, video())
    assert w.fixed and w.model_frames == 49 and "Note" not in w.status.currentMessage()
    _pick(w, "")
    _type(w.len_sec, "3")
    _open(w, video("mp4", "30", "320x180", 1))
    assert w.fixed and w.fixed_seconds == 1.0 and w._export_range() == (0.0, 1.0)
    w.close_video()
    _open(w, video())
    assert w.fixed and w.fixed_seconds == 3.0


@needs_ffmpeg
def test_fixed_length_is_turned_on_once(window, video, monkeypatch):  # noqa: F811
    w = window
    w.a_keep.setChecked(True)
    _open(w, video())
    w.b_fixed.setChecked(True)
    calls, opened = [], []
    w.b_fixed.toggled.connect(calls.append)
    decoder = appmod.Decoder
    monkeypatch.setattr(appmod, "Decoder", lambda p, *a: (opened.append(p), decoder(p, *a))[1])
    _open(w, video("mkv"))
    assert calls == [False, True] and opened == [video("mkv")] * 2       # (the main view's and the end view's)
    assert not w.play_timer.isActive() and w.dec.time == pytest.approx(w.info.start_time)


@needs_ffmpeg
def test_a_loaded_clips_crop_is_carried_too(window, video):  # noqa: F811
    w = window
    w.a_keep.setChecked(True)
    _open(w, video())
    _drag(w, 40, 20, 100, 90)
    w.b_fixed.setChecked(True)
    w.add_to_list()
    e = w.clips.entries[0]
    w.b_crop.setChecked(False)
    w.load_clip(e)
    _open(w, video("mp4", "30000/1001", "640x360"))
    assert w.view.crop_rect_int() == (80, 40, 200, 180) and w.fixed


@needs_ffmpeg
def test_an_odd_size_stays_as_it_was_typed(window, video):  # noqa: F811
    w = window
    w.a_keep.setChecked(True)
    _open(w, video())
    _drag(w, 40, 20, 160, 90)
    w.rb_scale.setChecked(True)
    _type(w.out_w, "301")
    typed = w.out_w.value(), w.out_h.value()
    _open(w, video("mkv"))
    assert (w.out_w.value(), w.out_h.value()) == typed and typed[0] == 301
    assert w._export_geometry()[1] == (300, even(typed[1]))
