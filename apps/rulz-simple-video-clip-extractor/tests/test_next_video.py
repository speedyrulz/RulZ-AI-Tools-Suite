"""File > Next video and Previous video in the main window: the keys, the place in the title, quick presses, files
that can't be opened, dropped files, and joined recordings on the way. (The list itself: test_playlist.py.)

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import os
import shutil

import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)
from test_edit_listed_clip import _drag, video  # noqa: F401
from test_frame_model_window import _open, _wait, boxes, make_window, own_settings, window  # noqa: F401
from test_joined_files import sample  # noqa: F401

from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QAction, QDropEvent, QKeySequence  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QMenu  # noqa: E402

from simplecut import app as appmod, theme  # noqa: E402
from simplecut.probe import have_ffmpeg  # noqa: E402

pytestmark = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not on PATH")
LAST, FIRST = "This is the last video in the folder.", "This is the first video in the folder."


@pytest.fixture
def folder(tmp_path, video):  # noqa: F811
    """folder(*names): puts a short video under each name (rubbish under one with "bad" in it)."""
    d = tmp_path / "videos"
    d.mkdir()

    def make(*names):
        for n in names:
            if "bad" in n:
                (d / n).write_bytes(b"not a video")
            else:
                shutil.copy(video("mp4", "30", "320x180", 1), d / n)
        return [str(d / n) for n in names]
    make.dir = d
    return make


def _name(w):
    return os.path.basename(w.info.path)


def _settled(w):
    return (not w._opening and w._step is None and (w.info is None or bool(w.info.keyframes))
            and not any(t.isRunning() for t in w._probe_threads))


def _go(w, *steps):
    """Press the keys one right after the other, then wait for what comes of it."""
    for direction in steps:
        (w.next_video if direction > 0 else w.prev_video)()
    assert _wait(lambda: _settled(w))


def _drop(w, *paths):
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
    w.dropEvent(QDropEvent(QPointF(5, 5), Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier))


def _title(name, place=""):
    return f"{name}{'  (' + place + ')' if place else ''} — {theme.APP_NAME}"


# ------------------------------------------------------------------ the menu and the keys
def test_the_menu_entries(window):  # noqa: F811
    menu = next(m for m in window.menuBar().findChildren(QMenu) if m.title() == "&File")
    acts = menu.actions()
    assert [a.text() for a in acts[:3]] == ["&Open…", "&Next video", "Pre&vious video"]
    assert [a.shortcut() for a in acts[1:3]] == [QKeySequence("Ctrl+PgDown"), QKeySequence("Ctrl+PgUp")]
    letters = [t[t.index("&") + 1].lower() for t in (a.text() for a in acts) if "&" in t]
    assert len(letters) == len(set(letters))
    for a in acts[1:3]:
        menu.hovered.emit(a)
        assert menu.toolTipsVisible() and "dropped together" in a.toolTip()
    menu.hovered.emit(acts[0])
    assert not menu.toolTipsVisible()
    # no key does two things
    keys = [s.toString() for a in window.findChildren(QAction) for s in a.shortcuts()]
    keys += [s.key().toString() for s in window.findChildren(appmod.QShortcut)]
    assert len(keys) == len(set(keys))


def test_the_keys_work_from_a_number_box_too(window, folder):  # noqa: F811
    w = window
    a, _, _ = folder("a.mp4", "b.mp4", "c.mp4")
    w.show()
    w.activateWindow()
    _open(w, a)
    w._len_frames_edited(15)
    if not _wait(lambda: APP.activeWindow() is w, 5):
        pytest.skip("no active window here")
    for box in (w.view, w.len_sec, w.len_frames, w.model_combo, w.view):
        box.setFocus()
        before = w.len_sec.value(), w.len_frames.value()
        for key, name in ((Qt.Key_PageDown, "b.mp4"), (Qt.Key_PageDown, "c.mp4"), (Qt.Key_PageUp, "b.mp4"),
                          (Qt.Key_PageUp, "a.mp4")):
            box.setFocus()
            QTest.keyClick(box, key, Qt.ControlModifier)
            assert _wait(lambda: _settled(w) and _name(w) == name)
        assert (w.len_sec.value(), w.len_frames.value()) == before
    # Page Up without Ctrl is still the number box's own
    w.len_frames.setFocus()
    QTest.keyClick(w.len_frames, Qt.Key_PageUp)
    assert w.len_frames.value() == before[1] + 10 and _name(w) == "a.mp4"


def test_with_nothing_opened_yet(window):  # noqa: F811
    for step in (window.next_video, window.prev_video):
        window.status.clearMessage()
        step()
        assert window.status.currentMessage() == "Open a video first." and not window._opening


# ------------------------------------------------------------------ stepping
def test_through_the_folder_and_no_further(window, folder, monkeypatch):  # noqa: F811
    w = window
    paths = folder("v10.mp4", "v2.mp4", "v1.mp4", "v10_clip_full.mp4", "v1.partial.mp4")
    _open(w, paths[1])
    assert w.windowTitle() == _title("v2.mp4", "2 of 3")
    _go(w, 1)
    assert _name(w) == "v10.mp4" and w.windowTitle() == _title("v10.mp4", "3 of 3")
    w.toggle_play()
    token, stops = w._video_token, []
    monkeypatch.setattr(w, "stop", lambda: stops.append(1))
    w.next_video()
    monkeypatch.undo()
    assert w.status.currentMessage() == LAST and not stops            # (the video plays on)
    assert w._video_token == token and not w._opening and w.b_play.isEnabled()
    _go(w, -1, -1)
    assert _name(w) == "v1.mp4" and w.windowTitle() == _title("v1.mp4", "1 of 3")
    w.prev_video()
    assert w.status.currentMessage() == FIRST and _name(w) == "v1.mp4"
    # files that come and go count at once
    folder("v3.mp4")
    os.remove(paths[1])
    _go(w, 1)
    assert w.windowTitle() == _title("v3.mp4", "2 of 3")


def test_a_video_alone_has_no_counter(window, folder):  # noqa: F811
    _open(window, folder("a.mp4", "a_clip_full.mp4")[0])
    assert window.windowTitle() == _title("a.mp4")
    window.next_video()
    assert window.status.currentMessage() == LAST
    window.close_video()
    assert window.windowTitle() == theme.APP_NAME


def test_quick_presses_each_count(window, folder):  # noqa: F811
    w = window
    paths = folder(*[f"v{i}.mp4" for i in range(8)])
    _open(w, paths[0])
    opened = []
    take = w._take_place
    w._take_place = lambda: (take(), opened.append(_name(w)))
    _go(w, 1, 1, 1)
    assert opened == ["v3.mp4"]
    _go(w, 1, 1, -1, 1, 1)
    assert opened == ["v3.mp4", "v6.mp4"]
    w.next_video()
    w.next_video()                                # (one too many: the first of the two still opens)
    assert w.status.currentMessage() == LAST
    assert _wait(lambda: _settled(w)) and _name(w) == "v7.mp4"


def test_there_and_back_before_it_opened_leaves_the_video_alone(window, folder):  # noqa: F811
    w = window
    paths = folder("a.mp4", "b.mp4", "bad.mp4", "c.mp4")
    _open(w, paths[0])
    w.seek_to(0.5)
    w.set_in()
    dec, title, token = w.dec, w.windowTitle(), w._video_token
    _go(w, 1, -1)
    assert w.dec is dec and w._video_token == token and w.mark_in == pytest.approx(0.5)
    assert w.b_play.isEnabled() and w.windowTitle() == title
    assert "keyframes" in w.status.currentMessage() and "Probing" not in w.status.currentMessage()
    _go(w, 1)
    assert _name(w) == "b.mp4"


def test_the_keyframe_scan_goes_on_until_another_video_is_open(window, folder, monkeypatch):  # noqa: F811
    """(as with Open: a step that fails must not leave the open video without its keyframes)"""
    import threading
    gate, scan = threading.Event(), appmod.scan_keyframes

    def slow(path, *args):
        gate.wait(20)
        return scan(path, *args)
    monkeypatch.setattr(appmod, "scan_keyframes", slow)
    w = window
    a, _ = folder("a.mp4", "bad.mp4")
    w.open_file(a)
    assert _wait(lambda: w.info is not None)
    w.next_video()
    assert _wait(lambda: w._step is None)
    assert not w.info.keyframes
    gate.set()
    assert _wait(lambda: bool(w.info.keyframes)) and _name(w) == "a.mp4"


def test_after_closing_it_goes_on_from_the_closed_video(window, folder):  # noqa: F811
    w = window
    paths = folder("a.mp4", "b.mp4", "c.mp4")
    for direction, name in ((1, "c.mp4"), (-1, "a.mp4")):
        _open(w, paths[1])
        w.close_video()
        _go(w, direction)
        assert _name(w) == name
    w.close_video()
    w.prev_video()
    assert w.status.currentMessage() == FIRST and w.info is None


def test_a_deleted_or_renamed_video_is_stepped_on_from_where_it_was(window, folder):  # noqa: F811
    w = window
    paths = folder("a.mp4", "b.mp4", "c.mp4")
    for direction, name in ((1, "c.mp4"), (-1, "a.mp4")):
        folder("b.mp4")
        _open(w, paths[1])
        w.close_video()
        os.replace(paths[1], folder.dir / "z.mp4")
        _go(w, direction)
        assert _name(w) == name


def test_the_crop_and_the_length_go_along(window, folder):  # noqa: F811
    w = window
    w.a_keep.setChecked(True)
    _open(w, folder("a.mp4", "bad.mp4", "c.mp4")[0])
    _drag(w, 40, 20, 100, 90)
    w._len_frames_edited(12)
    w.b_fixed.setChecked(True)
    _go(w, 1)
    assert _name(w) == "c.mp4" and w.view.crop_rect_int() == (40, 20, 100, 90)
    assert w.fixed and w.fixed_frames == 12


# ------------------------------------------------------------------ files that can't be opened
def test_a_file_that_cannot_be_opened_is_passed_over(window, folder, boxes):  # noqa: F811
    w = window
    paths = folder("a.mp4", "bad1.mp4", "bad2.mp4", "c.mp4", "d.mp4")
    _open(w, paths[0])
    _go(w, 1)
    assert _name(w) == "c.mp4" and not boxes
    msg = w.status.currentMessage()                # (the second status line: the keyframes are known)
    assert "keyframes" in msg and "finding" not in msg
    assert "Note: bad1.mp4, bad2.mp4 could not be opened." in msg
    _go(w, -1)
    assert _name(w) == "a.mp4" and "bad2.mp4, bad1.mp4 could not be opened" in w.status.currentMessage()
    _go(w, 1)
    _go(w, 1)
    assert _name(w) == "d.mp4" and "Note" not in w.status.currentMessage()
    folder("bad3.mp4", "bad4.mp4")
    _go(w, -1, -1)
    assert _name(w) == "a.mp4" and "Note: 4 files could not be opened." in w.status.currentMessage()


def test_when_nothing_more_opens_the_video_stays(window, folder, boxes):  # noqa: F811
    w = window
    paths = folder("bad0.mp4", "k.mp4", "z_bad.mp4", "zz_bad.mp4")
    _open(w, paths[1])
    w.b_fixed.setChecked(True)
    state = w.dec, w._video_token, w.windowTitle(), w._place
    _go(w, 1)
    assert w.status.currentMessage() == ("z_bad.mp4, zz_bad.mp4 could not be opened, and there is no other video "
                                         "after them.")
    assert (w.dec, w._video_token, w.windowTitle(), w._place) == state and w.fixed and w.b_play.isEnabled()
    _go(w, -1)
    assert w.status.currentMessage() == "bad0.mp4 could not be opened, and there is no other video before it."
    assert (w.dec, w._video_token, w.windowTitle(), w._place) == state and not boxes
    w.close_video()
    _go(w, 1)
    assert w.info is None and not w.b_play.isEnabled() and "after them" in w.status.currentMessage()


def test_a_stream_that_cannot_be_sought_is_passed_over(window, folder, boxes, monkeypatch):  # noqa: F811
    """(probed fine, but the decoder refuses it)"""
    w, decoder = window, appmod.Decoder

    def refuse(path, *args):
        if os.path.basename(path) == "b.mp4":
            raise ValueError("no")
        return decoder(path, *args)
    monkeypatch.setattr(appmod, "Decoder", refuse)
    _open(w, folder("a.mp4", "b.mp4", "c.mp4")[0])
    _go(w, 1)
    assert _name(w) == "c.mp4" and "Note: b.mp4 could not be opened." in w.status.currentMessage() and not boxes


def test_an_open_that_fails_is_told_and_leaves_the_list(window, folder, tmp_path, boxes):  # noqa: F811
    w = window
    paths = folder("a.mp4", "b.mp4")
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")
    _open(w, paths[0])
    videos, title = w._videos, w.windowTitle()
    w.open_file(str(junk))
    assert _wait(lambda: _settled(w)) and [b[0] for b in boxes] == ["critical"]
    assert w._videos is videos and w.windowTitle() == title
    _go(w, 1)
    assert _name(w) == "b.mp4" and len(boxes) == 1


# ------------------------------------------------------------------ dropped files
def test_dropped_files_are_a_list_of_their_own(window, folder, tmp_path):  # noqa: F811
    w = window
    paths = folder("v1.mp4", "v2.mp4", "v3.mp4", "v10.mp4", "v2_clip_full.mp4")
    far = tmp_path / "x.mp4"
    shutil.copy(paths[0], far)
    _drop(w, paths[3], paths[4], paths[1], folder.dir / "missing.srt")
    assert _wait(lambda: w.info is not None and _settled(w))
    assert w.windowTitle() == _title("v2.mp4", "1 of 3")
    _go(w, 1)
    assert _name(w) == "v2_clip_full.mp4"
    _go(w, 1)
    assert w.windowTitle() == _title("v10.mp4", "3 of 3")
    w.next_video()
    assert w.status.currentMessage() == "This is the last video of the dropped files."
    _go(w, -1, -1)
    w.prev_video()
    assert w.status.currentMessage() == "This is the first video of the dropped files."
    # one file: its folder again
    _drop(w, far)
    assert _wait(lambda: _settled(w) and _name(w) == "x.mp4") and w.windowTitle() == _title("x.mp4")
    _drop(w, paths[0])
    assert _wait(lambda: _settled(w) and _name(w) == "v1.mp4") and w.windowTitle() == _title("v1.mp4", "1 of 4")


def test_a_dropped_folder(window, folder, tmp_path):  # noqa: F811
    w = window
    folder("a.mp4", "b.mp4")
    _drop(w, folder.dir)
    assert _wait(lambda: w.info is not None and _settled(w)) and w.windowTitle() == _title("a.mp4", "1 of 2")
    empty = tmp_path / "empty"
    empty.mkdir()
    token = w._probe_token
    _drop(w, empty)
    assert w.status.currentMessage() == "There is no video in the dropped folder." and w._probe_token == token
    data = QMimeData()
    data.setUrls([QUrl("https://example.com/v.mp4")])
    w.dropEvent(QDropEvent(QPointF(5, 5), Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier))
    assert w._probe_token == token


# ------------------------------------------------------------------ joined recordings
@pytest.fixture
def joined(folder, sample):  # noqa: F811
    folder("a.mp4", "c.mp4")
    path = str(folder.dir / "b.ts")
    shutil.copy(sample("back.ts").path, path)
    return path


def _button(box, text):
    return next(b for b in box.buttons() if b.text() == text)


def _quiet(w):
    """Nothing is read or asked any more."""
    w._join_ask.setInterval(10)
    assert _wait(lambda: _settled(w) and not any(t.isRunning() for t in w._join_threads))
    QTest.qWait(150)
    return w._join_box is None


def test_a_step_brings_a_note_instead_of_the_question(window, folder, joined):  # noqa: F811
    w = window
    w._join_ask.setInterval(10)
    note = "it looks like joined recordings, see File ▸ Make a fixed copy…"
    _open(w, str(folder.dir / "a.mp4"))
    _go(w, 1)
    assert _name(w) == "b.ts" and _quiet(w) and w._join_plan is None       # (nor was the file read for it)
    assert note in w.status.currentMessage() and w.a_fixed.isEnabled()
    _go(w, 1)
    assert "joined" not in w.status.currentMessage()
    # the menu command asks as ever, and "Keep original" ends the note
    _go(w, -1)
    w.make_fixed_copy()
    assert _wait(lambda: w._join_box is not None)
    _button(w._join_box, "Keep original").click()
    _go(w, 1)
    _go(w, -1)
    assert _name(w) == "b.ts" and "joined" not in w.status.currentMessage()
    # opened, not stepped to: the question
    w._join_declined.clear()
    _open(w, joined)
    assert _wait(lambda: w._join_box is not None) and "joined" not in w.status.currentMessage()


@pytest.mark.parametrize("dropped", [False, True])
def test_the_fixed_copy_takes_the_place(window, folder, joined, dropped):  # noqa: F811
    w = window
    w._join_ask.setInterval(10)
    if dropped:
        _drop(w, joined, folder.dir / "a.mp4", folder.dir / "c.mp4")
        assert _wait(lambda: w.info is not None and _settled(w))
        _go(w, 1)
        w.make_fixed_copy()
    else:
        _open(w, joined)
    assert w.windowTitle() == _title("b.ts", "2 of 3")
    assert _wait(lambda: w._join_box is not None)
    videos = w._videos
    _button(w._join_box, "Make fixed copy").click()
    assert _wait(lambda: _name(w) == "b (fixed).mkv" and _settled(w), 60)
    assert w._videos is videos and w.windowTitle() == _title("b (fixed).mkv", "2 of 3")
    _go(w, 1)
    assert _name(w) == "c.mp4"
    _go(w, -1)
    assert w.windowTitle() == _title("b (fixed).mkv", "2 of 3")
    _go(w, -1)
    assert _name(w) == "a.mp4"
    # the original, opened by itself, holds the place, and "Open fixed copy" goes back to the copy
    if not dropped:
        _open(w, joined)
        assert w.windowTitle() == _title("b.ts", "2 of 3")
        assert _wait(lambda: w._join_box is not None)
        _button(w._join_box, "Open fixed copy").click()
        assert _wait(lambda: _name(w) == "b (fixed).mkv" and _settled(w))
        assert w.windowTitle() == _title("b (fixed).mkv", "2 of 3")


# ------------------------------------------------------------------ files that were asked for
def test_a_step_does_not_throw_away_a_file_that_is_being_opened(window, folder, tmp_path):  # noqa: F811
    w = window
    a, b, _ = folder("a.mp4", "b.mp4", "c.mp4")
    other = tmp_path / "other"
    other.mkdir()
    shutil.copy(b, other / "y.mp4")
    shutil.copy(b, other / "z.mp4")
    _open(w, a)
    w.open_file(str(other / "z.mp4"))
    _go(w, 1)
    assert w.windowTitle() == _title("z.mp4", "2 of 2")
    _drop(w, other / "y.mp4", other / "z.mp4", b)
    _go(w, 1)
    assert w._videos.dropped and w.windowTitle().endswith(_title("", "1 of 3")[1:])


def test_the_first_dropped_file_can_be_a_bad_one(window, folder, tmp_path, boxes):  # noqa: F811
    w = window
    a, = folder("a.mp4")
    d = tmp_path / "dropped"
    d.mkdir()
    for n in ("b.mp4", "c.mp4"):
        shutil.copy(a, d / n)
    for n in ("a_bad.mp4", "a_bad2.mp4"):
        (d / n).write_bytes(b"not a video")
    for first in (False, True):         # (with nothing open, then with a video open)
        _drop(w, d)
        assert _wait(lambda: _settled(w) and w.info is not None)
        assert w.windowTitle() == _title("b.mp4", "3 of 4") and w._videos.dropped and not boxes
        assert "a_bad.mp4, a_bad2.mp4 could not be opened" in w.status.currentMessage()
        _go(w, 1)
        assert w.windowTitle() == _title("c.mp4", "4 of 4")
        _open(w, a)
    # the open video is one of them: it is opened as one of the list
    _drop(w, d / "a_bad.mp4", a)
    assert _wait(lambda: _settled(w))
    assert w.windowTitle() == _title("a.mp4", "2 of 2") and w._videos.dropped
    # none of them opens: the video and its list stay
    _open(w, a)
    videos = w._videos
    _drop(w, d / "a_bad.mp4", d / "a_bad2.mp4")
    assert _wait(lambda: _settled(w))
    assert _name(w) == "a.mp4" and w._videos is videos and w._new_videos is None and not boxes
    assert "could not be opened, and there is no other video after them" in w.status.currentMessage()


def test_why_a_step_went_nowhere_outlasts_the_keyframe_scan(window, folder):  # noqa: F811
    w = window
    a, _ = folder("a.mp4", "b_bad.mp4")
    _open(w, a)
    _go(w, 1)
    w._keyframes_found(list(w.info.keyframes), {}, w._video_token)
    assert "b_bad.mp4 could not be opened" in w.status.currentMessage()
