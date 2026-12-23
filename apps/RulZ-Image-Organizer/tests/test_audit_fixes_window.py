"""Audit fixes in the window: Pause and confirmed jobs, jumps in a video that is still loading or can't be played, the
people count in the sidebar, cursors, names with special characters, and the arrow keys in the viewer."""
import html
import os
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QTextDocument
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu

from rulz import export, imaging, scanner
from rulz.faces import DetectedFace, FaceAttrs
from rulz.ui import dialogs
from rulz.ui import player as player_module
from rulz.ui import viewer as viewer_module
from test_video_gui import _open, _photo, _rows, _thumb, _wait, fake, lib, no_slot_errors, window  # noqa: F401


def _face(db, photo_id, person=None, box=(0.1, 0.1, 0.3, 0.3)):
    fid = db.insert_face(photo_id, DetectedFace(box, 0.9, np.ones(128, np.float32) / 128 ** 0.5, FaceAttrs()))
    if person is not None:
        db.assign_faces([fid], person)
    return fid


def _spin(qapp, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.005)


@pytest.fixture
def posters(monkeypatch):
    """Frames read with OpenCV: which were asked for, as (file name, ms)."""
    asked = []

    def frame_at(path, ms, size):
        asked.append((os.path.basename(path), ms))
        return Image.new("RGB", (160, 120), (90, 20, 20))

    monkeypatch.setattr(viewer_module.video, "frame_at", frame_at)
    return asked


# ---- Pause ---------------------------------------------------------------------------------------------------------
def test_pause_keeps_a_confirmed_export_and_drops_the_scan(qapp, window, lib, monkeypatch, tmp_path):
    winding_down, ran, scans = threading.Event(), [], []

    def full_scan(db, engine, progress, changed, stop, *rest):
        scans.append(1)
        while not (stop() and winding_down.is_set()):
            time.sleep(0.005)
        raise scanner.Cancelled()

    def export_family(*a, **k):
        ran.append(a)
        raise RuntimeError("far enough")

    monkeypatch.setattr(scanner, "full_scan", full_scan)
    monkeypatch.setattr(export, "export_family_tree", export_family)
    s = window.scanner
    s.reported.disconnect()  # no summary dialog
    try:
        s.scan()
        _wait(qapp, lambda: scans)
        s.export_family(1, str(tmp_path / "out"))
        button = window.library.stop_btn
        assert button.isVisibleTo(window.library) and [q[0] for q in s.queued] == ["export_family", "scan"]
        button.click()
        assert [q[0] for q in s.queued] == ["export_family"]
    finally:
        winding_down.set()
        s.thread.stop_requested = True
        _wait(qapp, lambda: not s.running)
    assert len(ran) == 1 and len(scans) == 1


# ---- the player ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("play", [False, True])
def test_a_jump_made_while_the_video_loads_is_done_once_it_is_loaded(qapp, tmp_path, play):
    if player_module.multimedia() is None:
        pytest.skip("Qt Multimedia is not available here")
    clip = tmp_path / "clip.mp4"
    out = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    if not out.isOpened():
        pytest.skip("this OpenCV can't write a clip")
    for i in range(60):
        out.write(np.full((120, 160, 3), i * 4, np.uint8))
    out.release()
    p = player_module.Player()
    times = []
    p.frame.connect(lambda load, img, ms: times.append(ms))
    try:
        p.set_muted(True)
        p.load(str(clip), 1)
        p.seek(3001)  # nothing of the file was read yet
        if play:
            p.play()
        _wait(qapp, lambda: any(abs(t - 3000) <= 150 for t in times), 10)
        assert p.position() >= 2900 and p.playing() is play
        assert not [t for t in times if 1500 < t < 2900]  # it went there, it did not play its way there
    finally:
        p.release()


# ---- the sidebar ---------------------------------------------------------------------------------------------------
def test_the_sidebar_counts_the_people_again_after_the_viewer(qapp, window, lib, fake):
    _wait(qapp, lambda: not window._refresh_timer.isActive())
    assert "2 people" in window.side_status.text()
    v = _open(qapp, window, [1, 11])
    v._apply(lambda: window.db.merge_people([1], 2), "Merge")
    v.close_viewer()
    assert "1 person" in window.side_status.text()


def test_closing_the_viewer_leaves_the_progress_of_a_scan(qapp, window, lib, fake):
    v = _open(qapp, window, [1])
    window.data_changed(quiet=True)
    window.side_status.setText("Scanning 3 of 9")
    window.scanner.thread = SimpleNamespace(job="scan", stop_requested=False)
    try:
        v.close_viewer()
        assert window.side_status.text() == "Scanning 3 of 9"
    finally:
        window.scanner.thread = None


# ---- a video that can't be played ----------------------------------------------------------------------------------
def test_the_picture_of_a_failed_video_is_not_at_the_jump_of_the_one_before(qapp, window, lib, fake, posters):
    os.remove(_thumb(12))
    v = _open(qapp, window, [11, 12])
    v._jump(v._faces[1])
    v.step(1)
    fake.failed.emit(v._gen, "bad")
    _wait(qapp, lambda: not v._loading)
    assert posters == [("two.mp4", 0)]


def test_a_failed_video_opened_at_a_face_shows_that_frame(qapp, window, lib, fake, posters):
    face = window.db.faces_in_photo(11)[2]
    v = _open(qapp, window, [11], highlight_face=face.id)
    fake.failed.emit(v._gen, "bad")
    _wait(qapp, lambda: v._frame_ms == face.frame_ms)
    assert posters == [("one.mp4", face.frame_ms)]
    assert [f.id for f in v.canvas.faces] == [face.id]


def test_a_second_error_does_not_go_back_from_the_frame_shown(qapp, window, lib, fake, posters):
    face = window.db.faces_in_photo(11)[2]
    v = _open(qapp, window, [11], highlight_face=face.id)
    fake.frame.emit(v._gen, fake.picture(), 55000)
    fake.failed.emit(v._gen, "bad")
    fake.failed.emit(v._gen, "worse")
    _spin(qapp, 0.2)
    assert posters == [] and v._frame_ms == 55000


def test_rows_work_after_a_video_failed_partway(qapp, window, lib, fake, posters):
    v = _open(qapp, window, [11])
    v._toggle_play()
    fake.frame.emit(v._gen, fake.picture(), 0)
    fake.failed.emit(v._gen, "bad")
    fake.frame.emit(v._gen, fake.picture(), 40)  # one was still on its way
    QTest.mouseClick(_rows(v)[1], Qt.LeftButton)
    _wait(qapp, lambda: v._frame_ms == 12000)
    assert posters == [("one.mp4", 12000)] and v._frame_ms == 12000
    assert [f.id for f in v.canvas.faces] == [v._faces[1].id]


# ---- cursors -------------------------------------------------------------------------------------------------------
def test_no_busy_cursor_over_a_video_after_a_photo_that_was_loading(qapp, window, lib, fake, monkeypatch):
    go, real = threading.Event(), imaging.load
    monkeypatch.setattr(viewer_module.imaging, "load", lambda *a, **k: (go.wait(10), real(*a, **k))[1])
    try:
        v = _open(qapp, window, [1, 11])
        assert v.cursor().shape() == v.canvas.cursor().shape() == Qt.BusyCursor
        v.step(1)
        assert not v._loading and v.cursor().shape() == Qt.ArrowCursor
    finally:
        go.set()
        v._pool.waitForDone(5000)


def test_the_cross_cursor_ends_with_tagging(qapp, window, lib, fake, monkeypatch):
    v = _open(qapp, window, [1, 11])
    _wait(qapp, lambda: not v._loading)
    c = v.canvas
    monkeypatch.setattr(v._embed_pool, "start", lambda job: v._embed_sig.done.emit(-1, None, ""))

    def tagging():
        v.add_btn.setChecked(True)
        v._toggle_add()
        assert c.cursor().shape() == Qt.CrossCursor
        c.leaveEvent(QEvent(QEvent.Leave))
        assert c.cursor().shape() == Qt.CrossCursor  # still tagging

    tagging()
    v._add_face(QRectF(0.1, 0.1, 0.3, 0.3))
    assert not c.add_mode and c.cursor().shape() == Qt.ArrowCursor
    tagging()
    c._drag_start = c._drag_now = QPointF(50, 50)
    QTest.keyClick(v, Qt.Key_Escape)  # in the middle of drawing a box
    assert c.cursor().shape() == Qt.ArrowCursor and c._drag_start is None and c._drag_now is None
    tagging()
    v.close_viewer()
    _open(qapp, window, [1, 11])
    _wait(qapp, lambda: not v._loading)
    assert c.cursor().shape() == Qt.ArrowCursor
    tagging()
    v.step(1)
    assert c.cursor().shape() == Qt.ArrowCursor


def test_the_hand_and_its_tooltip_end_with_the_face(qapp, window, lib, fake):
    _face(window.db, 1)
    v = _open(qapp, window, [1, 2, 11])
    c = v.canvas

    def hover():
        _wait(qapp, lambda: not v._loading)
        QTest.mouseMove(c, QPoint(5, 5))
        QTest.mouseMove(c, c.face_rect(c.faces[0]).center().toPoint())
        qapp.processEvents()
        assert c.hover == 0 and c.cursor().shape() == Qt.PointingHandCursor and c.toolTip()

    def plain():
        return c.hover is None and c.cursor().shape() == Qt.ArrowCursor and c.toolTip() == ""

    hover()
    v.step(1)
    _wait(qapp, lambda: not v._loading)
    assert plain()
    v.step(-1)
    hover()
    c.leaveEvent(QEvent(QEvent.Leave))
    assert plain()
    v.step(2)
    v._jump(v._faces[0])  # a video paused on a face, then played
    hover()
    v._toggle_play()
    assert plain()


# ---- names ---------------------------------------------------------------------------------------------------------
def test_the_info_panel_shows_the_file_name_as_it_is(qapp, window, lib, fake):
    folder = lib["folder"] / "R&amp;D  2"
    folder.mkdir()
    path = folder / "Q&amp;A  &copy; x.jpg"
    _photo(window.db, 3, path, 3)
    v = _open(qapp, window, [3])
    doc = QTextDocument()
    doc.setHtml(v.details.text())
    lines = doc.toPlainText().split("\n")
    assert lines[-2:] == [path.name, str(folder)]
    assert html.escape(path.name) in v.details.text()


def test_the_face_menu_shows_an_ampersand(qapp, window, lib, fake, monkeypatch):
    p = window.db.create_person("Tom & Anna")
    fid = _face(window.db, 1, p)
    window.db.x("UPDATE faces SET assigned_by='auto' WHERE id=?", (fid,))
    v = _open(qapp, window, [1])
    actions = {}

    class Menu(QMenu):
        def exec(self, *a):
            actions.update((x.text(), x) for x in self.actions())
            next(x for x in self.actions() if x.text().startswith("Not Tom")).trigger()

    monkeypatch.setattr(viewer_module, "QMenu", Menu)
    v._face_menu(v._faces[0], QPoint(0, 0))
    assert {"Tom && Anna", "Confirm it's Tom && Anna", "Not Tom && Anna", "Go to Tom && Anna"} <= set(actions)
    assert window.db.undo_steps()[0][1] == "Take a face away from Tom & Anna"  # the Undo menu escapes it itself


@pytest.mark.parametrize("ids", [[1, 2], [11, 12]])
def test_the_mark_follows_a_person_merged_by_naming(qapp, window, lib, fake, monkeypatch, ids):
    db = window.db
    p = db.create_person(None)
    if ids[0] == 1:
        for i in ids:
            _face(db, i, p)
    else:
        db.assign_faces([db.faces_in_photo(11)[0].id], p)
    mom = db.person_by_name("Mom").id
    monkeypatch.setattr(dialogs, "ask_text", lambda *a, **k: "Mom")
    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: True)
    v = _open(qapp, window, ids, highlight_person=p)
    v._name(next(f for f in v._faces if f.person_id == p))
    if ids[0] == 1:
        assert v.canvas.highlight == v._faces[0].id
        v.step(1)
        assert v.canvas.highlight == v._faces[0].id
    else:
        assert v.canvas.highlight_person == mom and len(v.seek.marks) == 3
    window.undo()  # the merge is taken back: they are marked again
    assert v._hl_person == p and any(f.person_id == p for f in v._faces)
    if ids[0] == 1:
        assert v.canvas.highlight == v._faces[0].id
        v.step(-1)
        assert v.canvas.highlight == v._faces[0].id
    else:
        assert v.canvas.highlight_person == p


# ---- keys ----------------------------------------------------------------------------------------------------------
def test_the_arrow_keys_browse_after_the_notice_button(qapp, window, lib, fake, monkeypatch):
    opened = []
    monkeypatch.setattr(viewer_module, "open_default", opened.append)
    v = _open(qapp, window, [11, 1])
    window.activateWindow()
    v.setFocus()
    fake.failed.emit(v._gen, "bad")
    qapp.processEvents()
    QTest.mouseClick(v.notice_btn, Qt.LeftButton)
    assert len(opened) == 1 and not v.notice_btn.hasFocus() and window.focusWidget() is v
    QTest.keyClick(window.focusWidget(), Qt.Key_Right)
    assert v.index == 1
