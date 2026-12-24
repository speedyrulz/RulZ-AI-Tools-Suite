"""Zoom and pan in the viewer (2.8.0): the real widget, driven with wheel, mouse and key events. Offscreen, a temporary
library, and every test at a device pixel ratio of 1 and of 2."""
import threading
from datetime import datetime

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent, QPixmap, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from rulz import imaging
from rulz.faces import DetectedFace, FaceAttrs
from rulz.ui import viewer as viewer_module
from test_video_gui import FakePlayer, _video, _wait, no_slot_errors, window  # noqa: F401

BIG, OTHER, SMALL, FINE = 1, 2, 3, 4
SIZES = {BIG: (6000, 4000), OTHER: (3000, 2000), SMALL: (200, 150), FINE: (6000, 4000)}
FACE = (0.55, 0.40, 0.10, 0.15)


def _blocks(size):
    """8 x 8 blocks, each a colour of its own: the colour of a pixel on screen says which part of the photo it is."""
    small = np.zeros((8, 8, 3), np.uint8)
    for y in range(8):
        for x in range(8):
            small[y, x] = (20 + 32 * x, 20 + 32 * y, 100)
    return Image.fromarray(small).resize(size, Image.Resampling.NEAREST)


def _stripes(size):
    """Upright stripes 3 photo pixels wide: grey in the usual picture, black and white in the large one."""
    row = ((np.arange(size[0]) // 3) % 2 * 255).astype(np.uint8)
    return Image.fromarray(np.tile(row, (size[1], 1))).convert("RGB")


@pytest.fixture(scope="module")
def pictures(tmp_path_factory):
    folder = tmp_path_factory.mktemp("zoom")
    paths = {}
    for pid, size in SIZES.items():
        paths[pid] = folder / f"{pid}.jpg"
        (_stripes(size) if pid == FINE else _blocks(size)).save(paths[pid], quality=95)
    return paths


@pytest.fixture(params=[1.0, 2.0], ids=["dpr1", "dpr2"])
def dpr(request, window, monkeypatch):  # noqa: F811
    canvas = window.viewer.canvas
    ratio = request.param * canvas.devicePixelRatioF()
    monkeypatch.setattr(canvas, "devicePixelRatioF", lambda: ratio)
    return ratio


@pytest.fixture
def lib(window, pictures, tmp_path):  # noqa: F811
    db = window.db
    db.x("INSERT INTO folders(id,path,added_at) VALUES(1,?,0)", (str(tmp_path),))
    for pid, size in SIZES.items():
        db.x("INSERT INTO photos(id,folder_id,path,size,mtime,fp,width,height,taken_at,faces_done) "
             "VALUES(?,1,?,1,1,?,?,?,?,1)",
             (pid, str(pictures[pid]), f"p{pid}", *size, datetime(2021, 5, pid).timestamp()))
    face = db.insert_face(BIG, DetectedFace(FACE, 0.9, np.ones(128, np.float32) / 128 ** 0.5, FaceAttrs()))
    return face


@pytest.fixture
def menus(monkeypatch):
    shown = []
    monkeypatch.setattr(viewer_module, "show_menu", lambda menu, pos: shown.append(menu))
    return shown


@pytest.fixture
def drags(monkeypatch):
    out = []
    monkeypatch.setattr(viewer_module, "drag_files", lambda w, paths, pm: out.append(paths))
    return out


def _open(qapp, window, ids=(BIG,), index=0):  # noqa: F811
    window.resize(1300, 850)
    window.open_viewer(list(ids), index)
    v = window.viewer
    _loaded(qapp, v)
    return v


def _loaded(qapp, v):
    _wait(qapp, lambda: not v._loading)
    qapp.processEvents()


def _send(canvas, kind, pos, button=Qt.LeftButton, buttons=None):
    if buttons is None:
        buttons = Qt.NoButton if kind == QEvent.MouseButtonRelease else button
    pos = QPointF(pos)
    QApplication.sendEvent(canvas, QMouseEvent(kind, pos, canvas.mapToGlobal(pos), button, buttons, Qt.NoModifier))


def _move(canvas, pos, buttons=Qt.NoButton):
    _send(canvas, QEvent.MouseMove, pos, Qt.NoButton, buttons)


def _drag(canvas, start, end, button=Qt.LeftButton):
    _send(canvas, QEvent.MouseButtonPress, start, button)
    _move(canvas, end, button)
    _send(canvas, QEvent.MouseButtonRelease, end, button)


def _double_click(canvas, pos):
    """The events Qt sends a widget for one."""
    for kind in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease, QEvent.MouseButtonPress,
                 QEvent.MouseButtonDblClick, QEvent.MouseButtonRelease):
        _send(canvas, kind, pos)


def _wheel(canvas, pos, dy, dx=0):
    pos = QPointF(pos)
    e = QWheelEvent(pos, canvas.mapToGlobal(pos), QPoint(0, 0), QPoint(dx, dy), Qt.NoButton, Qt.NoModifier,
                    Qt.NoScrollPhase, False)
    QApplication.sendEvent(canvas, e)


def _spot(canvas, pos):
    """The point of the photo under ``pos``, as fractions of it."""
    r = canvas.image_rect()
    return (pos.x() - r.left()) / r.width(), (pos.y() - r.top()) / r.height()


def _at(canvas, x, y):
    r = canvas.image_rect()
    return QPointF(r.left() + x * r.width(), r.top() + y * r.height())


def _colour(canvas, pos):
    shot = canvas.grab().toImage()
    k = shot.devicePixelRatio()
    c = shot.pixelColor(int(pos.x() * k), int(pos.y() * k))
    return c.red(), c.green(), c.blue()


def _assert_painted(canvas, pos):
    x, y = _spot(canvas, pos)
    assert 0 < x < 1 and 0 < y < 1
    if abs(x * 8 - round(x * 8)) < 0.05 or abs(y * 8 - round(y * 8)) < 0.05:
        return  # on the border of two blocks
    want = (20 + 32 * int(x * 8), 20 + 32 * int(y * 8), 100)
    assert all(abs(a - b) < 8 for a, b in zip(_colour(canvas, pos), want)), (_spot(canvas, pos), want)


def test_wheel_zooms_at_the_pointer(qapp, window, lib, dpr):  # noqa: F811
    v = _open(qapp, window)
    c = v.canvas
    fitted = c.image_rect()
    assert c.zoom == 1.0 and v.zoom_label.text() == ""
    _wheel(c, fitted.center(), 120)
    assert c.zoom == pytest.approx(1.2)
    _wheel(c, fitted.center(), 120 * 3)  # now larger than the view both ways, so nothing is held in the middle
    at = _at(c, 0.4, 0.55)
    _wheel(c, at, 120)
    assert c.image_rect().width() == pytest.approx(fitted.width() * 1.2 ** 5)
    assert _spot(c, at) == pytest.approx((0.4, 0.55), abs=1e-6)
    _wheel(c, at, -120)
    _wheel(c, at, 120)
    assert _spot(c, at) == pytest.approx((0.4, 0.55), abs=1e-6)
    assert v.zoom_label.text() == f"{c.percent()}%"
    assert c.percent() == round(100 * c.image_rect().width() * dpr / 6000)
    before = c.zoom
    _wheel(c, at, 60)  # a touchpad: half a notch
    assert c.zoom == pytest.approx(before * 1.2 ** 0.5)
    _wheel(c, at, 0, 120)  # sideways
    assert c.zoom == pytest.approx(before * 1.2 ** 0.5)
    for _ in range(40):
        _wheel(c, at, 120)
    assert c.percent() == 400 and c.image_rect().width() == pytest.approx(4 * 6000 / dpr)
    _assert_painted(c, at)
    for _ in range(40):
        _wheel(c, at, -120)
    assert c.zoom == 1.0 and c.image_rect() == fitted and v.zoom_label.text() == ""


def test_small_photo_zooms_to_at_least_four_times_fitted(qapp, window, lib, dpr):  # noqa: F811
    v = _open(qapp, window, [SMALL])
    c = v.canvas
    fitted = c.image_rect()
    assert fitted.width() == pytest.approx(400)
    for _ in range(40):
        _wheel(c, fitted.center(), 120)
    assert c.zoom == pytest.approx(max(4.0, 4 * 200 / dpr / 400))
    assert c.large.isNull() and v._big_pool.activeThreadCount() == 0


def test_keys(qapp, window, lib, dpr):  # noqa: F811
    v = _open(qapp, window)
    c = v.canvas
    middle = QPointF(c.rect().center())
    fitted = c.image_rect()
    for key, mod in ((Qt.Key_Plus, Qt.NoModifier), (Qt.Key_Equal, Qt.ControlModifier),
                     (Qt.Key_Plus, Qt.KeypadModifier), (Qt.Key_Plus, Qt.ShiftModifier)):
        QTest.keyClick(v, key, mod)
    assert c.zoom == pytest.approx(1.2 ** 4)
    assert _spot(c, c.image_rect().center()) == pytest.approx((0.5, 0.5))
    assert c.image_rect().center().x() == pytest.approx(middle.x(), abs=1)
    QTest.keyClick(v, Qt.Key_Minus)
    QTest.keyClick(v, Qt.Key_Minus, Qt.ControlModifier | Qt.KeypadModifier)
    assert c.zoom == pytest.approx(1.2 ** 2)
    for mod in (Qt.NoModifier, Qt.ControlModifier, Qt.KeypadModifier):
        QTest.keyClick(v, Qt.Key_Plus)
        QTest.keyClick(v, Qt.Key_0, mod)
        assert c.zoom == 1.0 and c.image_rect() == fitted
    QTest.keyClick(v, Qt.Key_Minus)
    assert c.zoom == 1.0


def test_double_click(qapp, window, lib, menus, dpr):  # noqa: F811
    v = _open(qapp, window)
    c = v.canvas
    fitted = c.image_rect()
    full = 6000 / dpr / fitted.width()
    at = _at(c, 0.3, 0.3)
    _double_click(c, at)
    assert c.zoom == pytest.approx(full) and c.percent() == 100 and v.zoom_label.text() == "100%"
    assert _spot(c, at) == pytest.approx((0.3, 0.3), abs=1e-6)
    _assert_painted(c, at)
    _double_click(c, QPointF(100, 100))
    assert c.zoom == 1.0 and c.image_rect() == fitted and not menus
    QTest.mouseDClick(c, Qt.LeftButton, pos=at.toPoint())  # Qt's own: the double click without the press before it
    assert c.percent() == 100
    QTest.keyClick(v, Qt.Key_0)
    _double_click(c, QPointF(3, 3))  # beside the picture
    assert c.zoom == 1.0


def test_double_click_on_a_small_photo_and_on_a_face_and_while_tagging(qapp, window, lib, menus, dpr):  # noqa: F811
    v = _open(qapp, window, [SMALL])
    c = v.canvas
    _double_click(c, c.image_rect().center())
    assert c.zoom == 2.5  # 100% is smaller than the fitted picture
    v = _open(qapp, window, [BIG])
    centre = c.face_rect(c.faces[0]).center()
    _double_click(c, centre)
    assert c.zoom == 1.0 and menus
    v.add_btn.click()
    _double_click(c, _at(c, 0.2, 0.2))
    assert c.zoom == 1.0


def test_dragging_fitted_drags_out_and_zoomed_pans(qapp, window, lib, drags, pictures, dpr):  # noqa: F811
    v = _open(qapp, window)
    c = v.canvas
    start = _at(c, 0.3, 0.3)
    _drag(c, start, start + QPointF(60, 0))
    assert drags == [[str(pictures[BIG])]]
    _drag(c, start, start + QPointF(60, 0), Qt.MiddleButton)  # fitted: nothing to move
    assert len(drags) == 1

    for _ in range(8):
        _wheel(c, c.image_rect().center(), 120)
    start = QPointF(c.width() / 2 - 100, c.height() / 2)
    _move(c, start)
    assert c.cursor().shape() == Qt.OpenHandCursor
    for button in (Qt.LeftButton, Qt.MiddleButton):
        before = c.image_rect()
        _send(c, QEvent.MouseButtonPress, start, button)
        _move(c, start + QPointF(40, 30), button)
        assert c.cursor().shape() == Qt.ClosedHandCursor
        _move(c, start + QPointF(50, 35), button)
        _send(c, QEvent.MouseButtonRelease, start + QPointF(50, 35), button)
        moved = c.image_rect().topLeft() - before.topLeft()
        assert (moved.x(), moved.y()) == pytest.approx((50, 35))
        assert c.cursor().shape() == Qt.OpenHandCursor
    assert len(drags) == 1
    before = c.image_rect()
    _send(c, QEvent.MouseButtonPress, start)
    _move(c, start + QPointF(2, 0), Qt.LeftButton)  # a shaky click
    _send(c, QEvent.MouseButtonRelease, start + QPointF(2, 0))
    assert c.image_rect() == before


def test_the_picture_cannot_be_panned_away(qapp, window, lib, dpr):  # noqa: F811
    v = _open(qapp, window)
    c = v.canvas
    area = c.rect().adjusted(12, 12, -12, -12)
    _double_click(c, c.image_rect().center())
    middle = QPointF(c.rect().center())
    _drag(c, middle, middle + QPointF(20000, 20000))
    r = c.image_rect()
    assert (r.left(), r.top()) == pytest.approx((12, 12))
    _assert_painted(c, QPointF(100, 100))
    _drag(c, middle, middle - QPointF(20000, 20000))
    r = c.image_rect()
    assert (r.right(), r.bottom()) == pytest.approx((12 + area.width(), 12 + area.height()))
    _assert_painted(c, middle)
    # A step of zoom leaves the picture narrower than the view in one direction: it stays in the middle there.
    QTest.keyClick(v, Qt.Key_0)
    QTest.keyClick(v, Qt.Key_Plus)
    r = c.image_rect()
    narrow_x = r.width() < area.width()
    assert narrow_x != (r.height() < area.height()), "the window shape of this test is off"
    _drag(c, middle, middle + QPointF(5000, 5000))
    r = c.image_rect()
    if narrow_x:
        assert r.center().x() == pytest.approx(12 + area.width() / 2) and r.top() == pytest.approx(12)
    else:
        assert r.center().y() == pytest.approx(12 + area.height() / 2) and r.left() == pytest.approx(12)


def test_faces_and_boxes_while_zoomed_and_panned(qapp, window, lib, menus, drags, dpr):  # noqa: F811
    v = _open(qapp, window)
    c = v.canvas
    face = c.faces[0]
    centre = lambda: c.face_rect(face).center()  # noqa: E731
    _wheel(c, centre(), 120 * 5)
    _drag(c, QPointF(200, 200), QPointF(150, 230))
    r = c.image_rect()
    assert c.face_rect(face).left() == pytest.approx(r.left() + FACE[0] * r.width())
    assert c.face_rect(face).width() == pytest.approx(FACE[2] * r.width())
    assert c._face_at(centre()) == 0 and c._face_at(c.face_rect(face).topLeft() - QPointF(10, 10)) is None
    _move(c, centre())
    assert c.hover == 0 and c.cursor().shape() == Qt.PointingHandCursor
    _assert_painted(c, c.face_rect(face).topLeft() + QPointF(20, 20))
    _send(c, QEvent.MouseButtonPress, centre())
    _send(c, QEvent.MouseButtonRelease, centre())
    assert len(menus) == 1
    _move(c, c.face_rect(face).topLeft() - QPointF(20, 20))
    assert c.hover is None and c.cursor().shape() == Qt.OpenHandCursor

    boxes = []
    c.boxDrawn.disconnect()
    c.boxDrawn.connect(boxes.append)
    v.add_btn.click()
    assert c.cursor().shape() == Qt.CrossCursor
    before = c.image_rect()
    _drag(c, QPointF(300, 300), QPointF(330, 280), Qt.MiddleButton)  # pans while tagging
    moved = c.image_rect().topLeft() - before.topLeft()
    assert (moved.x(), moved.y()) == pytest.approx((30, -20))
    assert c.cursor().shape() == Qt.CrossCursor and not boxes
    a, b = QPointF(250, 220), QPointF(360, 330)
    want = (*_spot(c, a), *_spot(c, b))
    _drag(c, a, b)
    box = boxes.pop()
    assert (box.left(), box.top(), box.right(), box.bottom()) == pytest.approx(want)
    assert not drags


def test_a_box_keeps_its_corner_through_a_zoom_and_ends_at_the_window(qapp, window, lib, dpr):  # noqa: F811
    v = _open(qapp, window)
    c = v.canvas
    boxes = []
    c.boxDrawn.disconnect()
    c.boxDrawn.connect(boxes.append)
    v.add_btn.click()
    a, b = _at(c, 0.4, 0.4), _at(c, 0.4, 0.4) + QPointF(120, 100)
    _send(c, QEvent.MouseButtonPress, a)
    _wheel(c, _at(c, 0.5, 0.5), 240)
    _send(c, QEvent.MouseButtonPress, b, Qt.MiddleButton, Qt.LeftButton | Qt.MiddleButton)
    _send(c, QEvent.MouseButtonRelease, b, Qt.MiddleButton, Qt.LeftButton)  # must not end the box
    assert not boxes
    _move(c, b, Qt.LeftButton)
    _send(c, QEvent.MouseButtonRelease, b)
    box = boxes.pop()
    assert (box.left(), box.top()) == pytest.approx((0.4, 0.4))
    assert (box.right(), box.bottom()) == pytest.approx(_spot(c, b))

    for _ in range(10):  # still tagging, further in
        QTest.keyClick(v, Qt.Key_Plus)
    _drag(c, QPointF(100, 100), QPointF(c.width() + 500, c.height() + 500))
    box = boxes.pop()
    assert (box.right(), box.bottom()) == pytest.approx(_spot(c, QPointF(c.width(), c.height())))


def test_another_photo_starts_fitted_and_the_same_one_keeps_its_zoom(qapp, window, lib, dpr):  # noqa: F811
    v = _open(qapp, window, [BIG, OTHER])
    c = v.canvas
    _wheel(c, _at(c, 0.2, 0.2), 600)
    zoom, rect = c.zoom, c.image_rect()
    v.reload_after_undo()
    v.retheme()
    v._apply(lambda: None)
    assert c.zoom == zoom and c.image_rect() == rect and v.zoom_label.text()

    window.resize(1000, 700)
    qapp.processEvents()
    assert c.zoom == zoom and c.image_rect().width() != rect.width() and v.zoom_label.text() == f"{c.percent()}%"
    _drag(c, QPointF(300, 300), QPointF(9000, 9000))
    window.resize(1400, 900)
    qapp.processEvents()
    r = c.image_rect()
    assert r.left() <= 12.001 and r.top() <= 12.001

    QTest.keyClick(v, Qt.Key_Right)
    assert c.zoom == 1.0 and v.zoom_label.text() == ""
    _wheel(c, c.image_rect().center(), 120)  # the photo is not decoded yet, or it is: never the one before
    _loaded(qapp, v)
    QTest.keyClick(v, Qt.Key_Left)
    _loaded(qapp, v)
    assert c.zoom == 1.0


def _zoomed_in(v):
    _double_click(v.canvas, v.canvas.image_rect().center())
    assert v.canvas.zoom > 1


def test_a_larger_decode_for_a_close_look(qapp, window, lib, monkeypatch, dpr):  # noqa: F811
    v = _open(qapp, window, [FINE, SMALL])
    c = v.canvas
    asked = []
    load = imaging.load

    def spy(path, side, **kw):
        asked.append((side, kw))
        return load(path, side, **kw)

    monkeypatch.setattr(imaging, "load", spy)
    pil = v.pil
    assert c.large.isNull() and pil.size == (2560, 1707)
    _wheel(c, c.image_rect().center(), 120)  # 2560 px are still more than this shows at a ratio of 1
    if c.image_rect().width() * dpr <= 2560:
        assert not asked
    QTest.keyClick(v, Qt.Key_0)
    _double_click(c, c.image_rect().center())
    rect = c.image_rect()
    _wait(qapp, lambda: not c.large.isNull())
    assert c.large.width() == 6000 and c.large.height() == 4000  # 24 megapixels: all of it
    assert asked == [(6000, {"quick": True})]
    assert c.image_rect() == rect and v.pil is pil and c.image.width() == 2560 and c.percent() == 100
    # The stripes, 3 photo pixels wide, are there now.
    y = c.height() // 2
    shot = c.grab().toImage()
    row = [shot.pixelColor(x, y).red() for x in range(100, 160)]
    assert min(row) < 50 and max(row) > 200, row

    QTest.keyClick(v, Qt.Key_0)
    assert not c.large.isNull() and v._big_timer.isActive()
    _zoomed_in(v)
    assert not v._big_timer.isActive() and len(asked) == 1  # kept, not decoded again
    QTest.keyClick(v, Qt.Key_0)
    v._big_timer.setInterval(20)
    v._big_timer.start()
    _wait(qapp, lambda: c.large.isNull())
    _zoomed_in(v)
    _wait(qapp, lambda: not c.large.isNull())
    assert len(asked) == 2

    v.step(1)
    assert c.large.isNull() and c.zoom == 1.0 and not v._big_timer.isActive()
    _loaded(qapp, v)
    v.step(-1)
    _loaded(qapp, v)
    _zoomed_in(v)
    _wait(qapp, lambda: not c.large.isNull())
    v.close_viewer()
    assert c.large.isNull() and not v._big_timer.isActive()


def test_one_large_decode_at_a_time_and_a_late_one_is_dropped(qapp, window, lib, monkeypatch, dpr):  # noqa: F811
    v = _open(qapp, window, [BIG, FINE])
    c = v.canvas
    load, gate, sides = imaging.load, threading.Event(), []

    def slow(path, side, **kw):
        if side > viewer_module.VIEW_SIDE:
            sides.append(path)
            gate.wait(30)
        return load(path, side, **kw)

    monkeypatch.setattr(imaging, "load", slow)
    _zoomed_in(v)
    _wheel(c, c.image_rect().center(), 120)
    _wait(qapp, lambda: len(sides) == 1)
    v.step(1)
    _loaded(qapp, v)  # the next photo does not wait for the large decode
    _zoomed_in(v)
    assert len(sides) == 1
    gate.set()
    _wait(qapp, lambda: not c.large.isNull())
    assert [p[-5:] for p in sides] == ["1.jpg", "4.jpg"]
    assert _colour(c, QPointF(c.width() / 2, c.height() / 2))[2] != 100  # the stripes, not the first photo's blocks


@pytest.mark.parametrize("what", ["fails", "other shape"])
def test_a_large_decode_of_no_use_is_dropped(qapp, window, lib, monkeypatch, what):  # noqa: F811
    v = _open(qapp, window)
    c = v.canvas
    load, tries = imaging.load, []

    def bad(path, side, **kw):
        tries.append(side)
        if what == "fails":
            raise MemoryError
        li = load(path, side, **kw)
        li.image = li.image.rotate(90, expand=True)
        return li

    monkeypatch.setattr(imaging, "load", bad)
    _zoomed_in(v)
    _wait(qapp, lambda: tries and not v._big_busy)
    assert c.large.isNull()
    rect = c.image_rect()
    _wheel(c, c.image_rect().center(), 120)
    assert len(tries) == 1 and c.image_rect() != rect  # not tried again, and zooming goes on


def test_the_large_decode_is_at_most_50_megapixels():
    from PySide6.QtCore import QSize

    for long, shape in ((12000, (2560, 1920)), (20000, (2560, 2560)), (30000, (2560, 1707)), (90000, (2560, 90))):
        side = viewer_module._big_side(long, QSize(*shape))
        short = round(side * shape[1] / shape[0])
        assert side <= long and side * short <= viewer_module.BIG_PIXELS
        assert side == long or side * short > 0.99 * viewer_module.BIG_PIXELS
    assert viewer_module._big_side(6000, QSize(2560, 1707)) == 6000


def test_nothing_to_zoom(qapp, window, lib, tmp_path):  # noqa: F811
    db = window.db
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"no picture")
    db.x("INSERT INTO photos(id,folder_id,path,size,mtime,fp,width,height,faces_done) "
         "VALUES(9,1,?,1,1,'p9',6000,4000,1)", (str(broken),))
    v = _open(qapp, window, [9, 77])  # one that can't be opened, one that isn't in the library
    for _ in range(2):
        c = v.canvas
        assert c.image.isNull() and c.message
        _wheel(c, QPointF(200, 200), 240)
        _double_click(c, QPointF(200, 200))
        QTest.keyClick(v, Qt.Key_Plus)
        assert c.zoom == 1.0 and v.zoom_label.text() == ""
        v.step(1)
        _loaded(qapp, v)
    v.close_viewer()
    _wheel(v.canvas, QPointF(200, 200), 240)
    v.canvas.zoom_to(3)
    assert v.canvas.zoom == 1.0


def test_a_video_is_unaffected(qapp, window, lib, drags, tmp_path):  # noqa: F811
    fake = FakePlayer()
    window.viewer.player_factory = lambda: fake
    _video(window.db, 11, tmp_path / "one.mp4")
    v = _open(qapp, window, [BIG, 11])
    c = v.canvas
    _zoomed_in(v)
    v.step(1)
    qapp.processEvents()
    assert c.zoom == 1.0 and v.zoom_label.text() == ""
    fake.frame.emit(fake.load_no, fake.picture(), 0)
    rect = c.image_rect()
    _wheel(c, rect.center(), 240)
    for key in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus, Qt.Key_0):
        QTest.keyClick(v, key)
    _double_click(c, rect.center())
    assert c.zoom == 1.0 and c.image_rect() == rect and v.zoom_label.text() == ""
    _drag(c, rect.center(), rect.center() + QPointF(60, 0))
    assert drags == [[str(tmp_path / "one.mp4")]]
    # A frame that arrives between the press and the move doesn't take the drag away.
    _send(c, QEvent.MouseButtonPress, rect.center())
    fake.frame.emit(fake.load_no, fake.picture(5), 40)
    _move(c, rect.center() + QPointF(60, 0), Qt.LeftButton)
    assert len(drags) == 2
    v.release_video()  # the last frame stays up: still a video's picture
    _wheel(c, rect.center(), 240)
    assert c.zoom == 1.0


def _noise(w, h):
    """Every pixel a grey of its own: drawn from too large a source it stays grainy instead of evening out."""
    grey = np.random.default_rng(1).integers(0, 256, (h, w), np.uint8)
    return QPixmap.fromImage(QImage(grey.tobytes(), w, h, w, QImage.Format_Grayscale8).convertToFormat(
        QImage.Format_RGB32))


def _grain(canvas):
    """How much the greys in the middle of the canvas differ."""
    shot = canvas.grab().toImage()
    x, y = shot.width() // 2, shot.height() // 2
    return float(np.std([shot.pixelColor(i, j).red() for i in range(x - 60, x + 60) for j in range(y - 60, y + 60)]))


def test_a_zoomed_picture_is_as_smooth_as_the_fitted_one(qapp, window, lib):  # noqa: F811
    v = _open(qapp, window)
    c = v.canvas
    c.set_image(_noise(2560, 1707))
    c.allow_zoom(6000)
    assert c.image_rect().width() * c.devicePixelRatioF() < 1280, "the window of this test is too large"
    fitted = _grain(c)
    c.zoom_to(1.02)  # the first step: still less than half of the picture's pixels
    assert _grain(c) < 1.4 * fitted
    # The large picture, when the zoom shows just more than the usual one has.
    c.set_large(_noise(6000, 4000))
    c.zoom_to(2700 / c.devicePixelRatioF() / c._fitted_rect().width())
    assert _grain(c) < 1.4 * fitted  # 2.2 pixels of the large picture to one on screen, if it were drawn from that
    assert c._large_halves[0].width() == 3000 and c.large.width() == 6000
    # Past what half of the large picture has, all of it is drawn; the halves are of the source, never of the zoom.
    c.zoom_to(c.max_zoom())
    c.grab()
    assert [p.width() for p in c._large_halves] == [3000]
    c.set_image(_noise(100, 100))
    assert c._halves == [] and c._large_halves == []


def test_the_half_of_the_large_picture_comes_from_its_decode(qapp, window, lib):  # noqa: F811
    v = _open(qapp, window, [FINE])
    c = v.canvas
    _zoomed_in(v)
    c._paint_visible = lambda *a: None  # nothing is drawn from it on the window's thread before the look below
    _wait(qapp, lambda: not c.large.isNull())
    assert [(p.width(), p.height()) for p in c._large_halves] == [(3000, 2000)]
    v._drop_large()
    assert c.large.isNull() and c._large_halves == []


def test_zoomed_a_drag_from_a_face_pans_and_a_click_opens_its_menu(qapp, window, lib, menus, drags, dpr):  # noqa: F811
    v = _open(qapp, window)
    c = v.canvas
    centre = c.face_rect(c.faces[0]).center()
    _send(c, QEvent.MouseButtonPress, centre)  # fitted: at once, as ever
    assert len(menus) == 1
    _send(c, QEvent.MouseButtonRelease, centre)
    assert len(menus) == 1
    for _ in range(40):
        _wheel(c, c.face_rect(c.faces[0]).center(), 120)
    start = QPointF(c.width() / 2, c.height() / 2)
    assert c._face_at(start) == 0
    before = c.image_rect()
    _drag(c, start, start + QPointF(60, 30))
    moved = c.image_rect().topLeft() - before.topLeft()
    assert (moved.x(), moved.y()) == pytest.approx((60, 30))
    assert len(menus) == 1 and not drags
    _send(c, QEvent.MouseButtonPress, start)
    _move(c, start + QPointF(2, 0), Qt.LeftButton)  # a shaky click
    assert len(menus) == 1
    _send(c, QEvent.MouseButtonRelease, start + QPointF(2, 0))
    assert len(menus) == 2
    # Fitted again while the button is down: the photo is not dragged out from a face.
    _send(c, QEvent.MouseButtonPress, start)
    QTest.keyClick(v, Qt.Key_0)
    _move(c, start + QPointF(60, 0), Qt.LeftButton)
    assert not drags


def test_a_box_too_small_to_read_a_face_from_is_refused(qapp, window, lib, monkeypatch, dpr):  # noqa: F811
    v = _open(qapp, window, [BIG, SMALL])
    c = v.canvas
    said, jobs = [], []
    monkeypatch.setattr(viewer_module.dialogs, "info", lambda parent, title, text, **kw: said.append(title))
    monkeypatch.setattr(v._embed_pool, "start", jobs.append)
    for _ in range(40):
        QTest.keyClick(v, Qt.Key_Plus)
    v.add_btn.click()
    _drag(c, QPointF(300, 300), QPointF(340, 340))  # 40 px on screen, a few in the 2560 picture
    assert said == ["Face too small"] and not jobs and c.add_mode and v.add_btn.isChecked()
    side = 25 * c.image_rect().width() / 2560  # 25 pixels of that picture
    _drag(c, QPointF(100, 100), QPointF(100 + side, 100 + side))
    assert len(said) == 1 and len(jobs) == 1 and not c.add_mode
    QTest.keyClick(v, Qt.Key_0)
    v.add_btn.click()
    _drag(c, QPointF(300, 300), QPointF(313, 313))  # fitted: the smallest box is taken, as ever
    assert len(said) == 1 and len(jobs) == 2
    v.step(1)  # a small photo: zoomed in, a box as large as the smallest fitted one is still taken
    _loaded(qapp, v)
    QTest.keyClick(v, Qt.Key_Plus)
    v.add_btn.click()
    a = c.image_rect().center()
    _drag(c, a, a + QPointF(20, 20))
    assert len(said) == 1 and len(jobs) == 3
    v._embeds = 0  # the jobs were never run
    while QApplication.overrideCursor() is not None:
        QApplication.restoreOverrideCursor()
