"""Zoom in the large preview: wheel, drag, double-click, keeping it from picture to picture, and the token line."""
import time

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, QSize, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from captioner import preview_window
from captioner.model import FilterProxy, ImageModel
from captioner.preview_window import MAX_ZOOM, ImageView, PreviewWindow


def _image(w, h, colour="green"):
    img = QImage(w, h, QImage.Format_RGB32)
    img.fill(QColor(colour))
    return img


@pytest.fixture
def view():
    made = []

    def make(w=4000, h=3000):
        v = ImageView()
        v.resize(812, 612)  # 800 x 600 for the picture
        v.set_image(_image(w, h))
        v.show()
        made.append(v)
        return v
    yield make
    for v in made:
        v.close()
        v.deleteLater()


def _wheel(v, pos, notches):
    e = QWheelEvent(QPointF(pos), QPointF(v.mapToGlobal(pos)), QPoint(), QPoint(0, int(notches * 120)),
                    Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(v, e)


def _spot(v, pos):
    """The spot of the picture under this point, as a fraction of it."""
    r = v.target_rect()
    return (pos.x() - r.x()) / r.width(), (pos.y() - r.y()) / r.height()


def _actual(v):
    return 1.0 / v.devicePixelRatioF()


def test_starts_at_fit(view):
    v = view()
    assert v.zoom is None and not v.zoomed() and v.zoom_text() == ""
    assert v.target_rect().size().toSize() == QSize(800, 600)


def test_wheel_zooms_around_the_cursor(view):
    v = view()
    pos = QPoint(600, 450)
    before = _spot(v, pos)
    _wheel(v, pos, 3)
    assert v.zoomed() and v.zoom_text().endswith("%")
    assert _spot(v, pos) == pytest.approx(before, abs=0.01)


def test_wheel_stops_at_800_percent_and_at_fit(view):
    v = view()
    _wheel(v, QPoint(100, 100), 40)
    assert v.scale() == MAX_ZOOM and v.zoom_text() == "800%"
    _wheel(v, QPoint(100, 100), -60)
    assert v.zoom is None and v.scale() == v.fit_scale()


def test_a_small_picture_fits_as_before_and_does_not_zoom_out(view):
    v = view(40, 30)
    assert v.fit_scale() > MAX_ZOOM
    for notches in (3, -3):
        _wheel(v, QPoint(400, 300), notches)
        assert v.zoom is None and v.target_rect().width() == pytest.approx(800)


def test_double_click_switches_between_fit_and_one_to_one(view):
    v = view()
    QTest.mouseDClick(v, Qt.LeftButton, Qt.NoModifier, QPoint(200, 150))
    assert v.scale() == 1.0 and v.zoom_text() == "100%"
    assert v.target_rect().width() == pytest.approx(4000 * _actual(v))
    QTest.mouseDClick(v, Qt.LeftButton, Qt.NoModifier, QPoint(200, 150))
    assert v.zoom is None


def test_drag_pans_and_no_gap_shows(view):
    v = view()
    v.zoom_to(1.0)
    start = v.target_rect().topLeft()
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, QPoint(400, 300))
    QTest.mouseMove(v, QPoint(450, 320))
    moved = v.target_rect().topLeft() - start
    assert (moved.x(), moved.y()) == pytest.approx((50, 20), abs=1)
    assert v.cursor().shape() == Qt.ClosedHandCursor
    v.grab()  # the rough painting while dragging
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, QPoint(450, 320))
    assert v.cursor().shape() == Qt.OpenHandCursor
    v.pan(10 ** 6, 10 ** 6)
    assert (v.target_rect().x(), v.target_rect().y()) == pytest.approx((6, 6), abs=1)


def test_zoom_and_place_stay_for_the_next_picture(view):
    v = view()
    _wheel(v, QPoint(700, 500), 8)
    zoom, centre = v.zoom, QPointF(v.center)
    v.set_message("Loading…")
    v.set_image(None)
    v.set_frames([_image(20, 20)])
    assert v.zoom_text() == ""
    v.set_image(_image(40, 30))  # too small to show at this zoom: fit, and the zoom is not forgotten
    assert not v.zoomed()
    v.set_image(_image(8000, 6000))
    assert v.zoom == zoom and v.scale() == zoom and v.center == centre
    v.fit()
    v.set_image(_image(3000, 4000))
    assert not v.zoomed()


def test_a_stand_in_is_shown_as_the_picture_it_stands_for(view):
    v = view()
    v.zoom_to(1.0, QPointF(600, 450))
    rect = v.target_rect()
    v.set_image(_image(400, 300), QSize(4000, 3000))
    assert v.scale() == 1.0 and v.target_rect() == rect
    v.grab()
    v.set_image(_image(4000, 3000))
    assert v.target_rect() == rect


def test_a_resize_keeps_the_zoom_and_the_middle(view):
    v = view()
    v.zoom_to(1.0, QPointF(600, 450))
    centre = QPointF(v.center)
    v.resize(1012, 712)
    QApplication.processEvents()
    assert v.scale() == 1.0 and v.center == centre
    assert _spot(v, QPointF(506, 356)) == pytest.approx((centre.x(), centre.y()), abs=0.01)


def test_only_the_visible_part_is_scaled(view):
    v = view()
    for zoom in (None, 0.5, 1.0, 8.0):
        if zoom:
            v.zoom_to(zoom)
        v.grab()
        if v._scaled is not None:
            pm = v._scaled[1]
            assert pm.width() <= 806 * v.devicePixelRatioF() and pm.height() <= 606 * v.devicePixelRatioF()


def test_painting_shows_the_right_part(view):
    v = view()
    img = _image(4000, 3000, "#0000ff")
    painter = QPainter(img)
    painter.fillRect(0, 0, 2000, 3000, QColor("#ff0000"))  # the left half
    painter.end()
    v.set_image(img)
    v.zoom_to(0.5 * v.devicePixelRatioF())  # the same size in widget pixels at any display scaling
    for _ in range(2):  # smoothly scaled, then from the kept copy
        shot = v.grab().toImage()
        k = shot.devicePixelRatio()
        assert shot.pixelColor(int(100 * k), int(300 * k)).name() == "#ff0000"
        assert shot.pixelColor(int(700 * k), int(300 * k)).name() == "#0000ff"
    v.pan(10 ** 6, 0)
    shot = v.grab().toImage()
    assert shot.pixelColor(int(700 * k), int(300 * k)).name() == "#ff0000"


def test_clips_and_messages_do_not_zoom(view):
    v = view()
    for show in (lambda: v.set_frames([_image(20, 20)]), lambda: v.set_message("no")):
        show()
        _wheel(v, QPoint(400, 300), 3)
        QTest.mouseDClick(v, Qt.LeftButton, Qt.NoModifier, QPoint(400, 300))
        QTest.keyClick(v, Qt.Key_Plus, Qt.ControlModifier)
        assert v.zoom is None and v.zoom_text() == ""


# ---------------------------------------------------------------- in the preview window
@pytest.fixture
def preview(tmp_path):
    made = []

    def make(**kw):
        m, px = ImageModel(), FilterProxy()
        px.setSourceModel(m)
        paths = []
        for i in range(2):
            p = str(tmp_path / f"z{i}.png")
            assert _image(3000, 2000).save(p)
            (tmp_path / f"z{i}.txt").write_text(f"cap {i}", encoding="utf-8")
            paths.append(p)
        m.add_paths(paths)
        px.sort(0)
        w = PreviewWindow(m, px, **kw)
        w.show()
        made.append((w, m, px))
        return w
    yield make
    for w, _, _ in made:
        w.close()
        w.deleteLater()
        QCoreApplication.sendPostedEvents(w, QEvent.DeferredDelete)


def test_zoom_stays_while_stepping_and_the_keys_work_from_the_caption(preview):
    w = preview()
    w.edit.setFocus()
    QTest.keyClick(w.edit, Qt.Key_Plus, Qt.ControlModifier)
    QTest.keyClick(w.edit, Qt.Key_Equal, Qt.ControlModifier)
    assert w.view.zoomed()
    zoom = w.view.zoom
    w.step(1)
    assert w.view.zoom == zoom and w.view.zoomed()
    QTest.keyClick(w.edit, Qt.Key_Minus, Qt.ControlModifier)
    assert w.view.zoom < zoom
    QTest.keyClick(w.edit, Qt.Key_0, Qt.ControlModifier)
    assert w.view.zoom is None and w.edit.toPlainText() == "cap 1" and not w.edit.document().isModified()


def test_the_wheel_leaves_the_focus_in_the_caption(preview):
    w = preview()
    w.activateWindow()
    w.edit.setFocus()
    _wheel(w.view, QPoint(100, 100), 2)
    assert w.view.zoomed() and w.focusWidget() is w.edit


def test_no_token_line_without_a_callback(preview):
    w = preview()
    assert w.tokens.isHidden()
    w.edit.setPlainText("more")
    w.refresh_token_hint()
    assert w.tokens.isHidden() and not w._token_timer.isActive()


def test_the_token_line_follows_the_caption(preview, monkeypatch):
    monkeypatch.setattr(preview_window, "TOKEN_DELAY_MS", 1)
    asked = []

    def hint(path, text):
        asked.append((path[-6:], text))
        return f"about {len(text)} tokens" if text else ""
    w = preview(token_hint=hint)
    assert w.tokens.text() == "about 5 tokens" and not w.tokens.isHidden()
    n = len(asked)
    for c in (" a", " a b", " a b c"):
        w.edit.setPlainText("cap 0" + c)
    assert len(asked) == n  # not on every change
    # not QTest.qWait: it also runs deferred deletes other test modules left behind, which can crash
    end = time.monotonic() + 5
    while len(asked) == n and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.002)
    assert asked[n:] == [("z0.png", "cap 0 a b c")] and w.tokens.text() == "about 11 tokens"
    w.step(1)
    assert asked[-1] == ("z1.png", "cap 1")
    w.edit.setPlainText("")
    w.refresh_token_hint()
    assert w.tokens.isHidden()
