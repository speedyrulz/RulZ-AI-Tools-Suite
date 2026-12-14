"""The large preview window: stepping, saving typed text only, model changes, and how the grid opens it."""
import os
import sys

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from captioner.gridview import ImageGrid
from captioner.model import FilterProxy, ImageModel
from captioner.preview_window import PreviewWindow


def _png(path, colour="green"):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = QImage(40, 30, QImage.Format_RGB32)
    img.fill(QColor(colour))
    assert img.save(str(path))
    return str(path)


def _setup(tmp_path, captions=("one", "two", "three")):
    paths = []
    for i, c in enumerate(captions):
        p = _png(tmp_path / f"img{i}.png")
        if c is not None:
            (tmp_path / f"img{i}.txt").write_text(c, encoding="utf-8")
        paths.append(p)
    m = ImageModel()
    m.add_paths(paths)
    proxy = FilterProxy()
    proxy.setSourceModel(m)
    proxy.sort(0)
    return m, proxy


def _open(m, proxy, row=0, errors=None):
    w = PreviewWindow(m, proxy, row, on_error=(errors.append if errors is not None else None))
    w.show()
    return w


def _shown(w):
    return os.path.basename(w.path)


def _key(w, key, mods=Qt.NoModifier, target=None):
    QTest.keyClick(target or w, key, mods)


def _txt(tmp_path, i):
    return (tmp_path / f"img{i}.txt").read_text(encoding="utf-8")


def test_opens_on_the_given_row(tmp_path):
    m, proxy = _setup(tmp_path)
    w = _open(m, proxy, 1)
    assert _shown(w) == "img1.png"
    assert w.windowTitle() == "Preview: img1.png (2 of 3)"
    assert w.edit.toPlainText() == "two"
    assert w.view.image is not None
    assert w.width() >= 900 and w.height() >= 600


def test_page_keys_step_with_and_without_caption_focus(tmp_path):
    m, proxy = _setup(tmp_path)
    w = _open(m, proxy, 0)
    _key(w, Qt.Key_PageDown)
    assert _shown(w) == "img1.png"
    w.edit.setFocus()
    _key(w, Qt.Key_PageDown, target=w.edit)
    assert _shown(w) == "img2.png"
    _key(w, Qt.Key_PageDown, target=w.edit)  # last image: stays
    assert _shown(w) == "img2.png"
    _key(w, Qt.Key_PageUp, target=w.edit)
    assert _shown(w) == "img1.png"
    _key(w, Qt.Key_PageUp)
    assert _shown(w) == "img0.png"


def test_left_right_step_only_without_caption_focus(tmp_path):
    m, proxy = _setup(tmp_path)
    w = _open(m, proxy, 0)
    w.view.setFocus()
    _key(w, Qt.Key_Right)
    assert _shown(w) == "img1.png"
    _key(w, Qt.Key_Left)
    assert _shown(w) == "img0.png"
    w.edit.setFocus()
    _key(w, Qt.Key_Right, target=w.edit)  # moves the cursor, stays on the image
    assert _shown(w) == "img0.png"
    _key(w, Qt.Key_Left, target=w.edit)
    assert _shown(w) == "img0.png"


def test_typed_text_is_saved_on_move_and_untyped_is_not(tmp_path, monkeypatch):
    m, proxy = _setup(tmp_path)
    calls = []
    real = m.set_caption
    monkeypatch.setattr(m, "set_caption", lambda *a, **k: calls.append(a) or real(*a, **k))
    w = _open(m, proxy, 0)
    w.step(1)
    w.step(-1)
    assert calls == []  # nothing typed, nothing saved
    w.edit.setPlainText("one")  # even the same text set from code is not "typed"
    w.edit.document().setModified(False)
    w.step(1)
    assert calls == []
    w.edit.setPlainText("two edited")
    w.edit.document().setModified(True)
    w.step(1)
    assert _txt(tmp_path, 1) == "two edited"
    assert len(calls) == 1
    assert _shown(w) == "img2.png"


def test_typed_text_is_saved_on_close(tmp_path):
    m, proxy = _setup(tmp_path)
    w = _open(m, proxy, 0)
    w.edit.setPlainText("changed")
    w.edit.document().setModified(True)
    w.close()
    assert _txt(tmp_path, 0) == "changed"
    assert m.items[0]["caption"] == "changed"


def test_close_without_typing_does_not_rewrite_the_file(tmp_path):
    m, proxy = _setup(tmp_path)
    f = tmp_path / "img0.txt"
    os.utime(f, (1_000_000_000, 1_000_000_000))
    w = _open(m, proxy, 0)
    w.close()
    assert os.path.getmtime(f) == 1_000_000_000


def test_ctrl_enter_saves_and_moves_on(tmp_path):
    m, proxy = _setup(tmp_path)
    w = _open(m, proxy, 0)
    w.edit.setFocus()
    QTest.keyClicks(w.edit, " more")
    _key(w, Qt.Key_Return, Qt.ControlModifier, target=w.edit)
    assert _txt(tmp_path, 0) == "one more"
    assert _shown(w) == "img1.png"
    _key(w, Qt.Key_Escape)
    assert not w.isVisible()


def test_model_change_shows_when_nothing_typed_and_keeps_typing(tmp_path):
    m, proxy = _setup(tmp_path)
    w = _open(m, proxy, 0)
    m.set_caption(0, "from a job")
    assert w.edit.toPlainText() == "from a job"
    assert not w.edit.document().isModified()
    w.edit.setPlainText("my typing")
    w.edit.document().setModified(True)
    m.set_caption(0, "job again")
    assert w.edit.toPlainText() == "my typing"
    assert w.edit.document().isModified()
    m.set_caption(1, "other row")  # another image: no effect
    assert w.edit.toPlainText() == "my typing"


def test_issues_are_shown(tmp_path):
    m, proxy = _setup(tmp_path)
    m.items[0]["issues"] = (("cut", "ends in the middle of a sentence"),)
    w = _open(m, proxy, 0)
    assert "ends in the middle" in w.issues.text()
    assert not w.issues.isHidden()
    w.step(1)
    assert w.issues.isHidden()


def test_removed_shown_row_moves_to_the_neighbour(tmp_path):
    m, proxy = _setup(tmp_path)
    w = _open(m, proxy, 1)
    m.remove_rows([1])
    QApplication.processEvents()
    assert _shown(w) == "img2.png"  # the one now in its place
    assert w.windowTitle() == "Preview: img2.png (2 of 2)"
    m.remove_rows([1])  # the last one: back to the previous
    QApplication.processEvents()
    assert _shown(w) == "img0.png"


def test_last_row_removed_closes(tmp_path):
    m, proxy = _setup(tmp_path, ("one",))
    w = _open(m, proxy, 0)
    m.remove_rows([0])
    QApplication.processEvents()
    assert not w.isVisible()


def test_filter_is_respected_when_stepping(tmp_path):
    m, proxy = _setup(tmp_path, ("one", None, "three"))
    proxy.set_filter(mode="captioned")
    assert proxy.rowCount() == 2
    w = _open(m, proxy, 0)
    assert _shown(w) == "img0.png"
    w.step(1)
    assert _shown(w) == "img2.png"  # img1 has no caption: skipped
    assert w.windowTitle() == "Preview: img2.png (2 of 2)"


def test_shown_image_filtered_out_moves_on_and_keeps_typing(tmp_path):
    m, proxy = _setup(tmp_path, ("one", "two", "three"))
    proxy.set_filter(text="t")  # two, three
    w = _open(m, proxy, 0)
    assert _shown(w) == "img1.png"
    w.edit.setPlainText("zzz")
    w.edit.document().setModified(True)
    proxy.set_filter(text="three")
    QApplication.processEvents()
    assert _shown(w) == "img2.png"
    assert _txt(tmp_path, 1) == "zzz"


def test_unreadable_image_shows_a_message(tmp_path):
    m, proxy = _setup(tmp_path)
    (tmp_path / "img1.png").write_bytes(b"not an image")
    w = _open(m, proxy, 1)
    assert w.view.image is None
    assert "can't be shown" in w.view.message
    assert w.edit.toPlainText() == "two"  # the caption still works
    w.step(1)
    assert w.view.image is not None


def test_save_error_goes_to_the_callback(tmp_path, monkeypatch):
    m, proxy = _setup(tmp_path)
    errors = []
    w = _open(m, proxy, 0, errors)

    def boom(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(m, "set_caption", boom)
    w.edit.setPlainText("x")
    w.edit.document().setModified(True)
    w.step(1)
    assert errors == ["disk full"]
    assert _shown(w) == "img0.png"  # a failed save keeps the window on the image
    assert w.edit.toPlainText() == "x"


# ------------------------------------------------------------------ opening it from the grid
def _grid(tmp_path):
    m, proxy = _setup(tmp_path)
    g = ImageGrid()
    g.setModel(proxy)
    g.resize(900, 600)
    g.show()
    QApplication.processEvents()
    got = []
    g.preview_requested.connect(lambda idx: got.append(idx.row()))
    return g, got


def test_space_on_the_grid_requests_a_preview(tmp_path):
    g, got = _grid(tmp_path)
    g.setCurrentIndex(g.model().index(1, 0))
    QTest.keyClick(g, Qt.Key_Space)
    assert got == [1]
    QTest.keyClick(g, Qt.Key_Down)  # other keys are untouched
    assert got == [1]


def test_double_click_on_a_thumbnail_requests_a_preview_but_not_on_the_caption(tmp_path):
    g, got = _grid(tmp_path)
    idx = g.model().index(0, 0)
    card = g.visualRect(idx).adjusted(2, 2, -2, -2)
    thumb = QPoint(card.center().x(), card.top() + 40)
    cap = g.card.caption_rect(card).center()
    QTest.mouseDClick(g.viewport(), Qt.LeftButton, Qt.NoModifier, cap)
    assert got == []
    g.closePersistentEditor(idx)
    QTest.mouseDClick(g.viewport(), Qt.LeftButton, Qt.NoModifier, thumb)
    assert got == [0]


# ------------------------------------------------------------------ review fixes: nothing typed is lost
def _type(w, text):
    w.edit.setPlainText(text)
    w.edit.document().setModified(True)


def test_typed_text_saved_before_its_image_is_removed(tmp_path):
    m, proxy = _setup(tmp_path)
    w = _open(m, proxy, 1)
    _type(w, "typed before removal")
    m.remove_rows([1])
    QApplication.processEvents()
    assert _txt(tmp_path, 1) == "typed before removal"


def test_typed_text_saved_before_the_list_is_cleared(tmp_path):
    m, proxy = _setup(tmp_path)
    w = _open(m, proxy, 0)
    _type(w, "typed before clear")
    m.clear()
    QApplication.processEvents()
    assert _txt(tmp_path, 0) == "typed before clear"


def _failing(m, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(m, "set_caption", boom)


def test_failed_save_keeps_the_window_on_the_image(tmp_path, monkeypatch):
    m, proxy = _setup(tmp_path)
    errors = []
    w = _open(m, proxy, 0, errors)
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a: QMessageBox.No))
    _failing(m, monkeypatch)
    _type(w, "precious")
    assert w.save_typed() is False
    w.step(1)
    assert _shown(w) == "img0.png"
    assert w.edit.toPlainText() == "precious"
    w.close()
    assert w.isVisible()
    assert w.edit.toPlainText() == "precious"


def test_second_close_after_a_failed_save_asks_before_discarding(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    m, proxy = _setup(tmp_path)
    w = _open(m, proxy, 0, [])
    _failing(m, monkeypatch)
    _type(w, "precious")
    asked = []
    answer = [QMessageBox.No]
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda parent, title, text, *a: asked.append(title) or answer[0]))
    w.close()
    assert w.isVisible() and not asked  # first try: stays, no question
    w.close()
    assert w.isVisible() and asked == ["Discard the typed caption?"]  # said no
    answer[0] = QMessageBox.Yes
    w.close()
    assert not w.isVisible()
    assert _txt(tmp_path, 0) == "one"


def test_successful_save_returns_true(tmp_path):
    m, proxy = _setup(tmp_path)
    w = _open(m, proxy, 0)
    assert w.save_typed() is True  # nothing typed
    _type(w, "x")
    assert w.save_typed() is True


def test_closed_window_stops_listening_to_the_grid(tmp_path, monkeypatch):
    """A closed preview is deleted; later list changes must not reach it (they raised errors in the live test)."""
    from PySide6.QtCore import QEvent
    m, proxy = _setup(tmp_path)
    w = _open(m, proxy, 0)
    w.setAttribute(Qt.WA_DeleteOnClose)
    w.close()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    QApplication.processEvents()
    errors = []
    import traceback

    def hook(kind, value, tb):  # only errors raised in the preview window: other tests' leftovers don't count
        if any("preview_window" in f.filename for f in traceback.extract_tb(tb)):
            errors.append((kind, value))

    monkeypatch.setattr(sys, "excepthook", hook)
    m.set_caption(1, "changed after close")
    m.remove_rows([2])
    proxy.set_filter("all", "two")
    m.clear()
    QApplication.processEvents()
    assert errors == []
