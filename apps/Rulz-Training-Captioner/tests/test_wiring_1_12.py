"""1.12.0 wiring in the main window: the large preview and the Tags and words panel."""
import pytest
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QMenu

from captioner.preview_window import PreviewWindow


def _fill(win, tmp_path, captions=("a cat, a dog", "a dog", "a bird")):
    paths = []
    for i, c in enumerate(captions):
        p = tmp_path / f"w{i}.png"
        img = QImage(20, 20, QImage.Format_RGB32)
        img.fill(QColor("blue"))
        assert img.save(str(p))
        (tmp_path / f"w{i}.txt").write_text(c, encoding="utf-8")
        paths.append(str(p))
    win.model.add_paths(paths)
    QApplication.processEvents()


def test_preview_opens_one_window_and_a_second_replaces_it(win, tmp_path):
    _fill(win, tmp_path)
    win.grid.preview_requested.emit(win.proxy.index(0, 0))
    first = win._preview
    assert isinstance(first, PreviewWindow) and first.isVisible()
    win.grid.preview_requested.emit(win.proxy.index(1, 0))
    assert win._preview is not first
    assert not first.isVisible()
    assert win._preview.path.endswith("w1.png")
    win._preview.close()


def test_preview_save_error_goes_to_log_and_box(win, boxes, tmp_path):
    _fill(win, tmp_path)
    win._save_failed("disk full")
    assert "Save failed" in boxes
    assert "disk full" in win.log_view.toPlainText()


def test_preview_in_context_menu_and_view_menu(win, tmp_path, monkeypatch):
    _fill(win, tmp_path)
    seen = []
    class FakeMenu(QMenu):
        def exec(self, *a):
            seen.append([x.text() for x in self.actions()])

    monkeypatch.setattr("captioner.main_window.QMenu", FakeMenu)
    win.grid.resize(800, 500)
    win.grid.show()
    QApplication.processEvents()
    pos = win.grid.visualRect(win.proxy.index(0, 0)).center()
    win._context_menu(pos)
    assert seen and "Preview" in seen[0]
    view = next(a.menu() for a in win.menuBar().actions() if a.text().replace("&", "") == "View")
    pre = [a for a in view.actions() if a.text() == "Preview"]
    assert len(pre) == 1 and pre[0].shortcut().isEmpty()


def test_terms_dock_is_hidden_and_in_the_view_menu(win):
    assert win.terms_dock.objectName() == "terms_dock"
    assert win.terms_dock.isHidden()
    assert win.terms_dock.widget() is win.terms_panel
    view = next(a.menu() for a in win.menuBar().actions() if a.text().replace("&", "") == "View")
    assert win.terms_dock.toggleViewAction() in view.actions()
    assert win.terms_dock.toggleViewAction().text() == "Tags and words"


def test_term_filter_filters_the_grid_and_clearing_restores_it(win, tmp_path):
    _fill(win, tmp_path)
    win.terms_panel.set_active("a cat")
    assert win.proxy.rowCount() == 1
    assert "showing 1" in win.stats.text()
    win.terms_panel.clear_filter()
    assert win.proxy.rowCount() == 3


def test_caption_change_recounts_when_the_dock_is_open(win, tmp_path, monkeypatch):
    _fill(win, tmp_path)
    win.show()
    win.terms_dock.show()
    win._terms_timer.stop()
    calls = []
    real = win.terms_panel.refresh
    monkeypatch.setattr(win.terms_panel, "refresh", lambda *a, **k: calls.append(1) or real(*a, **k))
    win._terms_timer.timeout.disconnect()
    win._terms_timer.timeout.connect(win.terms_panel.refresh)
    win._terms_timer.setInterval(0)
    win._apply_changes([(2, "a bird, a tree")], "test")
    for _ in range(3):
        QApplication.processEvents()
        if calls:
            break
        import time
        time.sleep(0.02)
    assert calls
    names = [win.terms_panel.model.index(r, 0).data() for r in range(win.terms_panel.model.rowCount())]
    assert "a tree" in names


def test_clear_list_clears_the_term_filter(win, tmp_path):
    _fill(win, tmp_path)
    win.terms_panel.set_active("a dog")
    assert win.proxy.term == "a dog"
    win.clear_list()  # the `boxes` fixture answers Yes
    assert win.proxy.term == "" and win.terms_panel.active == ""
    assert win.model.rowCount() == 0


def test_job_result_does_not_overwrite_typing_in_the_preview(win, tmp_path):
    _fill(win, tmp_path)
    path = win.model.items[0]["path"]
    win.grid.preview_requested.emit(win.proxy.index(0, 0))
    w = win._preview
    w.edit.setPlainText("typed in the preview")
    w.edit.document().setModified(True)
    win.snapshots[path] = win.model.items[0]["caption"]  # as queued
    win._on_captioned(path, "job text")
    assert win.model.items[0]["caption"] == "typed in the preview"
    w.close()
    assert win.model.items[0]["caption"] == "typed in the preview"
    assert (tmp_path / "w0.txt").read_text(encoding="utf-8") == "typed in the preview"


def test_starting_a_job_commits_the_previews_typing(win, tmp_path):
    _fill(win, tmp_path)
    win.grid.preview_requested.emit(win.proxy.index(1, 0))
    w = win._preview
    w.edit.setPlainText("typed")
    w.edit.document().setModified(True)
    win._commit_open_editors()
    assert win.model.items[1]["caption"] == "typed"
    w.close()


def test_remove_selected_keeps_the_previews_typing(win, tmp_path):
    _fill(win, tmp_path)
    win.grid.preview_requested.emit(win.proxy.index(2, 0))
    w = win._preview
    w.edit.setPlainText("typed then removed")
    w.edit.document().setModified(True)
    win.grid.setCurrentIndex(win.proxy.index(2, 0))
    win.grid.selectionModel().select(win.proxy.index(2, 0), win.grid.selectionModel().SelectionFlag.Select)
    win.remove_selected()
    QApplication.processEvents()
    assert (tmp_path / "w2.txt").read_text(encoding="utf-8") == "typed then removed"
