"""Release 3 in the window, in both looks: Mark as checked and its removal, the Not checked filter and the count, one
problem under Needs review, the Sort box, Caption All and Preview in the shown order, the key in Preview, the tick,
Export's "Leave out images not checked", and the marks surviving a restart."""
import os
import sys

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from captioner import config, export, main_window, theme
from captioner.gridview import CaptionEditor
from captioner.model import ADDED, LENGTH, NAME, CheckedRole, load_entries

sys.path.insert(0, os.path.dirname(__file__))
from test_window import _image  # noqa: E402

REFUSAL = "I'm sorry, I can't help with that."


@pytest.fixture(autouse=True)
def app_dir(monkeypatch, tmp_path):
    folder = tmp_path / "appdata"
    folder.mkdir()
    monkeypatch.setattr(config, "APP_DIR", folder)
    monkeypatch.setattr(config, "SETTINGS_FILE", folder / "settings.json")
    monkeypatch.setattr(main_window.MainWindow, "_show_log", lambda self: None)
    theme.set_look(False, 90)
    yield folder
    theme.set_look(False, 90)
    theme.apply(QApplication.instance(), theme.DARK)
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture(params=[False, True], ids=["old", "new"])
def w(win, request):
    win.s.update(token_limit=0, trigger="", folder_settings={}, review_skip="", export={}, flag_words="",
                 banned_words="", required_words="")
    win.trigger.setText("")
    win._apply_review_options()
    if request.param:
        win.switch_look(True)
    yield win
    if win._preview is not None:
        win._preview.close()
    win.model.close_marks()


def add(w, folder, captions):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, caption in captions.items():
        path = folder / f"{name}.png"
        _image(path)
        if caption:
            path.with_suffix(".txt").write_text(caption, encoding="utf-8")
        paths.append(str(path))
    for path in paths:  # one at a time: listed in the order given here, not sorted
        w.model.add_entries(load_entries([path]))
    w.model.recheck()
    return paths


def names(w):
    return [os.path.basename(w.proxy.index(i, 0).data()) for i in range(w.proxy.rowCount())]


def select(w, *prows):
    w.grid.clearSelection()
    for r in prows:
        w.grid.selectionModel().select(w.proxy.index(r, 0), w.grid.selectionModel().SelectionFlag.Select)


def choose_filter(w, mode):
    w.filter_box.setCurrentIndex([m for m, _ in main_window.FILTERS].index(mode))


def sort(w, label):
    w.sort_box.setCurrentIndex([s[0] for s in main_window.SORTS].index(label))


def key(widget, k, mods):
    QApplication.sendEvent(widget, QKeyEvent(QEvent.KeyPress, k, mods))


def shown(widget):
    return not widget.isHidden()


THREE = {"c": "a much longer caption of a red bicycle by a wall", "a": REFUSAL, "b": "a cat"}


def test_mark_and_unmark_with_the_count_and_the_filter(w, tmp_path):
    add(w, tmp_path / "set", dict(THREE, d=""))
    assert "0 of 3 checked" in w.stats.text()
    select(w, 0, 3)  # one with a caption, one without
    w.a_checked.trigger()
    assert w.model.checked(0) and not w.model.checked(3) and "1 of 3 checked" in w.stats.text()
    assert "1 caption(s) marked" in w.statusBar().currentMessage() and "1 left out" in w.statusBar().currentMessage()
    assert w.proxy.index(0, 0).data(CheckedRole) and "Marked as checked" in w.proxy.index(0, 0).data(Qt.ToolTipRole)
    choose_filter(w, "unchecked")
    assert names(w) == ["a.png", "b.png"]
    select(w, 0)
    w.a_checked.trigger()  # flagged too: it leaves this filter and the review
    assert names(w) == ["b.png"] and w.model.review == 0
    choose_filter(w, "all")
    select(w, 0, 1)
    assert w._mark_choices() == (False, True)
    w.a_unchecked.trigger()
    assert w.model.checked_count() == 0 and w.model.review == 1


def test_the_shortcuts_are_free(w):
    used = {}
    for a in w.all_actions():
        if not a.shortcut().isEmpty():
            used.setdefault(a.shortcut().toString(), []).append(a.text())
    assert used["Ctrl+M"] == ["Mark as checked"] and used["Ctrl+Shift+M"] == ["Remove checked mark"]


def test_a_failed_save_marks_nothing(w, tmp_path, monkeypatch):
    add(w, tmp_path / "set", {"a": "a cat", "b": "a dog"})
    select(w, 0, 1)
    monkeypatch.setattr(w, "_save_open_editors", lambda failed=None: False)
    w.mark_checked()
    assert w.model.checked_count() == 0 and "could not be saved" in w.statusBar().currentMessage()


def test_typed_text_that_cannot_be_saved_in_preview_is_not_marked(w, tmp_path, monkeypatch):
    add(w, tmp_path / "set", {"a": "a cat", "b": "a dog"})
    w._open_preview(w.proxy.index(0, 0))
    pv = w._preview
    pv.edit.setPlainText("a black cat")
    pv.edit.document().setModified(True)

    def fail(*a):
        raise RuntimeError("the disk is full")
    monkeypatch.setattr(w.model, "setData", fail)
    pv.check_and_next()
    assert w.model.checked_count() == 0 and pv.path.endswith("a.png") and pv.edit.toPlainText() == "a black cat"
    pv.edit.document().setModified(False)


@pytest.mark.parametrize("from_box", [True, False])
def test_preview_key_saves_marks_and_goes_on_in_shown_order(w, tmp_path, from_box):
    paths = add(w, tmp_path / "set", THREE)
    sort(w, "Folder and name")
    choose_filter(w, "unchecked")  # each marked image leaves the grid
    w._open_preview(w.proxy.index(0, 0))
    pv = w._preview
    assert pv.path == paths[1]
    pv.edit.setPlainText("a fixed caption")
    pv.edit.document().setModified(True)
    for expected in (paths[2], paths[0]):
        key(pv.edit if from_box else pv, Qt.Key_Return, Qt.ControlModifier | Qt.ShiftModifier)
        QApplication.processEvents()
        assert pv.path == expected
    assert w.model.checked_count() == 2 and w.model.items[1]["caption"] == "a fixed caption"
    pv.check_and_next()  # the last one
    assert w.model.checked_count() == 3


def test_preview_says_checked_and_why_not(w, tmp_path):
    add(w, tmp_path / "set", {"a": "", "b": "a dog"})
    w._open_preview(w.proxy.index(0, 0))
    pv = w._preview
    pv.check_and_next()
    assert "no caption" in pv.marked.text() and shown(pv.marked) and pv.path.endswith("a.png")
    pv.step(1)
    assert pv.marked.isHidden()
    pv.check_and_next()  # the last image stays
    assert pv.marked.text() == "Marked as checked" and shown(pv.marked)


def test_one_problem_under_needs_review(w, tmp_path):
    add(w, tmp_path / "set", {"a": REFUSAL, "b": "a cat", "c": "Here is a caption: a dog."})
    assert w.reason_box.isHidden()
    choose_filter(w, "review")
    box = w.reason_box
    assert shown(box) and box.itemText(0) == f"All problems ({w.model.review})"
    codes = [box.itemData(i) for i in range(1, box.count())]
    assert codes == list(w.model.problems)
    box.setCurrentIndex(box.findData("refusal"))
    assert names(w) == ["a.png"] and box.currentText() == "Refusal (1)"
    select(w, 0)
    w.mark_checked()  # nothing is left of that problem: back to all of them
    assert w.proxy.reason == "" and names(w) == ["c.png"] and box.currentIndex() == 0
    choose_filter(w, "all")
    assert box.isHidden()


def test_sort_and_sort_again(w, tmp_path):
    paths = add(w, tmp_path / "set", THREE)
    assert w.sort_again_btn.isHidden()
    sort(w, "Folder and name")
    assert names(w) == ["a.png", "b.png", "c.png"] and shown(w.sort_again_btn) and w.proxy.order == NAME
    sort(w, "Caption length")
    assert names(w) == ["b.png", "a.png", "c.png"]
    sort(w, "Caption length, longest first")
    assert names(w) == ["c.png", "a.png", "b.png"] and w.proxy.order == LENGTH and w.proxy.reverse
    w.model.set_caption(w.model.index_of[paths[2]], "x" * 200)
    assert names(w)[-1] == "b.png"  # cards don't jump
    w.sort_again_btn.click()
    assert names(w)[0] == "b.png"
    sort(w, "Problem")
    assert names(w)[0] == "a.png"
    sort(w, "As added")
    assert names(w) == ["c.png", "a.png", "b.png"] and w.sort_again_btn.isHidden() and w.proxy.order == ADDED


def test_a_big_selection_survives_a_sort(w, tmp_path, monkeypatch):
    add(w, tmp_path / "set", THREE)
    monkeypatch.setattr(main_window, "BIG_SELECTION", 1)
    select(w, 0, 2)  # c and b
    sort(w, "Folder and name")
    assert [w.model.items[r]["path"][-5] for r in w._selected_rows()] == ["c", "b"]


def test_captioning_follows_the_shown_order(w, tmp_path):
    add(w, tmp_path / "set", THREE)
    sort(w, "Folder and name")
    rows = w._job_rows("all", dict(w.s, skip_existing=False, revise_existing=False))
    assert [w.model.items[r]["path"][-5] for r in rows] == ["a", "b", "c"]
    select(w, 2, 0)
    assert [w.model.items[r]["path"][-5] for r in w._job_rows("selected", w.s)] == ["a", "c"]


def test_the_view_controls_survive_a_look_switch(w, tmp_path):
    add(w, tmp_path / "set", THREE)
    sort(w, "Folder and name")
    choose_filter(w, "review")
    for new in (not theme.NEW, not theme.NEW):
        w.switch_look(new)
        assert not w.sort_box.isHidden() and not w.sort_again_btn.isHidden() and not w.reason_box.isHidden()
        assert w.sort_box.window() is w and w.reason_box.window() is w
        assert names(w) == ["a.png"]


def test_the_buttons_of_the_new_look(w, tmp_path):
    if not theme.NEW:
        pytest.skip("new look only")
    add(w, tmp_path / "set", THREE)
    f = w.frame
    assert f.chip["unchecked"][0].text() == "Not checked  3"
    select(w, 0)
    f._selection_changed()
    mark, unmark = f.sel_buttons["checked"], f.sel_buttons["unchecked"]
    assert shown(mark) and unmark.isHidden()
    mark.click()
    assert mark.isHidden() and shown(unmark) and f.chip["unchecked"][0].text() == "Not checked  2"
    unmark.click()
    assert w.model.checked_count() == 0 and shown(mark)


def test_the_context_menu_and_the_tick(w, tmp_path):
    add(w, tmp_path / "set", {"a": "a cat"})
    w.resize(1400, 900)
    before = w.grid.viewport().grab().toImage()
    select(w, 0)
    assert w._mark_choices() == (True, False)
    w.mark_checked()
    w.grid.clearSelection()
    assert w.grid.viewport().grab().toImage() != before


def test_export_can_leave_out_what_is_not_checked(w, tmp_path):
    paths = add(w, tmp_path / "set", THREE)
    select(w, 0)
    w.mark_checked()
    w.export_dataset()
    d = w._export_dlg
    box = d.unchecked_box
    assert shown(box) and not box.isChecked() and box.text() == "Leave out images not checked (2)"
    assert d.plan.count == 3
    box.setChecked(True)
    assert [f[0] for f in d.plan.files] == [paths[0]] and "2 not checked" in d.summary.text()
    d.parent_box.setText(str(tmp_path / "out"))
    d.start()
    d.worker.wait()
    QApplication.processEvents()
    assert w.s["export"]["leave_out_unchecked"] is True
    d.close()
    w.export_dataset()
    assert w._export_dlg.unchecked_box.isChecked()
    w._export_dlg.close()


def test_build_plan_keeps_list_order_and_counts(tmp_path):
    items = [("/s/a.png", "x", False), ("/s/b.png", "", False), ("/s/c.png", "y", True), ("/s/d.png", "z", False)]
    plan = export.build_plan(items, checked={"/s/d.png", "/s/a.png"})
    assert [f[0] for f in plan.files] == ["/s/a.png", "/s/d.png"]
    assert (plan.left_nocaption, plan.left_unchecked) == (1, 1)
    assert export.count_unchecked(items, {"/s/a.png"}) == 2


def test_marks_survive_a_restart_and_close_writes_them(w, tmp_path, boxes):
    paths = add(w, tmp_path / "set", {"a": "a cat", "b": "a dog"})
    select(w, 0)
    w.mark_checked()
    w.close()  # closeEvent writes the marks
    assert not w.model._marks_open
    other = main_window.MainWindow()
    try:
        other.model.add_entries(load_entries(paths))
        QApplication.processEvents()
        assert other.model.checked(0) and not other.model.checked(1)
    finally:
        other.model.close_marks()
        other.deleteLater()


def test_a_marks_problem_reaches_the_log_and_the_status_bar(w):
    w.model.marks_problem.emit("The review marks can't be saved.")
    QApplication.processEvents()
    assert "can't be saved" in w.log_view.toPlainText() and "can't be saved" in w.statusBar().currentMessage()


def test_an_open_caption_box_is_saved_before_marking(w, tmp_path):
    add(w, tmp_path / "set", {"a": "a cat"})
    select(w, 0)
    w.grid.edit(w.proxy.index(0, 0))
    editor = w.grid.viewport().findChildren(CaptionEditor)[0]
    editor.setPlainText("a grey cat")
    editor.document().setModified(True)
    w.mark_checked()
    assert w.model.items[0]["caption"] == "a grey cat" and w.model.checked(0)


def test_the_problem_box_shows_what_the_grid_is_filtered_by_while_the_check_lags(w, tmp_path):
    good = "a man standing in a green park with a dog near the tall old tree"
    add(w, tmp_path, {"a": "I'm sorry, I can't help with that.", "b": f"```{good} one```", "c": f"{good} two"})
    w.model.recheck()
    choose_filter(w, "review")
    w.model.set_caption(2, "I cannot assist with that request.")  # a run's caption: not looked at yet
    w.reason_box.setCurrentIndex(w.reason_box.findData("markup"))
    assert w.proxy.reason == w.reason_box.currentData() == "markup" and w.proxy.rowCount() == 1


def test_a_held_key_marks_one_image_only(w, tmp_path):
    add(w, tmp_path, {"a": "one", "b": "two", "c": "three"})
    w._open_preview(w.proxy.index(0, 0))
    for held in (False, True, True):
        QApplication.sendEvent(w._preview, QKeyEvent(QEvent.KeyPress, Qt.Key_Return,
                                                     Qt.ControlModifier | Qt.ShiftModifier, "", held))
    assert w.model.checked_count() == 1
