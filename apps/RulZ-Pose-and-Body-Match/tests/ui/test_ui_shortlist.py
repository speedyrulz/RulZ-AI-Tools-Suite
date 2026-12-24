"""The shortlist: pin, hide and "used" marks on results, the Pinned and Hidden chips, several
results selected at once and "Save N copies". The real window with the fake engine, offscreen."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QItemSelectionModel, QPoint, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu

from posematch.engine.fake import make_fake_image
from posematch.library import marks as marks_module
from posematch.library.datadir import MARKS_LOCK_NAME, MARKS_NAME
from posematch.library.lock import DataLock
from posematch.library.marks import Mark, Marks
from posematch.library.rank import RankedEntry, RankResult
from posematch.ui import handover, results, shortlist
from posematch.ui import settings as settings_module
from qtutil import pump, settle
from test_ui_flow import analyse, build, create_library, search, windows  # noqa: F401 - fixtures

NAMES = ("p30", "m60", "p90", "p60", "right")  # "right" raises the other arm: a mirrored match


@pytest.fixture
def ready(qapp, tmp_path, build):  # noqa: F811
    window = build()
    folder = tmp_path / "refs"
    for name, yaw, kw in (("p30", 30, {"raised_arm": True}), ("m60", -60, {"raised_arm": True}),
                          ("p90", 90, {"raised_arm": True}), ("p60", 60, {"raised_arm": True}),
                          ("right", -30, {"raised_right_arm": True})):
        make_fake_image(folder / f"{name}.png", yaw, **kw)
    create_library(qapp, window, folder)
    analyse(qapp, window)
    window.ranked_seen = []
    window.host.ranked.connect(lambda _token, result: window.ranked_seen.append(result))
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30, raised_arm=True))
    settle(qapp, 0.05)
    return window


# -- helpers ----------------------------------------------------------------------------------
def names(window) -> list[str]:
    return [Path(e.path).stem for e in window.results.model.entries()]


def row_of(window, name: str) -> int:
    return names(window).index(name)


def entry(window, name: str) -> RankedEntry:
    return next(e for e in window.results._result.ranked if Path(e.path).stem == name)


def mark_of(window, name: str) -> Mark:
    return window.shortlist.store.marks.get(entry(window, name).key)


def on_disk(window) -> dict[str, dict]:
    path = window.data_dir / MARKS_NAME
    if not path.exists():
        return {}
    files = json.loads(path.read_text(encoding="utf-8"))["files"]
    return {Path(key).stem.lower(): value for key, value in files.items()}


def saved(qapp, window) -> None:
    """Wait until every mark asked for is written and shown."""
    pump(qapp, lambda: not window.shortlist.store.busy, what="the marks")


def select(window, *which: str, current: str | None = None) -> None:
    grid, model = window.results.grid, window.results.model
    selection = grid.selectionModel()
    selection.clearSelection()
    for name in which:
        selection.select(model.index(row_of(window, name), 0), QItemSelectionModel.SelectionFlag.Select)
    name = current or (which[0] if which else None)
    if name:
        index = model.index(row_of(window, name), 0)
        selection.setCurrentIndex(index, QItemSelectionModel.SelectionFlag.NoUpdate)


def tooltip(window, name: str) -> str:
    return window.results.model.index(row_of(window, name)).data(Qt.ItemDataRole.ToolTipRole)


def selected(window) -> set[str]:
    return {Path(e.path).stem for e in window.results.selected_entries()}


def centre(window, name: str) -> QPoint:
    grid = window.results.grid
    grid.scrollTo(window.results.model.index(row_of(window, name), 0))
    return grid.visualRect(window.results.model.index(row_of(window, name), 0)).center()


def click(window, name: str, modifiers=Qt.KeyboardModifier.NoModifier) -> None:
    where = centre(window, name)
    QTest.mouseClick(window.results.grid.viewport(), Qt.MouseButton.LeftButton, modifiers, where)


def press_key(window, key, modifiers=Qt.KeyboardModifier.NoModifier) -> None:
    window.results.grid.setFocus()
    QTest.keyClick(window.results.grid, key, modifiers)


def right_click(window, name: str, monkeypatch) -> QMenu:
    """The menu a right-click on the tile would show."""
    shown = []
    monkeypatch.setattr(results.QMenu, "popup", lambda menu, pos: shown.append(menu))
    window.results._on_context_menu(centre(window, name))
    assert shown
    return shown[-1]


def texts(menu: QMenu) -> list[str]:
    return [a.text().split("\t")[0] for a in menu.actions() if not a.isSeparator()]


def action(menu: QMenu, start: str):
    return next(a for a in menu.actions() if a.text().startswith(start))


def note(window) -> str:
    return window.note.toolTip()


def noted(qapp, window, start: str) -> str:
    pump(qapp, lambda: note(window).startswith(start), what=f"the note {start!r}, not {note(window)!r}")
    return note(window)


def chips(window) -> dict[str, int]:
    return {key: chip.count() for key, chip in window.results._chips.items()}


def rescored(qapp, window, change) -> None:
    before = len(window.ranked_seen)
    change()
    pump(qapp, lambda: len(window.ranked_seen) > before, what="the new ranking")
    settle(qapp, 0.05)


class Held:
    """marks.lock held as another window would hold it."""

    def __init__(self, data_dir: Path) -> None:
        self.lock = DataLock(data_dir)
        self.lock.path = data_dir / MARKS_LOCK_NAME
        self.lock.acquire()

    def release(self) -> None:
        self.lock.release()


# -- nothing marked ---------------------------------------------------------------------------
def test_without_marks_nothing_is_added_but_the_two_menu_entries(qapp, ready, monkeypatch):
    window = ready
    assert list(chips(window)) == ["matches"] and "hidden" not in window.results.summary_text()
    assert window.results.model.data(window.results.model.index(0), results.MarkRole) is None
    assert "\n" not in window.results.model.index(0).data(Qt.ItemDataRole.ToolTipRole)
    click(window, "p30")
    assert selected(window) == {"p30"}
    menu = texts(right_click(window, "p30", monkeypatch))
    assert menu == ["Copy image", "Copy path", "Open folder", "Save copy to another folder…",
                    "Pin", "Hide", "Pose skeleton"]
    assert not (window.data_dir / MARKS_NAME).exists()


# -- pin and hide -----------------------------------------------------------------------------
def test_p_pins_and_unpins_and_the_pinned_chip_shows_the_tile(qapp, ready):
    window = ready
    order = names(window)
    select(window, "m60")
    press_key(window, Qt.Key.Key_P)
    saved(qapp, window)
    assert mark_of(window, "m60").pinned and on_disk(window) == {"m60": {"pinned": True}}
    assert names(window) == order  # it stays at its place
    assert chips(window) == {"matches": 5, "pinned": 1}
    assert tooltip(window, "m60").endswith("\nPinned")
    assert selected(window) == {"m60"}

    window.results.select_group("pinned")
    assert names(window) == ["m60"] and window.results.stack.currentIndex() == 1
    assert window.results.summary_text().startswith("5 shown of 5 scored ·")  # about the matches
    assert chips(window)["matches"] == 5

    select(window, "m60")
    press_key(window, Qt.Key.Key_P)  # the last one unmarked: back to Matches
    saved(qapp, window)
    assert chips(window) == {"matches": 5} and names(window) == order
    assert window.results._chips["matches"].isChecked() and on_disk(window) == {}


def test_h_hides_and_show_again_brings_back(qapp, ready, monkeypatch):
    window = ready
    order = names(window)
    select(window, "p90", "m60")
    press_key(window, Qt.Key.Key_H)
    saved(qapp, window)
    assert names(window) == [n for n in order if n not in ("p90", "m60")]
    assert chips(window) == {"matches": 3, "hidden": 2}
    assert window.results.summary_text().startswith("3 shown of 5 scored · 2 hidden ·")
    assert not selected(window) & {"p90", "m60"} and len(selected(window)) == 1  # the next one

    window.results.select_group("hidden")
    assert names(window) == [n for n in order if n in ("p90", "m60")]  # best first
    menu = right_click(window, "p90", monkeypatch)
    assert "Show again" in texts(menu) and "Hide" not in texts(menu)
    action(menu, "Show again").trigger()
    saved(qapp, window)
    assert names(window) == ["m60"] and chips(window) == {"matches": 4, "hidden": 1}
    select(window, "m60")
    press_key(window, Qt.Key.Key_H)
    saved(qapp, window)
    assert names(window) == order and chips(window) == {"matches": 5}
    assert "hidden" not in window.results.summary_text()


def test_a_hidden_current_tile_leaves_the_arrow_keys_at_its_place(qapp, ready):
    window = ready
    second = names(window)[1]
    select(window, second)
    press_key(window, Qt.Key.Key_H)
    saved(qapp, window)
    assert window.results.grid.currentIndex().row() == 1 and selected(window) == {names(window)[1]}
    third, fourth = names(window)[1:3]
    press_key(window, Qt.Key.Key_H)  # one after the other
    saved(qapp, window)
    assert third not in names(window) and selected(window) == {fourth}
    press_key(window, Qt.Key.Key_Right)
    assert selected(window) == {names(window)[2]}


def test_a_held_key_and_a_key_with_shift_mark_nothing_more(qapp, ready):
    window = ready
    select(window, "p30")
    press_key(window, Qt.Key.Key_P, Qt.KeyboardModifier.ShiftModifier)
    press_key(window, Qt.Key.Key_H, Qt.KeyboardModifier.ShiftModifier)
    assert not window.shortlist.store.busy
    select(window, "p30")  # (a letter with Shift goes to a file of that name, as before)
    grid = window.results.grid
    for repeat in (False, True, True):
        qapp.sendEvent(grid, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_P, Qt.KeyboardModifier.NoModifier,
                                       "p", repeat))
    saved(qapp, window)
    assert mark_of(window, "p30").pinned


def test_a_mark_keeps_the_scroll_position(qapp, ready):
    window = ready
    window.resize(700, 420)
    settle(qapp, 0.1)
    grid = window.results.grid
    bar = grid.verticalScrollBar()
    assert bar.maximum() > 50
    first, last = names(window)[0], names(window)[-1]
    select(window, first)
    bar.setValue(bar.maximum() - 5)  # the current tile is out of sight
    value = bar.value()
    window.shortlist.set_mark([entry(window, last).key], "hidden", True)
    saved(qapp, window)
    assert last not in names(window) and bar.value() == min(value, bar.maximum())
    window.results.select_group("hidden")
    assert bar.value() == 0


def test_marked_chips_show_whatever_the_options_say(qapp, ready):
    window = ready
    select(window, "m60")
    press_key(window, Qt.Key.Key_P)
    select(window, "p90")
    press_key(window, Qt.Key.Key_H)
    saved(qapp, window)
    window.controls.min_score_spin.setValue(100)
    window.controls.search.set_expanded(True)
    pump(qapp, lambda: "m60" not in names(window), what="the filter")
    assert chips(window) == {"matches": len(names(window)), "pinned": 1, "hidden": 1}
    window.results.select_group("pinned")
    assert names(window) == ["m60"]
    window.results.select_group("hidden")
    assert names(window) == ["p90"]
    window.results.set_filters(window.controls.view_filters(), 1)  # Show top
    assert names(window) == ["p90"]
    rescored(qapp, window, lambda: window.controls.pose_slider.setValue(80))
    assert names(window) == ["p90"] and window.results._chips["hidden"].isChecked()


def test_hidden_counts_in_no_facing_group(qapp, ready):
    window = ready
    window.controls.search.set_expanded(True)
    seen = []
    window.results.facing_counts_changed.connect(seen.append)
    before = dict(window.results._counts)
    select(window, "p90")
    press_key(window, Qt.Key.Key_H)
    saved(qapp, window)
    assert sum(seen[-1].values()) == sum(before.values()) - 1
    assert not window.results._filters.narrows


def test_every_match_hidden_is_said(qapp, ready):
    window = ready
    press_key(window, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    assert selected(window) == set(NAMES)
    press_key(window, Qt.Key.Key_H)
    saved(qapp, window)
    assert names(window) == [] and window.results.empty.text() == results.ALL_HIDDEN
    assert chips(window) == {"matches": 0, "hidden": 5} and window.results.chip_widget.isVisibleTo(window)
    window.results.select_group("hidden")
    assert window.results.stack.currentIndex() == 1 and len(names(window)) == 5


def test_a_mixed_selection_is_pinned_first_and_unpinned_only_when_all_are(qapp, ready):
    window = ready
    select(window, "p30")
    press_key(window, Qt.Key.Key_P)
    saved(qapp, window)
    select(window, "p30", "m60")
    press_key(window, Qt.Key.Key_P)
    saved(qapp, window)
    assert mark_of(window, "p30").pinned and mark_of(window, "m60").pinned
    select(window, "p30", "m60")
    press_key(window, Qt.Key.Key_P)
    saved(qapp, window)
    assert not mark_of(window, "p30").pinned and not mark_of(window, "m60").pinned


def test_the_keys_need_the_grid_and_a_selection(qapp, ready):
    window = ready
    window.results.grid.selectionModel().clearSelection()
    press_key(window, Qt.Key.Key_P)
    press_key(window, Qt.Key.Key_H)
    select(window, "p30")
    other = window.controls.pose_slider
    other.setFocus()
    QTest.keyClick(other, Qt.Key.Key_P)
    QTest.keyClick(other, Qt.Key.Key_H)
    press_key(window, Qt.Key.Key_P, Qt.KeyboardModifier.ControlModifier)
    assert not window.shortlist.store.busy and not (window.data_dir / MARKS_NAME).exists()


def test_two_quick_presses_pin_and_unpin_while_another_window_holds_the_lock(qapp, ready):
    window = ready
    held = Held(window.data_dir)
    try:
        select(window, "p30")
        press_key(window, Qt.Key.Key_P)  # returns at once: the write is not on the UI thread
        press_key(window, Qt.Key.Key_P)
        assert window.shortlist.store.busy and not mark_of(window, "p30").pinned  # not saved: not shown
    finally:
        held.release()
    saved(qapp, window)
    assert not mark_of(window, "p30").pinned and on_disk(window) == {}


def test_a_mark_that_cannot_be_saved_is_said_and_not_shown(qapp, ready, monkeypatch):
    window = ready
    monkeypatch.setattr("posematch.library.marks._LOCK_WAIT_S", 0.05)
    held = Held(window.data_dir)
    try:
        select(window, "p30")
        press_key(window, Qt.Key.Key_P)
        saved(qapp, window)
    finally:
        held.release()
    assert note(window).startswith("The mark was not saved:") and window.note.token() == "danger-text"
    assert not mark_of(window, "p30").pinned and chips(window) == {"matches": 5}
    assert "Pin" in texts(right_click(window, "p30", monkeypatch))


def test_closing_right_after_a_click_keeps_the_mark(qapp, ready):
    window = ready
    held = Held(window.data_dir)
    release = threading.Timer(0.3, held.release)
    select(window, "p30")
    press_key(window, Qt.Key.Key_P)
    release.start()
    window.close()
    release.join()
    assert on_disk(window) == {"p30": {"pinned": True}}


def test_marks_of_another_window_are_read_when_this_one_is_active_again(qapp, ready, monkeypatch):
    window = ready
    loads = []
    load = Marks.load.__func__
    monkeypatch.setattr(shortlist.Marks, "load", classmethod(lambda cls, d: loads.append(1) or load(cls, d)))
    window.shortlist.window_activated()
    saved(qapp, window)
    assert loads == []  # nothing written: nothing read
    Marks(window.data_dir).change([entry(window, "p90").key], hidden=True)
    monkeypatch.setattr(window, "isActiveWindow", lambda: True)
    qapp.sendEvent(window, QEvent(QEvent.Type.ActivationChange))
    saved(qapp, window)
    assert loads == [1] and "p90" not in names(window)
    window.shortlist.window_activated()
    saved(qapp, window)
    assert loads == [1]


def test_marks_that_could_not_be_read_are_read_later(qapp, ready, build, monkeypatch):  # noqa: F811
    window = ready
    key = entry(window, "p90").key
    window.close()
    Marks(window.data_dir).change([key], pinned=True)
    read = marks_module._read

    def held(*_args, **_kwargs):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(marks_module, "_read", held)
    again = build()
    store = again.shortlist.store
    assert len(store.marks) == 0 and any("could not be read" in w for w in again.warnings)
    saved(qapp, again)  # a look of its own, when it was shown
    monkeypatch.setattr(marks_module, "_read", read)
    again.shortlist.window_activated()
    saved(qapp, again)
    assert store.marks.get(key).pinned
    # and marks already shown stay when a later read fails
    Marks(window.data_dir).change([key], used=True)
    monkeypatch.setattr(marks_module, "_read", held)
    again.shortlist.window_activated()
    saved(qapp, again)
    assert store.marks.get(key) == Mark(pinned=True)
    monkeypatch.setattr(marks_module, "_read", read)
    again.shortlist.window_activated()
    saved(qapp, again)
    assert store.marks.get(key) == Mark(pinned=True, used=True)


def test_marks_are_read_at_start_and_a_damaged_file_warns(qapp, tmp_path, build):  # noqa: F811
    data = tmp_path / "data"
    data.mkdir()
    (data / MARKS_NAME).write_text("{oops", encoding="utf-8")
    window = build()
    assert any(MARKS_NAME in w and "damaged" in w for w in window.warnings)
    assert len(window.shortlist.store.marks) == 0
    assert list(data.glob(f"{MARKS_NAME}.corrupt-*"))


def test_marks_survive_a_new_start(qapp, ready, build):  # noqa: F811
    window = ready
    select(window, "p90")
    press_key(window, Qt.Key.Key_H)
    saved(qapp, window)
    window.close()
    again = build()
    assert len(again.shortlist.store.marks.keys("hidden")) == 1
    assert again.results.model.marks is again.shortlist.store.marks


# -- used -------------------------------------------------------------------------------------
def test_copying_the_image_marks_it_used_but_the_path_and_the_skeleton_do_not(qapp, ready, monkeypatch):
    window = ready
    menu = right_click(window, "p30", monkeypatch)
    action(menu, "Copy path").trigger()
    skeleton = action(menu, "Pose skeleton").menu()
    action(skeleton, "Copy pose skeleton").trigger()
    noted(qapp, window, "Copied the pose skeleton")
    assert not window.shortlist.store.busy and mark_of(window, "p30") == Mark()

    action(menu, "Copy image").trigger()
    noted(qapp, window, "Copied the image")
    saved(qapp, window)
    assert mark_of(window, "p30").used and on_disk(window) == {"p30": {"used": True}}
    assert tooltip(window, "p30").endswith("\nUsed")


def test_saving_marks_used_and_a_failed_save_does_not(qapp, ready, monkeypatch, tmp_path):
    window = ready
    window.settings.save_to_dir = str(tmp_path / "gone")
    (tmp_path / "gone").mkdir()
    menu = right_click(window, "p30", monkeypatch)
    (tmp_path / "gone").rmdir()
    action(menu, "Save copy to gone").trigger()
    noted(qapp, window, handover.NO_FOLDER)
    assert not window.shortlist.store.busy and not mark_of(window, "p30").used

    out = tmp_path / "out"
    out.mkdir()
    window.settings.save_to_dir = str(out)
    action(right_click(window, "p30", monkeypatch), "Save copy to out").trigger()
    noted(qapp, window, "Saved as p30.png")
    saved(qapp, window)
    assert mark_of(window, "p30").used


def test_a_save_that_the_close_waits_for_is_marked_used(qapp, ready, monkeypatch, tmp_path):
    window = ready
    window.settings.save_to_dir = str(tmp_path)
    action(right_click(window, "p30", monkeypatch), "Save copy to ").trigger()
    window.close()  # no event loop turn between the click and the close
    assert on_disk(window) == {"p30": {"used": True}}


@pytest.mark.parametrize("answer, used",
                         [(Qt.DropAction.CopyAction, True), (Qt.DropAction.IgnoreAction, False)])
def test_a_drag_counts_when_it_was_dropped(qapp, ready, monkeypatch, answer, used):
    window = ready
    monkeypatch.setattr(results.QDrag, "exec", lambda self, *args: answer)
    window.results._on_drag_wanted(window.results.model.index(row_of(window, "p30"), 0))
    saved(qapp, window)
    assert mark_of(window, "p30").used is used
    assert not entry(window, "p90").mirrored  # (a flipped drag waits for its copy)
    window.open_compare(entry(window, "p90"))
    window.compare._start_drag()
    saved(qapp, window)
    assert mark_of(window, "p90").used is used


def test_the_compare_view_copies_pins_and_hides_and_stays_open(qapp, ready, monkeypatch):
    window = ready
    window.open_compare(entry(window, "p30"))
    compare = window.compare
    assert compare.hand_over("copy")
    pump(qapp, lambda: compare.status_note.text() == "Copied the image", what="the copy")
    saved(qapp, window)
    assert mark_of(window, "p30").used

    def menu() -> QMenu:
        made = QMenu(compare)
        compare.context_menu_requested.emit(compare.current_entry(), compare.is_flipped(), made)
        return made

    assert "Clear all used marks" not in texts(menu())
    assert "\t" not in action(menu(), "Pin").text()  # the keys are the grid's
    action(menu(), "Pin").trigger()
    saved(qapp, window)
    assert mark_of(window, "p30").pinned and "Unpin" in texts(menu())
    action(menu(), "Hide").trigger()
    saved(qapp, window)
    assert mark_of(window, "p30") == Mark(hidden=True, used=True) and "p30" not in names(window)
    assert compare.isVisible() and Path(compare.current_entry().path).stem == "p30"
    rescored(qapp, window, lambda: window.controls.pose_slider.setValue(80))
    assert compare.isVisible() and Path(compare.current_entry().path).stem == "p30"


def test_clear_used_mark_and_clear_all(qapp, ready, monkeypatch):
    window = ready
    keys = [entry(window, n).key for n in ("p30", "m60", "p90")]
    window.shortlist.mark_used(keys)
    saved(qapp, window)
    action(right_click(window, "p30", monkeypatch), "Clear used mark").trigger()
    saved(qapp, window)
    assert not mark_of(window, "p30").used and mark_of(window, "m60").used
    action(right_click(window, "p30", monkeypatch), "Clear all used marks").trigger()
    saved(qapp, window)
    assert note(window) == "Cleared 2 used marks." and on_disk(window) == {}
    assert "Clear all used marks" not in texts(right_click(window, "p30", monkeypatch))


# -- the selection ----------------------------------------------------------------------------
def test_click_ctrl_click_and_shift_click_select(qapp, ready):
    window = ready
    order = names(window)
    click(window, order[0])
    assert selected(window) == {order[0]}
    click(window, order[2], Qt.KeyboardModifier.ControlModifier)
    assert selected(window) == {order[0], order[2]}
    click(window, order[1])
    click(window, order[3], Qt.KeyboardModifier.ShiftModifier)
    assert selected(window) == set(order[1:4])


def test_the_selection_survives_filters_and_a_new_ranking(qapp, ready):
    window = ready
    select(window, "p30", "m60", "p90", current="m60")
    rescored(qapp, window, lambda: window.controls.pose_slider.setValue(80))
    assert selected(window) == {"p30", "m60", "p90"}
    assert Path(window.results.grid.currentIndex().data(results.EntryRole).path).stem == "m60"
    low = entry(window, "p30").total - 0.001  # only p30 (and its equals) pass
    window.results.set_filters(low, 200)
    assert selected(window) == {"p30"} and not window.results.grid.currentIndex().isValid()


def test_a_selection_without_a_current_tile_survives_too(qapp):
    panel = results.ResultsPanel()
    entries = [RankedEntry(f"/r/{i}.png", f"k{i}", 90.0, 90.0, 90.0, 0.0, False, 10, False, None, None, 1,
                           None) for i in range(3000)]
    panel.set_result(RankResult("L", "fake-v1", {}, 3000, 3000, 0.0, ranked=entries))
    panel.set_filters(0, 3000)
    selection = panel.grid.selectionModel()
    for row in (1, 2, 3, 500, 2999):
        selection.select(panel.model.index(row, 0), QItemSelectionModel.SelectionFlag.Select)
    panel.set_filters(0, 2500)
    assert [e.path for e in panel.selected_entries()] == [f"/r/{i}.png" for i in (1, 2, 3, 500)]
    panel.deleteLater()


def test_a_new_input_clears_the_selection(qapp, ready, tmp_path):
    window = ready
    select(window, "p30", "m60")
    search(qapp, window, make_fake_image(tmp_path / "other.png", -60, raised_arm=True))
    assert selected(window) == set()


def test_pressing_a_selected_tile_to_drag_keeps_the_selection(qapp, ready, monkeypatch):
    window = ready
    dragged = []
    monkeypatch.setattr(results.QDrag, "exec",
                        lambda self, *args: dragged.append(self.mimeData()) or Qt.DropAction.IgnoreAction)
    select(window, "p30", "m60", "p90", current="p30")
    view = window.results.grid.viewport()
    start = centre(window, "m60")
    QTest.mousePress(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    assert selected(window) == {"p30", "m60", "p90"}
    QTest.mouseMove(view, start + QPoint(30, 0))  # one move: a real drag keeps the mouse until the drop
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start + QPoint(30, 0))
    assert len(dragged) == 1 and [Path(u.toLocalFile()).stem for u in dragged[0].urls()] == ["m60"]
    assert selected(window) == {"p30", "m60", "p90"}


def test_enter_still_opens_the_current_tile(qapp, ready):
    window = ready
    select(window, "p30", "m60", current="m60")
    press_key(window, Qt.Key.Key_Return)
    assert Path(window.compare.current_entry().path).stem == "m60"


# -- the menu of several ----------------------------------------------------------------------
def test_right_click_outside_the_selection_takes_that_tile_alone(qapp, ready, monkeypatch):
    window = ready
    select(window, "p30", "m60")
    menu = right_click(window, "p90", monkeypatch)
    assert selected(window) == {"p90"} and "Copy image" in texts(menu)


def test_the_menu_inside_a_selection_is_for_all_of_them(qapp, ready, monkeypatch, tmp_path):
    window = ready
    assert [entry(window, n).mirrored for n in ("p30", "p90", "right")] == [False, False, True]
    select(window, "p30", "p90", "right")
    view = window.results.grid.viewport()
    QTest.mousePress(view, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, centre(window, "p90"))
    QTest.mouseRelease(view, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier,
                       centre(window, "p90"))
    assert selected(window) == {"p30", "p90", "right"}
    menu = right_click(window, "p90", monkeypatch)
    assert texts(menu) == ["Save 3 copies (1 flipped) to another folder…", "Save mirrored ones flipped",
                           "Pin 3", "Hide 3"]
    assert action(menu, "Pin 3").text() == "Pin 3\tP" and action(menu, "Hide 3").text() == "Hide 3\tH"
    assert action(menu, "Save mirrored").isChecked()
    action(menu, "Save mirrored").trigger()
    assert window.settings.save_flipped is False
    assert settings_module.load(window.data_dir)[0].save_flipped is False
    window.settings.save_to_dir = str(tmp_path)
    assert texts(right_click(window, "p90", monkeypatch))[0] == f"Save 3 copies to {tmp_path.name}"

    action(right_click(window, "p90", monkeypatch), "Pin 3").trigger()
    saved(qapp, window)
    menu = right_click(window, "p90", monkeypatch)
    assert "Unpin 3" in texts(menu) and "Clear used mark" not in texts(menu)
    action(menu, "Hide 3").trigger()
    saved(qapp, window)
    window.results.select_group("hidden")
    select(window, "p30", "p90", "right")
    assert "Show 3 again" in texts(right_click(window, "p90", monkeypatch))


@pytest.mark.parametrize("flip", [True, False])
def test_save_several_saves_marks_used_and_says_how_it_went(qapp, ready, monkeypatch, tmp_path, flip):
    window = ready
    out = tmp_path / "out"
    out.mkdir()
    window.settings.save_to_dir = str(out)
    window.settings.save_flipped = flip
    notes = []
    show = window.show_note
    monkeypatch.setattr(window, "show_note",
                        lambda tone, text, **kw: notes.append(text) or show(tone, text, **kw))
    select(window, "p30", "p90", "right")
    action(right_click(window, "p90", monkeypatch), "Save 3 copies").trigger()
    assert notes[-1] == "Saving 0 of 3…" and not window._note_timer.isActive()
    noted(qapp, window, "3 saved")
    saved(qapp, window)
    assert note(window) == "3 saved" and "Saving 3 of 3…" in notes and window._note_timer.isActive()
    assert sorted(p.name for p in out.iterdir()) == sorted(
        ["p30.png", "p90.png", "right-flipped.png" if flip else "right.png"])
    assert all(mark_of(window, n).used for n in ("p30", "p90", "right"))
    assert not mark_of(window, "p60").used and not window.shortlist.saving


def test_a_second_save_is_refused_and_stop_ends_the_first(qapp, ready, monkeypatch, tmp_path):
    window = ready
    window.settings.save_to_dir = str(tmp_path / "out")
    (tmp_path / "out").mkdir()
    gate, first = threading.Event(), threading.Event()
    write = handover._write_copy

    def slow(*args, **kwargs):
        first.set()
        assert gate.wait(10)
        return write(*args, **kwargs)

    monkeypatch.setattr(handover, "_write_copy", slow)
    select(window, "p30", "p60", "p90")
    menu = right_click(window, "p90", monkeypatch)
    assert "Stop saving" not in texts(menu)
    action(menu, "Save 3 copies").trigger()
    assert first.wait(10)
    action(menu, "Save 3 copies").trigger()
    assert note(window) == shortlist.ALREADY_SAVING
    next(a for a in menu.actions() if a.text().endswith("to another folder…")).trigger()
    assert note(window) == shortlist.ALREADY_SAVING
    window.shortlist._show_progress(1, 3)
    assert note(window) == shortlist.ALREADY_SAVING  # it can be read before the progress goes on
    stop = window.results.stop_button
    assert stop.isVisible() and stop.isEnabled() and "Stop saving" in texts(right_click(window, "p90", monkeypatch))
    window.results.clear("Nothing here")  # also without a tile
    assert stop.isVisible()
    window.results.set_result(window.ranked_seen[-1])
    QTest.mouseClick(stop, Qt.MouseButton.LeftButton)
    assert not stop.isEnabled()
    single = right_click(window, "right", monkeypatch)  # one tile's menu offers it too
    assert "Stop saving" in texts(single)
    gate.set()
    noted(qapp, window, "1 saved, stopped")
    saved(qapp, window)
    assert len(list((tmp_path / "out").iterdir())) == 1 and not window.shortlist.saving and stop.isHidden()
    assert [n for n in names(window) if mark_of(window, n).used] == [names(window)[0]]
    assert "Stop saving" not in texts(right_click(window, "right", monkeypatch))


def test_save_several_asks_for_the_folder_like_save_copy(qapp, ready, monkeypatch, tmp_path):
    window = ready
    asked = []

    def ask(parent, title, start, settings, save_settings, chosen):
        asked.append((title, start))
        chosen(str(tmp_path))

    monkeypatch.setattr(handover, "_ask_folder", ask)
    select(window, "p30", "p90")
    action(right_click(window, "p90", monkeypatch), "Save 2 copies to another").trigger()
    noted(qapp, window, "2 saved")
    assert asked == [("Save copies to folder", str(Path(entry(window, "p30").path).parent))]


# -- badges -----------------------------------------------------------------------------------
@pytest.mark.parametrize("new", [False, True])
def test_badges_are_drawn_on_the_thumbnail_and_the_tile_keeps_its_size(qapp, ready, new):
    window = ready
    window.switch_look(new, save=False)
    qapp.processEvents()
    window.results.grid.selectionModel().clear()
    index = window.results.model.index(row_of(window, "p30"), 0)

    def tile():
        qapp.processEvents()
        return window.results.grid.viewport().grab(window.results.grid.visualRect(index)).toImage()

    before, size = tile(), window.results.grid.visualRect(index).size()
    key, widths, images = entry(window, "p30").key, [], []
    for pinned, used in ((True, False), (False, True), (True, True)):
        window.shortlist.set_mark([key], "pinned", pinned)
        window.shortlist.set_mark([key], "used", used)
        saved(qapp, window)
        index = window.results.model.index(row_of(window, "p30"), 0)
        after = tile()
        assert window.results.grid.visualRect(index).size() == size
        changed = [(x, y) for x in range(after.width()) for y in range(after.height())
                   if after.pixel(x, y) != before.pixel(x, y)]
        xs = [x for x, _y in changed]
        assert changed and min(xs) > after.width() / 2  # the right half, at the top
        assert max(y for _x, y in changed) < after.height() / 4
        widths.append(max(xs) - min(xs))
        images.append(after)
    assert images[0] != images[1]  # pin and check are not the same
    assert widths[2] > 1.8 * max(widths[:2])  # both, side by side


def test_the_help_names_the_keys():
    from posematch.ui.new.side import _HELP

    words = " ".join(text for _title, paragraphs in _HELP for text in paragraphs)
    for part in ("P pins and H hides", "Pinned and Hidden", "Stop saving", "Clear all used marks"):
        assert part in words


def test_save_flipped_stays_out_of_an_untouched_settings_file(tmp_path):
    settings_module.save(settings_module.Settings(), tmp_path)
    assert "save_flipped" not in settings_module.settings_path(tmp_path).read_text(encoding="utf-8")
    loaded, warnings = settings_module.from_mapping({"save_flipped": "no"})
    assert loaded.save_flipped is True and warnings
