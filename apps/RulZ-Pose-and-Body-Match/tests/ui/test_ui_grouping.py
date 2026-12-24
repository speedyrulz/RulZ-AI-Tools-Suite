"""Group similar poses: the switch and "Similar", the "+4" tiles, the opened group, and the thread
that compares. The real window with the fake engine, offscreen."""

from __future__ import annotations

import dataclasses
import gc
import threading
import weakref
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QItemSelectionModel, QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QHelpEvent, QKeyEvent, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QStyleOptionViewItem

from posematch.engine.fake import make_fake_image
from posematch.library import grouping as library_grouping
from posematch.library.view import facing_group
from posematch.ui import grouping, results, theme
from posematch.ui import settings as settings_module
from posematch.ui.widgets import CutLabel
from qtutil import pump, settle
from test_ui_flow import analyse, build, create_library, search, windows  # noqa: F401 - fixtures
from test_ui_shortlist import action, chips, mark_of, noted, press_key, rescored, saved, texts

# two bursts of nearly the same pose, and one picture like no other
BURSTS = {"a": (30, 4), "b": (-60, 3), "c": (150, 1)}
ALL = ["a0", "a1", "a2", "a3", "b0", "b1", "b2", "c0"]


@pytest.fixture
def ready(qapp, tmp_path, build):  # noqa: F811
    window = build()
    folder = tmp_path / "refs"
    for name, (yaw, count) in BURSTS.items():
        for i in range(count):
            make_fake_image(folder / f"{name}{i}.png", yaw + 0.4 * i, raised_arm=True)
    create_library(qapp, window, folder)
    analyse(qapp, window)
    window.ranked_seen = []
    window.host.ranked.connect(lambda _token, result: window.ranked_seen.append(result))
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30, raised_arm=True))
    settle(qapp, 0.05)
    assert sorted(names(window)) == ALL
    return window


class Held:
    """The comparison, held until ``release``. ``calls`` are the limits asked for."""

    def __init__(self, monkeypatch) -> None:
        self.gate = threading.Event()
        self.calls: list[float] = []
        self.threads: set[str] = set()

        def held(*args, **kwargs):
            self.calls.append(kwargs["limit"])
            self.threads.add(threading.current_thread().name)
            assert self.gate.wait(20.0)
            return library_grouping.group_similar(*args, **kwargs)

        monkeypatch.setattr(grouping, "group_similar", held)

    def release(self) -> None:
        self.gate.set()


# -- helpers ----------------------------------------------------------------------------------
def names(window) -> list[str]:
    return [Path(e.path).stem for e in window.results.model.entries()]


def folds(window) -> dict[str, int]:
    model = window.results.model
    counts = {names(window)[row]: model.index(row, 0).data(results.GroupRole)
              for row in range(model.rowCount())}
    return {name: count for name, count in counts.items() if count}


def selected(window) -> set[str]:
    return {Path(e.path).stem for e in window.results.selected_entries()}


def current(window) -> str | None:
    index = window.results.grid.currentIndex()
    return names(window)[index.row()] if index.isValid() else None


def done(qapp, window) -> None:
    # A mark is saved on a thread of its own, and only then are the groups asked for again.
    pump(qapp, lambda: not window.shortlist.store.busy and not window.results.similar.waiting,
         what="the groups")
    settle(qapp, 0.02)


def turn_on(qapp, window) -> None:
    window.controls.search.group_switch.setChecked(True)
    done(qapp, window)


def is_open(window) -> bool:
    return window.results.grid.group_open


def tile_rect(window, name: str):
    grid = window.results.grid
    index = window.results.model.index(names(window).index(name), 0)
    grid.scrollTo(index)
    return grid.visualRect(index)


def badge_point(window, name: str) -> QPoint:
    rect = QRectF(tile_rect(window, name))
    count = folds(window)[name]
    return grouping.badge_rect(results.thumb_area(rect), count).center().toPoint()


def click_badge(window, name: str) -> None:
    QTest.mouseClick(window.results.grid.viewport(), Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, badge_point(window, name))


def menu_of(window, name: str, monkeypatch):
    shown = []
    monkeypatch.setattr(results.QMenu, "popup", lambda menu, pos: shown.append(menu))
    window.results._on_context_menu(tile_rect(window, name).center())
    assert shown
    return shown[-1]


def pick(window, *which: str) -> None:
    selection = window.results.grid.selectionModel()
    selection.clear()
    for name in which:
        selection.select(window.results.model.index(names(window).index(name), 0),
                         QItemSelectionModel.SelectionFlag.Select)
    selection.setCurrentIndex(window.results.model.index(names(window).index(which[0]), 0),
                              QItemSelectionModel.SelectionFlag.NoUpdate)


# -- off --------------------------------------------------------------------------------------
def test_switched_off_nothing_is_grouped_and_nothing_is_saved(qapp, ready):
    window = ready
    options = window.controls.search
    assert not options.group_switch.isChecked() and options.limit_slider.value() == 85
    assert options.limit_group.isHidden()
    assert folds(window) == {} and window.results.group_bar.isHidden()
    assert not window.results.similar.grouper.running
    assert window.results.summary_text().startswith("8 shown of 8 scored ·")
    window.controls.flush()
    text = settings_module.settings_path(window.data_dir).read_text(encoding="utf-8")
    assert "group_" not in text


def test_the_limit_starts_at_the_core_value_and_bad_values_fall_back():
    assert settings_module.GROUP_LIMIT_DEFAULT == library_grouping.GROUP_LIMIT
    loaded, warnings = settings_module.from_mapping({"group_similar": 1, "group_limit": 30})
    assert (loaded.group_similar, loaded.group_limit) == (False, 85) and len(warnings) == 2
    loaded, warnings = settings_module.from_mapping({"group_similar": True, "group_limit": 90})
    assert (loaded.group_similar, loaded.group_limit) == (True, 90) and not warnings


# -- on ---------------------------------------------------------------------------------------
def test_tiles_chip_summary_settings_and_reset(qapp, ready):
    window = ready
    options = window.controls.search
    counts_before = {g: c.count() for g, c in options.facing_chips.items()}
    turn_on(qapp, window)
    assert names(window) == ["a0", "b0", "c0"] and folds(window) == {"a0": 4, "b0": 3}
    assert chips(window) == {"matches": 3}
    assert window.results.summary_text() == "3 tiles for 8 results of 8 scored · 8 in the library"
    assert not options.limit_group.isHidden() and options.limit_value.text() == "85"
    assert options.summary.text() == "Similar poses grouped" and not options.reset_button.isHidden()
    assert {g: c.count() for g, c in options.facing_chips.items()} == counts_before

    options.limit_slider.setValue(100)  # only all but identical ones share a tile
    done(qapp, window)
    assert len(names(window)) > 3 and options.limit_value.text() == "100"
    window.controls.flush()
    stored, _warnings = settings_module.load(window.data_dir)
    assert (stored.group_similar, stored.group_limit) == (True, 100)

    options.reset_button.click()
    assert not options.group_switch.isChecked() and options.limit_slider.value() == 85
    assert options.limit_group.isHidden() and options.reset_button.isHidden()
    assert sorted(names(window)) == ALL and folds(window) == {}
    assert window.results.summary_text().startswith("8 shown of 8 scored ·")


def test_a_saved_choice_groups_from_the_start(qapp, tmp_path, build, ready):  # noqa: F811
    turn_on(qapp, ready)
    ready.controls.flush()
    ready.close()
    stored, _warnings = settings_module.load(ready.data_dir)
    window = build(settings=stored)
    assert window.controls.search.group_switch.isChecked()
    window.input_panel.use_path(str(tmp_path / "query.png"))
    pump(qapp, lambda: window.results.model.rowCount() > 0, what="the results")
    assert folds(window) == {"a0": 4, "b0": 3}  # never the plain list first


def test_show_top_counts_groups_and_does_not_group_again(qapp, ready, monkeypatch):
    window = ready
    turn_on(qapp, window)
    asked = []
    monkeypatch.setattr(window.results.similar.grouper, "request", lambda job: asked.append(job) or True)
    window.controls.top_n_spin.setValue(2)
    assert names(window) == ["a0", "b0"] and not window.results.similar.waiting and not asked
    assert window.results.summary_text().startswith("2 tiles for 7 results of 8 scored ·")
    assert chips(window)["matches"] == 2
    window.controls.top_n_spin.setValue(1)
    assert names(window) == ["a0"] and window.results.summary_text().startswith("1 tile for 4 results of")
    window.controls.top_n_spin.setValue(200)
    assert names(window) == ["a0", "b0", "c0"] and not asked


def test_filters_come_before_grouping_and_hidden_pictures_too(qapp, ready):
    window = ready
    turn_on(qapp, window)
    window.controls.search.facing_chips["profile"].setChecked(True)
    done(qapp, window)
    assert names(window) == [] and window.results.stack.currentIndex() == 0
    assert window.results.summary_text().startswith("0 tiles for 0 results of 8 scored ·")
    window.controls.search.facing_chips["profile"].setChecked(False)
    done(qapp, window)
    assert names(window) == ["a0", "b0", "c0"] and window.results.stack.currentIndex() == 1


def test_results_after_the_first_ones_are_not_grouped_and_it_is_said(qapp, ready, monkeypatch):
    window = ready
    monkeypatch.setattr(grouping, "MAX_GROUPED", 5)
    turn_on(qapp, window)
    assert sorted(names(window)) == ["a0", "b0", "b1", "b2", "c0"] and folds(window) == {"a0": 4}
    assert grouping.MORE_WORDS in window.results.summary_text()
    assert "for 8 results of 8 scored" in window.results.summary_text()


# -- the thread -------------------------------------------------------------------------------
def test_the_list_stays_until_the_groups_are_known(qapp, ready, monkeypatch):
    window = ready
    held = Held(monkeypatch)
    plain = names(window)
    shown = []
    window.results.model.modelReset.connect(lambda: shown.append(names(window)))

    window.controls.search.group_switch.setChecked(True)
    pump(qapp, lambda: held.calls, what="the thread")
    assert names(window) == plain and window.results.similar.waiting
    held.release()
    done(qapp, window)
    assert names(window) == ["a0", "b0", "c0"] and held.threads == {"posematch-grouping"}

    held.gate.clear()
    shown.clear()
    for value in (70, 71, 72):  # a drag: only the last one is answered
        window.controls.search.limit_slider.setValue(value)
    assert names(window) == ["a0", "b0", "c0"]
    held.release()
    done(qapp, window)
    assert held.calls[-1] == 72.0 and window.results.similar.limit == 72

    held.gate.clear()
    rescored(qapp, window, lambda: window.controls.pose_slider.setValue(20))
    settle(qapp, 0.05)
    held.release()
    done(qapp, window)
    assert all(len(rows) < len(ALL) for rows in shown)  # never the ungrouped list


def test_a_new_input_drops_the_answer_on_its_way(qapp, ready, monkeypatch, tmp_path):
    window = ready
    turn_on(qapp, window)
    held = Held(monkeypatch)
    window.controls.search.limit_slider.setValue(60)
    pump(qapp, lambda: held.calls, what="the thread")
    window.results.clear("Another input")
    assert names(window) == [] and not window.results.similar.waiting
    held.release()
    settle(qapp, 0.2)
    assert names(window) == [] and window.results.summary_text() == ""


def test_the_reference_set_is_not_kept_and_old_rows_are_not_compared(qapp, ready, monkeypatch):
    window = ready
    turn_on(qapp, window)
    old = weakref.ref(window._refset)
    asked = []
    monkeypatch.setattr(window.results.similar.grouper, "request", lambda job: asked.append(job) or True)
    window._invalidate()  # the set is let go, and the list stays for the moment
    pump(qapp, lambda: gc.collect() >= 0 and old() is None, what="the old set to go")
    window.results.set_grouping(True, 70)  # nothing to compare with: the list stays
    assert names(window) == ["a0", "b0", "c0"] and not asked


def test_a_failed_comparison_shows_the_plain_list_and_says_so(qapp, ready, monkeypatch):
    window = ready

    def broken(*args, **kwargs):
        raise MemoryError("no room")

    monkeypatch.setattr(grouping, "group_similar", broken)
    turn_on(qapp, window)
    assert sorted(names(window)) == ALL and folds(window) == {}
    assert window.results.summary_text().startswith("8 shown of 8 scored ·")
    assert noted(qapp, window, grouping.GROUPING_FAILED).endswith("(no room).")


def test_closing_during_a_run_is_quick(qapp, ready, monkeypatch):
    window = ready
    held = Held(monkeypatch)
    window.controls.search.group_switch.setChecked(True)
    pump(qapp, lambda: held.calls, what="the thread")
    threading.Timer(0.2, held.release).start()
    window.close()
    assert not window.results.similar.grouper.running


# -- the badge --------------------------------------------------------------------------------
@pytest.mark.parametrize("new", [False, True])
def test_the_badge_is_in_the_top_left_corner_with_a_tooltip(qapp, ready, monkeypatch, new):
    window = ready
    window.switch_look(new, save=False)
    qapp.processEvents()

    def tile():
        qapp.processEvents()
        return window.results.grid.viewport().grab(tile_rect(window, "a0")).toImage()

    before = tile()
    turn_on(qapp, window)
    window.results.grid.selectionModel().clear()
    window.results.grid.clearFocus()
    after = tile()
    changed = [(x, y) for x in range(after.width()) for y in range(after.height())
               if after.pixel(x, y) != before.pixel(x, y)]
    assert changed
    assert max(x for x, _y in changed) < after.width() / 2
    assert max(y for _x, y in changed) < after.height() / 4

    area = results.thumb_area(QRectF(tile_rect(window, "a0")))
    hit, badge = grouping.badge_hit(area, 4), grouping.badge_rect(area, 4)
    assert badge.height() == theme.pick(24, 28) and hit.contains(badge)
    assert not new or min(hit.width(), hit.height()) >= 40

    tips = []
    monkeypatch.setattr(results.QToolTip, "showText", lambda pos, text, *a: tips.append(text))
    delegate, grid = window.results.grid.itemDelegate(), window.results.grid
    index = window.results.model.index(names(window).index("a0"), 0)
    option = QStyleOptionViewItem()
    option.rect = grid.visualRect(index)
    point = badge.center().toPoint()
    delegate.helpEvent(QHelpEvent(QEvent.Type.ToolTip, point, point), grid, option, index)
    assert tips == ["3 more similar poses. Click the badge to see them."]
    assert grouping.badge_tip(2) == "1 more similar pose. Click the badge to see it."


def test_a_click_on_the_badge_opens_the_group_and_nothing_else(qapp, ready, monkeypatch):
    window = ready
    turn_on(qapp, window)
    pick(window, "c0", "b0")
    opened, dragged = [], []
    window.results.result_activated.connect(opened.append)
    monkeypatch.setattr(window.results.grid, "startDrag", lambda actions: dragged.append(actions))
    viewport = window.results.grid.viewport()
    point = badge_point(window, "a0")

    # a press that moves away: no drag, no selection, nothing opened
    QTest.mousePress(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    QTest.mouseMove(viewport, point + QPoint(90, 90))
    QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       point + QPoint(90, 90))
    assert not dragged and not is_open(window) and selected(window) == {"b0", "c0"}

    # a double-click: the group opens once and no result is opened
    click_badge(window, "a0")
    assert is_open(window) and names(window) == ["a0", "a1", "a2", "a3"]
    QTest.mouseDClick(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    settle(qapp, 0.05)
    assert not opened and window.compare is None and not dragged
    assert window.results.group_bar.words.text() == "4 similar poses"
    assert folds(window) == {} and selected(window) == {"a0"} and chips(window) == {"matches": 3}

    window.results.group_bar.back_button.click()
    assert not is_open(window) and names(window) == ["a0", "b0", "c0"]
    assert selected(window) == {"b0", "c0"} and current(window) == "c0"
    assert window.results.group_bar.isHidden()


def test_a_click_beside_the_badge_selects_the_tile(qapp, ready):
    window = ready
    turn_on(qapp, window)
    QTest.mouseClick(window.results.grid.viewport(), Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, tile_rect(window, "b0").center())
    assert selected(window) == {"b0"} and not is_open(window)


def test_space_opens_escape_and_the_chip_go_back(qapp, ready):
    window = ready
    turn_on(qapp, window)
    pick(window, "b0")
    press_key(window, Qt.Key.Key_Space)
    assert is_open(window) and names(window) == ["b0", "b1", "b2"] and current(window) == "b0"
    held = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " ", True)
    QApplication.sendEvent(window.results.grid, held)
    assert selected(window) == {"b0"}
    press_key(window, Qt.Key.Key_Escape)
    assert not is_open(window) and current(window) == "b0" and selected(window) == {"b0"}

    press_key(window, Qt.Key.Key_Space)
    window.results._chips["matches"].click()
    assert not is_open(window) and names(window) == ["a0", "b0", "c0"]
    assert window.results._chips["matches"].isChecked()

    pick(window, "c0")
    press_key(window, Qt.Key.Key_Space)  # a single result: Space is as always
    assert not is_open(window)


def test_back_keeps_the_scroll_position(qapp, ready):
    window = ready
    window.resize(*window.minimumSize().toTuple())
    turn_on(qapp, window)
    window.controls.search.limit_slider.setValue(100)
    done(qapp, window)
    assert folds(window), "a pair all but identical is needed"
    bar = window.results.grid.verticalScrollBar()
    settle(qapp, 0.1)
    bar.setValue(bar.maximum())
    value = bar.value()
    assert value > 0
    window.results.open_similar(next(iter(window.results.similar.members)))
    settle(qapp, 0.1)
    assert bar.value() == 0
    window.results.close_similar()
    settle(qapp, 0.1)
    assert bar.value() == value


def test_the_menu_of_a_group_tile(qapp, ready, monkeypatch):
    window = ready
    turn_on(qapp, window)
    menu = menu_of(window, "a0", monkeypatch)
    assert texts(menu)[:2] == ["Show similar (4)", "Select all similar (4)"]
    assert "Copy image" in texts(menu) and selected(window) == {"a0"}
    action(menu, "Select all similar").trigger()
    assert is_open(window) and selected(window) == {"a0", "a1", "a2", "a3"}
    assert "Show similar (4)" not in texts(menu_of(window, "a1", monkeypatch))
    window.results.close_similar()
    action(menu_of(window, "b0", monkeypatch), "Show similar (3)").trigger()
    assert is_open(window) and selected(window) == {"b0"}
    window.results.close_similar()
    assert "Show similar" not in " ".join(texts(menu_of(window, "c0", monkeypatch)))


# -- marks, filters and changes while a group is open -----------------------------------------
def test_hiding_a_group_tile_hides_that_picture_only(qapp, ready):
    window = ready
    turn_on(qapp, window)
    pick(window, "a0")
    press_key(window, Qt.Key.Key_H)
    saved(qapp, window)
    done(qapp, window)
    assert sorted(names(window)) == ["a1", "b0", "c0"]
    assert folds(window) == {"a1": 3, "b0": 3}
    assert chips(window) == {"matches": 3, "hidden": 1}
    assert window.results.summary_text().startswith("3 tiles for 7 results of 8 scored · 1 hidden ·")

    pick(window, "a1")
    press_key(window, Qt.Key.Key_P)
    saved(qapp, window)
    window.results.select_group("pinned")
    assert names(window) == ["a1"] and folds(window) == {} and chips(window)["matches"] == 3
    window.results.select_group("hidden")
    assert names(window) == ["a0"] and folds(window) == {}
    window.results.select_group("matches")
    assert folds(window) == {"a1": 3, "b0": 3}


def test_pinned_pictures_of_one_group_are_not_folded(qapp, ready):
    window = ready
    turn_on(qapp, window)
    action_keys = [e.key for e in window.results._result.ranked if Path(e.path).stem.startswith("a")]
    window.shortlist.set_mark(action_keys, "pinned", True)
    saved(qapp, window)
    done(qapp, window)
    window.results.select_group("pinned")
    assert sorted(names(window)) == ["a0", "a1", "a2", "a3"] and folds(window) == {}


def test_an_open_group_follows_changes_or_goes_back(qapp, ready):
    window = ready
    turn_on(qapp, window)
    window.results.open_similar(window.results.model.entries()[0].path)

    pick(window, "a2")
    press_key(window, Qt.Key.Key_H)  # not the shown picture: the group stays open
    saved(qapp, window)
    done(qapp, window)
    assert is_open(window) and names(window) == ["a0", "a1", "a3"]
    assert window.results.group_bar.words.text() == "3 similar poses"

    rescored(qapp, window, lambda: window.controls.pose_slider.setValue(30))
    done(qapp, window)
    assert is_open(window) and sorted(names(window)) == ["a0", "a1", "a3"]

    pick(window, "a0")
    press_key(window, Qt.Key.Key_H)  # the picture the group was opened from
    saved(qapp, window)
    done(qapp, window)
    assert not is_open(window) and window.results.group_bar.isHidden()
    assert sorted(names(window)) == ["a1", "b0", "c0"]


def test_a_group_left_alone_closes(qapp, ready):
    window = ready
    turn_on(qapp, window)
    window.results.open_similar(window.results.model.entries()[0].path)
    keys = [e.key for e in window.results.model.entries()][1:]
    window.shortlist.set_mark(keys, "hidden", True)  # only the shown picture of the group is left
    saved(qapp, window)
    done(qapp, window)
    assert not is_open(window) and names(window)[:1] == ["a0"] and folds(window) == {"b0": 3}


@pytest.mark.parametrize("change", ["input", "switch"])
def test_a_new_input_or_switching_off_closes_the_group(qapp, ready, tmp_path, change):
    window = ready
    turn_on(qapp, window)
    window.results.open_similar(window.results.model.entries()[0].path)
    if change == "input":
        search(qapp, window, make_fake_image(tmp_path / "other.png", -60, raised_arm=True), rows=False)
        pump(qapp, lambda: names(window)[:1] == ["b0"], what="the new results")
        assert folds(window)["b0"] == 3
    else:
        window.controls.search.group_switch.setChecked(False)
        assert sorted(names(window)) == ALL
    assert not is_open(window) and window.results.group_bar.isHidden()


def test_the_open_group_survives_a_switch_of_look_and_the_compare_view_opens(qapp, ready):
    window = ready
    turn_on(qapp, window)
    window.results.open_similar(window.results.model.entries()[0].path)
    window.switch_look(True, save=False)
    qapp.processEvents()
    assert is_open(window) and window.results.group_bar.back_button.height() >= theme.CONTROL_SM
    pick(window, "a2")
    press_key(window, Qt.Key.Key_Return)
    assert Path(window.compare.current_entry().path).stem == "a2"
    rescored(qapp, window, lambda: window.controls.pose_slider.setValue(40))
    done(qapp, window)
    assert Path(window.compare.current_entry().path).stem == "a2"
    window.compare.close()


def test_the_help_names_grouping():
    from posematch.ui.new.side import _HELP

    words = " ".join(text for _title, paragraphs in _HELP for text in paragraphs)
    for part in ("Group similar poses", "+4 badge", "Show similar", "Select all similar", "Space"):
        assert part in words


def test_a_stale_answer_is_not_shown(qapp, ready):
    window = ready
    turn_on(qapp, window)
    answers = []
    grouper = window.results.similar.grouper
    grouper.answered.connect(lambda groups, error: answers.append(groups))
    grouper._done.emit(grouper._serial - 1, (), None)  # as from a request that was replaced
    settle(qapp, 0.05)
    assert not answers and names(window) == ["a0", "b0", "c0"]


def test_a_result_without_a_saved_pose_shows_the_plain_list(qapp, ready):
    window = ready
    for found in window.results._result.ranked:
        found.row = -1
    turn_on(qapp, window)
    assert sorted(names(window)) == ALL and folds(window) == {}
    noted(qapp, window, grouping.GROUPING_FAILED)


# -- the next of a group, and what folds ------------------------------------------------------
@pytest.mark.parametrize("also", [(), ("c0",)])
def test_hiding_the_shown_picture_inside_a_group_makes_the_next_one_current(qapp, ready, also):
    window = ready
    turn_on(qapp, window)
    pick(window, "b0", *also)
    press_key(window, Qt.Key.Key_Space)
    assert names(window) == ["b0", "b1", "b2"] and selected(window) == {"b0"}
    press_key(window, Qt.Key.Key_H)
    saved(qapp, window)
    done(qapp, window)
    assert not is_open(window) and names(window) == ["a0", "b1", "c0"]
    assert current(window) == "b1"
    assert selected(window) == (set(also) or {"b1"})  # selected only when nothing else is


def test_a_selected_tile_that_folds_passes_its_state_to_the_group(qapp, ready):
    window = ready
    turn_on(qapp, window)
    window.controls.search.limit_slider.setValue(100)
    done(qapp, window)
    assert "a3" in names(window) and len(names(window)) > 3
    pick(window, "a3")
    window.controls.search.limit_slider.setValue(85)
    done(qapp, window)
    assert names(window) == ["a0", "b0", "c0"]
    assert current(window) == "a0" and selected(window) == {"a0"}


def test_switching_on_passes_a_selected_picture_to_its_group(qapp, ready):
    window = ready
    pick(window, "a3", "b0")
    turn_on(qapp, window)
    assert current(window) == "a0" and selected(window) == {"a0", "b0"}


# -- while no answer is there -----------------------------------------------------------------
def test_while_comparing_a_hidden_picture_leaves_at_once(qapp, ready, monkeypatch):
    window = ready
    turn_on(qapp, window)
    held = Held(monkeypatch)
    pick(window, "a0")
    press_key(window, Qt.Key.Key_H)
    saved(qapp, window)
    pump(qapp, lambda: held.calls, what="the thread")
    assert window.results.similar.waiting
    assert sorted(names(window)) == ["a1", "b0", "c0"] and folds(window) == {"a1": 3, "b0": 3}
    assert window.results.summary_text().startswith("3 tiles for 7 results of 8 scored · 1 hidden ·")
    assert current(window) in names(window) and selected(window) == {current(window)}

    first = {e for e in ("a0", "a1", "b0", "c0") if mark_of(window, e).hidden}
    press_key(window, Qt.Key.Key_H)  # it hides what is selected now; it does not bring a0 back
    saved(qapp, window)
    assert first == {"a0"} and mark_of(window, "a0").hidden
    assert chips(window)["hidden"] == 2 and "a0" not in names(window)
    held.release()
    done(qapp, window)
    assert "a0" not in names(window) and chips(window)["hidden"] == 2


def test_while_comparing_show_top_applies_and_a_group_left_by_its_picture_closes(qapp, ready, monkeypatch):
    window = ready
    turn_on(qapp, window)
    pick(window, "b0")
    press_key(window, Qt.Key.Key_Space)
    held = Held(monkeypatch)
    press_key(window, Qt.Key.Key_H)
    saved(qapp, window)
    assert window.results.similar.waiting and not is_open(window)
    assert names(window) == ["a0", "b1", "c0"] and current(window) == "b1" and selected(window) == {"b1"}
    window.controls.top_n_spin.setValue(1)
    assert names(window) == ["a0"] and chips(window)["matches"] == 1
    assert window.results.summary_text().startswith("1 tile for 4 results of 8 scored ·")
    held.release()
    done(qapp, window)
    assert names(window) == ["a0"]


def test_a_drag_of_similar_resets_nothing_until_the_answer(qapp, ready, monkeypatch):
    window = ready
    turn_on(qapp, window)
    held = Held(monkeypatch)
    resets = []
    window.results.model.modelReset.connect(lambda: resets.append(1))
    for value in (70, 71, 72):
        window.controls.search.limit_slider.setValue(value)
    pump(qapp, lambda: held.calls, what="the thread")
    assert window.results.similar.waiting and not resets
    held.release()
    done(qapp, window)


def test_new_scores_show_at_once_while_comparing(qapp, ready, monkeypatch):
    window = ready
    turn_on(qapp, window)
    held = Held(monkeypatch)
    window.controls.search.limit_slider.setValue(70)
    pump(qapp, lambda: held.calls, what="the thread")
    rescored(qapp, window, lambda: window.controls.pose_slider.setValue(20))
    ranked = window.results._result.ranked
    assert window.results.similar.waiting
    assert all(any(shown is found for found in ranked) for shown in window.results.model.entries())
    held.release()
    done(qapp, window)


def test_a_long_list_waits_a_moment_for_the_answer_before_it_is_redrawn(qapp, ready, monkeypatch):
    window = ready
    # five compared: hiding a0 moves b1 into them, so the answer folds it and differs from what
    # would be drawn without it
    monkeypatch.setattr(grouping, "MAX_GROUPED", 5)
    turn_on(qapp, window)
    monkeypatch.setattr(grouping, "DERIVE_AT_ONCE", 0)
    wait = window.results.similar._later
    wait.setInterval(60_000)  # longer than any answer here takes
    resets = []
    window.results.model.modelReset.connect(lambda: resets.append(names(window)))

    pick(window, "a0")
    press_key(window, Qt.Key.Key_H)  # a quick answer: one redraw
    saved(qapp, window)
    done(qapp, window)
    assert len(resets) == 1 and sorted(resets[0]) == ["a1", "b0", "b2", "c0"] and not wait.isActive()

    wait.setInterval(10)
    held = Held(monkeypatch)  # a slow one: the hidden picture leaves without it
    pick(window, "b0")
    press_key(window, Qt.Key.Key_H)
    saved(qapp, window)
    pump(qapp, lambda: "b0" not in names(window), what="the list without b0")
    assert window.results.similar.waiting and held.calls
    held.release()
    done(qapp, window)


def hidden_c0(qapp, window) -> list[str]:
    """Grouped with c0 hidden, so that c0 is in no group; its key."""
    key = [e.key for e in window.results._result.ranked if Path(e.path).stem == "c0"]
    window.shortlist.set_mark(key, "hidden", True)
    saved(qapp, window)
    turn_on(qapp, window)
    assert names(window) == ["a0", "b0"]
    return key


def test_a_picture_that_was_in_no_group_waits_for_the_answer(qapp, ready, monkeypatch):
    window = ready
    key = hidden_c0(qapp, window)
    held = Held(monkeypatch)
    window.shortlist.set_mark(key, "hidden", False)
    saved(qapp, window)
    assert window.results.similar.waiting and names(window) == ["a0", "b0"]
    held.release()
    done(qapp, window)
    assert names(window) == ["a0", "b0", "c0"]


def test_with_the_set_released_marks_filters_and_show_top_reach_the_tiles(qapp, ready, monkeypatch):
    window = ready
    key = hidden_c0(qapp, window)
    asked = []
    monkeypatch.setattr(window.results.similar.grouper, "request", lambda job: asked.append(job) or True)
    window._invalidate()

    window.shortlist.set_mark(key, "hidden", False)  # new to the groups: a tile of its own
    saved(qapp, window)
    assert names(window) == ["a0", "b0", "c0"] and folds(window) == {"a0": 4, "b0": 3}

    pick(window, "a0")
    press_key(window, Qt.Key.Key_H)
    saved(qapp, window)
    assert sorted(names(window)) == ["a1", "b0", "c0"] and folds(window) == {"a1": 3, "b0": 3}
    assert window.results.summary_text().startswith("3 tiles for 7 results of 8 scored · 1 hidden ·")

    window.controls.top_n_spin.setValue(1)
    assert len(names(window)) == 1 and chips(window)["matches"] == 1
    window.controls.top_n_spin.setValue(200)
    assert len(names(window)) == 3
    window.controls.search.facing_chips["profile"].setChecked(True)
    assert names(window) == []
    window.controls.search.facing_chips["profile"].setChecked(False)
    assert sorted(names(window)) == ["a1", "b0", "c0"]
    assert not asked and not window.results.similar.waiting


# -- double-clicks, as the window gets them ---------------------------------------------------
def in_window(window, widget, point: QPoint) -> QPoint:
    return widget.mapTo(window, point)


# a size for each look at which the bar over an opened group is where the grid's first tiles were
BAR_OVER_TILES = [(False, (1280, 900)), (True, (1100, 700))]


def send(qapp, window, call, point: QPoint) -> None:
    """A click through the top-level window, so that Qt picks the widget."""
    call(window.windowHandle(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    settle(qapp, 0.05)


@pytest.mark.parametrize("new, size", BAR_OVER_TILES)
def test_a_double_click_on_the_badge_leaves_the_group_open(qapp, ready, new, size):
    window = ready
    window.switch_look(new, save=False)
    window.resize(*size)
    turn_on(qapp, window)
    opened = []
    window.results.result_activated.connect(opened.append)
    point = in_window(window, window.results.grid.viewport(), badge_point(window, "a0"))
    send(qapp, window, QTest.mouseDClick, point)
    assert is_open(window) and names(window) == ["a0", "a1", "a2", "a3"] and not opened


@pytest.mark.parametrize("new, size", BAR_OVER_TILES)
def test_a_double_click_on_back_opens_no_group_again(qapp, ready, new, size):
    window = ready
    window.switch_look(new, save=False)
    window.resize(*size)
    turn_on(qapp, window)
    opened = []
    window.results.result_activated.connect(opened.append)
    grid = window.results.grid
    badge = in_window(window, grid.viewport(), badge_point(window, "a0"))
    send(qapp, window, QTest.mouseClick, badge)
    assert is_open(window)
    QTest.mouseClick(grid.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     tile_rect(window, "a1").center())
    button = window.results.group_bar.back_button
    # a place on "Back" that is on the first tile's badge once the bar is gone
    spot = next(p for p in (in_window(window, button, QPoint(x, y))
                            for x in range(button.width()) for y in range(button.height()))
                if on_first_badge(window, p, badge))
    send(qapp, window, QTest.mouseDClick, spot)
    assert not is_open(window) and names(window) == ["a0", "b0", "c0"] and not opened


def on_first_badge(window, point: QPoint, badge: QPoint) -> bool:
    """Whether ``point`` of the window, over the open group, is in the badge area of the first tile
    of the list, whose badge centre was at ``badge`` before the group was opened."""
    rect = QRectF(tile_rect_at_top(window))
    area = grouping.badge_hit(results.thumb_area(rect), 4)
    centre = grouping.badge_rect(results.thumb_area(rect), 4).center()
    return area.translated(badge - centre.toPoint()).contains(point)


def tile_rect_at_top(window):
    grid = window.results.grid
    return grid.visualRect(window.results.model.index(0, 0))


def test_a_double_click_on_a_badge_after_opening_changes_nothing(qapp, ready):
    window = ready
    turn_on(qapp, window)
    viewport = window.results.grid.viewport()
    point = badge_point(window, "b0")  # the second tile: the group has another picture there
    click_badge(window, "b0")
    assert is_open(window) and selected(window) == {"b0"}
    QTest.mouseDClick(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    settle(qapp, 0.05)
    assert selected(window) == {"b0"} and current(window) == "b0"


@pytest.mark.parametrize("modifier", [Qt.KeyboardModifier.ControlModifier,
                                      Qt.KeyboardModifier.ShiftModifier])
def test_with_ctrl_or_shift_a_click_on_the_badge_selects(qapp, ready, modifier):
    window = ready
    turn_on(qapp, window)
    pick(window, "c0")
    QTest.mouseClick(window.results.grid.viewport(), Qt.MouseButton.LeftButton, modifier,
                     badge_point(window, "a0"))
    assert not is_open(window) and {"a0", "c0"} <= selected(window)


def test_the_pointer_is_a_hand_over_a_badge(qapp, ready):
    window = ready
    turn_on(qapp, window)
    viewport = window.results.grid.viewport()

    def move(point: QPoint) -> Qt.CursorShape:
        QApplication.sendEvent(viewport, QMouseEvent(
            QEvent.Type.MouseMove, QPointF(point), QPointF(viewport.mapToGlobal(point)),
            Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
        return viewport.cursor().shape()

    assert move(badge_point(window, "a0")) == Qt.CursorShape.PointingHandCursor
    assert move(tile_rect(window, "a0").center()) == Qt.CursorShape.ArrowCursor


def test_escape_is_taken_only_while_a_group_is_open(qapp, ready):
    window = ready
    turn_on(qapp, window)
    asked = []
    window.results.grid.back_wanted.connect(lambda: asked.append(1))
    press_key(window, Qt.Key.Key_Escape)
    assert not asked
    pick(window, "a0")
    press_key(window, Qt.Key.Key_Space)
    press_key(window, Qt.Key.Key_Escape)
    assert asked == [1]


# -- what is compared and what is told --------------------------------------------------------
def test_the_saved_poses_compared_are_those_of_the_results_in_rank_order(qapp, ready, tmp_path):
    window = ready
    turn_on(qapp, window)
    search(qapp, window, make_fake_image(tmp_path / "other.png", -60, raised_arm=True), rows=False)
    pump(qapp, lambda: names(window)[:1] == ["b0"], what="the new results")
    done(qapp, window)
    rows = [e.row for e in window.results.similar.plain]
    assert rows != sorted(rows)  # else this says nothing
    assert names(window) == ["b0", "a3", "c0"] and folds(window) == {"b0": 3, "a3": 4}


def test_a_replaced_request_is_told_to_stop(qapp, ready, monkeypatch):
    window = ready
    turn_on(qapp, window)
    held = Held(monkeypatch)
    stops = []
    slow = grouping.group_similar

    def noted_stop(*args, **kwargs):
        stops.append(kwargs["cancelled"])
        return slow(*args, **kwargs)

    monkeypatch.setattr(grouping, "group_similar", noted_stop)
    window.controls.search.limit_slider.setValue(70)
    pump(qapp, lambda: held.calls, what="the thread")
    assert not stops[0]()
    window.controls.search.limit_slider.setValue(71)
    assert stops[0]()
    held.release()
    done(qapp, window)


def test_a_folded_picture_is_found_as_the_list_has_it(qapp, ready):
    window = ready
    turn_on(qapp, window)
    result = window.results._result
    # the file's best person is another one than the one the list has
    ranked = [dataclasses.replace(e, person=1) if Path(e.path).stem == "a1" else e for e in result.ranked]
    window.results.set_result(dataclasses.replace(result, ranked=ranked, people=list(result.people)))
    done(qapp, window)
    path = next(e.path for e in ranked if Path(e.path).stem == "a1")
    assert "a1" not in names(window)
    assert window.results.entry_for(path).person == 0


@pytest.mark.parametrize("width", [320, 2000])
def test_a_cut_header_summary_has_it_all_in_its_tooltip(qapp, width):
    label = CutLabel("", "caption", "muted")
    label.resize(width, 24)
    label.show()
    words = "3 tiles for 8 results of 8 scored · 1 hidden · first 500 grouped · 8 in the library"
    label.setText(words)
    qapp.processEvents()
    assert label.minimumWidth() == 1
    assert (words in label.toolTip()) is (width == 320)
    label.resize(2320 - width, 24)
    qapp.processEvents()
    assert (words in label.toolTip()) is (width == 2000)
    label.close()


def test_the_new_look_header_cuts_its_summary_with_a_tooltip(qapp, ready):
    window = ready
    window.switch_look(True, save=False)
    qapp.processEvents()
    assert isinstance(window.ui.subtitle, CutLabel)


# -- a change that brings other pictures while comparing --------------------------------------
def facing_of(window, name: str) -> str:
    return next(facing_group(e.reference_yaw_deg) for e in window.results._result.people if Path(e.path).stem == name)


def only(window, *of: str, top: int = 200) -> None:
    """Show the facings of the pictures ``of``; none: every facing."""
    facings = frozenset(facing_of(window, name) for name in of)
    window.results.set_filters(dataclasses.replace(window.results._options, facings=facings), top)


def test_a_filter_change_while_comparing_selects_no_other_picture(qapp, ready, monkeypatch):
    window = ready
    turn_on(qapp, window)
    window.controls.search.limit_slider.setValue(100)
    done(qapp, window)
    only(window, "c0", top=2)
    done(qapp, window)
    chosen = names(window)[0]
    assert names(window) == ["c0"]
    pick(window, chosen)
    held = Held(monkeypatch)
    only(window, top=2)
    assert window.results.similar.waiting and selected(window) == {chosen}
    held.release()
    done(qapp, window)
    assert chosen not in names(window) and len(names(window)) == 2
    assert selected(window) == set() and current(window) is None


def test_worse_results_do_not_show_while_better_ones_wait(qapp, ready, monkeypatch):
    window = ready
    monkeypatch.setattr(grouping, "MAX_GROUPED", 4)
    turn_on(qapp, window)
    ranked = [Path(e.path).stem for e in window.results.similar.plain]
    only(window, "c0")
    done(qapp, window)
    held = Held(monkeypatch)
    only(window)
    assert window.results.similar.waiting
    shown = names(window)
    assert not set(ranked[4:]) & set(shown), "results after the compared ones, without the best"
    held.release()
    done(qapp, window)
    assert set(ranked[4:]) <= set(names(window))


def test_hiding_a_whole_group_selects_the_tile_now_in_its_place(qapp, ready):
    window = ready
    turn_on(qapp, window)
    pick(window, "b0")
    window.results.open_similar(window.results.selected_entries()[0].path, select_all=True)
    assert selected(window) == {"b0", "b1", "b2"}
    press_key(window, Qt.Key.Key_H)
    done(qapp, window)
    assert not is_open(window) and names(window) == ["a0", "c0"]
    assert current(window) == "c0" and selected(window) == {"c0"}


def test_the_page_stays_while_nothing_is_known_of_the_new_list(qapp, ready, monkeypatch):
    window = ready
    turn_on(qapp, window)
    only(window, "b0")
    done(qapp, window)
    held = Held(monkeypatch)
    only(window, "c0")
    assert window.results.similar.waiting and names(window) == []
    assert window.results.stack.currentIndex() == 1  # not the old words of the empty page
    held.release()
    done(qapp, window)
    assert names(window) == ["c0"] and window.results.stack.currentIndex() == 1
