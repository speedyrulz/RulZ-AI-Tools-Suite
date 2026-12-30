"""The Batch window (docs/library.md section 15): how it opens, what turns Start off, the rows and
picks, another person, saving, what the main window keeps off while a batch runs, and every way it
ends. Fake engines."""

from __future__ import annotations

import dataclasses
import json
import os
import time
from pathlib import Path

import pytest
from PySide6.QtCore import QMimeData, QPoint, QPointF, QRect, Qt, QUrl
from PySide6.QtGui import QDropEvent, QFontMetrics, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu

from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.ui import batch_list as batch_list_module
from posematch.ui import batch_window as batch_window_module
from posematch.ui import settings as settings_module
from posematch.ui import theme
from posematch.ui.batch_list import CHOOSER, INPUT_KEPT, InputThumbs
from posematch.ui.errors import HostError
from posematch.ui.library_panel import BATCH_REASON
from posematch.ui.shortlist import ALREADY_SAVING, SAVE_FLIPPED_TEXT
from qtutil import pump, settle
from test_batch_host import StepEngine
from test_ui_flow import VramRunner, analyse, create_library, reference_folder, search
from test_ui_flow import build, windows  # noqa: F401 - the fixtures, used by name


def images(tmp_path: Path, n: int, **options) -> list[str]:
    return [str(make_fake_image(tmp_path / "in" / f"q{i}.png", -40 + 9 * i, **options)) for i in range(n)]


@pytest.fixture
def ready(qapp, build, tmp_path):
    """ready(engine=...) -> a window with the analysed library "Poses" (the engine's own images of
    the analysis are stepped through for a StepEngine)."""

    def make(engine=None, **options):
        engine = engine or FakeEngine()
        window = build(engines=[engine], **options)
        create_library(qapp, window, reference_folder(tmp_path))
        if isinstance(engine, StepEngine):
            engine.step(100)
        analyse(qapp, window)
        if isinstance(engine, StepEngine):
            while engine.steps.acquire(blocking=False):
                pass
            engine.analysed.clear()
        return window

    return make


def looking(ui: str) -> settings_module.Settings:
    return settings_module.Settings(engine="fake", device="cpu", ui=ui, page_size=100)


def opened(window, paths=()) -> batch_window_module.BatchWindow:
    window.open_batch(list(paths))
    return window.batch_window


def finished(qapp, batch) -> None:
    pump(qapp, lambda: not batch.running, what="the end of the batch")


def run_batch(qapp, window, paths) -> batch_window_module.BatchWindow:
    batch = opened(window, paths)
    batch.start_button.click()
    assert batch.running, batch.notice.text()
    finished(qapp, batch)
    return batch


def drop(target, files, source=None) -> None:
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(f)) for f in files])
    event = QDropEvent(QPointF(10, 10), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
                       Qt.KeyboardModifier.NoModifier)
    target.dropEvent(event)


# -- opening --------------------------------------------------------------------------------------
def test_the_batch_button_opens_one_window_that_is_kept(qapp, ready, tmp_path):
    window = ready()
    assert window.batch_window is None
    window.input_panel.batch_button.click()
    batch = window.batch_window
    assert batch.isVisible() and not batch.isModal() and batch.stack.currentWidget() is batch.empty
    batch.take(images(tmp_path, 2))
    batch.close()
    window.input_panel.batch_button.click()
    assert window.batch_window is batch and batch.isVisible() and batch.count_label.text() == "2 images"


@pytest.mark.parametrize("ui", ["old", "new"])
def test_several_dropped_images_open_it_and_one_is_a_search(qapp, ready, tmp_path, ui):
    window = ready(settings=looking(ui))
    paths = images(tmp_path, 3)
    text = tmp_path / "notes.txt"
    text.write_text("x")
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    window.input_panel.drop_zone.filesDropped.emit([paths[0], str(text)])
    assert window.batch_window is None and window.input_panel._input_path == paths[0]
    window.input_panel.drop_zone.filesDropped.emit([*paths, str(text), str(video)])
    batch = window.batch_window
    assert batch.isVisible() and batch.list.batch.paths() == paths
    assert batch.notice.text() == "2 files that are not images were left out."
    assert window.input_panel._input_path == paths[0]  # the input stays
    # A second drop adds; the same file twice is in the list once.
    more = str(make_fake_image(tmp_path / "in" / "more.png", 0))
    drop(window, [paths[0], more])
    assert batch.list.batch.paths() == [*paths, more]
    assert batch.notice.text() == "1 image was in the list already."
    drop(batch, [tmp_path / "in"])  # a folder dropped on the batch window is left out
    assert batch.notice.text() == "1 file that is not an image was left out."


def test_a_path_is_listed_the_way_this_system_writes_it(qapp, ready, tmp_path):
    """Qt's own spelling (forward slashes on Windows) and doubled slashes do not reach the list."""
    window = ready()
    window.open_batch([])
    path = images(tmp_path, 1)[0]
    odd = "//".join(path.replace("\\", "/").rsplit("/", 1))
    batch = window.batch_window
    batch.add_files([odd])
    assert batch.list.batch.paths() == [path]
    batch.add_files([path])
    assert batch.list.batch.paths() == [path]


def test_a_dropped_folder_is_refused_as_before(qapp, ready, tmp_path):
    window = ready()
    window.input_panel.drop_zone.filesDropped.emit([str(tmp_path / "refs")])
    assert window.batch_window is None and "folder" in window.input_panel.status.text()


def test_the_batch_button_is_at_least_40_high_in_the_new_look(qapp, ready, tmp_path):
    window = ready(settings=looking("new"))
    settle(qapp, 0.1)
    batch = run_batch(qapp, window, images(tmp_path, 1))
    assert window.input_panel.batch_button.height() >= 40
    for button in (batch.add_button, batch.clear_button, batch.start_button, batch.save_button,
                   batch.pick_all_button, batch.leave_all_button):
        assert button.height() >= 40, button.text()


# -- before Start ---------------------------------------------------------------------------------
def test_start_is_off_with_its_reason(qapp, build, tmp_path):
    window = build(engines=[FakeEngine()])
    batch = opened(window, images(tmp_path, 1))
    assert not batch.start_button.isEnabled() and "library" in batch.start_hint.text()
    create_library(qapp, window, reference_folder(tmp_path))
    assert not batch.start_button.isEnabled() and "no analysed images" in batch.start_hint.text()
    analyse(qapp, window)
    pump(qapp, lambda: batch.start_button.isEnabled(), what="Start")
    assert batch.start_hint.isHidden()
    assert batch.start_button.variant() == "primary" and batch.footer.itemAt(0).widget().isHidden()
    assert "Library: Poses (" in batch.library_note.text()
    batch.clear_button.click()
    assert not batch.start_button.isEnabled() and batch.start_hint.text() == "Add images to match."


@pytest.mark.parametrize("state, words", [
    ("clearing", "cleared"), ("removing", "removed"), ("running", "analysis"),
])
def test_start_is_off_during_an_analysis_a_clear_or_a_removal(qapp, ready, tmp_path, monkeypatch,
                                                              state, words):
    window = ready()
    batch = opened(window, images(tmp_path, 1))
    owner, name, value = {
        "clearing": (type(window), "clearing", property(lambda _self: True)),
        "removing": (type(window.library_panel), "removing", property(lambda _self: True)),
        "running": (type(window.library_panel), "is_running", lambda _self: True),
    }[state]
    monkeypatch.setattr(owner, name, value)
    batch.sync()
    assert not batch.start_button.isEnabled() and words in batch.start_hint.text()
    monkeypatch.undo()


def test_matches_per_image_is_remembered_and_left_out_at_its_default(qapp, ready, tmp_path):
    window = ready()
    batch = opened(window)
    saved = tmp_path / "data" / "settings.json"
    assert batch.top_n_spin.value() == 3 and "batch_top_n" not in saved.read_text(encoding="utf-8")
    batch.top_n_spin.setValue(5)
    assert json.loads(saved.read_text(encoding="utf-8"))["batch_top_n"] == 5
    batch.top_n_spin.setValue(50)
    assert batch.top_n_spin.value() == 10
    batch.top_n_spin.setValue(3)
    assert "batch_top_n" not in saved.read_text(encoding="utf-8")


def test_the_settings_are_those_of_the_moment_start_is_pressed(qapp, ready, tmp_path):
    window = ready()
    batch = opened(window, images(tmp_path, 1))
    batch.top_n_spin.setValue(2)
    window.controls.pose_slider.setValue(80)
    settings = batch.batch_settings()
    assert settings.top_n == 2 and settings.weights == window.controls.weights()
    assert settings.filters.min_score == window.controls.min_score() and not settings.group
    batch.start_button.click()
    window.controls.pose_slider.setValue(10)
    assert batch._settings == settings
    finished(qapp, batch)


# -- running, rows and picks ------------------------------------------------------------------------
def test_rows_summary_and_picks(qapp, ready, tmp_path):
    window = ready()
    paths = images(tmp_path, 2)
    nobody = str(make_fake_image(tmp_path / "in" / "nobody.png", 0, no_person=True))
    broken = tmp_path / "in" / "broken.png"
    broken.write_bytes(b"no image")
    batch = run_batch(qapp, window, [*paths, nobody, str(broken)])
    items = batch.list.batch.items
    assert [item.row.status for item in items] == ["ok", "ok", "no_person", "unreadable"]
    assert batch.summary.text() == "Finished. 2 matched, 2 not (1 no person found, 1 unreadable)."
    assert batch.picked_label.text() == "6 of 6 picked"
    assert batch.start_button.variant() == "secondary" and batch.save_button.variant() == "primary"
    assert batch.save_button.isEnabled() and batch.progress.isHidden() and batch.stop_button.isHidden()

    batch.list.toggle(0, 2)
    assert items[0].left_out == {2} and batch.picked_label.text() == "5 of 6 picked"
    batch.leave_all_button.click()
    assert batch.picked_label.text() == "0 of 6 picked" and not batch.save_button.isEnabled()
    assert batch.save_hint.text() == "No match is picked."
    batch.pick_all_button.click()
    assert batch.picked_label.text() == "6 of 6 picked" and not batch.pick_all_button.isEnabled()


def test_the_mouse_and_space_leave_a_match_out(qapp, ready, tmp_path):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 1))
    view = batch.list
    settle(qapp, 0.1)
    tile = view.places(0).tiles[1]
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=tile.center())
    assert view.batch.items[0].left_out == {2}
    QTest.keyClick(view, Qt.Key.Key_Space)
    assert view.batch.items[0].left_out == set()
    QTest.keyClick(view, Qt.Key.Key_Right)
    QTest.keyClick(view, Qt.Key.Key_Space)
    assert view.batch.items[0].left_out == {3} and view.column == 2
    assert "Left out" in view.tip_at(view.places(0).tiles[2].center())


def test_a_double_click_compares_and_leaves_the_picks_alone(qapp, ready, tmp_path):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 1))
    view = batch.list
    settle(qapp, 0.1)
    center = view.places(0).tiles[0].center()
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=center)
    QTest.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, pos=center)
    assert view.batch.items[0].left_out == set()
    compare = batch.compare
    assert compare is not None and compare.isVisible() and window.compare is None
    assert compare.current_entry() is view.batch.items[0].row.entries[0]
    batch.library_changed()
    assert compare.current_entry() is None
    view.open_requested.emit(0, 1)
    assert compare.current_entry() is None and "Start again" in batch.notice.text()


def test_another_person_changes_only_that_row_and_picks_all_again(qapp, ready, tmp_path):
    window = ready()
    two = images(tmp_path, 2, second_person=True)
    batch = run_batch(qapp, window, two)
    items = batch.list.batch.items
    batch.list.toggle(0, 1)
    batch.list.toggle(1, 1)
    before = items[1].row
    assert batch.list.has_chooser(items[0]) and len(items[0].row.people) == 2
    settle(qapp, 0.1)
    chooser = batch.list.places(0).people.center()
    QTest.mouseClick(batch.list.viewport(), Qt.MouseButton.LeftButton, pos=chooser)
    assert batch.list.column == CHOOSER
    menu = batch.list.menu
    assert [a.text() for a in menu.actions()] == ["Person 1 (the main one)", "Person 2"]
    assert [a.isChecked() for a in menu.actions()] == [True, False]
    menu.actions()[1].trigger()
    menu.close()
    assert items[0].asked == 1
    pump(qapp, lambda: items[0].asked is None, what="the row matched again")
    assert items[0].row.person == 1 and items[0].left_out == set()
    assert items[1].row is before and items[1].left_out == {1}
    # A late answer for a row nobody asked about changes nothing.
    batch.list.toggle(0, 1)
    batch._on_ranked(batch._token, 0, before)
    assert items[0].row.person == 1 and items[0].left_out == {1}


def test_after_the_library_or_the_list_changes_no_row_is_matched_again(qapp, ready, tmp_path, monkeypatch):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 1, second_person=True))
    forgotten = []
    monkeypatch.setattr(window.host, "forget_batch", lambda: forgotten.append(True))
    window._reload_and_rescore()
    assert forgotten and not batch.list.rankable
    batch.list.person_chosen.emit(0, 1)
    assert batch.list.batch.items[0].asked is None
    batch.list.open_chooser(0)
    assert batch.list.menu is None
    del forgotten[:]
    batch.clear_button.click()
    batch.discard_dialog.confirm_button.click()  # the picks were not saved
    assert forgotten and not batch.list.batch.items and batch.summary.isHidden()


# -- saving ------------------------------------------------------------------------------------------
def test_save_picks_names_marks_and_flips(qapp, ready, tmp_path):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 2))
    items = batch.list.batch.items
    batch.list.toggle(0, 2)
    out = tmp_path / "out"
    out.mkdir()
    batch.save_to(str(out))
    pump(qapp, lambda: not window.shortlist.saving, what="the save")
    names = sorted(os.listdir(out))
    assert len(names) == 5 and not any(name.startswith("q0__2__") for name in names)
    first = items[0].row.entries[0]
    assert any(name.startswith(f"q0__1__{Path(first.path).stem}") for name in names), names
    assert "5" in batch.save_note.text() and batch.stop_save_button.isHidden()
    pump(qapp, lambda: not window.shortlist.store.busy, what="the marks")
    used = window.shortlist.store.marks.keys("used")
    assert first.key in used


@pytest.mark.parametrize("flip", [True, False])
def test_mirrored_picks_are_flipped_only_with_the_switch_on(qapp, ready, tmp_path, monkeypatch, flip):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 2))
    batch.flip_switch.setChecked(not flip)
    batch.flip_switch.setChecked(flip)
    assert window.settings.save_flipped is flip
    calls = []
    monkeypatch.setattr(batch_window_module.handover, "save_several",
                        lambda items, folder, **hooks: calls.append((items, hooks)))
    batch.save_to(str(tmp_path))
    items, hooks = calls[0]
    mirrored = [e.mirrored for item in batch.list.batch.items for e in item.row.entries]
    assert any(mirrored) and [i.flipped for i in items] == [flip and m for m in mirrored]
    hooks["done"](batch_window_module.handover.SeveralResult())


def test_the_folder_menu_offers_the_remembered_folder(qapp, ready, tmp_path):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 1))
    batch.save_button.click()  # nothing remembered: the folder dialog
    dialog = batch.findChild(batch_window_module.QFileDialog, "handover-folder-dialog")
    assert dialog is not None and dialog.isVisible()
    dialog.reject()
    out = tmp_path / "out"
    out.mkdir()
    window.settings.save_to_dir = str(out)
    batch.save_button.click()
    actions = batch.menu.actions()
    assert actions[0].text().startswith("Save 3 picks to ")
    assert actions[1].text() == "Save to another folder…"
    actions[0].trigger()
    batch.menu.close()
    pump(qapp, lambda: not window.shortlist.saving, what="the save")
    assert len(os.listdir(out)) == 3


def test_one_save_of_several_at_a_time_and_stop_saving(qapp, ready, tmp_path, monkeypatch):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 1))
    out = tmp_path / "out"
    out.mkdir()
    claimed = window.shortlist.claim_saving()
    batch.save_to(str(out))
    assert batch.save_note.text() == ALREADY_SAVING and not os.listdir(out)
    assert not claimed.is_set()
    window.shortlist.release_saving()

    calls = []
    monkeypatch.setattr(batch_window_module.handover, "save_several",
                        lambda items, folder, **hooks: calls.append((items, hooks)))
    batch.save_to(str(out))
    items, hooks = calls[0]
    assert window.shortlist.saving and not batch.save_button.isEnabled()
    assert batch.stop_save_button.isVisible() and batch.save_note.text() == f"Saving 0 of {len(items)}…"
    hooks["progress"](1, len(items))
    assert batch.save_note.text() == f"Saving 1 of {len(items)}…"
    assert not hooks["cancelled"]()
    batch.stop_save_button.click()
    assert hooks["cancelled"]()
    hooks["done"](batch_window_module.handover.SeveralResult((), (), len(items), 0))
    assert not window.shortlist.saving and batch.save_button.isEnabled()


# -- while it runs ------------------------------------------------------------------------------------
def test_while_it_runs_the_libraries_stay_and_a_search_works(qapp, ready, tmp_path):
    engine = StepEngine()
    window = ready(engine)
    panel = window.library_panel
    batch = opened(window, images(tmp_path, 3))
    batch.start_button.click()
    pump(qapp, engine.waiting_for(1), what="the first image")
    window.open_settings()
    locked = (panel.analyse_button, panel.new_button, panel.add_button, panel.remove_library_button,
              panel.remove_source_button, panel.combo, panel.more_button)
    for widget in locked:
        assert not widget.isEnabled() and widget.toolTip() == BATCH_REASON, widget
    assert not window.settings_dialog.clear_button.isEnabled()
    window.settings_dialog.close()
    assert batch.stop_button.isVisible() and batch.start_button.isHidden()
    assert not batch.add_button.isEnabled() and not batch.clear_button.isEnabled()
    assert batch.progress.isVisible() and batch.save_button.isHidden()

    window._start_index("Poses")  # refused, and the panel does not look busy
    assert not panel.is_running() and "batch" in window.note.toolTip().lower()

    batch.take(images(tmp_path, 4)[3:])
    assert len(batch.list.batch.items) == 3 and batch.notice.text() == batch_window_module.ADD_WHILE_RUNNING

    query = make_fake_image(tmp_path / "query.png", 30)
    window.input_panel.use_path(str(query))
    engine.step(10)
    pump(qapp, lambda: window.results.model.rowCount() > 0, what="the search")
    finished(qapp, batch)
    for widget in (panel.analyse_button, panel.new_button, panel.combo, panel.remove_library_button):
        assert widget.isEnabled() and widget.toolTip() != BATCH_REASON
    assert batch.add_button.isEnabled() and batch.start_button.isVisible()


def test_start_index_saying_no_leaves_the_panel_idle(qapp, ready, monkeypatch):
    window = ready()
    monkeypatch.setattr(window.host, "start_index", lambda *a, **k: False)
    window._start_index("Poses")
    assert not window.library_panel.is_running() and window.library_panel.analyse_button.isEnabled()


@pytest.mark.parametrize("how", ["stop", "unload", "engine"])
def test_every_way_it_stops_brings_everything_back(qapp, ready, tmp_path, how):
    engine = StepEngine()
    window = ready(engine)
    batch = opened(window, images(tmp_path, 4))
    batch.start_button.click()
    pump(qapp, engine.waiting_for(1), what="the first image")
    engine.step(1)
    pump(qapp, engine.waiting_for(2), what="the second image")
    pump(qapp, lambda: batch._done() == 1, what="the first row")
    if how == "stop":
        batch.stop_button.click()
        assert not batch.stop_button.isEnabled()
    elif how == "unload":
        window.host.unload_now()
    else:
        window._apply_engine("fake", "cpu", 7)
    engine.step(10)
    finished(qapp, batch)
    settle(qapp, 0.2)
    assert batch.summary.text().startswith("Stopped after "), batch.summary.text()
    assert window.library_panel.analyse_button.isEnabled() and window.library_panel.new_button.isEnabled()
    assert batch.list.batch.items[0].row is not None
    assert batch.list.batch.items[3].waiting.startswith("Not matched")


def test_a_failure_is_said_once_at_the_top(qapp, ready, tmp_path):
    window = ready()
    batch = opened(window, images(tmp_path, 2))
    window.host.set_engine("fake", "cpu")
    window.host._factory = lambda *a, **k: VramRunner()
    batch.start_button.click()
    finished(qapp, batch)
    assert batch.error_note.isVisible() and "memory" in batch.error_note.text().lower()
    assert batch.summary.text().startswith("Ended by an error after 0 of 2.")
    assert window.library_panel.analyse_button.isEnabled()


def test_closing_it_leaves_the_batch_running_with_a_note(qapp, ready, tmp_path):
    engine = StepEngine()
    window = ready(engine)
    batch = opened(window, images(tmp_path, 3))
    batch.start_button.click()
    pump(qapp, engine.waiting_for(1), what="the first image")
    assert "close this window" in batch.start_hint.text()
    batch.close()
    assert batch.running and window.note.toolTip() == "Batch: 0 of 3 done. Press Batch to see it."
    engine.step(1)
    pump(qapp, lambda: batch._done() == 1, what="the first row")
    pump(qapp, lambda: "1 of 3" in window.note.toolTip(), what="the note")
    window.input_panel.batch_button.click()
    assert window.note.text() == ""
    batch.close()
    engine.step(10)
    finished(qapp, batch)
    assert window.note.toolTip().startswith("Batch: Finished. 3 matched, 0 not.")


def test_closing_the_app_stops_it_at_once(qapp, ready, tmp_path):
    engine = StepEngine()
    window = ready(engine)
    batch = opened(window, images(tmp_path, 5))
    batch.start_button.click()
    pump(qapp, engine.waiting_for(1), what="the first image")
    engine.step(1)
    pump(qapp, engine.waiting_for(2), what="the second image")
    engine.step(10)
    assert not window.close()  # it asks first (2026-12-30): the unsaved matches would be lost
    start = time.monotonic()
    window.quit_dialog.confirm_button.click()
    assert time.monotonic() - start < 5
    assert not batch.isVisible() and not window.host._engine_thread.is_alive()
    rows = [item.row for item in batch.list.batch.items]
    batch._on_row(batch._token, 4, rows[0])  # a late signal does nothing
    QApplication.processEvents()
    assert [item.row for item in batch.list.batch.items] == rows


# -- many inputs -----------------------------------------------------------------------------------
def test_a_few_hundred_inputs_and_bounded_pictures(qapp, ready, tmp_path):
    window = ready()
    picture = Path(images(tmp_path, 1)[0]).read_bytes()
    paths = []
    for i in range(400):
        path = tmp_path / "many" / f"p{i:03d}.png"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(picture)
        paths.append(str(path))
    batch = opened(window)
    start = time.monotonic()
    batch.take(paths)
    settle(qapp, 0.1)
    assert time.monotonic() - start < 5 and batch.count_label.text() == "400 images"
    batch.start_button.click()
    pump(qapp, lambda: not batch.running, timeout=60, what="400 images")
    assert batch.picked_label.text() == "1200 of 1200 picked"
    thumbs = batch.list.inputs
    for i, path in enumerate(paths[:INPUT_KEPT + 30]):
        thumbs._store(path, None)
    assert len(thumbs) == INPUT_KEPT


def test_input_pictures_are_kept_small(qapp, tmp_path):
    thumbs = InputThumbs()
    path = str(make_fake_image(tmp_path / "big.png", 0, size=(900, 1600)))
    assert thumbs.get(path) is None
    pump(qapp, lambda: len(thumbs) == 1, what="the picture")
    image = thumbs.get(path)
    assert max(image.width(), image.height()) == 320
    thumbs.close()
    assert thumbs.get(path) is None


def test_the_help_and_the_tooltip_know_about_it():
    from posematch.ui.new.side import _HELP

    words = " ".join(dict(_HELP)["Batch"])
    assert "drop several images" in words and "Save picks" in words


# -- the flipped switch, an engine change, a row being matched, a minimised window ------------------
def test_the_flipped_switch_and_the_main_windows_menu_follow_each_other(qapp, ready, tmp_path):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 2))
    entries = [e for item in batch.list.batch.items for e in item.row.entries]
    assert any(e.mirrored for e in entries)

    def flip_action(menu):
        window.shortlist.fill_selection_menu(entries, menu)
        return next(a for a in menu.actions() if a.text() == SAVE_FLIPPED_TEXT)

    menu = QMenu()
    action = flip_action(menu)
    assert action.isChecked() and batch.flip_switch.isChecked()
    action.setChecked(False)
    assert not window.settings.save_flipped and not batch.flip_switch.isChecked()
    action.setChecked(True)
    assert window.settings.save_flipped and batch.flip_switch.isChecked()
    batch.flip_switch.setChecked(False)
    assert not window.settings.save_flipped and not flip_action(QMenu()).isChecked()
    saved = json.loads((tmp_path / "data" / "settings.json").read_text(encoding="utf-8"))
    assert saved["save_flipped"] is False


def test_an_engine_change_shows_the_new_engines_counts(qapp, ready, tmp_path, monkeypatch):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 1))
    forgotten = []
    monkeypatch.setattr(window.host, "forget_batch", lambda: forgotten.append(True))
    window.input_panel._input_path = None  # no search: the other engine is never loaded
    window._apply_engine("rtmw3d-x-flip", "cpu", 5)
    assert window.host.engine_id != "fake-v1" and forgotten and not batch.list.rankable
    assert "(0 analysed images, RTMW3D)" in batch.library_note.text(), batch.library_note.text()
    assert not batch.start_button.isEnabled() and "no analysed images" in batch.start_hint.text()
    window._apply_engine("fake", "cpu", 5)
    assert "(7 analysed images, FAKE)" in batch.library_note.text(), batch.library_note.text()
    assert batch.start_button.isEnabled()


def test_save_is_off_while_a_row_is_matched_to_another_person(qapp, ready, tmp_path, monkeypatch):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 1, second_person=True))
    item = batch.list.batch.items[0]
    monkeypatch.setattr(window.host, "rank_batch_row", lambda *args: True)  # the answer is on its way
    out = tmp_path / "out"
    out.mkdir()
    window.settings.save_to_dir = str(out)
    for answer in ("ranked", "failed"):
        assert batch.save_button.isEnabled()
        batch.list.person_chosen.emit(0, 1 if item.row.person == 0 else 0)
        assert item.asked is not None and not batch.save_button.isEnabled()
        assert batch.save_hint.isVisible()
        assert batch.save_hint.text() == batch_window_module.SAVE_WHILE_MATCHING
        batch.menu = None
        batch.ask_save()
        batch.save_to(str(out))
        assert batch.menu is None and not window.shortlist.saving and not os.listdir(out)
        if answer == "ranked":
            batch._on_ranked(batch._token, 0, item.row)
        else:
            batch._on_rank_failed(batch._token, 0, HostError.from_exception(RuntimeError("no")))
        assert batch.save_button.isEnabled() and batch.save_hint.isHidden()


@pytest.mark.parametrize("how", ["button", "drop"])
def test_a_minimised_batch_window_comes_back(qapp, ready, tmp_path, how):
    window = ready()
    batch = opened(window)
    batch.showMinimized()
    qapp.processEvents()
    assert batch.isMinimized()
    if how == "button":
        window.input_panel.batch_button.click()
    else:
        window.input_panel.drop_zone.filesDropped.emit(images(tmp_path, 2))
    assert batch.isVisible() and not batch.isMinimized()


def test_the_batchs_compare_view_hears_about_flipped_copies(qapp, ready, tmp_path, monkeypatch):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 1))
    batch.list.open_requested.emit(0, 1)
    compare = batch.compare
    entry = compare.current_entry()
    notes = []
    monkeypatch.setattr(compare, "show_note", lambda tone, text: notes.append((tone, text)))
    monkeypatch.setattr(window.flipped_copies, "get", lambda path: None)
    monkeypatch.setattr(window.flipped_copies, "request", lambda path: None)
    assert compare.drag_mime_provider(entry, True) is None and "still being made" in notes[-1][1]
    window.flipped_copies.ready.emit(entry.path, "copy.png")
    assert notes[-1] == ("muted", "The flipped copy is ready to drag.")
    del notes[:]
    window.flipped_copies.failed.emit("another.png", "No room.")
    assert not notes
    window.flipped_copies.failed.emit(entry.path, "No room.")
    assert notes == [("error", "The flipped copy could not be made. No room.")]


# -- rows: what is clicked stays, short rows, the keys' place is seen ------------------------------
def test_a_click_on_a_row_partly_off_screen_does_not_scroll(qapp, ready, tmp_path):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 6))
    view = batch.list
    settle(qapp, 0.1)
    bar = view.verticalScrollBar()

    def cut_off(row: int) -> None:
        """Scroll so that only the upper part of the row's tiles is seen."""
        bar.setValue(0)
        bar.setValue(view.places(row).tiles[0].top() - view.viewport().height() + 60)
        assert view.places(row).card.bottom() > view.viewport().height()

    for row, where in ((3, "tile"), (2, "picture")):  # a row that is not the current one yet
        cut_off(row)
        before = bar.value()
        places = view.places(row)
        pos = places.tiles[0].topLeft() + QPoint(60, 30) if where == "tile" else places.thumb.center()
        assert view.viewport().rect().contains(pos), where
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=pos)
        settle(qapp, QApplication.doubleClickInterval() / 1000 + 0.3)  # Qt also scrolls late
        assert view.currentIndex().row() == row and bar.value() == before, where
        assert view.hasAutoScroll()
    cut_off(4)
    before = bar.value()
    pos = view.places(4).tiles[0].topLeft() + QPoint(60, 30)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    QTest.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    assert bar.value() == before and view.batch.items[4].left_out == set()
    assert batch.compare is not None and batch.compare.isVisible()
    batch.compare.close()
    QTest.keyClick(view, Qt.Key.Key_Down)  # the keys still bring their row into view
    assert view.currentIndex().row() == 5 and bar.value() != before


def test_a_row_without_matches_is_only_as_high_as_it_needs(qapp, ready, tmp_path):
    window = ready()
    nobody = str(make_fake_image(tmp_path / "in" / "nobody.png", 0, no_person=True))
    paths = images(tmp_path, 2)
    batch = opened(window, [paths[0], nobody, paths[1]])
    batch.resize(900, 600)
    batch.top_n_spin.setValue(10)
    batch.start_button.click()
    finished(qapp, batch)
    settle(qapp, 0.1)
    view = batch.list
    full, short, after = (view.visualRect(view.batch.index(n)) for n in range(3))
    assert short.height() < full.height() and short.height() < view.viewport().height()
    assert short.height() < 260, short.height()
    assert after.top() == short.bottom() + 1  # the rows below moved up
    assert view.places(1).name.bottom() < view.places(1).card.bottom()


def test_rows_not_reached_are_short(qapp, ready, tmp_path):
    engine = StepEngine()
    window = ready(engine)
    batch = opened(window, images(tmp_path, 4))
    batch.top_n_spin.setValue(10)
    batch.start_button.click()
    pump(qapp, engine.waiting_for(1), what="the first image")
    view = batch.list
    settle(qapp, 0.1)
    full = view.visualRect(view.batch.index(3)).height()  # waiting: it may still get tiles
    batch.stop_button.click()
    engine.step(10)
    finished(qapp, batch)
    settle(qapp, 0.1)
    assert batch.list.batch.items[3].row is None
    assert view.visualRect(view.batch.index(3)).height() < full
    batch.start_button.click()  # and full again in the next batch
    batch.discard_dialog.confirm_button.click()  # the finished rows' picks were not saved
    assert not any(item.unreached for item in view.batch.items)
    engine.step(10)
    finished(qapp, batch)


def test_the_reason_of_a_row_stands_at_its_top(qapp):
    class Painter:
        def setFont(self, font):
            pass

        def setPen(self, pen):
            pass

        def drawText(self, area, flags, text):
            self.flags = flags

    painter = Painter()
    batch_window_module.BatchList._reason(painter, QRect(0, 0, 100, 500), "Nobody.")
    assert painter.flags & int(Qt.AlignmentFlag.AlignTop)


def looks(view) -> QImage:
    return view.viewport().grab().toImage()


@pytest.mark.parametrize("people", [1, 2])
def test_the_keys_place_is_seen_in_a_row_without_matches(qapp, ready, tmp_path, people):
    window = ready()
    if people == 1:
        paths = [str(make_fake_image(tmp_path / "in" / "nobody.png", 0, no_person=True))]
    else:
        paths = images(tmp_path, 1, second_person=True)
    batch = run_batch(qapp, window, paths)
    view = batch.list
    item = view.batch.items[0]
    if people == 2:  # nothing passes the filters, but another person can be chosen
        item.row = dataclasses.replace(item.row, entries=(), error="No match passes the filters.")
        view.batch.changed(0)
    view.column = 0  # as Start leaves it
    view.clearFocus()
    settle(qapp, 0.3)
    without = looks(view)
    view.setFocus(Qt.FocusReason.TabFocusReason)
    view.column = 0
    qapp.processEvents()
    assert view.hasFocus() and looks(view) != without
    if people == 2:
        QTest.keyClick(view, Qt.Key.Key_Space)
        assert view.column == CHOOSER and view.menu is not None
        view.menu.close()


def test_left_and_right_scroll_to_the_tile(qapp, ready, tmp_path):
    window = ready()
    batch = opened(window, images(tmp_path, 3))
    batch.resize(900, 600)
    batch.top_n_spin.setValue(10)
    batch.start_button.click()
    finished(qapp, batch)
    settle(qapp, 0.1)
    view = batch.list
    tiles = view.places(1).tiles
    last = len(tiles) - 1
    assert tiles[last].top() > tiles[0].bottom()  # the tiles take two lines
    view.setFocus(Qt.FocusReason.TabFocusReason)
    QTest.keyClick(view, Qt.Key.Key_Down)
    bar, height = view.verticalScrollBar(), view.viewport().height()
    bar.setValue(bar.value() + view.places(1).tiles[last].top() - height + 20)  # the second line is off
    assert view.places(1).tiles[last].bottom() > height
    for _ in range(last):
        QTest.keyClick(view, Qt.Key.Key_Right)
    area = view.places(1).tiles[last]
    assert view.column == last and area.top() >= 0 and area.bottom() < height, area
    bar.setValue(bar.value() + view.places(1).tiles[0].bottom() - 20)  # now the first line is off
    for _ in range(last):
        QTest.keyClick(view, Qt.Key.Key_Left)
    area = view.places(1).tiles[0]
    assert view.column == 0 and area.top() >= 0 and area.bottom() < height, area


def test_with_grouping_on_a_row_has_no_two_similar_matches(qapp, ready, tmp_path):
    window = ready()
    folder = tmp_path / "refs"
    for i in range(4):  # a burst, nearest to the input
        make_fake_image(folder / f"burst{i}.png", -40 + 0.3 * i)
    analyse(qapp, window)
    batch = run_batch(qapp, window, images(tmp_path, 1))

    def bursts() -> int:
        entries = batch.list.batch.items[0].row.entries
        assert len(entries) == 3
        return sum(Path(e.path).name.startswith("burst") for e in entries)

    assert not batch.batch_settings().group and bursts() == 3
    window.controls.search.group_switch.setChecked(True)
    window.controls.search.limit_slider.setValue(90)
    assert (batch.batch_settings().group, batch.batch_settings().group_limit) == (True, 90.0)
    batch.start_button.click()
    batch.discard_dialog.confirm_button.click()  # the first batch's picks were not saved
    finished(qapp, batch)
    assert bursts() == 1


@pytest.mark.parametrize("ui", ["old", "new"])
def test_a_score_of_100_is_written_out_beside_the_mirrored_badge(qapp, ready, tmp_path, monkeypatch, ui):
    window = ready(settings=looking(ui))
    batch = run_batch(qapp, window, images(tmp_path, 1))
    item = batch.list.batch.items[0]
    best = dataclasses.replace(item.row.entries[0], total=100.0, mirrored=True)
    item.row = dataclasses.replace(item.row, entries=(best, *item.row.entries[1:]))
    drawn, badges = [], []
    line = batch_list_module.BatchList._line

    def spy(p, area, text, token, font):
        drawn.append((text, area, QFontMetrics(font).horizontalAdvance(text)))
        line(p, area, text, token, font)

    monkeypatch.setattr(batch.list, "_line", spy)
    monkeypatch.setattr(batch_list_module.ResultDelegate, "_badge", staticmethod(lambda p, area: badges.append(area)))
    batch.list.viewport().grab()
    [(area, width)] = [(area, width) for text, area, width in drawn if text == "100"]
    assert width <= area.width()
    font = QFontMetrics(theme.font("badge"))
    pill = font.horizontalAdvance("Mirrored") + 2 * theme.pick(8, 10) + theme.ICON_SM + theme.pick(4, 6) + theme.pick(2, 0)
    assert badges and badges[0].right() - pill >= area.right()


def test_page_up_and_page_down_move_by_what_fits_at_least_one_row(qapp, ready, tmp_path):
    window = ready(settings=looking("old"))
    batch = opened(window, images(tmp_path, 6))
    batch.top_n_spin.setValue(10)
    batch.start_button.click()
    finished(qapp, batch)
    view = batch.list
    for size in ((900, 640), (1100, 720), (1100, 1000)):
        batch.resize(*size)
        settle(qapp, 0.1)
        view.setFocus(Qt.FocusReason.TabFocusReason)
        view.setCurrentIndex(view.batch.index(0))
        rows = max(1, view.viewport().height() // view.visualRect(view.batch.index(0)).height())
        QTest.keyClick(view, Qt.Key.Key_PageDown)
        assert view.currentIndex().row() == rows, size
        QTest.keyClick(view, Qt.Key.Key_PageUp)
        assert view.currentIndex().row() == 0, size


def test_after_results_start_is_called_start_again(qapp, ready, tmp_path):
    window = ready()
    batch = opened(window, images(tmp_path, 1))
    assert batch.start_button.text() == "Start" and batch.start_hint.isHidden()
    batch.start_button.click()
    finished(qapp, batch)
    assert batch.start_button.text() == "Start again"
    assert batch.start_hint.isVisible()
    assert batch.start_hint.text() == "Start again matches every image anew and picks every match."
    batch.clear_button.click()
    batch.discard_dialog.confirm_button.click()  # the picks were not saved
    assert batch.start_button.text() == "Start" and batch.start_hint.text() == "Add images to match."


# -- what the settings, drops and locks must keep ------------------------------------------------
def test_the_batch_takes_the_hidden_marks_everyone_the_options_and_mirroring(qapp, ready, tmp_path):
    window = ready()
    batch = opened(window, images(tmp_path, 1))
    plain = batch.batch_settings()
    assert plain.allow_mirror and not plain.everyone and plain.query.is_default
    assert not plain.filters.hidden
    search_options = window.controls.search
    window.shortlist.set_mark(["a hidden picture"], "hidden", True)
    pump(qapp, lambda: window.shortlist.store.marks.keys("hidden"), what="the mark")
    window.controls.mirror_switch.setChecked(False)
    search_options.everyone_switch.setChecked(True)
    search_options.facing_combo.setCurrentIndex(1)
    search_options.legs_chip.setChecked(True)
    settings = batch.batch_settings()
    assert settings.filters.hidden == frozenset({"a hidden picture"}) and settings.filters.legs_in_frame
    assert settings.everyone and not settings.allow_mirror
    assert settings.query == window.controls.query_options() and not settings.query.is_default


class Drag:
    """A drag as Qt gives it, ``source`` being the widget of this app it started in."""

    def __init__(self, files, source=None) -> None:
        self._mime = QMimeData()
        self._mime.setUrls([QUrl.fromLocalFile(str(f)) for f in files])
        self._source = source
        self.accepted = False

    def source(self):
        return self._source

    def mimeData(self):  # noqa: N802
        return self._mime

    def acceptProposedAction(self):  # noqa: N802
        self.accepted = True


def test_both_windows_take_drops_but_never_a_result_of_this_app(qapp, ready, tmp_path):
    window = ready()
    batch = opened(window)
    paths = images(tmp_path, 2)
    for target in (window, batch):
        assert target.acceptDrops()
        outside = Drag(paths)
        target.dragEnterEvent(outside)
        assert outside.accepted
        own = Drag(paths, source=window.results)
        target.dragEnterEvent(own)
        target.dropEvent(own)
        assert not own.accepted
    assert batch.list.batch.items == []


def test_a_batch_keeps_the_saved_results_the_libraries_and_save_off(qapp, ready, tmp_path):
    engine = StepEngine()
    window = ready(engine)
    batch = opened(window, images(tmp_path, 3))
    batch.start_button.click()
    pump(qapp, engine.waiting_for(1), what="the first image")
    engine.step(1)
    pump(qapp, lambda: batch._done() == 1, what="the first row")
    assert batch.save_button.isHidden() or not batch.save_button.isEnabled()
    assert not batch.save_button.isEnabled()
    assert batch.save_hint.text() == batch_window_module.SAVE_WHILE_RUNNING
    out = tmp_path / "out"
    out.mkdir()
    batch.save_to(str(out))
    assert not window.shortlist.saving and not os.listdir(out)

    window._confirm_clear_results()
    assert window.clear_dialog is None
    window._clear_results()  # the question was open when the batch started
    assert not window.clearing and "batch" in window.note.toolTip().lower()
    window.library_panel._remove_library("Poses")
    assert not window.library_panel.removing and window.library_panel.current_library() == "Poses"
    engine.step(10)
    finished(qapp, batch)


# -- what compare and the outline show -----------------------------------------------------------
def test_compare_uses_the_batchs_settings_and_the_rows_person(qapp, ready, tmp_path):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 1, second_person=True))
    view = batch.list
    view.person_chosen.emit(0, 1)
    pump(qapp, lambda: view.batch.items[0].asked is None, what="the row matched again")
    started = batch._settings
    window.controls.pose_slider.setValue(5)
    window.controls.mirror_switch.setChecked(False)
    view.setFocus(Qt.FocusReason.TabFocusReason)
    view.column = 0
    QTest.keyClick(view, Qt.Key.Key_Return)
    assert batch.compare is not None and batch.compare.isVisible()
    context = batch.compare._ctx
    assert context.query_index == 1 and context.entry is view.batch.items[0].row.entries[0]
    assert context.weights == started.weights != window.controls.weights()
    assert context.allow_mirror is True
    assert context.query_person.bbox == view.batch.items[0].row.people[1].bbox


def test_the_outline_is_round_the_person_matched(qapp, ready, tmp_path):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 1, second_person=True))
    view = batch.list
    item = view.batch.items[0]
    pump(qapp, lambda: view.inputs.get(item.path) is not None, what="the input's picture")

    class Painter:
        def __init__(self):
            self.boxes = []

        def drawRect(self, box):  # noqa: N802
            self.boxes.append(box)

        def __getattr__(self, name):
            return lambda *args: None

    def middle(person: int) -> float:
        item.row = dataclasses.replace(item.row, person=person)
        painter = Painter()
        view._picture(painter, QRect(0, 0, 320, 320), item)
        return painter.boxes[-1].center().x()

    first, second = (p.bbox[0] + p.bbox[2] for p in item.row.people)
    assert first != second
    assert (middle(0) < middle(1)) == (first < second) and middle(0) != middle(1)
    item.row = dataclasses.replace(item.row, person=0)
    item.asked = 1  # while the other one is being matched, the outline is already round them
    painter = Painter()
    view._picture(painter, QRect(0, 0, 320, 320), item)
    assert painter.boxes[-1].center().x() == middle(1)


def test_the_tiles_wrap_and_the_row_grows_with_them(qapp, ready, tmp_path):
    window = ready()
    batch = opened(window, images(tmp_path, 1))
    batch.top_n_spin.setValue(5)
    batch.start_button.click()
    finished(qapp, batch)
    view = batch.list
    batch.resize(1600, 720)
    settle(qapp, 0.1)
    wide = view.visualRect(view.batch.index(0)).height()
    batch.resize(900, 720)
    settle(qapp, 0.1)
    places = view.places(0)
    assert view.visualRect(view.batch.index(0)).height() > wide
    assert len(places.tiles) == 5 and all(places.card.contains(tile) for tile in places.tiles)


def test_showing_the_window_reads_the_state_again(qapp, ready, tmp_path, monkeypatch):
    window = ready()
    batch = opened(window, images(tmp_path, 1))
    assert batch.start_button.isEnabled()
    batch.close()
    monkeypatch.setattr(type(window.library_panel), "is_running", lambda _self: True)
    batch.show()
    assert not batch.start_button.isEnabled() and "analysis" in batch.start_hint.text()
    monkeypatch.undo()


def test_clear_drops_the_input_pictures(qapp, ready, tmp_path):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 2))
    pump(qapp, lambda: len(batch.list.inputs) > 0, what="an input's picture")
    batch.clear_button.click()
    batch.discard_dialog.confirm_button.click()  # the picks were not saved
    assert len(batch.list.inputs) == 0
