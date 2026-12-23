"""Second audit of 2026-12, the window: unreadable saved libraries, library names, the run's
summary, the card picked, the narrow new look, the compare view and the smaller messages."""

from __future__ import annotations

import dataclasses
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtWidgets import QMenu

from posematch import gpu
from posematch.engine.fake import make_fake_image
from posematch.gpu import Card
from posematch.library import add_sources
from posematch.library.datadir import DB_NAME
from posematch.library.index import IndexSummary
from posematch.library.rank import GROUP_ORDER, GroupEntry, RankResult
from posematch.ui import app as ui_app
from posematch.ui import dialogs, handover, theme
from posematch.ui import settings as settings_module
from posematch.ui.controls import ControlsPanel
from posematch.ui.errors import HostError
from posematch.ui.library_panel import LibraryPanel
from posematch.ui.main_window import INPUT_FAILED, MIN_SIZE, NO_PERSON
from posematch.ui.names import device_label
from posematch.ui.results import ResultsPanel
from posematch.ui.settings import Settings

from qtutil import pump, settle
from test_ui_compare import (  # noqa: F401 - fixtures
    centre, click, env, load_images, make_window, mouse, point_of, with_distinct_second_person,
)
from test_ui_flow import CARDS, SlowFake, build, create_library, reference_folder, windows  # noqa: F401


def _panel(tmp_path, *names, settings=None):
    make_fake_image(tmp_path / "refs" / "a.png", 0)
    for name in names:
        add_sources(tmp_path / "data", name, [tmp_path / "refs"])
    return LibraryPanel(tmp_path / "data", settings or Settings(), "fake-v1", "fake")


# -- the library panel ------------------------------------------------------------------------


def test_a_damaged_database_is_a_message_and_the_window_opens(qapp, tmp_path, build):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / DB_NAME).write_bytes(b"this is not a database at all" * 100)
    window = build(settings=Settings(engine="fake", device="cpu", last_library="Poses"))
    panel = window.library_panel
    assert DB_NAME in panel.message.text() and not panel.message.isHidden()
    assert "could not be read" in panel.info.text()
    assert window.settings.last_library == "Poses"
    panel.open_new_dialog()
    dialog = panel.dialog
    dialog.name_edit.setText("New")
    (tmp_path / "x").mkdir()
    dialog.add_path(tmp_path / "x")
    dialog.save()
    assert DB_NAME in dialog.error_label.text()
    dialog.reject()


def test_a_busy_database_keeps_the_list_and_the_choice(qapp, tmp_path, monkeypatch):
    from posematch.ui import library_panel

    panel = _panel(tmp_path, "A", "B")
    panel.refresh(select="B")
    chosen = []
    panel.library_selected.connect(chosen.append)
    real = library_panel.list_libraries

    def locked(_data):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(library_panel, "list_libraries", locked)
    assert panel.refresh() is False
    assert panel.current_library() == "B" and panel.combo.count() == 2 and chosen == []
    assert "locked" in panel.message.text()
    monkeypatch.setattr(library_panel, "remove_library", lambda *a: locked(a))
    panel._remove_library("B")
    pump(qapp, lambda: not panel.removing, what="the removal")
    assert "locked" in panel.message.text()
    monkeypatch.setattr(library_panel, "list_libraries", real)
    panel.refresh()
    assert panel.message.text() == ""  # it is over


def test_a_library_typed_in_another_case_is_the_one_selected(qapp, tmp_path):
    panel = _panel(tmp_path, "Alpha", "Poses")
    chosen, edited = [], []
    panel.library_selected.connect(chosen.append)
    panel.library_edited.connect(lambda: edited.append(1))
    panel._saved("poses")
    assert panel.current_library() == "Poses" and chosen == ["Poses"] and not edited


def test_letters_the_store_keeps_apart_stay_apart(qapp, tmp_path):
    panel = _panel(tmp_path, "É", "é")
    for name in ("é", "É"):
        panel.refresh(select=name)
        assert panel.current_library() == name


def test_the_summary_names_what_was_skipped(qapp, tmp_path):
    panel = _panel(tmp_path, "L")
    panel.show_summary(IndexSummary(members=3, already_valid=1, not_listed=2, missing_sources=[r"X:\gone"],
                                    incomplete_sources=[(r"D:\part", "denied")], unusable_names=["bad\udc80.png"]))
    text = panel.summary.text()
    assert "Everything was already analysed" not in text
    for part in (r"X:\gone", r"D:\part", "denied", "2 files were skipped", r"bad\udc80.png"):
        assert part in text
    panel.show_summary(IndexSummary(members=3, already_valid=3))
    assert panel.summary.text() == "Everything was already analysed (3 files)."


# -- the window -------------------------------------------------------------------------------


@pytest.mark.parametrize("engine,wanted", [("nlf-l", "auto"), ("fake", "cpu"), ("rtmw3d-x", "cpu")])
def test_a_saved_cpu_does_not_break_an_engine_that_needs_a_card(qapp, tmp_path, windows, engine, wanted):
    from posematch.ui.main_window import MainWindow

    window = MainWindow(tmp_path / "data", Settings(engine="rtmw3d-x", device="cpu"), engine=engine,
                        runner_factory=lambda *a: None, card_lister=lambda: list(CARDS))
    windows.append(window)
    assert window.device == wanted


def test_a_cpu_engine_does_not_forget_the_card(qapp, tmp_path, build):
    card = CARDS[0].name
    window = build(settings=Settings(engine="nlf-l", device=card), engine="nlf-l", device=card)
    window._on_settings_applied({"engine": "rtmw3d-x", "device": "cpu"})
    assert window.device == "cpu"
    saved = json.loads((window.data_dir / "settings.json").read_text(encoding="utf-8"))
    assert (saved["engine"], saved["device"]) == ("rtmw3d-x", card)


def test_a_failed_run_shows_the_results_again(qapp, tmp_path, build):
    window = build()
    create_library(qapp, window, reference_folder(tmp_path))
    window._on_index_failed(window._next("index"), HostError("stopped", "Stopped", "x"))
    query = make_fake_image(tmp_path / "q.png", 0)
    window.library_panel.analyse_button.click()
    pump(qapp, lambda: not window.library_panel.is_running(), what="the run")
    window._start_search(str(query))
    pump(qapp, lambda: window.results.model.rowCount() > 0, what="results")
    window._invalidate()  # what starting a run does
    window._on_index_failed(window._next("index"), HostError("worker_lost", "Lost", "x"))
    pump(qapp, lambda: window._refset is not None and window.results.model.rowCount() > 0, what="results again")


def test_the_empty_results_keep_their_reason_after_a_library_change(qapp, tmp_path, build):
    window = build()
    make_fake_image(tmp_path / "none.png", 0, no_person=True)
    window._start_search(str(tmp_path / "none.png"))
    pump(qapp, lambda: not window._searching, what="the search")
    window._reload_and_rescore()
    assert window.results.empty.text() == NO_PERSON
    (tmp_path / "bad.png").write_bytes(b"x")
    window._start_search(str(tmp_path / "bad.png"))
    pump(qapp, lambda: not window._searching, what="the failed search")
    window._reload_and_rescore()
    assert window.results.empty.text() == INPUT_FAILED


def test_a_run_counts_after_an_engine_switch(qapp, tmp_path):
    from posematch.engine.fake import FakeEngine
    from posematch.library import index_library

    panel = _panel(tmp_path, "L")
    index_library(tmp_path / "data", "L", FakeEngine(), "cpu")
    panel.set_engine("fake-v1", "fake")
    assert panel.info.text().startswith("1 of 1 ")


def test_a_failed_save_of_the_look_is_still_shown_after_the_switch(qapp, build, monkeypatch):
    window = build()
    monkeypatch.setattr(settings_module, "save", lambda *a: (_ for _ in ()).throw(OSError("read-only")))
    window.switch_look(True)
    assert "read-only" in window.note.text()


def test_clear_follows_a_run_while_the_settings_are_open(qapp, build):
    window = build()
    window.open_settings()
    dialog = window.settings_dialog
    window._set_running(True, "L")
    assert not dialog.clear_button.isEnabled() and not dialog.clear_note.isHidden()
    window._set_running(False)
    assert dialog.clear_button.isEnabled() and dialog.clear_note.isHidden()
    dialog.reject()


# -- cards ------------------------------------------------------------------------------------


def _settings_dialog(qapp, device, cards, engine="nlf-l"):
    dialog = dialogs.SettingsDialog(Settings(engine=engine, device=device), lambda: list(cards))
    pump(qapp, lambda: not dialog.cards_pending(), what="the cards")
    return dialog


def test_the_exact_card_name_wins():
    cards = [Card(0, "RTX 4060 Ti", "GPU-a", 1, 2), Card(1, "RTX 4060", "GPU-b", 1, 2)]
    assert dialogs.pick_card(cards, "rtx 4060") is cards[1]
    assert dialogs.pick_card(cards, "4060 ti") is cards[0]


def test_a_card_that_is_gone_can_be_replaced_with_apply(qapp):
    dialog = _settings_dialog(qapp, "RTX 3090", CARDS)
    assert "RTX 3090 was not found" in dialog.card_note.text()
    assert dialog.changed() == {"device": CARDS[1].name}
    dialog = _settings_dialog(qapp, "auto", CARDS)
    assert dialog.changed() == {} and dialog.card_note.isHidden()


def test_two_cards_of_one_name_can_both_be_chosen(qapp):
    cards = [Card(0, "RTX 4090", "GPU-aaa", 1, 2), Card(1, "RTX 4090", "GPU-bbb", 3, 4)]
    dialog = _settings_dialog(qapp, "RTX 4090", cards)
    assert dialog.changed() == {} and dialog.card_combo.currentIndex() == 0
    dialog.card_combo.setCurrentIndex(1)
    assert dialog.changed() == {"device": "GPU-bbb"} and gpu.find_card("GPU-bbb", cards) is cards[1]
    assert _settings_dialog(qapp, "GPU-bbb", cards).card_combo.currentIndex() == 1
    assert device_label("GPU-12345678-aaaa") == "Card GPU-12345678"


def test_only_the_full_card_is_left_out_of_the_choice(qapp):
    cards = [("RTX 4060", 10), ("RTX 4060 Ti", 9000)]
    error = HostError("not_enough_vram", "t", "m", card_name="RTX 4060", cards=cards)
    assert list(dialogs.VramDialog(error).card_buttons) == ["RTX 4060 Ti"]


def test_every_file_that_cannot_be_added_is_named(qapp, tmp_path):
    dialog = dialogs.LibraryDialog(tmp_path / "data")
    good = make_fake_image(tmp_path / "ok.png", 0)
    dialog.add_files([str(tmp_path / "a.txt"), str(tmp_path / "b.txt"), str(good)])
    assert dialog.paths() == [str(good)]
    assert "a.txt" in dialog.error_label.text() and "b.txt" in dialog.error_label.text()


# -- layout -----------------------------------------------------------------------------------


@pytest.mark.parametrize("page", [75, 90, 110])
def test_nothing_is_cut_in_the_new_look_at_the_smallest_window(qapp, build, page):
    window = build()
    window.switch_look(True)
    window.set_page_size(page)
    window.resize(*MIN_SIZE)
    # at 110% every group at once needs more height than the smallest window has
    window.results.set_result(_everything(GROUP_ORDER[:3] if page == 110 else GROUP_ORDER))
    settle(qapp, 0.1)
    c = window.controls
    for stepper in (c.min_score_stepper, c.top_n_stepper):
        assert stepper.width() >= stepper.minimumSizeHint().width()
        assert c.rect().contains(stepper.mapTo(c, QPoint(stepper.width() - 1, stepper.height() - 1)))
    _chips_apart(window.results)
    window.switch_look(False)
    settle(qapp, 0.1)
    _chips_apart(window.results)
    assert len({c.min_score_stepper.mapTo(c, QPoint()).y(), c.top_n_stepper.mapTo(c, QPoint()).y()}) == 1


def _everything(keys=GROUP_ORDER) -> RankResult:
    groups = {key: [GroupEntry("a.png", "a")] * 1000 for key in keys}
    return RankResult("L", "fake-v1", {}, 9000, 3, 0.0, groups=groups)


def _chips_apart(panel: ResultsPanel) -> None:
    chips = list(panel._chips.values())
    assert len(chips) >= 2
    for i, a in enumerate(chips):
        assert a.width() >= a.sizeHint().width()
        assert panel.chip_widget.rect().contains(a.geometry())
        assert not any(a.geometry().intersects(b.geometry()) for b in chips[i + 1:])


def test_the_chips_follow_another_result(qapp):
    panel = ResultsPanel()
    panel.resize(500, 500)
    panel.show()
    panel.set_result(_everything())
    settle(qapp, 0.05)
    _chips_apart(panel)
    panel.set_result(RankResult("L", "fake-v1", {}, 1, 0, 0.0, groups={"unreadable": [GroupEntry("a", "a")]}))
    settle(qapp, 0.05)
    assert len(panel.chip_widget.children()) >= 2 and len(panel._chips) == 2
    assert panel.chip_row.count() == 2


def test_a_missing_thumbnail_is_tried_again(qapp, tmp_path):
    panel = ResultsPanel()
    thumb = tmp_path / "t.png"
    assert panel.cache.get(str(thumb)) is None
    make_fake_image(thumb, 0)
    panel.set_result(None)
    assert panel.cache.get(str(thumb)) is not None


def test_scored_but_nothing_comparable_says_so(qapp):
    panel = ResultsPanel()
    panel.set_result(RankResult("L", "fake-v1", {}, 2, 2, 0.0, groups={}))
    assert "Not enough of the body" in panel.empty.text()


# -- compare ----------------------------------------------------------------------------------


def test_a_drag_does_not_change_the_person(qapp, env, make_window, monkeypatch):
    with_distinct_second_person(monkeypatch)
    window = make_window()
    window.show_entry(env.ctx(env.entry("a_front.png")))
    load_images(qapp, window)
    drags = []
    window.reference_view.drag_requested.connect(lambda: drags.append(window.reference_pick()))
    monkeypatch.setattr(window, "_start_drag", lambda: None)
    view, start = window.reference_view, point_of(window.reference_view, *centre(window._ref_people[1]))
    mouse(view, QEvent.Type.MouseButtonPress, start)
    mouse(view, QEvent.Type.MouseMove, start + QPointF(60, 0), button=Qt.MouseButton.NoButton)
    mouse(view, QEvent.Type.MouseButtonRelease, start + QPointF(60, 0), buttons=Qt.MouseButton.NoButton)
    assert drags == [0] and window.reference_pick() == 0
    click(view, start)
    assert window.reference_pick() == 1


def test_the_unflipped_view_names_the_flipped_difference(qapp, env, make_window):
    window = make_window()
    window.show_entry(env.ctx(env.entry("d_m30_rarm.png")))
    assert window.facing_diff.text().startswith("The two differ")
    window.flip_switch.click()
    assert window.facing_diff.text().startswith("Flipped, the two differ")


@pytest.mark.parametrize("page", [75, 90, 110])
def test_the_new_look_compare_side_and_header_fit(qapp, env, make_window, page):
    theme.set_look(True, page)
    theme.apply(qapp, theme.DARK)
    window = make_window()
    window.resize(1000, 640)
    entry = env.entry("d_m30_rarm.png")
    long = str(Path(entry.path).with_name("x" * 200 + ".png"))
    window.show_entry(env.ctx(dataclasses.replace(entry, path=long)))
    settle(qapp, 0.1)
    body = window.side_card.findChild(type(window.score_block), "compareSide")
    viewport = body.parentWidget()
    assert body.minimumSizeHint().width() <= viewport.width()
    assert window.width() == 1000
    assert window.header_name.text() == "x" * 200 + ".png" and "…" in window.header_name.shown_text()
    assert window.header.rect().contains(window.save_button.geometry())


# -- the rest ---------------------------------------------------------------------------------


def test_weights_that_are_both_0_go_back_to_the_defaults():
    settings, warnings = settings_module.from_mapping({"pose_weight": 0, "facing_weight": 0})
    assert (settings.pose_weight, settings.facing_weight) == (Settings().pose_weight, Settings().facing_weight)
    assert len(warnings) == 1
    settings, warnings = settings_module.from_mapping({"pose_weight": 0, "facing_weight": 30})
    assert (settings.pose_weight, settings.facing_weight, warnings) == (0, 30, [])


def test_a_relative_data_folder_is_made_full(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert ui_app.resolve_data_dir(Path("d")) == Path(os.path.abspath("d"))


def test_an_ampersand_in_the_save_folder_is_shown(qapp, tmp_path, env):
    folder = tmp_path / "Tom & Ann"
    folder.mkdir()
    menu = QMenu()
    handover.add_actions(menu, env.entry("a_front.png"), flipped_shown=False,
                         settings=Settings(save_to_dir=str(folder)), save_settings=lambda: None,
                         copies=None, parent=None, notify=lambda *a: None)
    assert any("Tom && Ann" in a.text() for a in menu.actions())


def test_a_failed_load_leaves_a_working_host(qapp, tmp_path, build):
    """A search asked during a run whose model does not load gets a new runner, not the closed one."""
    from posematch.engine.errors import EngineLoadError
    from posematch.engine.runner import InProcessRunner

    made, started = [], threading.Event()

    class Failing(InProcessRunner):
        closed = False

        def analyse_file(self, path, **kwargs):
            if self.closed:
                raise EngineLoadError("RuntimeError", "this worker is closed")
            if len(made) == 1:
                started.set()
                time.sleep(0.3)
                raise EngineLoadError("RuntimeError", "no model")
            return super().analyse_file(path, **kwargs)

        def close(self):
            self.closed = True
            super().close()

    def factory(_name, device, _idle):
        made.append(Failing(SlowFake(), device))
        return made[-1]

    window = build(factory=factory)
    create_library(qapp, window, reference_folder(tmp_path, extra=False))
    window.library_panel.analyse_button.click()
    pump(qapp, started.is_set, what="the first image")
    window._start_search(str(make_fake_image(tmp_path / "q.png", 0)))
    pump(qapp, lambda: not window._searching, what="the search")
    assert window._analysis is not None and len(made) == 2, (len(made), window.input_panel.status.text())


def test_the_reason_a_run_failed_stays_after_a_read_that_works_again(qapp, tmp_path, monkeypatch):
    from posematch.ui import library_panel

    panel = _panel(tmp_path, "L")
    with monkeypatch.context() as m:
        m.setattr(library_panel, "list_libraries", lambda _d: (_ for _ in ()).throw(sqlite3.OperationalError("locked")))
        panel.refresh()
    panel.show_error(HostError("lock_held", "t", "m"))
    assert "Another analysis is running" in panel.message.text()


def test_apply_in_the_side_panel_keeps_a_failed_card_lookup_in_view(qapp, build):
    def broken():
        raise gpu.GpuError("no nvidia-smi")

    window = build(card_lister=broken)
    window.switch_look(True)
    window.open_settings()
    section = window.settings_dialog
    pump(qapp, lambda: not section.cards_pending(), what="the cards")
    section.apply()
    assert "no nvidia-smi" in section.card_note.text() and not section.card_note.isHidden()


def test_a_library_read_late_reaches_the_window(qapp, tmp_path, build, monkeypatch):
    from posematch.ui import library_panel

    _panel(tmp_path, "L")
    with monkeypatch.context() as m:
        m.setattr(library_panel, "list_libraries", lambda _d: (_ for _ in ()).throw(sqlite3.OperationalError("locked")))
        window = build()
    assert window.library_panel.current_library() is None
    window._apply_engine("fake", "cpu", 7)
    assert window.library_panel.current_library() == "L" == window.settings.last_library
