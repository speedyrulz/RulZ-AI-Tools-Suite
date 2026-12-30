"""The second screen audit (2026-12-30): keyboard focus, the question before a running batch is
lost, layout at the smallest window, words for screen readers and plain messages. Fake engines."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QAccessible
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QLineEdit

from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.imageio import ImageReadError, load_image
from posematch.library.index import IndexSummary
from posematch.ui import batch_list as batch_list_module
from posematch.ui import settings as settings_module
from posematch.ui import theme
from posematch.ui.dialogs import LibraryDialog
from posematch.ui.new.layout import RunRing
from qtutil import pump, settle
from test_batch_host import StepEngine
from test_ui_batch import images, looking, opened, ready  # noqa: F401 - the fixture, used by name
from test_ui_flow import analyse, create_library, reference_folder, search
from test_ui_flow import build, windows  # noqa: F401 - the fixtures, used by name

LOOKS = ["old", "new"]


def front(window) -> None:
    window.activateWindow()
    QApplication.processEvents()


def focus():
    return QApplication.focusWidget()


def box(widget, root) -> QRect:
    return QRect(widget.mapTo(root, QPoint(0, 0)), widget.size())


def accessible_name(widget) -> str:
    return QAccessible.queryAccessibleInterface(widget).text(QAccessible.Text.Name)


def library(qapp, tmp_path, build, ui: str, engine=None):
    window = build(engines=[engine or FakeEngine()], settings=looking(ui))
    front(window)
    create_library(qapp, window, reference_folder(tmp_path))
    front(window)
    return window


# -- Analyse and Stop ---------------------------------------------------------------------------
@pytest.mark.parametrize("ui", LOOKS)
def test_the_keyboard_goes_from_analyse_to_stop_and_back(qapp, tmp_path, build, ui):
    engine = StepEngine()
    window = library(qapp, tmp_path, build, ui, engine)
    panel = window.library_panel
    panel.analyse_button.setFocus(Qt.FocusReason.TabFocusReason)
    QTest.keyClick(panel.analyse_button, Qt.Key.Key_Space)
    pump(qapp, engine.waiting_for(1), what="the first image")
    assert focus() is panel.stop_button
    engine.step(100)
    pump(qapp, lambda: not panel.is_running(), what="the end")
    assert focus() is panel.analyse_button


def test_a_run_leaves_the_keyboard_where_the_user_put_it(qapp, tmp_path, build):
    engine = StepEngine()
    window = library(qapp, tmp_path, build, "old", engine)
    panel = window.library_panel
    panel.analyse_button.click()
    pump(qapp, engine.waiting_for(1), what="the first image")
    window.controls.pose_slider.setFocus()
    engine.step(100)
    pump(qapp, lambda: not panel.is_running(), what="the end")
    assert focus() is window.controls.pose_slider


def test_start_and_stop_of_a_batch_hand_the_keyboard_over(qapp, ready, tmp_path):
    engine = StepEngine()
    window = ready(engine)
    batch = opened(window, images(tmp_path, 3))
    batch.activateWindow()
    batch.start_button.setFocus(Qt.FocusReason.TabFocusReason)
    QTest.keyClick(batch.start_button, Qt.Key.Key_Space)
    pump(qapp, engine.waiting_for(1), what="the first image")
    assert batch.focusWidget() is batch.stop_button
    engine.step(100)
    pump(qapp, lambda: not batch.running, what="the end")
    assert batch.focusWidget() is batch.start_button


# -- quitting while a batch runs ----------------------------------------------------------------
def test_quitting_during_a_batch_asks_first(qapp, ready, tmp_path):
    engine = StepEngine()
    window = ready(engine)
    batch = opened(window, images(tmp_path, 3))
    batch.start_button.click()
    pump(qapp, engine.waiting_for(1), what="the first image")

    assert not window.close()
    question = window.quit_dialog
    assert question is not None and question.isVisible() and window.isVisible()
    assert batch.running and window.host._engine_thread.is_alive()
    assert question.title_label.text() == "Stop the batch and quit?"
    front(question)
    assert focus() is question.cancel_button
    window.close()  # asking twice shows one question
    assert window.quit_dialog is question

    QTest.keyClick(question, Qt.Key.Key_Escape)
    assert window.isVisible() and batch.running and window.quit_dialog is None

    window.close()
    engine.step(100)
    window.quit_dialog.confirm_button.click()
    assert not window.isVisible() and not window.host._engine_thread.is_alive()


def test_quitting_without_a_running_batch_asks_nothing(qapp, ready, tmp_path):
    window = ready()
    opened(window, images(tmp_path, 1))
    assert window.close() and window.quit_dialog is None


# -- the new look's side panels -----------------------------------------------------------------
@pytest.mark.parametrize("which", ["settings", "help"])
def test_tab_stays_in_an_open_side_panel(qapp, ready, tmp_path, which):
    window = ready(settings=looking("new"))
    search(qapp, window, Path(images(tmp_path, 1)[0]))
    front(window)
    window.open_settings() if which == "settings" else window.ui.open_side("help")
    settle(qapp, 0.2)
    side = window.ui.side
    for key, modifiers in ((Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier),
                           (Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)):
        seen = []
        for _ in range(14):
            QTest.keyClick(focus(), key, modifiers)
            assert side.isAncestorOf(focus()), focus()
            seen.append(focus())
        assert window.ui.side_close in seen
    if which == "settings":
        assert window.settings_dialog.engine_combo in seen
    QTest.keyClick(focus(), Qt.Key.Key_Escape)
    assert window.ui.side_kind is None


@pytest.mark.parametrize("which", ["settings", "help"])
def test_closing_a_side_panel_gives_the_keyboard_back_to_its_opener(qapp, tmp_path, build, which):
    window = library(qapp, tmp_path, build, "new")
    opener = window.settings_button if which == "settings" else window.ui.help_button
    opener.setFocus(Qt.FocusReason.TabFocusReason)
    QTest.keyClick(opener, Qt.Key.Key_Space)
    QTest.keyClick(focus(), Qt.Key.Key_Tab)
    QTest.keyClick(focus(), Qt.Key.Key_Escape)
    assert window.ui.side_kind is None and focus() is opener

    QTest.keyClick(opener, Qt.Key.Key_Space)
    window.ui.side_close.click()
    assert focus() is opener


# -- the smallest window ------------------------------------------------------------------------
def test_the_old_left_column_scrolls_instead_of_overlapping(qapp, tmp_path, build):
    window = library(qapp, tmp_path, build, "old")
    window.resize(1100, 700)
    analyse(qapp, window)
    search(qapp, window, make_fake_image(tmp_path / "q.png", 30, second_person=True))
    settle(qapp, 0.4)
    ip, lp = window.input_panel, window.library_panel
    assert box(ip.drop_zone, ip).bottom() < box(ip.status, ip).top()
    assert box(lp.sources, lp).bottom() < box(lp.add_button, lp).top()
    bar = window.ui.left.verticalScrollBar()
    assert bar.maximum() > 0
    window.resize(1280, 800)
    settle(qapp, 0.4)
    assert bar.maximum() == 0 or not bar.isVisible()


@pytest.mark.parametrize("size", [(1280, 800), (1100, 700)])
def test_the_new_look_shows_analyse_without_scrolling(qapp, tmp_path, build, size):
    window = library(qapp, tmp_path, build, "new")
    window.resize(*size)
    settle(qapp, 0.4)
    viewport = window.ui.left.viewport()
    assert box(window.library_panel.analyse_button, viewport).bottom() < viewport.height()


def test_tab_follows_the_order_on_screen_in_both_looks(qapp, tmp_path, build):
    window = library(qapp, tmp_path, build, "old")
    panel = window.library_panel
    for new, expected in ((False, panel.sources), (True, panel.analyse_button), (False, panel.sources)):
        window.switch_look(new, save=False)
        front(window)
        panel.new_button.setFocus(Qt.FocusReason.TabFocusReason)
        QTest.keyClick(panel.new_button, Qt.Key.Key_Tab)
        assert focus() is expected


# -- one primary button -------------------------------------------------------------------------
def test_the_new_look_has_one_primary_button(qapp, tmp_path, build):
    window = build(settings=looking("new"))
    panel, empty = window.library_panel, window.results.empty_button
    assert (empty._variant, panel.analyse_button._variant) == ("primary", "secondary")  # no library
    create_library(qapp, window, reference_folder(tmp_path))
    pump(qapp, lambda: "new" in panel.new_files_note.text(), what="the new-files check")
    assert (empty._variant, panel.analyse_button._variant) == ("secondary", "primary")
    analyse(qapp, window)
    pump(qapp, lambda: panel.analyse_button._variant == "secondary", what="nothing new")
    assert empty._variant == "primary"
    window.switch_look(False, save=False)
    assert panel.analyse_button._variant == "primary"


# -- words --------------------------------------------------------------------------------------
def test_a_library_with_no_images_listed_says_what_to_do(qapp, tmp_path, build):
    window = library(qapp, tmp_path, build, "old")
    panel = window.library_panel
    assert panel.info.text() == "No images listed yet. Press Analyse to find the images in your folders."
    panel.sources.setCurrentRow(0)
    panel.remove_source_button.click()
    assert panel.info.text() == "This library has no folders or files. Press Add."


@pytest.mark.parametrize("ui", LOOKS)
def test_removing_a_source_says_so_and_keeps_the_keyboard(qapp, tmp_path, build, ui):
    window = library(qapp, tmp_path, build, ui)
    panel = window.library_panel
    panel.sources.setCurrentRow(0)
    panel.remove_source_button.setFocus(Qt.FocusReason.TabFocusReason)
    QTest.keyClick(panel.remove_source_button, Qt.Key.Key_Space)
    assert focus() is panel.add_button
    assert panel.summary.text() == "Removed that folder from the library. No files were deleted."
    assert not panel.summary.isHidden()


def test_counts_of_one_are_singular(qapp, tmp_path, build):
    window = build()
    panel = window.library_panel
    panel.show_summary(IndexSummary(analysed={"engine_error": 1}, to_do=1, seconds=1.0))
    assert "1 engine error." in panel.summary.text()
    panel.show_summary(IndexSummary(analysed={}, to_do=0, already_valid=1, seconds=1.0))
    assert panel.summary.text() == "Everything was already analysed (1 file)."
    panel.show_summary(IndexSummary(analysed={}, to_do=0, already_valid=1, not_listed=1, seconds=1.0))
    assert "(1 file already analysed)" in panel.summary.text()


def test_a_source_row_keeps_the_folders_own_name(qapp, tmp_path, build):
    window = library(qapp, tmp_path, build, "old")
    sources = window.library_panel.sources
    item = sources.item(0)
    assert item.text().startswith("Folder: ") and item.toolTip() == item.text()
    assert sources.textElideMode() == Qt.TextElideMode.ElideMiddle
    assert sources.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff


def test_an_unreadable_file_is_described_in_plain_words(tmp_path):
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ImageReadError) as caught:
        load_image(bad)
    assert str(caught.value) == "broken.png: this is not an image the app can read, or it is damaged"
    assert not caught.value.temporary
    with pytest.raises(ImageReadError) as caught:
        load_image(tmp_path / "gone.png")
    assert str(caught.value).startswith("gone.png: the file could not be opened (")
    assert str(tmp_path) not in str(caught.value) and caught.value.temporary


def test_the_unreadable_table_shows_every_cell_in_full_on_hover(qapp, ready):
    window = ready()
    search(qapp, window, Path(window.data_dir).parent / "refs" / "ref_a_p30.png")
    window.results.select_group("unreadable")
    table = window.results.group_table
    for column in range(3):
        item = table.item(0, column)
        assert item.text() and item.toolTip() == item.text()
    settle(qapp, 0.2)
    assert table.columnWidth(1) > 150
    assert accessible_name(table) == "Could not read file"


@pytest.mark.parametrize("ran, percent", [((199, 200), "99"), ((999, 1000), "99"), ((2, 2), "100")])
def test_progress_says_100_only_when_done(qapp, tmp_path, build, ran, percent):
    window = build()
    window.library_panel.show_progress(*ran, "a.png")
    assert window.library_panel.progress.label().endswith(f" {percent}%")
    ring = RunRing()
    ring.set_progress(*ran)
    drawn = []
    from PySide6.QtGui import QPainter

    original = QPainter.drawText
    try:
        QPainter.drawText = lambda self, *args: drawn.append(args[-1])
        ring.grab()
    finally:
        QPainter.drawText = original
    assert drawn[-1] == percent


# -- names and focus ----------------------------------------------------------------------------
def test_a_screen_reader_gets_what_a_tile_shows(qapp, ready, tmp_path):
    window = ready()
    search(qapp, window, Path(window.data_dir).parent / "refs" / "ref_a_p30.png")
    index = window.results.model.index(0, 0)
    entry = window.results.model.rows()[0]
    words = index.data(Qt.ItemDataRole.AccessibleTextRole)
    for part in (index.data(), f"score {round(entry.total)}", f"pose {round(entry.pose)}", "facing ", "limbs"):
        assert part in words
    assert accessible_name(window.results.grid) == "Matches"


def test_the_fields_have_names(qapp, ready):
    window = ready()
    panel = window.library_panel
    assert accessible_name(panel.combo) == "Library"
    assert accessible_name(panel.sources) == "Library folders and files"
    window.open_settings()
    dialog = window.settings_dialog
    assert accessible_name(dialog.engine_combo) == "Engine"
    assert accessible_name(dialog.card_combo) == "Graphics card"
    assert accessible_name(dialog.idle_spin) == "Unload the engine after this many idle minutes"
    assert accessible_name(dialog.theme_combo) == "Theme"
    dialog.reject()
    panel.open_new_dialog()
    assert accessible_name(panel.dialog.name_edit) == "Name"
    assert accessible_name(panel.dialog.path_list) == "Folders and files"
    panel.dialog.reject()


def test_a_screen_reader_gets_the_batch_matches_and_their_state(qapp, ready, tmp_path, monkeypatch):
    window = ready()
    batch = opened(window, images(tmp_path, 2))
    batch.start_button.click()
    pump(qapp, lambda: not batch.running, what="the end")
    view = batch.list
    assert accessible_name(view) == "Batch images and their matches"
    view.setFocus()
    view.setCurrentIndex(view.batch.index(0))
    view.column = 0
    announced = []
    real = batch_list_module.QAccessible.updateAccessibility
    monkeypatch.setattr(batch_list_module.QAccessible, "updateAccessibility",
                        lambda event: (announced.append(event.child()), real(event)))

    def words():
        return view.batch.index(0).data(Qt.ItemDataRole.AccessibleTextRole)

    assert "on match 1: " in words() and "score " in words() and "picked" in words()
    QTest.keyClick(view, Qt.Key.Key_Space)
    assert "left out" in words() and announced == [0]
    QTest.keyClick(view, Qt.Key.Key_Right)
    assert announced == [0, 0]
    assert view.batch.index(1).data(Qt.ItemDataRole.AccessibleTextRole).count("score ") >= 1


@pytest.mark.parametrize("ui", LOOKS)
@pytest.mark.parametrize("mode", [theme.DARK, theme.LIGHT])
def test_lists_and_grids_show_that_they_have_the_keyboard(qapp, ready, ui, mode):
    window = ready(settings=looking(ui))
    window.set_theme(mode, save=False)
    search(qapp, window, Path(window.data_dir).parent / "refs" / "ref_a_p30.png")
    front(window)
    for widget in (window.library_panel.sources, window.results.grid, window.controls.pose_slider):
        window.library_panel.new_button.setFocus()
        settle(qapp, 0.1)
        before = widget.grab().toImage()
        widget.setFocus(Qt.FocusReason.TabFocusReason)
        settle(qapp, 0.1)
        assert widget.grab().toImage() != before, widget


@pytest.mark.parametrize("ui", LOOKS)
def test_adding_to_a_library_starts_on_add_a_folder(qapp, tmp_path, build, ui):
    window = library(qapp, tmp_path, build, ui)
    window.library_panel.open_add_dialog()
    dialog = window.library_panel.dialog
    front(dialog)
    assert isinstance(dialog, LibraryDialog) and dialog.result() == QDialog.DialogCode.Rejected
    assert focus() is dialog.add_folder_button
    assert dialog.name_edit.focusPolicy() == Qt.FocusPolicy.NoFocus
    dialog.reject()
    window.library_panel.open_new_dialog()
    front(window.library_panel.dialog)
    assert isinstance(focus(), QLineEdit)
    window.library_panel.dialog.reject()


# -- after a live switch of the look, and the lines a run leaves ----------------------------------
@pytest.mark.parametrize("size", [(1280, 800), (1100, 700)])
def test_the_new_look_reached_by_switching_shows_the_run_and_its_result(qapp, tmp_path, build, size):
    engine = StepEngine()
    window = build(engines=[engine], settings=looking("old"))
    window.resize(*size)
    create_library(qapp, window, reference_folder(tmp_path))
    window.switch_look(True, save=False)
    settle(qapp, 0.5)
    panel, viewport = window.library_panel, window.ui.left.viewport()

    def in_view(widget) -> bool:
        place = box(widget, viewport)
        return not widget.isHidden() and place.top() >= 0 and place.bottom() < viewport.height()

    assert window.input_panel.drop_zone.minimumHeight() == theme.pick(230, 160)
    assert in_view(panel.analyse_button)
    panel.analyse_button.click()
    pump(qapp, engine.waiting_for(1), what="the first image")
    settle(qapp, 0.2)
    assert in_view(panel.stop_button) and in_view(panel.progress) and in_view(panel.current_file)
    engine.step(100)
    pump(qapp, lambda: not panel.is_running() and panel.summary.isVisible(), what="the end")
    settle(qapp, 0.3)
    assert in_view(panel.summary)
    panel.sources.setCurrentRow(0)
    panel.remove_source_button.click()
    settle(qapp, 0.3)
    assert panel.summary.text().startswith("Removed that folder") and in_view(panel.summary)
    panel._show_error("Another analysis is running.")
    settle(qapp, 0.2)
    assert in_view(panel.message)
    window.switch_look(False, save=False)
    settle(qapp, 0.3)
    assert box(panel.summary, panel).top() > box(panel.analyse_button, panel).bottom() > box(panel.add_button, panel).bottom()


def test_the_old_look_keeps_its_primary_button_on_an_empty_result(qapp, tmp_path, build):
    window = library(qapp, tmp_path, build, "old")
    assert window.results.empty_button._variant == "primary"
    window.switch_look(True, save=False)
    window.switch_look(False, save=False)
    assert window.results.empty_button._variant == "primary"


def test_stopping_a_batch_from_the_keyboard_ends_on_start(qapp, ready, tmp_path):
    engine = StepEngine()
    window = ready(engine)
    batch = opened(window, images(tmp_path, 3))
    batch.activateWindow()
    batch.start_button.setFocus(Qt.FocusReason.TabFocusReason)
    QTest.keyClick(batch.start_button, Qt.Key.Key_Space)
    pump(qapp, engine.waiting_for(1), what="the first image")
    QTest.keyClick(batch.stop_button, Qt.Key.Key_Space)
    engine.step(100)
    pump(qapp, lambda: not batch.running, what="the end")
    assert batch.focusWidget() is batch.start_button
