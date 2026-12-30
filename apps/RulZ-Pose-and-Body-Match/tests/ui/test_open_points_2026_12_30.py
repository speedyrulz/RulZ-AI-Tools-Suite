"""A finished batch whose picks are not saved: quitting, Start again and Clear ask first
(2026-12-30). Nothing is asked when every pick was saved or nothing was found. Fake engines."""

from __future__ import annotations

import dataclasses

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from posematch.engine.fake import make_fake_image
from posematch.ui import batch_window as batch_window_module
from qtutil import pump
from test_ui_batch import finished, images, ready, run_batch  # noqa: F401 - the fixture, used by name
from test_ui_flow import build, windows  # noqa: F401 - the fixtures, used by name

QUIT_TITLE = "Quit without saving the batch?"


def saved(qapp, window, batch, tmp_path) -> None:
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    batch.save_to(str(out))
    pump(qapp, lambda: not window.shortlist.saving, what="the save")


def asks(window, how_many: str):
    """Closing is held back by the question, which names ``how_many``."""
    assert not window.close()
    question = window.quit_dialog
    assert question is not None and question.isVisible() and window.isVisible()
    assert question.title_label.text() == QUIT_TITLE
    assert question.message.text() == f"{how_many} matches that are not saved. Quitting loses them."
    return question


def test_quitting_with_picks_that_are_not_saved_asks(qapp, ready, tmp_path):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 3))
    batch.close()  # the Batch window closed: its matches are still there
    question = asks(window, "3 images have")
    assert question.confirm_button.text() == "Quit without saving"
    assert question.confirm_button.variant() == "danger" and question.cancel_button.text() == "Cancel"
    question.activateWindow()
    QApplication.processEvents()
    assert QApplication.focusWidget() is question.cancel_button
    window.close()  # asking twice shows one question
    assert window.quit_dialog is question
    QTest.keyClick(question, Qt.Key.Key_Escape)
    assert window.isVisible() and window.quit_dialog is None
    assert window.host._engine_thread.is_alive()
    window.close()
    window.quit_dialog.confirm_button.click()
    assert not window.isVisible() and not window.host._engine_thread.is_alive()


def test_saved_picks_ask_nothing_until_a_pick_is_added(qapp, ready, tmp_path):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 2))
    batch.list.toggle(0, 2)  # left out of the save
    saved(qapp, window, batch, tmp_path)
    assert batch.unsaved_words() == ""
    batch.list.toggle(0, 2)  # picked again: it was never written
    asks(window, "1 image has").reject()
    batch.list.toggle(0, 2)  # left out: nothing new to save
    batch.list.toggle(1, 1)  # a saved match left out: nothing new to save either
    assert window.close() and window.quit_dialog is None


def test_only_what_the_save_wrote_counts_as_saved(qapp, ready, tmp_path, monkeypatch):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 3))
    calls = []
    monkeypatch.setattr(batch_window_module.handover, "save_several",
                        lambda items, folder, **hooks: calls.append((items, hooks)))
    batch.save_to(str(tmp_path))
    items, hooks = calls[0]
    asks(window, "3 images have").reject()  # still saving: quitting would stop it
    per_image = len(batch.list.batch.items[0].row.entries)
    written = tuple((n, "x") for n in range(per_image))  # the first image's, then it was stopped
    hooks["done"](batch_window_module.handover.SeveralResult(
        written, cancelled=True, not_tried=len(items) - per_image))
    asks(window, "2 images have").reject()
    batch.save_to(str(tmp_path))
    items, hooks = calls[1]
    hooks["done"](batch_window_module.handover.SeveralResult(tuple((n, "x") for n in range(len(items)))))
    assert window.close() and window.quit_dialog is None


def test_another_persons_matches_are_not_saved_yet(qapp, ready, tmp_path):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 1, second_person=True))
    item = batch.list.batch.items[0]
    first = item.row.person
    saved(qapp, window, batch, tmp_path)
    written = item.row
    batch.choose_person(0, 1 - first)
    pump(qapp, lambda: item.asked is None, what="the other person's matches")
    assert item.row.person != first
    # The stand-in engine gives both people the same three references, so answer once more with them
    # in another order: other file names, which no save has written.
    item.asked = item.row.person
    batch._on_ranked(batch._token, 0, dataclasses.replace(item.row, entries=item.row.entries[::-1]))
    asks(window, "1 image has").reject()
    item.asked = first
    batch._on_ranked(batch._token, 0, written)  # back to the matches that were written
    assert window.close() and window.quit_dialog is None


def test_start_again_asks_and_an_image_without_matches_does_not(qapp, ready, tmp_path):
    window = ready()
    nobody = str(make_fake_image(tmp_path / "in" / "nobody.png", 0, no_person=True))
    batch = run_batch(qapp, window, [nobody])  # nothing found: nothing to lose
    batch.start_button.click()
    assert batch.running and batch.discard_dialog is None
    finished(qapp, batch)
    batch.take(images(tmp_path, 2))
    batch.start_button.click()
    assert batch.running and batch.discard_dialog is None
    finished(qapp, batch)
    batch.list.toggle(1, 1)
    rows = [item.row for item in batch.list.batch.items]

    batch.activateWindow()
    batch.start_button.setFocus(Qt.FocusReason.TabFocusReason)
    QTest.keyClick(batch.start_button, Qt.Key.Key_Space)
    question = batch.discard_dialog
    assert question is not None and question.isVisible() and not batch.running
    assert question.title_label.text() == "Start again without saving?"
    assert question.message.text() == "2 images have matches that are not saved. Starting again replaces them."
    assert question.confirm_button.text() == "Start without saving"
    question.activateWindow()
    QApplication.processEvents()
    assert QApplication.focusWidget() is question.cancel_button
    QTest.keyClick(question, Qt.Key.Key_Escape)
    assert batch.discard_dialog is None and not batch.running
    assert batch.focusWidget() is batch.start_button  # back on what opened the question
    assert [item.row for item in batch.list.batch.items] == rows and batch.list.batch.items[1].left_out == {1}

    batch.activateWindow()
    batch.start_button.setFocus(Qt.FocusReason.TabFocusReason)
    QTest.keyClick(batch.start_button, Qt.Key.Key_Space)
    batch.discard_dialog.confirm_button.click()
    assert batch.running and batch.focusWidget() is batch.stop_button
    finished(qapp, batch)
    assert batch.list.batch.items[1].left_out == set()


def test_clear_asks_until_the_picks_are_saved(qapp, ready, tmp_path):
    window = ready()
    batch = run_batch(qapp, window, images(tmp_path, 2))
    batch.clear_button.click()
    question = batch.discard_dialog
    assert question is not None and question.title_label.text() == "Clear without saving?"
    assert question.message.text() == "2 images have matches that are not saved. Clearing removes them."
    assert question.confirm_button.text() == "Clear without saving"
    question.cancel_button.click()
    assert len(batch.list.batch.items) == 2 and batch.discard_dialog is None
    saved(qapp, window, batch, tmp_path)
    batch.clear_button.click()
    assert not batch.list.batch.items and batch.discard_dialog is None

    batch.take(images(tmp_path, 1))  # the same file again is a new row: not saved yet
    batch.start_button.click()
    finished(qapp, batch)
    batch.activateWindow()
    batch.clear_button.setFocus(Qt.FocusReason.TabFocusReason)
    QTest.keyClick(batch.clear_button, Qt.Key.Key_Space)
    batch.discard_dialog.confirm_button.click()
    assert not batch.list.batch.items and batch.add_button.isEnabled()
    focus = batch.focusWidget()  # Clear went off: the keyboard is on a control that works
    assert focus is not None and focus is not batch.clear_button and focus.isEnabled() and focus.isVisible()
    assert window.close() and window.quit_dialog is None
