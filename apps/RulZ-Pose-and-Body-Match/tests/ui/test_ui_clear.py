"""Settings > "Clear saved results": the button, the question, the clearing and its note."""

from __future__ import annotations

import sqlite3

from posematch.engine.fake import make_fake_image
from posematch.library import DataLock
from posematch.library.datadir import DB_NAME
from posematch.library.thumbs import thumbs_dir
from qtutil import pump
from test_ui_flow import (  # noqa: F401 - the fixtures and helpers of the flow tests
    build,
    ready,
    search,
    windows,
)


def _counts(data):
    conn = sqlite3.connect(data / DB_NAME)
    try:
        return tuple(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("analyses", "people"))
    finally:
        conn.close()


def _thumbs(data):
    return sorted(p.name for p in thumbs_dir(data).iterdir())


def _to_confirm(window):
    window.open_settings()
    settings = window.settings_dialog
    settings.clear_button.click()
    confirm = window.clear_dialog
    assert confirm is not None and confirm.isVisible()
    return settings, confirm


def test_the_button_is_in_settings_and_disabled_while_an_analysis_runs(qapp, tmp_path, ready):
    window = ready
    window.open_settings()
    dialog = window.settings_dialog
    assert dialog.clear_button.text().startswith("Clear saved results")
    assert dialog.clear_button.isEnabled() and dialog.clear_note.isHidden()
    dialog.reject()
    window.library_panel.set_running(True)
    window.open_settings()
    dialog = window.settings_dialog
    assert not dialog.clear_button.isEnabled()
    assert not dialog.clear_note.isHidden() and dialog.clear_note.text() == "Not while an analysis is running"
    dialog.reject()
    window.library_panel.set_running(False)


def test_the_button_asks_first_and_cancel_deletes_nothing(qapp, tmp_path, ready):
    window = ready
    before = (_counts(window.data_dir), _thumbs(window.data_dir))
    assert before[0][0] > 0 and before[1]
    settings, confirm = _to_confirm(window)
    assert settings.isVisible()  # the button does not close the dialog
    assert confirm.windowTitle() == "Clear saved results?" and confirm.parent() is settings
    assert confirm.confirm_button.text() == "Clear saved results"
    assert "Your image files are not touched" in confirm.message.text()
    assert (_counts(window.data_dir), _thumbs(window.data_dir)) == before  # nothing yet
    confirm.cancel_button.click()
    assert (_counts(window.data_dir), _thumbs(window.data_dir)) == before
    assert window.note.text() == ""
    settings.reject()


def test_clearing_deletes_the_results_and_the_window_shows_none_of_them(qapp, tmp_path, ready):
    window = ready
    data = window.data_dir
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    window.results.result_activated.emit(window.results.model.entries()[0])
    compare = window.compare
    assert compare is not None and compare.current_entry() is not None
    analyses, people = _counts(data)
    n_thumbs = len(_thumbs(data))
    assert analyses > 0 and people > 0 and n_thumbs > 0
    images = sorted(p.name for p in (tmp_path / "refs").iterdir())

    settings, confirm = _to_confirm(window)
    confirm.confirm_button.click()
    pump(qapp, lambda: not window.clearing, what="the clearing")  # it runs in a thread

    assert _counts(data) == (0, 0) and _thumbs(data) == []
    assert sorted(p.name for p in (tmp_path / "refs").iterdir()) == images
    panel = window.library_panel
    assert panel.current_library() == "Poses"  # the library and its folders stay
    assert "0 of 7 analysed" in panel.info.text() and panel.sources.count() == 1
    assert panel.summary.isHidden()
    pump(qapp, lambda: window.results.model.rowCount() == 0, what="the grid to empty")
    assert window.results.model.rowCount() == 0
    assert compare.current_entry() is None and compare.current_score() is None
    assert window.note.text() == f"Cleared {analyses} saved analyses and {n_thumbs} thumbnails."
    settings.reject()


def test_a_held_lock_gives_the_error_note_and_deletes_nothing(qapp, tmp_path, ready):
    window = ready
    data = window.data_dir
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    shown = window.results.model.rowCount()
    window.results.result_activated.emit(window.results.model.entries()[0])
    entry = window.compare.current_entry()
    assert shown > 0 and entry is not None
    before = (_counts(data), _thumbs(data))
    settings, confirm = _to_confirm(window)
    with DataLock(data):
        confirm.confirm_button.click()
        pump(qapp, lambda: not window.clearing, what="the clearing")  # it runs in a thread
    assert window.note.text() == (
        "An analysis is running, so nothing was cleared. Try again when it ends.")
    assert (_counts(data), _thumbs(data)) == before
    # nothing changed, so the window keeps showing the results and the compared one
    assert window.results.model.rowCount() == shown
    assert window.compare.current_entry() is entry
    settings.reject()


def test_a_thumbnail_that_cannot_be_deleted_gives_a_warning_but_the_window_is_cleared(
        qapp, tmp_path, ready, monkeypatch):
    import os

    from posematch.library import maintenance

    window = ready
    data = window.data_dir
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    stuck = _thumbs(data)[0]
    real = os.unlink

    def unlink(path, *a, **k):
        if os.path.basename(path) == stuck:
            raise PermissionError("in use")
        return real(path, *a, **k)

    monkeypatch.setattr(maintenance.os, "unlink", unlink)
    settings, confirm = _to_confirm(window)
    confirm.confirm_button.click()
    pump(qapp, lambda: not window.clearing, what="the clearing")  # it runs in a thread
    monkeypatch.undo()
    assert _counts(data) == (0, 0) and _thumbs(data) == [stuck]
    assert "1 thumbnail could not be deleted; analysing the library again replaces them." in window.note.toolTip()
    assert "0 of 7 analysed" in window.library_panel.info.text()
    pump(qapp, lambda: window.results.model.rowCount() == 0, what="the grid to empty")
    settings.reject()


def test_a_sqlite_error_from_the_clear_becomes_a_note_and_changes_nothing(qapp, tmp_path, ready, monkeypatch):
    from posematch.ui import main_window as mw

    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    shown = window.results.model.rowCount()
    assert shown > 0

    def boom(_data):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(mw, "clear_analyses", boom)
    window._clear_results()
    pump(qapp, lambda: not window.clearing, what="the clearing")  # it runs in a thread
    assert window.note.toolTip() == "The saved results could not be cleared: database is locked"
    assert window.results.model.rowCount() == shown
    assert "7 of 7 analysed" in window.library_panel.info.text()


def test_the_note_says_one_analysis_and_one_thumbnail_in_the_singular(qapp, tmp_path, ready, monkeypatch):
    from posematch.library import ClearResult
    from posematch.ui import main_window as mw

    window = ready
    monkeypatch.setattr(mw, "clear_analyses", lambda _data: ClearResult(1, 2, 1, True))
    window._clear_results()
    pump(qapp, lambda: not window.clearing, what="the clearing")  # it runs in a thread
    assert window.note.text() == "Cleared 1 saved analysis and 1 thumbnail."
