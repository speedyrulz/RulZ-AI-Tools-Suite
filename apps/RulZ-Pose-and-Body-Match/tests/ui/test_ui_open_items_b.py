"""Open audit items O4 (results keep the current tile and the chips), O5 (one reload per library
save), O6 (old pasted images are deleted), O10 (a flipped copy dropped on the input is copied),
O3 (picker dialogs are freed)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QItemSelectionModel
from PySide6.QtGui import QColor, QGuiApplication, QImage
from PySide6.QtWidgets import QFileDialog

from posematch.engine.fake import make_fake_image
from posematch.library.rank import GroupEntry, RankedEntry, RankResult
from posematch.ui import handover, inputs
from posematch.ui.dialogs import LibraryDialog
from posematch.ui.input_panel import InputPanel
from posematch.ui.library_panel import LibraryPanel
from posematch.ui.main_window import MainWindow
from posematch.ui.results import ResultsPanel
from posematch.ui.settings import Settings

from qtutil import pump, settle
from test_ui_flow import build, create_library, reference_folder, windows  # noqa: F401


def _free(qapp) -> None:
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


# -- O4 ----------------------------------------------------------------------------------------


def _entries(n: int) -> list[RankedEntry]:
    return [RankedEntry(rf"D:\refs\img{i:03d}.png", f"k{i}", 100.0 - i, 50.0, None, None, False, 10, False,
                        None, None, 1, None) for i in range(n)]


def _result(n: int, groups=None) -> RankResult:
    return RankResult("L", "fake-v1", {}, n, n, 0.0, ranked=_entries(n), groups=groups or {})


@pytest.fixture
def results_panel(qapp):
    panel = ResultsPanel()
    panel.resize(520, 420)
    panel.show()
    qapp.processEvents()
    yield panel
    panel.close()
    panel.deleteLater()
    _free(qapp)


def test_grid_keeps_the_current_tile_when_the_results_are_scored_again(qapp, results_panel):
    panel = results_panel
    panel.set_result(_result(80))
    qapp.processEvents()
    view = panel.grid
    view.setCurrentIndex(panel.model.index(40, 0))
    assert view.currentIndex().row() == 40 and view.selectionModel().isSelected(view.currentIndex())
    bar = view.verticalScrollBar()
    bar.setValue(bar.maximum() // 2)
    scrolled = bar.value()
    assert scrolled > 0

    panel.set_result(_result(80))  # a slider tick or a person click: scored again
    assert view.currentIndex().row() == 40
    assert view.selectionModel().isSelected(view.currentIndex())
    assert panel.model.entries()[40].path == r"D:\refs\img040.png"
    assert bar.value() == scrolled

    panel.set_filters(55, 200)  # fewer rows shown, the file is still among them
    row = view.currentIndex().row()
    assert row >= 0 and panel.model.entries()[row].path == r"D:\refs\img040.png"

    panel.set_filters(90, 200)  # the file is no longer shown: nothing is current, nothing is selected
    assert not view.currentIndex().isValid() and not view.selectionModel().hasSelection()


def test_a_tile_that_was_only_current_stays_unselected(qapp, results_panel):
    panel = results_panel
    panel.set_result(_result(10))
    view = panel.grid
    view.selectionModel().setCurrentIndex(panel.model.index(3, 0), QItemSelectionModel.SelectionFlag.NoUpdate)
    panel.set_result(_result(10))
    assert view.currentIndex().row() == 3 and not view.selectionModel().hasSelection()


def test_chips_are_updated_in_place_and_rebuilt_only_when_the_set_changes(qapp, results_panel):
    panel = results_panel
    groups = {"unreadable": [GroupEntry("a.png", "a", "bad")]}
    panel.set_result(_result(30, groups))
    before = dict(panel._chips)
    assert list(before) == ["matches", "unreadable"] or len(before) == 2
    matches_key = next(iter(before))
    assert before[matches_key].count() == 30

    panel.set_filters(80, 200)  # fewer rows shown: the count changes, the widgets stay
    assert panel._chips == before and all(panel._chips[k] is before[k] for k in before)
    assert before[matches_key].count() == panel.model.rowCount() < 30

    panel.set_result(_result(30, groups))
    assert all(panel._chips[k] is before[k] for k in before)

    panel.select_group("unreadable")  # the checked chip follows without a rebuild
    assert before["unreadable"].isChecked() and not before[matches_key].isChecked()
    assert all(panel._chips[k] is before[k] for k in before)

    groups2 = {"unreadable": [GroupEntry("a.png", "a", "bad")], "no_person": [GroupEntry("b.png", "b")]}
    panel.set_result(_result(30, groups2))  # a chip appears: rebuilt
    assert set(panel._chips) == set(before) | {"no_person"}
    assert all(panel._chips[k] is not before[k] for k in before)

    panel.clear()
    assert panel._chips == {} and not panel.chip_widget.isVisible()


# -- O5 ----------------------------------------------------------------------------------------


def test_creating_or_extending_a_library_reloads_once(qapp, tmp_path, build, monkeypatch):  # noqa: F811
    reloads, writes = [], []
    real_reload, real_save = MainWindow._reload_and_rescore, MainWindow._save_settings
    monkeypatch.setattr(MainWindow, "_reload_and_rescore", lambda self: (reloads.append(1), real_reload(self))[1])
    monkeypatch.setattr(MainWindow, "_save_settings", lambda self: (writes.append(1), real_save(self))[1])
    window = build()
    folder = reference_folder(tmp_path, extra=False)
    reloads.clear()
    writes.clear()
    create_library(qapp, window, folder)
    settle(qapp, 0.1)
    assert len(reloads) == 1 and len(writes) <= 1
    assert window.library_panel.current_library() == "Poses" and window.settings.last_library == "Poses"

    extra = make_fake_image(tmp_path / "more" / "one.png", 80)
    reloads.clear()
    writes.clear()
    window.library_panel.open_add_dialog()
    window.library_panel.dialog.add_path(extra)
    window.library_panel.dialog.create_button.click()
    settle(qapp, 0.1)
    assert len(reloads) == 1 and len(writes) <= 1
    assert window.library_panel.sources.count() == 2


def test_a_second_library_selects_and_reloads_once(qapp, tmp_path, build):  # noqa: F811
    window = build()
    create_library(qapp, window, reference_folder(tmp_path, extra=False), "First")
    panel = window.library_panel
    seen = []
    panel.library_selected.connect(lambda name: seen.append(("selected", name)))
    panel.library_edited.connect(lambda: seen.append(("edited", None)))
    panel.open_new_dialog()
    panel.dialog.name_edit.setText("Second")
    assert panel.dialog.add_path(make_fake_image(tmp_path / "s" / "x.png", 5).parent)
    panel.dialog.create_button.click()
    assert seen == [("selected", "Second")]
    assert panel.current_library() == "Second"


# -- O6 and O10 ----------------------------------------------------------------------------------


def _paste(panel: InputPanel, colour: int) -> str:
    image = QImage(40, 60, QImage.Format.Format_RGB32)
    image.fill(QColor(colour, 0, 0))
    QGuiApplication.clipboard().setImage(image)
    chosen: list[str] = []
    panel.input_chosen.connect(chosen.append)
    panel.paste()
    panel.input_chosen.disconnect(chosen.append)
    assert len(chosen) == 1
    return chosen[0]


def _files(data: Path) -> list[str]:
    folder = inputs.inputs_dir(data)
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def test_only_the_last_pasted_image_stays(qapp, tmp_path):
    panel = InputPanel(tmp_path)
    first = _paste(panel, 10)
    settle(qapp, 0.2)  # the preview thread has read the file (Windows cannot delete a file being read)
    second = _paste(panel, 20)
    settle(qapp, 0.2)
    third = _paste(panel, 30)
    assert not Path(first).exists() and not Path(second).exists()
    assert _files(tmp_path) == [Path(third).name]
    panel.deleteLater()


def test_choosing_a_normal_file_deletes_the_pasted_one_and_never_a_normal_file(qapp, tmp_path):
    panel = InputPanel(tmp_path)
    pasted = _paste(panel, 10)
    normal = make_fake_image(tmp_path / "pics" / "a.png", 0)
    other = make_fake_image(tmp_path / "pics" / "b.png", 10)
    panel.use_path(str(normal))
    assert not Path(pasted).exists() and normal.exists()
    panel.use_path(str(other))  # a normal file replaced by another: untouched
    assert normal.exists() and other.exists()
    panel.use_path(str(other))  # the same file again is not deleted
    assert other.exists()
    panel.deleteLater()


def test_the_current_pasted_input_chosen_again_by_another_spelling_is_kept(qapp, tmp_path):
    """Review fix: the same pasted file under another letter case is still the current input."""
    panel = InputPanel(tmp_path)
    pasted = _paste(panel, 10)
    settle(qapp, 0.2)
    other_spelling = str(Path(pasted).parent / Path(pasted).name.upper())
    assert os.path.samefile(pasted, other_spelling)  # Windows: names are not case sensitive
    panel.use_path(other_spelling)
    assert Path(pasted).exists()  # it is the current input: never deleted
    settle(qapp, 0.2)
    panel.use_path(other_spelling)  # chosen again under that spelling: still kept
    assert Path(pasted).exists()
    # (replaced later, the upper-case name no longer matches pasted-<pid>-<n>.png, so it is left
    # for the cleanup at close: the safe side)
    panel.deleteLater()


def test_only_this_apps_own_pasted_files_are_deleted(qapp, tmp_path):
    panel = InputPanel(tmp_path)
    folder = inputs.inputs_dir(tmp_path)
    folder.mkdir(parents=True)
    foreign = make_fake_image(folder / "pasted-4000000000-1.png", 0)  # another process's file
    lookalike = make_fake_image(folder / f"pasted-{os.getpid()}-2.jpg.png.bak", 0)
    outside = make_fake_image(tmp_path / "elsewhere" / f"pasted-{os.getpid()}-3.png", 0)  # right name, wrong folder
    target = make_fake_image(tmp_path / "pics" / "t.png", 5)
    for path in (foreign, outside):
        panel.use_path(str(path))
        panel.use_path(str(target))
        assert path.exists()
    assert lookalike.exists()
    assert inputs.delete_own_pasted(lookalike, tmp_path) is False
    panel.deleteLater()


def test_an_undeletable_old_pasted_file_is_ignored(qapp, tmp_path, monkeypatch):
    panel = InputPanel(tmp_path)
    pasted = _paste(panel, 10)
    real = Path.unlink

    def locked(self, *args, **kwargs):
        if self.name.startswith("pasted-"):
            raise PermissionError("in use")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", locked)
    normal = make_fake_image(tmp_path / "pics" / "a.png", 0)
    panel.use_path(str(normal))  # must not raise
    monkeypatch.undo()
    assert Path(pasted).exists()
    panel.deleteLater()


def test_a_pasted_file_still_being_read_is_deleted_at_the_next_input(qapp, tmp_path, monkeypatch):
    panel = InputPanel(tmp_path)
    first = _paste(panel, 10)
    real = Path.unlink
    busy = {"on": True}

    def locked(self, *args, **kwargs):
        if busy["on"] and self.name.startswith("pasted-"):
            raise PermissionError("in use")
        return real(self, *args, **kwargs)

    decoded: list[int] = []
    panel._decoded.connect(lambda token, *_rest: decoded.append(token))
    monkeypatch.setattr(Path, "unlink", locked)
    second = _paste(panel, 20)
    assert Path(first).exists()  # could not be deleted yet
    busy["on"] = False
    # The preview thread may still have the first file open (it decodes in order): wait until the
    # second preview is done, or the real delete below fails for a real reason and the test flakes.
    pump(qapp, lambda: panel._decode_token in decoded, what="the second preview")
    third = _paste(panel, 30)
    assert not Path(first).exists() and not Path(second).exists()
    assert _files(tmp_path) == [Path(third).name]
    panel.deleteLater()


def _flipped_copy(data: Path, serial: int = 1) -> Path:
    folder = handover.handover_dir(data)
    return make_fake_image(folder / f"flipped-{os.getpid()}-{serial}.png", 20)


def test_a_flipped_copy_dropped_on_the_input_is_copied_into_the_inputs_folder(qapp, tmp_path):
    panel = InputPanel(tmp_path)
    flipped = _flipped_copy(tmp_path)
    chosen: list[str] = []
    panel.input_chosen.connect(chosen.append)
    panel._on_dropped([str(flipped)])
    assert len(chosen) == 1
    copy = Path(chosen[0])
    assert copy != flipped and copy.parent == inputs.inputs_dir(tmp_path) and copy.suffix == ".png"
    assert inputs.is_own_pasted(copy, tmp_path) and copy.read_bytes()
    assert flipped.exists()  # the hand-over folder's own cleaning is left to it
    # the copy is managed like a pasted image: replaced, it goes; the flipped file is never deleted here
    other = make_fake_image(tmp_path / "pics" / "a.png", 0)
    flipped.unlink()  # the app evicted it meanwhile: the input is the copy, so it does not matter
    panel.use_path(str(other))
    assert not copy.exists() and other.exists()
    panel.deleteLater()


def test_an_unreadable_flipped_copy_is_refused_with_a_message(qapp, tmp_path):
    panel = InputPanel(tmp_path)
    folder = handover.handover_dir(tmp_path)
    folder.mkdir(parents=True)
    bad = folder / f"flipped-{os.getpid()}-1.png"
    bad.write_bytes(b"not an image")
    chosen: list[str] = []
    panel.input_chosen.connect(chosen.append)
    panel._on_dropped([str(bad)])
    assert chosen == [] and "could not be used" in panel.status.text()
    panel.deleteLater()


def test_a_flipped_copy_input_survives_its_eviction_in_a_window(qapp, tmp_path, build):  # noqa: F811
    window = build()
    flipped = _flipped_copy(window.data_dir)
    window.input_panel._on_dropped([str(flipped)])
    path = Path(window._input_path)
    assert path.parent == inputs.inputs_dir(window.data_dir) and path.is_file()
    pump(qapp, lambda: not window._searching, what="the search")
    flipped.unlink()
    window._start_search(str(path))  # a re-search after an engine or card change
    pump(qapp, lambda: not window._searching, what="the search")
    assert "could not" not in window.input_panel.status.text()


# -- O3 ----------------------------------------------------------------------------------------


def test_the_file_picker_is_freed_when_it_closes(qapp, tmp_path):
    panel = InputPanel(tmp_path)
    panel.show()
    for _ in range(10):
        panel.browse()
        dialog = panel.file_dialog
        assert dialog is not None and dialog.isVisible()  # readable while open
        dialog.reject()
        assert panel.file_dialog is None
        _free(qapp)
    assert panel.findChildren(QFileDialog) == []
    panel.deleteLater()


def test_the_library_dialogs_are_freed_when_they_close(qapp, tmp_path, build):  # noqa: F811
    window = build()
    panel = window.library_panel
    for _ in range(10):
        panel.open_new_dialog()
        assert panel.dialog is not None and panel.dialog.isVisible()
        panel.dialog.reject()
        assert panel.dialog is None
        _free(qapp)
    assert panel.findChildren(LibraryDialog) == []
    create_library(qapp, window, reference_folder(tmp_path, extra=False))
    for _ in range(10):
        panel.open_add_dialog()
        panel.dialog.reject()
        _free(qapp)
    panel.confirm_remove_library()
    panel.dialog.cancel_button.click()
    _free(qapp)
    assert panel.findChildren(LibraryDialog) == [] and panel.dialog is None
