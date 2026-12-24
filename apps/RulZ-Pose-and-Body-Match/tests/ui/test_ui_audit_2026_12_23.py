"""Regression tests for the audit of 2026-12-23 (the window)."""

from __future__ import annotations

import builtins
import errno
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QMenu, QWidget

from posematch.engine.errors import EngineLoadError
from posematch.engine.fake import make_fake_image
from posematch.library import list_libraries
from posematch.library.rank import GROUP_TITLES, GroupEntry, RankedEntry, RankResult
from posematch.ui import __main__ as ui_main
from posematch.ui import app as app_module
from posematch.ui import handover, startup
from posematch.ui import settings as settings_module
from posematch.ui.errors import HostError
from posematch.ui.results import ResultsPanel
from posematch.ui.settings import Settings
from qtutil import pump
from test_ui_flow import SlowFake, create_library, search  # the helpers
from test_ui_flow import build, ready, windows  # noqa: F401 - the fixtures, used by name

APP = Path(__file__).resolve().parents[2]


def entry_for(path) -> RankedEntry:
    return RankedEntry(str(path), "k", 50.0, 50.0, None, None, False, 10, False, None, None, 1, None)


# -- ui0: long names do not widen the left column ------------------------------------------------


@pytest.mark.parametrize("new_look", [False, True])
def test_long_names_do_not_widen_the_panels(qapp, tmp_path, build, new_look):
    window = build()
    window.switch_look(new_look)
    library, picture = window.library_panel, window.input_panel
    create_library(qapp, window, _folder(tmp_path / "a"), "A")
    library.set_running(True)
    library.show_progress(1, 2, "x.png")
    qapp.processEvents()
    before = library.minimumSizeHint().width(), picture.minimumSizeHint().width()

    long = "ComfyUI_" + "long_name" * 12
    library.show_progress(1, 2, str(tmp_path / f"{long}.png"))
    assert library.current_file.text() == library.current_file.toolTip() == f"{long}.png"
    library.summary.setText(long)
    library.summary.setVisible(True)
    library._show_error(f"C:\\{long}")
    library.info.setText(long)
    library.hint.setText(long)
    library.hint.setVisible(True)
    library.combo.setItemText(0, long)
    picture.set_status(f"Could not read {long}.png", "error")
    qapp.processEvents()
    assert (library.minimumSizeHint().width(), picture.minimumSizeHint().width()) == before
    assert long in library.message.toolTip() and long in picture.status.toolTip()
    library.set_running(False)


def test_the_library_menu_has_the_whole_name_as_its_tooltip(qapp, tmp_path, build):
    window = build()
    create_library(qapp, window, _folder(tmp_path / "a"), "A" * 70)
    assert window.library_panel.combo.toolTip() == "A" * 70


def _folder(folder: Path, name: str = "a.png") -> Path:
    make_fake_image(folder / name, 30)
    return folder


# -- ui1: the saved results show during a run ----------------------------------------------------


def test_saved_results_show_during_a_run_started_before_they_were_read(qapp, tmp_path, build):
    gate = threading.Event()
    gate.set()

    class Gated(SlowFake):
        def analyse(self, image_rgb, boxes=None):
            gate.wait(20)
            return super().analyse(image_rgb, boxes)

    window = build([Gated()])
    folder = _folder(tmp_path / "refs")
    create_library(qapp, window, folder)
    window.library_panel.analyse_button.click()
    pump(qapp, lambda: not window.library_panel.is_running(), what="the first run")
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    make_fake_image(folder / "new.png", -30)
    gate.clear()
    try:
        window._reload_and_rescore()  # as when a library is chosen: its results are being read
        window.library_panel.analyse_button.click()
        pump(qapp, lambda: window.results.model.rowCount() == 1, 5, "the saved results")
        assert window.library_panel.is_running()
    finally:
        gate.set()
    pump(qapp, lambda: window.results.model.rowCount() == 2, what="the new result")


# -- ui2: New library with a name that is taken --------------------------------------------------


def test_new_library_refuses_a_name_that_exists(qapp, tmp_path, build):
    window = build()
    create_library(qapp, window, _folder(tmp_path / "one"), "Poses")
    panel = window.library_panel
    panel.open_new_dialog()
    dialog = panel.dialog
    dialog.name_edit.setText("pOSES")
    assert dialog.add_path(_folder(tmp_path / "two"))
    dialog.create_button.click()
    assert dialog.isVisible() and 'already a library named "Poses"' in dialog.error_label.text()
    assert [len(i.sources) for i in list_libraries(window.data_dir)] == [1]
    dialog.reject()

    panel.open_add_dialog()  # Add still extends it
    panel.dialog.add_path(tmp_path / "two")
    panel.dialog.create_button.click()
    assert [len(i.sources) for i in list_libraries(window.data_dir)] == [2]


# -- ui3: why a save or a flip failed ------------------------------------------------------------


def test_a_failed_save_says_why(qapp, tmp_path, monkeypatch):
    src = _folder(tmp_path / "s") / "a.png"
    notes = []

    def full(*_a, **_k):
        raise OSError(errno.ENOSPC, "No space left on device", str(src))

    monkeypatch.setattr(handover, "_create_exclusive", full)
    handover.save_copy(str(src), str(tmp_path), flipped=False, done=lambda *a: notes.append(a))
    pump(qapp, lambda: bool(notes), what="the answer")
    assert notes == [(False, "Could not save the copy: No space left on device")]
    assert handover._message_of(OSError("cannot write"), "x") == "Could not x: cannot write"  # Pillow: no strerror
    assert handover._message_of(OSError(), "x") == "Could not x"
    assert handover._message_of(ValueError("odd"), "x") == "Could not x"


def test_a_failed_flip_says_why(qapp, tmp_path):
    src = _folder(tmp_path / "s") / "a.png"
    data = tmp_path / "data"
    data.mkdir()
    (data / "handover").write_text("a file where the folder goes", encoding="utf-8")
    copies = handover.FlippedCopies(data)
    failed = []
    copies.failed.connect(lambda _path, text: failed.append(text))
    copies.request(str(src))
    pump(qapp, lambda: bool(failed), what="the failure")
    copies.shutdown()
    assert failed[0].startswith("Could not flip a.png: ") and str(data) not in failed[0]


# -- ui4, ui5, ui8: messages ---------------------------------------------------------------------


def test_the_load_failure_names_a_step_that_works():
    text = HostError.from_exception(EngineLoadError("RuntimeError", "no model")).message
    assert "choose the image again or press Analyse" in text and "engine again" not in text


def test_an_input_that_cannot_be_used_says_why(qapp, tmp_path, build):
    panel = build().input_panel
    folder = tmp_path / "folder.png"
    folder.mkdir()
    text = tmp_path / "notes.txt"
    text.write_text("x", encoding="utf-8")
    for use in (lambda p: panel._on_dropped([str(p)]), panel.use_path):
        use(folder)
        assert panel.status.text().startswith("That is a folder.")
        use(tmp_path / "moved.png")
        assert panel.status.text() == "moved.png could not be found."
        use(text)
        assert "not a supported image" in panel.status.text()


def test_an_old_error_goes_when_another_library_is_chosen(qapp, tmp_path, build):
    window = build()
    for name in ("A", "B"):
        create_library(qapp, window, _folder(tmp_path / name), name)
    panel = window.library_panel
    panel.show_error(HostError("other", "Something went wrong", "about B"))
    panel.combo.setCurrentIndex(0)
    panel._on_combo(0)
    assert panel.message.text() == "" and not panel.message.isVisible()
    panel._read_failed = True  # the saved libraries cannot be read: that stays true for every library
    panel._show_error("cannot be read")
    panel._on_combo(0)
    assert panel.message.text() == "cannot be read"


# -- ui9: the save folder is checked without freezing the window ---------------------------------


def _menu_texts(settings) -> list[str]:
    menu, parent = QMenu(), QWidget()
    handover.add_actions(menu, entry_for("a.png"), flipped_shown=False, settings=settings,
                         save_settings=lambda: None, copies=None, parent=parent, notify=lambda *a: None)
    return [a.text() for a in menu.actions()]


def test_a_save_folder_that_does_not_answer_does_not_freeze_the_menu(qapp, tmp_path, monkeypatch):
    folder = str(tmp_path / "offline")
    gate, asked, real = threading.Event(), [], os.path.isdir

    def slow(path):
        if str(path) != folder:
            return real(path)
        asked.append(path)
        gate.wait(20)
        return False

    monkeypatch.setattr(os.path, "isdir", slow)
    try:
        start = time.monotonic()
        assert "Save copy to offline" in _menu_texts(Settings(save_to_dir=folder))
        assert "Save copy to offline" in _menu_texts(Settings(save_to_dir=folder))
        assert time.monotonic() - start < 5 and len(asked) == 1  # the running check is used again
    finally:
        gate.set()
    handover._folder_checks[folder][0].join(10)
    assert "Save copy to offline" not in _menu_texts(Settings(save_to_dir=folder))  # asked again: it is gone
    assert len(asked) == 2


# -- ui6, engine2: a failed start is logged and shown once ---------------------------------------


@pytest.fixture
def boxes(monkeypatch):
    shown: list[str] = []
    monkeypatch.setattr(app_module, "_show_failed_start", shown.append)
    monkeypatch.setattr(startup, "_native_box", shown.append)
    return shown


def test_a_window_that_cannot_be_made_is_logged_and_shown_once(qapp, tmp_path, monkeypatch, boxes):
    def broken(_argv):
        raise RuntimeError("no window today")

    monkeypatch.setattr(app_module, "create_window", broken)
    monkeypatch.setattr(sys, "argv", ["ui", "--data-dir", str(tmp_path)])
    monkeypatch.setattr(sys, "stderr", None)  # pythonw
    assert ui_main.run() == 1
    log = (tmp_path / "logs" / "errors.log").read_text(encoding="utf-8")
    assert log.count("could not start") == 1 and "RuntimeError: no window today" in log
    assert len(boxes) == 1 and "no window today" in boxes[0] and "errors.log" in boxes[0]
    monkeypatch.setenv("RULZ_BACKGROUND", "1")
    assert ui_main.run() == 1 and len(boxes) == 1  # no box that would block an automated run


def test_a_failed_start_without_a_data_folder_is_still_shown(qapp, monkeypatch, boxes, capsys):
    from posematch.library import datadir

    def missing():
        raise FileNotFoundError("LOCALAPPDATA is not set")

    monkeypatch.setattr(datadir, "default_data_dir", missing)
    assert app_module.main([]) == 1
    assert len(boxes) == 1 and "LOCALAPPDATA is not set" in boxes[0] and "Details" not in boxes[0]
    assert "FileNotFoundError" in capsys.readouterr().err


def _no_app_module(monkeypatch):
    """`from .app import main` fails as it does without PySide6."""
    real = builtins.__import__

    def importing(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "app" and level == 1:
            raise ModuleNotFoundError("No module named 'PySide6'")
        return real(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", importing)


def test_an_incomplete_install_is_logged_and_shown(tmp_path, monkeypatch, boxes):
    _no_app_module(monkeypatch)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "stderr", None)
    assert ui_main.run() == 1
    log = tmp_path / "RulZ Pose and Body Match" / "logs" / "errors.log"
    assert "No module named 'PySide6'" in log.read_text(encoding="utf-8")
    assert len(boxes) == 1 and "run install.bat again" in boxes[0]


def test_an_incomplete_install_keeps_its_traceback_in_a_console(tmp_path, monkeypatch, boxes):
    _no_app_module(monkeypatch)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    with pytest.raises(ModuleNotFoundError):
        ui_main.run()
    assert boxes == [] and (tmp_path / "RulZ Pose and Body Match" / "logs" / "errors.log").is_file()


def test_the_start_failure_code_needs_no_installed_package(tmp_path):
    """In a new process where PySide6, numpy and Pillow cannot be imported."""
    code = ("import sys\n"
            "for name in ('PySide6', 'numpy', 'PIL'): sys.modules[name] = None\n"
            "sys.stderr = None\n"
            "from posematch.ui.__main__ import run\n"
            "sys.exit(run())\n")
    env = {**os.environ, "LOCALAPPDATA": str(tmp_path), "RULZ_BACKGROUND": "1", "PYTHONPATH": str(APP)}
    done = subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path, timeout=60)
    assert done.returncode == 1
    log = tmp_path / "RulZ Pose and Body Match" / "logs" / "errors.log"
    assert "ModuleNotFoundError" in log.read_text(encoding="utf-8")


def test_a_settings_file_nested_too_deep_is_set_aside(tmp_path, monkeypatch):
    (tmp_path / "settings.json").write_text("{}", encoding="utf-8")

    def too_deep(_text):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(settings_module.json, "loads", too_deep)
    loaded, warnings = settings_module.load(tmp_path)
    assert loaded == Settings() and len(warnings) == 1
    assert len(list(tmp_path.glob("settings.json.corrupt-*"))) == 1


# -- library9, library3, docs27 ------------------------------------------------------------------


@pytest.mark.parametrize("blank", ["", "  "])
def test_a_blank_data_folder_is_refused(qapp, blank, capsys):
    with pytest.raises(SystemExit) as stopped:
        app_module.build_parser().parse_args(["--data-dir", blank])
    assert stopped.value.code == 2 and "--data-dir" in capsys.readouterr().err
    assert app_module.build_parser().parse_args(["--data-dir", "."]).data_dir == Path(".")


def test_an_incomplete_folder_says_what_was_added_and_kept(qapp, tmp_path, build):
    summary = SimpleNamespace(missing_sources=[], incomplete_sources=[("D:/", "access denied")],
                              not_listed=0, unusable_names=[], thumbnails_failed=2)
    text, thumbnails = build().library_panel._skipped(summary)
    assert thumbnails == "2 thumbnails could not be written; the poses were saved."
    assert "The images that were found were added, and files no longer seen were kept." in text


def test_the_chips_do_not_name_command_line_steps(qapp):
    panel = ResultsPanel()
    groups = {key: [GroupEntry(f"{key}.png", key)] for key in ("not_analysed", "engine_error")}
    panel.set_result(RankResult("A", "fake-v1", {}, 2, 0, 0.0, groups=groups))
    assert [c.text() for k, c in panel._chips.items() if k in groups] == ["Not analysed yet", "Engine error"]
    assert GROUP_TITLES["not_analysed"] == "Not analysed yet: run index"  # the command line keeps its text
    panel.deleteLater()
