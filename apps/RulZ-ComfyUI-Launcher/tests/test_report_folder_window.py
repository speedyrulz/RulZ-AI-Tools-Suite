"""The start-up report and "Open folder" in the window."""
from __future__ import annotations

import os
import time

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QObject, QUrl, Signal
from PySide6.QtWidgets import QApplication, QDialog

from rulz_comfy_launcher import folders
from rulz_comfy_launcher.instance import State
from rulz_comfy_launcher.model import Profile
from rulz_comfy_launcher.startreport import SeenStore, seen_path
from rulz_comfy_launcher.ui import theme
from ui_support import close_window, make_window

N = "/h/ComfyUI/custom_nodes/"
TABLE = (f"Cannot import {N}bad module for custom nodes: <b>boom</b>\n"
         "Import times for custom nodes:\n"
         f"   0.1 seconds: {N}good\n   0.2 seconds (IMPORT FAILED): {N}bad\n\n"
         "To see the GUI go to: http://127.0.0.1:8188\n")


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    theme.apply_theme(app, "dark")
    return app


class Run:
    """A stand-in for an instance, driven through the window's own handlers."""

    def __init__(self, profile, checking=False):
        self.profile, self.checking = profile, checking
        self.state, self.catalog, self.signature, self.url = State.STARTING, None, "", "http://127.0.0.1:8188"
        self.stop_requested = False

    @property
    def active(self):
        return self.state in (State.STARTING, State.RUNNING, State.STOPPING)


@pytest.fixture
def rig(qapp, tmp_path, monkeypatch):
    profiles = [Profile(name="A", port=8188), Profile(name="B", port=8189)]
    window = make_window(tmp_path, monkeypatch, profiles)
    runs: dict[str, Run] = {}
    monkeypatch.setattr(window.manager, "instance", runs.get)
    monkeypatch.setattr(window.manager, "state", lambda pid: runs[pid].state if pid in runs else State.STOPPED)
    monkeypatch.setattr(window.status_poller, "watch", lambda *a: None)

    def change(profile, state, checking=False):
        if state == State.STARTING:
            runs[profile.id] = Run(profile.snapshot(), checking)
        runs[profile.id].state = state
        window._on_state_changed(profile.id)

    window.change = change
    yield window, profiles, tmp_path
    close_window(window)


def test_failed_nodes_are_shown_and_stay_until_the_next_start(rig, qapp):
    w, (a, b), tmp_path = rig
    assert w.reports.line.isHidden() and w.reports.button.isHidden()
    w.change(a, State.STARTING)
    w._on_output(a.id, TABLE[:50])
    w._on_output(a.id, TABLE[50:])
    w.change(a, State.RUNNING)
    assert w.reports.line_button.text() == "1 custom node failed to load"
    assert not w.reports.line.isHidden() and not w.reports.button.isHidden()
    assert SeenStore(seen_path(w.store.path)).names(a.id) == {"good", "bad"}

    w.reports.line_button.click()
    dialog = w.reports.dialog
    assert isinstance(dialog, QDialog) and dialog.text.isReadOnly()
    assert "bad: <b>boom</b>" in dialog.text.toPlainText() and "New since" not in dialog.text.toPlainText()
    dialog.copy_button.click()
    assert QApplication.clipboard().text() == dialog.text.toPlainText()
    dialog.close()

    w._select_profile(b)
    assert w.reports.line.isHidden() and w.reports.button.isHidden()
    w._select_profile(a)
    w.change(a, State.STOPPED)
    assert not w.reports.line.isHidden()
    w.change(a, State.STARTING)
    assert w.reports.line.isHidden() and w.reports.button.isHidden()
    w._on_output(a.id, TABLE.replace(f"{N}good", f"{N}other"))
    assert "New since the last start\n  other" in w.reports.text(a.id)


def test_nothing_failed_and_no_table(rig):
    w, (a, _b), _tmp = rig
    w.change(a, State.STARTING)
    w._on_output(a.id, "Import times for custom nodes:\n   0.1 seconds: /n/good\n\n")
    assert w.reports.line.isHidden() and not w.reports.button.isHidden()
    w.change(a, State.STOPPED)
    w.change(a, State.STARTING)
    w._on_output(a.id, "To see the GUI go to: http://x\n")
    assert w.reports.button.isHidden()
    assert SeenStore(seen_path(w.store.path)).names(a.id) == {"good"}   # not overwritten


def test_a_server_found_again_gives_no_report(rig):
    w, (a, _b), _tmp = rig
    w.change(a, State.STARTING, checking=True)
    w._on_output(a.id, TABLE)
    assert w.reports.report(a.id) is None and not seen_path(w.store.path).exists()


def test_deleting_a_configuration_removes_its_names(rig, monkeypatch):
    w, (a, _b), _tmp = rig
    w.change(a, State.STARTING)
    w._on_output(a.id, TABLE)
    w.change(a, State.STOPPED)
    monkeypatch.setattr(w, "_confirm", lambda *args, **kwargs: True)
    monkeypatch.setattr(w.manager, "is_busy", lambda pid: False)
    w._select_profile(a)
    w._delete_profile()
    assert SeenStore(seen_path(w.store.path)).names(a.id) is None


def test_failure_lines_of_the_log_are_red(rig):
    w, (a, _b), _tmp = rig
    w._on_output(a.id, "   0.2 seconds (IMPORT FAILED): /n/x\nCannot import /n/x module for custom nodes: y\nfine\n")
    log = w._logs[a.id]
    log._flush()
    for mode in ("light", "dark"):
        theme.apply_theme(QApplication.instance(), mode)
        QApplication.processEvents()
        red = []
        block = log.document().firstBlock()
        while block.isValid():
            red.append(any(f.format.foreground().color() == theme.colour("danger-text")
                           for f in block.layout().formats()))
            block = block.next()
        assert red[:3] == [True, True, False], mode


class Answering(QObject):
    finished = Signal(int, str, str)


@pytest.fixture
def opener(rig):
    w, (a, b), _tmp = rig
    calls, opened = [], []

    def run_wsl(script, distro, user, timeout_ms, parent):
        calls.append((script, distro, user, Answering(parent)))
        return calls[-1][3]

    w.folders.run_wsl = run_wsl
    w.folders.open_path = lambda path: opened.append(path) or True
    return w, a, b, calls, opened


def test_the_menu_opens_the_folder_wsl_names(opener):
    w, a, _b, calls, opened = opener
    assert [x.text() for x in w.folders.menu.actions()] == ["Output", "Input", "Models", "Custom nodes"]
    a.distro, a.user = "Ubuntu", "me"
    w.folders.actions[folders.OUTPUT].trigger()
    w.folders.actions[folders.OUTPUT].trigger()   # a second click while busy
    assert len(calls) == 1 and calls[0][1:3] == ("Ubuntu", "me")
    calls[0][3].finished.emit(0, "rcl-folder ok C:\\out, put\n", "")
    assert opened == ["C:\\out, put\\"]
    w.folders.open(folders.INPUT)
    calls[1][3].finished.emit(0, "rcl-folder missing /x\n", "")
    assert w.statusBar().currentMessage() == "The Input folder does not exist: /x" and len(opened) == 1


def test_a_running_server_uses_the_settings_it_started_with(opener):
    w, a, _b, calls, _opened = opener
    a.comfy_dir = "/old"
    w.change(a, State.STARTING)
    a.comfy_dir = "/new"
    w.folders.open(folders.OUTPUT)
    assert "cd -- /old" in calls[0][0]


def test_late_answers_are_harmless(opener, monkeypatch):
    w, a, b, calls, opened = opener
    answer = "rcl-folder ok C:\\o\n"
    w.folders.open(folders.OUTPUT)
    w._select_profile(b)
    calls[0][3].finished.emit(0, answer, "")
    w.folders.open(folders.OUTPUT)
    w.folders.open(folders.INPUT)          # replaces the earlier request
    calls[1][3].finished.emit(0, answer, "")
    assert opened == []
    w.folders.close()
    calls[2][3].finished.emit(0, answer, "")
    assert opened == []


def test_a_windows_folder_is_looked_at_off_the_window(opener):
    w, a, _b, calls, opened = opener
    a.backend, a.comfy_dir = "windows", "C:\\Comfy"
    w.folders.is_dir = lambda path: path.endswith("output")

    def wait(done):
        end = time.monotonic() + 5
        while not done() and time.monotonic() < end:
            QApplication.processEvents()

    w.folders.open(folders.OUTPUT)
    wait(lambda: opened)
    assert opened == ["C:\\Comfy\\output\\"] and not calls
    w.folders.open(folders.INPUT)
    wait(lambda: "does not exist" in w.statusBar().currentMessage())
    assert w.statusBar().currentMessage() == "The Input folder does not exist: C:\\Comfy\\input"


def test_the_url_keeps_the_folder_as_it_is():
    drive = ["C:\\a, b#%\\"] if os.name == "nt" else []   # Qt reads a drive letter only on Windows
    for path in (*drive, "\\\\wsl.localhost\\Ubuntu\\x y\\", "\\\\wsl$\\Ubuntu\\a, b#%\\"):
        forward = path.replace("\\", "/")
        assert QUrl.fromLocalFile(forward).toLocalFile() == forward


def test_the_tab_row_at_the_smallest_window(rig):
    w, (a, _b), _tmp = rig
    w.resize(1100, 640)
    w.show()
    w.change(a, State.STARTING)
    w._on_output(a.id, TABLE)
    for _ in range(5):
        QApplication.processEvents()
    for button in (w.reports.button, w.folders.button, w.reports.line_button):
        assert button.isVisible() and button.height() >= 32
        assert button.width() >= button.sizeHint().width()
        assert button.mapTo(w, button.rect().topRight()).x() < w.width()
