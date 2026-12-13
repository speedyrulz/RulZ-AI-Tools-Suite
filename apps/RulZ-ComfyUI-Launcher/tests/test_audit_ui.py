"""Regression tests for the UI audit fixes (speed and small bugs). Offscreen; no WSL, GPU or sockets."""
from __future__ import annotations

import json
import sys

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QLockFile, QObject, Signal
from PySide6.QtWidgets import QApplication, QMessageBox

import ui_support
from rulz_comfy_launcher import app as launcher_app
from rulz_comfy_launcher import instance as instance_mod
from rulz_comfy_launcher.model import OptionState, Profile
from rulz_comfy_launcher.options import builtin_catalog
from rulz_comfy_launcher.ui import main_window


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def make(qapp, tmp_path, monkeypatch):
    """A factory for real main windows on a temp config; they are closed after the test."""
    windows = []

    def build(profiles=None, **kwargs):
        window = ui_support.make_window(tmp_path, monkeypatch, profiles=profiles, **kwargs)
        window.show()
        qapp.processEvents()
        windows.append(window)
        return window

    yield build
    for window in windows:
        ui_support.close_window(window)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def _profile(name, port, **kwargs):
    kwargs.setdefault("comfy_dir", f"~/{name}")
    kwargs.setdefault("python", "venv/bin/python")
    return Profile(name=name, port=port, **kwargs)


def _count_builds(window, monkeypatch):
    panel = window.editor.options
    builds = []
    original = panel._build
    monkeypatch.setattr(panel, "_build", lambda: (builds.append(1), original())[1])
    return builds


# ---------------------------------------------------------------- P1
def test_p1_catalog_switch_waits_until_typing_pauses(make, monkeypatch):
    profile = _profile("A", 8188)
    window = make([profile])
    own = builtin_catalog()
    window.catalogs[window._catalog_key(profile)] = own
    window._select_profile(profile)
    assert window.editor.options.catalog() is own
    builds = _count_builds(window, monkeypatch)

    for letter in "xyz":
        window.editor.comfy_dir.setText(window.editor.comfy_dir.text() + letter)
    assert builds == []                                  # no rebuild per keystroke
    assert window.editor.options.catalog() is own        # the install's list does not flash away
    assert window._catalog_timer.isActive()
    assert window.catalog_for(profile) is window.builtin  # what Start uses is unchanged

    window._catalog_timer.stop()
    window._apply_catalog_switch()                       # what the timer does once typing paused
    assert len(builds) == 1
    assert window.editor.options.catalog() is window.builtin


def test_p1_selecting_another_profile_cancels_the_pending_switch(make):
    first, second = _profile("A", 8188), _profile("B", 8189)
    window = make([first, second])
    window.catalogs[window._catalog_key(first)] = builtin_catalog()
    window._select_profile(first)
    window.editor.comfy_dir.setText("~/elsewhere")
    assert window._catalog_timer.isActive()
    window._select_profile(second)
    assert not window._catalog_timer.isActive()
    assert window.editor.options.catalog() is window.catalog_for(second)


# ---------------------------------------------------------------- P2
def test_p2_select_builds_the_option_rows_once(make, monkeypatch):
    first = _profile("A", 8188)
    second = _profile("B", 8189)
    second.options["--no-such-option-xyz"] = OptionState(enabled=True)   # an unknown-option row
    window = make([first, second])
    window.catalogs[window._catalog_key(first)] = builtin_catalog()
    window._select_profile(first)
    builds = _count_builds(window, monkeypatch)

    window._select_profile(second)                       # other catalog and other rows
    assert len(builds) == 1
    assert "--no-such-option-xyz" in window.editor.options._rows
    del builds[:]
    window._select_profile(first)
    assert len(builds) == 1
    assert "--no-such-option-xyz" not in window.editor.options._rows


def test_p2_same_catalog_keeps_the_fast_path(make, monkeypatch):
    first, second = _profile("A", 8188), _profile("B", 8189)
    second.options["--fp16-vae"] = OptionState(enabled=True)
    window = make([first, second])
    builds = _count_builds(window, monkeypatch)
    window._select_profile(second)
    assert builds == []
    assert window.editor.options._rows["--fp16-vae"].is_on()


# ---------------------------------------------------------------- P3
def test_p3_move_updates_only_the_two_lines(make, monkeypatch):
    profiles = [_profile(n, 8188 + i) for i, n in enumerate("ABCD")]
    profiles[2].checked = True
    window = make(list(profiles))   # the window's store keeps (and reorders) its own list
    window._select_profile(profiles[2])
    kept_rows = {p.id: window._rows[p.id] for p in profiles}
    monkeypatch.setattr(window, "_populate_list", lambda: pytest.fail("moving rebuilt the whole list"))

    window._move_profile(-1)
    assert [p.name for p in window.store.profiles] == ["A", "C", "B", "D"]
    assert [window.list.item(i).data(main_window.Qt.ItemDataRole.UserRole) for i in range(4)] \
        == [p.id for p in window.store.profiles]
    assert window.list.currentItem() is window._items[profiles[2].id]
    assert window._current is profiles[2]
    for profile in profiles:
        row = window.list.itemWidget(window._items[profile.id])
        assert row is window._rows[profile.id]
        assert row.name.text() == profile.name
        assert row.check.isChecked() == profile.checked
    assert window._rows[profiles[0].id] is kept_rows[profiles[0].id]   # untouched lines stay as they are
    assert window._rows[profiles[3].id] is kept_rows[profiles[3].id]

    window._move_profile(1)
    assert [p.name for p in window.store.profiles] == ["A", "B", "C", "D"]


# ---------------------------------------------------------------- B6
class _Dialogs:
    def __init__(self, monkeypatch):
        self.shown = []
        self.on_show = None
        monkeypatch.setattr(launcher_app.QMessageBox, "critical",
                            staticmethod(self._critical))

    def _critical(self, parent, title, text):
        self.shown.append(text)
        if self.on_show is not None:
            self.on_show()


def _raise_and_hook(hook, message):
    try:
        raise ValueError(message)
    except ValueError:
        hook(*sys.exc_info())


def test_b6_one_dialog_at_a_time_and_no_repeats(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)   # restored afterwards
    launcher_app._install_crash_log(tmp_path)
    hook = sys.excepthook
    dialogs = _Dialogs(monkeypatch)
    # While the dialog is open, a timer slot fails again and again.
    dialogs.on_show = lambda: [_raise_and_hook(hook, "other") for _ in range(5)]
    _raise_and_hook(hook, "first")
    assert len(dialogs.shown) == 1
    # Once it is closed, the same text does not come back; a different one does.
    dialogs.on_show = None
    _raise_and_hook(hook, "first")
    assert len(dialogs.shown) == 1
    _raise_and_hook(hook, "third")
    assert len(dialogs.shown) == 2


def test_b6_identical_repeats_do_not_flood_the_log(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    launcher_app._install_crash_log(tmp_path)
    hook = sys.excepthook
    _Dialogs(monkeypatch)
    for _ in range(50):
        try:
            raise ValueError("same")
        except ValueError:
            hook(*sys.exc_info())
    log = (tmp_path / "error.log").read_text(encoding="utf-8")
    assert log.count("Traceback") == 1
    assert len(log) < 2000


# ---------------------------------------------------------------- B7
def test_b7_new_port_is_probed_at_once(qapp, monkeypatch):
    watcher = instance_mod.PortWatcher()
    probes = []
    monkeypatch.setattr(watcher, "check_now", lambda: probes.append(1))
    watcher.set_ports({8188})
    qapp.processEvents()
    assert len(probes) == 1
    watcher.set_ports({8188})                 # nothing new
    qapp.processEvents()
    assert len(probes) == 1
    watcher.set_ports({8188, 9999})           # a port typed just before Start
    qapp.processEvents()
    assert len(probes) == 2
    watcher.set_ports({9999})                 # only removed
    qapp.processEvents()
    assert len(probes) == 2


# ---------------------------------------------------------------- B8
class _FakeLock:
    def __init__(self, error):
        self._error = error

    def tryLock(self, _ms):
        return False

    def error(self):
        return self._error


def test_b8_lock_failure_reasons(qapp, monkeypatch):
    texts = {"information": [], "warning": []}
    monkeypatch.setattr(launcher_app.QMessageBox, "information",
                        staticmethod(lambda parent, title, text: texts["information"].append(text)))
    monkeypatch.setattr(launcher_app.QMessageBox, "warning",
                        staticmethod(lambda parent, title, text: texts["warning"].append(text)))
    monkeypatch.setattr(launcher_app, "_already_running", lambda name: False)

    # Another launcher holds the lock: still "already running", and this one exits.
    assert launcher_app._take_lock(_FakeLock(QLockFile.LockError.LockFailedError), "x") is False
    assert "already running" in texts["information"][0]
    assert texts["warning"] == []

    # A folder that cannot be written is not "already running": say so and carry on.
    for error, word in ((QLockFile.LockError.PermissionError, "permission"),
                        (QLockFile.LockError.UnknownError, "unknown")):
        assert launcher_app._take_lock(_FakeLock(error), "x") is True
        assert word in texts["warning"][-1].lower()
    assert len(texts["information"]) == 1


# ---------------------------------------------------------------- B9
def test_b9_unused_catalog_keys_are_dropped(make):
    profile = _profile("A", 8188)
    window = make([profile])
    key = window._catalog_key(profile)
    window.catalogs["old|key"] = builtin_catalog()
    window._catalog_raw = {"old|key": {"fetched": 1, "data": {}}, "another|gone": {"fetched": 1, "data": {}}}
    window._store_catalog(key, {"options": []})
    saved = json.loads(window._catalog_path.read_text(encoding="utf-8"))
    assert list(saved) == [key]
    assert "old|key" not in window.catalogs


def test_b9_the_stored_key_stays_even_when_no_profile_uses_it(make):
    window = make([_profile("A", 8188)])
    window._store_catalog("elsewhere|key", {"options": []})
    assert "elsewhere|key" in json.loads(window._catalog_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- B10
class _Pending(QObject):
    finished = Signal(int, str, str)


def test_b10_import_env_ignores_a_second_click(make, monkeypatch):
    window = make([_profile("A", 8188)])
    started = []

    def fake_run(script, distro, user, timeout_ms=0, parent=None):
        command = _Pending(parent)
        started.append(command)
        return command

    monkeypatch.setattr(main_window.wsl, "run_bash", fake_run)
    window._import_env()
    window._import_env()
    assert len(started) == 1
    # When the run ends the button works again.
    monkeypatch.setattr(window, "_confirm", lambda *a, **k: False)
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    started[0].finished.emit(0, "", "")
    window._import_env()
    assert len(started) == 2


# ---------------------------------------------------------------- B11
def test_b11_catalog_error_names_the_configuration(make, monkeypatch):
    profile = _profile("My Special Install", 8188)
    window = make([profile])
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda parent, title, text: shown.append(text)))
    window._on_catalog(window._catalog_key(profile), True, 1, "", "boom")
    assert "My Special Install" in shown[0]
    assert "boom" in shown[0]


# ---------------------------------------------------------------- B12
def test_b12_new_configuration_skips_ports_other_programs_use(make):
    window = make([_profile("A", 8188)])
    ui_support.FakePortWatcher.open_ports = {8189, 8190}
    window._new_profile()
    assert window._current.port == 8191
    ui_support.FakePortWatcher.open_ports = {8189, 8190, 8192}
    window._select_profile(window.store.profiles[0])
    window._duplicate_profile()
    assert window._current.port == 8193


# ---------------------------------------------------------------- P5
def test_p5_theme_switch_rethemes_each_window_once(make, monkeypatch):
    window = make([_profile("A", 8188)])
    calls = []
    original = main_window.theme.retheme
    monkeypatch.setattr(main_window.theme, "retheme", lambda widget: (calls.append(widget), original(widget))[1])
    from rulz_comfy_launcher.ui import theme
    target = theme.LIGHT if theme.is_dark() else theme.DARK
    try:
        window.set_theme(target)
        # apply_theme rethemes every top-level window itself; set_theme adds no second pass.
        assert calls.count(window) == 1
    finally:
        theme.apply_theme(QApplication.instance(), theme.DARK)
