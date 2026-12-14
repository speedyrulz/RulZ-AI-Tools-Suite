"""Release C in the window: Start with Windows in Preferences, the start at sign-in (--autostart), and the quiet
start (no box for a config file that could not be read, tray messages that wait for the tray icon).
Offscreen; WSL, the Startup folder and every dialog are stubs."""
from __future__ import annotations

import time

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

import ui_support
from rulz_comfy_launcher import control, startup
from rulz_comfy_launcher.control import StartResult
from rulz_comfy_launcher.model import GPU_CPU, Profile
from rulz_comfy_launcher.ui import main_window
from rulz_comfy_launcher.wslmem import MemInfo

FINE = MemInfo(64 * 1024 * 1024, 40 * 1024 * 1024)


class Recorder:
    def __init__(self):
        self.calls: list[tuple] = []

    def __getattr__(self, name):
        def call(*args):
            self.calls.append((name, *args))
        return call


class FakeTray:
    def __init__(self):
        self.messages: list[tuple] = []

    def showMessage(self, *args):
        self.messages.append(args)

    def setToolTip(self, text):
        pass

    def hide(self):
        pass


class FakeRamMonitor:
    """Stands in for WslMemoryMonitor (no WSL)."""
    def __init__(self, job=None, interval_seconds=5, parent=None):
        from PySide6.QtCore import QObject, Signal

        class _Signals(QObject):
            updated = Signal(object)
            unavailable = Signal(str)

        self._signals = _Signals(parent)
        self.updated = self._signals.updated
        self.unavailable = self._signals.unavailable
        self.running = False
        self.last = None
        self.last_age = None

    def start(self, distro="", user=""):
        self.running = True

    def stop(self):
        self.running = False


class FakeStartup:
    """Stands in for the Startup shortcut helpers: no real folder, no PowerShell."""
    def __init__(self, state="off"):
        self.state = state
        self.calls: list[tuple] = []
        self.fail: str | None = None

    def shortcut_state(self, config, default):
        self.calls.append(("state", config, default))
        return self.state

    def create_shortcut(self, config, default):
        self.calls.append(("create", config, default))
        if self.fail:
            raise startup.StartupError(self.fail)
        self.state = "on"

    def remove_shortcut(self, config, default):
        self.calls.append(("remove", config, default))
        if self.fail:
            raise startup.StartupError(self.fail)
        self.state = "off"


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def boxes(monkeypatch):
    """Records every message box; none is really shown."""
    shown: list[tuple] = []
    for name in ("warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(
            lambda parent, title, text, *a, _n=name, **k: shown.append((_n, text))))
    return shown


@pytest.fixture
def fake_startup(monkeypatch):
    fake = FakeStartup()
    for name in ("shortcut_state", "create_shortcut", "remove_shortcut"):
        monkeypatch.setattr(startup, name, getattr(fake, name))
    return fake


@pytest.fixture
def make(qapp, tmp_path, monkeypatch, boxes):
    windows = []
    monkeypatch.setattr(main_window, "WslMemoryMonitor", FakeRamMonitor)
    monkeypatch.setattr(main_window.wslmem, "read_once", lambda *a, **k: FINE)

    def build(profiles=None, **kwargs):
        window = ui_support.make_window(tmp_path, monkeypatch, profiles=profiles, **kwargs)
        window.notifier = Recorder()
        windows.append(window)
        return window

    yield build
    for window in windows:
        ui_support.close_window(window)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def record_starts(window, result: StartResult | None = None) -> list[tuple]:
    calls: list[tuple] = []

    def fake(profiles, source):
        calls.append(([p.name for p in profiles], source))
        return result if result is not None else StartResult(started=[p.id for p in profiles])

    window.start_unattended = fake
    return calls


def log_text(window, profile) -> str:
    log = window._logs.get(profile.id)
    if log is None:
        return ""
    log._flush()
    return log.toPlainText()


# ---------------------------------------------------------------- settings
def test_autostart_checked_is_off_by_default_and_saved(tmp_path):
    from rulz_comfy_launcher.model import ConfigStore, Settings
    assert Settings().autostart_checked is False
    store = ConfigStore(tmp_path / "config.json")
    store.load()
    store.settings.autostart_checked = True
    store.save()
    again = ConfigStore(tmp_path / "config.json")
    again.load()
    assert again.settings.autostart_checked is True
    assert Settings.from_dict({"autostart_checked": "yes"}).autostart_checked is False   # not a real boolean


# ---------------------------------------------------------------- preferences
@pytest.mark.parametrize("state, ticked, hint", [("off", False, False), ("on", True, False),
                                                 ("other", False, True)])
def test_tick_state_comes_from_the_shortcut(make, state, ticked, hint):
    window = make()
    dialog = main_window.PreferencesDialog(window.store.settings, window, startup_state=state)
    assert dialog.start_with_windows.isChecked() is ticked
    texts = [label.text() for label in dialog.findChildren(main_window.QLabel)]
    assert any("another copy of the launcher" in t and "replaces it" in t for t in texts) is hint
    assert "Adds a shortcut" in dialog.start_with_windows.toolTip()


def test_dialog_without_a_state_has_no_group(make):
    window = make()
    dialog = main_window.PreferencesDialog(window.store.settings, window)
    assert dialog.start_with_windows is None


def test_second_box_follows_the_first(make):
    window = make(settings={"autostart_checked": True})
    dialog = main_window.PreferencesDialog(window.store.settings, window, startup_state="off")
    assert not dialog.autostart_checked.isEnabled() and dialog.autostart_checked.isChecked()
    dialog.start_with_windows.setChecked(True)
    assert dialog.autostart_checked.isEnabled()
    dialog.start_with_windows.setChecked(False)
    assert not dialog.autostart_checked.isEnabled()


def open_preferences(window, monkeypatch, action):
    def fake_exec(self):
        action(self)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(main_window.PreferencesDialog, "exec", fake_exec)
    window._open_preferences()


def test_ticking_creates_the_shortcut_and_saves_the_setting(make, fake_startup, monkeypatch):
    window = make()

    def action(dialog):
        dialog.start_with_windows.setChecked(True)
        dialog.autostart_checked.setChecked(True)

    open_preferences(window, monkeypatch, action)
    kinds = [c[0] for c in fake_startup.calls]
    assert kinds == ["state", "create"] and fake_startup.state == "on"
    assert window.store.settings.autostart_checked is True
    # the helpers get this launcher's own config path and the default one
    _kind, config, default = fake_startup.calls[1]
    assert config == window.store.path and default.name == "config.json"


def test_unticking_removes_only_our_shortcut(make, fake_startup, monkeypatch):
    window = make()
    fake_startup.state = "on"
    open_preferences(window, monkeypatch, lambda d: d.start_with_windows.setChecked(False))
    assert [c[0] for c in fake_startup.calls] == ["state", "remove"]


def test_an_other_shortcut_is_left_alone_unless_ticked(make, fake_startup, monkeypatch):
    window = make()
    fake_startup.state = "other"
    open_preferences(window, monkeypatch, lambda d: None)   # shown unticked, left unticked
    assert [c[0] for c in fake_startup.calls] == ["state"]
    fake_startup.calls.clear()
    open_preferences(window, monkeypatch, lambda d: d.start_with_windows.setChecked(True))
    assert [c[0] for c in fake_startup.calls] == ["state", "create"]   # replaces it


def test_nothing_changes_when_the_tick_did_not(make, fake_startup, monkeypatch):
    window = make()
    fake_startup.state = "on"
    open_preferences(window, monkeypatch, lambda d: None)
    assert [c[0] for c in fake_startup.calls] == ["state"]


def test_a_failed_shortcut_shows_a_box_and_the_state_stays(make, fake_startup, boxes, monkeypatch):
    window = make()
    fake_startup.fail = "The Startup folder could not be used: denied"
    open_preferences(window, monkeypatch, lambda d: d.start_with_windows.setChecked(True))
    assert boxes == [("warning", "The Startup folder could not be used: denied")]
    assert fake_startup.state == "off"
    fake_startup.fail = None
    dialog = main_window.PreferencesDialog(window.store.settings, window, startup_state=window._startup_state())
    assert dialog.start_with_windows.isChecked() is False   # it shows what is really there


def test_a_failed_removal_keeps_the_shortcut_ticked_next_time(make, fake_startup, boxes, monkeypatch):
    window = make()
    fake_startup.state = "on"
    fake_startup.fail = "The startup shortcut could not be removed: busy"
    open_preferences(window, monkeypatch, lambda d: d.start_with_windows.setChecked(False))
    assert len(boxes) == 1 and fake_startup.state == "on"
    assert main_window.PreferencesDialog(window.store.settings, window,
                                         startup_state=window._startup_state()).start_with_windows.isChecked()


def test_the_second_setting_is_saved_without_touching_the_shortcut(make, fake_startup, monkeypatch):
    window = make()
    fake_startup.state = "on"
    open_preferences(window, monkeypatch, lambda d: d.autostart_checked.setChecked(True))
    assert window.store.settings.autostart_checked is True
    assert [c[0] for c in fake_startup.calls] == ["state"]


# ---------------------------------------------------------------- the start at sign-in
def test_wsl_answered_starts_the_checked_ones_in_list_order(make):
    a = Profile(name="A", port=8188, checked=True)
    b = Profile(name="B", port=8189)
    c = Profile(name="C", port=8190, checked=True)
    window = make([a, b, c], settings={"autostart_checked": True})
    calls = record_starts(window)
    window._on_autostart_wsl(True)
    assert calls == [(["A", "C"], control.SOURCE_AUTOSTART)]
    assert window.notifier.calls == []


def test_wsl_timeout_starts_nothing_and_says_so(make):
    window = make([Profile(name="A", port=8188, checked=True)], settings={"autostart_checked": True})
    tray = FakeTray()
    window._tray = tray
    calls = record_starts(window)
    window._on_autostart_wsl(False)
    assert calls == []
    assert [m[1] for m in tray.messages] == ["WSL did not answer, so nothing was started at sign-in."]
    assert "WSL did not answer" in window.statusBar().currentMessage()


def test_refused_ones_get_a_tray_message_and_log_lines(make):
    a = Profile(name="A", port=8188, checked=True)
    b = Profile(name="B", port=8189, checked=True)
    window = make([a, b], settings={"autostart_checked": True})
    result = StartResult(started=[b.id], refused={a.id: ["Port 8188 is in use.", "WSL RAM is low."]})
    tray = FakeTray()
    window._tray = tray
    record_starts(window, result)
    window._on_autostart_wsl(True)
    assert [m[1] for m in tray.messages] == ["Not started at sign-in: A. The log of each one says why."]
    text = log_text(window, a)
    assert "[launcher] Not started at sign-in: Port 8188 is in use. WSL RAM is low." in text
    assert log_text(window, b) == ""


def test_refused_sign_in_message_ignores_the_crash_setting_and_waits_for_the_tray(make, monkeypatch):
    """C4 item 8: a sign-in start the user asked for that did not happen is always told, also when
    "notify when a server crashes" is off and the tray icon does not exist yet."""
    a = Profile(name="A", port=8188, checked=True)
    b = Profile(name="B", port=8189, checked=True)
    window = make([a, b], settings={"autostart_checked": True, "notify_crash": False})
    window._tray = None
    record_starts(window, StartResult(refused={a.id: ["x"], b.id: ["y"]}))
    window._on_autostart_wsl(True)
    assert window._pending_tray == ["Not started at sign-in: A, B. The log of each one says why."]
    tray = FakeTray()
    monkeypatch.setattr(main_window.QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: True))
    monkeypatch.setattr(window, "_build_tray", lambda: setattr(window, "_tray", tray))
    assert window.ensure_tray() is True
    assert [m[1] for m in tray.messages] == ["Not started at sign-in: A, B. The log of each one says why."]


def test_no_checked_configuration_means_nothing(make):
    window = make([Profile(name="A", port=8188)], settings={"autostart_checked": True})
    window.autostart_requested = True
    calls = record_starts(window)
    window.begin_autostart()
    assert window._autostart_waiter is None            # no wait for WSL either
    window._on_autostart_wsl(True)
    assert calls == []


def test_autostart_without_the_setting_only_stays_in_the_tray(make, monkeypatch):
    window = make([Profile(name="A", port=8188, checked=True)])
    window.autostart_requested = True
    waited = []
    monkeypatch.setattr(startup, "wait_for_wsl", lambda *a, **k: waited.append(1) or True)
    calls = record_starts(window)
    window.begin_autostart()
    assert window._autostart_waiter is None and waited == [] and calls == []


def test_without_the_flag_nothing_waits(make, monkeypatch):
    window = make([Profile(name="A", port=8188, checked=True)], settings={"autostart_checked": True})
    monkeypatch.setattr(startup, "wait_for_wsl", lambda *a, **k: pytest.fail("must not wait"))
    window.begin_autostart()
    assert window._autostart_waiter is None


def test_the_wait_runs_off_the_gui_thread_and_the_answer_comes_back(make, qapp, monkeypatch):
    import threading
    window = make([Profile(name="A", port=8188, checked=True, gpu_mode=GPU_CPU)],
                  settings={"autostart_checked": True})
    window.autostart_requested = True
    seen = {}

    def fake_wait(*args, **kwargs):
        seen["thread"] = threading.current_thread()
        return True

    monkeypatch.setattr(startup, "wait_for_wsl", fake_wait)
    calls = record_starts(window)
    window.begin_autostart()
    assert "Waiting for WSL" in window.statusBar().currentMessage()
    deadline = time.monotonic() + 5
    while not calls and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert calls == [(["A"], control.SOURCE_AUTOSTART)]
    assert seen["thread"] is not threading.main_thread()
    assert window._autostart_waiter is None


def test_quitting_meanwhile_starts_nothing(make):
    window = make([Profile(name="A", port=8188, checked=True)], settings={"autostart_checked": True})
    tray = FakeTray()
    window._tray = tray
    window._quitting = True
    calls = record_starts(window)
    window._on_autostart_wsl(True)
    window._on_autostart_wsl(False)
    assert calls == [] and tray.messages == []


def test_the_real_start_is_refused_when_closing(make):
    """Not the fake: start_unattended itself refuses while the launcher closes, so nothing starts and
    nothing crashes."""
    a = Profile(name="A", port=8188, checked=True)
    window = make([a], settings={"autostart_checked": True})
    window._session_ending = True
    window._on_autostart_wsl(True)
    assert not window.manager.is_busy(a.id)


def test_the_answer_after_the_window_is_gone_is_ignored(make, qapp, monkeypatch):
    import threading
    window = make([Profile(name="A", port=8188, checked=True)], settings={"autostart_checked": True})
    window.autostart_requested = True
    errors = []
    monkeypatch.setattr(threading, "excepthook", lambda args: errors.append(args))
    monkeypatch.setattr(startup, "wait_for_wsl", lambda *a, **k: (time.sleep(0.2), True)[1])
    calls = record_starts(window)
    window.begin_autostart()
    waiter = window._autostart_waiter
    from shiboken6 import delete
    window._autostart_waiter = None
    delete(waiter)   # the window side is gone before the thread answers
    time.sleep(0.5)
    qapp.processEvents()
    assert errors == [] and calls == []   # the dead signal was swallowed and nothing started


# ---------------------------------------------------------------- the quiet start
def test_load_error_shows_a_box_on_a_normal_start(make, boxes, tmp_path, qapp):
    window = make([Profile(name="A", port=8188)])
    window.store.load_error = "The configuration file could not be read."
    window._load_error_pending = True
    window._load_error_at_start()
    assert boxes == [("warning", "The configuration file could not be read.")]
    window._load_error_at_start()
    assert len(boxes) == 1   # once


def test_quiet_start_gives_a_tray_message_not_a_box_then_the_box_when_shown(make, boxes, qapp):
    window = make([Profile(name="A", port=8188)])
    tray = FakeTray()
    window._tray = tray
    window.store.load_error = "The configuration file could not be read."
    window._load_error_pending = True
    window.quiet_start = True
    window._load_error_at_start()
    assert boxes == []
    assert [m[1] for m in tray.messages] == ["The configuration file could not be read; see the window for details."]
    window.show()          # a show the launcher makes itself (C4 item 15): still no box
    qapp.processEvents()
    qapp.processEvents()
    assert boxes == []
    window.show_and_raise()   # the user brings the window up (tray click, second launcher)
    qapp.processEvents()
    qapp.processEvents()
    assert boxes == [("warning", "The configuration file could not be read.")]
    window.hide()
    window.show_and_raise()
    qapp.processEvents()
    assert len(boxes) == 1   # only the first time


def test_quiet_start_minimized_window_shows_the_box_only_when_restored(make, boxes, qapp):
    """C4 item 15: --minimized with no tray ends in showMinimized(); that must not pop the box."""
    window = make([Profile(name="A", port=8188)])
    window._tray = FakeTray()
    window.store.load_error = "The configuration file could not be read."
    window._load_error_pending = True
    window.quiet_start = True
    window._load_error_at_start()
    window.showMinimized()
    qapp.processEvents()
    qapp.processEvents()
    assert boxes == []
    from PySide6.QtCore import Qt
    window.setWindowState(Qt.WindowState.WindowNoState)   # restored from the taskbar by the user
    qapp.processEvents()
    qapp.processEvents()
    assert boxes == [("warning", "The configuration file could not be read.")]


def test_an_unreadable_config_is_noticed_at_construction(make, boxes, tmp_path):
    (tmp_path / "config.json").write_text("{ not json", encoding="utf-8")
    window = make([Profile(name="A", port=8188)])
    assert window._load_error_pending and window.store.load_error
    window.quiet_start = True
    window._load_error_at_start()
    assert boxes == []


def test_a_message_made_before_the_tray_exists_waits_for_it(make, monkeypatch):
    window = make([Profile(name="A", port=8188)])
    tray = FakeTray()
    window._tray = None
    monkeypatch.setattr(main_window.QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: True))
    monkeypatch.setattr(window, "_build_tray", lambda: setattr(window, "_tray", tray))
    window._control_http_failed("The control service could not listen on 127.0.0.1:8799: in use")
    window._control_http_failed("The control service could not listen on 127.0.0.1:8799: in use")
    assert tray.messages == []
    assert window.ensure_tray() is True
    assert [m[1] for m in tray.messages] == ["The control service could not listen on 127.0.0.1:8799: in use"]
    assert window._pending_tray == []
    window._control_http_failed("later")
    assert tray.messages[-1][1] == "later"


def test_a_bind_failure_reaches_the_tray_through_start_hidden(make, monkeypatch):
    window = make([Profile(name="A", port=8188)])
    window.show()
    tray = FakeTray()
    window._tray = None
    monkeypatch.setattr(main_window.QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: True))
    monkeypatch.setattr(window, "_build_tray", lambda: setattr(window, "_tray", tray))
    window._tray_notice("queued")
    assert window.start_hidden() is True
    assert [m[1] for m in tray.messages] == ["queued"]


def test_app_sets_quiet_start_and_begins_autostart():
    import inspect
    from rulz_comfy_launcher import app
    source = inspect.getsource(app.main)
    assert "window.quiet_start = quiet" in source and "window.begin_autostart()" in source
