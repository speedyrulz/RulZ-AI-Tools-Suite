"""Release A in the window: crash restart settings and checks, notifications, the WSL RAM watch,
the log search, saving and files. Offscreen; no WSL, GPU or sockets."""
from __future__ import annotations

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QObject, Signal
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

import ui_support
from rulz_comfy_launcher.instance import Instance, State
from rulz_comfy_launcher.model import GPU_AUTO, GpuRef, Profile
from rulz_comfy_launcher.ui import main_window
from rulz_comfy_launcher.wslmem import MemInfo

GB = 1024 * 1024
FINE = MemInfo(64 * GB, 40 * GB)
LOW = MemInfo(64 * GB, int(3.1 * GB))


class FakeRamMonitor(QObject):
    updated = Signal(object)
    unavailable = Signal(str)

    def __init__(self, job=None, interval_seconds=5, parent=None):
        super().__init__(parent)
        self.running = False
        self.last = None
        self.last_age = None
        self.started: list[tuple[str, str]] = []
        self.stops = 0

    def start(self, distro="", user=""):
        self.running = True
        self.started.append((distro, user))

    def stop(self):
        self.running = False
        self.stops += 1


class Recorder:
    """Stands in for the Notifier and records every call."""

    def __init__(self):
        self.calls: list[tuple] = []

    def __getattr__(self, name):
        def call(*args):
            self.calls.append((name, *args))
        return call


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def make(qapp, tmp_path, monkeypatch):
    windows = []
    monkeypatch.setattr(main_window, "WslMemoryMonitor", FakeRamMonitor)
    reads = {"value": FINE, "count": 0}

    def fake_read(distro="", user="", timeout_seconds=5.0):
        reads["count"] += 1
        return reads["value"]

    monkeypatch.setattr(main_window.wslmem, "read_once", fake_read)

    def build(profiles=None, **kwargs):
        window = ui_support.make_window(tmp_path, monkeypatch, profiles=profiles, **kwargs)
        window.notifier = Recorder()
        window.show()
        qapp.processEvents()
        windows.append(window)
        return window

    build.reads = reads
    yield build
    for window in windows:
        for writer in list(window._writers.values()):
            writer.close()
        ui_support.close_window(window)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def activate(window, profile: Profile, state: State = State.RUNNING) -> Instance:
    """An instance that looks active, without starting anything."""
    inst = Instance(profile.id)
    inst.profile = profile.snapshot()
    inst.catalog = window.catalog_for(profile)
    inst.state = state
    window.manager._instances[profile.id] = inst
    window._on_state_changed(profile.id)
    return inst


def end(window, inst: Instance, state: State = State.STOPPED, stop_requested: bool = False):
    inst._stop_requested = stop_requested
    inst.state = state
    window._on_state_changed(inst.profile_id)


# ---------------------------------------------------------------- editor
def test_editor_loads_and_saves_the_new_fields(make):
    profile = Profile(name="A", restart_on_crash=True, restart_max_tries=5,
                      restart_window_minutes=30, log_to_file=True)
    window = make([profile])
    editor = window.editor
    assert editor.restart_on_crash.isChecked() and editor.log_to_file.isChecked()
    assert editor.restart_max_tries.value() == 5 and editor.restart_window_minutes.value() == 30
    assert not editor.restart_row.isHidden()
    editor.restart_max_tries.setValue(7)
    editor.restart_window_minutes.setValue(15)
    editor.log_to_file.setChecked(False)
    assert (profile.restart_max_tries, profile.restart_window_minutes, profile.log_to_file) == (7, 15, False)
    editor.restart_on_crash.setChecked(False)
    assert profile.restart_on_crash is False
    assert editor.restart_row.isHidden()


def test_editor_hides_the_restart_numbers_until_ticked(make):
    profile = Profile(name="A")
    window = make([profile, Profile(name="B", restart_on_crash=True)])
    assert window.editor.restart_row.isHidden()
    window.editor.restart_on_crash.setChecked(True)
    assert not window.editor.restart_row.isHidden() and profile.restart_on_crash
    window._select_profile(window.store.profiles[1])
    assert window.editor.restart_on_crash.isChecked()
    assert not window.editor.restart_row.isHidden()


def test_log_folder_button_follows_log_to_file(make):
    window = make([Profile(name="A")])
    assert not window.open_logs_button.isEnabled()
    window.editor.log_to_file.setChecked(True)
    assert window.open_logs_button.isEnabled()


# ---------------------------------------------------------------- preferences
def test_preferences_save_the_new_settings(make, monkeypatch):
    window = make()
    seen = {}

    def fake_exec(self):
        seen["tray_boxes"] = [self.notify_ready.isEnabled(), self.ram_notify.isEnabled()]
        self.notify_ready.setChecked(True)
        self.notify_crash.setChecked(False)
        self.notify_stopped.setChecked(True)
        self.ram_notify.setChecked(True)
        self.ram_warn.setValue(25)
        self.log_file_max_mb.setValue(5)
        self.log_files_keep.setValue(3)
        self.stagger.setValue(7.0)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(main_window.PreferencesDialog, "exec", fake_exec)
    window._open_preferences()
    s = window.store.settings
    assert (s.notify_ready, s.notify_crash, s.notify_stopped, s.ram_notify) == (True, False, True, True)
    assert (s.ram_warn_percent, s.log_file_max_mb, s.log_files_keep) == (25, 5, 3)
    assert window.manager._stagger_ms == 7000


def test_preferences_load_the_saved_values(make):
    window = make(settings={"ram_warn_percent": 33, "log_file_max_mb": 8, "log_files_keep": 4,
                            "notify_ready": True})
    dialog = main_window.PreferencesDialog(window.store.settings, window)
    assert dialog.ram_warn.value() == 33 and dialog.log_file_max_mb.value() == 8
    assert dialog.log_files_keep.value() == 4 and dialog.notify_ready.isChecked()


def test_stagger_setting_is_given_to_the_manager_at_start(make):
    window = make(settings={"stagger_seconds": 4.5})
    assert window.manager._stagger_ms == 4500
    assert window.manager._unattended_check == window._unattended_refusal


# ---------------------------------------------------------------- unattended check
def test_unattended_check_allows_a_clean_profile(make):
    window = make([Profile(name="A", port=8188)])
    assert window._unattended_refusal(window.store.profiles[0]) is None


def test_unattended_check_refuses_a_validation_error(make):
    profile = Profile(name="A", port=0)
    window = make([profile])
    assert window._unattended_refusal(profile)


def test_unattended_check_refuses_a_port_used_by_another_program(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    ui_support.FakePortWatcher.open_ports = {8188}
    reason = window._unattended_refusal(profile)
    assert reason and "8188" in reason


def test_unattended_check_turns_the_same_gpu_warning_into_a_refusal(make):
    first = Profile(name="First", port=8188, gpu_mode=GPU_AUTO)
    second = Profile(name="Second", port=8189, gpu_mode=GPU_AUTO)
    window = make([first, second])
    activate(window, first)
    reason = window._unattended_refusal(second)
    assert reason and "every GPU" in reason


def test_unattended_check_refuses_when_wsl_ram_is_low(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    make.reads["value"] = LOW
    reason = window._unattended_refusal(profile)
    assert reason and "3.1 of 64.0 GB" in reason


def test_unattended_check_uses_the_monitors_reading_without_a_new_one(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    window.ram_monitor.running = True
    window.ram_monitor.last = LOW
    window.ram_monitor.last_age = 2.0
    assert window._unattended_refusal(profile)
    assert make.reads["count"] == 0


def test_unattended_check_ignores_an_old_or_missing_monitor_reading(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    window.ram_monitor.running = True
    window.ram_monitor.last = LOW
    window.ram_monitor.last_age = 30.0           # too old: a fresh reading is taken instead
    assert window._unattended_refusal(profile) is None
    assert make.reads["count"] == 1
    window.ram_monitor.last = None               # running, but nothing from this run yet
    window.ram_monitor.last_age = None
    window._unattended_refusal(profile)
    assert make.reads["count"] == 2
    window.ram_monitor.running = False           # stopped: never trusted
    window.ram_monitor.last = LOW
    window.ram_monitor.last_age = 1.0
    window._unattended_refusal(profile)
    assert make.reads["count"] == 3


def test_log_folder_is_per_profile_id(make, tmp_path):
    a = Profile(name="A:B", log_to_file=True)
    b = Profile(name="A?B", log_to_file=True)
    window = make([a, b])
    activate(window, a)
    activate(window, b)
    folders = {w._folder for w in window._writers.values()}
    assert len(window._writers) == 2 and len(folders) == 2


# ---------------------------------------------------------------- start dialog
@pytest.fixture
def starts(monkeypatch):
    """Records what a start does, so nothing reaches WSL."""
    log: dict = {"asked": [], "started": []}

    def install(window, answer=True):
        monkeypatch.setattr(window, "_request_catalog", lambda *a, **k: None)
        monkeypatch.setattr(window.manager, "start", lambda *a, **k: log["started"].append(a[0].name))
        monkeypatch.setattr(window, "_confirm",
                            lambda title, text, ok, danger=False: log["asked"].append(text) or answer)
        return log

    return install


def test_start_asks_when_wsl_ram_is_low(make, starts):
    window = make([Profile(name="A", port=8188)])
    log = starts(window, answer=False)
    make.reads["value"] = LOW
    window._start_profiles(window.store.profiles)
    assert len(log["asked"]) == 1
    assert ("WSL has only 3.1 of 64.0 GB RAM available (below the 10% set in Preferences). "
            "Starting another server may stop WSL and every server in it.") in log["asked"][0]
    assert log["started"] == []


def test_start_goes_on_when_the_ram_reading_fails(make, starts):
    window = make([Profile(name="A", port=8188)])
    log = starts(window)
    make.reads["value"] = None
    window._start_profiles(window.store.profiles)
    assert log["asked"] == [] and log["started"] == ["A"]


def test_start_does_not_ask_when_ram_is_fine(make, starts):
    window = make([Profile(name="A", port=8188)])
    log = starts(window)
    window._start_profiles(window.store.profiles)
    assert log["asked"] == [] and log["started"] == ["A"]


def test_start_low_ram_limit_comes_from_preferences(make, starts):
    window = make([Profile(name="A", port=8188)], settings={"ram_warn_percent": 2})
    log = starts(window)
    make.reads["value"] = LOW   # about 4.8 percent free: fine for a 2 percent limit
    window._start_profiles(window.store.profiles)
    assert log["asked"] == []


# ---------------------------------------------------------------- RAM watch
def test_ram_monitor_runs_only_while_something_is_active(make):
    profile = Profile(name="A", port=8188, distro="Ubuntu-24.04", user="jeff")
    window = make([profile])
    assert not window.ram_monitor.running
    inst = activate(window, profile)
    assert window.ram_monitor.running
    assert window.ram_monitor.started == [("Ubuntu-24.04", "jeff")]
    window._on_state_changed(profile.id)   # a second change does not start another reader
    assert window.ram_monitor.started == [("Ubuntu-24.04", "jeff")]
    end(window, inst)
    assert not window.ram_monitor.running


def test_ram_bar_shows_readings_and_goes_idle(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    inst = activate(window, profile)
    window.ram_monitor.updated.emit(FINE)
    assert window.ram_bar._info == FINE and not window.ram_bar._stale
    end(window, inst)
    assert window.ram_bar._stale


def test_ram_notification_once_for_each_drop(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    activate(window, profile)
    notifier = window.notifier
    for info in (FINE, LOW, LOW, LOW):
        window.ram_monitor.updated.emit(info)
    assert [c[0] for c in notifier.calls].count("ram_low") == 1
    window.ram_monitor.updated.emit(FINE)
    window.ram_monitor.updated.emit(LOW)
    assert [c[0] for c in notifier.calls].count("ram_low") == 2
    assert notifier.calls[0] == ("ram_low", pytest.approx(3.1, abs=0.01), 64.0)


def test_unavailable_reader_shows_no_reading(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    activate(window, profile)
    window.ram_monitor.updated.emit(LOW)
    window.ram_monitor.unavailable.emit("wsl.exe could not be started")
    assert window.ram_bar._info is None and window._ram_low is False


# ---------------------------------------------------------------- the log
def test_search_bar_follows_the_shown_log(make):
    first, second = Profile(name="A", port=8188), Profile(name="B", port=8189)
    window = make([first, second])
    assert window.log_search._log is None and not window.log_search.isEnabled()
    window._on_output(first.id, "alpha one\nalpha two\n")
    window._on_output(second.id, "beta\n")
    window.log_stack.setCurrentWidget(window._logs[first.id])
    assert window.log_search._log is window._logs[first.id] and window.log_search.isEnabled()
    window.log_search.field.setText("alpha")
    assert window.log_search.count_label.text() == "2 matches"
    window._select_profile(second)
    assert window.log_search._log is window._logs[second.id]
    assert window.log_search.count_label.text() == "No match"
    window.log_stack.setCurrentWidget(window._empty_log)
    assert window.log_search._log is None and not window.log_search.isEnabled()


def test_ctrl_f_focuses_the_search_field_on_the_log_tab(make):
    window = make()
    window._focus_log_search()
    assert window.tabs.currentIndex() == 1


def test_save_log_writes_the_file_and_names_it_after_the_configuration(make, tmp_path, monkeypatch):
    profile = Profile(name="My: config", port=8188)
    window = make([profile])
    window._on_output(profile.id, "line one\n")
    window.log_stack.setCurrentWidget(window._logs[profile.id])
    target = tmp_path / "saved.log"
    seen = {}

    def fake_dialog(parent, title, start, filters):
        seen["start"] = start
        return str(target), ""

    monkeypatch.setattr(main_window.QFileDialog, "getSaveFileName", staticmethod(fake_dialog))
    window._save_log()
    assert "line one" in target.read_text(encoding="utf-8")
    name = seen["start"].replace("\\", "/").rsplit("/", 1)[-1]
    assert name.startswith("My_ config_") and name.endswith(".log")


def test_save_log_shows_an_error_when_saving_fails(make, tmp_path, monkeypatch):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    window._on_output(profile.id, "x\n")
    window.log_stack.setCurrentWidget(window._logs[profile.id])
    bad = tmp_path / "no_such_folder" / "x.log"
    monkeypatch.setattr(main_window.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a: (str(bad), "")))
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: shown.append(a[1])))
    window._save_log()
    assert shown == ["Could not save the log"]


def test_open_log_folder_opens_the_configurations_folder(make, tmp_path, monkeypatch):
    profile = Profile(name="A", port=8188, log_to_file=True)
    window = make([profile])
    opened = []
    monkeypatch.setattr(main_window.QDesktopServices, "openUrl", staticmethod(lambda url: opened.append(url)))
    window._open_log_folder()
    assert opened == []   # nothing was written yet: a message, not a failed open
    (tmp_path / "logs" / f"A ({profile.id[:8]})").mkdir(parents=True)
    window._open_log_folder()
    assert len(opened) == 1 and opened[0].toLocalFile().replace("\\", "/").endswith(f"/logs/A ({profile.id[:8]})")


# ---------------------------------------------------------------- log files
def test_log_file_is_written_only_with_log_to_file_and_closed_at_the_end(make, tmp_path):
    on = Profile(name="On", port=8188, log_to_file=True)
    off = Profile(name="Off", port=8189)
    window = make([on, off])
    inst_on = activate(window, on)
    inst_off = activate(window, off)
    assert on.id in window._writers and off.id not in window._writers
    window._on_output(on.id, "hello server\n")
    window._on_output(off.id, "not saved\n")
    path = window._writers[on.id].path
    assert path is not None and path.parent == tmp_path / "logs" / f"On ({on.id[:8]})"
    end(window, inst_on)
    end(window, inst_off)
    assert window._writers == {}
    assert "hello server" in path.read_text(encoding="utf-8")
    assert not (tmp_path / "logs" / "Off").exists()


def test_a_new_run_gets_a_new_writer_with_the_started_with_settings(make, tmp_path):
    profile = Profile(name="A", port=8188, log_to_file=True)
    window = make([profile])
    inst = activate(window, profile)
    first = window._writers[profile.id]
    end(window, inst, State.FAILED)
    assert profile.id not in window._writers
    inst.profile = profile.snapshot()
    inst.state = State.STARTING
    window._on_state_changed(profile.id)
    assert window._writers[profile.id] is not first


def test_log_file_error_is_shown_once_in_the_log_and_the_status_bar(make, tmp_path):
    profile = Profile(name="A", port=8188, log_to_file=True)
    window = make([profile])
    activate(window, profile)
    (tmp_path / "logs").write_text("a file where the folder should be", encoding="utf-8")
    window._on_output(profile.id, "first\n")
    assert window._writers[profile.id].error
    window._on_output(profile.id, "second\n")
    window._logs[profile.id]._flush()
    text = window._logs[profile.id].toPlainText()
    assert text.count("The log file could not be written") == 1
    assert "could not be written" in window.statusBar().currentMessage()


# ---------------------------------------------------------------- notifications
def test_notifier_gets_the_crash_signals_with_the_configuration_name(make):
    profile = Profile(name="Main", port=8188)
    window = make([profile])
    window.manager.crashed.emit(profile.id, 1)
    window.manager.restart_scheduled.emit(profile.id, 2, 3)
    window.manager.restart_gave_up.emit(profile.id, 3)
    window.manager.restart_refused.emit(profile.id, "port busy")
    assert window.notifier.calls == [("crashed", "Main", 1), ("restarting", "Main", 2, 3),
                                     ("gave_up", "Main", 3), ("refused", "Main", "port busy")]


def test_notifier_gets_ready_with_the_url(make):
    profile = Profile(name="Main", port=8188)
    window = make([profile])
    inst = activate(window, profile, State.STARTING)
    window.manager.ready.emit(profile.id)
    assert window.notifier.calls == [("ready", "Main", inst.url)]


def test_notifier_gets_stopped_only_after_a_stop(make):
    first, second, third = (Profile(name=n, port=8188 + i) for i, n in enumerate("ABC"))
    window = make([first, second, third])
    a = activate(window, first)
    b = activate(window, second)
    c = activate(window, third)
    end(window, a, State.STOPPED, stop_requested=True)    # the user pressed Stop
    end(window, b, State.STOPPED, stop_requested=False)   # a clean exit by itself
    end(window, c, State.FAILED, stop_requested=False)    # a crash: a different message
    assert window.notifier.calls == [("stopped", "A")]


def test_no_stopped_notice_while_the_launcher_quits(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    inst = activate(window, profile)
    window._quitting = True
    end(window, inst, State.STOPPED, stop_requested=True)
    assert window.notifier.calls == []
