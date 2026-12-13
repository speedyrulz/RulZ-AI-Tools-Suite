"""Regression tests for the open items O3 (polling in the tray), O4 (logoff) and O5 (delete one row).
Offscreen; no WSL, GPU or sockets."""
from __future__ import annotations

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QObject
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication, QMessageBox

import ui_support
from rulz_comfy_launcher import instance as instance_mod
from rulz_comfy_launcher.gpus import GpuMonitor
from rulz_comfy_launcher.instance import State
from rulz_comfy_launcher.model import Profile


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def make(qapp, tmp_path, monkeypatch):
    windows = []
    calls: list[tuple] = []

    # The stubs of ui_support do not know these calls: record them.
    monkeypatch.setattr(ui_support.FakePortWatcher, "set_interval",
                        lambda self, ms: calls.append(("interval", ms)), raising=False)
    monkeypatch.setattr(ui_support.FakePortWatcher, "check_now",
                        lambda self: calls.append(("check",)), raising=False)
    monkeypatch.setattr(ui_support.FakeGpuMonitor, "start", lambda self: calls.append(("gpu_start",)))
    monkeypatch.setattr(ui_support.FakeGpuMonitor, "stop", lambda self: calls.append(("gpu_stop",)))

    def build(profiles=None, **kwargs):
        window = ui_support.make_window(tmp_path, monkeypatch, profiles=profiles, **kwargs)
        window.show()
        qapp.processEvents()
        calls.clear()
        windows.append(window)
        return window

    build.calls = calls
    yield build
    for window in windows:
        ui_support.close_window(window)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


# ---------------------------------------------------------------- O3
def test_o3_hidden_to_tray_stops_gpu_monitor_and_slows_the_port_watcher(make):
    window = make()
    window._hide_to_tray()
    assert ("gpu_stop",) in make.calls
    assert ("interval", 15000) in make.calls
    make.calls.clear()
    window.show_and_raise()
    assert make.calls[0] == ("gpu_start",)
    assert ("interval", 4000) in make.calls
    assert ("check",) in make.calls
    # A second show does not start everything again.
    make.calls.clear()
    window.show_and_raise()
    assert make.calls == []


def test_o3_a_starting_instance_keeps_the_fast_interval_in_the_tray(make, monkeypatch):
    window = make()
    window._hide_to_tray()
    make.calls.clear()
    profile = window.store.profiles[0]
    monkeypatch.setattr(window.manager, "state", lambda pid: State.STARTING)
    window._sync_polling()
    assert make.calls == [("interval", 4000)]
    monkeypatch.setattr(window.manager, "state", lambda pid: State.RUNNING)
    make.calls.clear()
    window._sync_polling()
    assert make.calls == [("interval", 15000)]
    assert profile is window.store.profiles[0]


def test_o3_port_watcher_set_interval_changes_the_timer(qapp):
    watcher = instance_mod.PortWatcher(interval_ms=4000)
    watcher.set_interval(15000)
    assert watcher._timer.interval() == 15000


def test_o3_gpu_monitor_keeps_its_readings_when_stopped(qapp):
    monitor = GpuMonitor()
    monitor._gpus = {g.uuid: g for g in ui_support.sample_gpus()}
    monitor.stop()
    assert [g.index for g in monitor.gpus()] == [0, 1]


# ---------------------------------------------------------------- O4
class _FakeSession(QObject):
    pass


def test_o4_logoff_accepts_the_close_without_tray_or_question(make, monkeypatch):
    window = make(settings={"close_to_tray": True})
    window.show()
    events = []
    monkeypatch.setattr(window, "_save_now", lambda: events.append("save") or True)
    monkeypatch.setattr(window.manager, "stop_all", lambda: events.append("stop_all"))
    monkeypatch.setattr(window.manager, "cancel", lambda *a: events.append("cancel"), raising=False)
    monkeypatch.setattr(window.manager, "any_active", lambda: False)
    monkeypatch.setattr(QMessageBox, "exec", lambda self: events.append("box") or 0)
    hidden = []
    monkeypatch.setattr(window, "_hide_to_tray", lambda: hidden.append(1))

    window._on_commit_data(_FakeSession())
    assert events == ["save", "stop_all"]

    event = QCloseEvent()
    window.closeEvent(event)
    assert event.isAccepted()
    assert hidden == [] and "box" not in events and "cancel" not in events


def test_o4_logoff_escalates_to_force_stop_when_instances_do_not_end(make, monkeypatch):
    window = make()
    window.SESSION_STOP_WAIT_MS = 50
    window.SESSION_KILL_WAIT_MS = 50
    events = []
    monkeypatch.setattr(window, "_save_now", lambda: True)
    monkeypatch.setattr(window.manager, "stop_all", lambda: events.append("stop_all"))
    monkeypatch.setattr(window.manager, "force_stop_all", lambda: events.append("force"))
    monkeypatch.setattr(window.manager, "any_active", lambda: True)
    original_wait = window._wait_until_idle
    monkeypatch.setattr(window, "_wait_until_idle",
                        lambda ms: (events.append(f"wait {ms}"), original_wait(ms))[1])
    window._on_commit_data(_FakeSession())
    # The forced stop also gets a moment to reach WSL before the handler returns.
    assert events == ["stop_all", "wait 50", "force", "wait 50"]


def _spin(ms):
    import time
    end = time.monotonic() + ms / 1000
    while time.monotonic() < end:
        QCoreApplication.processEvents()
        time.sleep(0.01)


def test_o4_a_cancelled_logoff_returns_to_normal_closing(make, monkeypatch):
    window = make()
    window.SESSION_CANCEL_MS = 50
    stops = []
    monkeypatch.setattr(window, "_save_now", lambda: True)
    monkeypatch.setattr(window.manager, "stop_all", lambda: stops.append(1))
    monkeypatch.setattr(window.manager, "any_active", lambda: False)
    window._on_commit_data(_FakeSession())
    assert window._session_ending
    _spin(200)   # another program cancelled the logoff: the launcher is still running
    assert not window._session_ending
    window._on_commit_data(_FakeSession())   # a later logoff is handled again
    assert stops == [1, 1]


def test_o3_same_interval_does_not_put_the_next_check_off(qapp):
    watcher = instance_mod.PortWatcher(interval_ms=4000)
    watcher._timer.start()
    _spin(300)
    watcher.set_interval(4000)
    assert watcher._timer.remainingTime() < 3900
    watcher.stop()


def test_o4_normal_close_still_goes_to_the_tray(make, monkeypatch):
    window = make(settings={"close_to_tray": True})
    if window._tray is None:
        class _Tray:
            def hide(self): pass
            def showMessage(self, *a): pass
        window._tray = _Tray()
    hidden = []
    monkeypatch.setattr(window, "_hide_to_tray", lambda: hidden.append(1))
    event = QCloseEvent()
    window.closeEvent(event)
    assert not event.isAccepted() and hidden == [1]


# ---------------------------------------------------------------- O5
def _three(make):
    profiles = [Profile(name=n, port=8188 + i) for i, n in enumerate("ABC")]
    window = make(profiles)
    return window, profiles


def _names(window):
    return [window.list.item(i).data(0x0100) for i in range(window.list.count())]


def test_o5_delete_drops_one_row_without_rebuilding_the_list(make, monkeypatch):
    window, (a, b, c) = _three(make)
    window._select_profile(b)
    monkeypatch.setattr(window, "_confirm", lambda *args, **kw: True)
    monkeypatch.setattr(window, "_populate_list",
                        lambda: pytest.fail("the whole list was rebuilt"))
    kept_rows = (window._rows[a.id], window._rows[c.id])
    window._delete_profile()
    assert _names(window) == [a.id, c.id]
    assert (window._rows[a.id], window._rows[c.id]) == kept_rows
    assert b.id not in window._rows and b.id not in window._items
    assert window._current is c                       # the line that moved into its place
    assert window.list.currentItem() is window._items[c.id]


def test_o5_delete_the_last_line_selects_the_one_before(make, monkeypatch):
    window, (a, b, c) = _three(make)
    window._select_profile(c)
    monkeypatch.setattr(window, "_confirm", lambda *args, **kw: True)
    window._delete_profile()
    assert _names(window) == [a.id, b.id]
    assert window._current is b


def test_o5_deleting_the_only_configuration_adds_one_default_row(make, monkeypatch):
    window = make()
    only = window.store.profiles[0]
    monkeypatch.setattr(window, "_confirm", lambda *args, **kw: True)
    monkeypatch.setattr(window, "_populate_list",
                        lambda: pytest.fail("the whole list was rebuilt"))
    window._delete_profile()
    assert len(window.store.profiles) == 1
    new = window.store.profiles[0]
    assert new is not only
    assert _names(window) == [new.id]
    assert set(window._rows) == {new.id} and set(window._items) == {new.id}
    assert window._current is new
    assert window.start_checked.isEnabled() is False   # nothing checked: counter in step


def test_o5_delete_keeps_the_checked_counter_in_step(make, monkeypatch):
    window, (a, b, c) = _three(make)
    a.checked = b.checked = True
    window._refresh_start_checked()
    assert window.start_checked.text() == "Start checked (2)"
    window._select_profile(a)
    monkeypatch.setattr(window, "_confirm", lambda *args, **kw: True)
    window._delete_profile()
    assert window.start_checked.text() == "Start checked (1)"
