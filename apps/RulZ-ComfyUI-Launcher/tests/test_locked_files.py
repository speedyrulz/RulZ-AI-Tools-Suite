"""Another program (a virus scanner, a backup) holds one of the launcher's own files for a moment, or for longer.
A file that is only held is not damaged: it is read again, and never replaced or renamed."""
from __future__ import annotations

import builtins
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import ui_support
from rulz_comfy_launcher import alerts, httpcontrol, model
from rulz_comfy_launcher.detachedrun import DetachedRecords
from rulz_comfy_launcher.model import Profile
from rulz_comfy_launcher.rescue import RescueStore
from rulz_comfy_launcher.startreport import SeenStore, seen_path
from rulz_comfy_launcher.ui import main_window
from test_detached import entry
from test_rescue import Driver, filled, take

ALWAYS = 10 ** 6


@pytest.fixture
def hold(monkeypatch):
    """``hold(path, times)``: the next ``times`` tries to read the file fail, as on Windows while another program
    has it open for itself. ``hold(path, 0)`` lets it go."""
    left: dict[str, int] = {}
    read_text, real_open = Path.read_text, builtins.open

    def check(path):
        name = os.path.abspath(path)
        if left.get(name, 0) > 0:
            left[name] -= 1
            raise PermissionError(13, "in use by another process", name)

    def text(self, *args, **kwargs):
        check(self)
        return read_text(self, *args, **kwargs)

    def opened(file, mode="r", *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and "r" in mode:
            check(file)
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", text)
    monkeypatch.setattr(builtins, "open", opened)
    monkeypatch.setattr(model, "READ_RETRY_SECONDS", 0)
    return lambda path, times: left.__setitem__(os.path.abspath(path), times)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    made = []

    def make(**kwargs):
        made.append(ui_support.make_window(tmp_path, monkeypatch, **kwargs))
        return made[-1]
    yield make
    for w in made:
        w.control_http.stop()
        ui_support.close_window(w)


# -- the servers that keep running -----------------------------------------------
def _records(tmp_path, *names) -> tuple[Path, list[str]]:
    path = tmp_path / "config.detached.json"
    records = DetachedRecords(path)
    profiles = [Profile(name=name, distro="Ubuntu-24.04") for name in names]
    for p in profiles:
        records.put(p.id, entry(p))
    return path, [p.id for p in profiles]


def test_a_server_list_that_is_locked_for_a_moment_is_read(tmp_path, hold):
    path, ids = _records(tmp_path, "A", "B")
    hold(path, 2)
    records = DetachedRecords(path)
    records.load()
    assert list(records.servers) == ids and records.load_error == ""
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_a_server_list_that_stays_locked_is_left_alone(tmp_path, hold):
    path, ids = _records(tmp_path, "A", "B")
    before = path.read_bytes()
    hold(path, ALWAYS)
    records = DetachedRecords(path)
    records.load()
    assert records.servers == {} and "could not be read" in records.load_error and "left as it is" in records.load_error
    new = Profile(name="New", distro="Ubuntu-24.04")
    with pytest.raises(OSError, match="not overwritten"):
        records.put(new.id, entry(new))
    records.drop(new.id)                  # as after a refused start: nothing of it is in the file
    assert path.read_bytes() == before and [p.name for p in tmp_path.iterdir()] == [path.name]
    # Free again: a new server is saved next to the ones in the file, and the next launcher finds them all.
    hold(path, 0)
    records.put(new.id, entry(new))
    records.update(new.id, linux_pid=777)
    again = DetachedRecords(path)
    again.load()
    assert set(again.servers) == {*ids, new.id} and again.servers[new.id]["linux_pid"] == 777
    records.drop(new.id)
    again.load()
    assert set(again.servers) == set(ids)


def test_a_server_list_that_was_locked_and_is_damaged_is_kept_aside_when_saving(tmp_path, hold):
    path = tmp_path / "config.detached.json"
    path.write_text("{not json", encoding="utf-8")
    hold(path, ALWAYS)
    records = DetachedRecords(path)
    records.load()
    hold(path, 0)
    new = Profile(name="New", distro="Ubuntu-24.04")
    records.put(new.id, entry(new))
    kept, = tmp_path.glob("config.detached.unreadable-*.json")
    assert kept.read_text(encoding="utf-8") == "{not json"
    assert list(json.loads(path.read_text(encoding="utf-8"))["servers"]) == [new.id]


# -- phone alerts ----------------------------------------------------------------
def _alerts(tmp_path) -> Path:
    path = alerts.secrets_path(tmp_path / "config.json")
    alerts.Alerts(path).configure([alerts.Channel(alerts.NTFY, url="https://ntfy.sh/t")])
    return path


def test_phone_alert_settings_that_are_locked_for_a_moment_are_used(tmp_path, hold):
    path = _alerts(tmp_path)
    hold(path, 2)
    obj = alerts.Alerts(path)
    assert obj.wants(alerts.CRASHED) and obj.load_problem == ""


@pytest.mark.parametrize("damaged", [False, True])
def test_phone_alerts_that_are_off_are_said_in_the_tray(window, tmp_path, hold, damaged):
    path = _alerts(tmp_path)
    if damaged:
        path.write_bytes(b"{ damaged")
    else:
        hold(path, ALWAYS)
    before = path.stat().st_size
    w = window()                          # in the tray at sign-in nobody sees its status bar
    assert w.phone.alerts.channels == () and path.stat().st_size == before
    notice, = [text for text in w._pending_tray if "phone alerts are off" in text]
    assert ("Start the launcher again" in notice) is not damaged


# -- the control service's token -------------------------------------------------
def test_a_token_that_is_locked_for_a_moment_is_kept(tmp_path, hold):
    path = httpcontrol.token_path(tmp_path / "config.json")
    token = httpcontrol.ensure_token(path)
    hold(path, 2)
    assert httpcontrol.ensure_token(path) == token
    hold(path, ALWAYS)
    with pytest.raises(PermissionError):
        httpcontrol.ensure_token(path)
    hold(path, 0)
    assert httpcontrol.ensure_token(path) == token


def test_a_token_that_stays_locked_keeps_the_service_off_and_is_not_replaced(window, tmp_path, hold):
    path = httpcontrol.token_path(tmp_path / "config.json")
    token = httpcontrol.ensure_token(path)
    hold(path, ALWAYS)
    w = window(settings={"control_http_enabled": True, "control_http_port": 0})
    assert not w.control_http.is_listening()
    assert [text for text in w._pending_tray if "control service is off" in text and "could not be read" in text]
    dialog = main_window.PreferencesDialog(w.store.settings, w, control_service=w.control_http, token_file=path)
    assert "could not be read" in dialog.control_state.text() and dialog.control_state.objectName() == "notice"
    # Switched off and on again: no new token that would replace the saved one on OK.
    dialog.control_enabled.setChecked(False)
    dialog.control_enabled.setChecked(True)
    assert dialog.pending_token == "" and dialog.new_token_button.isEnabled()
    hold(path, 0)
    w._apply_control_http()               # what OK does
    assert w.control_http.is_listening() and w.control_http.token == token
    # The button still replaces it.
    dialog.new_token_button.click()
    assert httpcontrol.read_token(path) == w.control_http.token == dialog.token_field.text() != token


# -- saved jobs ------------------------------------------------------------------
def _saved_jobs(tmp_path) -> tuple[RescueStore, Path]:
    store = RescueStore(tmp_path / "config.json")
    book, outcome = take(store, Driver(filled(3)))
    assert outcome.stop_now
    return store, book.path


def test_saved_jobs_that_are_locked_for_a_moment_are_offered(tmp_path, hold):
    _store, path = _saved_jobs(tmp_path)
    hold(path, 2)
    again = RescueStore(tmp_path / "config.json")
    again.load()
    assert [len(b.left) for b in again.open_books()] == [3] and again.problems == []


def test_saved_jobs_that_stay_locked_are_kept_and_waited_for_only_once(tmp_path, hold, monkeypatch):
    paths = [_saved_jobs(tmp_path)[1] for _ in range(3)]
    for path in paths:
        hold(path, ALWAYS)
    waits = []
    monkeypatch.setattr(model.time, "sleep", waits.append)
    again = RescueStore(tmp_path / "config.json")
    again.load()
    assert again.books == [] and len(again.problems) == 3 and "cannot be used" in again.problems[0]
    assert len(waits) == model.READ_TRIES - 1 and all(path.exists() for path in paths)


# -- the custom nodes of the last start --------------------------------------------
def test_the_names_of_the_other_configurations_survive_a_lock(tmp_path, hold):
    path = seen_path(tmp_path / "config.json")
    store = SeenStore(path)
    store.save("a", {"x"})
    store.save("b", {"y"})
    hold(path, 2)
    assert store.names("a") == {"x"}      # the report asks for them just before it saves the new ones
    store.save("a", {"x", "new"})
    assert (store.names("a"), store.names("b")) == ({"x", "new"}, {"y"})
    hold(path, ALWAYS)
    assert store.names("a") is None
    store.save("a", {"z"})
    store.remove("a")
    hold(path, 0)
    assert (store.names("a"), store.names("b")) == ({"x", "new"}, {"y"})


# -- a real lock -------------------------------------------------------------------
@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to open a file another program holds")
def test_files_that_windows_really_refuses_to_open(tmp_path, monkeypatch):
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                     wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    monkeypatch.setattr(model, "READ_RETRY_SECONDS", 1)      # 4 seconds in all, on a busy machine too

    def held(path, use):
        """``use()`` while the file is open for one program alone, which lets it go after 0.3 seconds."""
        none, end = ctypes.c_void_p(-1).value, time.monotonic() + 10
        handle = none
        while handle == none and time.monotonic() < end:   # a scanner may still look at the file just written
            handle = kernel32.CreateFileW(str(path), 0x80000000, 0, None, 3, 0x80, None)   # read, share nothing
            if handle == none:
                time.sleep(0.05)
        assert handle != none
        with pytest.raises(PermissionError):
            open(path, "rb")
        release = threading.Timer(0.3, kernel32.CloseHandle, [handle])
        release.start()
        try:
            return use()
        finally:
            release.join()

    path, ids = _records(tmp_path, "A")
    records = DetachedRecords(path)
    held(path, records.load)
    assert list(records.servers) == ids and records.load_error == ""

    path = _alerts(tmp_path)
    obj = held(path, lambda: alerts.Alerts(path))
    assert obj.wants(alerts.CRASHED) and obj.load_problem == ""

    path = httpcontrol.token_path(tmp_path / "config.json")
    token = httpcontrol.ensure_token(path)
    assert held(path, lambda: httpcontrol.ensure_token(path)) == token

    store = RescueStore(tmp_path / "config.json")
    held(_saved_jobs(tmp_path)[1], store.load)
    assert [len(b.left) for b in store.open_books()] == [3] and store.problems == []
