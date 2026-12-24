"""Regression tests for the findings of the audit of December 2026."""
from __future__ import annotations

import http.server
import json
import os
import re
import runpy
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from conftest import ROOT, needs_bash, run_bash
from rulz_comfy_launcher import command, gpus, model, rcl
from rulz_comfy_launcher.model import (BACKEND_WINDOWS, ConfigStore, OptionState, Profile, Settings)
from rulz_comfy_launcher.options import Catalog, OptionSpec

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QMessageBox

import ui_support
from rulz_comfy_launcher.comfyapi import StatusPoller, _loads, parse_system_stats
from rulz_comfy_launcher.instance import State
from rulz_comfy_launcher.ui import main_window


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
        ui_support.close_window(w)


def wait_for(check, seconds=10.0):
    end = time.monotonic() + seconds
    while not check() and time.monotonic() < end:
        QTest.qWait(10)
    return check()


# -- the config file is never replaced when its content was not loaded ---------
def _saved(path, *names):
    store = ConfigStore(path)
    store.profiles = [Profile(name=n) for n in names]
    store.save()
    return path.read_bytes()


def _unreadable(monkeypatch, times):
    real, calls = Path.read_text, []

    def read_text(self, *args, **kwargs):
        calls.append(self)
        if len(calls) <= times:
            raise PermissionError(13, "in use")
        return real(self, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(model, "READ_RETRY_SECONDS", 0)


def test_a_config_that_is_locked_for_a_moment_is_read(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    _saved(path, "A", "B")
    _unreadable(monkeypatch, 2)
    store = ConfigStore(path)
    store.load()
    assert [p.name for p in store.profiles] == ["A", "B"]
    assert store.load_error == "" and [p.name for p in tmp_path.iterdir()] == ["config.json"]
    store.save()


def test_a_config_that_stays_locked_is_left_alone(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    before = _saved(path, "A", "B")
    _unreadable(monkeypatch, model.READ_TRIES)
    store = ConfigStore(path)
    store.load()
    assert "not be saved" in store.load_error
    for _ in range(2):
        with pytest.raises(OSError, match="not overwritten"):
            store.save()
    assert path.read_bytes() == before and [p.name for p in tmp_path.iterdir()] == ["config.json"]


def test_a_config_that_appears_after_the_start_is_not_replaced(tmp_path):
    path = tmp_path / "drive" / "config.json"
    store = ConfigStore(path)
    store.load()                       # the drive is not there yet: looks like a first start
    path.parent.mkdir()
    before = _saved(path, "A", "B")    # it is back
    with pytest.raises(OSError, match="not overwritten"):
        store.save()
    assert path.read_bytes() == before


def test_a_first_start_saves_and_saves_again(tmp_path):
    store = ConfigStore(tmp_path / "config.json")
    store.load()
    store.save()
    store.profiles[0].name = "Later"
    store.save()
    again = ConfigStore(store.path)
    again.load()
    assert again.profiles[0].name == "Later"


# -- damaged values in a config file that is valid JSON ------------------------
@pytest.mark.parametrize("settings", [{"splitter": [10 ** 12, 5]}, {"splitter": [10 ** 400, 5]},
                                      {"splitter": [-5, 5]}, {"geometry": "größe"}, {"geometry": 7}])
def test_bad_window_values_do_not_stop_the_start(window, settings):
    loaded = Settings.from_dict(settings)
    assert loaded.splitter == [] and loaded.geometry == ""
    window(settings={"splitter": loaded.splitter, "geometry": loaded.geometry})


def test_a_deeply_nested_config_is_set_aside(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"profiles": ' + "[" * 200000 + "]" * 200000 + "}", encoding="utf-8")
    store = ConfigStore(path)
    store.load()
    assert len(store.profiles) == 1 and list(tmp_path.glob("config.unreadable-*.json"))


def test_half_characters_can_be_saved(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(r'{"profiles": [{"name": "x\ud800", "env": [["A", "\udfff"]]}]}', encoding="utf-8")
    store = ConfigStore(path)
    store.load()
    store.save()
    assert store.profiles[0].name == "x?" and store.profiles[0].env == [["A", "?"]]
    store.profiles[0].name = "y\ud800"   # not from the file: still no error
    store.save()
    assert json.loads(path.read_text(encoding="utf-8"))["profiles"][0]["name"] == "y?"


# -- command line --------------------------------------------------------------
_OUT = Catalog(options=[OptionSpec(name="--output-directory", kind="value", type="path"),
                        OptionSpec(name="--maybe", kind="optional", type="str")])


@needs_bash
def test_a_home_path_in_arguments_becomes_the_home_folder(tmp_path):
    folder = tmp_path / "ComfyUI"
    folder.mkdir()
    (folder / "main.py").write_text("")
    (folder / "py").write_text('#!/bin/bash\nshift 2\nprintf "<%s>" "$@"\n', newline="\n")
    (folder / "py").chmod(0o755)
    profile = Profile(comfy_dir=folder.as_posix(), python="./py", port=1,
                      extra_args="~ '~/a b;$x' a~/b --x=~/c ~user")
    profile.options["--output-directory"] = OptionState(True, "~/out dir")
    done = run_bash(["-s"], "HOME=/the/home\n" + command.build_launch_script(profile, _OUT))
    out = done.stdout.decode()
    assert "<--output-directory></the/home/out dir></the/home></the/home/a b;$x><a~/b><--x=~/c><~user>" in out, \
        out + done.stderr.decode()


def test_the_command_box_shows_a_home_path_that_works_in_a_terminal():
    profile = Profile(extra_args="--a ~/b ~ 'c d'", options={"--output-directory": OptionState(True, "~/out dir")})
    assert command.preview_command(profile, _OUT).endswith("--output-directory ~/'out dir' --a ~/b ~ 'c d'")


@pytest.mark.parametrize("typed, value", [('"D:\\My Out"', "D:\\My Out"), ("D:\\My Out", "D:\\My Out"),
                                          ('"a" "b"', '"a" "b"'), ('"', '"')])
def test_quotes_of_copy_as_path_are_dropped_on_windows(typed, value):
    for name in ("--output-directory", "--maybe"):
        profile = Profile(backend=BACKEND_WINDOWS, options={name: OptionState(True, typed)})
        assert command.tail_args(profile, _OUT) == [name, value]
        profile.backend = model.BACKEND_WSL
        assert command.tail_args(profile, _OUT) == [name, typed]


def test_empty_quotes_are_no_value_on_windows():
    profile = Profile(backend=BACKEND_WINDOWS, comfy_dir="C:\\C", options={"--output-directory": OptionState(True, '""')})
    assert any("needs a value" in i.message for i in command.validate(profile, _OUT))


# -- nvidia-smi ----------------------------------------------------------------
def test_nvidia_smi_of_the_working_folder_is_not_used(tmp_path, monkeypatch):
    monkeypatch.setattr(gpus.sys, "platform", "win32")
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    for name in ("ProgramW6432", "ProgramFiles"):
        monkeypatch.setenv(name, str(tmp_path / "pf"))
    monkeypatch.setattr(gpus.shutil, "which", lambda name: ".\\nvidia-smi.exe")
    assert gpus.find_nvidia_smi() == ""
    old = tmp_path / "pf" / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe"
    old.parent.mkdir(parents=True)
    old.write_text("")
    assert gpus.find_nvidia_smi() == str(old)
    monkeypatch.setattr(gpus.shutil, "which", lambda name: str(tmp_path / "nvidia-smi.exe"))
    assert gpus.find_nvidia_smi() == str(tmp_path / "nvidia-smi.exe")
    (tmp_path / "System32").mkdir()
    (tmp_path / "System32" / "nvidia-smi.exe").write_text("")
    assert gpus.find_nvidia_smi() == str(tmp_path / "System32" / "nvidia-smi.exe")


def test_old_gpu_readings_are_dropped_when_nvidia_smi_keeps_failing(app, monkeypatch):
    monkeypatch.setattr(gpus, "find_nvidia_smi", lambda: "")
    monitor = gpus.GpuMonitor()
    monitor._gpus = {g.uuid: g for g in ui_support.sample_gpus()}
    seen = []
    monitor.updated.connect(lambda: seen.append(1))
    monitor._on_finished()
    assert len(monitor.gpus()) == 2 and not seen      # one end can be a hiccup
    monitor._on_finished()
    monitor._on_finished()
    assert monitor.gpus() == [] and seen == [1]


# -- status poller -------------------------------------------------------------
def test_odd_json_numbers_and_nesting_are_a_failed_or_empty_reading():
    assert _loads(b"[" * 200000) is None
    data = _loads(b'{"devices": [{"type": "cuda", "vram_total": 1e999, "vram_free": NaN, "torch_vram_total": 5}]}')
    device = parse_system_stats(data)[0]
    huge = _loads(b'{"devices": [{"vram_total": ' + b"9" * 400 + b"}]}")
    assert parse_system_stats(huge)[0].vram_total > 10 ** 399
    assert (device.vram_total, device.vram_free, device.torch_vram_total) == (0, 0, 5)


@pytest.mark.parametrize("flood", [False, True])
def test_an_endless_answer_ends_as_a_failed_round(app, flood):
    stop = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            try:
                while not stop.is_set():
                    self.wfile.write(b" " * (100000 if flood else 1))
                    self.wfile.flush()
                    stop.wait(0.001 if flood else 0.03)
            except OSError:
                pass

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    limits = {"max_bytes": 1000000, "deadline_ms": 60000} if flood else {"deadline_ms": 300}
    poller = StatusPoller(60000, 5000, 3, **limits)
    failed = []
    poller.round_failed.connect(failed.append)
    try:
        poller.watch("a", f"http://127.0.0.1:{server.server_port}")
        assert wait_for(lambda: failed == ["a"])
    finally:
        poller.unwatched_all()
        stop.set()
        server.shutdown()
        server.server_close()


def test_closing_during_a_status_request_does_not_crash():
    """What exit does: cancel the open requests, then destroy the poller. In its own process, as it can crash."""
    code = """
import gc, socket
from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer
from rulz_comfy_launcher.comfyapi import StatusPoller

def run(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()

app = QCoreApplication([])
server = socket.create_server(("127.0.0.1", 0))   # accepts, never answers
poller = StatusPoller(60000, 5000, 3)
poller.watch("a", f"http://127.0.0.1:{server.getsockname()[1]}")
run(200)
poller.unwatched_all()
poller = None
gc.collect()
run(200)
print("survived")
"""
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "survived" in done.stdout, done.stderr


# -- rcl and the source start --------------------------------------------------
@pytest.mark.parametrize("args, says", [(["--start", "A", "--wait", "9"], "goes on in the launcher"),
                                        (["--status"], "Interrupted.")])
def test_ctrl_c_ends_rcl_without_a_traceback(monkeypatch, capsys, args, says):
    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(rcl, "request", interrupted)
    assert rcl.main(args) == 130
    assert says in capsys.readouterr().err


def test_a_start_without_pyside_says_what_to_install(monkeypatch):
    main = runpy.run_path(str(ROOT / "main.pyw"), run_name="not_main")
    said = []
    main["_load"].__globals__["_report"] = said.append
    monkeypatch.setitem(sys.modules, "rulz_comfy_launcher.app", None)
    monkeypatch.setattr(sys, "executable", os.path.join("py", "pythonw.exe"))
    assert main["_load"]() is None
    assert "requirements.txt" in said[0] and os.path.join("py", "python.exe") in said[0]


def test_only_modules_of_pyside6_essentials_are_used():
    code = "\n".join(p.read_text(encoding="utf-8") for folder in ("rulz_comfy_launcher", "tests", "tools")
                     for p in (ROOT / folder).rglob("*.py"))
    used = set(re.findall(r"^\s*from PySide6\.(\w+) import", code, re.M))
    assert used and used <= {"QtCore", "QtGui", "QtNetwork", "QtSvg", "QtTest", "QtWidgets"}


# -- the window ----------------------------------------------------------------
def _double_click(button):
    at, kinds = QPointF(button.rect().center()), QEvent.Type
    for kind in (kinds.MouseButtonPress, kinds.MouseButtonRelease, kinds.MouseButtonDblClick,
                 kinds.MouseButtonRelease):
        held = Qt.MouseButton.NoButton if kind == kinds.MouseButtonRelease else Qt.MouseButton.LeftButton
        QApplication.sendEvent(button, QMouseEvent(kind, at, button.mapToGlobal(at), Qt.MouseButton.LeftButton,
                                                   held, Qt.KeyboardModifier.NoModifier))


def test_a_double_click_does_one_thing(window, monkeypatch):
    w = window()
    w.show()
    profile, calls, state = w.store.profiles[0], [], [State.RUNNING]
    monkeypatch.setattr(w.manager, "state", lambda _id: state[0])

    def act(name, after):
        def run(*_):
            calls.append(name)
            state[0] = after
            w._refresh_header()
        return run
    monkeypatch.setattr(w.manager, "stop", act("stop", State.STOPPING))
    monkeypatch.setattr(w.manager, "force_stop", act("force", State.STOPPING))
    monkeypatch.setattr(w, "_start_profiles", act("start", State.RUNNING))
    w._refresh_header()
    row = w._rows[profile.id].button
    _double_click(w.stop_button)
    assert calls == ["stop"]
    QTest.mouseClick(w.stop_button, Qt.MouseButton.LeftButton)   # a separate click still forces
    assert calls == ["stop", "force"]
    calls.clear()
    state[0] = State.STOPPED
    _double_click(row)
    assert calls == ["start"]
    _double_click(row)
    assert calls == ["start", "stop"]


def test_preferences_fit_a_small_screen(window):
    w = window()
    dialog = main_window.PreferencesDialog(w.store.settings, w, control_service=w.control_http,
                                           token_file=w._control_token_path(), startup_state="other")
    dialog.show()
    try:
        assert dialog.height() <= dialog.screen().availableGeometry().height()
        dialog.resize(dialog.width(), 500)
        QTest.qWait(20)
        assert dialog.height() == 500
        box = dialog.findChild(QDialogButtonBox)
        assert box.mapTo(dialog, QPoint(0, box.height())).y() <= 500
        assert dialog._body.width() <= dialog._scroll.viewport().width()   # nothing cut at the side
        QTest.keyClick(dialog, Qt.Key.Key_Tab)
        assert dialog.focusWidget() is dialog.theme
        # Scrolling over a field must not change it.
        before = dialog.stop_timeout.value()
        at = QPointF(5, 5)
        QApplication.sendEvent(dialog.stop_timeout, QWheelEvent(
            at, dialog.stop_timeout.mapToGlobal(at), QPoint(), QPoint(0, -120), Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))
        assert dialog.stop_timeout.value() == before
    finally:
        dialog.close()
        dialog.deleteLater()


def test_the_option_button_follows_an_edited_folder(window):
    w = window()
    profile, options = w._current, w.editor.options
    old = w._catalog_key(profile)
    w._catalog_busy.add(old)
    w._on_profile_edited()
    assert not options.refresh_button.isEnabled()
    profile.comfy_dir = "~/Other"
    w._on_profile_edited()
    assert options.refresh_button.isEnabled()


def test_a_failed_distro_list_is_asked_for_again(window, monkeypatch):
    w = window()
    asked = []

    def list_distros(parent=None):
        asked.append(ui_support._NeverFinishes(parent))
        return asked[-1]
    monkeypatch.setattr(main_window.wsl, "list_distros", list_distros)
    w._distros_asked = False
    w._ensure_distros()
    asked[0].finished.emit(-1, "", "timeout")
    w.show_and_raise()
    assert len(asked) == 2
    asked[1].finished.emit(0, "Ubuntu\n", "")
    w.show_and_raise()
    assert len(asked) == 2


def test_names_that_look_like_html_are_shown_as_they_are(window, monkeypatch):
    w = window(profiles=[Profile(name="Flux <s>old</s> test")])
    assert "&lt;s&gt;" in w._rows[w.store.profiles[0].id].toolTip()
    assert main_window.plain("a & b\nc < d") == "a & b\nc < d"
    seen = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: seen.append(box.textFormat()))
    w._confirm("Title", "Delete '<s>x</s>'?\n\nNow.", "Delete")
    assert seen == [Qt.TextFormat.PlainText]
