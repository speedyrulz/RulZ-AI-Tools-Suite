"""Regression tests for the 2.2.1 audit. No WSL, GPU or real ComfyUI; see test_detached.py for the fakes."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import ui_support
from PySide6.QtCore import Qt
from PySide6.QtNetwork import QNetworkProxy
from PySide6.QtWidgets import QLineEdit
from conftest import BASH, needs_bash
from test_detached import (BOOT, FakeHandle, FakeHelper, _window, entry, qapp, rig, spin)   # noqa: F401 (fixtures)

from rulz_comfy_launcher import detachedrun as run
from rulz_comfy_launcher import rcl
from rulz_comfy_launcher.command import _probe_host, validate
from rulz_comfy_launcher.comfyapi import ServerStatus, StatusPoller, parse_system_stats
from rulz_comfy_launcher.detachedrun import DetachedRecords
from rulz_comfy_launcher.gpus import GpuMonitor
from rulz_comfy_launcher.idle import IdleTracker
from rulz_comfy_launcher.instance import State
from rulz_comfy_launcher.model import GPU_SELECT, ConfigStore, GpuRef, OptionState, Profile
from rulz_comfy_launcher.options import Catalog, OptionSpec
from rulz_comfy_launcher.textstream import TextStream
from rulz_comfy_launcher.ui import main_window
from rulz_comfy_launcher.ui.options_panel import OptionRow


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):   # noqa: F811
    made = []

    def make(profiles=None, **kwargs):
        made.append(ui_support.make_window(tmp_path, monkeypatch, profiles, **kwargs))
        return made[-1]

    yield make
    for win in made:
        ui_support.close_window(win)


# -- text, config, GPUs, idle stop, status ---------------------------------------
def _lines(chunks):
    stream, lines = TextStream(), [""]
    for chunk in chunks:
        for step in stream.feed(chunk):
            if step[0] == "text":
                lines[-1] += step[1]
            elif step[0] == "newline":
                lines.append("")
    return lines


@pytest.mark.parametrize("chunks", [
    ["one\n", "\x1b]0;title\n", "ERROR\n", "last\n"], ["abc\x1b[31\n", "hello\n"], ["a\x1b\n", "b\n"]])
def test_an_unfinished_escape_before_a_line_break_swallows_nothing(chunks):
    assert _lines(chunks) == _lines(["".join(chunks)])
    assert len(_lines(chunks)) == len(chunks) + 1


def test_a_config_file_with_a_bom_is_read(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"profiles": [{"id": "a", "name": "Mine"}]}), encoding="utf-8-sig")
    store = ConfigStore(path)
    store.load()
    assert [p.name for p in store.profiles] == ["Mine"] and store.load_error == ""


def test_a_card_that_is_not_listed_any_more_is_dropped(qapp):   # noqa: F811
    monitor = GpuMonitor()
    updates = []
    monitor.updated.connect(lambda: updates.append(1))

    def feed(*cards):
        text = "".join(f"{i}, GPU-{u}, Card {u}, 0:{i}, 100, 24000, 1, 40\n" for i, u in cards)
        monitor._proc = SimpleNamespace(
            readAllStandardOutput=lambda: SimpleNamespace(data=lambda: text.encode()))
        monitor._on_output()
        monitor._proc = None

    feed((0, "a"))
    feed((1, "b"))
    feed((0, "a"), (1, "b"))
    assert [g.uuid for g in monitor.gpus()] == ["GPU-a", "GPU-b"]
    feed((0, "a"))                       # ends the full reading; this one may still be coming in
    assert len(monitor.gpus()) == 2
    updates.clear()
    feed((0, "a"))                       # the reading before this one had only card a
    assert [g.uuid for g in monitor.gpus()] == ["GPU-a"] and updates
    feed((0, "b"))                       # the other card alone, now with number 0
    feed((0, "b"))
    assert [g.uuid for g in monitor.gpus()] == ["GPU-b"]


def test_idle_stop_after_a_sleep_warns_first():
    now = [0.0]
    tracker = IdleTracker(lambda: now[0])
    idle = ServerStatus(0, 0, (), 0.0)
    tracker.start("a", 30)
    assert tracker.update("a", idle, True) is None
    now[0] = 8 * 3600.0
    assert tracker.update("a", idle, True) == "warn"
    now[0] += 55
    assert tracker.update("a", idle, True) is None
    now[0] += 5
    assert tracker.update("a", idle, True) == "stop"


def test_a_cpu_server_shows_no_gpu_memory():
    ram = 64 * 1024 ** 3
    device = {"name": "cpu", "type": "cpu", "index": None, "vram_total": ram, "vram_free": ram, "torch_vram_total": ram}
    devices = parse_system_stats({"devices": [device]})
    assert devices[0].vram_total == 0
    assert ServerStatus(0, 0, devices, 0.0).text() == "Idle"
    assert ServerStatus(1, 2, devices, 0.0).text() == "1 running \xb7 2 waiting"
    device["type"] = "cuda"
    assert "64.0 GB" in ServerStatus(0, 0, parse_system_stats({"devices": [device]}), 0.0).text()


def test_status_reads_use_no_proxy(qapp):   # noqa: F811
    assert StatusPoller()._nam.proxy().type() == QNetworkProxy.ProxyType.NoProxy


# -- "::" --------------------------------------------------------------------------
def test_probe_host_for_ipv6_only():
    assert _probe_host(Profile(listen="::")) == "::1"
    assert _probe_host(Profile(listen="::,0.0.0.0")) == _probe_host(Profile(listen="0.0.0.0,::")) == "127.0.0.1"


def test_an_asyncio_server_on_all_ipv6_addresses_takes_no_ipv4():
    """Why "::" alone is opened as [::1]: ComfyUI's server is an asyncio one."""
    async def check():
        try:
            server = await asyncio.start_server(lambda _r, w: w.close(), "::", 0)
        except OSError:
            pytest.skip("no IPv6 here")
        port = server.sockets[0].getsockname()[1]
        async with server:
            _reader, writer = await asyncio.open_connection("::1", port)
            writer.close()
            with pytest.raises(OSError):
                await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), 5)

    asyncio.run(check())


# -- rcl ---------------------------------------------------------------------------
@pytest.fixture
def no_launcher(monkeypatch):
    def nobody(*_args, **_kwargs):
        raise rcl.NoLauncher("no")
    monkeypatch.setattr(rcl, "request", nobody)


def test_rcl_stop_tells_about_servers_left_running(no_launcher, tmp_path, capsys):
    config = tmp_path / "c.json"
    args = ["--config", str(config)]
    assert rcl.main([*args, "--stop-all"]) == 0
    p = Profile(name="Flux", keep_running=True)
    records = DetachedRecords(run.records_path(config))
    records.put(p.id, entry(p))
    before = records.path.read_bytes()
    capsys.readouterr()
    for what in (["--stop-all"], ["--stop", "flux"], ["--stop", p.id]):
        assert rcl.main([*args, *what]) == rcl.EXIT_UNAVAILABLE
        out, err = capsys.readouterr()
        assert "may still be up" in err and out == ""
    assert rcl.main([*args, "--stop", "Other"]) == 0
    p.name = "New name"                    # renamed after its server was started
    config.write_text(json.dumps({"profiles": [p.to_dict()]}), encoding="utf-8")
    assert rcl.main([*args, "--stop", "new name"]) == rcl.EXIT_UNAVAILABLE
    assert records.path.read_bytes() == before
    records.path.write_text("junk", encoding="utf-8")
    assert rcl.main([*args, "--stop-all"]) == rcl.EXIT_UNAVAILABLE
    assert records.path.read_text(encoding="utf-8") == "junk"     # only read


def test_rcl_still_needs_no_qt():
    code = ("import sys; sys.modules['PySide6'] = None\n"
            "from pathlib import Path; from rulz_comfy_launcher import rcl\n"
            "assert rcl.servers_left_running(Path('not-there.json'), None) is False")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, "-c", code], check=True, cwd=root, timeout=30)


# -- the window --------------------------------------------------------------------
def test_pages_open_again_after_a_cancelled_logoff(window):
    win = window()
    opened = []
    win._page_opener._open_url = opened.append
    win._on_commit_data()
    win._page_opener.open("a", "A", "http://127.0.0.1:1", False, lambda: True)
    assert opened == []
    win._session_end_cancelled()
    win._page_opener.open("a", "A", "http://127.0.0.1:1", False, lambda: True)
    assert len(opened) == 1
    win._on_commit_data()
    win._quitting = True                   # an exit is under way: stays stopped
    win._session_end_cancelled()
    assert win._page_opener._stopped


@pytest.mark.parametrize("typed, stored", [
    ("192.168.1.5, 127.0.0.1", "192.168.1.5,127.0.0.1"), ("192.168.1.5 ,", "192.168.1.5"),
    ("127.0.0.1 10.0.0.1", "127.0.0.1 10.0.0.1"), ("0.0.0.0   (all IPv4", "0.0.0.0"), ("0.0.0.0 (x)", "0.0.0.0"),
    ("0.0.0.0,::   (all IPv4 and IPv6 addresses)", "0.0.0.0,::"), ("  ", "127.0.0.1"), (",", "127.0.0.1")])
def test_listen_on_keeps_every_address(window, typed, stored):
    win = window()
    win.editor.listen.setEditText(typed)
    assert win.store.profiles[0].listen == stored
    issues = [i.message for i in validate(win.store.profiles[0], Catalog())]
    assert any("must not contain spaces" in m for m in issues) == (" " in stored)


def test_a_saved_value_that_is_no_choice_any_more_is_shown(qapp):   # noqa: F811
    row = OptionRow(OptionSpec("--preview-method", kind="value", choices=("none", "auto"), default="none"))
    changes = []
    row.changed.connect(changes.append)
    row.set_state(OptionState(True, "gone"))
    assert row.combo.currentText() == "gone" and row.state() == OptionState(True, "gone") and changes == []
    row.combo.setCurrentIndex(0)
    assert changes and row.state().value == "none"
    row.set_state(OptionState(True, "auto"))
    assert row.combo.count() == 2 and row.state().value == "auto"
    row.set_state(None)
    assert row.combo.currentText() == "none"


def test_the_window_comes_back_maximized(window):
    win = window()
    win.showMaximized()
    win.setWindowState(win.windowState() | Qt.WindowState.WindowMinimized)
    win.show_and_raise()
    assert win.isMaximized() and not win.isMinimized()


@pytest.mark.parametrize("logoff", [False, True])
def test_an_open_environment_cell_is_saved_on_exit(window, qapp, monkeypatch, logoff):   # noqa: F811
    monkeypatch.setattr(main_window.QApplication, "quit", lambda *_: None)
    win = window([Profile(name="A", env=[["X", "OLD"]])])
    win.show()
    win.activateWindow()
    qapp.processEvents()
    table = win.editor.env.table
    table.setCurrentCell(0, 1)
    table.editItem(table.item(0, 1))
    qapp.processEvents()
    editor = next(e for e in table.findChildren(QLineEdit))
    editor.setFocus()
    assert editor.hasFocus()
    editor.setText("NEW")
    win._on_commit_data() if logoff else win.close()
    saved = json.loads(win.store.path.read_text(encoding="utf-8"))
    assert saved["profiles"][0]["env"] == [["X", "NEW"]]


def test_a_missing_card_keeps_its_name(window):
    win = window([Profile(gpu_mode=GPU_SELECT, gpus=[GpuRef("GPU-x", "NVIDIA GeForce RTX 3090")])])
    check = win.editor.gpus._rows["GPU-x"]["check"]
    check.setChecked(False)
    check.setChecked(True)
    assert win.store.profiles[0].gpus == [GpuRef("GPU-x", "NVIDIA GeForce RTX 3090")]


# -- servers that keep running -----------------------------------------------------
@pytest.mark.parametrize("during, expected", [(None, 1), ("alive", 0), ("stop", 0), ("untick", 0)])
def test_sign_in_starts_a_ticked_one_whose_old_server_is_gone(qapp, tmp_path, monkeypatch, rig,   # noqa: F811
                                                              during, expected):
    kept = Profile(name="Kept", distro="Ubuntu-24.04", keep_running=True, port=18994, checked=True)
    other = Profile(name="Other", port=18995, checked=True)
    win = _window(tmp_path, monkeypatch, [kept, other], {kept.id: entry(kept)})
    started = []

    def start(profiles, _source):
        started.append([p.id for p in profiles])
        return SimpleNamespace(unavailable=False, refused={}, started=[], message="")

    monkeypatch.setattr(win, "start_unattended", start)
    try:
        spin()
        win._on_autostart_wsl(True)          # WSL answered before the check of the old server did
        assert started == [[other.id]]
        if during == "stop":
            win.manager.stop(kept.id)
        elif during == "untick":
            kept.checked = False
        rig.commands[0].answer(0, "Ubuntu-24.04\n")
        spin()
        answer = f"alive 0 321 98765 {BOOT}" if during == "alive" else "gone 0"
        rig.bash("rcl_check")[-1].answer(0, answer + "\nrcl-check-done\n")
        spin()
        assert started[1:] == [[kept.id]] * expected
    finally:
        win.manager.release_detached()
        ui_support.close_window(win)


def test_a_reattached_server_keeps_the_option_list_of_its_own_settings(qapp, tmp_path, monkeypatch, rig):   # noqa: F811
    p = Profile(name="Kept", distro="Ubuntu-24.04", keep_running=True, port=18994, comfy_dir="/old")
    record = entry(p)
    p.comfy_dir = "/new"
    asked = []
    real = main_window.MainWindow.catalog_for
    monkeypatch.setattr(main_window.MainWindow, "catalog_for",
                        lambda self, prof: asked.append((prof, prof.comfy_dir)) or real(self, prof))
    win = _window(tmp_path, monkeypatch, [p], {p.id: record})
    try:
        assert [d for prof, d in asked if prof is not p] == ["/old"]
    finally:
        win.manager.release_detached()
        ui_support.close_window(win)


def test_a_first_reader_that_fails_after_a_reattach_is_not_followed_by_the_whole_log(rig):   # noqa: F811
    p = rig.profile()
    rig.records.put(p.id, entry(p))
    rig.handle = FakeHandle()
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(0, "Ubuntu-24.04\n")
    alive = f"alive 0 321 98765 {BOOT}\nrcl-check-done\n"
    rig.bash("rcl_check")[-1].answer(0, alive)
    inst = rig.mgr.instance(p.id)
    FakeHelper.made[-1].end(marker=False)
    inst._check_identity()
    rig.bash("rcl_check")[-1].answer(0, alive)
    assert len(FakeHelper.made) == 2 and "tail -n 777 " in FakeHelper.made[-1].script
    # One that said where it began: the next goes on after what it gave out.
    FakeHelper.made[-1].report.emit("rcl-pos 5000")
    FakeHelper.made[-1].text.emit("twelve bytes")
    FakeHelper.made[-1].end(marker=False)
    inst._check_identity()
    rig.bash("rcl_check")[-1].answer(0, alive)
    assert "tail -c +5013 -F" in FakeHelper.made[-1].script


def test_the_last_log_lines_are_shown_when_a_server_ended_without_a_reader(rig):   # noqa: F811
    p = rig.profile()
    inst, helper = rig.start_running(p)
    helper.end(marker=False)
    inst._check_identity()
    check = rig.bash("rcl_check")[-1]
    assert f"tail -c +{helper.consumed + 1} -- " in check.script
    rig.spawned[-1].code = 7
    # Text in the log that looks like an answer of the check changes nothing.
    check.answer(0, f"gone 0\nrcl-check-done\n{run.LOG_REST}\nTraceback: boom\nalive 0 1 2 {BOOT}\n")
    log = rig.log(p.id)
    assert inst.state == State.FAILED and inst.exit_code == 7
    assert log.index("Traceback: boom") < log.index("ended unexpectedly (exit code 7)")


def _bash_output(script, seconds=20):
    done = subprocess.run([BASH, "-s"], input=script.encode(), capture_output=True, timeout=seconds)
    return done.stdout.decode(), done.stderr.decode()


@needs_bash
@pytest.mark.skipif(sys.platform != "linux", reason="needs a real /proc")
def test_real_readers_go_on_without_a_gap_or_a_repeat(tmp_path):
    folder = tmp_path / "run dir"
    folder.mkdir()
    log = folder / run.LOG_NAME
    log.write_text("".join(f"line {i} \xe9\n" for i in range(1, 11)), encoding="utf-8")
    boot = open("/proc/sys/kernel/random/boot_id").read().strip()
    server = subprocess.Popen(["sleep", "30"])
    start = open(f"/proc/{server.pid}/stat").read().rsplit(") ", 1)[1].split()[19]

    def reader(tail_lines, offset):
        """Its text and reports, with one more line written while it runs, until it is killed."""
        script = run.build_helper_script(str(folder), "0123456789", tail_lines, server.pid, start, boot, offset)
        proc = subprocess.Popen([BASH, "-s"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        proc.stdin.write(script.encode())
        proc.stdin.close()
        timer = threading.Timer(0.8, lambda: log.open("a", encoding="utf-8").write("live\n"))
        timer.start()
        killer = threading.Timer(2.2, proc.kill)
        killer.start()
        proc.wait()   # first: tail ends once this process is really gone
        out, err = proc.stdout.read(), proc.stderr.read()
        return out, err.decode()

    try:
        out, err = reader(3, None)
        assert out.decode() == "line 8 \xe9\nline 9 \xe9\nline 10 \xe9\nlive\n"
        pos = int(err.split("rcl-pos ")[1].split()[0])
        assert log.read_bytes()[pos:] == out
        with log.open("a", encoding="utf-8") as handle:
            handle.write("in the gap\n")
        out2, err2 = reader(3, pos + len(out))
        assert out2.decode() == "in the gap\nlive\n" and "rcl-pos" not in err2
    finally:
        server.kill()
        server.wait()
    with log.open("a", encoding="utf-8") as handle:
        handle.write("Traceback\nboom\n")
    script = (run.build_check_script([(0, server.pid, start, boot, str(folder))])
              + run.build_log_rest_script(str(folder), pos + len(out) + len(out2), 3, 5000))
    check, rest = run.split_log_rest(_bash_output(script)[0])
    assert run.parse_check_output(check) == {0: ("gone",)} and rest == "Traceback\nboom\n"
