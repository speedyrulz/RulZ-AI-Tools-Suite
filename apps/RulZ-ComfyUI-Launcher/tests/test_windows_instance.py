"""WindowsInstance with a FAKE server: a small main.py in a temp folder that prints ComfyUI's ready line and
waits for Ctrl+C. Real processes, a real job object and the real Ctrl+C helper; no GPU, no ComfyUI, no WSL.
Windows only."""
from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows processes, consoles and job objects")

from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rulz_comfy_launcher import wininstance, winjob  # noqa: E402
from rulz_comfy_launcher.command import EXIT_NO_MAIN  # noqa: E402
from rulz_comfy_launcher.instance import InstanceManager, State, is_crash  # noqa: E402
from rulz_comfy_launcher.model import BACKEND_WINDOWS, GPU_CPU, Profile  # noqa: E402
from rulz_comfy_launcher.wininstance import WindowsInstance  # noqa: E402

FAKE_MAIN = r'''
import os, subprocess, sys, time
mode = os.environ.get("FAKE_MODE", "")
print(f"fake pid={os.getpid()} exe={sys.executable}", flush=True)
if mode == "child":
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    print(f"child pid={child.pid}", flush=True)
if mode == "childcrash":
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    print(f"child pid={child.pid}", flush=True)
if mode in ("crash", "childcrash"):
    print("crashing on purpose", flush=True)
    sys.exit(1)
print("progress 1\rprogress 2", end="", flush=True)
print("\nTo see the GUI go to: http://127.0.0.1:0", flush=True)
if mode in ("execv", "execvcrash") and not os.environ.get("FAKE_RESTARTED"):
    # What ComfyUI-Manager's Restart does on Windows: execv with the program and script quoted.
    time.sleep(0.5)
    os.environ["FAKE_RESTARTED"] = "1"
    print("restarting", flush=True)
    os.execv(sys.executable, [f'"{sys.executable}"', f'"{sys.argv[0]}"', *sys.argv[1:]])
if mode == "execvcrash":
    time.sleep(0.5)
    print("crashing after the restart", flush=True)
    sys.exit(3)
try:
    while True:
        time.sleep(0.1)
except KeyboardInterrupt:
    print("clean exit after Ctrl+C", flush=True)
    sys.exit(0)
'''


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def alive(pid: int) -> bool:
    """Whether a process with this number still runs (looked at, never signalled)."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    handle = k32.OpenProcess(0x00100000 | 0x1000, False, int(pid))   # SYNCHRONIZE | QUERY_LIMITED
    if not handle:
        return False
    try:
        return k32.WaitForSingleObject(handle, 0) != 0
    finally:
        k32.CloseHandle(handle)


def wait_until(qapp, condition, timeout=20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if condition():
            return True
        time.sleep(0.02)
    qapp.processEvents()
    return condition()


@pytest.fixture
def server(tmp_path):
    folder = tmp_path / "ComfyUI"
    folder.mkdir()
    (folder / "main.py").write_text(FAKE_MAIN, encoding="utf-8")
    return folder


def make_profile(folder: Path, mode: str = "", python: str | None = None) -> Profile:
    return Profile(name="Fake", backend=BACKEND_WINDOWS, comfy_dir=str(folder),
                   python=sys.executable if python is None else python, port=free_port(), gpu_mode=GPU_CPU,
                   env=[["FAKE_MODE", mode]])


class Watch:
    def __init__(self, inst: WindowsInstance):
        self.text = ""
        self.states: list[State] = []
        self.ready = 0
        inst.output.connect(self._out)
        inst.state_changed.connect(lambda _pid: self.states.append(inst.state))
        inst.ready.connect(self._ready)

    def _out(self, _pid, text):
        self.text += text

    def _ready(self, _pid):
        self.ready += 1

    def pid(self, name: str) -> int:
        match = re.search(rf"{name} pid=(\d+)", self.text)
        return int(match.group(1)) if match else 0


def start(qapp, profile, catalog, stop_timeout=10):
    inst = WindowsInstance(profile.id)
    watch = Watch(inst)
    assert inst.start(profile, catalog, stop_timeout)
    assert inst.state == State.STARTING
    return inst, watch


def finish(qapp, inst):
    if inst.active:
        inst.force_stop()
        wait_until(qapp, lambda: not inst.active, 10)
    inst.deleteLater()
    QCoreApplication.processEvents()


def test_start_ready_then_clean_stop(qapp, server, catalog):
    inst, watch = start(qapp, make_profile(server), catalog)
    try:
        assert wait_until(qapp, lambda: inst.state == State.RUNNING), watch.text
        assert watch.ready == 1 and inst.pid
        assert "[launcher] command: " in watch.text and "--cpu" in watch.text
        assert "progress 1\rprogress 2" in watch.text   # raw chunks: a carriage return is kept for the log
        fake = watch.pid("fake")
        inst.stop()
        assert inst.state == State.STOPPING
        assert wait_until(qapp, lambda: inst.state == State.STOPPED), watch.text
        assert "clean exit after Ctrl+C" in watch.text
        # Stopped (not Failed): no crash restart. is_crash only looks at Failed instances.
        assert inst.exit_code == 0 and inst.stop_requested and State.FAILED not in watch.states
        assert "Still running" not in watch.text      # no forced stop was needed
        assert "restarted itself" not in watch.text   # its console host lingers in the job: not a restart
        assert wait_until(qapp, lambda: not alive(fake), 5)
    finally:
        finish(qapp, inst)


def test_force_stop_ends_the_process_and_what_it_started(qapp, server, catalog):
    inst, watch = start(qapp, make_profile(server, "child"), catalog)
    try:
        assert wait_until(qapp, lambda: inst.state == State.RUNNING), watch.text
        fake, child = watch.pid("fake"), watch.pid("child")
        assert fake and child and alive(child)
        inst.force_stop()
        assert wait_until(qapp, lambda: inst.state == State.STOPPED), watch.text
        assert wait_until(qapp, lambda: not alive(fake) and not alive(child), 5)
        assert inst.stop_requested and State.FAILED not in watch.states
    finally:
        finish(qapp, inst)


def test_a_server_that_exits_with_an_error_is_a_crash(qapp, server, catalog):
    inst, watch = start(qapp, make_profile(server, "crash"), catalog)
    try:
        assert wait_until(qapp, lambda: inst.state == State.FAILED), watch.text
        assert inst.exit_code == 1 and is_crash(inst.exit_code) and not inst.stop_requested
        assert "crashing on purpose" in watch.text and "exit code 1" in watch.text
        assert "restarted itself" not in watch.text
    finally:
        finish(qapp, inst)


def test_a_crash_that_leaves_a_child_behind_is_still_a_crash(qapp, server, catalog):
    inst, watch = start(qapp, make_profile(server, "childcrash"), catalog)
    try:
        assert wait_until(qapp, lambda: inst.state == State.FAILED), watch.text
        child = watch.pid("child")
        assert child and inst.exit_code == 1 and is_crash(inst.exit_code)
        assert "restarted itself" not in watch.text
        assert wait_until(qapp, lambda: not alive(child), 5)   # ended with the job
    finally:
        finish(qapp, inst)


def all_pids(watch: Watch, name: str) -> list[int]:
    return [int(n) for n in re.findall(rf"{name} pid=(\d+)", watch.text)]


def test_comfyui_restarting_itself_keeps_the_run_and_stops_cleanly(qapp, server, catalog):
    inst, watch = start(qapp, make_profile(server, "execv"), catalog)
    try:
        assert wait_until(qapp, lambda: inst.state == State.RUNNING), watch.text
        first = watch.pid("fake")
        assert wait_until(qapp, lambda: len(all_pids(watch, "fake")) == 2
                          and watch.text.count("To see the GUI go to:") == 2), watch.text
        second = all_pids(watch, "fake")[1]
        assert second != first and alive(second)
        assert wait_until(qapp, lambda: "ComfyUI restarted itself (new process " in watch.text), watch.text
        followed = int(re.search(r"restarted itself \(new process (\d+)\); still running\.", watch.text).group(1))
        # The followed process is the new server itself, or, when the tests run from a venv (as on CI), the venv's
        # python.exe that started it (the fake prints the real interpreter's number).
        assert followed == second or winjob.parent_ids().get(second) == followed, watch.text
        assert wait_until(qapp, lambda: not alive(first), 5)
        # The same run: still Running, the output still read (through the pipe the new process inherited),
        # and the second ready line is not a second start.
        assert inst.state == State.RUNNING and inst.pid == followed and watch.ready == 1
        assert State.FAILED not in watch.states and State.STOPPED not in watch.states
        time.sleep(1.5)
        qapp.processEvents()
        assert inst.state == State.RUNNING
        inst.stop()
        assert wait_until(qapp, lambda: inst.state == State.STOPPED), watch.text
        assert "clean exit after Ctrl+C" in watch.text and inst.exit_code == 0
        assert "Stopped." in watch.text and "Still running" not in watch.text
        assert wait_until(qapp, lambda: not alive(second), 5)
    finally:
        finish(qapp, inst)


def test_force_stop_after_a_restart_ends_the_new_process(qapp, server, catalog):
    inst, watch = start(qapp, make_profile(server, "execv"), catalog)
    try:
        assert wait_until(qapp, lambda: "restarted itself" in watch.text
                          and len(all_pids(watch, "fake")) == 2), watch.text
        second = all_pids(watch, "fake")[1]
        inst.force_stop()
        assert wait_until(qapp, lambda: inst.state == State.STOPPED), watch.text
        assert wait_until(qapp, lambda: not alive(second), 5)
    finally:
        finish(qapp, inst)


def test_a_crash_after_a_restart_reports_the_new_process_exit_code(qapp, server, catalog):
    inst, watch = start(qapp, make_profile(server, "execvcrash"), catalog)
    try:
        assert wait_until(qapp, lambda: inst.state == State.FAILED), watch.text
        assert "restarted itself" in watch.text and "crashing after the restart" in watch.text
        assert inst.exit_code == 3 and is_crash(inst.exit_code) and not inst.stop_requested
        assert "exit code 3" in watch.text
        assert all(wait_until(qapp, lambda pid=pid: not alive(pid), 5) for pid in all_pids(watch, "fake"))
    finally:
        finish(qapp, inst)


def test_a_server_that_cannot_be_put_in_a_job_is_not_started(qapp, server, catalog, monkeypatch):
    class NoJob(wininstance.ServerJob):
        def assign_handle(self, process_handle):
            return False

    made = []

    class Spy(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(wininstance, "ServerJob", NoJob)
    monkeypatch.setattr(wininstance.subprocess, "Popen", Spy)
    inst, watch = start(qapp, make_profile(server), catalog)
    try:
        assert wait_until(qapp, lambda: inst.state == State.FAILED), watch.text
        assert inst.exit_code == wininstance.EXIT_NOT_STARTED and not is_crash(inst.exit_code)
        assert f"[launcher] {wininstance.NOT_TIED_TEXT}" in watch.text
        assert "fake pid=" not in watch.text   # never resumed
        ours = [p for p in made if "main.py" in p.args]   # Popen is replaced for every thread meanwhile
        assert len(ours) == 1
        popen = ours[0]
        assert popen.returncode is not None and popen.stdout.closed and not alive(popen.pid)
    finally:
        finish(qapp, inst)


def test_a_failed_ctrl_c_waits_for_the_stop_timeout(qapp, server, catalog, monkeypatch):
    monkeypatch.setattr(wininstance.ctrlc, "helper_command",
                        lambda pid: [sys.executable, "-c", "import sys; sys.exit(10)"])
    inst, watch = start(qapp, make_profile(server), catalog, stop_timeout=2)
    try:
        assert wait_until(qapp, lambda: inst.state == State.RUNNING), watch.text
        fake = watch.pid("fake")
        began = time.monotonic()
        inst.stop()
        assert wait_until(qapp, lambda: "Ctrl+C could not be sent (code 10)" in watch.text), watch.text
        assert inst.state == State.STOPPING and alive(fake)   # not ended at once
        assert wait_until(qapp, lambda: inst.state == State.STOPPED), watch.text
        assert time.monotonic() - began >= 1.8
        assert "Still running; ending it" in watch.text and State.FAILED not in watch.states
        assert wait_until(qapp, lambda: not alive(fake), 5)
    finally:
        finish(qapp, inst)


def test_gpus_is_loaded_with_wininstance_not_on_a_worker():
    assert "rulz_comfy_launcher.gpus" in sys.modules


def test_a_failed_start_check_is_not_a_crash(qapp, tmp_path, catalog):
    folder = tmp_path / "Empty"
    folder.mkdir()
    inst, watch = start(qapp, make_profile(folder), catalog)
    try:
        assert wait_until(qapp, lambda: inst.state == State.FAILED), watch.text
        assert inst.exit_code == EXIT_NO_MAIN and not is_crash(inst.exit_code)
        assert f"[launcher] ERROR: there is no main.py in {folder}" in watch.text
    finally:
        finish(qapp, inst)


def test_stop_while_the_checks_run_starts_nothing(qapp, server, catalog, monkeypatch):
    gate = threading.Event()
    real = wininstance.winlaunch.plan_start

    def slow_plan(*args, **kwargs):
        gate.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(wininstance.winlaunch, "plan_start", slow_plan)
    inst, watch = start(qapp, make_profile(server), catalog)
    try:
        inst.stop()
        assert inst.state == State.STOPPING
        gate.set()
        assert wait_until(qapp, lambda: inst.state == State.STOPPED), watch.text
        assert "fake pid=" not in watch.text and State.FAILED not in watch.states
    finally:
        finish(qapp, inst)


def test_a_late_event_of_an_earlier_run_is_ignored(qapp, server, catalog):
    inst, watch = start(qapp, make_profile(server, "crash"), catalog)
    try:
        assert wait_until(qapp, lambda: inst.state == State.FAILED), watch.text
        inst._exited.emit(1, 0)           # run 1 is over: nothing changes
        inst._data.emit(1, b"To see the GUI go to: old\n")
        qapp.processEvents()
        assert inst.state == State.FAILED and inst.exit_code == 1
    finally:
        finish(qapp, inst)


@pytest.fixture(scope="module")
def venv_python(tmp_path_factory):
    """A real venv: its python.exe is a launcher that starts the real interpreter as its child."""
    folder = tmp_path_factory.mktemp("venvserver") / "ComfyUI"
    folder.mkdir()
    (folder / "main.py").write_text(FAKE_MAIN, encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(folder / "venv")],
                          capture_output=True, timeout=180)
    python = folder / "venv" / "Scripts" / "python.exe"
    if done.returncode != 0 or not python.is_file():
        pytest.skip(f"a venv could not be made here: {done.stderr[-300:]!r}")
    return folder


def test_venv_python_is_found_and_stops_cleanly(qapp, venv_python, catalog):
    inst, watch = start(qapp, make_profile(venv_python, python=""), catalog)
    try:
        assert wait_until(qapp, lambda: inst.state == State.RUNNING, 30), watch.text
        assert str(venv_python / "venv" / "Scripts" / "python.exe") in watch.text
        inst.stop()
        assert wait_until(qapp, lambda: inst.state == State.STOPPED), watch.text
        assert "clean exit after Ctrl+C" in watch.text and inst.exit_code == 0
    finally:
        finish(qapp, inst)


def test_venv_restart_through_execv_keeps_the_run_and_stops_cleanly(qapp, venv_python, catalog):
    """With a venv the Popen's process is the shim; execv in the real interpreter starts a new shim, which
    starts a new interpreter. The run follows the new shim."""
    profile = make_profile(venv_python, "execv", python="")
    inst, watch = start(qapp, profile, catalog)
    try:
        assert wait_until(qapp, lambda: "restarted itself" in watch.text
                          and len(all_pids(watch, "fake")) == 2, 30), watch.text
        new_shim = int(re.search(r"\(new process (\d+)\)", watch.text).group(1))
        real = all_pids(watch, "fake")
        assert inst.state == State.RUNNING and inst.pid == new_shim and watch.ready == 1
        assert wait_until(qapp, lambda: not alive(real[0]), 5) and alive(real[1]) and alive(new_shim)
        inst.stop()
        assert wait_until(qapp, lambda: inst.state == State.STOPPED), watch.text
        assert "clean exit after Ctrl+C" in watch.text and inst.exit_code == 0
        assert "Still running" not in watch.text
        assert wait_until(qapp, lambda: not alive(real[1]) and not alive(new_shim), 5)
    finally:
        finish(qapp, inst)


def test_force_stop_also_ends_the_real_interpreter_behind_a_venv_shim(qapp, venv_python, catalog):
    inst, watch = start(qapp, make_profile(venv_python, python=""), catalog)
    try:
        assert wait_until(qapp, lambda: inst.state == State.RUNNING, 30), watch.text
        shim, real = inst.pid, watch.pid("fake")
        assert shim and real and shim != real and alive(real)   # the venv launcher started a child
        inst.force_stop()
        assert wait_until(qapp, lambda: inst.state == State.STOPPED), watch.text
        assert wait_until(qapp, lambda: not alive(real) and not alive(shim), 5)
    finally:
        finish(qapp, inst)


def test_manager_makes_a_windows_instance_and_ignores_keep_running(qapp, server, catalog):
    manager = InstanceManager()
    profile = make_profile(server)
    profile.keep_running = True
    try:
        assert manager.start(profile, catalog)
        inst = manager.instance(profile.id)
        assert isinstance(inst, WindowsInstance) and not getattr(inst, "detached", False)
        assert manager.detached_ids() == []
        assert wait_until(qapp, lambda: manager.state(profile.id) == State.RUNNING), ""
        manager.stop(profile.id)
        assert wait_until(qapp, lambda: manager.state(profile.id) == State.STOPPED)
        # The WSL kinds are still made for WSL (nothing is started here).
        from rulz_comfy_launcher.detached import DetachedInstance
        from rulz_comfy_launcher.instance import Instance
        made = manager._make_instance("other", False)
        assert type(made) is Instance
        made.deleteLater()
        made = manager._make_instance("other2", True)
        assert isinstance(made, DetachedInstance)
        made.deleteLater()
    finally:
        manager.force_stop_all()
        wait_until(qapp, lambda: not manager.any_active(), 10)
        manager.deleteLater()
        QCoreApplication.processEvents()


def test_main_member_is_the_newest_process_not_started_by_another_live_one():
    from types import SimpleNamespace as P
    from rulz_comfy_launcher.winjob import main_member
    orphan = P(pid=10, created=100)       # left behind earlier; its starter has ended
    shim = P(pid=20, created=200)         # the restart's new venv shim (its starter ended)
    real = P(pid=30, created=210)         # the interpreter the shim started: newer, but not a root
    parents = {10: 1, 20: 5, 30: 20}
    assert main_member([orphan, shim, real], parents) is shim
    # A live "parent" made after the process got a reused number: not its starter.
    reused = P(pid=5, created=300)
    assert main_member([shim, real, reused], parents) is reused
    # Creation times unknown and each "started" the other: no root, so the newest of all.
    a, b = P(pid=20, created=0), P(pid=30, created=1)
    assert main_member([a, b], {20: 30, 30: 20}) is b
    assert main_member([], parents) is None
