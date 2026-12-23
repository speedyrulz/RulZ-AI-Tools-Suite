"""Processes in the rental tests: starting the stand-in for the app, and watching every process that comes from it.

Needs psutil (ComfyUI's venv has it). Only processes that a test started, or that come from one, are ever ended."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WIN_DIR = ROOT / "engine" / "win"
WINHOST = WIN_DIR / "winhost.py"
FAKE_APP = HERE / "fake_app.py"
PYTHON = sys.executable                                           # a venv's python.exe, as in the app
BASE_PYTHON = getattr(sys, "_base_executable", None) or sys.executable
NO_WINDOW = 0x08000000


def wait_for(what, seconds, message="the expected state", poll=0.02):
    """The first true value of ``what()``; an AssertionError after ``seconds``."""
    end = time.monotonic() + seconds
    while True:
        value = what()
        if value:
            return value
        if time.monotonic() > end:
            raise AssertionError(f"after {seconds} s still waiting for {message() if callable(message) else message}")
        time.sleep(poll)


def read(path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


class Family(threading.Thread):
    """Every process that comes from one process, seen by looking all the time: pid, start time, command line.
    A child keeps its parent's number after the parent is gone, so orphans are found too."""

    def __init__(self, root: psutil.Process):
        super().__init__(daemon=True)
        self.members = {(root.pid, root.create_time()): root}
        self.argv = {}
        self._stop_asked = threading.Event()
        self._lock = threading.Lock()
        self.look()
        self.start()

    def look(self):
        with self._lock:
            parents = {}
            for (pid, created) in self.members:
                parents.setdefault(pid, []).append(created)
            grown = True
            while grown:
                grown = False
                for pid, ppid in psutil._psplatform.ppid_map().items():
                    if ppid not in parents:
                        continue
                    try:
                        process = psutil.Process(pid)
                        created = process.create_time()
                    except psutil.Error:
                        continue
                    key = (pid, created)
                    # Not older than the parent: else the parent's number was another program's before.
                    if key in self.members or not any(created >= at - 0.05 for at in parents[ppid]):
                        continue
                    self.members[key] = process
                    parents.setdefault(pid, []).append(created)
                    grown = True
            for key, process in self.members.items():
                if key not in self.argv or not self.argv[key]:
                    try:
                        self.argv[key] = process.cmdline()
                    except psutil.Error:
                        self.argv.setdefault(key, [])

    def add(self, *pids):
        with self._lock:
            for pid in pids:
                try:
                    process = psutil.Process(pid) if pid else None
                    if process and time.time() - process.create_time() < 600:
                        self.members[(pid, process.create_time())] = process
                except psutil.Error:
                    pass
        self.look()

    def run(self):
        while not self._stop_asked.wait(0.05):
            self.look()

    def end(self):
        self._stop_asked.set()
        self.join(5)

    def alive(self):
        """The members that still run, as (pid, command line); the console hosts Windows adds are left out."""
        with self._lock:
            members = dict(self.members)
        out = []
        for key, process in members.items():
            try:
                if process.is_running() and process.name().lower() != "conhost.exe":
                    out.append((key[0], " ".join(self.argv.get(key) or [])[-160:]))
            except psutil.Error:
                pass
        return out

    def kill_all(self):
        """The end of a test that failed: nothing it started may stay."""
        self.look()
        for process in list(self.members.values()):
            try:
                process.kill()   # psutil checks the start time first: never another program with the same number
            except psutil.Error:
                pass


class App:
    """fake_app.py running ``winhost.py --rental ... -- program``."""

    def __init__(self, program, *, env=None, grace=None, python=PYTHON, options=(), host_options=None, folder=None):
        self.folder = Path(folder or tempfile.mkdtemp(prefix="rulz-rental-app-"))
        host = ["--rental"] + (["--grace-seconds", str(grace)] if grace is not None else [])
        if host_options is not None:
            host = list(host_options)
        command = [BASE_PYTHON, "-I", str(FAKE_APP), "--dir", str(self.folder), *options, "--",
                   python, "-I", str(WINHOST), *host, "--", *map(str, program)]
        with open(self.folder / "fake_app.err", "wb") as errors:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors,
                                            env=env, cwd=str(self.folder), creationflags=NO_WINDOW)
        self.family = Family(psutil.Process(self.process.pid))

    # what the app sees
    @property
    def out(self):
        return read(self.folder / "app.out")

    @property
    def err(self):
        return read(self.folder / "app.err")

    def info(self, seconds=20):
        """winhost's first line."""
        def first():
            line, sep, _ = self.out.partition("\n")
            return json.loads(line) if sep else None
        info = wait_for(first, seconds, lambda: "winhost's first line; stderr: " + self.err + read(self.folder / "fake_app.err"))
        # Known even when they end before the next look, so that what they started is found.
        self.family.add(info.get("winhost_pid"), info.get("target_pid"), info.get("real_pid"))
        return info

    def stops(self):
        return [json.loads(line.split(" ", 1)[1]) for line in self.err.splitlines() if line.startswith("RULZ_HOST_STOP ")]

    def exit_code(self, seconds):
        """winhost's exit code, once it ended and all its output came."""
        wait_for(lambda: read(self.folder / "app.exit"), seconds, lambda: f"winhost's end; stdout: {self.out[-1500:]} stderr: {self.err[-1500:]}")
        return int(read(self.folder / "app.exit"))

    # what the app, the user or an accident does
    def order(self, text):
        self.process.stdin.write(text.encode() + b"\n")
        self.process.stdin.flush()

    def stop(self):
        self.order("stop")

    def close(self):
        self.order("close")

    def kill(self):
        self.process.kill()
        self.process.wait(10)

    def stage_2(self):
        return psutil.Process(self.info()["winhost_pid"])

    def finish(self):
        """After a test: stop looking, end what is left."""
        self.family.kill_all()
        self.family.end()
        self.family.kill_all()
        self.process.stdin.close()
        self.process.wait(10)
