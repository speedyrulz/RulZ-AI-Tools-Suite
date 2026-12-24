"""2.9.0: the whole restart with real processes, as far as Linux can show it: the real launch, signal and log
scripts, a real Ctrl+C, and the order in which the last output and the end of the process reach the launcher.
``wsl.exe`` is a small stand-in that runs the same command here; ComfyUI is a local fake on 127.0.0.1."""
from __future__ import annotations

import json
import os
import shutil
import socket
import sys
import urllib.request
from pathlib import Path

import pytest

from rulz_comfy_launcher import detached, wsl
from rulz_comfy_launcher import instance as instance_mod
from rulz_comfy_launcher.instance import Instance, State

from test_drive_check_window import check, log_text  # noqa: F401 - fixtures
from test_queue_rescue_window import RESCUE, Rounds
from test_render_guard import cpu, qapp, rig  # noqa: F401 - fixtures
from test_rescue import FakeComfy

pytestmark = pytest.mark.skipif(os.name == "nt" or not shutil.which("setsid"), reason="needs Linux processes")

REAL_DETACHED = detached.DetachedInstance

WSL = """#!/bin/bash
while [ $# -gt 0 ] && [ "$1" != "--exec" ]; do shift; done
shift
export WSL_DISTRO_NAME=Fake
exec setsid "$@"
"""

MAIN = """import signal, sys, time
signal.signal(signal.SIGINT, signal.default_int_handler)      # a test run in the background hands down "ignore"
sys.path[:0] = {paths!r}
from test_rescue import FakeComfy
from test_rescue_http import Web
import test_rescue_http

port = int(sys.argv[sys.argv.index("--port") + 1])
comfy = FakeComfy()
comfy.say = lambda line: print(line, flush=True)
server = test_rescue_http.ThreadingHTTPServer
bind = server.__init__
server.__init__ = lambda self, _address, handler: bind(self, ("127.0.0.1", port), handler)
Web(comfy)
print("To see the GUI go to: http://127.0.0.1:%d" % port, flush=True)
try:
    while True:
        time.sleep(0.02)
        if not comfy.running and comfy.queue:
            comfy.start()      # it renders for ever
except KeyboardInterrupt:
    for n in range(300):
        print("cleaning up", n)
    print("\\nStopped server")
"""


@pytest.fixture
def real(check, qapp, tmp_path, monkeypatch):   # noqa: F811
    home = tmp_path / "home"
    folder = tmp_path / "ComfyUI"
    home.mkdir()
    folder.mkdir()
    monkeypatch.setenv("HOME", str(home))
    here = Path(__file__).resolve().parent
    (folder / "main.py").write_text(MAIN.format(paths=[str(here), str(here.parent)]))
    stand_in = tmp_path / "wsl.exe"
    stand_in.write_text(WSL)
    stand_in.chmod(0o755)
    made = []

    def build(kept):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        profile = cpu("A", port, comfy_dir=str(folder), python=sys.executable, keep_running=kept)
        r, _drives, shown = check([profile])
        monkeypatch.setattr(wsl, "WSL_EXE", str(stand_in))
        monkeypatch.setattr(instance_mod, "Instance", Instance)
        monkeypatch.setattr(detached, "DetachedInstance", REAL_DETACHED)
        spawn = detached.spawn
        monkeypatch.setattr(detached, "spawn", lambda args, _flags: spawn(args, 0))
        rounds = Rounds(r, qapp)
        made.append((rounds, profile))
        assert r.manager.start(profile, r.w.catalog_for(profile))
        try:
            rounds.pump(lambda: r.manager.state(profile.id) == State.RUNNING, 30)
        except AssertionError:
            pytest.fail(log_text(r, profile))
        return rounds, profile, shown
    yield build
    for rounds, profile in made:
        rounds.rescue.interrupt(None)
        rounds.r.manager.stop(profile.id)
        rounds.pump(lambda: not rounds.r.manager.is_busy(profile.id), 30)


def add_jobs(profile, count):
    """From a browser."""
    bodies = []
    comfy = FakeComfy()
    comfy.post_prompt = lambda body: bodies.append(body) or (200, {"prompt_id": body["prompt_id"]})
    for n in range(count):
        try:
            comfy.add(f"j{n}")
        except Exception:   # noqa: BLE001 - only the body it would send is wanted
            pass
    assert len(bodies) == count
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for body in bodies:
        opener.open(urllib.request.Request(f"http://127.0.0.1:{profile.port}/prompt", json.dumps(body).encode(),
                                           {"Content-Type": "application/json"}), timeout=5).read()


def queue_of(profile):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data = json.loads(opener.open(f"http://127.0.0.1:{profile.port}/queue", timeout=5).read())
    return [i[2]["9"]["inputs"]["name"] for i in data["queue_running"] + sorted(data["queue_pending"])]


@pytest.mark.parametrize("kept", [False, True])
def test_a_real_restart(real, kept):
    rounds, profile, shown = real(kept)
    add_jobs(profile, 4)
    rounds.pump(lambda: queue_of(profile)[:1] == ["j0"])
    before = rounds.rescue.run_id(profile.id)
    heard = []
    ended = rounds.rescue._old_server_ended
    rounds.rescue._old_server_ended = lambda work, inst: (heard.append((work.stopped_line, inst.ended_gently)),
                                                          ended(work, inst))

    def look():
        offer = rounds.r.boxes.offer
        offer.begin()
        rounds.pump(lambda: offer.look is not None)
        assert offer.can_save_running, offer.text()
        offer.with_running = True
        return RESCUE
    rounds.r.read(profile, True)
    rounds.r.boxes.answers = [look]
    rounds.w._restart_profile(profile)
    rounds.pump(lambda: not rounds.rescue.ids(), 40)
    log = log_text(rounds.r, profile)
    # All of the old server's output came before its end was reported, so the running job could be sent too.
    assert heard == [(True, True)], log
    assert queue_of(profile) == ["j0", "j1", "j2", "j3"] and rounds.rescue.store.books == [], log
    assert rounds.r.manager.run_number(profile.id) == 2 and rounds.rescue.run_id(profile.id) != before
    assert shown == [] and "5 jobs" not in log and "4 jobs queued again." in log
