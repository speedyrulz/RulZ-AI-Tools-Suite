"""What sitecustomize.py changes for a rented machine (`vast` in RTJ_TEST, see vast_world.py): the command keeps its real
Market, SendManager and Fleet, but every request, ssh command, copy and look at the clock goes to the pretend world on
127.0.0.1. It also ends the command by force, writes STOP or waits for its stdin at a named point."""
from __future__ import annotations

import base64
import http.client
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace


def install(cfg: dict, die) -> None:
    here = Path(__file__).resolve().parents[1]
    for folder in (here, here.parent / "scripts" / "vast"):
        sys.path.insert(0, str(folder))
    import test_vast_send as ts

    from rulztrainer import jobs_rent as jr
    from rulztrainer import rulz_job as rj

    vast, state, local = cfg["vast"], {"t": 0.0, "phase": "", "waits": 0, "kills": 0}, threading.local()
    at, stop_at, hold_at = cfg.get("kill_at"), cfg.get("stop_at"), cfg.get("hold_at")

    def ask(what: str, **q) -> dict:
        c = getattr(local, "c", None)
        for again in (False, True):
            if c is None:
                c = local.c = http.client.HTTPConnection("127.0.0.1", vast["port"], timeout=30)
            try:
                c.request("POST", f"/{what}", json.dumps(q), {"Content-Type": "application/json"})
                got = json.loads(c.getresponse().read())
                break
            except (OSError, http.client.HTTPException):
                c = local.c = None
                if again:
                    raise
        state.update(t=max(got["t"], state["t"]), phase=got["phase"])
        if got.get("broken"):
            print("PRETEND WORLD BROKE: " + got["broken"], file=sys.stderr, flush=True)
            raise AssertionError(got["broken"])
        return got

    def now() -> float:
        state["t"] += 0.0005
        return state["t"]

    def point(name: str, job=None) -> None:
        if at == name:
            die()
        if job is None or name not in (stop_at, hold_at):
            return
        if name == stop_at and not (job.out / "STOP").exists():
            (job.out / "STOP").touch()
        until = time.monotonic() + 10  # until the command's own thread has seen it
        while not (job.stopping or job.let_go) and time.monotonic() < until:
            time.sleep(0.02)

    def pause(job, seconds: float) -> None:
        state["waits"] += 1
        phase = ask("tick", seconds=seconds)["phase"]
        if cfg.get("kill_after") == state["waits"]:
            die()
        if cfg.get("stop_after_waits") == state["waits"]:
            state["stop"] = True
            (job.out / "STOP").touch()
            until = time.monotonic() + 10
            while not job.stopping and time.monotonic() < until:
                time.sleep(0.02)
        if phase:
            point(phase, job)
        job.wait(0.0)

    def opener(method, url, headers, data, timeout):
        sends = method == "PUT" and "/asks/" in url
        if sends:
            point("before-rent")
        if method == "DELETE":
            point("before-delete")
        got = ask("web", method=method, url=url, headers=headers, data=data.decode() if data else None)
        if sends:
            point("after-rent")
        if method == "DELETE":
            point("after-delete")
        return got["code"], got["text"]

    class Remote:
        folder = "/workspace/RulzTrainer"

        def __init__(self, iid):
            self.iid, self.conn = iid, {"id": iid, "host": "h", "port": 1}

        def _done(self, got):
            return SimpleNamespace(returncode=got["code"], stdout=base64.b64decode(got["out"]), stderr=base64.b64decode(got["err"]))

        def run(self, shell, data=None, in_folder=True, retry=True, timeout=None):
            return self._done(ask("run", iid=self.iid, shell=shell))

        def agent(self, *args, config=None, retry=True, timeout="auto"):
            if args[0] == "test-start":
                point("before-test")
            if "--kill" in args:
                point("before-kill")
            got = self._done(ask("agent", iid=self.iid, args=args, config=config and base64.b64encode(config).decode()))
            if args[0] == "test-start":
                point("after-test")
            if "--kill" in args:
                state["kills"] += 1
                point("after-kill")
                point(f"after-kill-{state['kills']}")
            return got

        def agent_json(self, *args):
            done = self.agent(*args)
            if done.returncode != 0:
                raise SystemExit(done.stderr.decode() or "failed")
            return json.loads(done.stdout)

    def hang(got, iid):
        """`hang`: a connection that lives and sends nothing. Over only when the command ends its ssh program. `slow`: one that
        is through after so many seconds; `takes`: the same in the world's time. A machine that stops meanwhile ends it."""
        if got.get("takes"):
            cut, until = getattr(getattr(jr, "here", None), "cut", None) or threading.Event(), state["t"] + got["takes"]
            while state["t"] < until and not cut.is_set():
                time.sleep(0.01)
            if cut.is_set() or ask("alive", iid=iid)["down"]:
                raise SystemExit("ssh: the connection was closed")
        if got.get("hang") or got.get("slow"):
            cut = getattr(getattr(jr, "here", None), "cut", None) or threading.Event()
            cut.wait(got.get("slow") or 300)
            if got.get("slow") and not cut.is_set():
                return
            print("the copy was ended" if cut.is_set() else "nobody ended the copy", file=sys.stderr, flush=True)
            raise SystemExit("tar on the instance ended with 1")

    def fetch(target, base, files, dest, *, progress=None):
        got = ask("fetch", iid=target.iid, base=base, files=list(files))
        hang(got, target.iid)
        if got.get("down"):
            raise SystemExit("ssh: connect refused")
        for n, (name, data) in enumerate(got["files"].items()):
            path = Path(dest) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(base64.b64decode(data))
            if name.endswith((".safetensors", ".png")):
                point("fetch")
        return [f for f in files if f not in got["files"]]

    def send(target, items, folder, hidden=True, *, staged=False, marks=None, progress=None):
        sent = {}
        for path, name in items:
            files = [p for p in Path(path).rglob("*") if p.is_file()] if Path(path).is_dir() else [Path(path)]
            for p in files:
                sent[name if p == Path(path) else f"{name}/{p.relative_to(path).as_posix()}"] = p.stat().st_size
        got = ask("send", iid=target.iid, target=folder, files=sent, names=[n for _, n in items], marks=marks)
        hang(got, target.iid)
        if got.get("down"):
            raise SystemExit("ssh: connect refused")
        point("send")

    def no_vast(*a, **kw):
        raise AssertionError("a test tried to run the vastai program")

    def market(v):
        if cfg.get("no_key_saved"):
            def locked(self, key, used):
                raise PermissionError("the file of the start keys is locked")
            v.market.Market._keep_key = locked
        v.market.api_key = lambda *a, **kw: None  # (never this PC's own key)
        api = v.market.Api(opener=opener, key=cfg.get("vast_key", vast["key"]) or None, sleep=lambda s: None)
        return v.market.Market(home=Path(vast["home"]), api=api, now=now, sleep=lambda s: None, which=lambda n: "ssh",
                               ssh_dir=Path(vast["ssh"]))

    def build(v):
        home = Path(vast["home"])
        assert Path(v.remote.STATE) == home, "the state folder is not the test's"
        fleet = v.fleet.Fleet(home=home / "fleet", connect=lambda inst: Remote(int(inst["id"])), list_instances=lambda: [],
                              fetch=fetch, send=send, vast=no_vast, now=now)
        if sys.argv[1] == "run":  # (`check` writes nothing there)
            with fleet.edit() as st:
                st["settings"]["auto_discover"] = False
        step = fleet.step
        if not cfg.get("lanes"):  # (`lanes`: the Fleet's own downloads go on beside the command, as they do)
            fleet.step = lambda *a: (step(*a), fleet.drain())[0]
        manager = v.send.SendManager(home=home, fleet=fleet, market=jr.market(v), files=ts.FakeFiles(), now=now,
                                     sleep=lambda s: None, executor=lambda iid, mark, func: func())
        end = manager.end_rental

        def end_rental(key, then, *a, **kw):
            got = end(key, then, *a, **kw)
            point(f"asked-{then}")
            return got
        manager.end_rental = end_rental
        return manager

    if cfg.get("break_delete"):  # an error of the command where it follows a delete
        finishing = jr.Rentals.finishing

        def broken(self, key, then, *a, **kw):
            if then == "delete":
                raise ValueError("a bug")
            return finishing(self, key, then, *a, **kw)
        jr.Rentals.finishing = broken
    jr.market, jr.build, jr.pause, jr.now, jr.clock = market, build, pause, now, now
    jr.BEAT = cfg.get("beat", 1.0)
    ask("tick", seconds=0)

    rental, ended = rj.Job.rental, rj.Long.ended

    def told(self, key, **changes):
        point(f"writing-{changes.get('state')}", self)
        got = rental(self, key, **changes)
        point("held" if changes.get("held") else f"rental-{got['state']}", self)
        return got

    def over(self):
        ended(self)
        point("ended")

    rj.Job.rental, rj.Long.ended = told, over


def guard() -> None:
    """In every test of the command: nothing but this PC can be reached, and no ssh, scp or vastai is started."""
    import socket
    import subprocess

    connect, connect_ex, popen = socket.socket.connect, socket.socket.connect_ex, subprocess.Popen.__init__

    def local(address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            print(f"BLOCKED CONNECTION {address}", file=sys.stderr, flush=True)
            raise AssertionError(f"a test tried to reach {address}")

    def starting(self, args, *a, **kw):
        first = args if isinstance(args, str) else str(args[0])
        if os.path.basename(first.split()[0].strip('"')).lower().split(".")[0] in ("ssh", "scp", "sftp", "rsync", "vastai", "curl"):
            print(f"BLOCKED PROGRAM {first}", file=sys.stderr, flush=True)
            raise AssertionError(f"a test tried to start {first}")
        popen(self, args, *a, **kw)
    socket.socket.connect = lambda self, address: (local(address), connect(self, address))[1]
    socket.socket.connect_ex = lambda self, address: (local(address), connect_ex(self, address))[1]
    subprocess.Popen.__init__ = starting
