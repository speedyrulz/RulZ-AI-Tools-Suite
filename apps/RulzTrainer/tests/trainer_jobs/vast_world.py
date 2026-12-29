"""A pretend vast.ai for the tests of the Trainer's job command (tests/test_trainer_jobs_vast.py): the account, its machines
and their clock. It lives in the test's process behind a server on 127.0.0.1, so it goes on when a command is killed.

The command itself (sitecustomize.py, `vast` in RTJ_TEST) uses the real Market, SendManager and Fleet; only their ends
are changed (vast_client.py): the web requests, the ssh commands, the copies and the clock all come here. The fakes are
those of the vast tests: the account of test_vast_flow, machines with the real program of the hour limit
(test_vast_cap.CapBox). Time goes by only when a command waits: PACE seconds each time."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import re
import shlex
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

TESTS = Path(__file__).resolve().parents[1]
for folder in (TESTS.parent, TESTS, TESTS.parent / "scripts" / "vast"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import test_vast_boot_send as tb  # noqa: E402
import test_vast_cap as tc  # noqa: E402
import test_vast_flow as tf  # noqa: E402
import test_vast_market as tm  # noqa: E402

PACE = 30.0  # seconds that go by at each wait of a command
START = 1_700_000_000.0  # (job.json takes real times only)
ONE = threading.RLock()  # (agent_here of the fakes changes a module: one request at a time in this process)
PNG = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                    "1f15c4890000000d49444154789c6360f8cf00000301010018dd8db00000000049454e44ae426082")


class Machine(tf.FlowMachine):
    """A rented machine that trains and tests: one step, or one picture, each PACE seconds. `out` is its output folder."""

    def __init__(self, iid, box, world):
        super().__init__(iid, box)
        self.world, self.there, self.stop, self.uploads = world, {}, False, {}
        self.alive_calls = 0
        self.saved_at = {}  # of each state
        self.gets, self.fails, self.stage_at, self.got, self.took = [], None, 0.0, 0.0, 0.0  # see World.each

    # -- training
    def answer(self, args, config):
        if self.down:
            return super().answer(args, config)
        name = args[0]
        if name.startswith("test-"):
            self.calls.append(tuple(args))
            return self.test(args, config)
        if name == "files" and "--tests" in args:
            top = f"_tests/{args[args.index('--tests') + 1]}/"
            return 0, {"base": f"/out/{top}".rstrip("/"), "files": self.listed(top, top)}, b""
        if name == "files" and "tree" not in args:
            kinds = {args[i + 1] for i, a in enumerate(args) if a == "--what"} or {"logs"}
            return 0, {"base": "/out", "files": [
                {**f, "sha256": hashlib.sha256(self.out[f["path"]]).hexdigest()} if kinds == {"states"} else f
                for f in self.listed(f"{args[1]}/") if self.kind(f["path"]) in kinds and self.settled(f["path"])]}, b""
        if name == "files":
            return 0, {"base": "/out", "files": [f for f in self.listed(f"{args[1]}/") if self.kind(f["path"]) != "states"]}, b""
        if name == "stop" and "--kill" in args:
            self.calls.append(tuple(args))
            return self.kill(args[args.index("--job") + 1])
        if name == "stop":
            self.stop = True
        if name == "watchdog" and args[1] == "alive":
            self.alive_calls += 1
        got = super().answer(args, config)
        if name == "start" and got[0] == 0 and "--dry-run" not in args:
            job = args[args.index("--job") + 1]
            cfg = self.configs[job]
            self.stop = False
            first = int(re.search(r"state_(\d+)", str(cfg.get("resume_state") or "") or "")[1]) if cfg.get("resume_state") else 0
            self.jobs[job].update(step=first, total=int(cfg["steps"]), stage="training")
            self.first = first
            if self.gets:
                self.jobs[job].update(stage="loading")
                del self.jobs[job]["avg_loss"]
            self.out[f"{job}/config.yaml"] = yaml.safe_dump(cfg).encode()
            self.out[f"{job}/train.log"] = b"started\n"
        return got

    @staticmethod
    def kind(path):
        name = path.split("/", 1)[1]
        return "states" if name.startswith("state_") else "loras" if name.endswith(".safetensors") else "logs"

    def settled(self, path):
        """The real one leaves out a state that is younger than 10 seconds: it may still be written."""
        return self.kind(path) != "states" or self.world.clock.t - self.saved_at.get(path.rsplit("/", 1)[0], 0) >= 10

    def listed(self, top, cut=""):
        return [{"path": p.removeprefix(cut), "size": len(d), "mtime": 1} for p, d in self.out.items() if p.startswith(top)]

    def save(self, job, step):
        self.out[f"{job}/{job}_{step:06d}.safetensors"] = f"lora {step} of {self.id}".encode()
        for old in [p for p in self.out if p.startswith(f"{job}/state_")]:
            del self.out[old]
        self.saved_at[f"{job}/state_{step:06d}"] = self.world.clock.t
        for name in ("train_state.pt", "lora.safetensors"):
            self.out[f"{job}/state_{step:06d}/{name}"] = f"{name} {step}".encode()

    def snapshot(self):
        snap = super().snapshot()
        if "avg_loss" not in (snap.get("job") or {"avg_loss": 0}):  # (a run that has not trained says no loss)
            del snap["job"]["loss"]
        return snap

    def kill(self, job):
        """The agent's `stop --kill`: the run is gone, without its last save."""
        if self.world.deaf_kills:
            self.world.deaf_kills -= 1
            if self.world.after_deaf is not None:  # (what the run is through with next)
                self.gets, self.world.after_deaf = self.world.after_deaf, None
            return 255, b"", b"connection dropped"
        if self.running != job:
            return 1, b"", b"[refused] it is not the running job"
        if self.world.false_kills:
            self.world.false_kills -= 1
            return 0, {"job": job, "state": "killed"}, b""
        self.world.kills.append(self.id)
        self.over("ended")
        if self.world.mute_kills:
            self.world.mute_kills -= 1
            return 255, b"", b"connection dropped"
        return 0, {"job": job, "state": "killed"}, b""

    def get(self, job):
        """PACE seconds of what the run does before it trains (World.each)."""
        part = self.gets[0]
        self.took, self.stage_at = self.took + PACE, self.stage_at + PACE
        if self.fails and self.took >= self.fails:  # (its last stage stays)
            self.out[f"{self.running}/status.json"] = json.dumps({"error": "the download broke off", "stage": job["stage"]}).encode()
            job["error"] = "the download broke off"
            return self.over("error")
        if len(part) == 2:  # (other work counts its own steps)
            what, over = part[0], self.stage_at >= part[1]
            job.update(stage=what, step=int(self.stage_at / PACE), total=int(part[1] / PACE))
        else:
            name, size, rate = part[:3]
            self.got = min(size, self.got + (rate(self.stage_at) if callable(rate) else rate) * PACE / 1000)
            over, form = self.got >= size, part[3] if len(part) > 3 else "GB"
            job["stage"] = f"Downloading {name}: " + {
                "GB": f"{self.got:.2f} / {size:.2f} GB", "MB": f"{self.got * 1000:.0f} / {size * 1000:.0f} MB",
                "tries": "attempt 2 of 4 (the connection was lost)"}[form]
        if over:
            self.gets, self.stage_at, self.got = self.gets[1:], 0.0, 0.0
            if not self.gets and "avg_loss" not in job:
                job.update(stage="training", step=self.first, total=int(self.configs[self.running]["steps"]), avg_loss=0.3)
            elif not self.gets:
                job["stage"] = "training"
        return None

    def go_on(self):
        """PACE seconds of work."""
        if self.running and self.gets and not self.stop:
            return self.get(self.jobs[self.running])
        if self.running:
            name, job = self.running, self.jobs[self.running]
            every = int(self.configs[name].get("save_every") or 2)
            if self.world.break_run:
                self.out[f"{name}/status.json"] = json.dumps({"error": self.world.break_run, "stage": "training",
                                                              "step": job["step"], "total": job["total"]}).encode()
                job["error"] = self.world.break_run
                return self.over("error")
            if not self.stop and job["step"] < job["total"]:
                if self.world.slow_from is None or job["step"] < self.world.slow_from:
                    job["step"] += 1
                if job["step"] == 3 and self.world.gets_later:  # (a model for something else, once it trains)
                    self.gets, self.world.gets_later = self.world.gets_later, []
                if job["step"] % every == 0:
                    self.save(name, job["step"])
            if self.stop or job["step"] >= job["total"]:
                if self.stop and job["step"] < job["total"]:
                    self.out[f"{name}/train.log"] += f"Stop requested at step {job['step']}\n".encode()
                    self.save(name, job["step"])
                self.out[f"{name}/{name}.safetensors"] = f"lora end of {self.id}".encode()
                self.out[f"{name}/status.json"] = json.dumps({"done": True, "stage": "finished", "step": job["step"],
                                                              "total": job["total"]}).encode()
                self.over("done")
        for tid, t in self.there.items():
            if t["state"] in ("queued", "rendering"):
                self.paint(tid, t)

    def over(self, state):
        self.running_was = self.running
        tb.BootMachine.finish(self, state)
        if state == "done":  # (BootMachine writes every run as finished at its last step)
            self.jobs[self.running_was]["step"] = json.loads(self.out[f"{self.running_was}/status.json"])["step"]
        if self.world.odd_file:
            self.out[f"{self.running_was}/extra.bin"] = b"x" * 7

    # -- a LoRA test
    def test(self, args, config):
        name = args[0]
        if name == "test-status":
            return 0, {"tests": [{"test_id": i, **{k: v for k, v in t.items() if k in ("state", "done", "total", "error")}}
                                 for i, t in self.there.items()]}, b""
        if name == "test-stop":
            self.there[args[1]]["stop"] = True
            return 0, {"test_id": args[1], "stopping": True}, b""
        if self.world.busy_start:
            self.world.busy_start -= 1
            return 1, b"", b"[refused] Another test start is in progress"
        spec = json.loads(config)
        tid = spec["test_id"]
        assert "--keep-done" in args
        if self.running:
            return 1, b"", b"[refused] A training job is running"
        for c in spec["contestants"]:
            for path in (c["lora"], c["config"]):
                assert path.removeprefix("output/") in self.out or path in self.uploads, (path, self.uploads)
        assert all(p in self.uploads for p in spec["scoring"]["face_refs"])
        t = self.there.get(tid)
        if t is None:
            cells = [(c["id"], s, p, seed) for c in spec["contestants"] for s in spec["strengths"]
                     for p in range(len(spec["prompts"])) for seed in spec["seeds"] if s or c["id"] == "c1"]
            t = self.there[tid] = {"spec": spec, "cells": cells, "done": 0, "total": len(cells), "starts": 0}
            self.out[f"_tests/{tid}/spec.json"] = json.dumps(spec).encode()
        if t.get("state") not in ("queued", "rendering", "done"):
            t.update(state="queued", stop=False, starts=t["starts"] + 1, error=None)
        if self.world.lose_start:
            self.world.lose_start -= 1
            return 255, b"", b"connection dropped"
        return 0, {"test_id": tid, "state": t["state"]}, b""

    def paint(self, tid, t):
        t["state"] = "rendering"
        if self.world.break_test:
            t.update(state="failed", error="out of memory")
            return
        if t.get("stop"):
            t["state"] = "stopped"
        elif t["done"] < t["total"] and not self.world.slow_test:
            c, s, p, seed = t["cells"][t["done"]]
            self.out[f"_tests/{tid}/images/{c}/s{s:.2f}_p{p}_seed{seed}.png"] = PNG
            t["done"] += 1
            self.world.painted += 1
        if t["done"] == t["total"]:
            refs = bool(t["spec"]["scoring"]["face_refs"])
            t["state"] = "done"
        if t["state"] != "rendering":
            refs = bool(t["spec"]["scoring"]["face_refs"])
            cells = [{"contestant": c, "strength": s, "prompt": p, "seed": seed, "face": 50 + s if refs else None, "body": None,
                      "combined": 50 + 10 * s if refs else None, "image": f"images/{c}/s{s:.2f}_p{p}_seed{seed}.png"}
                     for c, s, p, seed in t["cells"][:t["done"]]]
            best = max(cells, key=lambda x: x["combined"], default=None) if refs else None
            self.out[f"_tests/{tid}/results.json"] = json.dumps({"complete": t["state"] == "done", "cells": cells,
                                                                 "winner": best}).encode()


class Shell(tf.FlowRemote):
    def run(self, *args, **kwargs):
        found = re.fullmatch(r"cd (\S+) && sha256sum -- (.+)", args[0])
        if not found or self.machine.down:
            return super().run(*args, **kwargs)
        top = found[1].strip("'").removeprefix("output/")
        rows = [(n, self.machine.out.get(f"{top}/{n}")) for n in shlex.split(found[2])]
        text = "".join(f"{hashlib.sha256(d).hexdigest()}  {n}\n" for n, d in rows if d is not None)
        return types.SimpleNamespace(returncode=int(None in [d for _, d in rows]), stdout=text.encode(), stderr=b"")


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass  # (a command that was ended by force hangs up)


class World:
    """The account (`vast`), its machines and the clock. A test sets what goes wrong."""

    def __init__(self, tmp: Path, hours: float = 8):
        self.tmp = Path(tmp)
        self.home, self.ssh = self.tmp / "vast", self.tmp / "ssh"
        for d in (self.home, self.ssh):
            d.mkdir(parents=True)
        (self.ssh / "id_ed25519.pub").write_text(tm.PUBKEY + "\n", encoding="utf-8")
        self.machines_file = self.tmp / "vast-machines.json"
        self.clock = types.SimpleNamespace(t=START)
        self.vast = tf.Account(self.home)
        self.vast.offers = [self.offer(100)]
        self.vast.rent_effect = self.rented
        self.cap = int(hours * 60) + 30
        self.machines: dict[int, Machine] = {}
        self.next_id = 555
        self.refuse_rents = 0  # so many rents are refused: the offer is gone
        self.lose_answer = None  # "rented" or "not": the answer of the next rent does not come
        self.pace = PACE  # seconds that go by at each wait at least
        self.slow_from = None  # a run gets no further than this step
        self.slow_test = False  # a test gets nowhere
        self.no_stop = False  # vast.ai takes a stop and does nothing
        self.no_delete = False  # the same for a delete
        self.hidden = False  # vast.ai's list does not show the machines
        self.offers_at = None  # (time, offers): what vast.ai offers from then on
        self.broken: list[str] = []
        self.break_run = self.break_test = self.odd_file = self.silent = False
        self.lose_start = 0  # so many answers of a test's start do not come
        self.busy_start = 0  # so many starts of a test are refused: another one is in progress
        self.painted = 0
        self.keys: list[str | None] = []  # the start key of every rent that was sent, as the app's own record had it then
        self.before = None  # before(what, q) sees every request first; what it answers is the answer
        # what the machines are like, in the order of their rents: {"gets": what its run does before it trains, one after the
        # other: (file, GB, MB/s or a function of the seconds it takes already[, form]) or (other work, seconds);
        # "fails": seconds after which that fails; "late": "boot" or "setup", which never ends; "price": the contract's}
        self.each: list[dict] = []
        self.gets_later: list[tuple] = []  # the same, for a run that has trained some steps
        self.deaf_kills = 0  # so many kills do not arrive
        self.after_deaf = None  # what a run still gets once such a kill was sent, in the place of its `gets`
        self.mute_kills = 0  # so many kills arrive, and their answer does not
        self.false_kills = 0  # so many kills are answered as done, and the run goes on
        self.kills: list[int] = []  # the machines whose run was killed
        self.took_offers: list[int] = []  # of every rent
        self.quiet = None  # (from, to): no machine answers in this time
        self.no_net = None  # (from, to): this PC has no network: neither vast.ai nor a machine answers
        self.server = Server(("127.0.0.1", 0), self.handler())
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    @property
    def config(self) -> dict:
        """RTJ_TEST's `vast`."""
        return {"port": self.server.server_address[1], "home": str(self.home), "ssh": str(self.ssh), "key": tm.KEY}

    @staticmethod
    def offer(i, **kw):
        return tm.offer_row(i, **{"gpu_name": "RTX 5090", "inet_down_cost": 0.002, "inet_up_cost": 0.002, **kw})

    def offer_more(self, n):
        """n offers of machines of n hosts, the first one the cheapest."""
        self.vast.offers = [self.offer(100 + i, machine_id=5 + 10 * i, host_id=6 + 10 * i, dph_total=round(0.5 + i / 100, 2))
                            for i in range(n)]

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    # -- what happened
    @property
    def puts(self) -> int:
        """Rents that were sent."""
        return len(self.vast.of("PUT", "asks"))

    @property
    def rents(self) -> int:
        return len(self.machines)

    def deletes(self) -> int:
        return len(self.vast.of("DELETE", "instances"))

    def running(self) -> list[int]:
        """The machines that cost their full price."""
        return [i for i, r in self.vast.instances.items() if r["actual_status"] == "running"]

    def checks(self):
        """What holds after every scenario: each rent that was sent had a start key, and no key was sent twice. (The label
        proves nothing: every rent gets a new one.)"""
        assert not self.broken, self.broken
        assert len(self.keys) == self.puts, (self.keys, self.puts)
        assert None not in self.keys and len(set(self.keys)) == len(self.keys), self.keys

    def key_of(self, label) -> str | None:
        """The start key the app wrote down for this label before it sent the rent."""
        data = json.loads((self.home / "rentals.json").read_text(encoding="utf-8"))
        return next(((i.get("limits") or {}).get("key") for i in data["intents"] if i["label"] == label), None)

    def damage_sends(self) -> bytes:
        """sends.json cannot be read, and there is no good copy. Answers what was in it."""
        path = self.home / "sends.json"
        good = path.read_bytes()
        (self.home / "sends.json.bak").unlink(missing_ok=True)
        path.write_text("{", encoding="utf-8")
        return good

    # -- what a test does to it
    def old_holder(self):
        """An older version of the Trainer that runs the sends."""
        import rulz_fleet

        lock = rulz_fleet.try_lock(self.home / "send.lock")
        assert lock is not None
        return lock

    def idle_holder(self):
        """A Trainer of this version that holds the sends and hangs: nothing moves on."""
        import os

        import rulz_fleet
        import rulz_send

        (self.home / "send.rules.json").write_text(json.dumps({"rules": rulz_send.RULES, "pid": os.getpid()}), encoding="utf-8")
        locks = [rulz_fleet.try_lock(self.home / n) for n in ("send.lock", "send.rules.lock")]
        assert None not in locks
        return types.SimpleNamespace(close=lambda: [x.close() for x in locks])

    def forget(self, *names):
        """These records of the app are gone."""
        for name in names:
            for p in self.home.glob(f"{name}.json*"):
                p.unlink()

    def stranger(self, iid):
        """A machine of the user's own."""
        self.vast.instances[iid] = tm.inst_row(iid, label="mine", start_date=self.clock.t)

    def app(self):
        """The Trainer's own SendManager over this account, as its window has it."""
        import rulz_fleet
        import rulz_market
        import rulz_send

        api = rulz_market.Api(opener=lambda *a: self.vast(*a), key=tm.KEY, sleep=lambda s: None)
        return rulz_send.SendManager(home=self.home, fleet=rulz_fleet.Fleet(home=self.home / "fleet", now=lambda: self.clock.t),
                                     market=rulz_market.Market(home=self.home, api=api, now=lambda: self.clock.t),
                                     now=lambda: self.clock.t)

    def press_start(self, iid):
        """The user starts a stopped machine in the Trainer's window."""
        app = self.app()
        assert app.market.start(iid)["started"]
        self.machines[iid].box.start_container()
        self.look()
        app.clear_stop(iid)
        assert self.running() == [iid]

    def own_run(self, iid):
        """The user starts a run of their own there, by hand: it goes on for long."""
        m = self.machines[iid]
        m.run("mine")
        m.jobs["mine"].update(step=1, total=100_000, stage="training")
        m.configs["mine"] = {"steps": 100_000, "save_every": 50_000}

    def own_entry(self, iid):
        """A run of the user's waits for this machine in the Fleet's queue (which is paused)."""
        path = self.home / "fleet" / "state.json"
        st = json.loads(path.read_text(encoding="utf-8"))
        st["queue"]["paused"] = True
        st["queue"]["waiting"].append({"id": "mine-1", "job": "mine", "instance": str(iid), "config": {}, "added": self.clock.t})
        path.write_text(json.dumps(st), encoding="utf-8")

    def own_run_ends(self, iid):
        self.machines[iid].out["mine/train.log"] = b"done\n"
        tb.BootMachine.finish(self.machines[iid], "done")

    # -- vast.ai
    def rented(self, body):
        self.keys.append(self.key_of(body["label"]))
        if self.refuse_rents:
            self.refuse_rents -= 1
            self.vast.rent_answer = (400, json.dumps({"success": False, "error": "no_such_ask", "msg": "no such ask"}))
            return
        if self.lose_answer == "not":
            self.lose_answer, self.vast.rent_answer = None, (500, "")
            return
        like = self.each[len(self.machines)] if len(self.machines) < len(self.each) else {}
        iid, self.next_id = self.next_id, self.next_id + 1
        self.vast.instances[iid] = tm.inst_row(iid, label=body["label"], dph_total=like.get("price", 0.6), onstart=body["onstart"],
                                               start_date=self.clock.t)
        if like.get("late") == "boot":
            self.vast.instances[iid]["actual_status"] = "loading"
        box = tc.CapBox(self.tmp / f"box{iid}", cap=self.cap, minutes=60, clock=self.clock)
        box.vast.__class__ = tf.StopVast
        box.vast.on_put = lambda: self.vast.instances[iid].update(actual_status="exited", intended_status="stopped")
        m = self.machines[iid] = Machine(iid, box, self)
        m.gets, m.fails, m.webui = list(like.get("gets") or []), like.get("fails"), like.get("late") != "setup"
        self.vast.rent_answer = (200, json.dumps({"success": True, "new_contract": iid}))
        if self.lose_answer in ("rented", "hidden"):
            self.hidden = self.lose_answer == "hidden"
            self.lose_answer, self.vast.rent_answer = None, (500, "")

    def look(self):
        silent = self.silent or any(x and x[0] <= self.clock.t < x[1] for x in (self.quiet, self.no_net))
        for iid, m in self.machines.items():
            m.down = iid not in self.running() or silent

    def tick(self, seconds: float):
        left = max(float(seconds), self.pace)
        while left > 0:
            step = min(left, PACE)
            left -= step
            self.clock.t += step
            if self.offers_at and self.clock.t >= self.offers_at[0]:
                self.vast.offers = self.offers_at[1]
            for iid in self.running():
                if iid not in self.machines:
                    continue
                m = self.machines[iid]
                m.box.timer.tick()
                m.go_on()
        self.look()

    def phase(self) -> str:
        """What goes on, for the points at which a test ends a command."""
        for m in self.machines.values():
            if m.running and m.gets:
                return "getting"
            if m.running and m.jobs[m.running]["step"] >= 3:
                return "train"
            if any(t["state"] == "rendering" and t["done"] >= 1 for t in m.there.values()):
                return "test"
        return ""

    # -- the server
    def do(self, what: str, q: dict) -> dict:
        got = self.before(what, q) if self.before else None
        if got is not None:
            return got
        if what == "tick":
            self.tick(q["seconds"])
        elif what == "web":
            if q["headers"].get("Authorization") != f"Bearer {tm.KEY}":
                return {"code": 401, "text": json.dumps({"success": False, "error": "auth_error", "msg": "no"})}
            if self.no_net and self.no_net[0] <= self.clock.t < self.no_net[1]:
                return {"code": 503, "text": "no network"}
            if self.no_stop and q["method"] == "PUT" and "/instances/" in q["url"]:
                return {"code": 200, "text": json.dumps({"success": True})}
            if self.no_delete and q["method"] == "DELETE":
                return {"code": 200, "text": json.dumps({"success": True})}
            asks = re.search(r"/asks/(\d+)", q["url"])
            if asks and q["method"] == "PUT":
                self.took_offers.append(int(asks[1]))
            shown = self.vast.instances
            if self.hidden and q["method"] == "GET":
                self.vast.instances = {}
            try:
                code, text = self.vast(q["method"], q["url"], q["headers"], q["data"] and q["data"].encode(), 20)
            finally:
                if self.hidden and q["method"] == "GET":
                    self.vast.instances = shown
            self.look()
            return {"code": code, "text": text}
        elif what == "alive":
            return {"down": self.machines[int(q["iid"])].down}
        elif what in ("agent", "run", "fetch", "send"):
            m = self.machines.get(int(q["iid"]))
            if m is None:  # (a machine of the user's own, which does not answer)
                return {"down": True, "code": 255, "out": "", "err": ""}
            shell = Shell(m)
            if what == "send":
                if m.down:
                    return {"down": True}
                for name, data in q["files"].items():
                    m.uploads[f"{q['target']}/{name}"] = data
                if q["target"] == "datasets":
                    m.datasets += [n for n in q["names"] if n not in m.datasets]
                    m.marks.update(q["marks"] or {})
                return {}
            if what == "fetch":
                if m.down:
                    return {"down": True}
                top = q["base"].removeprefix("/out").strip("/")
                if self.odd_file == "never" and any(n.endswith("extra.bin") for n in q["files"]):
                    q["files"] = [n for n in q["files"] if not n.endswith("extra.bin")]
                return {"slow": q.get("slow"), "takes": q.get("takes"),
                        "files": {n: base64.b64encode(m.out[f"{top}/{n}".strip("/")]).decode() for n in q["files"]
                                  if f"{top}/{n}".strip("/") in m.out}}
            done = shell.run(q["shell"], in_folder=False) if what == "run" else \
                shell.agent(*q["args"], config=q["config"] and base64.b64decode(q["config"]))
            return {"code": done.returncode, "out": base64.b64encode(done.stdout or b"").decode(),
                    "err": base64.b64encode(done.stderr or b"").decode()}
        return {}

    def handler(self):
        world = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with ONE:
                    try:
                        got = world.do(self.path.strip("/"), q)
                    except Exception as e:  # noqa: BLE001
                        import traceback
                        got = {"broken": f"{type(e).__name__}: {e}\n{traceback.format_exc()}"}
                        world.broken.append(got["broken"])
                    got.update(t=world.clock.t, phase=world.phase())
                raw = json.dumps(got).encode()
                with contextlib.suppress(OSError):  # (the command was killed)
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            def log_message(self, *a):
                pass
        return Handler
