"""A run sent to SaladCloud (scripts/vast/rulz_salad_send.py): the real money layer, Fleet and sends over a pretend SaladCloud,
pretend machines and a pretend clock. Nothing here can reach the network, use a GPU or spend."""

import contextlib
import hashlib
import json
import os
import random
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_remote  # noqa: E402
import rulz_salad  # noqa: E402
import rulz_salad_market  # noqa: E402
import rulz_salad_send as ss  # noqa: E402
import test_rulz_salad_market as tm  # noqa: E402
import test_vast_send as ts  # noqa: E402
from rulz_files import FilesError  # noqa: E402
from rulz_fleet import Refused  # noqa: E402
from rulz_market import MarketError  # noqa: E402
from rulz_send import SendError  # noqa: E402

ORDER = {**tm.SPEC, "dollars": 5.0}
HOUR = 3600


class Killed(BaseException):
    """The program ends right there."""


class Box(ts.Machine):
    """The machine under a group, with the disk of one SaladCloud instance. `out`: every file below output/."""

    def __init__(self, world, name, node):
        self.world, self.name, self.node, self.cut = world, name, node, False
        super().__init__(f"salad:{name}")
        self.out, self.boot = {}, {"state": "ready", "ssh": "ok", "problems": []}
        self.proofs, self.unreadable, self.begun = 0, [], []

    def run(self, name):
        super().run(name)
        self.begun.append({"job": name, "started": self.world.cloud.t})

    def snapshot(self):
        snap = super().snapshot()
        snap["queue"]["recent"] = [dict(line) for line in reversed(self.begun)]  # (as the machine's own queue has them)
        return {**snap, "now": self.world.cloud.t}

    @property
    def down(self):
        rows = (self.world.cloud.groups.get(self.name) or {}).get("rows") or []
        return self.cut or not any(r["id"] == self.node and r["state"] == "running" for r in rows)

    @down.setter
    def down(self, value):
        self.cut = value

    def write(self, name, size=5):
        self.out[name] = b"x" * size

    def finish(self, state="done"):
        name = self.running
        super().finish(state)
        for kind in ("logs", "probes", "samples", "maps", "best", "loras"):
            self.write(f"{name}/{kind}.bin")
        self.write(f"{name}/extra.bin", 7)  # (no download asks for this one)

    def answer(self, args, config):
        if args[0] == "watchdog":
            raise AssertionError("there is no watchdog on SaladCloud")
        job = self.jobs.get(args[1]) if len(args) > 1 and not self.down else None
        if args[0] == "job" and not self.down:
            job = job or {"run_id": None, "step": 10}
            return 0, {"job": args[1], "run_id": job["run_id"], "step": job["step"], "total": 100, "samples": [], "probes": []}, b""
        if args[0] == "log" and job:
            return 0, b"step 10 of 100\n", b""
        if args[0] == "files" and args[2:] == ("--what", "loras") and job and self.running:
            return 0, {"base": "/out", "files": [{"path": f"{args[1]}/{args[1]}_000010.safetensors", "size": 5}]}, b""
        if args[0] != "proof" or self.down:
            return super().answer(args, config)
        self.calls.append(tuple(args))
        self.proofs += "--list" not in args
        files = [
            {"path": p, "size": len(d), "mtime": 1, "sha256": hashlib.sha256(d).hexdigest()}
            for p, d in self.out.items()
        ]
        if "--list" in args:
            files = [{k: v for k, v in f.items() if k != "sha256"} for f in files]
        return (
            0,
            {"v": 1, "complete": True, "files": files, "problems": [], "base": "/out", "output": True},
            b"",
        )


class BoxRemote(ts.FakeRemote):
    def __init__(self, machine):
        super().__init__(machine)
        self.conn = {"id": machine.id, "route": "salad", "host": "h", "port": 1, "allocation": machine.node}

    def run(self, *args, **kwargs):
        done = super().run(*args, **kwargs)
        if rulz_salad.BOOT_FILE in args[0] and done.returncode == 0:
            return SimpleNamespace(returncode=0, stdout=json.dumps(self.machine.boot).encode(), stderr=b"")
        return done


class SaladWorld(ts.World):
    """The real SaladMarket, SaladFleet and SaladSends; tick() is 15 seconds of the app."""

    def __init__(self, tmp_path):
        self.tmp, self.home = tmp_path, tmp_path / "salad"
        self.cloud = tm.Cloud()
        self.clock = lambda: self.cloud.t
        self.boxes, self.lost, self.broken = {}, set(), set()
        self.fetched, self.sent, self.jobs_deferred, self.sleeps = [], [], [], []
        self.files, self.executor_kind = ts.FakeFiles(), "inline"
        self.die_at, self.died = None, False
        self.root = tmp_path / "work"
        self.root.mkdir(parents=True, exist_ok=True)
        self.mgr = None
        self.start_app()

    # -------- the machines

    @property
    def machines(self):
        return {b.id: b for b in self.boxes.values()}  # (the newest of a group: the last one made)

    def box(self, name):
        rows = (self.cloud.groups.get(name) or {}).get("rows") or []
        row = next((r for r in rows if r["state"] == "running"), None)
        if row is None:
            raise rulz_remote.Unreachable("no machine")
        return self.boxes.setdefault(row["id"], Box(self, name, row["id"]))

    @property
    def m(self):
        """The one machine that there is."""
        (name,) = self.cloud.groups
        return self.box(name)

    def connect(self, inst):
        return BoxRemote(self.box(str(inst["id"]).partition(":")[2]))

    # -------- the app

    def start_app(self):
        if self.mgr is not None:  # (the program before it is gone, and its locks with it)
            self.mgr.release()
            self.fleet.release()
        self.market = tm.market(self.cloud, self.home)
        self.fleet = self.new_fleet()
        self.mgr = self.new_manager()

    restart = start_app

    def new_fleet(self):
        plain = super().new_fleet()

        def fetch(target, base, files, dest):
            bad = [f for f in files if f in self.broken]
            plain.fetch(target, base, [f for f in files if f not in bad], dest)
            if bad:
                raise SystemExit(f"{bad[0]} broke off")

        return ss.SaladFleet(
            self.home / "fleet", self.market, connect=self.connect, fetch=fetch, send=plain.send, now=self.clock
        )

    def new_manager(self):
        def inline(iid, mark, func):
            func()

        return ss.SaladSends(
            self.home,
            market=self.market,
            fleet=self.fleet,
            files=self.files,
            now=self.clock,
            sleep=self.sleeps.append,
            executor=inline,
        )

    @staticmethod
    def size_of(machine, name):
        return len(machine.out[name]) if name in machine.out else 5

    def beat(self):
        self.fleet.step()
        self.fleet.drain()
        self.mgr.step()

    def tick(self, seconds=15, errors=False):
        self.cloud.sleep(seconds)
        self.beat()
        if not errors:
            assert not self.mgr.errors, self.mgr.errors
        return self.mgr

    def pass_time(self, seconds, every=15, **kw):
        end = self.cloud.t + seconds
        while self.cloud.t < end:
            self.tick(every, **kw)

    def until(self, predicate, limit=400, **kw):
        for _ in range(limit):
            if predicate():
                return
            self.tick(**kw)
        raise AssertionError("never happened: " + json.dumps(self.mgr.sends(), default=str)[:3000])

    # -------- a run

    def send(self, job="t1", **order):
        got = self.mgr.create(job, self.config(), self.root, rent={"offer": {**ORDER, **order}})
        return got["id"]

    def step_of(self, sid):
        return self.view(sid)["step"]

    def training(self, **kw):
        sid = self.send(**kw)
        self.until(lambda: self.view(sid)["state"] == "running")
        return sid

    def to_after(self, **kw):
        """The run is done and its ordinary downloads are here."""
        sid = self.training(**kw)
        self.finish_runs()
        self.until(lambda: self.step_of(sid) == "after" or self.over(sid))
        return sid

    def over(self, sid):
        return self.view(sid)["state"] in ("done", "failed", "cancelled")

    def run_out(self, sid, limit=800, every=15, **kw):
        self.until(lambda: self.over(sid), limit=limit, seconds=every, **kw)
        return self.view(sid)

    def rental(self):
        return self.market.rentals()[-1]

    def cleared(self):
        """No group is left, so nothing bills and none counts toward the quota."""
        self.until(lambda: not self.cloud.groups, limit=100, errors=True)
        paid = self.cloud.bill
        self.pass_time(1800, every=60, errors=True)
        assert self.cloud.bill == paid and not self.cloud.groups
        return True

    def here(self, path, sid=None):
        """A file of the machine's output/ on this PC."""
        folder = self.home / "fleet" / "files" / self.rental()["id"].replace(":", "-")
        return folder / path


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(os, "fsync", lambda fd: None)

    def refuse(*a, **kw):
        raise AssertionError("a test tried to reach the network")

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    for name in rulz_salad.VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def w(tmp_path):
    return SaladWorld(tmp_path)


def alerts(w):
    return [e.get("error") for e in ts.events(w, "send_alert")]


# ---------------------------------------------------------------- from the click to the stop


def test_a_finished_run_does_not_say_that_its_machine_has_stopped_before_saladcloud_does(w):
    sid = w.training()
    w.cloud.stops_work = w.cloud.scales = False
    w.finish_runs()
    done = w.run_out(sid)
    assert done["state"] == "done" and w.cloud.groups
    assert done["result"] == "The run finished. All results are on this PC, so this app ends the machine."


def test_a_run_goes_from_the_click_to_files_here_to_no_machine(w):
    sid = w.training()
    box = w.m
    assert box.configs["t1"]["steps"] == 100 and w.rental()["send"] == sid
    box.write("_crops/a.png")  # (a preview that its WebUI made is no result, and stays there)
    w.finish_runs()
    view = w.run_out(sid)
    assert view["state"] == "done", view
    del box.out["_crops/a.png"]
    for name, data in box.out.items():
        assert w.here(name).read_bytes() == data, name
    assert w.cleared() and w.rental()["state"] == "gone"
    assert "so this app ends the machine" in view["result"] and "very file" not in view["result"] and w.cloud.calls.count("POST start") == 1
    assert ts.events(w, "instance_destroyed_after_run") and not alerts(w)


def test_the_machine_is_not_stopped_before_every_file_is_proven_here(w):
    sid = w.training()
    seen, destroy = [], w.market.destroy

    def watched(rid):
        seen.append([n for n, d in w.boxes["i1"].out.items() if w.here(n).read_bytes() != d])
        return destroy(rid)

    w.market.destroy = watched
    w.finish_runs()
    assert w.run_out(sid)["state"] == "done" and seen[0] == [] and w.boxes["i1"].proofs


def test_the_send_is_on_disk_before_anything_is_ordered(w):
    seen, opened = [], w.market.api.open

    def open_(request, timeout):
        if request.get_method() == "POST":
            seen.append(json.loads((w.home / "sends.json").read_text())["sends"][0]["id"])
        return opened(request, timeout)

    w.market.api.open = open_
    assert seen == [w.send()]


def test_an_order_that_is_refused_leaves_nothing(w):
    with pytest.raises(MarketError) as e:
        w.send(price=0.10)
    assert e.value.definite and w.mgr.sends() == [] and w.market.rentals() == [] and not w.cloud.groups


def test_a_run_whose_files_windows_cannot_store_orders_nothing(w):
    """Its files could not come here, and the disk goes with the machine."""
    for name in ("my:run", "what?", 'a"b', "a<b", "a|b", "a*b", "aux", "LPT1.x"):
        with pytest.raises(SendError, match="Windows"):
            w.mgr.create(name, w.config(), w.root, rent={"offer": ORDER})
    assert w.mgr.sends() == [] and w.market.rentals() == [] and not w.cloud.groups
    w.mgr.create("My run é (2)", w.config(), w.root, rent={"offer": ORDER})


def test_a_run_gets_a_machine_of_its_own(w):
    w.training()
    with pytest.raises(SendError, match="machine of its own"):
        w.mgr.create("t2", w.config(), w.root, instance=w.rental()["id"])
    with pytest.raises(SendError, match="machine of its own"):
        w.mgr.create("t2", w.config(), w.root, rent={"offer": ORDER}, flow={"key": "k"})
    assert [r["selectable"] for r in w.mgr.instances()] == [False]
    assert len(w.market.rentals()) == 1


def test_every_file_comes_here_while_the_run_goes(w):
    """The disk goes with the machine, and that can happen at any moment."""
    w.training()
    (rec,) = w.fleet.runs()
    assert set(rec["download"].values()) == {"during"} and set(rec["download"]) == set(ss.rulz_fleet.DOWNLOAD_KINDS)
    assert set(rec["download_to"].values()) == {"pc"}


def test_what_a_send_waits_for_is_said(w):
    sid, texts = w.send(), set()
    while w.step_of(sid) in ("rent", "boot"):
        w.tick()
        texts.add(w.view(sid)["steps"][1]["text"])
    assert any("prepares the image" in t and "not billed" in t for t in texts), texts
    assert any("download" in t and "not billed" in t for t in texts), texts
    assert "vast" not in json.dumps(w.view(sid)).lower()


# ---------------------------------------------------------------- what a send cannot do here


def test_a_machine_is_never_left_running_nor_started_again(w):
    sid = w.training()
    for ask in (lambda: w.mgr.keep(sid), lambda: w.mgr.set_after(sid, "stop"), lambda: w.mgr.set_after(sid, "leave")):
        with pytest.raises(SendError, match="SaladCloud"):
            ask()
    w.cloud.stops_work and w.market.destroy(w.rental()["id"])
    assert w.run_out(sid)["state"] == "failed"
    with pytest.raises(SendError, match="Send the run again"):
        w.mgr.retry(sid)
    with pytest.raises(SendError, match="SaladCloud"):
        w.mgr.rent_and_send("t2", w.config(), w.root, offer=ORDER, limits={}, then="hold")


def test_the_fleet_offers_nothing_that_would_break_the_machine(w):
    w.training()
    iid = w.rental()["id"]
    for ask in (w.fleet.reboot, w.fleet.update_trainer, w.fleet.check_update, w.fleet.webui_link):
        with pytest.raises(Refused, match="SaladCloud"):
            ask(iid)
    assert not w.m.down and not any(c[0] == "update" for c in w.m.calls)


# ---------------------------------------------------------------- a send that ends early


def test_cancel_ends_the_machine(w):
    sid = w.send()
    w.until(lambda: w.step_of(sid) == "setup" or w.cloud.bill > 0)
    w.mgr.cancel(sid)
    view = w.view(sid)
    assert view["state"] == "cancelled" and "keeps running" not in view["result"] and w.cleared()


def test_cancel_before_the_start_never_bills(w):
    sid = w.send()
    w.tick()
    w.mgr.cancel(sid, "keep")
    assert w.cleared() and w.cloud.bill == 0 and "POST start" not in w.cloud.calls


def test_a_setup_that_fails_ends_the_machine(w):
    sid = w.send()
    w.until(lambda: w.boxes)
    w.m.webui = False
    view = w.run_out(sid)
    assert view["state"] == "failed" and "15 minutes" in view["error"] and "stopped" in view["error"], view
    assert w.cleared() and w.cloud.bill < 0.10


def test_a_machine_that_cannot_train_gets_nothing(w):
    sid = w.send()
    w.until(lambda: w.boxes)
    w.m.boot = {"state": "ready", "ssh": "ok", "problems": ["nvidia-smi shows no GPU"]}
    view = w.run_out(sid)
    assert view["state"] == "failed" and "shows no GPU" in view["error"] and not w.sent and w.cleared()


def test_a_machine_that_still_checks_itself_is_waited_for(w):
    sid = w.send()
    w.until(lambda: w.boxes)
    w.m.boot = {"state": "starting", "ssh": "ok", "problems": []}
    w.pass_time(120)
    assert w.step_of(sid) == "setup" and not w.sent
    w.m.boot = {"state": "ready", "ssh": "ok", "problems": []}
    w.until(lambda: w.view(sid)["state"] == "running")


def test_the_disk_that_was_ordered_counts_not_the_one_of_the_owner(w, monkeypatch):
    """The machine shows its owner's whole disk; SaladCloud gives what was ordered."""
    check = w.mgr._check_disk

    def of_a_big_dataset(s, plan, files):  # (no real file of that size: on Windows it takes the room, empty or not)
        return check(s, replace(plan, datasets=[{**d, "bytes": 30 * 10**9} for d in plan.datasets]), files)

    monkeypatch.setattr(w.mgr, "_check_disk", of_a_big_dataset)
    sid = w.send(disk_gb=20)
    view = w.run_out(sid)
    assert view["state"] == "failed" and "not enough disk" in view["error"] and w.cleared()


def test_machines_that_never_get_ready_end_the_send_for_nothing(w):
    w.cloud.download = 9e9
    sid = w.send()
    view = w.run_out(sid)
    assert view["state"] == "failed" and "did not get ready" in view["error"] and w.cleared() and w.cloud.bill == 0


# ---------------------------------------------------------------- a machine that goes away


def test_a_machine_that_is_taken_away_ends_the_send(w):
    sid = w.training()
    w.pass_time(600)
    w.cloud.machine(tm.group(w.cloud))
    view = w.run_out(sid)
    assert view["state"] == "failed" and "taken away" in view["error"] and w.cleared()
    assert any("taken away" in (a or "") for a in alerts(w))
    assert "file(s)" in view["error"]  # (how much of the run is here)


def test_the_spending_limit_ends_the_send(w):
    sid = w.training(dollars=0.30)
    view = w.run_out(sid)
    assert view["state"] == "failed" and "spending limit of $0.30" in view["error"] and w.cleared()
    assert w.cloud.bill < 0.31
    assert any("reaches its spending limit" in (a or "") for a in alerts(w))


def test_a_stop_from_the_app_ends_the_send(w):
    sid = w.training()
    w.market.destroy(w.rental()["id"])
    view = w.run_out(sid)
    # not "was stopped": SaladCloud may not have confirmed it, and the machine's own warning says so beside it
    assert view["state"] == "failed" and view["error"].startswith("Its machine was told to stop.") and w.cleared()


def test_a_run_whose_record_of_the_machine_is_lost_is_ended(w):
    """Without it nothing keeps the spending limit."""
    sid = w.training()
    (w.home / "rentals.json").unlink()
    view = w.run_out(sid)
    assert view["state"] == "failed" and "rentals.json" in view["error"] and w.cleared()


def test_a_record_that_cannot_be_read_ends_nothing(w):
    sid = w.training()
    kept = (w.home / "rentals.json").read_text()
    (w.home / "rentals.json").write_text("{")
    w.pass_time(300, errors=True)
    assert w.mgr.errors and w.view(sid)["state"] == "running" and tm.group(w.cloud)["rows"]
    (w.home / "rentals.json").write_text(kept)
    w.mgr.errors.clear()
    w.finish_runs()
    assert w.run_out(sid)["state"] == "done" and w.cleared()


# ---------------------------------------------------------------- the files do not come


def test_a_file_that_does_not_come_is_waited_for_two_hours_with_an_alert(w):
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    began = w.cloud.t
    w.pass_time(900)
    assert not w.over(sid) and tm.group(w.cloud)["rows"]
    (alert,) = alerts(w)
    assert "extra.bin" in alert and "lost" in alert and "2 hours" not in alert  # (the time of day, as a clock)
    view = w.run_out(sid)
    assert 7200 <= w.cloud.t - began <= 7200 + 300
    assert view["state"] == "failed" and "extra.bin" in view["error"] and w.cleared()
    assert w.here("t1/loras.bin").exists() and not w.here("t1/extra.bin").exists()


def test_files_that_come_after_all_end_it_well(w):
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    w.pass_time(3600)
    w.broken = set()
    view = w.run_out(sid)
    assert view["state"] == "done" and w.here("t1/extra.bin").exists() and w.cleared()


def test_a_machine_out_of_reach_is_not_paid_for_ever(w):
    sid = w.training()
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    w.m.cut, began = True, w.cloud.t
    view = w.run_out(sid)
    assert 7200 <= w.cloud.t - began <= 7200 + 300 and view["state"] == "failed" and "did not answer" in view["error"]
    assert w.cleared() and alerts(w)


def test_a_machine_out_of_reach_during_the_downloads_is_not_paid_for_ever(w):
    sid = w.training()
    w.broken = {"t1/loras.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "download")
    w.m.cut, began = True, w.cloud.t
    view = w.run_out(sid)
    assert w.cloud.t - began <= 7200 + 300 and view["state"] == "failed" and "did not answer" in view["error"]
    assert w.cleared() and len(alerts(w)) == 1


def test_a_run_that_failed_and_left_nothing_keeps_no_machine(w):
    sid = w.training()
    ts.Machine.finish(w.m, "error")
    began = w.cloud.t
    assert not w.m.out and w.run_out(sid)["state"] == "done" and w.cloud.t - began < 900 and w.cleared()


def test_a_finished_run_that_left_nothing_is_no_proof(w):
    """An empty disk under a run that is done: something is wrong, so the user hears of it."""
    sid = w.training()
    ts.Machine.finish(w.m)
    view = w.run_out(sid)
    assert view["state"] == "failed" and "left nothing" in view["error"] and w.cleared() and alerts(w)


def test_a_comparison_that_hangs_is_given_up(w):
    sid, jobs = w.training(), []
    w.mgr.executor = lambda iid, mark, func: jobs.append(func)
    w.finish_runs()
    w.until(lambda: jobs)
    began = w.cloud.t
    view = w.run_out(sid, every=60)
    assert view["state"] == "failed" and "nothing moved" in view["error"] and w.cloud.t - began < 4 * HOUR
    assert w.cleared()


def test_a_new_run_on_the_machine_is_waited_for_and_comes_here_too(w):
    sid = w.training()
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    w.m.run("by-hand")
    w.pass_time(3 * HOUR, every=60)
    assert not w.over(sid) and tm.group(w.cloud)["rows"]
    w.finish_runs()
    assert w.run_out(sid)["state"] == "done" and w.here("by-hand/extra.bin").exists() and w.cleared()


def test_a_file_that_changes_after_the_proof_is_looked_at_again(w):
    sid, box = w.training(), w.m
    real, late = box.answer, []

    def answer(args, config):
        if "--list" in args and not late:
            late.append(True)
            box.write("t1/late.bin", 9)
        return real(args, config)

    box.answer = answer
    w.finish_runs()
    assert w.run_out(sid)["state"] == "done" and late and w.here("t1/late.bin").stat().st_size == 9


def test_a_run_that_failed_is_brought_here_and_ended_the_same_way(w):
    sid = w.training()
    w.m.finish("error")
    view = w.run_out(sid)
    assert view["state"] == "done" and "failed" in view["result"] and w.here("t1/logs.bin").exists() and w.cleared()


# ---------------------------------------------------------------- nothing is left behind


def test_a_rental_whose_send_is_over_is_ended_whatever_cut_it_short(w):
    sid = w.training()
    w.mgr._mut(sid, lambda s: s.update(state="failed", error="cut short"))
    assert w.cleared()


def test_a_dismissed_send_leaves_no_machine(w):
    sid = w.send()
    w.until(lambda: w.boxes)
    w.mgr._drop(sid)
    assert w.cleared()


def test_a_lost_send_whose_run_goes_on_is_said_and_not_ended(w):
    sid = w.training()
    w.mgr._drop(sid)
    w.pass_time(600)
    w.restart()
    w.pass_time(300)
    assert w.m.running and len(alerts(w)) == 1 and "no send" in alerts(w)[0]
    w.finish_runs()
    assert w.cleared()


def test_a_list_of_sends_that_cannot_be_read_ends_no_run_and_the_limit_still_holds(w):
    w.training(dollars=0.30)
    for name in ("sends.json", "sends.json.bak"):
        (w.home / name).write_text("{")
    w.pass_time(600, errors=True)
    assert tm.group(w.cloud)["rows"] and w.mgr.errors
    w.until(lambda: not any(g["rows"] for g in w.cloud.groups.values()), errors=True)
    w.pass_time(2 * HOUR, every=60, errors=True)
    assert 0.29 < w.cloud.bill < 0.31 and not w.cloud.groups


def test_a_stop_that_cannot_be_saved_is_tried_again(w, monkeypatch):
    sid = w.training()
    real, bad = w.market.destroy, []

    def full(rid):
        if len(bad) < 3:
            bad.append(rid)
            raise OSError("disk full")
        return real(rid)

    monkeypatch.setattr(w.market, "destroy", full)
    w.mgr._mut(sid, lambda s: s.update(state="failed"))
    w.until(lambda: not w.cloud.groups, errors=True)
    assert len(bad) == 3 and any("disk full" in e for e in w.mgr.errors)


@pytest.mark.parametrize("step", ["rent", "boot", "reach", "setup", "files", "queue", "run", "download", "after"])
def test_the_app_can_be_closed_at_any_step(w, step):
    sid = w.send()
    if step in ("download", "after"):
        w.until(lambda: w.view(sid)["state"] == "running")
        w.finish_runs()
    w.until(lambda: step in (w.step_of(sid), "rent") or w.over(sid))
    w.restart()
    w.cloud.sleep(300)
    w.until(lambda: w.over(sid) or w.view(sid)["state"] == "running")
    w.finish_runs()
    assert w.run_out(sid)["state"] == "done" and w.cleared() and len(w.market.rentals()) == 1


def test_a_proof_that_was_cut_short_begins_again(w):
    sid = w.training()
    box, real = w.m, w.m.answer

    def die(args, config):
        if args[0] == "proof":
            raise Killed
        return real(args, config)

    box.answer = die
    w.finish_runs()
    with pytest.raises(Killed):
        w.run_out(sid)
    box.answer = real
    w.restart()
    began = w.cloud.t
    assert w.run_out(sid)["state"] == "done" and w.cloud.t - began < 300


# ---------------------------------------------------------------- the Fleet


def test_a_list_that_cannot_be_read_makes_no_machine_look_gone(w):
    w.training()
    iid = w.rental()["id"]
    w.cloud.off = True
    w.pass_time(1200, errors=True)
    w.cloud.off = False
    inst = w.fleet.read()["instances"][iid]
    assert not inst.get("gone") and w.fleet.runs()[0]["state"] == "running" and not ts.events(w, "instance_gone")


def test_one_list_without_the_machine_makes_no_run_look_lost(w, monkeypatch):
    """The rentals ask more than once before they say that a machine is gone, and the Fleet waits for that."""
    w.training()
    iid, listed = w.rental()["id"], w.market.instances
    for odd in ([], [{**listed()[0], "actual_status": "exited"}]):
        monkeypatch.setattr(w.market, "instances", lambda: [dict(r) for r in odd])
        assert w.fleet.discover() == ""
        inst = w.fleet.read()["instances"][iid]
        assert not inst.get("gone") and inst["dph"] == 0.2 and w.fleet.runs()[0]["state"] == "running"
    monkeypatch.setattr(w.market, "instances", listed)
    w.market.stop(iid)
    w.pass_time(600, errors=True)
    assert w.fleet.read()["instances"][iid].get("gone") and w.fleet.runs()[0]["state"] == "lost"


def test_a_rental_nobody_can_tell_about_keeps_what_was_known(w, monkeypatch):
    w.training()
    rows = [{**r, "actual_status": "", "status": "unknown"} for r in w.market.instances()]
    monkeypatch.setattr(w.market, "instances", lambda: [dict(r) for r in rows])
    assert w.fleet.discover() == "" and not w.fleet.read()["instances"][rows[0]["id"]].get("gone")
    with w.fleet.edit() as st:
        st["instances"].clear()
    w.fleet.discover()
    assert not w.fleet.read()["instances"]


def test_a_group_that_is_not_the_trainers_stays_out_of_the_fleet(w, monkeypatch):
    w.training()
    (row,) = w.market.instances()
    other = {**row, "id": "salad:somebody", "label": "somebody", "ours": False, "is_rulz": False}
    monkeypatch.setattr(w.market, "instances", lambda: [dict(row), dict(other)])
    w.fleet.discover()
    assert list(w.fleet.read()["instances"]) == [row["id"]]


def test_a_lost_run_is_not_continued_by_itself(w):
    """The replacement has an empty disk: phase 4 brings the state back there."""
    w.training()
    lost = {"state": "lost", "lost_at": w.cloud.t, "lost_intended": "running"}
    w.fleet.update_run(w.fleet.runs()[0]["key"], lambda r: r.update(lost))
    again = []
    w.fleet.continue_run = lambda *a, **kw: again.append(a)
    snaps = {w.rental()["id"]: {"ok": True, "job_running": False}}
    super(ss.SaladFleet, w.fleet).auto_continue(snaps)
    assert again  # (vast.ai's Fleet would)
    again.clear()
    w.fleet.update_run(w.fleet.runs()[0]["key"], lambda r: r.pop("auto_continued_at", None))
    w.fleet.auto_continue(snaps)
    assert not again


def test_the_connection_uses_the_project_of_the_rental(w, monkeypatch):
    """Other settings later must not make a running machine unreachable."""
    w.training()
    asked = []

    def find(wanted, key, api=None):
        asked.append((wanted, api.place))
        return {"id": wanted, "route": "salad", "host": "h", "port": 1, "allocation": "i1", "disk": "d"}

    monkeypatch.setattr(rulz_salad, "find_connection", find)
    fleet = ss.SaladFleet(w.home / "fleet", w.market, now=w.clock)
    w.market.api = w.market.api.at(("else", "where"))
    assert fleet.connect({"id": w.rental()["id"]}).conn["host"] == "h"
    assert asked == [(w.rental()["id"], ("org", "proj"))]


def test_no_way_to_ask_saladcloud_is_out_of_reach(w):
    w.training()
    w.market.api = None  # (no key in the settings)
    fleet = ss.SaladFleet(w.home / "fleet", w.market, now=w.clock)
    with pytest.raises(rulz_remote.Unreachable):
        fleet.connect({"id": w.rental()["id"]})


# ---------------------------------------------------------------- what the user gets to know


def test_what_is_wrong_with_the_money_stands_on_the_send(w):
    sid = w.training()
    w.cloud.off = True
    w.pass_time(600, errors=True)
    assert any("cannot be watched" in t for t in w.view(sid)["warnings"]) and len(alerts(w)) == 1
    w.cloud.off = False
    w.pass_time(120, errors=True)
    assert not any("cannot be watched" in t for t in w.view(sid)["warnings"])


def test_the_key_is_in_no_file(w):
    sid = w.training()
    w.finish_runs()
    w.run_out(sid)
    w.mgr.release()  # (Windows lets nobody read a lock file that is held)
    w.fleet.release()
    for path in w.home.rglob("*"):
        assert path.is_dir() or tm.KEY.encode() not in path.read_bytes(), path


def test_vast_ai_is_never_asked(w, monkeypatch):
    def never(*a, **kw):
        raise AssertionError("vast.ai was asked")

    monkeypatch.setattr(rulz_remote, "vastai", never)
    monkeypatch.setattr(rulz_remote, "list_instances", never)
    sid = w.training()
    w.finish_runs()
    assert w.run_out(sid)["state"] == "done"


# ---------------------------------------------------------------- the clock counts only what the app could try


@pytest.mark.parametrize("away", ["closed", "asleep", "offline"])
def test_hours_in_which_the_app_could_not_try_give_up_no_file(w, away):
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    w.pass_time(60)
    if away == "offline":
        w.cloud.off = w.m.cut = True
        w.pass_time(3 * HOUR, every=60, errors=True)
        w.cloud.off = w.m.cut = False
    else:
        w.cloud.sleep(3 * HOUR)
        if away == "closed":
            w.restart()
        w.m.cut = True  # (the network of this PC comes up a little later)
        w.pass_time(120, errors=True)
        w.m.cut = False
    w.broken = set()
    view = w.run_out(sid, errors=True)
    assert view["state"] == "done" and w.here("t1/extra.bin").exists() and w.cleared()


def test_the_end_without_files_comes_right_after_a_try_that_failed(w):
    """Nearly two hours have passed when the PC falls asleep: the first thing after that is a new try."""
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    w.pass_time(7200 - 120)
    assert not w.over(sid)
    w.broken = set()
    w.cloud.sleep(3000)
    assert w.run_out(sid, errors=True)["state"] == "done" and w.here("t1/extra.bin").exists()


def test_the_clock_goes_on_when_the_app_is_opened_again(w):
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    began = w.cloud.t
    while not w.over(sid) and w.cloud.t - began < 4 * HOUR:
        w.pass_time(1200, every=30)
        w.restart()
    # (each start loses the time since the last try, which is 10 minutes at most)
    assert w.over(sid) and 7200 <= w.cloud.t - began <= 7200 + 3600 and len(alerts(w)) == 1 and w.cleared()


def test_files_that_keep_coming_are_waited_for(w):
    """Each comparison brings one more file and then breaks off."""
    sid = w.training()
    names = [f"t1/more{i}.bin" for i in range(8)]
    for name in names:
        w.m.write(name, 9)
    w.broken = set(names)
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    began = w.cloud.t
    for name in names:
        w.pass_time(1500, every=30)
        assert not w.over(sid), w.view(sid)
        w.broken = w.broken - {name}
    assert w.cloud.t - began > 3 * HOUR
    assert w.run_out(sid)["state"] == "done" and all(w.here(n).exists() for n in names) and w.cleared()


def test_a_download_that_the_fleet_does_not_finish_is_done_by_the_comparison(w):
    """ssh answers, but nothing arrives any more."""
    sid = w.training()
    w.fleet.downloading = lambda key, to=None: True
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "download")
    began = w.cloud.t
    assert w.run_out(sid)["state"] == "done" and w.cloud.t - began <= 1500 and not alerts(w)
    assert w.here("t1/extra.bin").exists() and w.cleared()


def test_a_silent_machine_that_answers_again_is_no_trouble_any_more(w):
    sid = w.training()
    w.fleet.downloading = lambda key, to=None: True
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "download")
    w.m.cut = True
    w.pass_time(1200, every=30)
    assert any("did not answer" in t for t in w.view(sid)["warnings"])
    w.m.cut = False
    w.here("t1/big.bin").write_bytes(b"x")
    w.pass_time(60, every=30)
    assert not w.view(sid)["warnings"] and w.step_of(sid) == "download"


def test_a_download_that_begins_again_after_a_break_is_waited_for(w):
    """What had arrived of the large file is thrown away with the break, so there is less here for a long time."""
    sid = w.training()
    w.fleet.downloading = lambda key, to=None: True
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "download")
    part = w.here("t1") / ".rulz_partial-1-0123abcd" / "big.bin"
    part.parent.mkdir()
    for size in [*range(100, 200, 10), *range(1, 30)]:
        part.write_bytes(b"x" * size)
        w.pass_time(300, every=30)
    assert w.step_of(sid) == "download" and not alerts(w) and not w.over(sid)


def test_a_comparison_that_fetches_for_hours_may_break_off_once(w):
    sid, jobs = w.training(), []
    iid = w.rental()["id"]
    w.m.cut = False
    inline, w.mgr.executor = w.mgr.executor, lambda iid, mark, func: jobs.append(func)
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    w.m.cut = True  # (one look that fails starts the clock)
    w.pass_time(30)
    w.m.cut = False
    w.until(lambda: jobs)
    stage = w.here("t1").parent / ".proof-x"
    stage.mkdir()
    w.mgr._proving[iid] = {"folders": [stage], "steps": 1, "seen": None, "at": w.cloud.t, "told": w.cloud.t, "over": False}
    for i in range(1, 60):
        (stage / "big.bin").write_bytes(b"x" * i)
        w.pass_time(180, every=30)
    assert not alerts(w) and not w.over(sid)
    w.broken = {"t1/extra.bin"}
    jobs.pop()()
    w.mgr.executor = inline
    w.pass_time(60)
    assert not w.over(sid)
    w.broken = set()
    assert w.run_out(sid)["state"] == "done" and w.cleared()


def test_a_comparison_that_breaks_off_again_and_again_ends(w):
    """The same large file comes nearly whole each time: that must not go on for as long as the limit pays."""
    sid = w.training(dollars=50.0, window_hours=72)
    iid, stage, began, real = w.rental()["id"], w.here("t1").parent / ".proof-x", [], w.mgr._proof_stuck

    def moving(which, started):
        stage.mkdir(exist_ok=True)
        (stage / "big.bin").write_bytes(b"x" * (int(w.cloud.t - started) + 1))
        w.mgr._proving[iid]["folders"] = [stage]
        return "it broke off" if w.cloud.t - started > HOUR else real(which, started)

    w.mgr._proof_stuck = moving
    w.mgr._prove = lambda iid, every: (_ for _ in ()).throw(Killed)
    w.mgr.executor = lambda which, mark, func: w.mgr._proving.update(
        {iid: {"folders": [], "steps": 1, "seen": None, "at": w.cloud.t, "told": w.cloud.t, "over": False}})
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    began = w.cloud.t
    assert w.run_out(sid, every=60, limit=1500)["state"] == "failed" and 5 * HOUR < w.cloud.t - began < 10 * HOUR


def test_a_long_download_that_moves_is_waited_for(w):
    sid = w.training()
    w.fleet.downloading = lambda key, to=None: True
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "download")
    part = w.here("t1/big.bin.part")
    for i in range(1, 3 * 12 + 1):
        part.write_bytes(b"x" * i)
        w.pass_time(300, every=30)
    assert w.step_of(sid) == "download" and not alerts(w) and not w.over(sid)


# ---------------------------------------------------------------- a run that does not start, a machine that is silent


def paused_there(w):
    """The machine takes the run into its own queue, which is paused."""
    box, real = w.m, w.m.answer

    def answer(args, config):
        if args[0] == "start" and "--dry-run" not in args:
            box.queue_waiting = [{"job": args[args.index("--job") + 1]}]
            return 0, {"state": "queued"}, b""
        return real(args, config)

    box.answer = answer


def test_a_run_that_waits_in_the_machines_paused_queue_is_not_paid_for_ever(w):
    sid = w.send()
    w.until(lambda: w.boxes)
    paused_there(w)
    w.until(lambda: w.step_of(sid) in ("queue", "run"))
    began = w.cloud.t
    view = w.run_out(sid)
    assert view["state"] == "failed" and "did not start" in view["error"]
    assert 1800 <= w.cloud.t - began <= 1800 + 400 and len(alerts(w)) == 1 and w.cleared()


@pytest.mark.parametrize("wrong", ["silent", "webui"])
def test_a_machine_that_fails_right_before_the_run_is_not_paid_for_ever(w, wrong):
    sid = w.send()
    w.until(lambda: w.step_of(sid) == "check" or w.boxes and w.m.calls and any("--dry-run" in c for c in w.m.calls))
    if w.step_of(sid) != "run":
        (setattr(w.m, "cut", True) if wrong == "silent" else setattr(w.m, "webui", False))
    began = w.cloud.t
    view = w.run_out(sid)
    assert view["state"] == "failed" and w.cloud.t - began <= 1800 + 400 and w.cleared(), view
    assert not w.fleet.read()["queue"]["waiting"]


def answer_lost(w):
    """The run begins there, and the connection is gone before this PC has the answer. Gives the machine, and puts what the
    Fleet had noted at that moment into its `noted`."""
    box, real = w.m, w.m.answer

    def answer(args, config):
        done = real(args, config)
        if args[0] != "start" or "--dry-run" in args:
            return done
        box.cut, box.answer = True, real
        with w.fleet.lock:  # (this is the Fleet's worker: its loop may still be writing that down)
            box.noted = (w.home / "fleet" / "state.json").read_bytes()
        return 255, b"", b""

    box.answer = answer
    return box


@pytest.mark.parametrize("then", ["", "restart", "dies"])
def test_a_run_whose_start_was_never_answered_is_not_ended_by_silence(w, then):
    """Nobody here ever saw it, but it may be there: the Fleet asks the machine before it sends the run again."""
    sid = w.send()
    w.until(lambda: w.boxes)
    box = answer_lost(w)
    w.until(lambda: box.cut, errors=True)
    if then == "restart":
        w.pass_time(900, errors=True)
        w.restart()
    if then == "dies":  # (this PC loses its power before the Fleet can note that no answer came)
        (w.home / "fleet" / "state.json").write_bytes(box.noted)
        w.restart()
    assert not w.fleet.runs() and w.step_of(sid) == "queue"
    w.pass_time(3 * HOUR, every=60, errors=True)
    assert not w.over(sid) and tm.group(w.cloud)["rows"] and box.running
    assert "The run may go on there" in alerts(w)[-1] and "$5.00" in alerts(w)[-1]
    box.cut = False
    w.until(lambda: w.view(sid)["state"] == "running", errors=True)
    w.finish_runs()
    assert w.run_out(sid, errors=True)["state"] == "done" and w.here("t1/extra.bin").exists() and w.cleared()
    assert sum(c[0] == "start" and "--dry-run" not in c for c in box.calls) == 1


@pytest.mark.parametrize("trouble", ["disk", "fleet"])
def test_a_start_without_an_answer_is_not_ended_by_trouble_on_this_pc(w, monkeypatch, trouble):
    """Its disk is full, or the Fleet's file cannot be read, so nobody can tell whether the run began."""
    sid = w.send()
    w.until(lambda: w.boxes)
    box = answer_lost(w)
    w.until(lambda: box.cut, errors=True)
    if trouble == "disk":
        full_disk(w, monkeypatch, [True])
    else:
        beat = w.beat
        for path in (w.home / "fleet").glob("state.json*"):
            path.write_text("{")

        def quietly():
            with contextlib.suppress(Refused):
                beat()
            w.mgr.step()

        w.beat = quietly
    w.pass_time(3 * HOUR, every=60, errors=True)
    assert tm.group(w.cloud)["rows"] and box.running and w.rental()["want"] == "run"
    assert not w.over(sid)
    if trouble == "disk":  # (with the Fleet's file an alert cannot be written either: it stands on the send)
        assert "The run may go on there" in alerts(w)[-1]
    else:
        (text,) = [text for text in w.view(sid)["warnings"] if "The run may go on there" in text]
        assert "$5.00" in text and text.endswith("if you do not want to wait.")


def test_a_run_that_was_sent_while_nothing_can_be_saved_is_not_ended_by_silence(w, monkeypatch):
    """The Fleet knows that the machine took it, and the send could never note that."""
    sid = w.send()
    w.until(lambda: w.fleet.read()["queue"]["waiting"])
    full_disk(w, monkeypatch, [True])
    w.until(lambda: w.m.running, errors=True)
    box = w.m
    box.cut = True
    w.pass_time(3 * HOUR, every=60, errors=True)
    assert w.step_of(sid) == "queue" and tm.group(w.cloud)["rows"] and box.running and w.rental()["want"] == "run"
    assert "The run may go on there" in alerts(w)[-1]


def test_a_look_from_before_the_start_is_no_sign_that_the_run_is_over(w):
    """The Fleet's last look was a moment before it sent the run. Then the machine is silent, and this PC in trouble."""
    sid = w.send()
    w.until(lambda: w.fleet.read()["queue"]["waiting"])
    old = w.fleet.poll(w.mgr._fleet_inst(w.rental()["id"]))
    w.until(lambda: w.m.running)
    w.mgr._idle.clear()
    w.mgr._look = lambda *a, **kw: old
    s = {**w.mgr._raw(sid), "step": "queue"}
    w.mgr._unclaimed = w.mgr._run_of = lambda s: None  # (the Fleet has not seen it either)
    w.mgr._held_up(s)
    assert sid not in w.mgr._idle


def test_a_start_that_never_got_there_is_sent_again(w):
    sid = w.send()
    w.until(lambda: w.boxes)
    box, real = w.m, w.m.answer

    def answer(args, config):
        if args[0] == "start" and "--dry-run" not in args:
            box.cut, box.answer = True, real
        return real(args, config)

    box.answer = answer
    w.until(lambda: box.cut, errors=True)
    w.pass_time(2 * HOUR, every=60, errors=True)
    box.cut = False
    w.until(lambda: w.view(sid)["state"] == "running", errors=True)
    assert box.running and not w.over(sid)


@pytest.mark.parametrize("ends", [False, True])
def test_a_run_that_was_seen_is_no_run_that_did_not_start(w, ends):
    """The Fleet lost its notes about it (another copy of its file), and the machine goes silent for a while."""
    sid = w.send()
    w.until(lambda: w.step_of(sid) == "run")
    w.fleet._list_instances = lambda: (_ for _ in ()).throw(rulz_remote.Unreachable("no"))
    w.fleet.step = lambda *a, **kw: None
    with w.fleet.edit() as st:
        st["queue"]["recent"].clear()
        for inst in st["instances"].values():
            inst.pop("pending", None)
    for rec in w.fleet.runs():
        w.fleet.run_path(rec["key"]).unlink()
    assert not w.fleet.runs()
    w.m.cut = True
    w.pass_time(2 * HOUR, every=60, errors=True)
    assert not w.over(sid)
    w.boxes["i1"].cut = False
    w.pass_time(300, errors=True)
    if ends:
        w.finish_runs()
        assert w.run_out(sid, errors=True)["state"] == "done" and w.here("t1/extra.bin").exists()
    assert ends or not w.over(sid) and w.m.running


@pytest.mark.parametrize("lost", [True, False])
def test_a_machine_that_is_silent_now_and_then_keeps_its_half_hour(w, lost):
    """Nothing can begin there (its WebUI is down), and each look that fails would give it another 30 minutes."""
    sid = w.send()
    w.until(lambda: w.boxes)
    if lost:
        box = answer_lost(w)
        w.until(lambda: box.cut, errors=True)
        box.jobs, box.running, box.begun, box.cut = {}, None, [], False
    else:  # (it waits in the machine's own queue)
        box = w.m
        paused_there(w)
        w.until(lambda: w.step_of(sid) == "run")
    box.webui = False
    began, n = w.cloud.t, 0
    while not w.over(sid) and w.cloud.t - began < 3 * HOUR:
        n += 1
        box.cut = n % 15 < 2
        w.tick(errors=True)
    box.cut = False
    view = w.view(sid)
    assert view["state"] == "failed" and "did not start" in view["error"] and w.cloud.t - began <= 1800 + 900
    assert len(alerts(w)) == 1 and w.cleared()


@pytest.mark.parametrize("how", ["sending", "began", "silent", "answered", "long ago", "hangs"])
def test_a_run_that_begins_in_the_last_moment_is_not_ended(w, how):
    """The Fleet sends it while its half hour ends, and the last look at the machine is some seconds old."""
    sid = w.send()
    w.until(lambda: w.fleet.read()["queue"]["waiting"])
    s, iid = w.mgr._raw(sid), w.rental()["id"]
    w.mgr._stuck(s, "start", "it waits in the queue on this PC")
    w.mgr._clocks[sid]["spent"] = 1900.0
    with w.fleet.edit() as st:
        (entry,) = st["queue"]["waiting"]
        if how in ("sending", "hangs"):
            st["queue"]["waiting"].remove(entry)
            st["queue"]["active"].append({**entry, "sent_to": iid})
            st["instances"][iid]["dispatching"] = {"entry": sid, "since": w.cloud.t - (1200 if how == "hangs" else 5)}
        if how == "silent":
            entry.update(uncertain=iid, uncertain_at=w.cloud.t)
    if how == "began":
        w.m.run("t1")
    if how == "silent":
        w.m.cut = True
    real = w.mgr._look

    def look(iid, fresh=False):
        """The machine begins it right after it was asked, and the Fleet has its answer first. (Or it is in its paused queue.)"""
        snap = real(iid, fresh)
        if fresh and how in ("answered", "long ago"):
            line = {"id": sid, "job": "t1", "state": "running", "time": w.cloud.t - (1700 if how == "long ago" else 0)}
            with w.fleet.edit() as st:
                st["queue"].update(waiting=[], recent=[line])
        return snap

    w.mgr._look = look
    ended = w.mgr._stuck(w.mgr._raw(sid), "start", "it waits in the queue on this PC")
    assert ended is (how in ("hangs", "long ago")) and w.over(sid) is ended
    left = w.fleet.read()["queue"]
    assert ended or len(left["waiting"] + left["active"] + left["recent"]) == 1


def test_a_sleep_right_after_the_run_was_sent_ends_nothing(w):
    """The run trains for hours before this PC looks again, and at the first look its network is not up yet."""
    sid = w.send()
    w.until(lambda: w.boxes and w.m.running)
    assert not w.fleet.runs()
    w.cloud.sleep(3 * HOUR)
    w.m.cut = True
    w.pass_time(60, errors=True)
    w.m.cut = False
    w.until(lambda: w.view(sid)["state"] == "running", errors=True)
    w.finish_runs()
    assert w.run_out(sid, errors=True)["state"] == "done"


def test_a_machine_out_of_reach_while_its_run_goes_on_is_said_and_not_ended(w):
    """The run may be fine: the user decides, and the spending limit holds."""
    sid = w.training()
    w.m.cut = True
    w.pass_time(3 * HOUR, every=60)
    (alert,) = alerts(w)
    assert "does not answer" in alert and "$5.00" in alert and not w.over(sid) and tm.group(w.cloud)["rows"]
    assert any("does not answer" in t for t in w.view(sid)["warnings"])
    w.m.cut = False
    w.pass_time(120)
    assert not any("does not answer" in t for t in w.view(sid)["warnings"])
    w.finish_runs()
    assert w.run_out(sid)["state"] == "done" and w.cleared()


def test_after_a_silent_run_the_files_have_their_own_time(w, monkeypatch):
    """Three hours without an answer, then the run is over, and for a moment nothing can be saved here."""
    sid, full = w.training(), []
    full_disk(w, monkeypatch, full)
    w.m.cut = True
    w.pass_time(3 * HOUR, every=60)
    w.m.cut = False
    w.finish_runs()
    full.append(True)
    while w.fleet.runs()[0]["state"] == "running":
        w.cloud.sleep(15)
        w.fleet.step()
        w.fleet.drain()
    w.pass_time(120, errors=True)
    full.clear()
    assert w.run_out(sid, errors=True)["state"] == "done" and w.cleared()


def test_a_fleet_that_cannot_be_read_ends_no_run(w, monkeypatch):
    sid, real, bad = w.training(), w.fleet.runs, [True]

    def runs(*a, **kw):
        if bad:
            raise ss.rulz_fleet.StateDamaged("state.json cannot be read")
        return real(*a, **kw)

    monkeypatch.setattr(w.fleet, "runs", runs)
    beat, w.beat = w.beat, w.mgr.step
    w.pass_time(3 * HOUR, every=60, errors=True)
    assert not w.over(sid) and len(alerts(w)) == 1 and "cannot follow" in alerts(w)[0]
    bad.clear()
    w.beat = beat
    w.finish_runs()
    assert w.run_out(sid, errors=True)["state"] == "done"


def test_a_program_that_takes_over_again_reads_the_clock_from_the_file(w):
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    w.pass_time(300)
    w.mgr._clocks[sid]["spent"] = 7100.0
    w.mgr._recover()
    w.pass_time(60)
    assert w.mgr._clocks[sid]["spent"] < 600


def test_a_slow_check_takes_no_time_from_the_start(w):
    sid, jobs = w.send(), []
    w.until(lambda: w.step_of(sid) == "setup")
    w.mgr.executor = lambda iid, mark, func: jobs.append(func)
    w.until(lambda: jobs)
    w.pass_time(5000, every=60)
    assert w.step_of(sid) not in ("queue", "run") and not w.over(sid)
    w.mgr.executor = lambda iid, mark, func: func()
    jobs.pop()()
    w.m.webui = False
    w.pass_time(120)
    w.m.webui = True
    w.until(lambda: w.over(sid) or w.view(sid)["state"] == "running")
    assert not w.over(sid), w.view(sid)


def test_an_upload_that_hangs_is_given_up(w):
    sid = w.send()
    w.until(lambda: w.step_of(sid) == "setup")
    w.mgr.executor = lambda iid, mark, func: None  # (the worker never comes back)
    w.until(lambda: w.step_of(sid) in ("update", "files"))
    began = w.cloud.t
    view = w.run_out(sid, every=60)
    assert view["state"] == "failed" and "nothing moved" in view["error"]
    assert 7200 <= w.cloud.t - began <= 7200 + 600 + 300 and w.cleared()


def test_an_upload_to_the_bucket_gets_the_time_that_its_size_needs(w):
    """It says how far it is only after each batch of files, which can be all of them."""
    sid = w.send()
    w.until(lambda: w.step_of(sid) == "setup")
    w.mgr.executor = lambda iid, mark, func: None
    w.until(lambda: w.step_of(sid) == "files")
    files = [{"path": name, "bytes": size * 10**9} for name, size in (("a", 9), ("sent", 40), ("by ssh", 50))]
    w.mgr._plans[sid] = SimpleNamespace(files=files, total_bytes=200 * 10**9)  # (a: 4 hours at 5 Mbit/s)
    choices = {"a": {"how": "bucket"}, "sent": {"how": "bucket"}, "by ssh": {"how": "upload"}}
    w.mgr._mut(sid, lambda x: x.update(choices=choices, sent={"sent": "/there"}))
    w.mgr._note(sid, "big.safetensors: to the bucket", frac=0.0)
    began = w.cloud.t
    w.pass_time(4 * HOUR, every=60)
    assert not w.over(sid) and not alerts(w)
    view = w.run_out(sid, every=60)
    assert view["state"] == "failed" and w.cloud.t - began <= 7 * HOUR


@pytest.mark.parametrize("step", ["files", "datasets", "check"])
def test_an_outage_before_the_run_ends_nothing(w, step):
    """Its machine would be lost with everything that was sent there."""
    sid, real, seen = w.send(), getattr(ss.SaladSends, f"_w_{step}"), []

    def fails(s):
        seen.append(w.cloud.t)
        if len(seen) < 25:
            raise ss.rulz_send._Retry("ssh: connect refused")
        return real(w.mgr, s)

    setattr(w.mgr, f"_w_{step}", fails)
    w.until(lambda: w.over(sid) or w.view(sid)["state"] == "running")
    assert not w.over(sid) and len(seen) == 25 and min(b - a for a, b in zip(seen, seen[1:])) >= 30


@pytest.mark.parametrize(
    "error",
    [
        FilesError("Hugging Face could not be reached (URLError).", "hf"),
        FilesError("The download on the instance failed.", "remote"),
        FilesError("a.bin arrived changed twice (checksum differs).", "checksum"),
        SendError("sends.json could not be read"),
        ss.rulz_fleet.StateDamaged("state.json cannot be read"),
        RuntimeError("odd"),
    ],
    ids=lambda e: f"{type(e).__name__} {getattr(e, 'kind', '')}",
)
def test_an_error_that_can_pass_ends_no_upload(w, error):
    sid, real, seen = w.send(), ss.SaladSends._w_files, []

    def fails(s):
        seen.append(w.cloud.t)
        if len(seen) < 5:
            raise error
        return real(w.mgr, s)

    w.mgr._w_files = fails
    w.until(lambda: w.over(sid) or w.view(sid)["state"] == "running", errors=True)
    assert not w.over(sid) and len(seen) == 5


def test_a_file_of_this_pc_that_cannot_be_read_ends_the_send_at_once(w):
    sid = w.send()

    def fails(s):
        raise FilesError("Cannot read a.safetensors: Permission denied", "local")

    w.mgr._w_files = fails
    w.until(lambda: w.step_of(sid) == "files" or w.over(sid))
    began = w.cloud.t
    assert "Cannot read" in w.run_out(sid)["error"] and w.cloud.t - began <= 60 and w.cleared()


def upload(w, sid, seconds, reach, breaks=True):
    """A dataset goes up as one stream: a new try begins at its start."""
    for i in range(int(seconds // 60)):
        if w.over(sid):
            return
        w.mgr._note(sid, "anna: uploading", frac=reach * i * 60 / seconds)
        w.tick(60)
    if breaks:
        w.mgr._retry(sid, "the connection broke")
        w.tick(60)


def test_an_upload_that_broke_off_and_comes_again_is_going_on(w):
    sid = w.send()
    w.until(lambda: w.step_of(sid) == "setup")
    w.mgr.executor = lambda iid, mark, func: None
    w.until(lambda: w.step_of(sid) == "files")
    upload(w, sid, 3240, 0.8)
    upload(w, sid, 2700, 0.6)
    upload(w, sid, 4 * HOUR, 0.79, breaks=False)
    assert not w.over(sid) and not alerts(w)


def test_a_step_that_hung_and_fails_now_keeps_the_longer_time(w):
    sid = w.send()
    w.until(lambda: w.step_of(sid) == "setup")
    w.mgr.executor = lambda iid, mark, func: None
    w.until(lambda: w.step_of(sid) == "files")
    began = w.cloud.t
    w.pass_time(3600, every=60)
    while not w.over(sid):
        w.mgr._retry(sid, "the connection broke")
        w.tick(60)
    assert 7200 <= w.cloud.t - began <= 7200 + 600 + 300


def test_an_upload_that_breaks_off_again_and_again_is_given_up(w):
    sid = w.send()
    w.until(lambda: w.step_of(sid) == "setup")
    w.mgr.executor = lambda iid, mark, func: None
    w.until(lambda: w.step_of(sid) == "files")
    began = w.cloud.t
    while not w.over(sid) and w.cloud.t - began < 20 * HOUR:
        upload(w, sid, 1200, 0.5)
    assert w.over(sid) and w.cloud.t - began <= 6 * 1300 + 600 + 7200 + 1300


def test_a_step_that_keeps_failing_on_a_machine_that_answers_is_given_up(w):
    sid, tried = w.send(), []

    def fails(s):
        w.mgr._note(sid, "t.safetensors: uploading", frac=0.3)
        tried.append("x")
        raise ss.rulz_send._Retry(f"no route to that file {''.join(tried)}")  # (each time in other words)

    w.mgr._w_datasets = fails
    w.until(lambda: w.step_of(sid) == "datasets")
    began = w.cloud.t
    view = w.run_out(sid)
    assert view["state"] == "failed" and "no route to that file" in view["error"]
    assert 1800 <= w.cloud.t - began <= 600 + 1800 + 300 and w.cleared()


def test_a_run_that_started_and_was_not_seen_yet_is_not_ended_by_silence(w):
    sid = w.send()
    w.until(lambda: w.boxes and w.m.running)
    assert not w.fleet.runs()
    w.m.cut = True
    w.pass_time(2 * HOUR, every=60)
    assert not w.over(sid) and len(alerts(w)) == 1
    w.m.cut = False
    w.until(lambda: w.view(sid)["state"] == "running")
    w.finish_runs()
    assert w.run_out(sid)["state"] == "done"


def early_record(w):
    """The start's answer comes so late that the Fleet's look has seen the run first, and made a record that says nothing."""
    sid = w.send()
    w.until(lambda: w.boxes and w.m.running)
    iid = w.rental()["id"]
    with w.fleet.edit() as st:
        noted = st["instances"][iid].pop("pending")
    w.cloud.sleep(30)
    w.fleet.step()
    w.fleet.drain()
    (rec,) = w.fleet.runs()
    assert not rec.get("entry") and rec["state"] == "running"
    return sid, iid, noted


def test_a_run_that_was_seen_before_its_start_was_answered_is_the_sends(w):
    sid, iid, noted = early_record(w)
    with w.fleet.edit() as st:
        st["instances"][iid]["pending"] = noted
    w.until(lambda: w.view(sid)["state"] == "running")
    (rec,) = w.fleet.runs()
    assert rec["entry"] == sid and set(rec["download"].values()) == {"during"}
    assert not w.fleet.read()["instances"][iid].get("pending")
    w.finish_runs()
    assert w.run_out(sid)["state"] == "done" and w.here("t1/loras.bin").exists() and w.cleared()


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("answer", ["running", "queued"])
def test_the_files_of_a_run_that_nobody_noted_come_here(w, restart, answer):
    sid, iid, noted = early_record(w)
    with w.fleet.edit() as st:
        (line,) = st["queue"]["recent"]
        line["state"] = answer
    w.pass_time(3600, every=60)
    w.finish_runs()
    if restart:
        w.restart()
    view = w.run_out(sid)
    assert view["state"] == "done" and w.cleared()
    for name, data in w.boxes["i1"].out.items():
        assert w.here(name).read_bytes() == data, name


def test_the_files_of_a_run_come_here_when_nothing_of_it_was_noted_and_the_queue_is_broken(w):
    sid, iid, noted = early_record(w)

    def broken(s):
        raise ss.rulz_fleet.StateDamaged("state.json cannot be read")

    w.mgr._do_queue = broken
    w.mgr._mut(sid, lambda s: s.update(step="queue"))
    w.finish_runs()
    assert w.run_out(sid, errors=True)["state"] == "done" and w.here("t1/loras.bin").exists() and w.cleared()


def test_a_run_that_waits_there_without_a_webui_did_not_start(w):
    """Nobody can tell what is in its queue then."""
    sid = w.send()
    w.until(lambda: w.boxes)
    paused_there(w)
    w.until(lambda: w.step_of(sid) == "run")
    w.m.webui, w.m.queue_waiting = False, []
    view = w.run_out(sid)
    assert view["state"] == "failed" and "WebUI" in view["error"]


def test_one_list_without_the_machine_ends_no_silent_run(w):
    """The Fleet calls the run lost then. The money layer asks more than once before it says that a machine is gone."""
    sid = w.training()
    w.m.cut = True
    w.pass_time(300)
    (rec,) = w.fleet.runs()
    w.fleet.update_run(rec["key"], lambda r: r.update(state="lost"))
    w.pass_time(3 * HOUR, every=60)
    assert w.step_of(sid) == "run" and not w.over(sid) and len(alerts(w)) == 1
    w.m.cut = False
    w.until(lambda: w.fleet.runs()[0]["state"] == "running")
    w.finish_runs()
    assert w.run_out(sid)["state"] == "done"


def test_a_run_that_is_over_before_its_send_could_leave_the_queue_keeps_no_machine(w):
    sid, real, running = w.send(), w.mgr._do_queue, []

    def broken(s):
        running.append(w.m.running)
        if any(running):
            raise ss.rulz_fleet.StateDamaged("state.json cannot be read")
        real(s)

    w.mgr._do_queue = broken
    w.until(lambda: w.boxes and w.m.running, errors=True)
    w.pass_time(120, errors=True)
    assert w.step_of(sid) == "queue"
    w.finish_runs()
    began = w.cloud.t
    assert w.run_out(sid, errors=True)["state"] == "done" and w.cloud.t - began <= 1800 and w.cleared()


def test_waiting_in_two_queues_is_one_wait(w):
    sid = w.send()
    w.until(lambda: w.step_of(sid) == "check" or w.boxes and any("--dry-run" in c for c in w.m.calls))
    w.m.webui = False
    began = w.cloud.t
    w.pass_time(1200)
    paused_there(w)
    w.m.webui = True
    w.until(lambda: w.step_of(sid) == "run")
    assert w.run_out(sid)["state"] == "failed" and w.cloud.t - began <= 1800 + 400


def test_a_run_that_makes_no_step_any_more_is_said_and_not_ended(w):
    sid = w.training()
    for i in range(6):
        w.m.jobs["t1"]["step"] = 11 + i
        w.pass_time(1800, every=60)
    assert not alerts(w)
    w.pass_time(2 * HOUR, every=60)
    (alert,) = alerts(w)
    assert "no step" in alert and "$5.00" in alert and not w.over(sid)
    w.m.jobs["t1"]["step"] = 30
    w.pass_time(60)
    assert not w.view(sid)["warnings"]


def test_a_run_that_the_machine_called_queued_is_not_ended_by_silence(w):
    """It begins a moment later, and then nobody here can see it."""
    sid = w.send()
    w.until(lambda: w.boxes)
    box, real = w.m, w.m.answer

    def answer(args, config):
        done = real(args, config)
        if args[0] == "start" and "--dry-run" not in args:
            box.cut = True
            return 0, {"state": "queued"}, b""
        return done

    box.answer = answer
    w.until(lambda: box.running and w.step_of(sid) in ("queue", "run"), errors=True)
    w.pass_time(2 * HOUR, every=60, errors=True)
    assert not w.over(sid) and len(alerts(w)) == 1
    box.cut = False
    w.until(lambda: w.view(sid)["state"] == "running")
    w.finish_runs()
    assert w.run_out(sid)["state"] == "done"


def test_a_step_that_gets_done_at_the_very_end_of_its_time_is_done(w):
    sid = w.send()
    w.until(lambda: w.step_of(sid) == "setup")
    w.mgr.executor = lambda iid, mark, func: None
    w.until(lambda: w.step_of(sid) == "files")
    w.pass_time(1200, every=60)
    seen = w.mgr._raw(sid)
    w.mgr._clocks[sid]["spent"] = 8000.0
    w.mgr._advance(sid, "files", "3 file(s) on the instance")
    assert w.mgr._stuck(seen, "work", "nothing moved") is False and not w.over(sid)
    w.mgr.executor = lambda iid, mark, func: func()
    w.mgr._running.discard(sid)
    w.until(lambda: w.view(sid)["state"] == "running")


def test_a_step_that_gets_done_while_it_is_given_up_is_done(w, monkeypatch):
    """The worker is faster than the last look at the step, by a moment."""
    sid = w.send()
    w.until(lambda: w.step_of(sid) == "setup")
    w.mgr.executor = lambda iid, mark, func: None
    w.until(lambda: w.step_of(sid) == "files")
    w.pass_time(1200, every=60)
    seen, real = w.mgr._raw(sid), w.mgr._fail
    w.mgr._clocks[sid]["spent"] = 8000.0

    def fail(*args, **kwargs):
        w.mgr._advance(sid, "files", "3 file(s) on the instance")
        return real(*args, **kwargs)

    monkeypatch.setattr(w.mgr, "_fail", fail)
    assert w.mgr._stuck(seen, "work", "nothing moved") is False
    assert not w.over(sid) and tm.group(w.cloud)["rows"] and w.rental()["want"] == "run"
    monkeypatch.setattr(w.mgr, "_fail", real)
    assert w.mgr._stuck(w.mgr._raw(sid), "work", "nothing moved") is False  # (a new step has a new clock)


def test_a_step_that_got_done_is_not_given_up_when_nothing_can_be_saved_either(w, monkeypatch):
    sid = w.training()

    def edit():
        raise OSError("sends.json is locked")

    monkeypatch.setattr(w.mgr, "_edit", edit)
    with pytest.raises(OSError):
        w.mgr._fail(sid, "nothing moved", only=lambda s: s["step"] == "files")
    assert tm.group(w.cloud)["rows"] and w.rental()["want"] == "run"


def test_the_end_of_a_run_that_the_fleet_does_not_see_is_seen(w):
    """The Fleet's loop is dead, or the machine is switched off there: its record stays at "running"."""
    sid = w.training()
    w.fleet.step = lambda *a, **kw: None
    w.finish_runs()
    began = w.cloud.t
    view = w.run_out(sid)
    assert view["state"] == "done" and w.here("t1/extra.bin").exists() and w.cloud.t - began <= 1800 and w.cleared()


# ---------------------------------------------------------------- something else is left on the machine


def test_only_its_own_send_puts_a_run_on_a_machine(w):
    w.training()
    iid = w.rental()["id"]
    with pytest.raises(Refused, match="machine of its own"):
        w.fleet.enqueue("t2", w.config(), instance=iid)
    with pytest.raises(Refused, match="SaladCloud"):
        w.fleet.continue_run(w.fleet.runs()[0]["key"])
    assert not w.fleet.read()["queue"]["waiting"]


def test_a_test_that_was_begun_by_hand_during_the_last_comparison_is_not_ended(w):
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    w.pass_time(120)
    w.mgr._clocks[sid]["spent"], w.m.tests = 7300.0, 1
    assert w.mgr._stuck(w.mgr._raw(sid), "files", "extra.bin is missing") is False
    w.m.tests = 0
    w.mgr._clocks[sid] = None
    w.broken = set()
    assert w.run_out(sid)["state"] == "done" and w.here("t1/extra.bin").exists()


@pytest.mark.parametrize("restart", [False, True])
def test_a_run_that_was_begun_by_hand_is_not_ended_by_silence(w, restart):
    """As the send's own run: it is said, and the user decides."""
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    w.m.run("mine")
    w.pass_time(300)
    assert "something else runs" in w.mgr._raw(sid)["steps"]["after"]["text"]
    box = w.m
    box.cut = True
    if restart:
        w.restart()
    w.pass_time(3 * HOUR, every=60, errors=True)
    assert not w.over(sid) and "another run" in alerts(w)[-1] and "stopped at" not in alerts(w)[-1]
    box.cut, w.broken = False, set()
    w.pass_time(120, errors=True)
    w.finish_runs()
    assert w.run_out(sid, errors=True)["state"] == "done" and w.here("mine/extra.bin").exists() and w.cleared()
    assert not w.mgr._raw(sid).get("used")


@pytest.mark.parametrize("when", ["failed", "hangs"])
def test_a_run_that_was_begun_by_hand_during_the_last_comparison_is_not_ended(w, when):
    """The time for the files is over in the very moment in which somebody uses the machine again."""
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    w.pass_time(120)
    real = w.mgr._prove

    def prove(*args, **kwargs):
        files = real(*args, **kwargs)
        w.mgr._prove = real
        w.m.run("mine")
        w.fleet.step = lambda *a, **kw: None  # (the Fleet has not looked yet, and nothing of this run is here)
        w.mgr._clocks[sid]["spent"] = 7300.0
        return files

    w.mgr._prove = prove
    if when == "hangs":  # (its worker does not come back)
        w.mgr.executor = lambda iid, mark, func: (prove(iid, every=True), None)[1]
    w.until(lambda: w.m.running)
    w.mgr.executor = lambda iid, mark, func: func()
    w.pass_time(2 * HOUR, every=60, errors=True)
    assert not w.over(sid) and w.m.running == "mine"
    del w.fleet.step
    assert "something else runs" in w.mgr._raw(sid)["steps"]["after"]["text"]
    w.broken = set()
    w.finish_runs()
    assert w.run_out(sid, errors=True)["state"] == "done" and w.here("mine/extra.bin").exists() and w.cleared()


def test_an_entry_of_somebody_else_keeps_no_idle_machine(w):
    sid = w.training()
    with w.fleet.edit() as st:
        st["queue"]["waiting"].append({"id": "old", "job": "t9", "instance": w.rental()["id"]})
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    began = w.cloud.t
    view = w.run_out(sid)
    assert w.cloud.t - began <= 300 and view["state"] == "done" and w.here("t1/extra.bin").exists() and w.cleared()


def test_a_run_left_in_the_machines_paused_queue_keeps_no_idle_machine(w):
    sid = w.training()
    w.finish_runs()
    w.m.queue_waiting = [{"job": "t1"}]
    began = w.cloud.t
    view = w.run_out(sid)
    assert 600 <= w.cloud.t - began <= 1500 and view["state"] == "done" and w.here("t1/extra.bin").exists() and w.cleared()


# ---------------------------------------------------------------- records that are lost, or cannot be read or written


def test_a_lost_record_and_no_answer_from_saladcloud_is_tried_until_it_works(w):
    sid = w.training()
    (w.home / "rentals.json").unlink()
    w.cloud.off = True
    w.until(lambda: w.over(sid), errors=True)
    w.pass_time(600, errors=True)
    assert tm.group(w.cloud)["rows"] and len([a for a in alerts(w) if "rentals.json" not in a]) == 1
    w.restart()
    w.cloud.off = False
    assert w.cleared()


def test_a_lost_record_of_a_group_that_is_not_there_is_said_once_and_left(w):
    """It may be in another project than the one in the settings: only the user can look there."""
    sid = w.training()
    (w.home / "rentals.json").unlink()
    w.cloud.groups.clear()
    w.until(lambda: w.over(sid), errors=True)
    w.pass_time(60, errors=True)
    w.mgr.errors.clear()
    w.pass_time(300)
    (alert,) = alerts(w)
    assert "project" in alert and "check there" in alert


def test_a_cancel_that_did_not_get_through_is_tried_until_it_works(w):
    sid = w.send()
    w.until(lambda: w.step_of(sid) == "setup")
    (w.home / "rentals.json").unlink()
    w.cloud.off = True
    w.mgr.cancel(sid)
    w.pass_time(120, errors=True)
    w.cloud.off = False
    assert w.cleared()


def test_a_send_that_fails_ends_its_machine_also_when_the_record_cannot_be_read(w):
    sid = w.training()
    (w.home / "rentals.json").write_text("{")
    w.mgr._fail(sid, "something")
    assert not tm.group(w.cloud)["rows"] and ts.events(w, "send_failed")


def test_a_record_that_stays_unreadable_is_said_once(w):
    sid = w.training()
    kept = (w.home / "rentals.json").read_text()
    (w.home / "rentals.json").write_text("{")
    w.pass_time(45, errors=True)
    assert not alerts(w)  # (a moment is nothing: a virus scan holds the file)
    w.pass_time(900, errors=True)
    (alert,) = alerts(w)
    assert "rentals.json" in alert and "limit" in alert and not any("Internal" in t for t in w.view(sid)["warnings"])
    (w.home / "rentals.json").write_text(kept)
    w.pass_time(60, errors=True)
    assert not w.view(sid)["warnings"]


def test_a_record_that_cannot_be_read_for_a_moment_ends_no_upload(w, monkeypatch):
    sid = w.send()
    w.until(lambda: w.step_of(sid) == "setup")
    real, bad = w.mgr._w_files, []

    def unreadable(s):
        kept, now = w.market.rentals, w.market.rentals
        bad.append(now)

        def broken():
            raise MarketError("rentals.json could not be read", "state")

        w.market.rentals = broken
        try:
            real(s)
        finally:
            w.market.rentals = kept

    monkeypatch.setattr(w.mgr, "_w_files", unreadable)
    w.until(lambda: w.over(sid) or w.view(sid)["state"] == "running", errors=True)
    assert bad and not w.over(sid), w.view(sid)


def full_disk(w, monkeypatch, on):
    """This PC's disk is full: nothing of the sends can be saved."""
    real = ss.SaladSends._write_file

    def write(self, data):
        if on:
            raise OSError("no space left on device")
        real(self, data)

    monkeypatch.setattr(ss.SaladSends, "_write_file", write)


def test_a_full_disk_here_does_not_keep_the_machine(w, monkeypatch):
    sid, on = w.training(), []
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    full_disk(w, monkeypatch, on)
    on.append(True)
    began = w.cloud.t
    w.until(lambda: not tm.group(w.cloud)["rows"] if w.cloud.groups else True, limit=800, errors=True)
    assert 7200 <= w.cloud.t - began <= 7200 + 400
    on.clear()
    assert w.run_out(sid, errors=True)["state"] == "failed" and w.cleared()


def test_a_run_whose_end_cannot_be_written_down_keeps_no_machine(w, monkeypatch):
    """The disk here is full from the middle of the run on, so the send never gets to its next step."""
    w.training()
    full_disk(w, monkeypatch, [True])
    w.finish_runs()
    began = w.cloud.t
    w.until(lambda: not tm.group(w.cloud)["rows"], limit=800, errors=True)
    assert 7200 <= w.cloud.t - began <= 7200 + 400


@pytest.mark.parametrize("answered", [True, False])
def test_an_idle_machine_that_answers_is_not_paid_for_while_nothing_can_be_saved(w, monkeypatch, answered):
    """The disk is full from before the start on, so the send stays at "queue". The run is over, or never began."""
    sid = w.send()
    w.until(lambda: w.fleet.read()["queue"]["waiting"])
    if answered:
        full_disk(w, monkeypatch, [True])
        w.until(lambda: w.m.running, errors=True)
        w.pass_time(120, errors=True)
        w.finish_runs()
    else:
        box = answer_lost(w)
        w.until(lambda: box.cut, errors=True)
        full_disk(w, monkeypatch, [True])
        box.jobs, box.running, box.begun, box.webui, box.cut = {}, None, [], False, False
    began = w.cloud.t
    assert w.step_of(sid) == "queue"
    w.until(lambda: not tm.group(w.cloud)["rows"], limit=800, errors=True)
    assert w.cloud.t - began <= 7200 + 400


@pytest.mark.parametrize("since", ["training", "start"])
def test_a_disk_that_takes_no_file_at_all_keeps_no_machine(w, monkeypatch, since):
    if since == "training":
        w.training()
    else:  # (full in the moment after the Fleet noted that the machine took the run)
        w.send()
        w.until(lambda: w.fleet.read()["queue"]["waiting"])
        while not w.fleet.read()["queue"]["recent"]:
            w.cloud.sleep(15)
            w.fleet.step()
            w.fleet.drain()
        w.fleet.bak_file.write_text("{}")
    full_disk(w, monkeypatch, [True])

    def full(*a, **kw):
        raise OSError("no space left on device")

    monkeypatch.setattr(w.fleet, "_write_json", full)
    monkeypatch.setattr(rulz_salad_market, "_save_json", full)
    w.finish_runs()
    began = w.cloud.t

    def beat():
        with contextlib.suppress(OSError):
            w.fleet.step()
        w.mgr.step()

    w.beat = beat
    w.until(lambda: not tm.group(w.cloud)["rows"], limit=900, errors=True)
    assert 7200 <= w.cloud.t - began <= 7200 + 600 + 900


def test_an_alert_that_could_not_be_written_comes_later(w, monkeypatch):
    sid, real, bad = w.training(), w.mgr._event, []
    w.m.cut = True

    def event(kind, **fields):
        if len(bad) < 3 and kind == "send_alert":
            bad.append(kind)
            raise OSError("no space left on device")
        real(kind, **fields)

    monkeypatch.setattr(w.mgr, "_event", event)
    w.pass_time(1500, errors=True)
    assert len(bad) == 3 and len(alerts(w)) == 1 and not w.over(sid)


def test_a_machine_that_is_not_stopped_yet_is_kept_in_mind_whatever_fails(w, monkeypatch):
    sid = w.training()
    (w.home / "rentals.json").unlink()
    w.cloud.off = True

    def event(kind, **fields):
        raise OSError("no space left on device")

    monkeypatch.setattr(w.mgr, "_event", event)
    with contextlib.suppress(OSError):
        w.mgr._fail(sid, "something")
    assert w.mgr._raw(sid)["unended"]
    monkeypatch.undo()
    monkeypatch.setattr(os, "fsync", lambda fd: None)
    with pytest.raises(SendError, match="not stopped"):
        w.mgr.dismiss(sid)
    w.restart()
    w.cloud.off = False
    assert w.cleared()
    w.mgr.dismiss(sid)
    assert not w.mgr.sends()


def test_a_folder_that_is_away_for_a_moment_starts_no_clock_anew(w):
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    began, real = w.cloud.t, w.mgr._here
    w.pass_time(3 * HOUR / 2)
    w.mgr._here = lambda s: (0, 0)
    w.pass_time(700)
    w.mgr._here = real
    assert w.run_out(sid)["state"] == "failed" and w.cloud.t - began <= 7200 + 400


def test_a_clock_of_this_pc_that_is_set_back_keeps_no_machine(w):
    sid, seen, money = w.training(), [], w.mgr.money
    w.finish_runs()
    w.m.queue_waiting = [{"job": "t1"}]  # (so the end waits until the machine was idle for 10 minutes)
    w.until(lambda: w.step_of(sid) == "after")
    w.pass_time(60)
    w.mgr.now = w.fleet.now = lambda: w.cloud.t - 9 * HOUR
    w.mgr.money = lambda: seen.append(1) or money()
    began = w.cloud.t
    assert w.run_out(sid)["state"] == "done" and w.cloud.t - began <= 1500 and len(seen) > 5


def test_an_upload_that_hangs_is_given_up_also_when_the_clock_is_set_back(w):
    sid = w.send()
    w.until(lambda: w.step_of(sid) == "setup")
    w.mgr.executor = lambda iid, mark, func: None
    w.until(lambda: w.step_of(sid) == "files")
    w.pass_time(300)
    w.mgr.now = w.fleet.now = lambda: w.cloud.t - 9 * HOUR
    began = w.cloud.t
    assert w.run_out(sid, every=60)["state"] == "failed" and w.cloud.t - began <= 7200 + 600 + 300


def test_a_slow_loop_still_gets_to_the_end(w):
    """Several silent machines: one round of looks takes minutes."""
    sid = w.training()
    w.finish_runs()
    assert w.run_out(sid, every=200, limit=60)["state"] == "done"


def test_a_slow_loop_makes_no_clock_slower(w):
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    began = w.cloud.t
    assert w.run_out(sid, every=200)["state"] == "failed" and w.cloud.t - began <= 7200 + 1200


def unreadable_sends(w):
    """sends.json and its last good copy. Gives what puts them back."""
    names = [w.home / name for name in ("sends.json", "sends.json.bak") if (w.home / name).exists()]
    kept = [(path, path.read_bytes()) for path in names]
    for path, _ in kept:
        path.write_text("{")
    beat = w.beat

    def quietly():
        with contextlib.suppress(SendError):
            beat()

    w.beat = quietly

    def back():
        w.beat = beat
        for path, data in kept:
            path.write_bytes(data)

    return back


def test_sends_that_are_unreadable_for_a_while_lose_nothing(w):
    sid = w.training()
    back = unreadable_sends(w)
    w.finish_runs()
    w.pass_time(3600, every=60, errors=True)
    (alert,) = alerts(w)
    assert "sends.json" in alert and "2 hours" in alert
    back()
    assert w.run_out(sid, errors=True)["state"] == "done" and w.here("t1/extra.bin").exists() and w.cleared()


def test_one_long_gap_is_no_two_hours_of_unreadable_sends(w):
    """The PC slept, and at the first look its file cannot be read for a moment."""
    sid = w.training()
    w.finish_runs()
    back = unreadable_sends(w)
    w.pass_time(120, errors=True)
    w.cloud.sleep(3 * HOUR)
    w.pass_time(300, errors=True)
    assert tm.group(w.cloud)["rows"]
    back()
    assert w.run_out(sid, errors=True)["state"] == "done" and w.here("t1/extra.bin").exists()


def test_sends_that_stay_unreadable_keep_no_idle_machine(w):
    w.training()
    unreadable_sends(w)
    w.pass_time(3 * HOUR, every=60, errors=True)
    assert tm.group(w.cloud)["rows"]  # (its run goes on)
    w.finish_runs()
    w.pass_time(600, every=60, errors=True)
    assert len(alerts(w)) == 2 and w.cleared()


def test_the_two_hours_of_unreadable_sends_go_on_after_a_restart(w):
    w.training()
    w.finish_runs()
    unreadable_sends(w)
    for _ in range(3):
        w.pass_time(2400, every=60, errors=True)
        assert tm.group(w.cloud)["rows"]
        w.restart()
    w.pass_time(600, every=60, errors=True)
    assert w.cleared()


def test_an_app_that_ends_every_minute_does_not_pay_for_ever(w):
    w.training()
    w.finish_runs()
    unreadable_sends(w)
    for _ in range(200):
        w.pass_time(50, every=10, errors=True)
        w.restart()
    assert w.cleared()


def test_time_without_the_app_is_none_of_the_two_hours(w):
    """The user could not know of it, and neither could the app try again."""
    sid = w.training()
    w.finish_runs()
    back = unreadable_sends(w)
    w.pass_time(300, every=60, errors=True)
    w.cloud.sleep(5 * HOUR)
    w.restart()
    w.pass_time(1200, every=60, errors=True)
    assert tm.group(w.cloud)["rows"]
    back()
    assert w.run_out(sid, errors=True)["state"] == "done" and w.here("t1/extra.bin").exists()


def test_each_time_of_unreadable_sends_has_its_own_two_hours(w):
    sid = w.training()
    for _ in range(3):
        back = unreadable_sends(w)
        w.pass_time(5400, every=60, errors=True)
        back()
        w.pass_time(120, errors=True)
        w.restart()
    assert not w.over(sid) and not list(w.home.glob("*unread*"))
    w.finish_runs()
    assert w.run_out(sid, errors=True)["state"] == "done"


def test_no_time_counts_while_nobody_can_ask_saladcloud(w):
    """rentals.json cannot be read, so SaladCloud is not asked, and this PC is offline too."""
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    w.pass_time(300)
    kept = (w.home / "rentals.json").read_text()
    (w.home / "rentals.json").write_text("{")
    w.cloud.off = w.boxes["i1"].cut = True
    w.pass_time(3 * HOUR, every=60, errors=True)
    (w.home / "rentals.json").write_text(kept)
    w.cloud.off = w.boxes["i1"].cut = False
    w.broken = set()
    assert w.run_out(sid, errors=True)["state"] == "done" and w.here("t1/extra.bin").exists() and w.cleared()


def test_a_clock_begins_with_an_answer_that_came_after_it(w):
    """The last answer of SaladCloud may be from long before (the rentals' file was away, and this PC offline), and its clock is
    not this PC's."""
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.mgr._clock(w.mgr._raw(sid)))
    stuck, s, iid = w.mgr._clocks[sid], w.mgr._raw(sid), w.rental()["id"]
    stuck.update(at=None, spent=0.0)
    w.mgr._count(s)
    w.mgr._count(s)
    for later, spent in ((3600, 0), (3600, 0), (3610, 10), (3610, 10), (3640, 40), (9000, 340)):
        w.market.answered[iid] = w.cloud.t + later
        w.mgr._count(s)
        assert stuck["spent"] == spent, later


def test_the_clock_from_before_a_silence_goes_on_after_it(w):
    """Without the time of the silence, and it is said again when something else was said meanwhile."""
    sid = w.send()
    w.until(lambda: w.step_of(sid) == "queue")
    s, iid = w.mgr._raw(sid), w.rental()["id"]

    def spend(seconds, kind):
        w.mgr._stuck(s, kind, "why")
        for _ in range(seconds // 100 + 2):
            w.market.answered[iid] = w.market.answered.get(iid, w.cloud.t) + 100
            w.mgr._count(s)
        return w.mgr._clocks[sid]

    clock = spend(700, "start")
    spent = clock["spent"]
    assert 700 <= spent <= 900 and clock["said"] and len(alerts(w)) == 1
    assert spend(100, "run")["spent"] <= 300
    w.market.answered[iid] += 200
    w.mgr._stuck(s, "start", "why")
    w.mgr._count(s)
    w.mgr._count(s)
    assert w.mgr._clocks[sid]["spent"] == spent and w.mgr._clocks[sid]["said"] and len(alerts(w)) == 1
    assert spend(800, "run")["said"] and len(alerts(w)) == 2
    w.mgr._stuck(s, "start", "why")
    assert w.mgr._clocks[sid]["spent"] == spent and not w.mgr._clocks[sid]["said"]
    w.mgr._count(s)
    assert "does not go on" in alerts(w)[-1] and len(alerts(w)) == 3


def test_time_without_the_app_is_on_no_clock(w):
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    w.pass_time(300)
    spent = w.mgr._clocks[sid]["spent"]
    for _ in range(5):
        w.cloud.sleep(HOUR)
        w.restart()
        w.tick(errors=True)
        w.tick(errors=True)
    assert 0 < w.mgr._clock(w.mgr._raw(sid))["spent"] <= spent + 5 * 30


def test_short_times_without_the_rentals_file_do_not_add_up(w):
    """Each gap is as long as the app could not try anything."""
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    w.pass_time(60)
    spent = w.mgr._clocks[sid]["spent"]
    for _ in range(4):
        kept = (w.home / "rentals.json").read_text()
        (w.home / "rentals.json").write_text("{")
        w.pass_time(600, every=60, errors=True)
        (w.home / "rentals.json").write_text(kept)
        w.pass_time(60, errors=True)
    assert not w.over(sid) and w.mgr._clocks[sid]["spent"] - spent <= 4 * 60 + 60


def test_a_clock_of_this_pc_that_is_set_back_holds_up_no_try(w):
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    w.pass_time(60)
    w.mgr._clocks[sid]["next"] += 9 * HOUR
    w.broken = set()
    began = w.cloud.t
    assert w.run_out(sid)["state"] == "done" and w.cloud.t - began < 300


def test_copies_of_changed_files_are_no_sign_that_files_come(w):
    sid = w.training()
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")
    s = w.mgr._raw(sid)
    before = w.mgr._here(s)
    w.here("t1/logs.bin.pc-copy-1").write_bytes(b"x" * 50)
    assert w.mgr._here(s) == before and before[0]
    part = w.here("t1") / ".rulz_partial-1-0123abcd"
    part.mkdir()
    (part / "big.bin").write_bytes(b"x" * 9)
    assert w.mgr._here(s) == (before[0], before[1] + 9)


def test_a_send_whose_end_cannot_be_saved_ends_its_machine(w, monkeypatch):
    sid = w.training()
    full_disk(w, monkeypatch, [True])
    with pytest.raises(OSError):
        w.mgr._fail(sid, "something")
    assert not tm.group(w.cloud)["rows"]


def test_files_that_filled_the_disk_and_are_all_here_end_it_well(w, monkeypatch):
    sid, on = w.training(), []
    full_disk(w, monkeypatch, on)
    real = w.mgr._unchanged

    def unchanged(*args):
        on.append(True)
        return real(*args)

    monkeypatch.setattr(w.mgr, "_unchanged", unchanged)
    w.finish_runs()
    w.until(lambda: w.cloud.groups and not tm.group(w.cloud)["rows"], errors=True)
    monkeypatch.setattr(w.mgr, "_unchanged", real)
    on.clear()
    assert w.run_out(sid, errors=True)["state"] == "done" and w.cleared()


def test_a_folder_that_cannot_be_read_keeps_no_machine(w, monkeypatch):
    sid = w.training()
    w.broken = {"t1/extra.bin"}
    w.finish_runs()
    w.until(lambda: w.step_of(sid) == "after")

    def gone(*a, **kw):
        raise PermissionError("the network share is gone")

    monkeypatch.setattr(w.fleet, "pull_folder", gone)
    view = w.run_out(sid, errors=True)
    assert view["state"] == "failed" and w.cleared()


def test_one_send_in_trouble_keeps_no_other_from_its_end(w, monkeypatch):
    first = w.training()
    second = w.mgr.create("t2", w.config(), w.root, rent={"offer": ORDER})["id"]
    w.until(lambda: w.view(second)["state"] == "running")
    real = w.mgr._after_facts

    def facts(iid, group, others, action, need=0.0):
        if group and group[0]["id"] == first:
            raise RuntimeError("a bug")
        return real(iid, group, others, action, need)

    monkeypatch.setattr(w.mgr, "_after_facts", facts)
    w.finish_runs()
    assert w.run_out(second, errors=True)["state"] == "done"
    assert w.run_out(first, errors=True)["state"] == "failed" and w.cleared()


def test_one_rental_in_trouble_keeps_no_other_from_its_end(w, monkeypatch):
    first = w.training()
    second = w.mgr.create("t2", w.config(), w.root, rent={"offer": ORDER})["id"]
    w.until(lambda: w.view(second)["state"] == "running")
    iid, real = w.view(first)["instance"], w.mgr._end

    def end(which):
        if which == iid:
            raise RuntimeError("a bug")
        return real(which)

    monkeypatch.setattr(w.mgr, "_end", end)
    for sid in (first, second):
        w.mgr._mut(sid, lambda s: s.update(state="failed"))
    w.pass_time(120, errors=True)
    assert [name for name, g in w.cloud.groups.items() if g["rows"]] == [iid.partition(":")[2]]


def test_a_rental_that_was_left_alone_is_left_alone(w, monkeypatch):
    sid = w.training()
    w.market._put(w.market._record(w.rental()["id"]), want="stop", state="gone")
    asked = []
    monkeypatch.setattr(w.market, "destroy", asked.append)
    w.mgr._mut(sid, lambda s: s.update(state="failed"))
    w.pass_time(60)
    assert not asked


def test_a_silent_machine_without_a_send_holds_up_no_rental(w):
    """Its look can take minutes: a worker's, not the loop's that keeps the limits."""
    sid, jobs = w.training(), []
    w.mgr._drop(sid)
    w.mgr.executor = lambda iid, mark, func: jobs.append((mark, func))
    calls = len(w.m.calls)
    w.mgr.money()
    assert len(w.m.calls) == calls and [mark for mark, _ in jobs] == [("look", w.rental()["id"])]
    w.mgr.money()  # (it is asked for once in a while, not at each look)
    assert len(jobs) <= 2
    w.finish_runs()
    w.mgr.executor = lambda iid, mark, func: func()
    assert w.cleared()


def test_a_comparison_that_never_ends_blocks_no_end(w):
    """The worker is still busy with the hung one, so no new comparison can begin."""
    sid, jobs = w.training(), []

    def executor(iid, mark, func):
        if jobs:
            return False
        jobs.append(func)

    w.mgr.executor = executor
    w.finish_runs()
    w.until(lambda: jobs)
    began = w.cloud.t
    view = w.run_out(sid, every=60)
    assert view["state"] == "failed" and "hangs" in view["error"] and w.cloud.t - began < 4 * HOUR and w.cleared()


# ---------------------------------------------------------------- apart from vast.ai


def test_nothing_is_taken_from_google_drive(w, monkeypatch):
    """SaladCloud has no list of what is there: a dataset goes up from this PC."""
    asked, real = [], ss.rulz_send.rulz_plan.plan_send

    def plan(*args, **kwargs):
        asked.append(kwargs.get("drive"))
        return real(*args, **kwargs)

    monkeypatch.setattr(ss.rulz_send.rulz_plan, "plan_send", plan)
    sid = w.training()
    w.mgr._plans.clear()
    w.mgr._plan(w.mgr._raw(sid))
    w.mgr.preview(w.config(), w.root)
    assert asked and set(asked) == {False}


def test_the_folder_of_vast_ai_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(rulz_remote, "STATE", tmp_path / "vast")
    with pytest.raises(SendError, match="vast.ai"):
        ss.SaladSends(tmp_path / "vast")
    monkeypatch.setattr(rulz_salad, "HOME", tmp_path / "salad")
    assert ss.SaladFleet(None, tm.market(tm.Cloud(), tmp_path)).home == tmp_path / "salad" / "fleet"


def test_no_test_uses_the_real_folder():
    assert rulz_salad.HOME != Path.home() / ".rulz_salad"


# ---------------------------------------------------------------- anything can happen


@pytest.mark.parametrize("seed", range(12))
def test_whatever_goes_wrong_nothing_is_left_running_and_done_means_here(tmp_path, monkeypatch, seed):
    w, dice, full, over_at = SaladWorld(tmp_path), random.Random(seed), [], None
    full_disk(w, monkeypatch, full)
    sid = w.send(dollars=1.0)
    w.beat()
    unreadable, kept = 0, ""
    if dice.random() < 0.5:  # (the answer of the start is lost, and maybe the machine is silent for long then)
        w.until(lambda: w.boxes or w.over(sid), errors=True)
        box, silent = answer_lost(w), dice.choice([0, 0, HOUR, 3 * HOUR])
        w.until(lambda: box.cut or w.over(sid), errors=True)
        w.pass_time(silent, every=60, errors=True)
        w.mgr.errors.clear()
    for _ in range(600):
        for box in w.boxes.values():
            if box.running and dice.random() < 0.02:
                box.finish(dice.choice(["done", "done", "error"]))
                over_at = w.cloud.t
            box.cut = dice.random() < 0.15
            box.webui = dice.random() > 0.03
        w.broken = {"t1/extra.bin"} if dice.random() < 0.2 else set()
        w.cloud.off = dice.random() < 0.05
        full[:] = [True] * (dice.random() < 0.03)
        if not unreadable and dice.random() < 0.01:
            unreadable, kept = 3, (w.home / "rentals.json").read_text()
            (w.home / "rentals.json").write_text("{")
        elif unreadable:
            unreadable -= 1
            if not unreadable:
                (w.home / "rentals.json").write_text(kept)
        what = dice.random()
        if what < 0.02:
            w.restart()
        elif what < 0.025 and any(g["rows"] for g in w.cloud.groups.values()):
            w.cloud.machine(next(iter(w.cloud.groups.values())))
        elif what < 0.03 and not w.over(sid) and not full and w.step_of(sid) not in ("run", "download", "after", "queue"):
            w.mgr.cancel(sid)
        elif what < 0.035:
            w.cloud.sleep(3 * HOUR)
        w.tick(dice.choice([15, 15, 60, 400]), errors=True)
        w.mgr.errors.clear()
        if w.over(sid) and not w.cloud.groups and not unreadable:
            break
    w.cloud.off, w.broken, full[:] = False, set(), []
    if unreadable:
        (w.home / "rentals.json").write_text(kept)
    view = w.view(sid)
    assert w.over(sid), view
    if view["state"] == "done":
        for name, data in w.boxes[f"i{w.cloud.nodes}"].out.items():
            assert w.here(name).read_bytes() == data, name
    if "Not everything came" in (view["error"] or ""):
        assert w.cloud.t - over_at >= 7200
    assert all(box.n <= 1 for box in w.boxes.values())
    assert "did not start" not in (view["error"] or "") or not w.boxes[f"i{w.cloud.nodes}"].jobs
    assert w.cleared() and w.cloud.bill <= 1.0 + 0.05
