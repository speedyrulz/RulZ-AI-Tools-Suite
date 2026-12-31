"""A run on SaladCloud whose machine is taken away (docs/saladcloud-plan.md, "Phase 4 in detail", part 2): the real money layer,
Fleet, sends and connection rules over a pretend SaladCloud and pretend machines. Nothing here can reach the network, use a GPU
or spend."""

import hashlib
import json
import os
import random
import re
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_remote  # noqa: E402
import rulz_salad  # noqa: E402
import rulz_salad_send as ss  # noqa: E402
import test_rulz_salad_market as tm  # noqa: E402
import test_rulz_salad_send as tt  # noqa: E402
import test_vast_send as ts  # noqa: E402
from rulz_agent import LOG_SUFFIXES  # noqa: E402
from rulz_files import FilesError  # noqa: E402
from rulz_fleet import Refused  # noqa: E402
from test_rulz_salad_send import HOUR, Killed, alerts, quick  # noqa: E402, F401

STATE = ("lora.safetensors", "train_state.pt")
RACE = {"race": True, "race_configs": [{"name": "a", "learning_rate": 1e-4}, {"name": "b", "learning_rate": 5e-5}]}


class RunBox(tt.Box):
    """A machine whose output/ holds what a run really writes: {path: (bytes, time)} in `out`."""

    def __init__(self, world, name, node):
        super().__init__(world, name, node)
        self.disk_id, self.models, self.times, self.shells = f"disk-{node}", {}, {}, []

    def write(self, name, size=5):
        """The content says which machine wrote it. (Its size says nothing: LoRA files are all of one size.)"""
        text = f"{name} by {self.disk_id} at {self.world.cloud.t:.0f} "
        self.put(name, (text * 40)[: 200 + size].encode(), self.world.cloud.t)

    def put(self, name, data, at):
        self.out[name], self.times[name] = data, int(at)

    def run(self, name):
        config = self.configs.get(name) or {}
        state = str(config.get("resume_state") or "")
        mine = [path for path in self.out if path.startswith(f"{name}/")]
        assert not {f"{name}/{log}" for log in ("status.json", "train.log", "console.log")} & set(mine)
        for value in config.values():  # (nothing starts before its files are there)
            if isinstance(value, str) and value.startswith("models/sent/"):
                assert any(path.startswith(value) for path in self.models), value
        if state.startswith("output/"):
            assert {f"{state[7:]}/{file}" for file in STATE} <= set(mine), mine
        else:
            assert not mine, mine
        super().run(name)
        self.jobs[name]["run_id"] = f"{name}-{self.disk_id}-{self.n}"
        self.jobs[name]["step"] = int(state[-6:]) if state.startswith("output/") else 10
        for log in ("config.yaml", "train.log", "status.json"):
            self.write(f"{name}/{log}", self.n)

    def train(self, step, save=True):
        """The run gets to this step, and saves there."""
        name = self.running
        self.jobs[name]["step"] = step
        self.write(f"{name}/train.log", step)
        self.write(f"{name}/status.json", step)
        self.write(f"{name}/samples/{step:06d}_0.jpg")
        if save:
            config = self.configs[name]
            self.write(f"{name}/{name}_{step:06d}.safetensors")
            if config.get("save_state", True) and not config.get("race"):
                for file in STATE:
                    self.write(f"{name}/state_{step:06d}/{file}")
                states = sorted({p.split("/")[1] for p in self.out if p.startswith(f"{name}/state_")})
                for old in states[: -config.get("keep_states", 1)]:
                    self.out = {p: d for p, d in self.out.items() if not p.startswith(f"{name}/{old}/")}

    def finish(self, state="done"):
        name = self.running
        self.jobs[name]["step"] = 100 if state == "done" else self.jobs[name]["step"]
        ts.Machine.finish(self, state)
        self.write(f"{name}/train.log", 100)
        self.write(f"{name}/status.json", 100)
        if state == "done":
            self.write(f"{name}/{name}.safetensors")
        self.write(f"{name}/extra.bin", 7)  # (no download asks for this one)

    def files_of(self, job, kinds):
        found = {}
        for path, data in self.out.items():
            top, _, rest = path.partition("/")
            if top != job:
                continue
            name, row = rest.rpartition("/")[2], {"path": path, "size": len(data), "mtime": self.times[path]}
            if "logs" in kinds and rest.count("/") < 2 and Path(name).suffix in LOG_SUFFIXES:
                found[path] = row
            if "loras" in kinds and "/" not in rest and name.endswith(".safetensors"):
                found[path] = row
            if "samples" in kinds and rest.startswith("samples/"):
                found[path] = row
        if "states" in kinds:
            states = sorted(p for p in self.out if re.fullmatch(rf"{re.escape(job)}/state_\d+/train_state.pt", p))
            for file in STATE if states else ():
                path = states[-1].rpartition("/")[0] + "/" + file
                data = self.out[path]
                found[path] = {"path": path, "size": len(data), "mtime": 1, "sha256": hashlib.sha256(data).hexdigest()}
        return list(found.values())

    def answer(self, args, config):
        if self.down:
            return 255, b"", b""
        if args[0] == "files":
            self.calls.append(tuple(args))
            kinds = [args[i + 1] for i, a in enumerate(args) if a == "--what"]
            return 0, {"base": "/out", "files": self.files_of(args[1], kinds)}, b""
        code, out, err = super().answer(args, config)
        if args[0] == "proof" and code == 0:
            for row in out["files"]:
                row["mtime"] = self.times[row["path"]]
        return code, out, err

    def shell(self, text):
        """What the app does there besides the agent."""
        self.shells.append(text)
        found = re.search(r"mv -T (\S+) (\S+)$", text)
        if found:
            source, target = found[1] + "/", found[2].removeprefix("output/") + "/"
            moved = {p: d for p, d in self.models.items() if p.startswith(source)}
            if not moved or any(p.startswith(target) for p in self.out):
                return 1, b""
            for path, data in moved.items():
                del self.models[path]
                self.put(target + path.removeprefix(source), data, self.world.cloud.t)
        found = re.fullmatch(r"test -e output/(\S+)", text)
        if found:
            return int(found[1] not in self.out), b""
        if rulz_salad.BOOT_FILE in text:
            return 0, json.dumps(self.boot).encode()
        return 0, b""


class RunRemote(ss.SaladRemote):
    """The real rules of a connection. Its command is what MoveWorld.ssh gets."""

    def command(self, shell, in_folder=True):
        return [self.conn, shell]

    def agent(self, *args, config=None, retry=True, timeout="auto"):
        done = self.run(("agent", args, config), retry=retry)
        if not isinstance(done.stdout, bytes):
            done.stdout = json.dumps(done.stdout).encode()
        return done


class MoveFiles(ts.FakeFiles):
    def __init__(self, world):
        super().__init__()
        self.world = world

    def upload_file(self, remote, path, dest=None, *, sha256=None, **kw):
        box = self.world.reached(remote.conn)
        if box is None:
            raise FilesError("the connection dropped", "ssh")
        super().upload_file(remote, path, dest, sha256=sha256, **kw)
        data = Path(path).read_bytes()
        assert "/state_" not in dest or sha256 == hashlib.sha256(data).hexdigest()
        if self.world.reached(remote.conn) is not box:
            raise FilesError("the connection dropped", "ssh")
        box.models[dest] = data


    def upload_tree(self, remote, path, *, target=None, **kw):
        box = self.world.reached(remote.conn)
        if box is None:
            raise FilesError("the connection dropped", "ssh")
        super().upload_tree(remote, path, target=target, **kw)
        for file in Path(path).iterdir():
            box.models[f"{target['dest']}/{file.name}"] = file.read_bytes()


class MoveWorld(tt.SaladWorld):
    """SaladCloud can take the machine away. `talks`: every word that reached a machine."""

    def __init__(self, tmp_path, monkeypatch):
        self.talks, self.disks = [], {}  # (`disks`: the one of each machine and turn)
        self.absent = set()  # files that the machine lists and does not send
        super().__init__(tmp_path)
        self.files = self.mgr.files = MoveFiles(self)
        monkeypatch.setattr(ss, "SaladRemote", RunRemote)
        monkeypatch.setattr(rulz_salad, "run_with_files", self.ssh)
        monkeypatch.setattr(rulz_salad, "find_connection", self.find)

    # -------- the connection

    def find(self, instance, key, api=None):
        try:
            box = self.box(str(instance).partition(":")[2])
        except rulz_remote.Unreachable as e:
            raise rulz_salad.SaladError(str(e)) from None
        if box.down:
            raise rulz_salad.SaladError("ssh does not answer")
        return {"id": instance, "route": "salad", "host": "h", "port": 1, "allocation": box.node, "disk": box.disk_id}

    def reached(self, conn):
        box = self.boxes.get(conn["allocation"])
        return None if box is None or box.down or conn["disk"] != box.disk_id else box

    def ssh(self, command, data=None, timeout=None):
        conn, what = command
        box = self.reached(conn)
        if box is None:
            return SimpleNamespace(returncode=255, stdout=b"", stderr=b"ssh: connect refused")
        self.only_the_right_machine(box)
        if isinstance(what, tuple):
            code, out, err = box.answer(what[1], what[2])
        else:
            code, out, err = *box.shell(what), b""
        return SimpleNamespace(returncode=code, stdout=out, stderr=err)

    def only_the_right_machine(self, box):
        """Nothing is said to a machine that the send does not work on yet."""
        self.talks.append(box.disk_id)
        rental = next(r for r in self.market.rentals() if r["id"] == box.id)
        for s in self.mgr._peek():
            if s["instance"] == box.id and s["state"] not in ("done", "failed", "cancelled"):
                assert s.get("turn") == rental["turn"] and rental["machine"]["id"] == box.node, (s["step"], rental)
                assert self.disks.setdefault((box.id, rental["turn"]), box.disk_id) == box.disk_id

    # -------- the machines

    def box(self, name):
        rows = (self.cloud.groups.get(name) or {}).get("rows") or []
        row = next((r for r in rows if r["state"] == "running"), None)
        if row is None:
            raise rulz_remote.Unreachable("no machine")
        if row["id"] not in self.boxes:
            self.boxes[row["id"]] = RunBox(self, name, row["id"])
        return self.boxes[row["id"]]

    def lose(self, search=0, name=None):
        """SaladCloud replaces the machine (of the one group that there is), after a search of so many seconds."""
        group = self.cloud.groups[name] if name else tm.group(self.cloud)
        self.cloud.machine(group)
        for row in group["rows"]:
            row["plan"] = [(state, until + search) for state, until in row["plan"]]

    def new_fleet(self):
        fleet = super().new_fleet()
        fleet.connect, plain = fleet._connect, fleet.send

        def fetch(target, base, files, dest):
            box = self.reached(target.conn)
            if box is None:
                raise SystemExit("the connection dropped")
            self.only_the_right_machine(box)
            for name in files:
                if name in self.absent:
                    continue
                if name in self.broken:
                    raise SystemExit(f"{name} broke off")
                (dest / name).parent.mkdir(parents=True, exist_ok=True)
                (dest / name).write_bytes(box.out[name])
                os.utime(dest / name, (box.times[name],) * 2)
                self.fetched.append((box.node, name))
            return [name for name in files if name in self.absent]

        def send(target, items, where, **kw):
            box = self.reached(target.conn)
            if box is None:
                raise SystemExit("the connection dropped")
            self.only_the_right_machine(box)
            if not where.startswith("output/"):
                return plain(SimpleNamespace(machine=box), items, where, **kw)
            for path, name in items:
                assert path.is_file(), path
                box.put(f"{where[7:]}/{name}", path.read_bytes(), path.stat().st_mtime)

        fleet.fetch, fleet.send = fetch, send
        return fleet

    # -------- a run

    def send(self, job="t1", config=None, **order):
        order = {**tt.ORDER, "moves": 5, **order}
        return self.mgr.create(job, config or self.config(), self.root, rent={"offer": order})["id"]

    def trained(self, step=40, on=55, **kw):
        """A run that saved at this step, which came here, and went on."""
        sid = self.training(**kw)
        self.m.train(step)
        self.until(lambda: self.state_here(step), limit=60)
        self.m.train(on, save=False)
        self.pass_time(320)
        return sid

    def state_here(self, step):
        return any(p.name == f"state_{step:06d}" for p in (self.home / "fleet" / "files").rglob("state_*"))

    def again(self, sid):
        """Until the run goes on the next machine."""
        nodes = self.cloud.nodes
        self.until(lambda: self.view(sid)["state"] == "running" and f"i{nodes}" in self.boxes and self.m.running, limit=600)
        return self.m

    def raw(self, sid):
        return self.mgr._raw(sid)

    def folder(self, sid):
        return self.fleet.pull_folder(self.mgr.run_of(self.raw(sid)))


@pytest.fixture
def w(tmp_path, monkeypatch):
    return MoveWorld(tmp_path, monkeypatch)


def same_here(w, sid, box):
    """Every file of this machine is on this PC. (Of its training states, the newest.)"""
    folder = w.folder(sid).parent
    states = sorted({name.split("/")[1] for name in box.out if "/state_" in name})
    old = tuple(f"t1/{state}/" for state in states[:-1])
    return all((folder / name).read_bytes() == data for name, data in box.out.items() if not name.startswith(old))


# ---------------------------------------------------------------- it goes on


def test_a_run_without_a_move_is_as_before(w):
    sid = w.trained()
    w.m.finish()
    view = w.run_out(sid)
    assert view["state"] == "done", view
    assert same_here(w, sid, w.boxes["i1"]) and w.cleared() and not alerts(w)


def test_a_run_goes_on_from_its_newest_state_on_the_next_machine(w):
    sid = w.trained()
    first = w.m
    w.lose()
    second = w.again(sid)
    assert second is not first and second.configs["t1"]["resume_state"] == "output/t1/state_000040"
    second.train(80)
    w.pass_time(700)
    second.finish()
    view = w.run_out(sid)
    assert view["state"] == "done", view
    assert same_here(w, sid, second) and w.cleared()
    folder = w.folder(sid)
    assert (folder / "train_segment1.log").read_bytes() == first.out["t1/train.log"]
    assert (folder / "t1_000040.safetensors").read_bytes() == first.out["t1/t1_000040.safetensors"]
    assert (folder / "samples" / "000055_0.jpg").is_file()
    assert w.cloud.calls.count("POST start") == 1  # (nothing was rented again)


def test_the_old_record_leads_to_the_new_one(w):
    sid = w.trained()
    old = w.mgr.run_of(w.raw(sid))
    w.lose()
    w.again(sid)
    w.until(lambda: w.mgr.run_of(w.raw(sid)))
    new, old = w.mgr.run_of(w.raw(sid)), w.fleet.load_run(old["key"])
    assert new["key"] != old["key"] and old["moved_to"] == new["key"] and new["continued_from"] == old["key"]
    assert new["started"] == old["started"] and Path(new["folder"]) == Path(old["folder"])
    assert old["state"] == "lost" and not old["final_pull"] and new["continues"] == 1
    assert w.view(sid)["run"] == new["key"]


def test_a_state_that_came_back_to_a_machine_is_not_fetched_again(w):
    sid = w.trained()
    w.lose()
    second = w.again(sid)
    w.pass_time(1300)
    assert not [name for node, name in w.fetched if node == second.node and "/state_" in name]
    second.train(80)
    w.until(lambda: w.state_here(80), limit=60)
    assert not w.state_here(40)  # (one state is enough here, as always)


def test_the_logs_so_far_go_there_under_other_names(w):
    """A status.json there before the start would look like a run that ended."""
    sid = w.trained()
    first = w.m
    w.lose()
    second = w.again(sid)
    assert second.out["t1/train_segment1.log"] == first.out["t1/train.log"]
    assert second.out["t1/status_segment1.json"] == first.out["t1/status.json"]
    assert not [name for name in second.out if "samples" in name or name.endswith("40.safetensors")]
    second.train(80)
    w.pass_time(700)
    w.lose()
    third = w.again(sid)
    assert third.out["t1/train_segment2.log"] == second.out["t1/train.log"]
    assert third.out["t1/train_segment1.log"] == first.out["t1/train.log"]
    third.finish()
    assert w.run_out(sid)["state"] == "done" and same_here(w, sid, third) and w.cleared()


def test_more_states_come_when_the_run_may_move_on(w):
    w.trained()
    config = w.m.configs["t1"]
    assert config["save_state"] is True and config["keep_states"] == 2 and "resume_state" not in config
    assert w.fleet.read()["settings"]["states_every"] == 600


def test_a_run_that_may_not_move_on_keeps_its_settings(w):
    w.training(moves=0)
    assert not {"save_state", "keep_states"} & set(w.m.configs["t1"])


def test_every_state_is_kept_when_the_run_wants_that(w):
    w.training(config={**w.config(), "keep_states": 0, "save_state": False})
    assert w.m.configs["t1"]["keep_states"] == 0 and w.m.configs["t1"]["save_state"] is True


def test_the_state_that_a_run_began_with_is_not_sent_again(w):
    start = w.tmp / "old" / "state_000010"
    start.mkdir(parents=True)
    for file in STATE:
        (start / file).write_bytes(b"old")
    config = {**w.config(), "resume_state": str(start)}
    choices = {str(start): {"how": "upload"}}
    sid = w.mgr.create("t1", config, w.root, rent={"offer": {**tt.ORDER, "moves": 5}}, choices=choices)["id"]
    w.until(lambda: w.view(sid)["state"] == "running")
    assert w.m.configs["t1"]["resume_state"].startswith("models/sent/")
    sent = [c for c in w.files.calls if "state_000010" in c[1]]
    w.m.train(40)
    w.until(lambda: w.state_here(40), limit=60)
    w.lose()
    second = w.again(sid)
    assert second.configs["t1"]["resume_state"] == "output/t1/state_000040"
    assert sent and sent == [c for c in w.files.calls if "state_000010" in c[1]]


def test_a_run_lost_before_its_first_state_begins_with_what_it_began_with(w):
    start = w.tmp / "old" / "state_000010"
    start.mkdir(parents=True)
    for file in STATE:
        (start / file).write_bytes(b"old")
    config = {**w.config(), "resume_state": str(start)}
    choices = {str(start): {"how": "upload"}}
    sid = w.mgr.create("t1", config, w.root, rent={"offer": {**tt.ORDER, "moves": 5}}, choices=choices)["id"]
    w.until(lambda: w.view(sid)["state"] == "running")
    w.lose()
    second = w.again(sid)
    assert second.configs["t1"]["resume_state"].startswith("models/sent/")


# ---------------------------------------------------------------- at every step


STEPS = ("reach", "setup", "files", "datasets", "check", "queue", "run", "download", "after")


def lose_at(w, monkeypatch, step):
    """SaladCloud takes the machine away in this step of the send."""
    done, real = [], w.mgr._advance_send

    def advance(s):
        if s["step"] == step and not done:
            done.append(s["step"])
            w.lose()
        return real(s)

    def work(real):
        def begin(s):
            if not done:
                done.append(s["step"])
                w.lose()
            return real(s)
        return begin

    if step in ("datasets", "check"):  # (these follow the one before them at once)
        monkeypatch.setattr(w.mgr, f"_w_{step}", work(getattr(w.mgr, f"_w_{step}")))
    else:
        monkeypatch.setattr(w.mgr, "_advance_send", advance)
    return done


@pytest.mark.parametrize("step", STEPS)
def test_a_machine_can_go_in_every_step(w, monkeypatch, step):
    done = lose_at(w, monkeypatch, step)
    sid = w.send()
    if step in ("download", "after"):
        w.until(lambda: w.view(sid)["state"] == "running")
        w.m.train(40)
        w.until(lambda: w.state_here(40), limit=60)
        w.broken = {"t1/t1.safetensors"} if step == "download" else set()
        w.m.finish()
        w.until(lambda: done)
        w.broken = set()
    if step != "after":
        w.until(lambda: done and "i2" in w.boxes and w.m.running, limit=200)
        assert bool(w.m.configs["t1"].get("resume_state")) == (step == "download")
        w.m.finish()
    view = w.run_out(sid)
    assert view["state"] == "done", view
    if step == "after":  # (everything but the last comparison took place)
        assert w.cloud.nodes == 2 and "compared" in view["result"]
    else:
        assert same_here(w, sid, w.boxes["i2"]) and len(alerts(w)) == 1
    assert w.cleared()


def test_a_machine_can_go_while_a_file_goes_up(w):
    lost = []

    def gone(what):
        if not lost:
            lost.append(what)
            w.lose()

    big = w.tmp / "big.safetensors"
    big.write_bytes(b"m" * 1000)
    w.files.on_upload = gone
    config = w.config(transformer_file=str(big), model_source="files")
    sid = w.mgr.create("t1", config, w.root, rent={"offer": {**tt.ORDER, "moves": 5}},
                       choices={str(big.resolve()): {"how": "upload"}})["id"]
    w.until(lambda: "i2" in w.boxes and w.m.running, limit=200)
    assert [path for path in w.boxes["i2"].models if path.endswith("big.safetensors")]
    w.m.finish()
    assert w.run_out(sid)["state"] == "done" and w.cleared()


def model(w):
    """A run whose model goes up from this PC."""
    big = w.tmp / "big.safetensors"
    big.write_bytes(b"m" * 1000)
    config = w.config(transformer_file=str(big), model_source="files")
    order = {"offer": {**tt.ORDER, "moves": 5}}
    return w.mgr.create("t1", config, w.root, rent=order, choices={str(big.resolve()): {"how": "upload"}})["id"]


def test_the_models_go_to_the_next_machine_too(w):
    sid = model(w)
    w.until(lambda: w.view(sid)["state"] == "running")
    w.lose()
    w.again(sid).finish()
    assert w.run_out(sid)["state"] == "done" and w.cleared()


def test_a_run_that_still_waits_in_the_queue_here_does_not_start_before_its_files_are_there(w):
    sid = model(w)
    w.fleet.queue_edit("pause")
    w.until(lambda: w.fleet.read()["queue"]["waiting"])
    w.lose()
    w.pass_time(60)
    w.fleet.queue_edit("resume")
    w.again(sid).finish()
    assert w.run_out(sid)["state"] == "done" and w.cleared()


def test_a_run_that_waits_long_on_the_next_machine_is_not_taken_for_over(w):
    """What the Fleet noted about its start on the first one says nothing about this one."""
    sid = w.trained()
    w.fleet.queue_edit("pause")
    w.lose()
    w.until(lambda: w.fleet.read()["queue"]["waiting"])
    w.pass_time(1200)
    assert w.step_of(sid) == "queue"
    w.fleet.queue_edit("resume")
    w.again(sid).finish()
    assert w.run_out(sid)["state"] == "done" and w.cleared()


def test_a_machine_can_go_while_the_state_goes_back(w):
    sid = w.trained()
    w.files.on_upload = lambda what: w.lose() if w.cloud.nodes == 2 else None
    w.lose()
    w.until(lambda: "i3" in w.boxes and w.m.running, limit=300)
    assert w.m.configs["t1"]["resume_state"] == "output/t1/state_000040"
    assert not w.boxes["i2"].jobs
    w.until(lambda: len(w.fleet.runs()) == 2)
    old, new = w.fleet.runs()[-1], w.mgr.run_of(w.raw(sid))
    assert len(w.fleet.runs()) == 2 and {old["key"], new["key"]} == {r["key"] for r in w.fleet.runs()}
    w.m.finish()
    assert w.run_out(sid)["state"] == "done" and same_here(w, sid, w.boxes["i3"]) and w.cleared()


def test_the_same_machine_that_comes_back_goes_on_where_it_was(w):
    """Its disk is as it was: nothing is sent again, and nothing starts again."""
    sid = w.trained()
    group, box = tm.group(w.cloud), w.m
    kept, calls = group["rows"], len(w.files.calls)
    group["rows"] = []
    w.pass_time(300)
    assert w.rental()["state"] == "moving" and "looks for another" in " ".join(w.view(sid)["warnings"])
    assert w.view(sid)["state"] == "waiting" and w.mgr._cancelled(sid)  # (its workers stop at their next piece)
    group["rows"] = kept
    w.until(lambda: w.view(sid)["state"] == "running")
    assert w.m is box and w.view(sid)["step"] == "run" and len(w.files.calls) == calls and box.n == 1
    assert not w.view(sid)["warnings"]
    box.finish()
    assert w.run_out(sid)["state"] == "done" and same_here(w, sid, box) and w.cleared() and not alerts(w)


def test_a_machine_with_a_new_disk_under_its_old_id_is_another_one(w):
    """SaladCloud's "Recreate". Its list shows the same instance as before."""
    sid = w.trained()
    row = tm.group(w.cloud)["rows"][0]
    del w.boxes[row["id"]]
    w.boxes[row["id"]] = fresh = RunBox(w, w.rental()["id"].partition(":")[2], row["id"])
    fresh.disk_id = "disk-anew"
    w.until(lambda: fresh.running, limit=100)
    assert w.rental()["turn"] == 2 and fresh.configs["t1"]["resume_state"] == "output/t1/state_000040"
    fresh.finish()
    assert w.run_out(sid)["state"] == "done" and w.cleared()


def test_while_no_machine_is_there_no_clock_runs(w):
    """Nothing is billed then, so there is no reason to give up."""
    sid = w.trained()
    w.lose(3 * HOUR)
    paid = w.cloud.bill
    w.pass_time(2.9 * HOUR, every=60)
    assert w.view(sid)["state"] == "waiting" and not alerts(w) and w.cloud.bill == paid
    second = w.again(sid)
    second.finish()
    assert w.run_out(sid)["state"] == "done" and w.cleared()


def test_while_no_machine_is_there_nothing_is_said_about_missing_files(w):
    """Its final download had failed, and the comparison was next."""
    sid = w.trained()
    w.broken = {"t1/t1.safetensors"}
    w.m.finish()
    w.until(lambda: w.step_of(sid) == "after", limit=200)
    w.lose(3 * HOUR)
    w.pass_time(2 * HOUR, every=60)
    assert not alerts(w) and "looks for another" in " ".join(w.view(sid)["warnings"])
    assert "looks for another" in next(row["text"] for row in w.view(sid)["steps"] if row["key"] == "after")
    w.broken = set()
    second = w.again(sid)
    assert second.configs["t1"]["resume_state"] == "output/t1/state_000040"


def test_what_did_not_go_on_with_the_old_machine_says_nothing_about_the_next_one(w):
    sid = w.trained()
    w.broken = {"t1/t1.safetensors"}
    w.m.finish()
    w.until(lambda: (w.mgr._clocks.get(sid) or {"spent": 0})["spent"] > 400, limit=200)
    w.lose()
    w.until(lambda: w.raw(sid)["turn"] == 2)
    w.m.webui = False
    w.pass_time(400)
    assert w.step_of(sid) == "setup" and len(alerts(w)) == 1 and "continues from step 40 on another machine" in alerts(w)[0]
    assert w.raw(sid)["stuck"] is None


def test_a_fresh_look_at_the_old_machine_is_none_at_the_next_one(w, monkeypatch):
    """Else the send would take the next one for ready."""
    sid, iid = w.trained(), w.rental()["id"]
    good, real = w.fleet.snapshots()[iid], w.fleet.leave
    assert good["ok"] and good["webui_running"]

    def leave(*args):
        now = {**good, "polled": w.cloud.t}
        w.mgr._looks[iid] = (w.cloud.t, now)
        w.fleet._write_json(w.fleet.snaps_file, {iid: now})
        real(*args)

    monkeypatch.setattr(w.fleet, "leave", leave)
    w.lose()
    w.until(lambda: w.raw(sid)["turn"] == 2)
    assert not w.fleet.snapshots()
    w.m.webui = False
    for _ in range(3):
        w.mgr.step()
    assert w.step_of(sid) == "setup"


# ---------------------------------------------------------------- it does not go on


def test_a_run_that_may_not_move_on_ends(w):
    sid = w.trained(moves=0)
    w.lose()
    view = w.run_out(sid)
    assert view["state"] == "failed" and "taken away" in view["error"] and w.cleared()


def test_after_the_last_move_it_ends(w):
    sid = w.trained(moves=1)
    w.lose()
    second = w.again(sid)
    second.train(80)
    w.pass_time(700)
    w.lose()
    view = w.run_out(sid)
    assert view["state"] == "failed" and "as often as was allowed" in view["error"] and w.cleared()
    assert "file(s)" in view["error"] and w.state_here(80)


def test_two_machines_without_a_newer_state_are_enough(w):
    """The way to a new machine takes longer than the machines last: it would only cost."""
    sid = w.trained()
    w.lose()
    w.again(sid)
    w.lose()
    w.again(sid)
    w.lose()
    view = w.run_out(sid)
    assert view["state"] == "failed" and "no newer training state" in view["error"] and w.cleared()
    assert w.cloud.nodes == 4 and not w.boxes["i4"].jobs and "file(s)" in view["error"]


def test_a_newer_state_in_between_counts_anew(w):
    sid = w.trained()
    for step in (50, 60, 70, 80):
        w.lose()
        w.again(sid)
        w.m.train(step)
        w.until(lambda at=step: w.state_here(at), limit=60)
    w.m.finish()
    assert w.run_out(sid)["state"] == "done" and w.cleared() and w.cloud.nodes == 5


def test_a_run_that_the_user_stopped_does_not_go_on(w):
    sid = w.trained()
    w.fleet.stop_run("t1", instance=w.rental()["id"])
    w.lose()
    view = w.run_out(sid)
    assert view["state"] == "failed" and "stopped" in view["error"] and w.cleared()
    assert not w.boxes.get("i2") or not w.boxes["i2"].jobs


def test_a_run_that_failed_does_not_go_on(w):
    sid = w.trained()
    w.broken = {"t1/extra.bin"}
    w.m.finish("error")
    w.until(lambda: w.step_of(sid) == "after")
    w.lose()
    view = w.run_out(sid)
    assert view["state"] == "done" and w.cleared() and not w.boxes["i2"].jobs
    assert view["result"].startswith("The run failed. Its files are on this PC.") and "compared" in view["result"]


def test_a_run_that_failed_and_left_files_there_does_not_go_on(w):
    sid = w.trained()
    w.broken = {"t1/samples/000055_0.jpg"}
    (w.folder(sid) / "samples" / "000055_0.jpg").unlink()
    w.m.finish("error")
    w.until(lambda: w.step_of(sid) == "download")
    w.lose()
    view = w.run_out(sid)
    assert view["state"] == "failed" and "The run failed (no reason is known)" in view["error"]
    assert w.cleared() and not w.boxes["i2"].jobs


def test_a_run_that_was_stopped_on_the_machine_does_not_go_on(w):
    sid = w.trained()
    w.broken = {"t1/extra.bin"}
    w.m.finish("ended")
    w.m.jobs["t1"].update(final="done", step=55)
    w.until(lambda: w.step_of(sid) in ("download", "after"))
    w.fleet.update_run(w.mgr.run_of(w.raw(sid))["key"], lambda r: r.update(pulled_final=None))
    w.lose()
    view = w.run_out(sid)
    assert view["state"] == "failed" and "stopped" in view["error"] and w.cleared() and not w.boxes["i2"].jobs


def test_a_run_that_was_killed_on_the_machine_does_not_go_on(w):
    """It was over before SaladCloud took the machine: nobody wants to pay for more of it unasked."""
    sid = w.trained()
    w.broken = {"t1/samples/000055_0.jpg"}
    (w.folder(sid) / "samples" / "000055_0.jpg").unlink()
    w.m.finish("ended")
    w.until(lambda: w.step_of(sid) == "download")
    w.pass_time(900)
    assert w.step_of(sid) in ("download", "after") and w.view(sid)["state"] in ("going", "running", "waiting")
    w.lose()
    view = w.run_out(sid)
    assert view["state"] == "failed" and "The run had ended" in view["error"] and "file(s)" in view["error"]
    assert w.cleared() and not w.boxes["i2"].jobs


def test_a_run_that_ends_together_with_its_machine_goes_on(w):
    """A machine that is shut down ends its programs first, and a look can fall in between."""
    sid = w.trained()
    w.broken = {"t1/samples/000055_0.jpg"}
    (w.folder(sid) / "samples" / "000055_0.jpg").unlink()
    w.m.finish("ended")
    w.until(lambda: w.step_of(sid) == "download")
    w.lose()
    w.broken = set()
    second = w.again(sid)
    assert second.configs["t1"]["resume_state"] == "output/t1/state_000040"
    second.finish()
    assert w.run_out(sid)["state"] == "done" and w.cleared()


def test_a_finished_run_whose_files_are_here_is_done(w):
    sid = w.trained()
    w.broken = {"t1/extra.bin"}
    w.m.finish()
    w.until(lambda: w.step_of(sid) == "after")
    w.lose()
    view = w.run_out(sid)
    assert view["state"] == "done" and "compared" in view["result"] and w.cleared() and not w.boxes["i2"].jobs
    assert (w.folder(sid) / "t1.safetensors").is_file()


def test_a_finished_run_whose_files_did_not_come_goes_on_from_its_state(w):
    sid = w.trained()
    w.broken = {"t1/t1.safetensors"}
    w.m.finish()
    w.until(lambda: w.step_of(sid) == "download")
    w.pass_time(60)
    w.lose()
    w.broken = set()
    second = w.again(sid)
    assert second.configs["t1"]["resume_state"] == "output/t1/state_000040"
    second.finish()
    view = w.run_out(sid)
    assert view["state"] == "done" and same_here(w, sid, second) and w.cleared()


def test_a_file_that_was_not_in_the_last_download_is_not_said_to_be_here(w):
    """The machine lists it, and it is not in what it sends. (Only the next list or the comparison can tell whether it is gone.)"""
    sid = w.trained()
    w.absent = {"t1/t1.safetensors"}
    w.m.finish()
    w.until(lambda: w.step_of(sid) == "download")
    w.pass_time(60)
    assert not w.mgr.run_of(w.raw(sid)).get("pulled_final") and w.step_of(sid) == "download"
    w.lose()
    w.absent = set()
    second = w.again(sid)
    assert second.configs["t1"]["resume_state"] == "output/t1/state_000040"
    second.finish()
    view = w.run_out(sid)
    assert view["state"] == "done" and same_here(w, sid, second) and w.cleared()


def test_a_file_that_is_gone_from_the_machine_does_not_hold_up_the_end(w):
    sid = w.trained()
    first = w.m
    first.write("t1/samples/gone.jpg", 5)
    w.absent = {"t1/samples/gone.jpg"}
    w.m.finish()
    w.until(lambda: w.step_of(sid) == "download")
    w.pass_time(60)
    first.out.pop("t1/samples/gone.jpg")
    view = w.run_out(sid)
    assert view["state"] == "done" and same_here(w, sid, first) and w.cleared()


def test_a_finished_run_without_a_state_does_not_begin_again(w):
    """All of it would be paid for once more."""
    sid = w.training()
    w.broken = {"t1/t1.safetensors"}
    w.m.finish()
    w.until(lambda: w.step_of(sid) == "download")
    w.lose()
    view = w.run_out(sid)
    assert view["state"] == "failed" and "finished" in view["error"] and "file(s)" in view["error"]
    assert w.cleared() and not w.boxes["i2"].jobs


def test_a_finished_run_whose_state_is_damaged_does_not_begin_again(w):
    """That shows only when the state is to go to the next machine."""
    sid = w.trained()
    w.broken = {"t1/t1.safetensors"}
    w.m.finish()
    w.until(lambda: w.step_of(sid) == "download")
    damage(w, 40)
    w.lose()
    view = w.run_out(sid)
    assert view["state"] == "failed" and "finished" in view["error"] and "file(s)" in view["error"]
    assert w.cleared() and not w.boxes["i2"].jobs


def test_a_finished_run_whose_last_state_did_not_come_says_so(w):
    sid = w.trained()
    w.broken = {f"t1/state_000080/{name}" for name in STATE}
    w.m.train(80)
    w.m.finish()
    w.until(lambda: (w.mgr.run_of(w.raw(sid)) or {}).get("pulled_final"), limit=100)
    w.lose()
    view = w.run_out(sid)
    assert view["state"] == "done" and w.cleared() and not w.boxes["i2"].jobs
    assert "newest training state" in view["result"]


def test_files_that_came_during_the_run_do_not_make_it_a_finished_one(w):
    sid = w.trained()
    w.fleet.update_run(w.mgr.run_of(w.raw(sid))["key"], lambda r: r.update(pulled_final=w.cloud.t))
    w.lose()
    second = w.again(sid)
    assert second.configs["t1"]["resume_state"] == "output/t1/state_000040"


def test_a_state_of_another_run_in_its_place_is_not_used(w):
    """Its folder was replaced between the choice and the upload, by a whole state."""
    sid = w.trained()
    w.lose()
    w.until(lambda: w.raw(sid).get("resume"))
    marker = Path(w.raw(sid)["resume"]["path"]) / "pulled.json"
    marker.write_text(json.dumps({**json.loads(marker.read_text()), "run": "salad_another-t1-x"}))
    second = w.again(sid)
    assert "resume_state" not in second.configs["t1"] and not any("state_" in name for name in second.out)


# ---------------------------------------------------------------- without a state


def test_without_a_state_the_run_begins_anew_and_keeps_what_came(w):
    sid = w.training()
    w.m.train(20, save=False)
    w.pass_time(400)
    first, old = w.m, w.mgr.run_of(w.raw(sid))
    w.lose()
    second = w.again(sid)
    assert "resume_state" not in second.configs["t1"] and "begins again on another machine" in alerts(w)[0]
    w.until(lambda: w.mgr.run_of(w.raw(sid)))
    new, old = w.mgr.run_of(w.raw(sid)), w.fleet.load_run(old["key"])
    assert "moved_to" not in old and old["state"] == "lost" and "continued_from" not in new
    second.finish()
    assert w.run_out(sid)["state"] == "done" and same_here(w, sid, second)
    before, after = w.fleet.pull_folder(old), w.fleet.pull_folder(new)
    assert before != after and before.name == after.name == "t1"
    assert (before / "samples" / "000020_0.jpg").read_bytes() == first.out["t1/samples/000020_0.jpg"]
    assert not (after / "samples").exists() and w.cleared()


def test_a_damaged_state_is_not_sent(w):
    sid = w.trained()
    state = damage(w, 40)
    w.lose()
    second = w.again(sid)
    assert len([text for text in alerts(w) if "step 40 on this PC is damaged" in text]) == 1
    assert "resume_state" not in second.configs["t1"] and not [p for p in second.models if "state_" in p]
    w.until(lambda: w.mgr.run_of(w.raw(sid)))
    assert w.folder(sid) != state.parent and state.parent.is_dir()
    second.finish()
    assert w.run_out(sid)["state"] == "done" and same_here(w, sid, second) and w.cleared()


def damage(w, step):
    state = next((w.home / "fleet" / "files").rglob(f"state_{step:06d}"))
    (state / "train_state.pt").write_bytes(b"cut")
    return state


@pytest.mark.parametrize("what", ("note", "file"))
def test_a_state_that_cannot_be_read_for_a_moment_is_not_a_damaged_one(w, monkeypatch, what):
    """Another program (such as a virus scanner) can hold a file. To begin again would cost all of the run."""
    sid, failed = w.trained(), []

    def busy(real, name):
        def read(path, *args, **kwargs):
            if Path(path).name == name and len(failed) < 3 and w.rental()["turn"] == 2:
                failed.append(name)
                raise PermissionError(13, "in use")
            return real(path, *args, **kwargs)
        return read

    if what == "note":
        monkeypatch.setattr(Path, "read_text", busy(Path.read_text, "pulled.json"))
    else:
        monkeypatch.setattr(ss.rulz_fleet, "file_sha256", busy(ss.rulz_fleet.file_sha256, "train_state.pt"))
    w.lose()
    second = w.again(sid)
    assert len(failed) == 3 and second.configs["t1"]["resume_state"] == "output/t1/state_000040"
    assert not [text for text in alerts(w) if "damaged" in text]


def test_after_a_damaged_state_the_count_of_machines_without_a_newer_one_begins_anew(w):
    """The run is at its start again: a state of step 20 is new then, although one of step 40 was here before."""
    sid = w.trained()
    damage(w, 40)
    for step in (20, 30, 40):
        w.lose()
        w.again(sid)
        w.m.train(step)
        w.until(lambda at=step: w.state_here(at), limit=60)
    w.m.finish()
    assert w.run_out(sid)["state"] == "done" and w.cleared()


def test_without_its_damaged_state_a_run_begins_with_what_it_began_with(w):
    start = w.tmp / "old" / "state_000010"
    start.mkdir(parents=True)
    for file in STATE:
        (start / file).write_bytes(b"old")
    config = {**w.config(), "resume_state": str(start)}
    choices = {str(start): {"how": "upload"}}
    sid = w.mgr.create("t1", config, w.root, rent={"offer": {**tt.ORDER, "moves": 5}}, choices=choices)["id"]
    w.until(lambda: w.view(sid)["state"] == "running")
    w.m.train(40)
    w.until(lambda: w.state_here(40), limit=60)
    (next((w.home / "fleet" / "files").rglob("state_000040")) / "lora.safetensors").write_bytes(b"cut")
    w.lose()
    assert w.again(sid).configs["t1"]["resume_state"].startswith("models/sent/")
    assert "step 40 on this PC is damaged or incomplete. The run begins again" in " ".join(w.view(sid)["warnings"])


def test_a_race_begins_anew_with_its_own_settings(w):
    """It has no training state, and saves none."""
    sid = w.training(config=w.config(**RACE))
    assert not {"save_state", "keep_states"} & set(w.m.configs["t1"])
    w.m.train(40)
    w.pass_time(700)
    w.lose()
    second = w.again(sid)
    assert not {"save_state", "resume_state"} & set(second.configs["t1"])
    w.lose()
    view = w.run_out(sid)  # (a second time it does not pay any more)
    assert view["state"] == "failed" and "as often as was allowed" in view["error"] and w.cleared()


@pytest.mark.parametrize("moves, got", ((5, 1), (1, 1), (0, 0)))
def test_a_run_that_saves_no_state_begins_again_once_at_most(w, moves, got):
    w.send(config=w.config(**RACE), moves=moves)
    assert w.rental()["moves_max"] == got


# ---------------------------------------------------------------- the connection


def test_a_machine_that_the_rental_does_not_know_is_not_reached(w):
    """SaladCloud can show the next one before this app looked, and its limits are not set there then."""
    sid = w.training()
    target = w.fleet.remote_for(w.mgr._fleet_inst(w.rental()["id"]))
    w.cloud.download = 0
    w.lose()
    w.cloud.sleep(60)
    assert w.box(tm.group(w.cloud)["name"]).node == "i2" and w.rental()["machine"]["id"] == "i1"
    for remote in (lambda: target, lambda: ss.SaladRemote(w.market, target.instance, None, "/x")):
        with pytest.raises(rulz_remote.Unreachable, match="not taken over yet"):
            remote().run("true")
    assert "disk-i2" not in w.talks
    w.again(sid).finish()
    assert w.run_out(sid)["state"] == "done" and w.cleared()


def test_an_old_connection_is_not_used_for_the_next_machine(w):
    """Another thread can still hold the Fleet's entry from before."""
    sid = w.trained()
    before = w.mgr._fleet_inst(w.rental()["id"])
    w.lose()
    w.again(sid)
    assert before["conn"]["allocation"] == "i1"
    with pytest.raises(rulz_remote.Moved):
        w.fleet.remote_for(before).run("true")
    now = w.fleet.remote_for(w.mgr._fleet_inst(before["id"]))
    assert now.run("true").returncode == 0 and now.conn["allocation"] == "i2"


def test_the_next_one_can_go_before_anything_was_sent_there(w):
    """The Fleet may have looked at it already, and its connection is to a disk that is gone too."""
    sid = w.trained()
    w.lose()
    w.until(lambda: w.raw(sid)["turn"] == 2)
    assert w.step_of(sid) == "boot"
    w.fleet.tick()
    w.fleet.tick()
    assert w.fleet.read()["instances"][w.rental()["id"]]["conn"]["allocation"] == "i2"
    w.lose()
    while w.rental()["turn"] < 3:
        w.cloud.sleep(15)
        w.market.tick()
    third = w.again(sid)
    assert third.configs["t1"]["resume_state"] == "output/t1/state_000040"
    third.finish()
    assert w.run_out(sid)["state"] == "done" and same_here(w, sid, third) and w.cleared()


def test_the_run_can_be_lost_before_the_fleet_knows_whose_it_is(w):
    """Seen there before its start was answered: its record has no send, and its files are in the folder of every new run."""
    sid = w.trained()
    key = w.fleet.runs()[0]["key"]
    noted = {}
    w.lose()
    w.until(lambda: w.rental()["state"] == "moving")
    with w.fleet.edit() as st:
        rec = w.fleet.load_run(key)
        for name in ("entry", "send"):
            noted[name] = rec[name]
            w.fleet.update_run(key, lambda r, name=name: r.pop(name))
        st["instances"][w.rental()["id"]]["pending"] = {"t1": noted}
    assert w.again(sid).configs["t1"]["resume_state"] == "output/t1/state_000040"
    w.m.finish()
    assert w.run_out(sid)["state"] == "done" and w.cleared()


def test_a_late_look_at_the_old_machine_brings_its_run_not_back(w):
    sid = w.trained()
    late = w.fleet.snapshots()[w.rental()["id"]]
    w.lose()
    w.again(sid)
    w.until(lambda: len(w.fleet.runs()) == 2)
    with w.fleet.edit() as st:
        w.fleet.observe(st, st["instances"][w.rental()["id"]], late)
    old = next(r for r in w.fleet.runs() if r.get("moved"))
    assert old["state"] == "lost"


# ---------------------------------------------------------------- the app in between


@pytest.mark.parametrize("at", range(12))
def test_the_app_can_end_at_any_moment_of_the_change(w, monkeypatch, at):
    """Each save of the change of machines, one after the other, is the last one that the program made."""
    sid, count, armed = w.trained(), [0], [True]

    def last(real):
        def save(*args, **kwargs):
            if armed[0] and w.rental()["turn"] == 2:
                count[0] += 1
                if count[0] == at + 1:
                    armed[0] = False
                    raise Killed()
            return real(*args, **kwargs)
        return save

    monkeypatch.setattr(ss.SaladSends, "_write_file", last(ss.SaladSends._write_file))
    monkeypatch.setattr(ss.SaladFleet, "save_run", last(ss.SaladFleet.save_run))
    w.lose()
    for _ in range(200):
        try:
            if not armed[0] and "i2" in w.boxes and w.m.running:
                break
            w.tick()
        except Killed:
            w.restart()
    second = w.again(sid)
    assert second.configs["t1"]["resume_state"] == "output/t1/state_000040" and second.n == 1
    second.train(80)
    w.pass_time(1300)
    second.finish()
    view = w.run_out(sid)
    assert view["state"] == "done" and same_here(w, sid, second) and w.cleared()
    assert len([r for r in w.fleet.runs() if not r.get("moved_to")]) == 1


def test_a_closed_app_takes_over_when_it_opens_again(w):
    sid = w.trained()
    w.lose()
    w.cloud.sleep(1800)
    w.restart()
    second = w.again(sid)
    second.finish()
    assert w.run_out(sid)["state"] == "done" and same_here(w, sid, second) and w.cleared()


def test_what_still_goes_on_with_the_old_machine_comes_first(w):
    """A transfer that hangs could otherwise write into the new run's files, or say something wrong about it."""
    sid = w.trained()
    key = w.mgr.run_of(w.raw(sid))["key"]
    w.lose()
    w.fleet.busy.add(("pull_states", key))
    w.pass_time(600, errors=True)
    assert w.rental()["state"] == "running" and w.raw(sid)["turn"] == 1 and "disk-i2" not in w.talks
    w.fleet.busy.discard(("pull_states", key))
    w.again(sid).finish()
    assert w.run_out(sid)["state"] == "done" and w.cleared()


@pytest.mark.parametrize("what", ("start", "download"))
def test_what_another_window_of_the_app_still_does_there_comes_first(w, what):
    """The sends and the Fleet can be in two programs."""
    sid = w.trained()
    key, iid = w.mgr.run_of(w.raw(sid))["key"], w.rental()["id"]
    if what == "start":
        with w.fleet.edit() as st:
            st["queue"]["active"].append({"id": sid, "job": "t1", "send": sid, "sent_to": iid})
            st["instances"][iid]["dispatching"] = {"entry": sid, "job": "t1", "since": w.cloud.t + 400}
    else:
        entry = {"run": key, "job": "t1", "instance": iid, "kinds": ["loras"], "state": "going", "pid": 1, "updated": w.cloud.t + 600}
        w.fleet._download_write(entry)
    w.lose()
    w.pass_time(500, errors=True)
    assert w.rental()["state"] == "running" and w.raw(sid)["turn"] == 1 and "disk-i2" not in w.talks
    w.again(sid).finish()
    assert w.run_out(sid)["state"] == "done" and w.cleared()


def test_a_machine_that_came_back_while_the_app_was_closed_leaves_no_warning(w):
    sid = w.trained()
    group = tm.group(w.cloud)
    kept, group["rows"] = group["rows"], []
    w.until(lambda: w.view(sid)["between"])
    group["rows"] = kept
    while w.rental()["state"] == "moving":  # (the last thing that the program did)
        w.cloud.sleep(15)
        w.market.tick()
    w.restart()
    w.pass_time(120)
    view = w.view(sid)
    assert view["state"] == "running" and not view["between"] and not view["warnings"]


def test_while_the_old_machine_is_still_listed_nothing_says_that_it_costs_nothing(w):
    sid = w.trained()
    group = tm.group(w.cloud)
    old = group["rows"][0]
    w.lose(HOUR)
    group["rows"].insert(0, old)
    w.until(lambda: w.view(sid)["between"])
    view = w.view(sid)
    said = [view["moved"], next(row["text"] for row in view["steps"] if row["key"] == view["step"])]
    assert all("may still be billed" in text and "not billed" not in text for text in said)
    group["rows"].remove(old)
    w.pass_time(60)
    view = w.view(sid)
    said = [view["moved"], next(row["text"] for row in view["steps"] if row["key"] == view["step"])]
    assert all("not billed" in text and "may still" not in text for text in said)


def test_what_never_ends_does_not_hold_the_new_machine_for_ever(w):
    sid = w.trained()
    w.fleet.busy.add(("pull_states", w.mgr.run_of(w.raw(sid))["key"]))
    w.lose()
    view = w.run_out(sid, every=60)
    assert view["state"] == "failed" and w.cleared()
    w.fleet.busy.clear()


def test_a_send_can_be_cancelled_while_it_is_on_its_way_to_the_next_machine(w):
    sid = w.trained()
    w.lose()
    w.until(lambda: w.raw(sid)["turn"] == 2)
    w.mgr.cancel(sid)
    assert w.view(sid)["state"] == "cancelled" and w.cleared()


def test_a_send_can_be_cancelled_while_there_is_no_machine(w):
    """After the run was queued only the machine's own stop ends it. On the way to the next one it is not queued yet."""
    sid = w.trained()
    w.lose()
    w.until(lambda: w.raw(sid)["turn"] == 2)
    w.lose(HOUR)
    w.until(lambda: w.raw(sid)["warnings"].get("away"))
    w.mgr.cancel(sid)
    view = w.view(sid)
    assert view["state"] == "cancelled" and not view["between"] and nobody_looks_for_one(view) and w.cleared()


def test_the_machine_can_be_stopped_while_there_is_none(w):
    sid = w.trained()
    w.lose(HOUR)
    w.until(lambda: w.view(sid)["between"])
    w.market.destroy(w.rental()["id"])
    view = w.run_out(sid)
    assert view["state"] == "failed" and "told to stop" in view["error"] and w.cleared()
    assert not view["between"] and nobody_looks_for_one(view)


def nobody_looks_for_one(view):
    return "looks for another" not in json.dumps([view["warnings"], view["steps"], view["moved"]])


# ---------------------------------------------------------------- what is said


def test_each_move_is_said_once(w):
    sid = w.trained()
    w.lose()
    w.again(sid)
    w.pass_time(900)
    (text,) = alerts(w)
    assert "t1" in text and "step 40" in text and "step 55" in text
    assert not ts.events(w, "run_lost", "instance_gone", "run_ended", "run_failed", "download_failed")
    assert len(ts.events(w, "send_started")) == 1
    view = w.view(sid)
    assert view["moves"] == [{"at": view["moves"][0]["at"], "step": 55, "state": 40}]


def test_the_view_of_a_send_says_what_becomes_of_its_run(w):
    sid = w.trained()

    def said():
        view = w.view(sid)
        return view["between"], view["moved"]

    assert said() == (False, "") and w.view(sid)["moves"] == []
    w.lose(HOUR)
    w.until(lambda: said()[0])
    assert said()[1] == "SaladCloud took the machine away and looks for another one. That is not billed."
    w.until(lambda: w.raw(sid)["turn"] == 2, limit=400)
    goes = "SaladCloud took the machine away at step 55. The run continues from step 40 on another machine, once its files are there."
    assert said() == (True, goes)
    w.again(sid)
    assert said() == (False, "SaladCloud took the machine away at step 55. The run continued from step 40 on another machine.")
    w.m.train(60)
    w.until(lambda: w.state_here(60), limit=60)
    w.lose()
    w.until(lambda: w.raw(sid)["turn"] == 3)
    assert said()[1].startswith("SaladCloud took the machine away 2 times, the last time at step 60. The run continues from step 60")
    w.mgr.cancel(sid)
    assert said() == (False, "SaladCloud took the machine away 2 times, the last time at step 60.")


def test_a_run_without_a_state_is_said_to_begin_from_the_start(w):
    sid = w.training()
    w.lose()
    w.until(lambda: w.raw(sid)["turn"] == 2)
    assert w.view(sid)["moved"].endswith("The run begins from the start on another machine, once its files are there.")
    w.again(sid)
    assert w.view(sid)["moved"].endswith("The run began from the start on another machine.")


# ---------------------------------------------------------------- anything can happen


@pytest.mark.parametrize("seed", range(int(os.environ.get("SEEDS", 12))))
def test_whatever_goes_wrong_nothing_is_left_running_and_done_means_here(tmp_path, monkeypatch, seed):
    w, dice = MoveWorld(tmp_path, monkeypatch), random.Random(seed)
    w.cloud.download = dice.choice([0, 30, 120])
    sid, moves = w.send(dollars=1.0, moves=dice.choice([1, 5, 20])), 0
    for _ in range(700):
        for box in list(w.boxes.values()):
            if box.running and not box.down and dice.random() < 0.05:
                box.train(min(95, box.jobs["t1"]["step"] + 5))
            if box.running and not box.down and dice.random() < 0.01:
                box.finish(dice.choice(["done", "done", "error"]))
            box.cut = dice.random() < 0.1
        w.broken = {dice.choice(["t1/extra.bin", "t1/t1.safetensors"])} if dice.random() < 0.2 else set()
        w.cloud.off = dice.random() < 0.05
        what = dice.random()
        if what < 0.02:
            w.restart()
        elif what < 0.04 and any(g["rows"] for g in w.cloud.groups.values()):
            moves += 1
            w.cloud.machine(next(iter(w.cloud.groups.values())), slow=dice.choice([0, 0, 1800]))
        elif what < 0.045:
            w.cloud.sleep(3 * HOUR)
        w.tick(dice.choice([15, 15, 60, 400]), errors=True)
        odd = [e for e in w.mgr.errors if "AssertionError" in e]
        assert not odd, odd
        w.mgr.errors.clear()
        if w.over(sid) and not w.cloud.groups:
            break
    w.cloud.off, w.broken = False, set()
    view = w.view(sid)
    assert w.over(sid), view
    last = w.boxes.get(f"i{w.cloud.nodes}")
    if view["state"] == "done" and "compared" not in view["result"]:
        assert same_here(w, sid, last)
    assert all(box.n <= 1 for box in w.boxes.values()) and w.cleared()
    assert w.cloud.bill <= 1.0 + 0.05 * (moves + 1)
    keys = {r["key"] for r in w.fleet.runs()}
    assert all(r.get("moved_to", r["key"]) in keys for r in w.fleet.runs())


# ---------------------------------------------------------------- what the app did when it went off, and what comes late


def test_a_run_that_was_killed_does_not_go_on_although_the_app_went_off_right_then(w):
    """The Fleet had noted its end, and the send had not."""
    sid = w.trained()
    w.broken = {"t1/samples/000055_0.jpg"}
    (w.folder(sid) / "samples" / "000055_0.jpg").unlink()
    w.m.finish("ended")
    while w.mgr.run_of(w.raw(sid))["state"] == "running":
        w.cloud.sleep(15)
        w.fleet.step()
        w.fleet.drain()
    assert w.raw(sid)["step"] == "run"
    w.cloud.sleep(900)
    w.lose()
    w.restart()
    view = w.run_out(sid)
    assert view["state"] == "failed" and "The run had ended" in view["error"]
    assert w.cleared() and "i2" not in w.boxes  # (nothing was even said to it)


def test_a_run_whose_start_was_not_noted_here_is_the_sends_own_all_the_same(w):
    """The app went off between the start and its answer: the Fleet has the run, and does not know whose it is."""
    sid = w.trained()
    key = w.mgr.run_of(w.raw(sid))["key"]
    w.fleet.update_run(key, lambda r: [r.pop(name, None) for name in ("entry", "send")])
    with w.fleet.edit() as st:
        st["queue"]["recent"] = []
        st["queue"]["active"] = [{"id": sid, "job": "t1", "sent_to": w.rental()["id"], "send": sid}]
    w.lose()
    w.restart()
    second = w.again(sid)
    assert second.configs["t1"]["resume_state"] == "output/t1/state_000040"
    w.until(lambda: w.mgr.run_of(w.raw(sid)))
    assert w.fleet.load_run(key)["moved_to"] == w.mgr.run_of(w.raw(sid))["key"]


def test_a_folder_that_cannot_be_made_lets_nothing_be_written_over(w, monkeypatch):
    sid = w.training()
    w.m.train(20, save=False)
    w.pass_time(400)
    first, old = w.folder(sid), {p: p.read_bytes() for p in w.folder(sid).rglob("*") if p.is_file()}
    real, full = Path.mkdir, [True]

    def mkdir(path, *args, **kwargs):
        if full[0] and "_2" in str(path):
            raise OSError(28, "No space left on device")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    w.lose()
    second = w.again(sid)
    second.train(20, save=False)
    w.pass_time(400, errors=True)
    assert old and all(p.read_bytes() == data for p, data in old.items())
    full[0] = False
    second.finish()
    assert w.run_out(sid, errors=True)["state"] == "done" and same_here(w, sid, second) and w.folder(sid) != first
    assert all(p.read_bytes() == data for p, data in old.items())


def test_a_late_look_does_not_bring_the_old_run_back(w):
    """It was asked for before the machine was gone, and arrives while the app forgets that machine."""
    sid = w.trained()
    old, iid = w.mgr.run_of(w.raw(sid))["key"], w.rental()["id"]
    snap, left, late = {**w.fleet.snapshots()[iid], "polled": w.cloud.t}, w.fleet._left, []
    assert snap["ok"] and snap["jobs"]

    def look():
        with w.fleet.edit() as st:
            w.fleet.observe(st, st["instances"][iid], snap)

    def leave(rec):
        left(rec)
        if not late:
            late.append(threading.Timer(0, look))
            late[0].start()

    w.fleet._left = leave
    real = w.fleet.snapshots
    w.fleet.snapshots = lambda: (late and late[0].join(0.5), real())[1]
    w.lose()
    w.until(lambda: late)
    late[0].join()
    rec = w.fleet.load_run(old)
    assert rec["moved"] and rec["state"] == "lost"
    second = w.again(sid)
    assert second.configs["t1"]["resume_state"] == "output/t1/state_000040"


@pytest.mark.parametrize("what", ("held", "gone"))
def test_a_state_that_cannot_be_read_during_its_upload_does_not_end_the_run(w, what):
    sid = w.trained()
    real, failed = w.files.upload_file, []

    def upload(remote, path, dest=None, **kw):
        if Path(path).name == "train_state.pt" and not failed:
            failed.append(path)
            if what == "gone":
                Path(path).unlink()
            raise FilesError(f"Cannot read {Path(path).name}: in use", "local")
        return real(remote, path, dest, **kw)

    w.files.upload_file = upload
    w.lose()
    second = w.again(sid)
    assert failed and second.configs["t1"].get("resume_state") == ("output/t1/state_000040" if what == "held" else None)
    second.finish()
    assert w.run_out(sid)["state"] == "done" and w.cleared()


def test_a_connection_of_the_machine_before_is_not_used_for_the_next_one(w):
    sid = w.trained()
    iid = w.rental()["id"]
    before = dict(w.fleet.instance(iid))
    assert before["conn"]["allocation"] == "i1"
    w.lose()
    w.again(sid)
    w.pass_time(60)
    now = w.fleet.instance(iid)
    connect = w.fleet.connect

    def slow(inst):  # (it was asked for before the change, and is there after it)
        found = connect(inst)
        if turn_of(inst) == 1:
            w.fleet.connect = connect
            w.fleet.remote_for(now)
        return found

    turn_of = ss.turn_of
    w.fleet.connect = slow
    w.fleet.remote_for(before)
    assert w.fleet.remote_for(now).conn["allocation"] == "i2"
    with w.fleet.edit() as st:
        st["instances"][iid]["conn"] = before["conn"]
    w.fleet.remotes.clear()
    assert w.fleet.remote_for(w.fleet.instance(iid)).conn["allocation"] == "i2"


def test_nothing_more_is_downloaded_for_a_run_whose_machine_is_gone(w):
    """Another window may still have it in its list of things to do."""
    sid = w.trained()
    old = w.mgr.run_of(w.raw(sid))["key"]
    w.lose()
    second = w.again(sid)
    w.pass_time(60)
    inst, fetched = w.fleet.instance(w.rental()["id"]), len(w.fetched)
    second.train(60, save=False)
    assert w.fleet.pull(inst, old, ["logs"], final=True).get("error") and w.fleet.pull_states(inst, old, final=True).get("error")
    assert len(w.fetched) == fetched


def test_a_stop_whose_answer_was_lost_with_the_machine_is_a_stop(w):
    """Whether it arrived nobody knows. The user does not want to pay for more of the run."""
    sid = w.trained()
    w.m.down = True
    with pytest.raises(Refused):
        w.fleet.stop_run("t1", instance=w.rental()["id"])
    w.cloud.sleep(HOUR)  # (the app goes off right then)
    w.lose()
    w.restart()
    view = w.run_out(sid)
    assert view["state"] == "failed" and "stopped" in view["error"] and w.cleared()
    assert "i2" not in w.boxes or not w.boxes["i2"].jobs


def test_a_stop_that_did_not_arrive_does_not_count_for_ever(w):
    sid = w.trained()
    w.m.down = True
    with pytest.raises(Refused):
        w.fleet.stop_run("t1", instance=w.rental()["id"])
    w.m.down = False
    w.pass_time(1200)
    w.lose()
    assert w.again(sid).configs["t1"]["resume_state"] == "output/t1/state_000040"


def test_a_run_has_not_gone_on_before_the_old_machine_is_forgotten(w):
    sid, said, real = w.trained(), [], w.mgr._leave

    def leave(s):
        said.append(w.view(sid)["moved"])
        real(s)

    w.mgr._leave = leave
    w.lose()
    w.until(lambda: said)
    assert "The run continues from step 40 on another machine" in said[0]
