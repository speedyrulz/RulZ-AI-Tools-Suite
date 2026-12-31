"""scripts/vast/rulz_fleet.py: several instances as one fleet. Finding them, recording their runs, the queue that
hands the next run to the first idle instance, a race split over instances, the per-kind download rules, the watches
and the wait that reports them. No ssh and no GPU: the instances are fakes that answer the agent's commands, and
the agent's own new commands run here on a fake install folder."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_agent as agent  # noqa: E402
import rulz_files  # noqa: E402
import rulz_plan  # noqa: E402
import rulz_fleet as fleet_module  # noqa: E402
import rulz_remote as remote  # noqa: E402
from rulz_fleet import Fleet, Refused  # noqa: E402

from rulztrainer.config import TrainConfig  # noqa: E402


# ---------------------------------------------------------------- fakes


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        self.t += 0.001  # no two moments alike, as on a real clock
        return self.t


class Machine:
    """An instance: its jobs, what runs, and what it answers to the agent's commands."""

    def __init__(self, iid, datasets=("set",)):
        self.id, self.datasets = iid, list(datasets)
        self.jobs: dict[str, dict] = {}
        self.running = None
        self.down = False
        self.refuse = ""  # start's refusal
        self.calls: list[tuple] = []
        self.configs: dict[str, dict] = {}
        self.disk, self.temp = 80.0, 60
        self.n = 0

    def run(self, name, **status):
        self.n += 1
        self.jobs[name] = {"job": name, "run_id": f"{name}-{self.n}", "step": 0, "total": 100, "elapsed": 10.0,
                           "avg_loss": 0.3, **status}
        self.running = name
        return self.jobs[name]

    def finish(self, state="done", **status):
        job = self.jobs[self.running]
        job.update(step=job["total"] if state == "done" else job["step"], **status)
        job["final"] = state
        self.running = None

    def snapshot(self):
        jobs = [{k: v for k, v in dict(j, running=name == self.running,
                                       state="running" if name == self.running else j.get("final", "done")).items()
                 if k != "final"} for name, j in self.jobs.items()]
        snap = {"webui_running": True, "disk_free_gb": self.disk, "disk_total_gb": 200.0, "datasets": self.datasets,
                "gpus": [{"name": "RTX 5090", "memory_used_mb": 9000, "memory_total_mb": 32000, "utilization": 97,
                          "temperature": self.temp}],
                "job_running": self.running is not None, "queue": {"paused": False, "waiting": [], "recent": []},
                "jobs": jobs}
        if self.jobs:
            name = self.running or list(self.jobs)[-1]
            job = self.jobs[name]
            snap["job"] = {**{k: v for k, v in job.items() if k != "final"}, "loss": job["avg_loss"], "lr": 1e-4}
            snap["series"] = {"losses": [[job["step"], job["avg_loss"]]], "probes": []}
        return snap

    def answer(self, args, config):
        self.calls.append(tuple(args))
        if self.down:
            return 255, b"", b""
        command = args[0]
        if command == "snapshot":
            return 0, self.snapshot(), b""
        if command == "start":
            name = args[args.index("--job") + 1]
            if self.refuse:
                return 1, b"", f"[refused] {self.refuse}".encode()
            if "--dry-run" in args:
                return 0, {"job": name, "dry_run": True, "steps": 100, "arch": "krea2", "changed": {}}, b""
            self.configs[name] = __import__("yaml").safe_load(config)  # the instance reads it as YAML
            self.run(name)
            return 0, {"job": name, "state": "running"}, b""
        if command == "record":
            job = self.jobs[args[1]]
            return 0, {"job": args[1], "run_id": job["run_id"], "config": {"optimizer": "keel5", "steps": job["total"]},
                       "status": {"step": job["step"], "likeness": {"best": job.get("best"), "best_step": 80}},
                       "probes": [{"step": 50, "combined_ema": 40.0}], "losses": [[1, 0.5]]}, b""
        if command == "files":
            kinds = [args[i + 1] for i, a in enumerate(args) if a == "--what"]
            return 0, {"base": "/out", "files": [{"path": f"{args[1]}/{kind}.bin", "size": 5} for kind in kinds]}, b""
        if command == "stop":
            return 0, {"job": self.running, "state": "stopping"}, b""
        if command == "ask":
            return 0, {"job": self.running, "asked": args[1]}, b""
        if command == "config":
            return 0, {"steps": 50, "optimizer": "adamw"}, b""
        raise AssertionError(f"unexpected {args}")


class FakeRemote:
    def __init__(self, machine):
        self.machine = machine
        self.conn = {"id": machine.id, "host": "h", "port": 1}

    def run(self, shell, data=None, in_folder=True, retry=True):
        down = self.machine.down or getattr(self.machine, "probe_fails", False)
        return SimpleNamespace(returncode=255 if down else 0, stdout=b"", stderr=b"ssh: connect refused" if down else b"")

    def agent(self, *args, config=None, retry=True):
        self.retry = retry
        code, out, err = self.machine.answer(args, config)
        return SimpleNamespace(returncode=code, stdout=out if isinstance(out, bytes) else json.dumps(out).encode(),
                               stderr=err)

    def agent_json(self, *args):
        done = self.agent(*args)
        if done.returncode != 0:
            raise SystemExit(done.stderr.decode() or "failed")
        return json.loads(done.stdout)


def listing(machines, **status):
    return [{"id": m.id, "actual_status": status.get(str(m.id), "running"), "gpu_name": "RTX 5090", "dph_total": 0.9,
             "extra_env": [["RULZ_REPO", "x"]], "image_uuid": "vastai/pytorch"} for m in machines]


class FakeFiles:
    """rulz_files without ssh: its hashing and names are the real ones (target_for), its uploads are written down with
    whether the run had been started on that instance by then."""

    FilesError = rulz_files.FilesError

    def __init__(self, machines):
        self.machines, self.uploaded, self.fail = machines, [], None

    def target_for(self, path, **kw):
        return rulz_files.target_for(path, **kw)

    def _up(self, remote_, kind, path, dest):
        if self.fail:
            raise self.fail
        started = any(c[0] == "start" for c in self.machines[str(remote_.machine.id)].calls)
        self.uploaded.append((remote_.machine.id, kind, Path(path).name, dest, started))
        return {"dest": dest}

    def upload_file(self, remote_, path, dest=None, **kw):
        return self._up(remote_, "file", path, dest)

    def upload_tree(self, remote_, path, target=None, **kw):
        return self._up(remote_, "folder", path, target["dest"])


class World:
    """A fleet over fake machines, with the files it fetched and sent written down."""

    def __init__(self, tmp_path, *ids):
        self.machines = {str(i): Machine(i) for i in ids}
        self.files = FakeFiles(self.machines)
        self.listed = lambda: listing(self.machines.values())
        self.fetched: list[tuple] = []
        self.sent: list[tuple] = []
        self.clock = Clock()
        self.fleet = self.new_fleet(tmp_path)
        self.fleet.discover()

    def new_fleet(self, tmp_path):
        def fetch(target, base, files, dest):
            self.fetched.append((target.machine.id, sorted(files)))
            for name in files:
                (dest / name).parent.mkdir(parents=True, exist_ok=True)
                (dest / name).write_bytes(b"12345")

        return Fleet(home=tmp_path / "fleet", connect=lambda inst: FakeRemote(self.machines[str(inst["id"])]),
                     list_instances=lambda: self.listed(), fetch=fetch,
                     send=lambda target, items, where, hidden=True, **kw: self.sent.append(
                         (target.machine.id, [name for _, name in items], where)), now=self.clock, files=self.files)

    def tick(self, seconds=30.0):
        self.clock.t += seconds
        snaps = self.fleet.tick()
        self.fleet.drain()
        return snaps

    def kinds(self, *wanted):
        return [e for e in self.fleet.events() if not wanted or e["kind"] in wanted]

    def starts(self, iid):
        return [c[c.index("--job") + 1] for c in self.machines[str(iid)].calls
                if c[0] == "start" and "--dry-run" not in c]


@pytest.fixture
def world(tmp_path):
    return World(tmp_path, 1, 2)


# ---------------------------------------------------------------- instances


def test_running_rulztrainer_instances_join_and_a_destroyed_one_is_marked_gone(world):
    insts = world.fleet.read()["instances"]
    assert sorted(insts) == ["1", "2"] and insts["1"]["gpu"] == "RTX 5090" and insts["1"]["dph"] == 0.9
    world.machines["2"].run("a")
    world.tick()
    world.listed = lambda: listing([world.machines["1"]])
    world.fleet.discover()
    assert world.fleet.read()["instances"]["2"]["gone"]
    lost = world.fleet.runs(instance=2)[0]
    assert lost["state"] == "lost" and "destroyed" in lost["error"]
    assert [e["kind"] for e in world.kinds("instance_gone", "run_lost")] == ["instance_gone", "run_lost"]
    assert "2" not in world.tick()  # a gone instance is not looked at


def test_a_removed_instance_stays_out_until_it_is_added_again(world):
    world.fleet.remove_instance(2)
    world.fleet.discover()
    assert sorted(world.fleet.read()["instances"]) == ["1"]
    world.fleet.add_instance(2, label="spare")
    assert world.fleet.read()["instances"]["2"]["label"] == "spare"


def test_a_run_going_on_an_instance_taken_out_of_the_fleet_does_not_stay_running(world):
    """Nothing looks at an instance that left the fleet, so its run would say "running" for good and could never be
    forgotten or removed (the Runs page: "Running", "Instance gone")."""
    world.machines["2"].run("a")
    world.tick()
    key = world.fleet.runs(instance=2)[0]["key"]
    world.fleet.remove_instance(2)
    rec = world.fleet.load_run(key)
    assert rec["state"] == "lost" and rec["error"] == fleet_module.ORPHAN_NOTE and rec["ended"] and not rec["final_pull"]
    assert world.kinds("run_lost") == []  # (nothing happened to the run: no alert)
    world.tick()
    assert world.fleet.load_run(key)["state"] == "lost" and world.starts(1) == []  # (not continued anywhere either)
    world.fleet.forget_run(key)
    assert world.fleet.load_run(key) is None


def test_an_instance_that_comes_back_into_the_fleet_brings_its_run_back(world):
    world.machines["2"].run("a")
    world.tick()
    key = world.fleet.runs(instance=2)[0]["key"]
    world.fleet.remove_instance(2)
    world.fleet.add_instance(2)
    world.tick()
    rec = world.fleet.load_run(key)
    assert rec["state"] == "running" and "error" not in rec  # (the same run still goes: looked at again)
    world.machines["2"].finish(best=71.0)
    world.tick()
    assert world.fleet.load_run(key)["state"] == "done"
    assert [e["run"] for e in world.kinds("run_done")] == [key]
    # taken out while it went and back in after it ended: closed like any run that ended while nobody looked
    world.machines["1"].run("b")
    world.tick()
    other = world.fleet.runs(instance=1)[0]["key"]
    world.fleet.remove_instance(1)
    world.machines["1"].finish()
    world.fleet.add_instance(1)
    world.tick()
    assert world.fleet.load_run(other)["state"] == "done"
    assert [e["run"] for e in world.kinds("run_done")] == [key, other]


def test_a_record_left_running_by_an_earlier_version_is_closed_and_can_be_removed(world):
    world.machines["1"].run("b")
    world.machines["2"].run("a")
    world.tick()
    stuck, fine = world.fleet.runs(instance=2)[0]["key"], world.fleet.runs(instance=1)[0]["key"]
    with world.fleet.edit() as st:  # (what remove_instance left behind before: the instance out, its run "running")
        st["instances"].pop("2")
        st["ignored"] = ["2"]
    assert world.fleet.load_run(stuck)["state"] == "running"
    world.listed = lambda: (_ for _ in ()).throw(remote.Unreachable("no api key"))  # (vast.ai need not be asked)
    assert world.fleet.settle_orphans() == [stuck]
    assert world.fleet.load_run(stuck)["state"] == "lost" and world.fleet.load_run(fine)["state"] == "running"
    assert world.fleet.settle_orphans() == []
    world.fleet.delete_run(stuck)
    assert world.fleet.load_run(stuck) is None and world.fleet.load_run(fine)["state"] == "running"


def test_a_look_closes_such_a_record(world):
    world.machines["2"].run("a")
    world.tick()
    key = world.fleet.runs(instance=2)[0]["key"]
    with world.fleet.edit() as st:
        st["instances"].pop("2")
    world.tick()
    assert world.fleet.load_run(key)["state"] == "lost" and world.kinds("run_lost") == []


def test_forget_and_remove_close_such_a_record_themselves(world):
    world.machines["2"].run("a")
    world.tick()
    world.machines["2"].finish()
    world.machines["2"].run("c")
    world.tick()
    a, c = sorted(r["key"] for r in world.fleet.runs(instance=2))
    with world.fleet.edit() as st:
        st["instances"].pop("2")
    assert world.fleet.load_run(c)["state"] == "running"
    world.fleet.forget_run(c)  # (no look and no list read came first)
    assert world.fleet.load_run(c) is None and world.fleet.load_run(a)["state"] == "done"


def test_a_record_that_says_running_on_an_instance_marked_gone_is_closed_too(world):
    """discover closes a gone instance's runs itself; a record that says running all the same is as stuck as one
    whose instance left the fleet (the Runs page shows "Instance gone" for both)."""
    world.machines["2"].run("a")
    world.tick()
    key = world.fleet.runs(instance=2)[0]["key"]
    with world.fleet.edit() as st:
        st["instances"]["2"].update(gone=world.fleet.now(), status="exited")
    assert world.fleet.load_run(key)["state"] == "running"
    assert world.fleet.settle_orphans() == [key]
    rec = world.fleet.load_run(key)
    assert rec["state"] == "lost" and rec["error"] == "the instance is exited" and rec["lost_intended"] is None
    assert world.kinds("run_lost") == []
    world.fleet.forget_run(key)


def test_a_destroyed_instance_still_loses_its_run_with_the_alert(world):
    world.machines["2"].run("a")
    world.tick()
    world.listed = lambda: listing([world.machines["1"]])
    world.tick()  # (the look settles first, then asks vast.ai: the run is lost by discover, with its event)
    world.fleet.discover()
    lost = world.fleet.runs(instance=2)[0]
    assert lost["state"] == "lost" and "destroyed" in lost["error"]
    assert [e["run"] for e in world.kinds("run_lost")] == [lost["key"]]
    assert world.fleet.settle_orphans() == []


def test_the_overview_says_when_each_instance_joined_the_fleet(world):
    """The GPUs page calls an instance "no longer on the account" only when the account was read well after this."""
    world.tick()
    lines = world.fleet.overview()["instances"]
    assert lines and all(line["added"] == world.fleet.read()["instances"][str(line["id"])]["added"] for line in lines)
    assert all(isinstance(line["added"], (int, float)) for line in lines)


def test_a_run_whose_instance_is_in_the_fleet_is_never_closed_this_way(world):
    """Off, out of reach or rebooting: the fleet still looks after the instance, and its own rules decide."""
    world.machines["1"].run("b")
    world.machines["2"].run("a")
    world.tick()
    world.fleet.set_instance(1, enabled=False)
    world.machines["2"].down = True
    world.tick()
    assert world.fleet.settle_orphans() == []
    with world.fleet.edit() as st:
        st["instances"]["2"]["rebooting"] = {"since": world.fleet.now()}
    assert world.fleet.settle_orphans() == []
    assert {r["state"] for r in world.fleet.runs()} == {"running"}
    with pytest.raises(Refused, match="still going"):
        world.fleet.forget_run(world.fleet.runs(instance=1)[0]["key"])
    with pytest.raises(Refused, match="still going"):
        world.fleet.delete_run(world.fleet.runs(instance=2)[0]["key"])


def test_nothing_is_closed_while_the_state_file_cannot_be_read(world):
    world.machines["2"].run("a")
    world.tick()
    key = world.fleet.runs(instance=2)[0]["key"]
    good = world.fleet.state_file.read_bytes()
    world.fleet.state_file.write_text("{not json", encoding="utf-8")
    world.fleet.bak_file.unlink(missing_ok=True)
    assert world.fleet.settle_orphans() == [] and world.fleet.load_run(key)["state"] == "running"
    world.fleet.state_file.write_bytes(good)
    world.fleet.bak_file.write_text(json.dumps({"instances": {}}), encoding="utf-8")
    world.fleet.state_file.write_text("{not json", encoding="utf-8")  # (restored from a backup that is out of date)
    assert world.fleet.settle_orphans() == [] and world.fleet.load_run(key)["state"] == "running"


def test_vast_out_of_reach_is_a_note_not_a_failure(world):
    def nothing():
        raise remote.Unreachable("no api key")

    world.listed = nothing
    assert "no api key" in world.fleet.discover()
    assert world.fleet.overview()["discover_error"] == "no api key"
    assert sorted(world.tick()) == ["1", "2"]


def test_an_instance_out_of_reach_is_said_once_and_keeps_its_last_look(world):
    world.machines["1"].run("a", step=40)
    world.tick()
    world.machines["1"].down = True
    world.tick()
    world.tick()
    assert [e["kind"] for e in world.kinds("instance_down", "instance_up")] == ["instance_down"]
    view = world.fleet.overview()["instances"][0]
    assert view["state"] == "unreachable" and view["disk_free_gb"] == 80.0
    assert world.fleet.runs(instance=1)[0]["state"] == "running"  # nobody knows better
    world.machines["1"].down = False
    world.tick()
    assert world.kinds("instance_down", "instance_up")[-1]["kind"] == "instance_up"
    assert world.fleet.overview()["instances"][0]["state"] == "running"


# ---------------------------------------------------------------- runs on record


def test_a_run_is_recorded_while_it_goes_and_closed_when_it_ends(world):
    machine = world.machines["1"]
    machine.run("a", step=10)
    world.tick()
    rec = world.fleet.runs()[0]
    assert rec["state"] == "running" and rec["job"] == "a" and rec["instance"] == 1 and rec["step"] == 10
    assert rec["config"] == {"optimizer": "keel5", "steps": 100}  # fetched once the run was seen
    assert rec["cost"] == pytest.approx(10 / 3600 * 0.9, abs=1e-3)
    machine.finish(best=55.5)
    world.tick()
    rec = world.fleet.runs()[0]
    assert rec["state"] == "done" and rec["step"] == 100 and rec["best"] == 55.5 and rec["ended"]
    assert rec["probes"] == [{"step": 50, "combined_ema": 40.0}]
    assert [e["kind"] for e in world.kinds("run_started", "run_done")] == ["run_started", "run_done"]
    assert world.kinds("run_done")[0]["best"] == 55.5


def test_a_job_name_used_again_is_a_new_run(world):
    machine = world.machines["1"]
    machine.run("a")
    world.tick()
    machine.finish()
    world.tick()
    machine.run("a")
    world.tick()
    assert sorted(r["state"] for r in world.fleet.runs(job="a")) == ["done", "running"]


def test_runs_already_on_an_instance_are_taken_into_the_history_without_events(world):
    machine = world.machines["1"]
    machine.run("old")
    machine.finish("error", error="boom")
    world.tick()
    rec = world.fleet.find_run("old")
    assert rec["state"] == "error" and rec["imported"]
    assert not world.kinds("run_started", "run_failed", "run_done")
    # its files come by the download rules, like a closed run's
    assert world.fetched and rec["downloaded"] and rec["pulled_final"] and not rec["final_pull"]


def test_an_imported_run_with_every_download_rule_off_is_not_pulled(world):
    world.fleet.set_download({k: "off" for k in fleet_module.DOWNLOAD_KINDS})
    machine = world.machines["1"]
    machine.run("old")
    machine.finish()
    world.tick()
    world.tick()
    rec = world.fleet.find_run("old")
    assert rec["imported"] and not world.fetched and not rec.get("downloaded") and not rec["final_pull"]


def test_pull_now_fetches_the_asked_kinds(world):
    world.machines["1"].run("a")
    world.tick()
    result = world.fleet.pull_now(world.fleet.find_run("a")["key"], ["best", "loras"])
    assert result["fetched"] == 2 and "error" not in result
    assert ("pull", world.fleet.find_run("a")["key"]) not in world.fleet.busy


def test_pull_now_refuses_while_the_looker_pulls_the_same_run(world):
    world.machines["1"].run("a")
    world.tick()
    key = world.fleet.find_run("a")["key"]
    world.fleet.busy.add(("pull", key))
    with pytest.raises(Refused, match="already going"):
        world.fleet.pull_now(key, ["logs"])
    assert ("pull", key) in world.fleet.busy  # the looker's mark is not ours to drop


def test_pull_now_says_so_when_the_instance_is_gone(world):
    world.machines["2"].run("b")
    world.tick()
    key = world.fleet.find_run("b")["key"]
    world.listed = lambda: listing([world.machines["1"]])
    world.fleet.discover()
    with pytest.raises(Refused, match="Instance 2 is gone"):
        world.fleet.pull_now(key, ["logs"])
    with pytest.raises(Refused, match="No run"):
        world.fleet.pull_now("nope", ["logs"])


def test_pull_now_drops_its_mark_when_the_pull_fails(world):
    world.machines["1"].run("a")
    world.tick()
    key = world.fleet.find_run("a")["key"]
    world.machines["1"].down = True
    result = world.fleet.pull_now(key, ["logs"])
    assert result.get("error") and ("pull", key) not in world.fleet.busy


@pytest.mark.parametrize("bad", ["a/status.json:x", "a/CON", "a/nul.txt", "b/best.bin", "//server/share/x"])
def test_pull_refuses_a_listing_naming_a_stream_a_device_or_another_run(world, bad):
    """4.14.1 review: the listing is checked as text before any file here is looked at or fetched."""
    world.machines["1"].run("a")
    world.tick()
    key = world.fleet.find_run("a")["key"]
    answer = world.machines["1"].answer

    def bad_files(args, config):
        if args[0] == "files":
            return 0, {"base": "/out", "files": [{"path": bad, "size": 5}]}, b""
        return answer(args, config)

    world.machines["1"].answer = bad_files
    world.fetched.clear()
    result = world.fleet.pull_now(key, ["best"])
    assert "nothing was downloaded" in result.get("error", "") and not world.fetched


def test_download_progress_is_shared_and_manual(world, tmp_path):
    world.machines["1"].run("a")
    world.tick()
    key = world.fleet.find_run("a")["key"]
    other = world.new_fleet(tmp_path)
    seen = []

    def fetch(target, base, files, dest, *, progress):
        world.clock.t += 2
        progress(3, 1)
        seen.extend(other.downloads())

    world.fleet.fetch = fetch
    world.fleet.pull_now(key, ["best", "loras"])
    going = next(item for item in seen if item["run"] == key)
    assert (going["state"], going["bytes_done"], going["bytes_total"]) == ("going", 3, 10)
    assert (going["files_done"], going["files_total"], going["manual"]) == (1, 2, True)
    done = other.downloads()[0]
    assert (done["state"], done["files_done"], done["bytes_done"], done["fetched"]) == ("done", 2, 10, 2)
    assert done["speed"] > 0 and done["pid"] > 0
    world.clock.t += 16
    assert other.downloads() == []


def test_download_stale_and_failure(world):
    world.machines["1"].run("a")
    world.tick()
    key = world.fleet.find_run("a")["key"]
    now = world.clock()
    world.fleet._write_json(world.fleet.downloads_file, {key: {"run": key, "state": "going", "updated": now}})
    world.clock.t += 61
    stale = world.fleet.downloads()[0]
    assert stale["state"] == "failed" and stale["error"] == "stopped answering"
    world.clock.t += 10  # a stale entry stays `keep` (15 s) after it went stale (60 s), then goes
    assert world.fleet.downloads()[0]["error"] == "stopped answering"
    world.fleet._download_write({"run": "other", "state": "done", "updated": world.clock()})
    assert {e["run"] for e in world.fleet.downloads()} == {key, "other"}  # a write keeps it for the same time
    world.clock.t += 6
    assert [e["run"] for e in world.fleet.downloads()] == ["other"]
    world.machines["1"].down = True
    result = world.fleet.pull_now(key, ["logs"])
    failed = world.fleet.downloads()[0]
    assert failed["state"] == "failed" and failed["error"] == result["error"] and failed["manual"]


def test_empty_pull_is_recorded(world):
    world.machines["1"].run("a")
    world.tick()
    key = world.fleet.find_run("a")["key"]
    world.fleet.pull_now(key, ["best"])
    world.fleet.pull_now(key, ["best"])
    entry = world.fleet.downloads()[0]
    assert (entry["state"], entry["files_total"], entry["bytes_total"]) == ("done", 0, 0)


def test_a_failed_and_a_killed_run_say_so(world):
    world.machines["1"].run("a")
    world.machines["2"].run("b")
    world.tick()
    world.machines["1"].finish("error", error="CUDA out of memory")
    world.machines["2"].finish("ended")
    world.tick()
    by_kind = {e["kind"]: e for e in world.kinds("run_failed", "run_ended")}
    assert by_kind["run_failed"]["error"] == "CUDA out of memory" and by_kind["run_ended"]["job"] == "b"


def test_a_run_can_be_forgotten_but_not_while_it_goes(world):
    world.machines["1"].run("a")
    world.tick()
    with pytest.raises(Refused, match="still going"):
        world.fleet.forget_run("a")
    world.machines["1"].finish()
    world.tick()
    world.fleet.forget_run("a")
    assert world.fleet.runs() == []


def _finished_run_with_files(world, job="a"):
    """A finished run whose downloaded folder (two files) lies in the fleet's downloads root; its record key."""
    world.machines["1"].run(job)
    world.tick()
    world.machines["1"].finish()
    world.tick()
    rec = world.fleet.find_run(job)
    folder = world.fleet.pulls / str(rec["instance"]) / job
    (folder / "probes").mkdir(parents=True)
    (folder / "log.txt").write_bytes(b"x" * 1000)
    (folder / "probes" / "p.png").write_bytes(b"y" * 500)
    world.fleet.update_run(rec["key"], lambda r: r.update(folder=str(folder)))
    return rec["key"], folder


@pytest.fixture
def bin_calls(monkeypatch):
    calls = []

    def fake_bin(path):
        calls.append(Path(path))
        import shutil

        shutil.rmtree(path)
        return True

    monkeypatch.setattr(fleet_module, "move_to_recycle_bin", fake_bin)
    return calls


def test_delete_run_bins_the_folder_and_drops_the_record(world, bin_calls):
    key, folder = _finished_run_with_files(world)
    result = world.fleet.delete_run(key)
    assert bin_calls == [folder.resolve()]
    assert (result["job"], result["binned"], result["folder"]) == ("a", True, str(folder.resolve()))
    assert result["mb"] == 0.0 and not folder.exists()  # 1500 bytes round to 0.0 MB
    assert world.fleet.runs() == []
    assert not world.fleet.pulls.joinpath("1").exists()  # the emptied instance folder goes too
    assert world.fleet.pulls.is_dir() or not world.fleet.pulls.exists()


def test_delete_run_with_expect_folder_removes_only_the_confirmed_folder(world, bin_calls):
    key, folder = _finished_run_with_files(world)
    other = folder.parent / "elsewhere"
    other.mkdir()
    (other / "x.bin").write_bytes(b"1")
    with pytest.raises(Refused, match="folder changed"):
        world.fleet.delete_run(key, expect_folder=str(other.resolve()))  # (not the one that was confirmed)
    with pytest.raises(Refused, match="folder changed"):
        world.fleet.delete_run(key, expect_folder=None)  # (confirmed as having no files, but it has)
    assert bin_calls == [] and folder.is_dir() and world.fleet.load_run(key) is not None
    world.fleet.update_run(key, lambda r: r.update(folder=str(other)))  # (the record moved to another folder)
    with pytest.raises(Refused, match="folder changed"):
        world.fleet.delete_run(key, expect_folder=str(folder.resolve()))
    assert bin_calls == [] and other.is_dir()
    world.fleet.update_run(key, lambda r: r.update(folder=str(folder)))
    result = world.fleet.delete_run(key, expect_folder=str(folder.resolve()))
    assert bin_calls == [folder.resolve()] and result["binned"] and world.fleet.load_run(key) is None


def test_delete_run_keeps_an_instance_folder_that_still_holds_other_runs(world, bin_calls):
    key, folder = _finished_run_with_files(world)
    (folder.parent / "other").mkdir()
    world.fleet.delete_run(key)
    assert folder.parent.is_dir() and (folder.parent / "other").is_dir()


def test_delete_run_measures_megabytes(world, bin_calls):
    key, folder = _finished_run_with_files(world)
    (folder / "big.bin").write_bytes(b"z" * 2_500_000)
    assert world.fleet.delete_run(key)["mb"] == 2.5


def test_delete_run_refuses_a_running_run(world, bin_calls):
    world.machines["1"].run("a")
    world.tick()
    with pytest.raises(Refused, match="still going"):
        world.fleet.delete_run("a")
    assert bin_calls == [] and len(world.fleet.runs()) == 1


def test_delete_run_refuses_while_a_download_goes(world, bin_calls):
    key, folder = _finished_run_with_files(world)
    world.fleet._download_write({"run": key, "state": "going", "updated": world.clock(), "pid": 1})
    with pytest.raises(Refused, match="download"):
        world.fleet.delete_run(key)
    world.fleet._write_json(world.fleet.downloads_file, {})
    world.fleet.busy.add(("pull", key))  # a download started by this program
    with pytest.raises(Refused, match="download"):
        world.fleet.delete_run(key)
    assert bin_calls == [] and folder.exists() and len(world.fleet.runs()) == 1


def test_delete_run_never_touches_a_folder_outside_the_downloads_root(world, bin_calls, tmp_path):
    key, _ = _finished_run_with_files(world)
    outside = tmp_path / "precious"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    world.fleet.update_run(key, lambda r: r.update(folder=str(outside)))
    result = world.fleet.delete_run(key)  # the record goes, the foreign folder stays
    assert result["folder"] is None and not result["binned"] and bin_calls == []
    assert (outside / "keep.txt").read_text() == "keep" and world.fleet.runs() == []


def test_delete_run_leaves_the_downloads_root_itself_alone(world, bin_calls):
    key, _ = _finished_run_with_files(world)
    world.fleet.update_run(key, lambda r: r.update(folder=str(world.fleet.pulls)))
    (world.fleet.pulls / "mine.txt").write_text("keep")
    world.fleet.delete_run(key)
    assert bin_calls == [] and (world.fleet.pulls / "mine.txt").exists() and world.fleet.runs() == []


def test_delete_run_with_a_missing_folder_just_drops_the_record(world, bin_calls):
    key, folder = _finished_run_with_files(world)
    import shutil

    shutil.rmtree(folder)
    result = world.fleet.delete_run(key)
    assert result["folder"] is None and bin_calls == [] and world.fleet.runs() == []


def test_delete_run_keeps_the_record_when_the_bin_fails(world, monkeypatch):
    key, folder = _finished_run_with_files(world)

    def broken(path):
        raise OSError("bin is full")

    monkeypatch.setattr(fleet_module, "move_to_recycle_bin", broken)
    with pytest.raises(Refused, match="bin is full"):
        world.fleet.delete_run(key)
    assert folder.exists() and len(world.fleet.runs()) == 1


def test_move_to_recycle_bin_without_a_bin_removes_the_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(fleet_module, "WINDOWS", False)
    folder = tmp_path / "gone"
    folder.mkdir()
    (folder / "f").write_text("x")
    assert fleet_module.move_to_recycle_bin(folder) is False and not folder.exists()


# ---------------------------------------------------------------- the queue


def test_a_queued_run_goes_to_the_first_idle_instance_and_the_next_to_whoever_finishes(world):
    world.machines["1"].run("busy1")
    world.machines["2"].run("busy2")
    world.tick()
    for name in ("q1", "q2", "q3"):
        world.fleet.enqueue(name, {"steps": 100})
    world.tick()
    assert world.starts(1) == [] and world.starts(2) == []  # nobody idle
    world.machines["2"].finish()
    world.tick()
    assert world.starts(2) == ["q1"] and world.starts(1) == []
    world.tick()
    assert world.starts(2) == ["q1"]  # it is busy with q1 now
    world.machines["1"].finish()
    world.tick()
    assert world.starts(1) == ["q2"]
    world.machines["2"].finish()
    world.tick()
    assert world.starts(2) == ["q1", "q3"]
    assert world.fleet.read()["queue"]["waiting"] == []
    assert [e["job"] for e in world.kinds("dispatched")] == ["q1", "q2", "q3"]
    assert world.kinds("queue_empty")
    assert world.machines["2"].configs["q1"] == {"steps": 100}


def test_two_idle_instances_take_two_runs_in_one_look(world):
    world.fleet.enqueue("q1", {"steps": 1})
    world.fleet.enqueue("q2", {"steps": 1})
    world.tick()
    assert world.starts(1) == ["q1"] and world.starts(2) == ["q2"]


def test_a_run_for_one_instance_waits_for_it(world):
    world.machines["2"].run("busy")
    world.fleet.enqueue("only2", {"steps": 1}, instance=2)
    world.fleet.enqueue("any", {"steps": 1})
    world.tick()
    assert world.starts(1) == ["any"] and world.starts(2) == []
    world.machines["2"].finish()
    world.tick()
    assert world.starts(2) == ["only2"]


def test_a_paused_queue_and_an_instance_on_hold_start_nothing(world):
    world.fleet.enqueue("q1", {"steps": 1})
    world.fleet.queue_edit("pause")
    world.tick()
    assert world.starts(1) == []
    world.fleet.queue_edit("resume")
    world.fleet.set_instance(1, accept=False)
    world.tick()
    assert world.starts(1) == [] and world.starts(2) == ["q1"]


def test_an_instance_with_its_own_queue_waiting_or_no_webui_is_not_idle(world):
    snap = dict(world.machines["1"].snapshot(), ok=True, polled=world.clock())
    inst = world.fleet.read()["instances"]["1"]
    assert world.fleet.idle(inst, snap)
    assert not world.fleet.idle(inst, dict(snap, webui_running=False))
    assert not world.fleet.idle(inst, dict(snap, queue={"waiting": [{"id": "x", "job": "theirs"}]}))
    assert not world.fleet.idle(inst, dict(snap, ok=False))
    assert not world.fleet.idle(inst, dict(snap, tests_running=1))  # a LoRA test holds its GPU
    assert world.fleet.idle(inst, dict(snap, tests_running=0))
    assert not world.fleet.idle(dict(inst, settled=snap["polled"] + 1), snap)  # a look from before our last start


def test_an_instance_whose_own_queue_stopped_says_which_run_and_why(world):
    world.tick()
    snaps = world.fleet.snapshots()
    queue = {"paused": True, "waiting": [{"id": "x", "job": "theirs"}],
             "recent": [{"id": "x", "job": "theirs", "error": "Not started: turbo_lora: /workspace/loras/k.safetensors"}]}
    assert fleet_module.queue_stopped(dict(snaps["1"], queue=queue)) == \
        {"job": "theirs", "error": "Not started: turbo_lora: k.safetensors"}
    assert fleet_module.queue_stopped(dict(snaps["1"], queue=dict(queue, paused=False))) is None
    assert fleet_module.queue_stopped(dict(snaps["1"], queue=dict(queue, recent=[]))) is None  # (paused by hand)
    assert fleet_module.queue_stopped({}) is None
    assert all("queue_stopped" not in i for i in world.fleet.overview()["instances"])


def test_a_refused_run_tries_the_next_instance_and_refused_by_all_is_set_aside(world):
    world.machines["1"].refuse = "Dataset folder not found: datasets/x"
    world.fleet.enqueue("q1", {"steps": 1})
    world.tick()
    assert world.starts(2) == [] and world.fleet.read()["queue"]["waiting"][0]["refused_by"] == ["1"]
    world.machines["2"].refuse = "Dataset folder not found: datasets/x"
    world.tick()
    q = world.fleet.read()["queue"]
    assert q["waiting"] == [] and "Dataset folder not found" in q["recent"][0]["error"]
    failed = world.kinds("dispatch_failed")
    assert len(failed) == 1 and failed[0]["job"] == "q1" and failed[0]["instance"] == 2


def test_a_run_sent_to_an_instance_that_dropped_out_goes_back_to_the_head_of_the_queue(world):
    world.fleet.set_instance(2, enabled=False)
    world.fleet.enqueue("q1", {"steps": 1})
    world.fleet.enqueue("q2", {"steps": 1})
    machine = world.machines["1"]
    answer = machine.answer
    machine.answer = lambda args, config: (255, b"", b"") if args[0] == "start" else answer(args, config)
    world.tick()
    assert [e["job"] for e in world.fleet.read()["queue"]["waiting"]] == ["q1", "q2"]
    assert not world.kinds("dispatch_failed")
    machine.answer = answer
    world.tick()
    assert world.starts(1) == ["q1"]


def test_a_start_whose_connection_dropped_after_it_landed_is_not_sent_again(world):
    world.fleet.set_instance(2, enabled=False)
    world.fleet.enqueue("q1", {"steps": 1})
    machine = world.machines["1"]
    answer = machine.answer

    def lands_then_drops(args, config):
        if args[0] == "start":
            answer(args, config)  # the run is queued and starts there; the reply never comes back
            return 255, b"", b""
        return answer(args, config)

    machine.answer = lands_then_drops
    world.tick()
    q = world.fleet.read()["queue"]
    assert q["waiting"] == [] and q["active"] == [] and world.starts(1) == ["q1"]
    assert [e["job"] for e in world.kinds("dispatched")] == ["q1"]
    assert [c[0] for c in machine.calls].count("start") == 1


def test_a_start_that_cannot_be_confirmed_stays_with_its_instance_until_it_can(world):
    """The start's answer is lost and the instance can't be asked: the run may be there, so no other instance takes
    it; once the instance answers, it is asked first and the run is not started again."""
    world.fleet.enqueue("q1", {"steps": 1})
    one, two = world.machines["1"], world.machines["2"]
    answer = one.answer

    def lands_then_goes_dark(args, config):
        if args[0] == "start":
            answer(args, config)
            one.down = True  # the reply and the next look are both lost
            return 255, b"", b""
        return answer(args, config)

    one.answer = lands_then_goes_dark
    two.down = True  # busy elsewhere: only instance 1 is free for the first tick
    world.tick()
    q = world.fleet.read()["queue"]
    assert [(e["job"], e.get("uncertain")) for e in q["waiting"]] == [("q1", "1")]
    two.down = False
    world.tick()  # instance 2 is free, but the run may be on instance 1
    assert world.starts(2) == [] and world.fleet.read()["queue"]["waiting"][0]["uncertain"] == "1"
    one.down = False
    one.answer = answer
    world.tick()
    q = world.fleet.read()["queue"]
    assert q["waiting"] == [] and q["active"] == [] and world.starts(1) == ["q1"]  # asked, not started twice
    assert [e["job"] for e in world.kinds("dispatched")] == ["q1"]


def test_a_run_settled_after_an_unanswered_start_keeps_its_own_download_rule(world):
    """Settled from the look that finds it running, before that look makes its record: the record has the entry's
    rule and label (they were lost when the run was settled after the record was made)."""
    world.fleet.set_download({k: "off" for k in fleet_module.DOWNLOAD_KINDS})
    world.fleet.enqueue("q1", {"steps": 1}, download={"loras": "end"}, label="mine")
    one, two = world.machines["1"], world.machines["2"]
    answer = one.answer

    def lands_then_goes_dark(args, config):
        if args[0] == "start":
            answer(args, config)
            one.down = True
            return 255, b"", b""
        return answer(args, config)

    one.answer, two.down = lands_then_goes_dark, True
    world.tick()
    assert world.fleet.read()["queue"]["waiting"][0]["uncertain"] == "1"
    one.down, one.answer = False, answer
    world.tick()
    rec, = world.fleet.runs(job="q1")
    assert rec.get("download") == {"loras": "end"} and rec.get("label") == "mine"
    one.finish()
    world.tick()
    assert world.fetched == [(1, ["q1/loras.bin"])] and world.starts(1) == ["q1"]


def test_an_earlier_run_of_the_same_name_is_no_sign_that_a_start_got_there(world):
    """Only the instance's queue history (a start since the one sent) settles a run that already ended."""
    from rulz_fleet import Fleet as F

    snap = {"queue": {"waiting": [], "recent": [{"job": "q1", "started": 1000.0}]}, "now": 2000.0,
            "jobs": [{"job": "q1", "modified": 2000}], "job_running": False}
    assert F.found_there(snap, "q1", since=1500.0, local_now=2000.0) == ""  # the folder was written, not started
    assert F.found_there(snap, "q1", since=990.0, local_now=2000.0) == "done"
    assert F.found_there(dict(snap, now=2600.0), "q1", since=400.0, local_now=2000.0) == "done"  # clocks 600 s apart
    assert F.found_there(dict(snap, now=2600.0), "q1", since=500.0, local_now=2000.0) == ""
    assert F.found_there(dict(snap, now=1400.0), "q1", since=1500.0, local_now=2000.0) == "done"


def test_a_dataset_changed_here_goes_beside_the_copy_a_run_may_be_reading(world, tmp_path):
    from rulz_fleet import point_at_pushed

    local = tmp_path / "set"
    local.mkdir()
    (local / "a.png").write_bytes(b"x")
    world.fleet.set_instance(2, enabled=False)
    machine = world.machines["1"]
    machine.datasets = ["set"]
    sends = []
    world.fleet.send = lambda target, items, where, hidden=True, **kw: sends.append((items[0][1], kw))
    world.fleet.enqueue("q1", point_at_pushed({"steps": 1, "dataset_dir": str(local)}, [local]), push=[local])
    snap = machine.snapshot
    machine.snapshot = lambda: dict(snap(), dataset_marks={"set": "an-older-copy"})
    world.tick()
    digest = remote.dataset_digest(local)
    (name, kw), = sends
    assert name == f"set_{digest[:8]}" and kw == {"staged": True, "marks": {name: digest}}
    assert machine.configs["q1"]["dataset_dir"] == f"datasets/{name}"


def test_a_dataset_already_there_from_this_folder_is_not_sent_again(world, tmp_path):
    local = tmp_path / "set"
    local.mkdir()
    (local / "a.png").write_bytes(b"x")
    world.fleet.set_instance(2, enabled=False)
    machine = world.machines["1"]
    machine.datasets = ["set"]
    snap = machine.snapshot
    machine.snapshot = lambda: dict(snap(), dataset_marks={"set": remote.dataset_digest(local)})
    world.fleet.enqueue("q1", {"steps": 1}, push=[local])
    world.tick()
    assert world.sent == [] and world.starts(1) == ["q1"]


def test_a_dataset_is_pushed_first_when_the_instance_lacks_it(world, tmp_path):
    (tmp_path / "newset").mkdir()
    (tmp_path / "set").mkdir()
    world.fleet.set_instance(2, enabled=False)
    world.fleet.enqueue("q1", {"steps": 1}, push=[tmp_path / "newset", tmp_path / "set"])
    world.tick()
    assert world.sent == [(1, ["newset"], "datasets")] and world.starts(1) == ["q1"]
    with pytest.raises(Refused, match="Not found here"):
        world.fleet.enqueue("q2", {"steps": 1}, push=[tmp_path / "nowhere"])


def test_queue_names_cannot_repeat_and_entries_move_and_leave(world):
    world.fleet.queue_edit("pause")
    ids = [world.fleet.enqueue(name, {"steps": 1})[0]["id"] for name in ("a", "b", "c")]
    with pytest.raises(Refused, match="Already queued: b"):
        world.fleet.enqueue("b", {"steps": 1})
    world.fleet.queue_edit("move", ids[2], -2)
    assert [e["job"] for e in world.fleet.queue_view()["waiting"]] == ["c", "a", "b"]
    world.fleet.queue_edit("remove", ids[0])
    assert [e["job"] for e in world.fleet.queue_view()["waiting"]] == ["c", "b"]
    with pytest.raises(Refused, match="No waiting run"):
        world.fleet.queue_edit("remove", "nope")
    assert world.fleet.queue_edit("clear")["waiting"] == []


def test_runs_being_sent_when_the_looker_died_are_queued_again(world):
    world.fleet.enqueue("q1", {"steps": 1})
    with world.fleet.edit() as st:
        st["queue"]["active"].append(st["queue"]["waiting"].pop())
        st["instances"]["1"]["dispatching"] = {"entry": "x", "since": world.clock()}
    world.fleet.recover()
    st = world.fleet.read()
    assert [e["job"] for e in st["queue"]["waiting"]] == ["q1"] and "dispatching" not in st["instances"]["1"]
    with world.fleet.edit() as st:  # one that was being sent to an instance: it may be there, asked there first
        entry = st["queue"]["waiting"].pop()
        entry["sent_to"] = 2
        st["queue"]["active"].append(entry)
    world.fleet.recover()
    assert world.fleet.read()["queue"]["waiting"][0]["uncertain"] == "2"


# ---------------------------------------------------------------- a race over several instances

RACE = {"steps": 100, "race": True, "race_configs": [{"name": "lo", "learning_rate": 5e-5}, {"learning_rate": 1e-4},
                                                     {"name": "hi", "learning_rate": 2e-4}]}


def test_a_race_is_dealt_over_the_instances_one_part_each(world):
    entries = world.fleet.enqueue("r", RACE, split=2)
    assert [(e["job"], e["race_rows"], e["group"]) for e in entries] == [("r_part1", ["lo", "hi"], "r"),
                                                                        ("r_c2", ["c2"], "r")]
    world.tick()
    starts = {m: next(c for c in world.machines[m].calls if c[0] == "start") for m in ("1", "2")}
    assert starts["1"][starts["1"].index("--race-rows") + 1] == "lo,hi"
    assert starts["2"][starts["2"].index("--race-rows") + 1] == "c2"
    world.tick()  # the runs are seen: they carry the group
    world.machines["1"].finish(best=60.0)
    world.machines["2"].finish(best=71.0)
    world.tick()
    group = world.fleet.group("r")
    assert group["leader"] == "r_c2" and group["finished"] and [p["job"] for p in group["parts"]] == ["r_c2", "r_part1"]
    assert world.kinds("run_done")[0]["group"] == "r"


def test_more_parts_than_configurations_gives_one_run_each(world):
    assert [e["job"] for e in world.fleet.plan("r", RACE, split=9)] == ["r_lo", "r_c2", "r_hi"]


@pytest.mark.parametrize("device", [None, "", "  "])
def test_a_queued_run_whose_device_was_left_open_gets_the_instances_gpu(world, device):
    """Settings that name a GPU this computer does not list hold none: the instance's run ended as it started."""
    config = {"steps": 1, "device": device, "race_configs": [{"name": "a", "device": device}, {"name": "b"}]}
    (entry,) = world.fleet.plan("open", config)
    assert entry["config"]["device"] == "cuda:0"
    assert entry["config"]["race_configs"] == [{"name": "a"}, {"name": "b"}]
    assert config["device"] is device  # (the settings it was given are left as they are)
    for named in ({"steps": 1}, {"steps": 1, "device": "cpu"}, {"steps": 1, "device": "cuda:1"}):
        assert world.fleet.plan("named", named)[0]["config"] == named


def test_what_cannot_be_split_is_refused(world):
    with pytest.raises(Refused, match="Only a configuration race"):
        world.fleet.plan("r", {"steps": 1}, split=2)
    with pytest.raises(Refused, match="relay"):
        world.fleet.plan("r", dict(RACE, race_follow=True), split=2)
    with pytest.raises(Refused, match="two or more instances"):
        world.fleet.plan("r", RACE, split=1)
    with pytest.raises(Refused, match="names repeat"):
        world.fleet.plan("r", dict(RACE, race_configs=[{"name": "a"}, {"name": "a"}]), split=2)


# ---------------------------------------------------------------- downloads


def test_each_kind_follows_its_own_rule(world):
    world.fleet.set_instance(2, enabled=False)
    world.fleet.set_download({"logs": "during", "probes": "during", "samples": "end", "maps": "off", "best": "end",
                              "loras": "off"}, every=300)
    machine = world.machines["1"]
    machine.run("a")
    world.tick()
    assert world.fetched == [(1, ["a/logs.bin", "a/probes.bin"])]  # the first look at a running run
    world.tick(60)
    assert len(world.fetched) == 1  # not due yet
    world.fetched.clear()
    machine.finish()
    world.tick()
    assert world.fetched == [(1, ["a/best.bin", "a/samples.bin"])]  # the rest came before, at their size
    rec = world.fleet.find_run("a")
    assert rec["downloaded"] == ["best", "logs", "probes", "samples"] and not rec["final_pull"]
    assert Path(rec["folder"]).name == "a" and (Path(rec["folder"]) / "best.bin").is_file()
    world.fetched.clear()
    world.tick(1000)
    assert world.fetched == []  # an ended run is done with


def test_a_run_can_have_its_own_rule_and_a_bad_rule_is_refused(world):
    world.fleet.set_instance(2, enabled=False)
    world.fleet.set_download({k: "off" for k in fleet_module.DOWNLOAD_KINDS})
    world.fleet.enqueue("q1", {"steps": 1}, download={"loras": "end"})
    world.tick()
    world.tick()
    assert world.fetched == []
    world.machines["1"].finish()
    world.tick()
    assert world.fetched == [(1, ["q1/loras.bin"])]
    with pytest.raises(Refused, match="Not a download rule: loras=sometimes"):
        world.fleet.set_download({"loras": "sometimes"})
    with pytest.raises(Refused, match="Not a download rule"):
        world.fleet.plan("q2", {"steps": 1}, download={"everything": "end"})
    assert world.fleet.set_download({"maps": "end"}, run="q1")["download"] == {"loras": "end", "maps": "end"}


def test_a_download_that_keeps_failing_gives_up_and_says_so(world):
    world.fleet.set_instance(2, enabled=False)

    def broken(*a):
        raise OSError("disk full here")

    world.fleet.fetch = broken
    world.machines["1"].run("a")
    world.tick()
    world.machines["1"].finish()
    for _ in range(fleet_module.PULL_RETRIES + 2):
        world.tick()
    failed = world.kinds("download_failed")
    assert len(failed) == 1 and "disk full here" in failed[0]["error"]
    rec = world.fleet.find_run("a")
    assert not rec["final_pull"] and "disk full" in rec["pull_error"]


# ---------------------------------------------------------------- watches


def test_a_watch_fires_once_per_run_the_moment_the_number_is_on_that_side(world):
    world.fleet.add_watch("avg_loss", "above", 0.5, note="diverging?", by="claude")
    machine = world.machines["1"]
    machine.run("a", avg_loss=0.3, step=10)
    world.tick()
    assert world.kinds("watch") == []
    machine.jobs["a"].update(avg_loss=0.7, step=20)
    world.tick()
    machine.jobs["a"].update(avg_loss=0.9, step=30)
    world.tick()
    fired = world.kinds("watch")
    assert len(fired) == 1
    assert {k: fired[0][k] for k in ("metric", "op", "value", "actual", "instance", "job", "step", "note")} == {
        "metric": "avg_loss", "op": "above", "value": 0.5, "actual": 0.7, "instance": 1, "job": "a", "step": 20.0,
        "note": "diverging?"}
    world.machines["2"].run("b", avg_loss=0.8)  # another run: its own notice
    world.tick()
    assert [e["job"] for e in world.kinds("watch")] == ["a", "b"]


def test_a_repeating_watch_fires_again_when_the_number_comes_back(world):
    world.fleet.add_watch("avg_loss", "below", 0.2, repeat=True)
    machine = world.machines["1"]
    machine.run("a", avg_loss=0.1)
    for loss in (0.1, 0.1, 0.3, 0.15):
        machine.jobs["a"]["avg_loss"] = loss
        world.tick()
    assert [e["actual"] for e in world.kinds("watch")] == [0.1, 0.15]


def test_watches_read_the_last_probe_and_the_machine_and_keep_to_their_job_and_instance(world):
    world.fleet.add_watch("combined_ema", "below", 40.0, job="keep*")
    world.fleet.add_watch("disk_free_gb", "below", 10.0)
    world.fleet.add_watch("gpu_temp", "above", 85, instance=2)
    for iid, name in (("1", "keep_a"), ("2", "other")):
        world.machines[iid].run(name, last_probe={"step": 50, "combined_ema": 35.0}, probes_count=1)
    world.machines["1"].temp = 90
    world.machines["1"].disk = 4.0
    world.tick()
    assert [(e["metric"], e["instance"], e.get("job")) for e in world.kinds("watch")] == [
        ("combined_ema", 1, "keep_a"), ("disk_free_gb", 1, None)]
    world.machines["2"].temp = 91
    world.tick()
    assert world.kinds("watch")[-1]["metric"] == "gpu_temp"


def test_a_watch_needs_a_known_metric_and_can_be_removed(world):
    with pytest.raises(Refused, match="No metric 'losss'"):
        world.fleet.add_watch("losss", "above", 1)
    with pytest.raises(Refused, match="'above' or 'below'"):
        world.fleet.add_watch("loss", "over", 1)
    watch = world.fleet.add_watch("loss", "above", 1)
    assert world.fleet.remove_watch(watch["id"]) == 1 and world.fleet.read()["watches"] == []
    with pytest.raises(Refused):
        world.fleet.remove_watch(watch["id"])


def test_wait_gives_each_event_once_and_only_the_kinds_asked_for(world):
    world.fleet.add_watch("avg_loss", "above", 0.5)
    world.machines["1"].run("a", avg_loss=0.9)
    world.fleet.set_instance(2, enabled=False)
    world.clock.t += 60

    def sleep(seconds):
        world.clock.t += 30

    found = world.fleet.wait(sleep=sleep)
    assert [e["kind"] for e in found] == ["watch"]  # run_started is not something to wake up for
    assert world.fleet.wait(timeout=100, sleep=sleep) == []  # nothing new: the timeout
    world.machines["1"].finish()
    assert [e["kind"] for e in world.fleet.wait(timeout=1000, sleep=sleep)] == ["run_done"]
    assert [e["kind"] for e in world.fleet.wait(reader="other", kinds=("run_started",), sleep=sleep)] == ["run_started"]
    world.fleet.release()


def test_metrics_of_a_look():
    snap = {"disk_free_gb": 50.5, "gpus": [{"temperature": 70, "utilization": 99, "memory_used_mb": 100},
                                           {"temperature": 75, "utilization": 3, "memory_used_mb": 200}],
            "job_running": True,
            "job": {"step": 50, "total": 200, "avg_loss": 0.25, "elapsed": 1800.0, "done": False, "eta": None,
                    "last_probe": {"face_ema": 61.0, "since_improve": 2}}}
    m = fleet_module.metrics_of(snap, 2.0)
    assert m == {"disk_free_gb": 50.5, "gpu_temp": 75, "gpu_util": 3, "gpu_mem_mb": 200, "step": 50.0, "total": 200.0,
                 "avg_loss": 0.25, "elapsed": 1800.0, "progress": 25.0, "face_ema": 61.0, "since_improve": 2.0,
                 "cost": 1.0}
    assert set(m) <= set(fleet_module.METRICS)
    idle = fleet_module.metrics_of(dict(snap, job_running=False))
    assert "avg_loss" not in idle and idle["gpu_temp"] == 75  # a finished run's numbers are not watched


def test_a_reading_the_driver_does_not_give_is_not_zero():
    """A watch for an idle GPU (gpu_util below 10) must not fire because the driver gives no utilization."""
    look = fleet_module.read_snapshot({"disk_free_gb": 50, "gpus": [
        {"name": "RTX 3090", "memory_used_mb": 100, "memory_total_mb": None, "utilization": None}, {"utilization": 40}]})
    assert look["gpus"] == [{"name": "RTX 3090", "memory_used_mb": 100}, {"utilization": 40}]
    assert fleet_module.metrics_of(look) == {"disk_free_gb": 50.0, "gpu_util": 40, "gpu_mem_mb": 100}
    assert fleet_module.metrics_of({"disk_free_gb": 50, "gpus": [{"name": "RTX 3090"}]}) == {"disk_free_gb": 50.0}


# ---------------------------------------------------------------- one looker, and the views


def test_only_one_fleet_looks_at_a_time(world, tmp_path):
    other = world.new_fleet(tmp_path)
    assert world.fleet.hold() and world.fleet.someone_looks()
    assert not other.hold() and other.someone_looks()
    assert other.step() is False
    world.fleet.release()
    assert not other.someone_looks()
    assert other.hold()
    other.release()


def test_step_looks_only_when_due_and_when_there_is_something_to_look_at(world, tmp_path):
    world.clock.t += 100
    assert world.fleet.step() is True
    assert world.fleet.step() is False  # just looked
    world.clock.t += 100
    assert world.fleet.step() is True
    world.fleet.release()
    empty = Fleet(home=tmp_path / "none", list_instances=lambda: [], now=world.clock)
    assert empty.step() is False
    empty.release()


def test_the_overview_names_each_instances_state(world):
    world.machines["1"].run("a", step=5)
    world.fleet.add_instance(3)
    world.fleet.set_instance(3, enabled=False)
    world.tick()
    view = world.fleet.overview()
    assert [(i["id"], i["state"]) for i in view["instances"]] == [(1, "running"), (2, "idle"), (3, "off")]
    assert view["instances"][0]["job"]["job"] == "a" and view["instances"][0]["metrics"]["step"] == 5
    assert view["queue"]["waiting"] == [] and view["looking"] is False and view["looked"] is not None


def test_stop_reaches_the_instance_that_runs_the_job(world):
    world.machines["2"].run("b")
    world.tick()
    assert world.fleet.stop_run("b") == {"job": "b", "state": "stopping", "instance": 2}
    assert world.machines["2"].calls[-1] == ("stop", "--job", "b")  # (a job replaced meanwhile is not stopped)
    assert world.fleet.stop_run("2", kill=True)["instance"] == 2 and world.machines["2"].calls[-1] == ("stop", "--kill")
    with pytest.raises(Refused, match="No running job"):
        world.fleet.stop_run("nothing")


def test_stop_on_an_instance_is_for_the_job_there_also_when_its_name_is_another_instances_id(world):
    world.machines["1"].run("2")
    world.machines["2"].run("b")
    world.tick()
    assert world.fleet.stop_run("2", instance=1)["instance"] == 1
    assert world.machines["1"].calls[-1] == ("stop", "--job", "2")
    assert not [c for c in world.machines["2"].calls if c[0] == "stop"]


def test_stop_on_an_instance_reaches_a_job_with_brackets_in_its_name(world):
    """Elsewhere a job name is a pattern, and this one does not match itself."""
    world.machines["1"].run("style [v2]")
    world.tick()
    assert world.fleet.stop_run("style [v2]", instance=1)["instance"] == 1
    assert world.machines["1"].calls[-1] == ("stop", "--job", "style [v2]")
    assert world.fleet.runs()[0]["stopped_by_user"] is True


def test_save_now_reaches_the_instance_that_runs_the_job(world):
    world.machines["2"].run("b")
    world.tick()
    assert world.fleet.ask_run("b", "save") == {"job": "b", "asked": "save", "instance": 2}
    assert world.machines["2"].calls[-1] == ("ask", "save", "--job", "b")
    assert world.fleet.ask_run("2", "sample", "b")["instance"] == 2  # (the Fleet tab)
    assert world.machines["2"].calls[-1] == ("ask", "sample", "--job", "b")
    assert world.fleet.remote_for(world.fleet.instance(2)).retry is False  # (one that came through is not sent again)
    assert not world.fleet.runs()[0].get("stopped_by_user")
    with pytest.raises(Refused, match="No running job"):
        world.fleet.ask_run("nothing", "save")


def test_an_ask_without_an_answer_is_no_refusal(world):
    """The connection dropped after the request went out: the save or the samples may come, so the message must not
    send the user back to the button."""
    from rulztrainer import livereq

    world.machines["2"].run("b")
    world.tick()
    world.machines["2"].down = True
    with pytest.raises(remote.Unreachable) as e:
        world.fleet.ask_run("b", "sample")
    assert livereq.NO_ANSWER in str(e.value)


# ---------------------------------------------------------------- the command line


@pytest.fixture
def cli(tmp_path, monkeypatch, capsys):
    world = World(tmp_path, 1, 2)
    monkeypatch.setattr(fleet_module, "Fleet", lambda **kw: world.fleet)

    def call(*argv):
        code = fleet_module.main(list(argv))
        out = capsys.readouterr()
        return code, (json.loads(out.out) if out.out.strip() else None), out.err

    return world, call


def test_cli_queue_add_checks_on_an_instance_then_queues(cli, tmp_path):
    world, call = cli
    world.tick()
    path = tmp_path / "c.yaml"
    path.write_text("steps: 100\noptimizer: keel5\n", encoding="utf-8")
    code, data, _ = call("queue", "add", "--job", "t1", "--config", str(path), "--set", "steps=300",
                         "--download", "loras=end")
    assert code == 0 and data["queued"][0]["job"] == "t1" and data["checks"][0]["checked"] == 1
    entry = world.fleet.read()["queue"]["waiting"][0]
    assert entry["config"] == {"steps": 100, "optimizer": "keel5"} and entry["set"] == ["steps=300"]
    assert entry["download"] == {"loras": "end"}
    world.machines["1"].refuse = world.machines["2"].refuse = "A setting is invalid: steps must be positive"
    code, _, err = call("queue", "add", "--job", "t2", "--config", str(path))
    assert code == 1 and "steps must be positive" in err
    assert [e["job"] for e in world.fleet.read()["queue"]["waiting"]] == ["t1"]
    assert call("queue", "add", "--job", "t3")[0] == 1  # nothing to start from


def test_cli_split_alone_means_one_part_per_instance(cli, tmp_path):
    world, call = cli
    path = tmp_path / "race.json"
    path.write_text(json.dumps(RACE), encoding="utf-8")
    code, data, _ = call("queue", "add", "--job", "r", "--config", str(path), "--split", "--no-check")
    assert code == 0 and [q["job"] for q in data["queued"]] == ["r_part1", "r_c2"]


def test_cli_from_takes_an_earlier_runs_settings(cli):
    world, call = cli
    world.machines["1"].run("base")
    world.tick()
    code, data, _ = call("queue", "add", "--job", "again", "--from", "base", "--no-check")
    assert code == 0 and world.fleet.read()["queue"]["waiting"][0]["config"] == {"optimizer": "keel5", "steps": 100}
    code, data, _ = call("queue", "add", "--job", "again2", "--from", "base@2", "--no-check")
    assert world.fleet.read()["queue"]["waiting"][1]["config"] == {"steps": 50, "optimizer": "adamw"}
    assert call("queue", "add", "--job", "x", "--from", "unknown", "--no-check")[0] == 1


def test_cli_watch_wait_and_views(cli):
    world, call = cli
    code, watch, _ = call("watch", "add", "avg_loss", "above", "0.5", "--note", "check it", "--by", "claude")
    assert code == 0 and watch["metric"] == "avg_loss" and watch["value"] == 0.5
    assert call("watch", "add", "avg_loss", "sideways", "1")[0] == 1
    assert call("watch", "add", "avg_loss", "above", "much")[0] == 1
    world.machines["1"].run("a", avg_loss=0.9)
    world.tick()
    code, found, _ = call("wait", "--timeout", "5")
    assert code == 0 and found[0]["kind"] == "watch" and found[0]["note"] == "check it"
    code, status, _ = call("status", "--no-poll")
    assert status["instances"][0]["state"] == "running" and status["watches"][0]["fired"] == 1
    assert "series" not in status["instances"][0]
    assert call("runs")[1][0]["job"] == "a"
    assert call("run", "a")[1]["instance"] == 1
    assert call("metrics")[1]["now"]["1"]["avg_loss"] == 0.9
    assert call("events", "--kind", "watch")[1][0]["actual"] == 0.9
    assert call("download", "loras=end", "--every", "120")[1] == {
        "download": dict(fleet_module.DEFAULT_SETTINGS["download"], loras="end"), "every": 120}
    assert call("download", "loras")[0] == 1
    assert call("pull", "a", "--what", "samples")[1]["fetched"] == 1
    assert call("watch", "remove", "all")[1] == {"removed": 1}
    assert call("hold", "2")[1]["accept"] is False
    assert call("run", "nothing")[0] == 1


def test_cli_status_looks_once_when_nobody_else_does(cli):
    world, call = cli
    world.machines["1"].run("a")
    code, status, _ = call("status")
    assert status["instances"][0]["state"] == "running" and world.starts(1) == []
    assert world.fleet.ticker is None  # and lets go again


# ---------------------------------------------------------------- the agent's side


@pytest.fixture
def install(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent, "webui_running", lambda: True)
    (tmp_path / "output").mkdir()
    (tmp_path / "datasets" / "set").mkdir(parents=True)
    return tmp_path


def make_job(name, **status):
    d = Path("output") / name
    d.mkdir(parents=True)
    TrainConfig(job_name=name, dataset_dir="datasets/set").save(d / "config.yaml")
    (d / "status.json").write_text(json.dumps({"step": 10, "total": 10, "done": True, "error": None, **status}),
                                   encoding="utf-8")
    return d


def agent_json(capsys, *argv):
    code = agent.main(list(argv))
    out = capsys.readouterr().out
    return code, json.loads(out) if out.strip() else None


def test_a_series_is_thinned_to_a_few_points_with_the_last_one_kept():
    assert agent.thin([]) == []
    assert agent.thin([0.5, 0.25]) == [[1, 0.5], [2, 0.25]]
    points = agent.thin([i / 1000 for i in range(1001)], limit=100)
    assert len(points) <= 101 and points[-1] == [1001, 1.0] and points[0][0] == 11


def test_snapshot_is_the_machine_every_job_and_the_current_jobs_series(install, capsys):
    make_job("failed", error="boom", done=False, run_id="failed-1")
    d = make_job("live", done=False, step=3, run_id="live-2", losses=[0.5, 0.4, 0.3], step_times=[0.5, 0.7],
                 probes=[{"step": 2, "combined_ema": 41.23456, "images": ["x.png"], "face_seeds": [1, 2]}])
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        Path(".webui_job.json").write_text(json.dumps({
            "pid": proc.pid, "create_time": psutil.Process(proc.pid).create_time(), "job_dir": str(d.resolve())}))
        code, snap = agent_json(capsys, "snapshot")
    finally:
        proc.kill()
        proc.wait()
    assert code == 0 and snap["job_running"] and snap["datasets"] == ["set"]
    states = {j["job"]: (j["state"], j["run_id"]) for j in snap["jobs"]}
    assert states == {"live": ("running", "live-2"), "failed": ("error", "failed-1")}
    assert snap["job"]["job"] == "live" and snap["job"]["running"] and snap["job"]["step_time"] == 0.6
    assert "losses" not in snap["job"] and snap["job"]["last_probe"]["combined_ema"] == 41.23456
    assert snap["series"] == {"losses": [[1, 0.5], [2, 0.4], [3, 0.3]], "probes": [{"step": 2, "combined_ema": 41.235}]}
    assert fleet_module.metrics_of(snap)["combined_ema"] == 41.23456


def test_record_is_one_runs_settings_numbers_and_scores(install, capsys):
    make_job("a", run_id="a-1", losses=[0.5], probes=[{"step": 5, "face": 50.0}], likeness={"best": 50.0})
    code, rec = agent_json(capsys, "record", "a")
    assert code == 0 and rec["run_id"] == "a-1" and rec["state"] == "done" and rec["config"]["job_name"] == "a"
    assert rec["probes"] == [{"step": 5, "face": 50.0}] and rec["losses"] == [[10, 0.5]]  # step 10's loss
    assert rec["status"]["likeness"] == {"best": 50.0}
    code, cfg = agent_json(capsys, "config", "a", "--json")
    assert cfg["dataset_dir"] == "datasets/set"


RACE_SETS = ["--set", "race=true", "--set", "probe_every=100", "--set", "face_refs=datasets/set", "--set",
             'race_configs=[{"name": "lo", "learning_rate": 5e-5}, {"name": "hi", "learning_rate": 2e-4, '
             '"lora_rank": 8}, {"learning_rate": 1e-4}]']


def test_one_race_row_alone_starts_as_a_plain_run_with_its_settings(install, capsys):
    make_job("base")
    code, plan = agent_json(capsys, "start", "--job", "solo", "--from", "base", *RACE_SETS, "--race-rows", "hi",
                            "--dry-run")
    assert code == 0, plan
    changed = plan["changed"]
    assert changed["learning_rate"][1] == 2e-4 and changed["lora_rank"][1] == 8
    assert "race" not in changed and "race_configs" not in changed  # the run is no race any more


def test_several_race_rows_stay_a_race_among_themselves(install, capsys):
    make_job("base")
    code, plan = agent_json(capsys, "start", "--job", "pair", "--from", "base", *RACE_SETS, "--race-rows", "lo,c3",
                            "--dry-run")
    assert code == 0, plan
    assert [row["name"] for row in plan["changed"]["race_configs"][1]] == ["lo", "c3"]


def test_unknown_race_rows_and_a_relay_are_refused(install, capsys):
    make_job("base")
    assert agent.main(["start", "--job", "x", "--from", "base", *RACE_SETS, "--race-rows", "nope", "--dry-run"]) == 1
    assert "No race configuration named nope" in capsys.readouterr().err
    assert agent.main(["start", "--job", "x", "--from", "base", "--race-rows", "lo", "--dry-run"]) == 1
    assert "no race" in capsys.readouterr().err
    assert agent.main(["start", "--job", "x", "--from", "base", *RACE_SETS, "--set", "race_follow=true",
                       "--race-rows", "lo", "--dry-run"]) == 1
    assert "relay" in capsys.readouterr().err


def test_the_fleets_route_is_not_the_single_instance_tools_route(tmp_path, monkeypatch):
    """rulz_remote.py remembers one instance in connection.json: the fleet's looks must not move it around."""
    monkeypatch.setattr(remote, "STATE", tmp_path)
    monkeypatch.setattr(remote, "CONNECTION", tmp_path / "connection.json")
    monkeypatch.setattr(remote, "list_instances", lambda: [dict(listing([Machine(7)])[0], public_ipaddr="1.2.3.4",
                                                                ports={"22/tcp": [{"HostPort": "22"}]})])
    monkeypatch.setattr(remote, "reachable", lambda conn, key: True)
    target = remote.Remote(7, None, "/w", remember=False)
    assert target.conn["host"] == "1.2.3.4" and not (tmp_path / "connection.json").exists()
    remote.Remote(7, None, "/w")
    assert (tmp_path / "connection.json").exists()


def test_settings_that_point_into_a_pushed_folder_point_at_its_place_on_the_instance(world, tmp_path):
    local = tmp_path / "sets" / "anna"
    (local / "refs").mkdir(parents=True)
    config = {"dataset_dir": str(local), "face_refs": str(local / "refs"), "datasets": [{"path": str(local)}],
              "model_path": str(tmp_path / "models" / "m.safetensors"), "sample_prompts": ["anna, a photo / portrait"],
              "steps": 5}
    entry = world.fleet.plan("q", config, push=[local], local="upload")[0]
    assert entry["config"] == dict(config, dataset_dir="datasets/anna", face_refs="datasets/anna/refs",
                                   datasets=[{"path": "datasets/anna"}])
    unsent = world.fleet.plan("q", config, local="upload")[0]  # no folder pushed: a reference folder here goes up as a model file does
    assert unsent["config"] == dict(config, face_refs=unsent["files"][0]["dest"])
    assert unsent["files"][0]["kind"] == "folder" and unsent["files"][0]["path"] == str(local / "refs")


def test_a_regularisation_folder_of_this_computer_is_sent_with_the_run(world, tmp_path):
    """reg_dir by its full path here cannot be read on an instance: it goes to datasets/<name> with the run's own
    folders, and the config reads it there. A relative one (a folder the instance has) is left alone."""
    local, reg = tmp_path / "sets" / "anna", tmp_path / "reg" / "people"
    local.mkdir(parents=True)
    reg.mkdir(parents=True)
    config = {"dataset_dir": str(local), "reg_dir": str(reg), "steps": 5}
    entry = world.fleet.plan("q", config, push=[local], local="upload")[0]
    assert entry["push"] == [str(local), str(reg.resolve())]
    assert entry["config"] == dict(config, dataset_dir="datasets/anna", reg_dir="datasets/people")
    alone = world.fleet.plan("q", dict(config, dataset_dir="datasets/anna"), local="upload")[0]  # the dataset is there already
    assert alone["push"] == [str(reg.resolve())] and alone["config"]["reg_dir"] == "datasets/people"
    there = dict(config, reg_dir="datasets/people")
    assert world.fleet.plan("q", there, local="upload")[0]["push"] == [] and \
        world.fleet.plan("q", there, local="upload")[0]["config"] == there
    inside = world.fleet.plan("q", dict(config, reg_dir=str(reg)), push=[local, tmp_path / "reg"], local="upload")[0]
    assert len(inside["push"]) == 2 and inside["config"]["reg_dir"] == "datasets/reg/people"
    twin = tmp_path / "other" / "anna"
    twin.mkdir(parents=True)
    with pytest.raises(Refused, match="same name"):
        world.fleet.plan("q", dict(config, reg_dir=str(twin)), push=[local], local="upload")


def test_a_run_that_started_and_ended_between_two_looks_is_still_closed_and_downloaded(world):
    world.fleet.set_instance(2, enabled=False)
    world.tick()  # the instance has been looked at: what appears from now on ran in the fleet's time
    world.machines["1"].run("quick")
    world.machines["1"].finish(best=40.0)
    world.tick()
    assert [e["kind"] for e in world.kinds("run_started", "run_done")] == ["run_started", "run_done"]
    rec = world.fleet.find_run("quick")
    assert not rec["imported"] and rec["downloaded"] and rec["state"] == "done"


def test_a_sent_config_keeps_its_small_numbers():
    """The fleet sent a config as JSON, and the instance's YAML loader read JSON's `1e-08` back as text: every
    dispatch was refused with "'>' not supported between instances of 'str' and 'float'"."""
    import json
    import tempfile

    import yaml

    from rulztrainer.config import TrainConfig

    cfg = TrainConfig(datasets=[{"path": "a"}], learning_rate=5e-05, automagic_min_lr=1e-08)  # the old default
    sent = fleet_module.config_bytes(cfg.to_dict())
    back = yaml.safe_load(sent.decode("utf-8"))
    assert back == cfg.to_dict()  # every number a number again
    assert isinstance(back["automagic_min_lr"], float) and back["learning_rate"] == 5e-05
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "config.yaml"
        path.write_bytes(sent)
        TrainConfig.load_report(path)[0].validate()
        # and a trainer reads the old JSON form, or a hand-written `1e-4`, as numbers too
        path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
        assert isinstance(yaml.safe_load(path.read_text(encoding="utf-8"))["automagic_min_lr"], str)  # the trap
        old = TrainConfig.load_report(path)[0]
        old.validate()
        assert old.automagic_min_lr == 1e-08 and old.learning_rate == 5e-05
    by_hand = TrainConfig.from_dict({"datasets": [{"path": "a"}], "learning_rate": "1e-4", "steps": "2000",
                                     "lora_rank": " 16 ", "job_name": "1e-4"})
    assert (by_hand.learning_rate, by_hand.steps, by_hand.lora_rank, by_hand.job_name) == (1e-4, 2000, 16, "1e-4")
    assert TrainConfig.numbers({"steps": "2.5", "learning_rate": "fast"}) == {"steps": "2.5", "learning_rate": "fast"}


def test_a_broken_stream_is_a_failed_download_not_a_crash(world):
    import tarfile

    world.machines["1"].run("a")
    world.tick()
    key = world.fleet.find_run("a")["key"]

    def fetch(target, base, files, dest):
        raise tarfile.ReadError("unexpected end of data")

    world.fleet.fetch = fetch
    result = world.fleet.pull_now(key, ["loras"])
    assert "unexpected end of data" in result["error"]
    entry = world.fleet.downloads()[0]
    assert entry["state"] == "failed" and entry["manual"]
    assert world.fleet.load_run(key)["pull_fails"] == 1


def test_a_download_going_in_another_process_is_refused(world):
    import os

    world.machines["1"].run("a")
    world.tick()
    key = world.fleet.find_run("a")["key"]
    world.fleet._write_json(world.fleet.downloads_file, {key: {
        "run": key, "state": "going", "updated": world.clock(), "pid": os.getpid() + 1}})
    with pytest.raises(Refused, match="already going"):
        world.fleet.pull_now(key, ["logs"])
    world.clock.t += 61  # stopped answering: no longer in the way
    assert "error" not in world.fleet.pull_now(key, ["logs"])


def test_a_job_name_that_is_not_a_folder_name_is_not_a_run(world):
    m = world.machines["1"]
    m.run("a")
    for bad in ("../x", "a/b", "..", "."):
        m.jobs[bad] = dict(m.jobs["a"], job=bad, run_id=f"r-{bad}")
    world.tick()
    assert [r["job"] for r in world.fleet.runs()] == ["a"]


# ---------------------------------------------------------------- what rulz_send.py needs of the fleet


def test_an_entry_can_be_given_its_id_and_the_send_it_belongs_to(world):
    entries = world.fleet.enqueue("x", {"steps": 5}, instance=1, entry_id="send-1", send="send-1")
    assert entries[0]["id"] == "send-1" and entries[0]["send"] == "send-1" and entries[0]["push"] == []
    assert world.fleet.queue_view()["waiting"][0]["send"] == "send-1"
    plain = world.fleet.plan("y", {"steps": 5})[0]
    assert "send" not in plain and len(plain["id"]) == 10  # the default id and no send field
    with pytest.raises(Refused, match="Already queued"):  # the same id twice, even for another job name
        world.fleet.enqueue("z", {"steps": 5}, entry_id="send-1")
    with pytest.raises(Refused, match="Not an entry id"):
        world.fleet.plan("w", {"steps": 5}, entry_id="../x")
    with pytest.raises(Refused, match="Not an entry id"):
        world.fleet.plan("w", {"race": True, "race_configs": [{"name": "a"}, {"name": "b"}], "steps": 5},
                         entry_id="one", split=2)


def test_the_entry_id_and_the_send_reach_the_run_record(world):
    world.fleet.enqueue("x", {"steps": 5}, instance=1, entry_id="send-1", send="send-1")
    world.tick()
    world.tick()
    rec = world.fleet.runs(instance=1)[0]
    assert rec["entry"] == "send-1" and rec["send"] == "send-1" and rec["job"] == "x"


def test_a_reserved_instance_takes_only_the_entry_of_its_send(world):
    world.fleet.set_instance(1, reserved="mine")
    world.fleet.set_instance(2, reserved="other")
    world.fleet.enqueue("loose", {"steps": 5})
    world.fleet.enqueue("pinned", {"steps": 5}, instance=1, send="other", entry_id="e-other")
    world.tick()
    assert world.starts(1) == [] and world.starts(2) == []  # neither entry belongs to the send that holds an instance
    world.fleet.enqueue("mine", {"steps": 5}, instance=1, send="mine", entry_id="e-mine")
    world.tick()
    assert world.starts(1) == ["mine"] and world.starts(2) == []
    world.fleet.set_instance(2, reserved=None)  # the hold is gone: the queue uses it again
    world.machines["1"].finish()
    world.tick()
    world.tick()
    assert world.starts(2) == ["loose"]


def test_discovery_leaves_out_an_instance_of_a_send_that_has_not_reached_it(tmp_path):
    raw = [{"id": 3, "actual_status": "running", "label": "rulz-trainer-abc", "gpu_name": "x",
            "extra_env": [["RULZ_REPO", "x"]]}]
    fleet = Fleet(home=tmp_path / "fleet", list_instances=lambda: raw)
    fleet.discover()
    assert "3" in fleet.read()["instances"]  # nothing holds it back: it is taken in
    fleet2 = Fleet(home=tmp_path / "fleet2", list_instances=lambda: raw)
    sends = tmp_path / "sends.json"
    sends.write_text(json.dumps({"sends": [{"id": "s1", "label": "rulz-trainer-abc", "joined": None}]}))
    fleet2.discover()
    assert fleet2.read()["instances"] == {}
    sends.write_text(json.dumps({"sends": [{"id": "s1", "label": "rulz-trainer-abc", "joined": 5.0}]}))
    fleet2.discover()
    assert "3" in fleet2.read()["instances"]  # the send reached it: no longer held back


def test_discovery_leaves_out_an_open_rent_and_a_rental_the_send_does_not_name_yet(tmp_path):
    raw = [{"id": 3, "actual_status": "running", "label": "rulz-trainer-abc", "extra_env": [["RULZ_REPO", "x"]]}]
    fleet = Fleet(home=tmp_path / "fleet", list_instances=lambda: raw)
    (tmp_path / "rentals.json").write_text(json.dumps({"rentals": [], "intents": [
        {"label": "rulz-trainer-abc", "send": "s1", "state": "checking"}]}))
    fleet.discover()
    assert fleet.read()["instances"] == {}
    # adopted: a rental of a send that is on record and has not joined
    (tmp_path / "rentals.json").write_text(json.dumps({"rentals": [
        {"id": 3, "label": "rulz-trainer-abc", "send": "s1"}], "intents": []}))
    (tmp_path / "sends.json").write_text(json.dumps({"sends": [{"id": "s1", "label": "", "joined": None}]}))
    fleet.discover()
    assert fleet.read()["instances"] == {}
    (tmp_path / "sends.json").write_text(json.dumps({"sends": []}))  # the send is gone: nothing holds it back
    fleet.discover()
    assert "3" in fleet.read()["instances"]


def test_discovery_never_adopts_a_music_trainer_instance(tmp_path):
    rt = {"id": 3, "actual_status": "running", "label": "rulz-trainer-abc", "extra_env": [["RULZ_REPO", "x"]]}
    by_label = {"id": 4, "actual_status": "running", "label": "rulz-music-ab12cd34", "extra_env": []}
    by_env = {"id": 5, "actual_status": "running", "label": "x", "extra_env": [["RULZMUSIC_BRANCH", "b"]]}
    mixed = Fleet(home=tmp_path / "a", list_instances=lambda: [rt, by_label, by_env])
    mixed.discover()
    assert sorted(mixed.read()["instances"]) == ["3"]
    only = Fleet(home=tmp_path / "b", list_instances=lambda: [by_label, by_env])
    only.discover()  # no recognised instance: the every-running-instance fallback still leaves Music's out
    assert only.read()["instances"] == {}
    plain_one = {"id": 6, "actual_status": "running", "label": "other", "extra_env": []}
    fallback = Fleet(home=tmp_path / "c", list_instances=lambda: [by_label, plain_one])
    fallback.discover()
    assert sorted(fallback.read()["instances"]) == ["6"]


def test_discovery_asks_an_overriding_predicate_too(tmp_path):
    raw = [{"id": 3, "actual_status": "running", "label": "a", "extra_env": [["RULZ_REPO", "x"]]},
           {"id": 4, "actual_status": "running", "label": "b", "extra_env": [["RULZ_REPO", "x"]]}]
    fleet = Fleet(home=tmp_path / "fleet", list_instances=lambda: raw, skip_discovery=lambda row: row["label"] == "a")
    fleet.discover()
    assert sorted(fleet.read()["instances"]) == ["4"]


def test_the_tree_of_a_run_can_be_downloaded_by_name_but_is_no_download_rule(world):
    assert "tree" not in fleet_module.DOWNLOAD_KINDS and "tree" in fleet_module.MANUAL_KINDS
    machine = world.machines["1"]
    machine.run("a")
    world.tick()
    machine.finish()
    world.tick()
    key = world.fleet.find_run("a")["key"]
    before = list(world.fleet.load_run(key).get("downloaded") or [])
    result = world.fleet.pull_now(key, ["tree"])
    assert "error" not in result and world.fetched[-1][1] == ["a/tree.bin"]
    assert world.fleet.load_run(key)["downloaded"] == before  # not one of the kinds the run list shows
    with pytest.raises(Refused, match="Pick what"):
        world.fleet.pull_now(key, ["tree", "logs"])
    with pytest.raises(Refused, match="Not a download rule"):
        world.fleet.set_download({"tree": "end"})


def test_the_send_event_kinds_are_known():
    for kind in ("send_failed", "send_started", "send_alert", "instance_stopped_after_run",
                 "instance_destroyed_after_run"):
        assert kind in fleet_module.EVENT_KINDS
    assert "send_failed" in fleet_module.WAIT_KINDS and "send_started" not in fleet_module.WAIT_KINDS


# ---------------------------------------------------------------- Hugging Face zip datasets (rulztrainer.hfzip)

ZIP_SHA = "ab" * 32


@pytest.fixture
def zips(tmp_path, monkeypatch):
    """A datasets folder with two zip sources: "anna" unpacked here as it came, "bea" not downloaded here."""
    from rulztrainer import hfzip

    root = tmp_path / "app" / "datasets"
    root.mkdir(parents=True)
    monkeypatch.setattr(hfzip, "PASSWORDS", tmp_path / "home" / "zip_passwords.json")
    monkeypatch.setattr(fleet_module, "HF_DATASETS", root)
    for name in ("anna", "bea"):
        hfzip.add_source(f"hf://datasets/me/sets/{name}.zip", name, "pw", root=root, check=False)
        hfzip._update(root, name, size=100, sha256=ZIP_SHA, commit="c" * 40)
    (root / "anna").mkdir()
    (root / "anna" / "1.png").write_bytes(b"x")
    hfzip._update(root, "anna", unzipped={"sha256": ZIP_SHA, "digest": hfzip.folder_digest(root / "anna")})
    return root


def test_a_zip_dataset_not_on_this_pc_is_refused_with_what_to_do(world, zips):
    for config, push in (({"dataset_dir": str(zips / "bea"), "steps": 5}, []),  # its full path here: never readable there
                         ({"dataset_dir": "datasets/bea", "steps": 5}, [zips / "bea"])):  # sent: nothing to send
        with pytest.raises(Refused) as e:
            world.fleet.plan("q", config, push=push)
        assert str(e.value) == ("bea is a Hugging Face zip dataset: send this run with Send to vast.ai, or Download "
                                "it here first.")
    with pytest.raises(Refused, match="bea is a Hugging Face zip dataset"):  # a split race goes through plan too
        world.fleet.plan("r", dict(RACE, dataset_dir=str(zips / "bea")), split=2)


def test_a_zip_dataset_here_as_it_was_unpacked_is_sent_as_an_ordinary_folder(world, zips):
    entry = world.fleet.plan("q", {"dataset_dir": str(zips / "anna"), "steps": 5}, push=[zips / "anna"])[0]
    assert entry["push"] == [str(zips / "anna")] and entry["config"]["dataset_dir"] == "datasets/anna"
    assert "hf_zip" not in entry


def test_a_zip_dataset_changed_here_is_refused_for_the_fleet(world, zips):
    (zips / "anna" / "1.txt").write_text("edited")
    with pytest.raises(Refused, match="anna is a Hugging Face zip dataset whose files changed on this PC"):
        world.fleet.plan("q", {"dataset_dir": str(zips / "anna"), "steps": 5}, push=[zips / "anna"])


def test_a_relative_zip_dataset_must_be_on_the_instance_already(world, zips, tmp_path):
    """datasets/bea not sent reads the instance's own folder (an earlier Send may have put it there): queued when the
    instance has it, refused with what to do when it says it does not, even with another folder being sent."""
    entry = world.fleet.plan("q", {"dataset_dir": "datasets/bea", "steps": 5})[0]
    assert entry["hf_zip"] == ["bea"] and entry["push"] == []
    assert fleet_module.check_entries(world.fleet, [entry])[0]["arch"] == "krea2"
    other = tmp_path / "reg"
    other.mkdir()
    entry = world.fleet.plan("q", {"dataset_dir": "datasets/bea", "steps": 5}, push=[other])[0]
    for m in ("1", "2"):
        world.machines[m].refuse = "Dataset folder not found: datasets/bea"
    with pytest.raises(Refused, match="bea is a zip dataset that instance does not have"):
        fleet_module.check_entries(world.fleet, [entry])


def test_send_to_vast_entries_are_not_checked_for_zip_datasets(world, zips):
    entry = world.fleet.plan("q", {"dataset_dir": str(zips / "bea"), "steps": 5}, send="s1")[0]
    assert entry["send"] == "s1" and "hf_zip" not in entry


def test_a_relative_zip_dataset_no_instance_confirmed_is_refused(world, zips):
    entry = world.fleet.plan("q", {"dataset_dir": "datasets/bea", "steps": 5})[0]
    for m in ("1", "2"):
        world.fleet.set_instance(int(m), enabled=False)
    with pytest.raises(Refused, match="no instance confirmed it has it .no instance in reach"):
        fleet_module.check_entries(world.fleet, [entry])
    plain = world.fleet.plan("p", {"dataset_dir": "datasets/other", "steps": 5})[0]
    assert fleet_module.check_entries(world.fleet, [plain])[0]["checked"] is False  # other runs: as before
    world.fleet.set_instance(1, enabled=True)
    world.fleet.set_instance(2, enabled=True)
    world.machines["1"].refuse = "Dataset folder not found: datasets\\bea"  # a path written on Windows
    with pytest.raises(Refused, match="bea is a zip dataset that instance does not have"):
        fleet_module.check_entries(world.fleet, [entry])
    world.machines["1"].refuse = "output/q already exists: pick a new job name"  # the dry run stopped before datasets
    with pytest.raises(Refused, match="no instance confirmed it has it"):
        fleet_module.check_entries(world.fleet, [entry])


def test_odd_strings_in_the_settings_do_not_break_the_zip_check(world, zips):
    config = {"dataset_dir": "datasets/anna", "sample_prompts": ["~nobody_here/x", "a photo"], "note": "~zz",
              "steps": 5}
    assert world.fleet.plan("q", config)[0]["config"] == config


# ---------------------------------------------------------------- model files of this computer


@pytest.fixture
def lora(tmp_path):
    path = tmp_path / "Downloads" / "Krea2_TextFusion_Refusal_Reduction.safetensors"
    path.parent.mkdir()
    path.write_bytes(b"lora weights")
    return path


def dest_of(path):
    return rulz_files.target_for(path)["dest"]


def knows(world, dest, path):
    """The fleet's state with a file this computer sent there for an earlier run (as push_files writes it)."""
    with world.fleet.edit() as st:
        st["sent_files"][dest] = str(Path(path).resolve())


def test_a_local_sampling_lora_is_uploaded_before_the_run_starts_and_the_run_reads_it_there(world, lora):
    """The real failure: sample_lora = "C:/Users/me/Downloads/x.safetensors" went to the instance as written (here with
    forward slashes) and the first sample died with FileNotFoundError there."""
    world.fleet.set_instance(2, enabled=False)
    written = str(lora).replace("\\", "/")
    entry = world.fleet.enqueue("q1", {"steps": 1, "sample_lora": written}, local="upload")[0]
    dest = dest_of(lora)
    assert dest.startswith("models/sent/") and dest.endswith("/Krea2_TextFusion_Refusal_Reduction.safetensors")
    assert entry["config"]["sample_lora"] == dest
    assert [{k: f[k] for k in ("path", "dest", "kind", "size")} for f in entry["files"]] == [
        {"path": str(lora.resolve()), "dest": dest, "kind": "file", "size": 12}]
    world.tick()
    assert world.files.uploaded == [(1, "file", lora.name, dest, False)]  # uploaded, and before the start
    assert world.starts(1) == ["q1"] and world.machines["1"].configs["q1"]["sample_lora"] == dest
    assert world.fleet.read()["sent_files"] == {dest: str(lora.resolve())}


def test_a_state_without_sent_files_reads_as_empty(world):
    world.fleet.state_file.write_text(json.dumps({"instances": {}}), encoding="utf-8")
    assert world.fleet.read()["sent_files"] == {}


def test_a_standard_download_is_left_to_the_instance(world, lora, monkeypatch):
    monkeypatch.setattr(rulz_plan, "_standard", lambda config, key, path, lexical=False: {"repo": "r", "file": path.name}
                        if key in ("sample_lora", "transformer_file") else None)
    other = lora.with_name("mine.safetensors")
    other.write_bytes(b"x")
    config = {"steps": 1, "sample_lora": str(lora), "transformer_file": str(lora), "turbo_lora": str(other)}
    entry = world.fleet.plan("q", config, local="upload")[0]
    assert entry["config"]["sample_lora"] == "auto" and entry["config"]["transformer_file"] == ""
    assert entry["config"]["turbo_lora"] == dest_of(other)
    assert [f["path"] for f in entry["files"]] == [str(other.resolve())]


def test_paths_that_are_not_here_are_refused_or_left_as_they_are(world, tmp_path):
    with pytest.raises(Refused, match=r"sample_lora: C:/Users/gone/x.safetensors is not on this computer"):
        world.fleet.plan("q", {"steps": 1, "sample_lora": "C:/Users/gone/x.safetensors"}, local="upload")
    with pytest.raises(Refused, match="network paths are not uploaded"):
        world.fleet.plan("q", {"steps": 1, "soup_files": ["models/a.safetensors", "\\\\server\\share\\b.safetensors"]},
                         local="upload")
    same = {"steps": 1, "sample_lora": "loras/mine.safetensors", "turbo_lora": "auto", "turbo_lora_2": "",
            "vae_file": "/workspace/models/vae.safetensors", "sample_model_path": "org/model", "model_path": "",
            "soup_files": [], "face_refs": "datasets/anna/refs"}
    entry = world.fleet.plan("q", same, local="upload")[0]
    assert entry["config"] == same and "files" not in entry


def test_a_race_row_and_a_list_setting_are_rewritten_item_by_item(world, tmp_path):
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    a.write_bytes(b"aaa")
    b.write_bytes(b"bbbb")
    config = {"steps": 1, "race": True, "soup_files": [str(a), "models/rel.safetensors", str(b)],
              "race_configs": [{"name": "one", "sample_lora": str(a)}, {"name": "two", "turbo_lora": str(b)},
                               {"name": "three"}]}
    entry = world.fleet.plan("q", config, local="upload")[0]
    assert entry["config"]["soup_files"] == [dest_of(a), "models/rel.safetensors", dest_of(b)]
    rows = entry["config"]["race_configs"]
    assert rows[0]["sample_lora"] == dest_of(a) and rows[1]["turbo_lora"] == dest_of(b) and rows[2] == {"name": "three"}
    assert sorted(f["path"] for f in entry["files"]) == sorted([str(a.resolve()), str(b.resolve())])  # each once
    assert world.fleet.plan("q", dict(config, race_configs=config["race_configs"]), split=1 + 1,
                            local="upload")  # (planned alone)


def test_the_models_the_run_does_not_read_are_left_alone(world, tmp_path):
    models = tmp_path / "models_here"
    models.mkdir()
    (models / "m.safetensors").write_bytes(b"m")
    entry = world.fleet.plan("q", {"steps": 1, "model_source": "files", "model_path": str(models)}, local="upload")[0]
    assert entry["config"]["model_path"] == str(models) and "files" not in entry
    folder = world.fleet.plan("q", {"steps": 1, "model_source": "folder", "model_path": str(models)}, local="upload")[0]
    assert folder["config"]["model_path"] == dest_of(models) and folder["files"][0]["kind"] == "folder"


def test_a_changes_item_naming_a_local_file_is_rewritten(world, lora, tmp_path):
    other = tmp_path / "o.safetensors"
    other.write_bytes(b"o")
    sets = [f"sample_lora={lora}", "steps=3", f'soup_files=["{str(other).replace(chr(92), "/")}", "rel.safetensors"]',
            "turbo_lora=auto"]
    entry = world.fleet.plan("q", {"steps": 1}, sets=sets)[0]
    assert entry["set"] == [f"sample_lora={dest_of(lora)}", "steps=3",
                            f'soup_files={json.dumps([dest_of(other), "rel.safetensors"])}', "turbo_lora=auto"]
    assert sorted(f["dest"] for f in entry["files"]) == sorted([dest_of(lora), dest_of(other)])
    with pytest.raises(Refused, match="Changes"):
        world.fleet.plan("q", {"steps": 1}, sets=["sample_lora=C:/gone/x.safetensors"])


def test_an_entry_from_send_is_left_alone(world, lora):
    entry = world.fleet.plan("q", {"steps": 1, "sample_lora": str(lora)}, sets=[f"turbo_lora={lora}"], send="s1")[0]
    assert entry["config"]["sample_lora"] == str(lora) and entry["set"] == [f"turbo_lora={lora}"]
    assert "files" not in entry and world.fleet.read()["sent_files"] == {}


def test_a_sent_place_passes_through_and_goes_up_as_optional_when_this_computer_knows_the_file(world, lora):
    world.fleet.set_instance(2, enabled=False)
    dest = dest_of(lora)
    stranger = "models/sent/0123456789ab/other.safetensors"
    entry = world.fleet.plan("q", {"steps": 1, "sample_lora": dest, "turbo_lora": stranger})[0]
    assert entry["config"]["sample_lora"] == dest and entry["config"]["turbo_lora"] == stranger
    assert "files" not in entry  # nothing known about where it came from
    knows(world, dest, lora)  # (sent for an earlier run: the map knows it)
    assert "files" not in world.fleet.plan("q", {"steps": 1, "sample_lora": dest})[0]  # (only for a caller that asks)
    again = world.fleet.plan("q", {"steps": 1, "sample_lora": dest, "turbo_lora": stranger}, take_known=True)[0]
    assert again["config"]["sample_lora"] == dest
    assert [(f["dest"], f.get("optional")) for f in again["files"]] == [(dest, True)]
    world.fleet.queue_edit("clear")
    world.fleet.enqueue(entries=[again])
    world.tick()
    assert [u[1:4] for u in world.files.uploaded] == [("file", lora.name, dest)]


def test_an_optional_file_that_changed_here_is_skipped_without_a_refusal(world, lora):
    world.fleet.set_instance(2, enabled=False)
    dest = dest_of(lora)
    knows(world, dest, lora)
    again = world.fleet.plan("q", {"steps": 1, "sample_lora": dest}, take_known=True)[0]
    assert again["files"][0]["optional"]
    lora.write_bytes(b"something else entirely")
    world.fleet.enqueue(entries=[again])
    world.tick()
    assert world.files.uploaded == [] and world.starts(1) == ["q"]
    assert world.machines["1"].configs["q"]["sample_lora"] == dest


def test_a_file_that_changed_since_it_was_queued_is_refused_and_the_entry_does_not_stay_active(world, lora):
    world.fleet.set_instance(2, enabled=False)
    world.fleet.enqueue("q1", {"steps": 1, "sample_lora": str(lora)}, local="upload")
    lora.write_bytes(b"changed after queueing")
    world.tick()
    assert world.files.uploaded == [] and world.starts(1) == []
    st = world.fleet.read()
    assert st["queue"]["active"] == [] and "dispatching" not in st["instances"]["1"]
    [event] = world.kinds("dispatch_failed")
    assert "changed (or is gone) since the run was queued" in event["error"] and lora.name in event["error"]


def test_a_file_that_is_gone_at_dispatch_is_refused(world, lora):
    world.fleet.set_instance(2, enabled=False)
    world.fleet.enqueue("q1", {"steps": 1, "sample_lora": str(lora)}, local="upload")
    lora.unlink()
    world.tick()
    assert world.starts(1) == [] and world.fleet.read()["queue"]["active"] == []
    assert "changed (or is gone)" in world.kinds("dispatch_failed")[0]["error"]


def test_a_connection_that_drops_during_the_upload_leaves_the_run_waiting(world, lora):
    world.fleet.set_instance(2, enabled=False)
    world.fleet.enqueue("q1", {"steps": 1, "sample_lora": str(lora)}, local="upload")
    world.files.fail = rulz_files.FilesError("ssh dropped", "ssh")
    world.tick()
    st = world.fleet.read()
    assert st["queue"]["active"] == [] and [e["job"] for e in st["queue"]["waiting"]] == ["q1"]
    assert not st["queue"]["waiting"][0].get("refused_by") and world.starts(1) == []
    world.files.fail = None
    world.tick(60)
    assert world.starts(1) == ["q1"] and len(world.files.uploaded) == 1


def test_another_failed_upload_is_a_refusal_that_the_other_instance_may_answer(world, lora):
    world.files.fail = rulz_files.FilesError("the copy there differs", "checksum")
    world.fleet.enqueue("q1", {"steps": 1, "sample_lora": str(lora)}, local="upload")
    world.tick()
    waiting = world.fleet.read()["queue"]["waiting"]
    assert world.starts(1) == [] and [e["refused_by"] for e in waiting] == [["1"]] and \
        "the copy there differs" in waiting[0]["refusal"]
    assert world.fleet.read()["queue"]["active"] == []


def test_a_reference_file_inside_a_pushed_folder_is_not_uploaded_on_its_own(world, tmp_path):
    local = tmp_path / "sets" / "anna"
    (local / "refs").mkdir(parents=True)
    ref = local / "refs" / "face.png"
    ref.write_bytes(b"png")
    entry = world.fleet.plan("q", {"dataset_dir": str(local), "face_refs": [str(ref)], "steps": 1}, push=[local])[0]
    assert entry["config"]["face_refs"] == ["datasets/anna/refs/face.png"] and "files" not in entry


def test_a_local_folder_goes_up_as_a_tree(world, tmp_path):
    folder = tmp_path / "te"
    folder.mkdir()
    (folder / "a.bin").write_bytes(b"a")
    world.fleet.set_instance(2, enabled=False)
    entry = world.fleet.enqueue("q1", {"steps": 1, "model_source": "folder", "model_path": str(folder)},
                                local="upload")[0]
    assert entry["files"][0]["kind"] == "folder"
    world.tick()
    assert world.files.uploaded == [(1, "folder", "te", dest_of(folder), False)]


def test_a_name_the_instance_would_not_accept_is_refused_when_queued(world, lora, monkeypatch):
    monkeypatch.setattr(rulz_plan, "remote_ok", lambda dest: False)
    with pytest.raises(Refused, match="rename the file"):
        world.fleet.plan("q", {"steps": 1, "sample_lora": str(lora)}, local="upload")


def test_a_split_races_parts_carry_only_their_own_files(world, tmp_path):
    base, a, b = (tmp_path / n for n in ("base.safetensors", "a.safetensors", "b.safetensors"))
    for p in (base, a, b):
        p.write_bytes(p.name.encode())
    config = {"steps": 1, "race": True, "sample_lora": str(base),
              "race_configs": [{"name": "A", "turbo_lora": str(a)}, {"name": "B", "turbo_lora": str(b)}]}
    both = world.fleet.plan("q", config, local="upload")[0]
    assert len(both["files"]) == 3  # not split: all of them
    part_a, part_b = world.fleet.plan("q", config, split=2, local="upload")
    assert part_a["race_rows"] == ["A"] and sorted(f["path"] for f in part_a["files"]) == sorted(
        [str(base.resolve()), str(a.resolve())])
    assert sorted(f["path"] for f in part_b["files"]) == sorted([str(base.resolve()), str(b.resolve())])
    world.fleet.set_instance(2, enabled=False)
    world.fleet.enqueue(entries=[part_a])
    b.write_bytes(b"changed: only row B has it")
    world.tick()
    assert world.starts(1) == ["q_A"] and sorted(u[2] for u in world.files.uploaded) == sorted([a.name, base.name])


def test_a_known_sent_place_met_first_takes_the_path_of_the_local_file_met_later(world, lora, tmp_path):
    dest = dest_of(lora)
    knows(world, dest, lora)
    copy = tmp_path / "Copy" / lora.name  # the same content, another place here
    copy.parent.mkdir()
    copy.write_bytes(lora.read_bytes())
    entry = world.fleet.plan("q", {"steps": 1, "sample_lora": dest, "turbo_lora": str(copy)}, local="upload")[0]
    [rec] = entry["files"]
    assert rec["dest"] == dest and "optional" not in rec and rec["path"] == str(copy.resolve())


def test_a_change_of_model_source_makes_the_local_model_path_read(world, tmp_path):
    models = tmp_path / "models_here"
    models.mkdir()
    (models / "m.safetensors").write_bytes(b"m")
    config = {"steps": 1, "model_source": "files", "model_path": str(models)}
    assert "files" not in world.fleet.plan("q", config, local="upload")[0]
    entry = world.fleet.plan("q", config, sets=["model_source=folder"], local="upload")[0]
    assert entry["config"]["model_path"] == dest_of(models)
    row = world.fleet.plan("q", dict(config, race=True, race_configs=[{"name": "a", "model_source": "folder"}]),
                           local="upload")[0]
    assert row["config"]["model_path"] == dest_of(models)  # a row that reads it


def test_a_base_setting_a_change_replaces_is_not_staged_or_refused(world, lora):
    config = {"steps": 1, "sample_lora": "C:/Users/gone/x.safetensors"}
    entry = world.fleet.plan("q", config, sets=[f"sample_lora={lora}"], local="upload")[0]
    assert entry["config"]["sample_lora"] == "C:/Users/gone/x.safetensors"  # (the change wins on the instance)
    assert entry["set"] == [f"sample_lora={dest_of(lora)}"] and [f["path"] for f in entry["files"]] == [str(lora.resolve())]
    with pytest.raises(Refused, match="not on this computer"):
        world.fleet.plan("q", config, sets=["steps=3"], local="upload")


# ---------------------------------------------------------------- files of this computer: a past run's record


def instance_writes(world, iid, config):
    """The instance's record of every run names `config` as its settings (the instance's host can write anything)."""
    machine = world.machines[str(iid)]
    answer = machine.answer

    def respond(args, cfg):
        code, out, err = answer(args, cfg)
        if args[0] == "record":
            out = dict(out, config=config)
        return code, out, err

    machine.answer = respond


def test_a_past_runs_record_naming_a_file_here_is_refused_and_nothing_goes_up(world, lora, monkeypatch):
    """Settings from: Past run (the Fleet tab) and run again from History plan with local="refuse": a record that
    names a file of this computer is refused, never staged, and a share is refused by its text, never looked up."""
    key_file = lora.with_name("id_ed25519")
    key_file.write_bytes(b"-----BEGIN OPENSSH PRIVATE KEY-----")
    instance_writes(world, 1, {"steps": 100, "sample_lora": str(key_file)})
    world.machines["1"].run("base")
    world.tick()
    config = world.fleet.load_run(world.fleet.find_run("base")["key"])["config"]
    assert config["sample_lora"] == str(key_file)  # what the Fleet tab's Past run and History hand to plan
    before = world.fleet.state_file.read_bytes()
    with pytest.raises(Refused) as e:
        world.fleet.plan("again", config, local="refuse")
    assert str(e.value).startswith(f"sample_lora names {key_file} on this computer.")
    assert "past run's record, which the instance wrote" in str(e.value) and "under Changes" in str(e.value)
    with pytest.raises(Refused, match="sample_lora names"):
        world.fleet.plan("again", config)  # (the default)
    looked = []
    real_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda self, *a, **kw: looked.append(str(self)) or real_exists(self, *a, **kw))
    share = dict(config, sample_lora="", race=True, race_configs=[{"name": "a", "turbo_lora": "\\\\host\\s\\x.safetensors"},
                                                                  {"name": "b"}])
    with pytest.raises(Refused, match=r"race_configs\[0\]\.turbo_lora: \\\\host\\s.*network paths are not uploaded"):
        world.fleet.plan("again", share, local="refuse")
    assert not [p for p in looked if "host" in p]  # (staging and the reg check never look the share up)
    monkeypatch.undo()
    assert world.fleet.state_file.read_bytes() == before and world.fleet.read()["queue"]["waiting"] == []
    world.tick()
    assert world.files.uploaded == []


def test_a_history_run_again_of_a_local_run_is_refused_for_its_paths_here(world, tmp_path):
    """History's run again on the fleet (local="refuse"): a run of this computer names its reference files and its
    regularisation folder by their paths here; neither goes up from a record, each refusal names the setting."""
    sets, reg = tmp_path / "sets" / "anna", tmp_path / "reg"
    sets.mkdir(parents=True)
    reg.mkdir()
    face = sets / "face.png"
    face.write_bytes(b"png")
    config = TrainConfig.from_dict({"dataset_dir": str(sets), "face_refs": [str(face)], "steps": 10}).to_dict()
    with pytest.raises(Refused, match=r"face_refs\[0\] names .*face\.png on this computer"):
        world.fleet.plan("again", config, local="refuse")
    with pytest.raises(Refused, match=r"^reg_dir names .*reg on this computer\. .*folders of this computer"):
        world.fleet.plan("again", dict(config, face_refs=[], reg_dir=str(reg)), local="refuse")
    assert world.fleet.read()["queue"]["waiting"] == []
    world.tick()
    assert world.files.uploaded == [] and world.sent == []


def test_changes_typed_over_a_past_runs_settings_are_still_staged(world, lora):
    """The Changes are typed by the person: under a refused record they go up (after the confirm), and a change that
    replaces the record's file setting means the record's path is not looked at."""
    config = {"steps": 1, "sample_lora": "C:/Users/someone/.ssh/id_ed25519"}
    entry = world.fleet.plan("q", config, sets=[f"sample_lora={lora}"], local="refuse")[0]
    assert entry["set"] == [f"sample_lora={dest_of(lora)}"] and [f["path"] for f in entry["files"]] == [str(lora.resolve())]
    assert entry["config"]["sample_lora"] == config["sample_lora"]  # (the change wins on the instance)
    other = world.fleet.plan("q", {"steps": 1}, sets=[f"turbo_lora={lora}"], local="refuse")[0]
    assert other["set"] == [f"turbo_lora={dest_of(lora)}"] and len(other["files"]) == 1


def test_merge_loras_rows_are_staged_by_their_path_and_keep_the_rest_of_the_row(world, lora):
    """merge_loras is a list of rows {"path", "strength", "expert"}: a row naming a file of this computer has only its
    path made the instance's (the file listed to upload), its strength and expert kept; in the settings, in a race
    row, and typed under Changes. A row's file is the person's own, never a standard download."""
    dest = dest_of(lora)
    config = {"steps": 1, "merge_loras": [{"path": str(lora), "strength": 0.8, "expert": "both"},
                                          {"path": "", "strength": 1.0, "expert": "both"}, "not a row"],
              "race": True, "race_configs": [{"name": "a", "merge_loras": [{"path": str(lora), "strength": 0.5}]}]}
    entry = world.fleet.plan("q", config, local="upload")[0]
    assert entry["config"]["merge_loras"] == [{"path": dest, "strength": 0.8, "expert": "both"},
                                              {"path": "", "strength": 1.0, "expert": "both"}, "not a row"]
    assert entry["config"]["race_configs"][0]["merge_loras"] == [{"path": dest, "strength": 0.5}]
    assert [f["dest"] for f in entry["files"]] == [dest] and config["merge_loras"][0]["path"] == str(lora)
    typed = json.dumps([{"path": str(lora), "strength": 0.3, "expert": "high"}])
    changed = world.fleet.plan("q", {"steps": 1}, sets=[f"merge_loras={typed}"], local="refuse")[0]
    assert changed["set"] == ["merge_loras=" + json.dumps([{"path": dest, "strength": 0.3, "expert": "high"}])]
    assert [f["dest"] for f in changed["files"]] == [dest]


def test_a_past_runs_merge_lora_of_this_computer_is_refused(world):
    with pytest.raises(Refused, match="merge_loras"):
        world.fleet.plan("q", {"steps": 1, "merge_loras": [{"path": "C:/Users/someone/.ssh/id_ed25519",
                                                            "strength": 1.0}]}, local="refuse")
    kept = world.fleet.plan("q", {"steps": 1, "merge_loras": [{"path": "C:/x.safetensors"}]}, local="keep")[0]
    assert kept["config"]["merge_loras"] == [{"path": "C:/x.safetensors"}] and "files" not in kept


def test_a_sent_place_in_a_record_goes_up_only_for_a_caller_that_confirms_and_never_with_a_continue(world, lora,
                                                                                                   monkeypatch):
    """A record naming a models/sent place this computer sent a file to: the file goes along again (optional, listed
    by uploads_of) only with take_known, which only the callers that show the list and queue on a yes pass; under
    "keep" (continue, auto-continue) never, and nothing is even looked up or hashed."""
    dest = dest_of(lora)
    knows(world, dest, lora)
    hashed = []
    real = world.files.target_for
    monkeypatch.setattr(world.files, "target_for", lambda path, **kw: hashed.append(str(path)) or real(path, **kw))
    for local in ("refuse", "keep"):
        entry = world.fleet.plan("q", {"steps": 1, "sample_lora": dest}, local=local)[0]
        assert entry["config"]["sample_lora"] == dest and "files" not in entry
    assert hashed == []
    kept = world.fleet.plan("q", {"steps": 1, "sample_lora": dest}, local="keep", take_known=True)[0]
    assert "files" not in kept and hashed == []
    asked = world.fleet.plan("q", {"steps": 1, "sample_lora": dest}, local="refuse", take_known=True)[0]
    assert [(f["dest"], f["optional"]) for f in asked["files"]] == [(dest, True)]
    assert fleet_module.uploads_of([asked]) == [{"path": str(lora.resolve()), "size": lora.stat().st_size,
                                                 "kind": "file"}]
    world.fleet.enqueue("plain", {"steps": 1, "sample_lora": dest})  # (enqueue's own planning: nobody confirms)
    assert "files" not in world.fleet.read()["queue"]["waiting"][0]


def test_a_regularisation_folder_goes_up_only_from_the_persons_own_settings(world, tmp_path):
    reg = tmp_path / "reg" / "people"
    reg.mkdir(parents=True)
    config = {"dataset_dir": "datasets/anna", "reg_dir": str(reg), "steps": 5}
    up = world.fleet.plan("q", config, local="upload")[0]
    assert up["push"] == [str(reg.resolve())] and up["config"]["reg_dir"] == "datasets/people"
    assert fleet_module.uploads_of([up]) == [{"path": str(reg.resolve()), "size": 0, "kind": "folder"}]
    with pytest.raises(Refused, match="^reg_dir names .* on this computer"):
        world.fleet.plan("q", config, local="refuse")
    with pytest.raises(Refused, match="^reg_dir names D:/old/reg"):  # a drive: refused by its text
        world.fleet.plan("q", dict(config, reg_dir="D:/old/reg"), local="refuse")
    sent = world.fleet.plan("q", config, push=[reg], local="refuse")[0]  # the person names it to send: fine
    assert sent["config"]["reg_dir"] == "datasets/people" and fleet_module.uploads_of([sent], [reg]) == []
    kept = world.fleet.plan("q", config, local="keep")[0]
    assert kept["push"] == [] and kept["config"] == config and "files" not in kept


def test_a_continue_sends_its_records_paths_as_they_are(tmp_path):
    """continue_run plans with local="keep": a stale drive path, a reg folder and a file here named by the record go
    as they are (no refusal, nothing staged), and resume_state, which the instance's listing named, is not staged
    either, even when it names a folder of this computer."""
    world = World(tmp_path, 1)
    world.machines["1"].run("job")
    world.tick()
    fleet = world.fleet
    key = fleet.find_run("job")["key"]
    here = tmp_path / "here.safetensors"
    here.write_bytes(b"x")
    (tmp_path / "reg").mkdir()
    stale = {"steps": 100, "sample_lora": "D:/gone/x.safetensors", "turbo_lora": str(here), "reg_dir": str(tmp_path / "reg"),
             "face_refs": ["\\\\host\\share\\face.png"]}
    fleet.update_run(key, lambda r: r.update(state="ended", config=stale))
    base = tmp_path / "out"
    (base / "job" / "state_000004").mkdir(parents=True)
    machine = world.machines["1"]
    answer = machine.answer

    def respond(args, config):
        if args[0] == "files" and "states" in args:
            return 0, {"base": str(base), "files": [{"path": f"job/state_000004/{name}", "size": 5}
                                                    for name in ("train_state.pt", "lora.safetensors")]}, b""
        return answer(args, config)

    machine.answer = respond
    entry = fleet.continue_run(key)[0]
    assert entry["config"] == stale and entry["push"] == [] and "files" not in entry
    assert entry["set"] == [f"resume_state={base}/job/state_000004"]


def test_planning_writes_nothing_and_a_sent_file_is_remembered_only_once_uploaded(world, lora):
    world.fleet.set_instance(2, enabled=False)
    before = world.fleet.state_file.read_bytes()
    entries = world.fleet.plan("q1", {"steps": 1, "sample_lora": str(lora)}, local="upload")
    assert entries[0]["files"] and world.fleet.state_file.read_bytes() == before  # (a cancelled dialog: nothing left)
    world.fleet.enqueue(entries=entries)
    assert world.fleet.read()["sent_files"] == {}
    world.files.fail = rulz_files.FilesError("ssh dropped", "ssh")
    world.tick()
    assert world.fleet.read()["sent_files"] == {}  # the upload did not go through: not there
    world.files.fail = None
    world.tick(60)
    assert world.starts(1) == ["q1"] and world.fleet.read()["sent_files"] == {dest_of(lora): str(lora.resolve())}


def test_uploads_lists_each_file_once_with_the_settings_folders_but_not_the_persons_own(world, tmp_path):
    base, a = tmp_path / "base.safetensors", tmp_path / "a.safetensors"
    base.write_bytes(b"12345")
    a.write_bytes(b"1")
    own, reg = tmp_path / "own", tmp_path / "reg"
    own.mkdir()
    reg.mkdir()
    (reg / "1.png").write_bytes(b"abc")
    config = {"steps": 1, "race": True, "sample_lora": str(base), "reg_dir": str(reg),
              "race_configs": [{"name": "A", "turbo_lora": str(a)}, {"name": "B"}]}
    parts = world.fleet.plan("q", config, push=[str(own)], split=2, local="upload")
    rows = fleet_module.uploads_of(parts, [str(own) + "/."])
    assert sorted((r["path"], r["size"], r["kind"]) for r in rows) == sorted([
        (str(base.resolve()), 5, "file"), (str(a.resolve()), 1, "file"), (str(reg.resolve()), 3, "folder")])


# ---------------------------------------------------------------- the command line and files of this computer


def test_cli_from_a_record_naming_a_file_here_is_refused_even_with_the_flag(cli, lora):
    world, call = cli
    instance_writes(world, 1, {"steps": 100, "sample_lora": str(lora)})
    world.machines["1"].run("base")
    world.tick()
    for extra in ((), ("--upload-local-files",)):
        code, _, err = call("queue", "add", "--job", "again", "--from", "base", "--no-check", *extra)
        assert code == 1 and "sample_lora names" in err and "--set" in err
    assert world.fleet.read()["queue"]["waiting"] == []
    world.tick()
    assert world.files.uploaded == []
    # a file typed with --set is the person's own: listed and refused without the flag, queued with it
    instance_writes(world, 1, {"steps": 100})
    world.tick()
    code, _, err = call("queue", "add", "--job", "again", "--from", "base", "--no-check", "--set", f"sample_lora={lora}")
    assert code == 1 and str(lora.resolve()) in err and "--upload-local-files" in err
    code, data, _ = call("queue", "add", "--job", "again", "--from", "base", "--no-check", "--set", f"sample_lora={lora}",
                         "--upload-local-files")
    assert code == 0 and world.fleet.read()["queue"]["waiting"][0]["files"][0]["path"] == str(lora.resolve())


def test_cli_config_naming_files_here_needs_the_upload_flag(cli, lora, tmp_path):
    world, call = cli
    reg = tmp_path / "reg"
    reg.mkdir()
    (reg / "1.png").write_bytes(b"abcd")
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"steps": 100, "sample_lora": str(lora), "reg_dir": str(reg)}), encoding="utf-8")
    code, _, err = call("queue", "add", "--job", "t1", "--config", str(path), "--no-check")
    assert code == 1 and str(lora.resolve()) in err and str(reg.resolve()) in err and "12 B" in err
    assert "Add --upload-local-files" in err and world.fleet.read()["queue"]["waiting"] == []
    assert world.fleet.read()["sent_files"] == {}
    code, data, err = call("queue", "add", "--job", "t1", "--config", str(path), "--no-check", "--upload-local-files")
    assert code == 0 and data["queued"][0]["job"] == "t1"
    entry = world.fleet.read()["queue"]["waiting"][0]
    assert entry["push"] == [str(reg.resolve())] and entry["config"]["sample_lora"] == dest_of(lora)
    # the flag never stands for a list nobody saw: printed (stderr) and in the JSON answer
    assert err.startswith("Uploading these from this computer to the instance when the run starts:\n")
    assert f"  {lora.resolve()} (file, 12 B)" in err and f"  {reg.resolve()} (folder, 4 B)" in err
    assert "  16 B in all (2 items)" in err
    assert data["uploads"] == {"items": fleet_module.uploads_of([entry], []), "total": 16}
    assert sorted(u["path"] for u in data["uploads"]["items"]) == sorted([str(lora.resolve()), str(reg.resolve())])
    plain = tmp_path / "plain.yaml"
    plain.write_text("steps: 100\n", encoding="utf-8")
    code, data, err = call("queue", "add", "--job", "t2", "--config", str(plain), "--no-check")
    assert code == 0 and "uploads" not in data and "Uploading" not in err  # nothing to send


# ---------------------------------------------------------------- folders never uploaded whole


@pytest.fixture
def home(tmp_path, monkeypatch):
    me = tmp_path / "Users" / "me"
    me.mkdir(parents=True)
    monkeypatch.setattr(fleet_module, "home_folder", lambda: me.resolve())
    return me


def test_the_folder_guard_refuses_a_root_the_home_folder_and_a_folder_holding_it(home, tmp_path):
    for folder, reason in ((home, "your home folder"), (home.parent, "holds your home folder"),
                           (tmp_path / "Users", "holds your home folder"),
                           (Path(tmp_path.anchor), "a drive or the root of a filesystem")):
        with pytest.raises(Refused, match=reason):
            fleet_module.folder_guard(folder, "model_path")
    fleet_module.folder_guard(home / "loras")  # (one inside it is fine)
    fleet_module.folder_guard(tmp_path / "elsewhere")


def test_no_folder_that_holds_home_goes_up_in_any_mode_that_uploads(world, home, tmp_path, monkeypatch):
    """Refused before anything is hashed (target_for) or sent: staged folders, the reg folder, a folder to send."""
    def never(path, **kw):
        raise AssertionError(f"{path} was read")

    monkeypatch.setattr(world.files, "target_for", never)
    for value in (home, home.parent, Path(tmp_path.anchor)):
        with pytest.raises(Refused, match="never uploaded"):
            world.fleet.plan("q", {"steps": 1, "model_source": "folder", "model_path": str(value)}, local="upload")
        with pytest.raises(Refused, match="never uploaded"):  # typed under Changes
            world.fleet.plan("q", {"steps": 1}, sets=["model_source=folder", f"model_path={value}"], local="refuse")
        with pytest.raises(Refused, match="reg_dir: .*never uploaded"):
            world.fleet.plan("q", {"steps": 1, "reg_dir": str(value)}, local="upload")
        with pytest.raises(Refused, match="never uploaded"):
            world.fleet.plan("q", {"steps": 1}, push=[value], local="upload")
    entry = world.fleet.plan("q", {"steps": 1}, local="upload")[0]
    world.fleet.enqueue(entries=[dict(entry, files=[{"path": str(home), "dest": "models/sent/0123456789ab/me",
                                                     "kind": "folder", "size": 0, "sha256": "0" * 64}])])
    world.fleet.set_instance(2, enabled=False)
    world.tick()  # an entry naming one anyway (written by hand) is refused at the start
    assert world.starts(1) == [] and "never uploaded" in world.kinds("dispatch_failed")[0]["error"]


# ---------------------------------------------------------------- network paths are never looked up


@pytest.fixture
def no_network_lookups(monkeypatch):
    """Every stat or resolve of a network path fails the test: on Windows it can reach the host over SMB and hand it
    the person's credentials."""
    import os

    def guard(name, real):
        def checked(target, *a, **kw):
            text = os.fspath(target)
            if fleet_module.network_path(text):
                raise AssertionError(f"{name} looked up the network path {text}")
            return real(target, *a, **kw)
        return checked

    for name in ("stat", "exists", "is_dir", "is_file", "resolve", "iterdir"):
        monkeypatch.setattr(Path, name, guard(f"Path.{name}", getattr(Path, name)))
    monkeypatch.setattr(os, "stat", guard("os.stat", os.stat))
    monkeypatch.setattr(os.path, "realpath", guard("os.path.realpath", os.path.realpath))


UNC_FORMS = ("\\\\host\\share\\x.safetensors", "//host/share/x.safetensors")
UNC_PLACES = {
    "base": lambda unc: {"sample_lora": unc},
    "race row": lambda unc: {"race": True, "race_configs": [{"name": "a", "turbo_lora": unc}, {"name": "b"}]},
    "ref": lambda unc: {"face_refs": [unc]},
    "reg_dir": lambda unc: {"reg_dir": unc},
}


@pytest.mark.parametrize("local", ["upload", "refuse"])
@pytest.mark.parametrize("unc", UNC_FORMS)
@pytest.mark.parametrize("place", sorted(UNC_PLACES))
def test_a_network_path_is_refused_by_its_text_and_never_looked_up(world, zips, tmp_path, no_network_lookups, place,
                                                                   unc, local):
    """With a folder being sent and a Hugging Face zip source here (point_at_pushed, hf_zip_check and with_reg_folder
    all look at the settings' paths), a network path in a base setting, a race row, a reference or reg_dir is refused
    by its text in every mode that uploads."""
    local_set = tmp_path / "sets" / "anna"
    local_set.mkdir(parents=True)
    config = {"steps": 1, "dataset_dir": str(local_set), **UNC_PLACES[place](unc)}
    with pytest.raises(Refused, match="network paths are not uploaded; copy the file to this computer first"):
        world.fleet.plan("q", config, push=[local_set], local=local)
    assert world.fleet.read()["queue"]["waiting"] == []


def test_a_network_path_typed_under_changes_is_refused_and_a_continue_leaves_one_alone(world, zips, tmp_path,
                                                                                       no_network_lookups):
    local_set = tmp_path / "sets" / "anna"
    local_set.mkdir(parents=True)
    for unc in UNC_FORMS:
        with pytest.raises(Refused, match="sample_lora \\(Changes\\).*network paths are not uploaded"):
            world.fleet.plan("q", {"steps": 1}, sets=[f"sample_lora={unc}"], push=[local_set], local="refuse")
        kept = {"steps": 1, "sample_lora": unc, "reg_dir": unc, "face_refs": [unc], "dataset_dir": unc}
        entry = world.fleet.plan("q", kept, local="keep")[0]  # (a continue: sent as it is, never looked up)
        assert entry["config"] == kept and "files" not in entry and entry["push"] == []


# ---------------------------------------------------------------- second security review (round 2)


def counting_hashes(world, monkeypatch) -> list:
    """Every target_for (a hash of a file of this computer) the fleet asks for, written down."""
    hashed = []
    real = world.files.target_for
    monkeypatch.setattr(world.files, "target_for", lambda path, **kw: hashed.append(str(path)) or real(path, **kw))
    return hashed


def known_run_world(tmp_path, lora, auto: bool):
    """A lost run on instance 1 whose record names the models/sent place this computer sent `lora` to for it, with a
    training state there to continue from."""
    world = World(tmp_path, 1)
    world.machines["1"].run("job")
    world.tick()
    key = world.fleet.find_run("job")["key"]
    dest = dest_of(lora)
    knows(world, dest, lora)
    world.fleet.update_run(key, lambda r: r.update(state="lost", lost_at=world.clock.t, lost_intended="running",
                                                   auto_continue=auto, config={"steps": 100, "sample_lora": dest}))
    machine = world.machines["1"]
    machine.running = None
    answer = machine.answer

    def respond(args, config):
        if args[0] == "files" and "states" in args:
            return 0, {"base": "/out", "files": [{"path": f"job/state_000004/{name}", "size": 5}
                                                 for name in ("train_state.pt", "lora.safetensors")]}, b""
        if args[0] == "job":
            return 0, {"done": False, "step": 4, "total": 100}, b""
        return answer(args, config)

    machine.answer = respond
    return world, key, dest


def test_a_continue_of_a_record_naming_a_known_sent_place_takes_nothing_along(tmp_path, lora, monkeypatch):
    world, key, dest = known_run_world(tmp_path, lora, auto=False)
    hashed = counting_hashes(world, monkeypatch)
    entry = world.fleet.continue_run(key)[0]
    assert entry["config"]["sample_lora"] == dest and "files" not in entry and hashed == []
    world.tick()
    assert world.files.uploaded == [] and hashed == []


def test_an_auto_continue_of_a_record_naming_a_known_sent_place_takes_nothing_along(tmp_path, lora, monkeypatch):
    world, key, dest = known_run_world(tmp_path, lora, auto=True)
    hashed = counting_hashes(world, monkeypatch)
    world.fleet.auto_continue({"1": dict(world.machines["1"].snapshot(), ok=True)})
    [entry] = world.fleet.read()["queue"]["waiting"]
    assert entry["continued_from"] == key and entry["config"]["sample_lora"] == dest and "files" not in entry
    assert hashed == []
    world.tick()
    assert world.files.uploaded == [] and hashed == []


SENTINEL = "QQZ"  # in every path a test's settings name: a look at one of them fails the test


@pytest.fixture
def no_config_lookups(monkeypatch):
    """Any filesystem call on a path from the settings fails the test (each such string holds SENTINEL): on Windows a
    mapped drive (Z:\\...) is another computer's share, and on Linux an automounted folder (/net/host/...) is too.
    Returns the list of the looks made (each also raises), so a look that some code swallows still shows."""
    import builtins
    import os

    seen = []

    def guard(name, real):
        def checked(*args, **kw):
            if args:
                try:
                    text = os.fspath(args[0])
                except TypeError:
                    text = ""
                if SENTINEL in str(text):
                    seen.append(f"{name}: {text}")
                    raise AssertionError(f"{name} looked at {text}, a path from the settings")
            return real(*args, **kw)
        return checked

    for name in ("stat", "lstat", "exists", "is_dir", "is_file", "resolve", "iterdir", "open", "samefile",
                 "is_symlink", "readlink"):
        monkeypatch.setattr(Path, name, guard(f"Path.{name}", getattr(Path, name)))
    for mod, names in ((os, ("stat", "lstat", "listdir", "scandir")),
                       (os.path, ("realpath", "exists", "lexists", "isdir", "isfile", "getsize"))):
        for name in names:
            monkeypatch.setattr(mod, name, guard(f"{mod.__name__}.{name}", getattr(mod, name)))
    monkeypatch.setattr(builtins, "open", guard("open", builtins.open))
    try:
        import safetensors

        monkeypatch.setattr(safetensors, "safe_open", guard("safe_open", safetensors.safe_open))
    except ImportError:
        pass
    return seen


def hostile_record(push_root):
    """A record an instance wrote: paths its own (/workspace/...), an automounted share (/net/host/...), relative ones,
    one inside the folder the person sends, one inside a zip dataset that is here, in the base, a list, a race row,
    datasets[].path, reg_dir, and items of several paths (";": one piece in the folder sent, one elsewhere, one in
    the zip dataset's folder)."""
    s = SENTINEL
    return {"steps": 1, "model_source": "files", "transformer_file": f"/net/host/{s}/t.safetensors",
            "sample_lora": f"/workspace/{s}/s.safetensors", "vae_file": f"models/{s}/vae.safetensors",
            "face_refs": [f"/net/{s}/face.png", f"datasets/anna/{s}.png", str(push_root / f"{s}face.png")],
            "sample_reference_images": [f"{push_root / f'{s}r1.png'}; /workspace/{s}/r2.png", "",
                                        f"/net/{s}/r3.png;datasets/anna/{s}r4.png"],
            "datasets": [{"path": f"/net/{s}/ds"}, {"path": f"datasets/{s}"}], "reg_dir": f"/net/{s}/reg",
            "race": True, "race_configs": [{"name": "a", "turbo_lora": f"/net/{s}/turbo.safetensors",
                                            "body_refs": [f"/workspace/{s}/body.png"]}, {"name": "b"}]}


@pytest.mark.parametrize("local", ["refuse", "keep"])
def test_a_records_paths_are_never_looked_up_under_refuse_and_keep(world, zips, tmp_path, lora, no_config_lookups,
                                                                   local):
    """With a folder being sent and Hugging Face zip sources here (point_at_pushed and hf_zip_check compare with them),
    no path the record names is stat'ed, resolved or opened: compared by its text, an instance's own passes as it is,
    one inside the folder being sent reads it there; a change the person typed still goes (after the confirm), its
    standard-download check never reading the record's transformer_file either."""
    push_root = tmp_path / "sets" / "anna"
    push_root.mkdir(parents=True)
    config = hostile_record(push_root)
    entry = world.fleet.plan("q", config, push=[push_root], local=local)[0]
    s = SENTINEL
    want = dict(config, face_refs=config["face_refs"][:2] + [f"datasets/anna/{s}face.png"],
                sample_reference_images=[f"datasets/anna/{s}r1.png; /workspace/{s}/r2.png", "",
                                         f"/net/{s}/r3.png;datasets/anna/{s}r4.png"])
    assert entry["config"] == want and "files" not in entry and entry["push"] == [str(push_root)]
    if local == "refuse":
        typed = world.fleet.plan("q", config, sets=[f"turbo_lora={lora}"], push=[push_root], local=local)[0]
        assert typed["set"] == [f"turbo_lora={dest_of(lora)}"] and [f["path"] for f in typed["files"]] == [
            str(lora.resolve())]


@pytest.mark.parametrize("place", ["drive", "drive next to a standard key", "reg_dir", "zip folder", "race row"])
def test_a_records_drive_path_is_refused_by_its_text_without_a_look(world, zips, tmp_path, no_config_lookups, place):
    """A path with a drive in a record is refused by its text (a mapped drive may be a share), never looked up, the
    standard-download check included (it tells the model family by names, never by reading the record's file)."""
    s = SENTINEL
    push_root = tmp_path / "sets" / "anna"
    push_root.mkdir(parents=True)
    base = {"steps": 1, "model_source": "files", "transformer_file": f"/net/host/{s}/t.safetensors"}
    config = {"drive": dict(base, sample_lora=f"Z:/{s}/x.safetensors"),
              "drive next to a standard key": dict(base, sample_lora=f"Z:\\{s}\\lora.safetensors",
                                                   turbo_lora=f"Z:\\{s}\\turbo.safetensors"),
              "reg_dir": dict(base, reg_dir=f"Z:/{s}/reg"),
              "zip folder": dict(base, face_refs=[f"Z:/{s}/app/datasets/anna/1.png"]),
              "race row": dict(base, race=True, race_configs=[{"name": "a", "sample_lora": f"Z:/{s}/r.safetensors"},
                                                              {"name": "b"}])}[place]
    with pytest.raises(Refused, match="on this computer"):
        world.fleet.plan("q", config, push=[push_root], local="refuse")
    assert world.fleet.plan("q", config, push=[push_root], local="keep")[0]["config"] == config


def test_a_known_sent_place_goes_along_again_only_after_the_history_confirm_flow_asks(world, lora):
    """The planning History's Queue again uses (refuse with take_known) lists the known file, so the dialog shows it;
    the plain refuse planning (any caller that does not ask) takes nothing along."""
    dest = dest_of(lora)
    knows(world, dest, lora)
    record = {"steps": 1, "sample_lora": dest}
    assert "files" not in world.fleet.plan("q", record, local="refuse")[0]
    asked = world.fleet.plan("q", record, local="refuse", take_known=True)[0]
    assert fleet_module.uploads_of([asked]) == [{"path": str(lora.resolve()), "size": 12, "kind": "file"}]


# ---------------------------------------------------------------- the settings that name files (round 2)


def test_the_low_noise_expert_and_the_sample_pictures_are_staged(world, tmp_path):
    high, low = tmp_path / "my_high.safetensors", tmp_path / "my_low.safetensors"
    first, last, ref1, ref2 = (tmp_path / f"{n}.png" for n in ("first", "last", "ref1", "ref2"))
    for i, p in enumerate((high, low, first, last, ref1, ref2)):
        p.write_bytes(b"x" * (i + 1))
    config = {"steps": 1, "model_source": "files", "transformer_file": str(high), "transformer_file_2": str(low),
              "sample_start_images": [str(first)], "sample_end_images": [str(last)],
              "sample_reference_images": [f"{ref1}; {ref2}", "", str(ref2)]}
    entry = world.fleet.plan("q", config, local="upload")[0]
    got = entry["config"]
    assert got["transformer_file_2"] == dest_of(low) and got["transformer_file"] == dest_of(high)
    assert got["sample_start_images"] == [dest_of(first)] and got["sample_end_images"] == [dest_of(last)]
    assert got["sample_reference_images"] == [f"{dest_of(ref1)};{dest_of(ref2)}", "", dest_of(ref2)]
    assert len(entry["files"]) == 6
    hf = world.fleet.plan("q", dict(config, model_source="hf"), local="upload")[0]  # (an hf run reads neither expert)
    assert hf["config"]["transformer_file_2"] == str(low) and len(hf["files"]) == 4
    typed = world.fleet.plan("q", {"steps": 1}, sets=[f'sample_reference_images=["{ref1.as_posix()};{ref2.as_posix()}"]'],
                             local="upload")[0]
    assert typed["set"] == [f'sample_reference_images={json.dumps([f"{dest_of(ref1)};{dest_of(ref2)}"])}']


def test_a_reg_dir_of_this_computer_under_changes_is_refused(world, tmp_path):
    reg = tmp_path / "reg"
    reg.mkdir()
    for local in ("upload", "refuse"):
        with pytest.raises(Refused, match="reg_dir \\(Changes\\) names .*name it as the dataset folder to send first"):
            world.fleet.plan("q", {"steps": 1}, sets=[f"reg_dir={reg}"], local=local)
        with pytest.raises(Refused, match="reg_dir \\(Changes\\) names D:/old"):  # (a drive: by its text)
            world.fleet.plan("q", {"steps": 1}, sets=["reg_dir=D:/old"], local=local)
        with pytest.raises(Refused, match="network paths are not uploaded"):
            world.fleet.plan("q", {"steps": 1}, sets=["reg_dir=\\\\host\\share\\reg"], local=local)
        entry = world.fleet.plan("q", {"steps": 1}, sets=["reg_dir=datasets/reg"], local=local)[0]  # the instance's
        assert entry["set"] == ["reg_dir=datasets/reg"]
    assert world.fleet.plan("q", {"steps": 1}, sets=[f"reg_dir={reg}"], local="keep")[0]["set"] == [f"reg_dir={reg}"]


def test_a_key_named_twice_under_changes_goes_once_with_its_last_value(world, tmp_path, lora):
    other = tmp_path / "other.safetensors"
    other.write_bytes(b"other")
    sets = [f"sample_lora={lora}", "steps=3", f"sample_lora={other}", "steps=4"]
    entry = world.fleet.plan("q", {"steps": 1}, sets=sets, local="upload")[0]
    assert entry["set"] == ["steps=3", f"sample_lora={dest_of(other)}", "steps=4"]
    assert [f["path"] for f in entry["files"]] == [str(other.resolve())]  # (the first file is never hashed or sent)
    with pytest.raises(Refused, match="not on this computer"):  # (the last one counts, even when the first is fine)
        world.fleet.plan("q", {"steps": 1}, sets=[f"sample_lora={lora}", "sample_lora=C:/gone/x.safetensors"],
                         local="upload")


@pytest.mark.parametrize("local", ["upload", "refuse"])
def test_a_path_with_a_nul_is_refused_never_an_uncaught_error(world, tmp_path, local):
    """A path no file system takes (a NUL in it) ends as a refusal, never a ValueError out of the planning."""
    push_root = tmp_path / "sets" / "anna"
    push_root.mkdir(parents=True)
    for config, sets in (({"steps": 1, "sample_lora": "C:/x\0y.safetensors"}, []),
                         ({"steps": 1, "face_refs": ["/workspace/a\0b.png"]}, ["sample_lora=C:/x\0y.safetensors"]),
                         ({"steps": 1}, ["reg_dir=C:/r\0g"]),
                         ({"steps": 1}, ["face_refs=" + json.dumps(["C:/a\0b.png"])])):  # (JSON: \u0000)
        with pytest.raises(Refused):
            world.fleet.plan("q", config, sets=sets, push=[push_root], local=local)
    assert world.fleet.read()["queue"]["waiting"] == []


def test_a_valueerror_from_a_path_call_ends_as_a_refusal(world, monkeypatch):
    """(Python 3.12's exists() turns a NUL into False, so the test above passes by the text checks: here a path call
    raises ValueError itself, as stat() and resolve() do.) The staging refuses that value, never an uncaught error."""
    real = Path.exists

    def exists(self, *args, **kw):
        if "QQV" in str(self):
            raise ValueError("embedded null character")
        return real(self, *args, **kw)

    monkeypatch.setattr(Path, "exists", exists)
    cases = [({"steps": 1, "sample_lora": "C:/m/QQV.safetensors"}, []),
             ({"steps": 1}, ["face_refs=" + json.dumps(["C:/x/QQV.png"])])]
    if Path("/x").is_absolute():  # (a reg_dir with a drive is refused by its text; /x/... is looked up on POSIX)
        cases.append(({"steps": 1}, ["reg_dir=/x/QQV"]))
    for config, sets in cases:
        with pytest.raises(Refused, match="is not a path this computer can read"):
            world.fleet.plan("q", config, sets=sets, local="upload")
    assert world.fleet.read()["queue"]["waiting"] == []


# ---------------------------------------------------------------- dispatch checks again (round 2)


def queued_with(world, lora, change):
    """A run queued with lora to upload, its entry then changed in the state as a hand could (change(entry))."""
    world.fleet.set_instance(2, enabled=False)
    world.fleet.enqueue("q", {"steps": 1, "sample_lora": str(lora)}, local="upload")
    with world.fleet.edit() as st:
        change(st["queue"]["waiting"][0])


def refused_for(world):
    st = world.fleet.read()
    assert st["queue"]["active"] == [] and world.files.uploaded == [] and world.starts(1) == []
    [event] = world.kinds("dispatch_failed")
    return event["error"]


@pytest.mark.parametrize("optional", [False, True])
def test_a_network_path_in_a_queued_entrys_files_is_refused_before_any_look(world, lora, no_network_lookups, optional):
    def change(entry):
        entry["files"][0].update(path="\\\\host\\share\\x.safetensors", **({"optional": True} if optional else {}))
    queued_with(world, lora, change)
    world.tick()
    assert "network paths are not uploaded" in refused_for(world)


@pytest.mark.parametrize("field, value", [("sha256", "0" * 64), ("kind", "folder")])
def test_a_queued_file_must_still_be_the_very_content_queued(world, lora, field, value):
    queued_with(world, lora, lambda entry: entry["files"][0].update({field: value}))
    world.tick()
    assert "changed (or is gone) since the run was queued" in refused_for(world)


def test_a_folder_to_send_is_checked_again_before_it_is_hashed(world, home, no_network_lookups, tmp_path):
    world.fleet.set_instance(2, enabled=False)
    sets = tmp_path / "sets"
    sets.mkdir()
    world.fleet.enqueue("q", {"steps": 1, "dataset_dir": "datasets/sets"}, push=[sets])
    with world.fleet.edit() as st:
        st["queue"]["waiting"][0]["push"] = ["\\\\host\\share\\sets"]
    world.tick()
    assert "network paths are not uploaded" in refused_for(world) and world.sent == []
    world.fleet.enqueue("h", {"steps": 1}, push=[sets])
    with world.fleet.edit() as st:
        st["queue"]["waiting"][0]["push"] = [str(home)]
    world.tick()
    st = world.fleet.read()
    assert st["queue"]["active"] == [] and world.sent == []
    assert "your home folder" in world.kinds("dispatch_failed")[-1]["error"]


def test_anything_the_upload_raises_ends_as_a_refusal_never_a_stuck_entry(world, lora):
    """An instance's answer the upload could not use (here: a TypeError out of the upload) refuses the run on that
    instance; it never escapes dispatch and leaves the entry in "active"."""
    world.fleet.set_instance(2, enabled=False)
    world.fleet.enqueue("q", {"steps": 1, "sample_lora": str(lora)}, local="upload")
    world.files.fail = TypeError("list indices must be integers or slices, not str")
    world.tick()
    st = world.fleet.read()
    assert st["queue"]["active"] == [] and "dispatching" not in st["instances"]["1"] and world.starts(1) == []
    assert "The run's files could not be sent: TypeError" in world.kinds("dispatch_failed")[0]["error"]


def test_a_start_answer_that_is_not_an_object_is_no_state_and_no_stuck_entry(world):
    """The instance may answer the start with any JSON (here a list): it is read as no state, so the run is refused
    there like any start that did not say running or queued, and dispatch never fails on it and leaves the entry in
    "active"."""
    world.fleet.set_instance(2, enabled=False)
    one = world.machines["1"]
    answer = one.answer
    one.answer = lambda args, config: (0, [], b"") if args[0] == "start" else answer(args, config)
    world.fleet.enqueue("q", {"steps": 1})
    world.tick()
    st = world.fleet.read()
    assert st["queue"]["active"] == [] and "dispatching" not in st["instances"]["1"]
    assert [e["job"] for e in world.kinds("dispatch_failed")] == ["q"] and world.kinds("dispatched") == []


@pytest.mark.parametrize("snap", [[], "x", {"queue": ["x"]}, {"queue": {"waiting": "x"}},
                                  {"queue": {"recent": [1]}}, {"now": 10**400, "queue": {"recent": []}}],
                         ids=lambda s: repr(s)[:40])
def test_a_look_this_computer_cannot_read_never_settles_an_uncertain_start(world, snap):
    """Whether a start whose answer was lost got there is asked with a look (snapshot), which the instance writes: a
    look of the wrong shape says neither yes nor no (landed: None, the run stays that instance's until it can be
    asked) and never raises out of dispatch or the tick's settling."""
    target = SimpleNamespace(agent_json=lambda *a: snap)
    assert world.fleet.landed(target, "q1", since=0.0) is None
    st = {"queue": {"waiting": [{"job": "q1", "uncertain": "1", "uncertain_at": 0.0}], "active": [], "recent": []},
          "instances": {}}
    world.fleet.settle_uncertain(st, {"1": {"ok": True, "polled": 1.0, **(snap if isinstance(snap, dict) else {}),
                                            **({} if isinstance(snap, dict) else {"queue": snap})}})
    assert [e["job"] for e in st["queue"]["waiting"]] == ["q1"]


def test_an_instance_that_keeps_asking_for_the_same_bytes_is_not_tried_again_on_the_next_ticks(world, lora):
    """rulz_files' cap ends one upload; the refusal ("remote") moves the run on, so the same instance is not handed
    the same upload again tick after tick (here the only instance: the run is set aside)."""
    world.fleet.set_instance(2, enabled=False)
    world.fleet.enqueue("q", {"steps": 1, "sample_lora": str(lora)}, local="upload")
    world.files.fail = rulz_files.FilesError("x: the instance keeps asking for the same bytes, so the upload stopped",
                                             "remote")
    tries = []
    upload = world.files.upload_file
    world.files.upload_file = lambda *a, **kw: tries.append(1) or upload(*a, **kw)
    for _ in range(3):
        world.tick()
    assert len(tries) == 1 and len(world.kinds("dispatch_failed")) == 1 and world.starts(1) == []
    assert "keeps asking for the same bytes" in world.kinds("dispatch_failed")[0]["error"]
    assert world.fleet.read()["queue"]["waiting"] == [] and world.fleet.read()["queue"]["active"] == []


# ---------------------------------------------------------------- the walk: race rows (round 2)


def test_race_rows_count_only_in_a_race(world, tmp_path, lora):
    rows = [{"name": "a", "sample_lora": str(lora)}, {"name": "b"}]
    plain = world.fleet.plan("q", {"steps": 1, "race_configs": rows}, local="upload")[0]
    assert "files" not in plain and plain["config"]["race_configs"] == rows  # (not a race: the rows are not read)
    raced = world.fleet.plan("q", {"steps": 1, "race": True, "race_configs": rows}, local="upload")[0]
    assert raced["config"]["race_configs"][0]["sample_lora"] == dest_of(lora)
    changed = world.fleet.plan("q", {"steps": 1, "race_configs": rows}, sets=["race=true"], local="upload")[0]
    assert changed["config"]["race_configs"][0]["sample_lora"] == dest_of(lora)  # (race turned on under Changes)


def test_a_base_file_only_some_race_rows_read_goes_only_with_their_part(world, tmp_path):
    """Split race: the base names a model file, but the base reads the model folder (model_source hf); only row "a"
    switches to files and reads it, so only a's part uploads it."""
    model = tmp_path / "mine.safetensors"
    model.write_bytes(b"model")
    config = {"steps": 1, "model_source": "hf", "transformer_file": str(model), "race": True,
              "race_configs": [{"name": "a", "model_source": "files"}, {"name": "b"}]}
    parts = {e["job"]: e for e in world.fleet.plan("q", config, split=2, local="upload")}
    assert [f["path"] for f in parts["q_a"].get("files", [])] == [str(model.resolve())]
    assert not parts["q_b"].get("files")


def test_a_standard_file_read_only_by_a_race_row_is_told_by_that_rows_settings(world, tmp_path):
    """The base reads the model folder (model_source hf), a race row switches to files and so reads the base's
    transformer_file: whether that is the standard download is asked with the row's settings, so it is left to the
    instance ("") instead of a 15-30 GB upload."""
    from rulztrainer.config import COMFY_DEFAULT_QUANT, COMFY_DIFFUSION_FILES, COMFY_QUANT_NAMES

    model = TrainConfig().model_path
    quant = COMFY_DEFAULT_QUANT.get("moss_image", "int8_convrot")
    quant = COMFY_QUANT_NAMES.get("moss_image", {}).get(quant, quant)
    standard = tmp_path / Path(COMFY_DIFFUSION_FILES[model].format(quant=quant)).name
    standard.write_bytes(b"model")
    config = {"steps": 1, "model_path": model, "model_arch": "moss_image", "model_source": "hf",
              "transformer_file": str(standard), "race": True,
              "race_configs": [{"name": "a", "model_source": "files"}, {"name": "b"}]}
    entry = world.fleet.plan("q", config, local="upload")[0]
    assert entry["config"]["transformer_file"] == "" and "files" not in entry


# ---------------------------------------------------------------- round 5: the standard-download check looks nothing up


@pytest.mark.parametrize("model", ["network", "drive"])
@pytest.mark.parametrize("arch", [False, 0, [], {}, None, ""], ids=repr)
def test_the_standard_check_of_a_record_never_reads_its_model_file_whatever_model_arch_holds(world, no_config_lookups,
                                                                                            arch, model):
    """A record may hold model_arch false, 0, [] or {} (JSON): the family is still told by the names, so the planner
    never opens transformer_file to read it (a drive path: only the name rule keeps it from being read; a network
    path is never handed to the planner in any case); the drive sample_lora (asked first: its key sorts before) is
    refused by its text."""
    s = SENTINEL
    model_file = {"network": f"\\\\host\\{s}\\t.safetensors", "drive": f"Z:/{s}/t.safetensors"}[model]
    config = {"steps": 1, "model_source": "files", "model_arch": arch,
              "transformer_file": model_file, "sample_lora": f"Z:/{s}/x.safetensors"}
    with pytest.raises(Refused, match="sample_lora names"):
        world.fleet.plan("q", config, local="refuse")
    assert no_config_lookups == []


def test_the_standard_check_of_the_persons_settings_never_reads_a_network_model_file(world, tmp_path,
                                                                                    no_config_lookups):
    """Settings the person picked (upload): a local reference file is asked about first (whether it is a standard
    download), and the planner it asks never gets the network transformer_file to read; that one is refused by its
    text, never looked up."""
    face = tmp_path / "face.png"
    face.write_bytes(b"png")
    config = {"steps": 1, "model_source": "files", "model_arch": "auto", "face_refs": [str(face)],
              "transformer_file": f"\\\\host\\{SENTINEL}\\t.safetensors"}
    with pytest.raises(Refused, match="network paths are not uploaded"):
        world.fleet.plan("q", config, local="upload")
    assert no_config_lookups == []


QWEN_TE, QWEN_VAE = "qwen3vl_8b_int8_convrot.safetensors", "qwen_image_2.1_vae_bf16.safetensors"  # (standard files)
MOSS_TE, MOSS_VAE = "qwen3.5_9b_int8_convrot.safetensors", "flux2-vae_small.safetensors"  # (the fallback family's)


@pytest.mark.parametrize("lexical", [False, True])
def test_a_network_model_file_still_tells_the_family_by_its_name(tmp_path, no_config_lookups, lexical):
    """The planner never gets a network transformer_file, but its name still tells the family (model_arch auto):
    a local text encoder / VAE named as that family's standard file is judged standard, the fallback family's is not,
    and the share is never looked up (Send and a record from an instance alike)."""
    config = {"steps": 1, "model_source": "files", "model_arch": "auto",
              "transformer_file": f"\\\\nas\\{SENTINEL}\\qwen_image_2.1_bf16.safetensors"}
    te = rulz_plan._standard(config, "text_encoder_file", tmp_path / QWEN_TE, lexical)
    assert te and te["repo"] == "Comfy-Org/Qwen-Image-2.1" and te["file"].endswith(QWEN_TE)
    assert rulz_plan._standard(config, "vae_file", tmp_path / QWEN_VAE, lexical)
    assert rulz_plan._standard(config, "text_encoder_file", tmp_path / MOSS_TE, lexical) is None
    assert rulz_plan._standard(config, "vae_file", tmp_path / MOSS_VAE, lexical) is None
    assert no_config_lookups == []


@pytest.mark.parametrize("lexical", [False, True])
@pytest.mark.parametrize("where,source", [("transformer_file", "files"), ("model_path", "hf")])
def test_a_network_model_file_whose_name_tells_no_family_makes_no_file_standard(tmp_path, no_config_lookups,
                                                                                 lexical, where, source):
    """A network model file or folder whose name tells no family: no file is judged standard on a guessed family
    (the fallback family's standard names included), and the share is never looked up."""
    config = {"steps": 1, "model_source": source, "model_arch": "auto",
              where: f"\\\\nas\\{SENTINEL}\\my_model.safetensors"}
    for key, name in (("text_encoder_file", MOSS_TE), ("vae_file", MOSS_VAE), ("text_encoder_file", QWEN_TE),
                      ("turbo_lora", "8-steps-dmd-lora.safetensors")):
        assert rulz_plan._standard(config, key, tmp_path / name, lexical) is None, key
    assert no_config_lookups == []


def test_a_local_transformer_file_still_names_its_family_beside_network_settings(monkeypatch, tmp_path,
                                                                                no_config_lookups):
    """The person's own Send: a network path in a setting that tells no family (here the output folder) leaves the
    local transformer file's header to name the family, as before; with a network model_path beside it, the header
    first and the names as written only when the header tells none."""
    from rulztrainer import archs

    asked, header = [], ["qwen_image21"]

    def read_header(path):
        asked.append(path)
        return header[0]
    monkeypatch.setattr(archs, "arch_from_transformer_file", read_header)
    local = str(tmp_path / "my_model.safetensors")
    config = {"steps": 1, "model_source": "files", "model_arch": "auto", "transformer_file": local,
              "output_dir": f"\\\\nas\\{SENTINEL}\\out"}
    assert rulz_plan._standard(config, "text_encoder_file", tmp_path / QWEN_TE)
    assert asked and set(asked) == {local}  # (the planner asks the local header, maybe more than once)
    config = dict(config, model_path=f"\\\\nas\\{SENTINEL}\\FLUX.2-klein-base-9B")
    before = len(asked)
    assert rulz_plan._standard(config, "text_encoder_file", tmp_path / QWEN_TE)  # (the header wins)
    assert len(asked) > before
    header[0] = None
    klein_te = tmp_path / "qwen_3_8b_fp8mixed.safetensors"  # (FLUX.2 Klein 9B's standard text encoder)
    assert rulz_plan._standard(config, "text_encoder_file", klein_te)  # (Klein by the share's name, as written)
    assert rulz_plan._standard(config, "text_encoder_file", tmp_path / QWEN_TE) is None
    assert set(asked) == {local} and no_config_lookups == []


QWEN_TURBO = "qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors"  # (turbo_lora auto's file for Qwen-Image)


@pytest.mark.parametrize("lexical", [False, True])
@pytest.mark.parametrize("arch", ["auto", "qwen_image21"])
@pytest.mark.parametrize("where", ["transformer_file", "sample_model_path"])
def test_a_network_model_never_makes_a_file_standard_on_a_guessed_variant(tmp_path, no_config_lookups, lexical,
                                                                          arch, where):
    """turbo_lora auto plans no turbo LoRA for a Turbo model (by its name): with that model on a share the planner
    never sees the name, so a turbo LoRA (or sample_lora / training_adapter) is never judged standard; the share is
    never looked up. The same LoRA beside a local base model stays standard (the control)."""
    turbo = tmp_path / QWEN_TURBO
    config = {"steps": 1, "model_source": "files", "model_arch": arch,
              "transformer_file": "C:/models/qwen_image_2.1_bf16.safetensors",
              where: f"\\\\nas\\{SENTINEL}\\Qwen-Image-2.1-Turbo.safetensors"}
    for key in ("turbo_lora", "turbo_lora_2", "sample_lora", "training_adapter"):
        assert rulz_plan._standard(config, key, turbo, lexical) is None, key
    assert no_config_lookups == []
    local = dict(config, model_arch="qwen_image21", transformer_file="C:/models/qwen_image_2.1_bf16.safetensors")
    local.pop("sample_model_path", None)
    assert rulz_plan._standard(local, "turbo_lora", turbo, lexical)


# ---------------------------------------------------------------- round 5: items of several paths (";")


def test_an_item_of_several_pictures_is_pointed_at_the_folder_sent_piece_by_piece(tmp_path):
    push = tmp_path / "sets" / "anna"
    push.mkdir(parents=True)
    (push / "r1.png").write_bytes(b"1")
    other = tmp_path / "elsewhere" / "r2.png"
    config = {"sample_reference_images": [f"{push / 'r1.png'}; {other}", "", f"{other};{push / 'r1.png'}"],
              "face_refs": [str(push / "r1.png")]}
    for lexical in (False, True):
        out = fleet_module.point_at_pushed(config, [push], lexical=lexical)
        assert out["sample_reference_images"] == [f"datasets/anna/r1.png; {other}", "",
                                                  f"{other};datasets/anna/r1.png"]
        assert out["face_refs"] == ["datasets/anna/r1.png"]
    # (only an item of that setting is several paths: a ";" elsewhere is part of one path, a file named "r1.png;x")
    plain = {"sample_lora": f"{push / 'r1.png'};x"}
    assert fleet_module.point_at_pushed(plain, [push])["sample_lora"] == "datasets/anna/r1.png;x"
    outside = {"sample_lora": f"{other};{push / 'r1.png'}"}
    assert fleet_module.point_at_pushed(outside, [push])["sample_lora"] == outside["sample_lora"]


def test_an_item_of_several_pictures_is_moved_with_its_dataset_piece_by_piece():
    config = {"sample_reference_images": ["datasets/anna/r1.png; datasets/anna/r2.png", "", "x.png;datasets/anna"],
              "race_configs": [{"name": "a", "sample_reference_images": ["datasets/anna/r3.png;datasets/bea/r.png"]}]}
    out = fleet_module.repoint_dataset(config, "anna", "anna_0123456789ab")
    assert out["sample_reference_images"] == [
        "datasets/anna_0123456789ab/r1.png;datasets/anna_0123456789ab/r2.png", "", "x.png;datasets/anna_0123456789ab"]
    assert out["race_configs"][0]["sample_reference_images"] == ["datasets/anna_0123456789ab/r3.png;datasets/bea/r.png"]


def test_a_zip_dataset_named_in_the_second_piece_of_an_item_is_found(world, zips, tmp_path):
    first = tmp_path / "pics" / "a.png"
    for lexical in (False, True):
        config = {"steps": 1, "sample_reference_images": [f"{first};{zips / 'bea' / '1.png'}"]}
        refusals, _ = fleet_module.hf_zip_check(config, [], lexical=lexical)
        assert any("bea is a Hugging Face zip dataset" in r for r in refusals)
        _, names = fleet_module.hf_zip_check({"sample_reference_images": ["x.png; datasets/bea/1.png"]}, [],
                                             lexical=lexical)
        assert names == ["bea"]


# ---------------------------------------------------------------- a taken job name is numbered (4.140.0)

HOLDS = ("output/{job} already exists and holds an earlier run's files: pick a new job name ({free!r} is free), or "
         "--overwrite to move that run's folder aside and start afresh.")  # (rulz_agent.py cmd_start's texts)
IN_USE = "Job name {job!r} is already running or queued ({free!r} is free)."


def name_taker(machine, held, text=HOLDS, hint=None):
    """The instance refuses a start under a name in `held` with `text`, as the trainer's agent does. hint(job): the
    free name it names (default: the trainer's own numbering, skipping `held`)."""
    from rulztrainer import runplan

    orig = machine.answer

    def answer(args, config):
        if args[0] == "start":
            job = args[args.index("--job") + 1]
            if job in held:
                machine.calls.append(tuple(args))
                free = hint(job) if hint else runplan.next_free_name(job, held)
                return 1, b"", ("[refused] " + text.format(job=job, free=free)).encode()
        return orig(args, config)

    machine.answer = answer


def dry_runs(machine):
    return [c[c.index("--job") + 1] for c in machine.calls if c[0] == "start" and "--dry-run" in c]


def test_a_name_whose_folder_is_taken_on_the_one_instance_is_numbered(world):
    """The send's failure of 4.139.0 ("... already exists and holds an earlier run's files"): the entry takes the
    instance's free name, the instance is asked again, and the plan says what happened."""
    name_taker(world.machines["1"], {"q", "q_001"})
    entry = world.fleet.plan("q", {"job_name": "q", "steps": 5}, instance=1)[0]
    [plan] = fleet_module.check_entries(world.fleet, [entry])
    assert entry["job"] == "q_002" and entry["renamed_from"] == "q" and entry["config"]["job_name"] == "q_002"
    assert plan["job"] == "q_002" and plan["renamed_from"] == "q" and plan["arch"] == "krea2"
    assert plan["note"] == "named q_002: q already has an earlier run's files on instance 1"
    assert dry_runs(world.machines["1"]) == ["q", "q_002"]  # (the instance's own free name: one more look)
    world.fleet.enqueue(entries=[entry])
    assert [e["job"] for e in world.fleet.read()["queue"]["waiting"]] == ["q_002"]
    world.tick()
    assert "q_002" in world.machines["1"].jobs and "q" not in world.machines["1"].jobs  # it started under that name


def test_a_name_in_use_on_the_instance_is_numbered(world):
    name_taker(world.machines["1"], {"q"}, IN_USE)
    entry = world.fleet.plan("q", {"steps": 5}, instance=1)[0]
    [plan] = fleet_module.check_entries(world.fleet, [entry])
    assert entry["job"] == "q_001" and "job_name" not in entry["config"]
    assert plan["note"] == "named q_001: a run called q is already running or queued on instance 1"


@pytest.mark.parametrize("text, hint", [
    (HOLDS, lambda job: f"{job}_2"),  # an instance on a release before 4.140.0: its free name is not in the numbering
    ("output/{job} already exists: pick a new job name, or --overwrite to replace that run.", None),  # (no free name)
    ("Job name {job!r} is already running or queued.", None),
])
def test_an_older_instances_free_name_is_not_taken_the_numbering_is(world, text, hint):
    name_taker(world.machines["1"], {"q", "q_001"}, text, hint)
    entry = world.fleet.plan("q", {"steps": 5}, instance=1)[0]
    [plan] = fleet_module.check_entries(world.fleet, [entry])
    assert entry["job"] == plan["job"] == "q_002" and entry["renamed_from"] == "q"
    assert dry_runs(world.machines["1"]) == ["q", "q_001", "q_002"]  # (each name asked: the instance names none)


def test_a_new_name_skips_the_names_the_caller_holds(world):
    """check_entries' taken: the sends under way, whose runs are not in the Fleet queue yet."""
    name_taker(world.machines["1"], {"q"})
    entry = world.fleet.plan("q", {"steps": 5}, instance=1)[0]
    fleet_module.check_entries(world.fleet, [entry], taken={"Q_001", "other"})
    assert entry["job"] == "q_002" and dry_runs(world.machines["1"]) == ["q", "q_002"]
    # (the entry's own name is not refused for being in that set: only a new name is kept off it)
    plain = world.fleet.plan("p", {"steps": 5}, instance=1)[0]
    fleet_module.check_entries(world.fleet, [plain], taken={"p"})
    assert plain["job"] == "p" and "renamed_from" not in plain


def test_a_numbered_name_counts_on(world):
    name_taker(world.machines["1"], {"q_007"})
    entry = world.fleet.plan("q_007", {"steps": 5}, instance=1)[0]
    fleet_module.check_entries(world.fleet, [entry])
    assert entry["job"] == "q_008" and entry["renamed_from"] == "q_007"


def test_a_name_waiting_in_the_fleet_queue_is_numbered_before_the_instance_is_asked(world):
    """enqueue refuses a name twice ("Already queued"): the check gives the later run the next free name first."""
    world.fleet.set_instance(1, enabled=False)
    world.fleet.set_instance(2, enabled=False)
    world.fleet.enqueue("q", {"steps": 5})
    world.fleet.enqueue("Q_001", {"steps": 5})  # (names are told apart as this PC's folders are: Q_001 takes q_001)
    world.fleet.set_instance(1, enabled=True)
    one, two = world.fleet.plan("q", {"steps": 5}, instance=1)[0], world.fleet.plan("q", {"steps": 6}, instance=1)[0]
    plans = fleet_module.check_entries(world.fleet, [one, two])
    assert [one["job"], two["job"]] == ["q_002", "q_003"]  # (the second skips the first's new name too)
    assert plans[0]["note"] == "named q_002: a run called q is already in the Fleet queue"
    assert dry_runs(world.machines["1"]) == ["q_002", "q_003"]
    world.fleet.enqueue(entries=[one, two])
    assert [e["job"] for e in world.fleet.read()["queue"]["waiting"]] == ["q", "Q_001", "q_002", "q_003"]
    # an entry that is in the queue already (checked again by its id) is not taken by itself
    again = dict(world.fleet.read()["queue"]["waiting"][2])
    fleet_module.check_entries(world.fleet, [again])
    assert again["job"] == "q_002"


def test_a_name_no_instance_was_asked_about_is_still_numbered_against_the_queue(world):
    for m in ("1", "2"):
        world.fleet.set_instance(int(m), enabled=False)
    world.fleet.enqueue("q", {"steps": 5})
    entry = world.fleet.plan("q", {"steps": 5})[0]
    [plan] = fleet_module.check_entries(world.fleet, [entry])
    assert entry["job"] == "q_001" and plan["checked"] is False
    assert plan["note"] == ("named q_001: a run called q is already in the Fleet queue. no instance in reach to check "
                            "it on")


@pytest.mark.parametrize("how", ["overwrite", "split", "resume"])
def test_runs_that_keep_their_name_are_refused_as_before(world, how):
    """--overwrite moves the earlier run's folder aside instead; a split race's parts are joined by their names; a
    run that carries on from a training state may be the run of that name."""
    name_taker(world.machines["1"], {"q", "q_a"}, IN_USE)
    if how == "overwrite":
        entry = world.fleet.plan("q", {"steps": 5}, instance=1, overwrite=True)[0]
    elif how == "resume":
        entry = world.fleet.plan("q", {"steps": 5, "resume_state": "output/q/q_state_000100"}, instance=1)[0]
    else:
        entry = dict(world.fleet.plan("q_a", {"steps": 5}, instance=1)[0], group="q")
    name = entry["job"]
    with pytest.raises(Refused, match=f"{name} on instance 1: .*is already running or queued"):
        fleet_module.check_entries(world.fleet, [entry])
    assert entry["job"] == name and "renamed_from" not in entry and dry_runs(world.machines["1"]) == [name]


def test_a_name_several_instances_could_take_is_left_for_the_dispatch(world):
    """Another instance may have the name free (the dispatch goes on to it): as before 4.140.0, no rename."""
    name_taker(world.machines["1"], {"q"})
    entry = world.fleet.plan("q", {"steps": 5})[0]
    [plan] = fleet_module.check_entries(world.fleet, [entry])
    assert entry["job"] == "q" and "renamed_from" not in entry and "renamed_from" not in plan
    assert plan["note"].startswith("[refused] output/q already exists and holds an earlier run's files")


def test_a_run_refused_under_its_new_name_keeps_the_name_it_came_with(world):
    name_taker(world.machines["1"], {"q"})
    orig = world.machines["1"].answer

    def boom(args, config):
        if args[0] == "start" and args[args.index("--job") + 1] == "q_001":
            return 1, b"", b"[refused] A setting is invalid: boom"
        return orig(args, config)

    world.machines["1"].answer = boom
    entry = world.fleet.plan("q", {"job_name": "q", "steps": 5}, instance=1)[0]
    config = entry["config"]
    with pytest.raises(Refused, match="q_001 on instance 1: .*A setting is invalid: boom"):
        fleet_module.check_entries(world.fleet, [entry])
    assert entry["job"] == "q" and "renamed_from" not in entry and entry["config"] is config


def test_the_instance_is_not_asked_about_names_without_end(world, monkeypatch):
    monkeypatch.setattr(fleet_module, "NAME_TRIES", 3)
    world.machines["1"].refuse = "output/x already exists: pick a new job name, or --overwrite to replace that run."
    entry = world.fleet.plan("q", {"steps": 5}, instance=1)[0]
    with pytest.raises(Refused, match="q_003 on instance 1: .*already exists"):
        fleet_module.check_entries(world.fleet, [entry])
    assert entry["job"] == "q" and dry_runs(world.machines["1"]) == ["q", "q_001", "q_002", "q_003"]


def test_the_free_name_an_instance_names_is_read_only_from_its_own_sentence():
    assert fleet_module.free_name_hint("pick a new job name ('run_001' is free), or --overwrite") == "run_001"
    assert fleet_module.free_name_hint('Job name "a" is already running or queued ("a_001" is free).') == "a_001"
    assert fleet_module.free_name_hint("output/run already exists: pick a new job name") is None
    assert fleet_module.free_name_hint("") is None
    assert fleet_module.name_taken_refusal("output/q already exists and holds an earlier run's files: ...")
    assert fleet_module.name_taken_refusal("output/q already exists: pick a new job name, or --overwrite ...")
    assert fleet_module.name_taken_refusal("Job name 'q' is already running or queued.")
    assert not fleet_module.name_taken_refusal("Dataset folder not found: datasets/a")
    assert not fleet_module.name_taken_refusal("A setting is invalid: the cache already exists")


# ---------------------------------------------------------------- 4.149.0: each interval's own unit on an instance

def test_a_unit_an_older_trainer_would_drop_is_sent_as_a_setting_of_its_own():
    """A Trainer before 4.149.0 drops the unknown names of a sent config and would count the interval in its old unit
    without a word: a unit other than that goes as --set too, which such a Trainer refuses."""
    assert fleet_module.unit_overrides({"probe_every_unit": "steps", "region_sweep_every_unit": "epochs"}) == []
    assert fleet_module.unit_overrides({"probe_every_unit": "epochs", "region_sweep_every_unit": "steps",
                                        "save_every": 2}) == ["--set", "probe_every_unit=epochs",
                                                              "--set", "region_sweep_every_unit=steps"]
    assert fleet_module.unit_overrides(None) == []
    entry = {"job": "j", "config": {"save_every_unit": "epochs"}}
    assert fleet_module.Fleet.start_args(None, entry)[-3:] == ["--set", "save_every_unit=epochs", "--resume-queue"]


def test_an_older_trainer_refusing_a_unit_is_told_to_update(world):
    entry = world.fleet.plan("q", {"steps": 5, "probe_every": 2, "probe_every_unit": "epochs"})[0]
    for m in ("1", "2"):
        world.machines[m].refuse = ("A setting is invalid: TrainConfig.__init__() got an unexpected keyword argument "
                                    "'probe_every_unit'")
    with pytest.raises(Refused, match=r"too old to read \(before 4\.149\.0\): update it first"):
        fleet_module.check_entries(world.fleet, [entry])


# ---------------------------------------------------------------- ignored areas and a Trainer that does not know them

def painted(folder):
    """A dataset folder with one photo that has ignored areas (ignoremask.py)."""
    (folder / "ignore_masks").mkdir(parents=True)
    (folder / "a.png").write_bytes(b"x")
    (folder / "ignore_masks" / "a.png.mask").write_bytes(b"mask")
    return folder


def knows_masks(world, **by_id):
    """Whether each machine's Trainer knows ignored areas, and its start's refusal when it does not."""
    for m, knows in by_id.items():
        machine = world.machines[m.lstrip("m")]
        snap = machine.snapshot
        machine.snapshot = lambda snap=snap, knows=knows: dict(snap(), ignore_masks=knows)
        if not knows:
            machine.refuse = "set has pictures with ignored areas, and the Trainer is too old to know them"


def test_a_queued_run_with_ignored_areas_does_not_start_on_an_older_trainer(world, tmp_path):
    """Refused before anything goes up; the next instance, whose Trainer knows them, takes the run."""
    knows_masks(world, m1=False, m2=True)
    world.fleet.enqueue("q1", {"steps": 1}, push=[painted(tmp_path / "newset")])
    world.tick()
    assert world.starts(1) == [] and world.sent == []
    [entry] = world.fleet.read()["queue"]["waiting"]
    assert entry["refused_by"] == ["1"] and "newset has pictures with ignored areas" in entry["refusal"]
    assert "too old" in entry["refusal"] and "Update it first" in entry["refusal"]
    world.tick()
    assert world.starts(2) == ["q1"] and world.sent == [(2, ["newset"], "datasets")]
    start = next(c for c in world.machines["2"].calls if c[0] == "start")
    assert "--ignored-areas" in start


def test_a_run_without_ignored_areas_still_starts_on_an_older_trainer(world, tmp_path):
    knows_masks(world, m1=False)
    world.machines["1"].refuse = ""
    world.fleet.set_instance(2, enabled=False)
    (tmp_path / "newset").mkdir()
    reg = painted(tmp_path / "reg")  # (no version uses the masks of regularisation pictures)
    world.fleet.enqueue("q1", {"steps": 1, "reg_dir": str(reg)}, push=[tmp_path / "newset"], local="upload")
    world.tick()
    assert world.starts(1) == ["q1"]
    assert not any("--ignored-areas" in c for c in world.machines["1"].calls)


def test_the_check_refuses_ignored_areas_unless_another_instance_may_know_them(world, tmp_path):
    knows_masks(world, m1=False, m2=True)
    world.tick()
    folder = painted(tmp_path / "newset")
    [entry] = world.fleet.plan("q", {"steps": 5}, push=[folder])
    [plan] = fleet_module.check_entries(world.fleet, [entry])
    assert "too old to know them" in plan["note"]  # (instance 2 takes it)
    [here] = world.fleet.plan("q", {"steps": 5}, push=[folder], instance=1)
    with pytest.raises(Refused, match="too old to know them"):
        fleet_module.check_entries(world.fleet, [here])
    knows_masks(world, m2=False)
    world.tick()
    with pytest.raises(Refused, match="too old to know them"):
        fleet_module.check_entries(world.fleet, [entry])


@pytest.mark.parametrize("knows", [False, True])
def test_the_agent_refuses_a_painted_dataset_on_an_install_older_than_ignored_areas(install, capsys, knows):
    """Whichever way the run gets there: a dataset already on the instance, or one the sender says is on its way."""
    make_job("base")
    if knows:
        (install / "rulztrainer").mkdir()
        (install / "rulztrainer" / "ignoremask.py").write_text("", encoding="utf-8")
    args = ("start", "--job", "new", "--from", "base", "--dry-run")
    assert agent.main(list(args)) == 0
    capsys.readouterr()

    def refused(*more):
        code = agent.main([*args, *more])
        said = capsys.readouterr().err
        assert (code == 0) == ("too old to know them" not in said), said
        return code != 0

    assert refused("--ignored-areas") is not knows
    painted(install / "datasets" / "set" / "x")  # (a mask folder of a sub-folder is not the dataset's own)
    assert not refused()
    painted(install / "more")
    (install / "more" / "ignore_masks").rename(install / "datasets" / "set" / "ignore_masks")
    assert refused() is not knows


def test_this_versions_agent_takes_a_unit_given_as_a_setting(install, capsys):
    make_job("base")
    code, plan = agent_json(capsys, "start", "--job", "units", "--from", "base", "--set", "probe_every_unit=epochs",
                            "--set", "region_sweep_every_unit=steps", "--dry-run")
    assert code == 0, plan
    assert plan["changed"]["probe_every_unit"] == ["steps", "epochs"]
    assert plan["changed"]["region_sweep_every_unit"] == ["epochs", "steps"]
