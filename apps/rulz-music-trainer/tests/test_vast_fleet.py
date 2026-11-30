"""scripts/vast/rulz_fleet.py: several instances as one fleet. Finding them, recording their runs, the queue that
hands the next run to the first idle instance, the per-kind download rules, the watches and the wait that reports
them. No ssh and no GPU: the instances are fakes that answer the agent's commands.

Ported from RulZ AI Trainer 4.12.2 tests/test_vast_fleet.py. MT: the agent's own tests are in test_vast_agent.py;
no race split (races refused), no likeness metrics; MT's download kinds; only a sent run downloads by itself, into
its own run folder (remote.json); paths from the instance are checked; MT recognition only."""
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

# MT: never the user's real ~/.rulz_music_vast (the state folder is read when the modules are imported)
os.environ.setdefault("RULZMUSIC_VAST_HOME", tempfile.mkdtemp(prefix="rulz_music_vast_tests_"))

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_fleet as fleet_module  # noqa: E402
import rulz_remote as remote  # noqa: E402
from rulz_fleet import Fleet, Refused  # noqa: E402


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
        self.started: list[str] = []  # MT: the jobs a start (not a dry run) began, in order
        self.job_of = lambda entry: None  # MT: the job of a queue entry id (the World sets it)
        self.listing = None  # MT: files' answer instead of the made-up one

    def run(self, name, **status):
        self.n += 1
        self.jobs[name] = {"job": name, "run_id": f"{name}-{self.n}", "step": 0, "total": 100, "elapsed": 10.0,
                           "avg_loss": 0.3, **status}
        self.jobs[name] = {k: v for k, v in self.jobs[name].items() if v is not None}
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
        if command == "start":  # MT: start --entry ID [--dry-run]; the job is the config's output_dir
            entry = args[args.index("--entry") + 1]
            cfg = yaml.safe_load(config)  # the instance reads it as YAML
            name = str(cfg.get("output_dir") or "").rsplit("/", 1)[-1] or self.job_of(entry)
            if self.refuse:
                return 1, b"", f"[refused] {self.refuse}".encode()
            if "--dry-run" in args:
                return 0, {"job": name, "dry_run": True, "steps": 100, "family": "acestep15"}, b""
            self.configs[name] = cfg
            self.started.append(name)
            self.run(name, entry=entry)
            return 0, {"job": name, "state": "running", "entry": entry}, b""
        if command == "record":
            job = self.jobs[args[1]]
            return 0, {"job": args[1], "run_id": job["run_id"], "config": {"family": "acestep15", "steps": job["total"]},
                       "status": {"step": job["step"], "peak_vram_gb": 20.5}, "losses": [[1, 0.5]]}, b""
        if command == "files":
            if self.listing is not None:
                return 0, self.listing, b""
            kinds = [args[i + 1] for i, a in enumerate(args) if a == "--what"]
            return 0, {"base": "/out", "files": [{"path": f"{args[1]}/{kind}.bin", "size": 5} for kind in kinds]}, b""
        if command == "stop":
            return 0, {"job": self.running, "state": "stopping"}, b""
        if command == "config":
            return 0, {"steps": 50, "family": "stableaudio3"}, b""
        raise AssertionError(f"unexpected {args}")


class FakeRemote:
    def __init__(self, machine):
        self.machine = machine
        self.conn = {"id": machine.id, "host": "h", "port": 1}

    def run(self, shell, data=None, in_folder=True, retry=True, timeout=None):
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
             "extra_env": [["RULZMUSIC_REPO", "x"]], "image_uuid": "vastai/pytorch"} for m in machines]  # MT


class World:
    """A fleet over fake machines, with the files it fetched and sent written down."""

    def __init__(self, tmp_path, *ids):
        self.machines = {str(i): Machine(i) for i in ids}
        self.listed = lambda: listing(self.machines.values())
        self.fetched: list[tuple] = []
        self.sent: list[tuple] = []
        self.clock = Clock()
        self.out = tmp_path / "output"  # MT: the WebUI's output folder
        self.fleet = self.new_fleet(tmp_path)
        for m in self.machines.values():
            m.job_of = self.job_of
        self.fleet.discover()

    def job_of(self, entry):  # MT
        q = self.fleet.read()["queue"]
        return next((e["job"] for e in q["active"] + q["waiting"] if e["id"] == entry), None)

    def send_entry(self, job, instance=1, **options):
        """MT: queue a run as a send does: pinned, with its send id and its local run folder (remote.json in it)."""
        folder = self.out / job
        folder.mkdir(parents=True)
        sid = f"s-{job}"
        (folder / "remote.json").write_text(json.dumps({"instance": instance, "job": job, "entry": sid, "send": sid,
                                                        "label": ""}), encoding="utf-8")
        return self.fleet.enqueue(job, {"steps": 100}, instance=instance, entry_id=sid, send=sid,
                                  folder=str(folder), **options)[0]

    def new_fleet(self, tmp_path):
        def fetch(target, base, files, dest):
            self.fetched.append((target.machine.id, sorted(files)))
            for name in files:
                (dest / name).parent.mkdir(parents=True, exist_ok=True)
                (dest / name).write_bytes(b"12345")

        return Fleet(home=tmp_path / "fleet", connect=lambda inst: FakeRemote(self.machines[str(inst["id"])]),
                     list_instances=lambda: self.listed(), fetch=fetch,
                     send=lambda target, items, where, hidden=True, **kw: self.sent.append(
                         (target.machine.id, [name for _, name in items], where)), now=self.clock)

    def tick(self, seconds=30.0):
        self.clock.t += seconds
        snaps = self.fleet.tick()
        self.fleet.drain()
        return snaps

    def kinds(self, *wanted):
        return [e for e in self.fleet.events() if not wanted or e["kind"] in wanted]

    def starts(self, iid):
        return list(self.machines[str(iid)].started)  # MT: the agent's start carries the entry id, not the job


@pytest.fixture
def world(tmp_path):
    return World(tmp_path, 1, 2)


# ---------------------------------------------------------------- instances


def test_running_music_trainer_instances_join_and_a_destroyed_one_is_marked_gone(world):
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
    assert rec["config"] == {"family": "acestep15", "steps": 100}  # fetched once the run was seen
    assert rec["cost"] == pytest.approx(10 / 3600 * 0.9, abs=1e-3)
    machine.finish()
    world.tick()
    rec = world.fleet.runs()[0]
    assert rec["state"] == "done" and rec["step"] == 100 and rec["ended"] and rec["peak_vram_gb"] == 20.5  # MT
    assert [e["kind"] for e in world.kinds("run_started", "run_done")] == ["run_started", "run_done"]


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
    # MT: a run no send of this PC started is downloaded only on request
    assert not world.fetched and not rec.get("downloaded") and not rec.get("final_pull")


def test_an_imported_run_with_every_download_rule_off_is_not_pulled(world):
    world.fleet.set_download({k: "off" for k in fleet_module.DOWNLOAD_KINDS})
    machine = world.machines["1"]
    machine.run("old")
    machine.finish()
    world.tick()
    world.tick()
    rec = world.fleet.find_run("old")
    assert rec["imported"] and not world.fetched and not rec.get("downloaded") and not rec.get("final_pull")  # MT


def test_pull_now_fetches_the_asked_kinds(world):
    world.machines["1"].run("a")
    world.tick()
    result = world.fleet.pull_now(world.fleet.find_run("a")["key"], ["exports", "checkpoints"])  # MT: MT's kinds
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
    world.fleet.pull_now(key, ["exports", "checkpoints"])  # MT: MT's kinds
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
    world.fleet.pull_now(key, ["exports"])  # MT
    world.fleet.pull_now(key, ["exports"])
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
    (folder / "samples").mkdir(parents=True)
    (folder / "log.txt").write_bytes(b"x" * 1000)
    (folder / "samples" / "p.flac").write_bytes(b"y" * 500)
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


def test_an_instance_with_its_own_queue_waiting_or_busy_is_not_idle(world):
    snap = dict(world.machines["1"].snapshot(), ok=True, polled=world.clock())
    inst = world.fleet.read()["instances"]["1"]
    assert world.fleet.idle(inst, snap)
    assert world.fleet.idle(inst, dict(snap, webui_running=False))  # MT: the agent starts runs itself
    assert not world.fleet.idle(inst, dict(snap, busy={"busy": True, "what": ["prep"]}))  # MT: the agent's busy
    assert not world.fleet.idle(inst, dict(snap, busy=True))
    assert not world.fleet.idle(inst, dict(snap, queue={"waiting": [{"id": "x", "job": "theirs"}]}))
    assert not world.fleet.idle(inst, dict(snap, ok=False))
    assert not world.fleet.idle(dict(inst, settled=snap["polled"] + 1), snap)  # a look from before our last start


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
    world.send_entry("q1", download={"exports": "end"}, label="mine")  # MT: a sent run (it downloads by itself)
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
    assert rec.get("download") == {"exports": "end"} and rec.get("label") == "mine"
    assert rec.get("folder") == str(world.out / "q1")  # MT: the folder came with it too
    one.finish()
    world.tick()
    assert world.fetched == [(1, ["q1/exports.bin"])] and world.starts(1) == ["q1"]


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


def test_a_race_is_not_split_over_instances_in_this_version(world):  # MT: races on vast.ai come in 0.9.0
    for parts in (2, 9, 1):
        with pytest.raises(Refused, match="0.9.0"):
            world.fleet.plan("r", RACE, split=parts)
    assert world.fleet.read()["queue"]["waiting"] == []


# ---------------------------------------------------------------- downloads


def test_each_kind_follows_its_own_rule(world):
    world.fleet.set_instance(2, enabled=False)
    world.fleet.set_download({"logs": "during", "samples": "during", "exports": "end", "checkpoints": "off"},
                             every=300)  # MT: MT's kinds
    machine = world.machines["1"]
    world.send_entry("a")  # MT: a sent run (one no send started downloads only on request)
    world.tick()
    world.tick()
    assert world.fetched == [(1, ["a/logs.bin", "a/samples.bin"])]  # the first look at a running run
    world.tick(60)
    assert len(world.fetched) == 1  # not due yet
    world.fetched.clear()
    machine.finish()
    world.tick()
    assert world.fetched == [(1, ["a/exports.bin"])]  # the rest came before, at their size
    rec = world.fleet.find_run("a")
    assert rec["downloaded"] == ["exports", "logs", "samples"] and not rec["final_pull"]
    assert Path(rec["folder"]) == world.out / "a" and (world.out / "a" / "exports.bin").is_file()  # MT: the run folder
    world.fetched.clear()
    world.tick(1000)
    assert world.fetched == []  # an ended run is done with


def test_a_run_can_have_its_own_rule_and_a_bad_rule_is_refused(world):
    world.fleet.set_instance(2, enabled=False)
    world.fleet.set_download({k: "off" for k in fleet_module.DOWNLOAD_KINDS})
    world.send_entry("q1", download={"exports": "end"})  # MT: a sent run, MT's kinds
    world.tick()
    world.tick()
    assert world.fetched == []
    world.machines["1"].finish()
    world.tick()
    assert world.fetched == [(1, ["q1/exports.bin"])]
    with pytest.raises(Refused, match="Not a download rule: exports=sometimes"):
        world.fleet.set_download({"exports": "sometimes"})
    with pytest.raises(Refused, match="Not a download rule"):
        world.fleet.plan("q2", {"steps": 1}, download={"loras": "end"})  # MT: RT's kinds are not MT's
    assert world.fleet.set_download({"checkpoints": "end"}, run="q1")["download"] == {"exports": "end",
                                                                                     "checkpoints": "end"}


def test_a_download_that_keeps_failing_gives_up_and_says_so(world):
    world.fleet.set_instance(2, enabled=False)

    def broken(*a):
        raise OSError("disk full here")

    world.fleet.fetch = broken
    world.send_entry("a")  # MT: a sent run
    world.tick()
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


def test_watches_read_the_run_and_the_machine_and_keep_to_their_job_and_instance(world):
    world.fleet.add_watch("peak_vram_gb", "above", 30.0, job="keep*")  # MT: MT's numbers, no likeness probes
    world.fleet.add_watch("disk_free_gb", "below", 10.0)
    world.fleet.add_watch("gpu_temp", "above", 85, instance=2)
    for iid, name in (("1", "keep_a"), ("2", "other")):
        world.machines[iid].run(name, peak_vram_gb=31.5)
    world.machines["1"].temp = 90
    world.machines["1"].disk = 4.0
    world.tick()
    assert [(e["metric"], e["instance"], e.get("job")) for e in world.kinds("watch")] == [
        ("peak_vram_gb", 1, "keep_a"), ("disk_free_gb", 1, None)]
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


def test_metrics_of_a_look():  # MT: MT's numbers (status_brief), no probes, progress or cost
    snap = {"disk_free_gb": 50.5, "gpus": [{"temperature": 70, "utilization": 99, "memory_used_mb": 100},
                                           {"temperature": 75, "utilization": 3, "memory_used_mb": 200}],
            "job_running": True,
            "job": {"step": 50, "steps": 200, "loss": 0.3, "avg_loss": 0.25, "elapsed": 1800.0, "done": False,
                    "eta_seconds": 600, "peak_vram_gb": 21.5, "last_probe": {"face_ema": 61.0}}}
    m = fleet_module.metrics_of(snap, 2.0)
    assert m == {"disk_free_gb": 50.5, "gpu_temp": 75, "gpu_util": 3, "gpu_mem_mb": 200, "step": 50.0, "steps": 200.0,
                 "loss": 0.3, "avg_loss": 0.25, "eta_seconds": 600.0, "peak_vram_gb": 21.5}
    assert set(m) <= set(fleet_module.METRICS)
    assert fleet_module.RUN_METRICS == ("loss", "avg_loss", "step", "steps", "eta_seconds", "peak_vram_gb")
    assert fleet_module.metrics_of(dict(snap, job={"step": 1, "total": 9}))["steps"] == 9.0  # RT's total as steps
    idle = fleet_module.metrics_of(dict(snap, job_running=False))
    assert "avg_loss" not in idle and idle["gpu_temp"] == 75  # a finished run's numbers are not watched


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
    path.write_text("steps: 100\nfamily: acestep15\n", encoding="utf-8")
    code, data, _ = call("queue", "add", "--job", "t1", "--config", str(path), "--set", "steps=300",
                         "--download", "exports=end")
    assert code == 0 and data["queued"][0]["job"] == "t1" and data["checks"][0]["checked"] == 1
    assert data["checks"][0]["ok"] and data["checks"][0]["arch"] == "acestep15"  # MT: the family stands for the arch
    entry = world.fleet.read()["queue"]["waiting"][0]
    assert entry["config"] == {"steps": 100, "family": "acestep15"} and entry["set"] == ["steps=300"]
    assert entry["download"] == {"exports": "end"}
    world.machines["1"].refuse = world.machines["2"].refuse = "A setting is invalid: steps must be positive"
    code, _, err = call("queue", "add", "--job", "t2", "--config", str(path))
    assert code == 1 and "steps must be positive" in err
    assert [e["job"] for e in world.fleet.read()["queue"]["waiting"]] == ["t1"]
    assert call("queue", "add", "--job", "t3")[0] == 1  # nothing to start from


def test_cli_split_is_refused(cli, tmp_path):  # MT: no race split in this version
    world, call = cli
    path = tmp_path / "race.json"
    path.write_text(json.dumps(RACE), encoding="utf-8")
    code, _, err = call("queue", "add", "--job", "r", "--config", str(path), "--split", "--no-check")
    assert code == 1 and "0.9.0" in err


def test_cli_from_takes_an_earlier_runs_settings(cli):
    world, call = cli
    world.machines["1"].run("base")
    world.tick()
    code, data, _ = call("queue", "add", "--job", "again", "--from", "base", "--no-check")
    assert code == 0 and world.fleet.read()["queue"]["waiting"][0]["config"] == {"family": "acestep15", "steps": 100}
    code, data, _ = call("queue", "add", "--job", "again2", "--from", "base@2", "--no-check")
    assert world.fleet.read()["queue"]["waiting"][1]["config"] == {"steps": 50, "family": "stableaudio3"}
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
    assert call("download", "checkpoints=end", "--every", "120")[1] == {
        "download": dict(fleet_module.DEFAULT_SETTINGS["download"], checkpoints="end"), "every": 120}  # MT
    assert call("download", "checkpoints")[0] == 1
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


# MT: the agent's own tests (RT's snapshot, record, race rows) are part C's tests/test_vast_agent.py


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
    entry = world.fleet.plan("q", config, push=[local])[0]
    assert entry["config"] == dict(config, dataset_dir="datasets/anna", face_refs="datasets/anna/refs",
                                   datasets=[{"path": "datasets/anna"}])
    assert world.fleet.plan("q", config)[0]["config"] == config


def test_a_regularisation_folder_of_this_computer_is_sent_with_the_run(world, tmp_path):
    """reg_dir by its full path here cannot be read on an instance: it goes to datasets/<name> with the run's own
    folders, and the config reads it there. A relative one (a folder the instance has) is left alone."""
    local, reg = tmp_path / "sets" / "anna", tmp_path / "reg" / "people"
    local.mkdir(parents=True)
    reg.mkdir(parents=True)
    config = {"dataset_dir": str(local), "reg_dir": str(reg), "steps": 5}
    entry = world.fleet.plan("q", config, push=[local])[0]
    assert entry["push"] == [str(local), str(reg.resolve())]
    assert entry["config"] == dict(config, dataset_dir="datasets/anna", reg_dir="datasets/people")
    alone = world.fleet.plan("q", dict(config, dataset_dir="datasets/anna"))[0]  # the dataset is there already
    assert alone["push"] == [str(reg.resolve())] and alone["config"]["reg_dir"] == "datasets/people"
    there = dict(config, reg_dir="datasets/people")
    assert world.fleet.plan("q", there)[0]["push"] == [] and world.fleet.plan("q", there)[0]["config"] == there
    inside = world.fleet.plan("q", dict(config, reg_dir=str(reg)), push=[local, tmp_path / "reg"])[0]
    assert len(inside["push"]) == 2 and inside["config"]["reg_dir"] == "datasets/reg/people"
    twin = tmp_path / "other" / "anna"
    twin.mkdir(parents=True)
    with pytest.raises(Refused, match="same name"):
        world.fleet.plan("q", dict(config, reg_dir=str(twin)), push=[local])


def test_a_run_that_started_and_ended_between_two_looks_is_still_closed(world):
    world.fleet.set_instance(2, enabled=False)
    world.tick()  # the instance has been looked at: what appears from now on ran in the fleet's time
    world.machines["1"].run("quick")
    world.machines["1"].finish()
    world.tick()
    assert [e["kind"] for e in world.kinds("run_started", "run_done")] == ["run_started", "run_done"]
    rec = world.fleet.find_run("quick")
    # MT: no send of this PC started it: closed, but downloaded only on request
    assert not rec["imported"] and not rec.get("downloaded") and rec["state"] == "done" and not world.fetched


def test_a_sent_config_keeps_its_small_numbers():
    """The fleet sent a config as JSON, and the instance's YAML loader read JSON's `1e-08` back as text: every
    dispatch was refused with "'>' not supported between instances of 'str' and 'float'".
    MT: checked on an MT run config's numbers (the YAML part; RT's TrainConfig checks are RT's)."""
    cfg = {"family": "acestep15", "dataset": "datasets/a", "output_dir": "output/j",
           "train": {"lr": 5e-05, "weight_decay": 1e-08, "steps": 2000}}
    sent = fleet_module.config_bytes(cfg)
    back = yaml.safe_load(sent.decode("utf-8"))
    assert back == cfg  # every number a number again
    assert isinstance(back["train"]["weight_decay"], float) and back["train"]["lr"] == 5e-05
    assert isinstance(yaml.safe_load(json.dumps(cfg))["train"]["weight_decay"], str)  # the trap JSON was


def test_a_broken_stream_is_a_failed_download_not_a_crash(world):
    import tarfile

    world.machines["1"].run("a")
    world.tick()
    key = world.fleet.find_run("a")["key"]

    def fetch(target, base, files, dest):
        raise tarfile.ReadError("unexpected end of data")

    world.fleet.fetch = fetch
    result = world.fleet.pull_now(key, ["exports"])  # MT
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
    with pytest.raises(Refused, match="0.9.0"):  # MT: a split is refused before its entry id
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
    raw = [{"id": 3, "actual_status": "running", "label": "rulz-music-abc", "gpu_name": "x",
            "extra_env": [["RULZMUSIC_REPO", "x"]]}]  # MT: MT's label and env
    fleet = Fleet(home=tmp_path / "fleet", list_instances=lambda: raw)
    fleet.discover()
    assert "3" in fleet.read()["instances"]  # nothing holds it back: it is taken in
    fleet2 = Fleet(home=tmp_path / "fleet2", list_instances=lambda: raw)
    sends = tmp_path / "sends.json"
    sends.write_text(json.dumps({"sends": [{"id": "s1", "label": "rulz-music-abc", "joined": None}]}))
    fleet2.discover()
    assert fleet2.read()["instances"] == {}
    sends.write_text(json.dumps({"sends": [{"id": "s1", "label": "rulz-music-abc", "joined": 5.0}]}))
    fleet2.discover()
    assert "3" in fleet2.read()["instances"]  # the send reached it: no longer held back


def test_discovery_leaves_out_an_open_rent_and_a_rental_the_send_does_not_name_yet(tmp_path):
    raw = [{"id": 3, "actual_status": "running", "label": "rulz-music-abc", "extra_env": [["RULZMUSIC_REPO", "x"]]}]
    fleet = Fleet(home=tmp_path / "fleet", list_instances=lambda: raw)
    (tmp_path / "rentals.json").write_text(json.dumps({"rentals": [], "intents": [
        {"label": "rulz-music-abc", "send": "s1", "state": "checking"}]}))
    fleet.discover()
    assert fleet.read()["instances"] == {}
    # adopted: a rental of a send that is on record and has not joined
    (tmp_path / "rentals.json").write_text(json.dumps({"rentals": [
        {"id": 3, "label": "rulz-music-abc", "send": "s1"}], "intents": []}))
    (tmp_path / "sends.json").write_text(json.dumps({"sends": [{"id": "s1", "label": "", "joined": None}]}))
    fleet.discover()
    assert fleet.read()["instances"] == {}
    (tmp_path / "sends.json").write_text(json.dumps({"sends": []}))  # the send is gone: nothing holds it back
    fleet.discover()
    assert "3" in fleet.read()["instances"]


def test_discovery_ignores_rulz_trainer_instances_and_unrecognised_ones(tmp_path):  # MT
    rt = {"id": 3, "actual_status": "running", "label": "rulz-trainer-abc",
          "extra_env": [["RULZ_REPO", "x"], ["PROVISIONING_SCRIPT", "https://x/rulz/provision.sh"]],
          "image_uuid": "me/rulztrainer:latest"}
    by_label = {"id": 4, "actual_status": "running", "label": "rulz-music-ab12cd34", "extra_env": []}
    by_env = {"id": 5, "actual_status": "running", "label": "x", "extra_env": [["RULZMUSIC_BRANCH", "b"]]}
    plain_one = {"id": 6, "actual_status": "running", "label": "other", "extra_env": []}
    mixed = Fleet(home=tmp_path / "a", list_instances=lambda: [rt, by_label, by_env, plain_one])
    mixed.discover()
    assert sorted(mixed.read()["instances"]) == ["4", "5"]
    lone = Fleet(home=tmp_path / "b", list_instances=lambda: [rt, plain_one])
    lone.discover()  # MT: no "every running instance" fallback
    assert lone.read()["instances"] == {}
    lone.add_instance(6)  # an instance the send installed joins only explicitly
    assert sorted(lone.read()["instances"]) == ["6"]


def test_discovery_asks_an_overriding_predicate_too(tmp_path):
    raw = [{"id": 3, "actual_status": "running", "label": "a", "extra_env": [["RULZMUSIC_REPO", "x"]]},
           {"id": 4, "actual_status": "running", "label": "b", "extra_env": [["RULZMUSIC_REPO", "x"]]}]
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


# ---------------------------------------------------------------- MT: run folders, path checks, entry ids


def test_a_sent_runs_downloads_land_in_its_run_folder(world):  # MT
    world.fleet.set_instance(2, enabled=False)
    world.send_entry("song1")
    world.tick()
    world.tick()
    rec = world.fleet.find_run("song1")
    assert rec["send"] == "s-song1" and rec["entry"] == "s-song1" and rec["folder"] == str(world.out / "song1")
    assert (world.out / "song1" / "logs.bin").is_file() and not (world.fleet.pulls / "1").exists()
    assert world.fleet.pull_folder(rec) == world.out / "song1"


def test_a_sent_run_whose_folder_is_not_its_own_downloads_nothing(world):  # MT: never anywhere else
    world.fleet.set_instance(2, enabled=False)
    world.send_entry("song1")
    world.tick()
    (world.out / "song1" / "remote.json").write_text(json.dumps({"send": "someone-else", "job": "song1"}))
    world.tick()
    rec = world.fleet.find_run("song1")
    assert not world.fetched and "is not this send" in rec["pull_error"]
    with pytest.raises(Refused):
        world.fleet.pull_folder(rec)
    import shutil

    shutil.rmtree(world.out / "song1")
    result = world.fleet.pull_now(rec["key"], ["logs"])
    assert result.get("error") and not world.fetched and not (world.out / "song1").exists()


@pytest.mark.parametrize("bad", ["/etc/passwd", "C:\\Windows\\x.dll", "\\\\evil\\share\\x", "//evil/share/x",
                                 "song1/../other/status.json", "other/status.json"])
def test_a_listing_path_that_could_leave_the_run_folder_is_refused_before_any_file_access(world, monkeypatch, bad):
    world.fleet.set_instance(2, enabled=False)
    world.send_entry("song1")
    world.tick()
    world.machines["1"].listing = {"base": "/out", "files": [{"path": "song1/a.log", "size": 1},
                                                            {"path": bad, "size": 1}]}
    monkeypatch.setattr(remote, "pull_plan", lambda *a, **k: pytest.fail("a path was looked at"))
    world.fleet.fetch = lambda *a, **k: pytest.fail("fetched")
    world.tick()
    rec = world.fleet.find_run("song1")
    assert "outside the run folder" in (rec.get("pull_error") or "")
    result = world.fleet.pull_now(rec["key"], ["logs"])
    assert "outside the run folder" in result["error"]


def test_a_run_no_send_started_downloads_on_request_into_the_output_folders_vast_folder(world):  # MT
    world.fleet.set_output_root(world.out)
    world.machines["2"].run("theirs")
    world.tick()
    world.machines["2"].finish()
    world.tick()
    assert not world.fetched  # never by itself
    rec = world.fleet.find_run("theirs")
    result = world.fleet.pull_now(rec["key"], ["logs"])
    assert result["folder"] == str(world.out / "_vast" / "2" / "theirs")
    assert (world.out / "_vast" / "2" / "theirs" / "logs.bin").is_file() and not (world.out / "theirs").exists()


def test_a_lost_start_reply_is_found_again_by_its_entry_id_and_never_started_again(world):  # MT: amendment 1
    """The run started and even ended before the next look; the instance has no queue to tell, so only the entry id in
    its job list says the run got there."""
    world.fleet.set_instance(2, enabled=False)
    one = world.machines["1"]
    answer = one.answer

    def lands_ends_and_drops(args, config):
        if args[0] == "start" and "--dry-run" not in args:
            answer(args, config)
            one.finish()  # done before anybody looked again
            one.down = True  # the reply and the next look are lost
            return 255, b"", b""
        return answer(args, config)

    one.answer = lands_ends_and_drops
    entry = world.send_entry("song1")
    world.tick()
    assert world.fleet.read()["queue"]["waiting"][0]["uncertain"] == "1"
    one.down, one.answer = False, answer
    world.tick()
    world.tick()
    q = world.fleet.read()["queue"]
    assert q["waiting"] == [] and q["active"] == [] and one.started == ["song1"]
    assert [e["job"] for e in world.kinds("dispatched")] == ["song1"] and world.kinds("dispatched")[0]["state"] == "done"
    rec = world.fleet.find_run("song1")
    assert rec["entry"] == entry["id"] and rec["send"] == entry["send"]


def test_found_there_reads_the_entry_id_in_the_job_list():  # MT
    snap = {"queue": {"waiting": [], "recent": []}, "job_running": False,
            "jobs": [{"job": "a", "state": "done", "entry": "e1"}, {"job": "b", "state": "running", "entry": "e2"}]}
    assert Fleet.found_there(snap, "a", entry="e1") == "done"
    assert Fleet.found_there(snap, "b", entry="e2") == "running"
    assert Fleet.found_there(snap, "a", entry="other") == "" and Fleet.found_there(snap, "a") == ""


def test_start_args_carry_the_entry_id_only(world):  # MT: the agent's start --entry ID [--dry-run]
    entry = world.fleet.plan("j", {"steps": 1}, sets=["x=1"], preset="p", overwrite=True)[0]
    assert world.fleet.start_args(entry) == ["start", "--entry", entry["id"]]
    assert world.fleet.start_args(entry, dry_run=True) == ["start", "--entry", entry["id"], "--dry-run"]


def test_mt_download_kinds_and_portal_port():  # MT
    import music_identity

    assert list(fleet_module.DOWNLOAD_KINDS) == ["logs", "samples", "exports", "checkpoints"]
    assert fleet_module.DEFAULT_SETTINGS["download"] == {"logs": "during", "samples": "during", "exports": "end",
                                                         "checkpoints": "off"}
    assert fleet_module.PORTAL_PORT == music_identity.PORT == 7880


def test_stop_entry_stops_that_run_with_its_job_and_never_anything_wider(world):  # review F4
    world.fleet.set_instance(2, enabled=False)
    world.send_entry("song1")
    world.tick()
    world.tick()
    assert world.fleet.stop_entry("s-song1")["instance"] == 1
    assert world.machines["1"].calls[-1] == ("stop", "--job", "song1")
    m = world.machines["1"]
    answer = m.answer
    stops = []

    def refuse(args, config):
        if args[0] == "stop":
            stops.append(args)
            return 1, b"", b"[refused] another job runs here"
        return answer(args, config)

    m.answer = refuse
    with pytest.raises(Refused, match="another job runs here"):
        world.fleet.stop_entry("s-song1")
    m.answer = answer
    assert stops == [("stop", "--job", "song1")]  # one call, with --job; no wider stop after the refusal
    m.finish()
    world.tick()
    with pytest.raises(Refused, match="not running"):
        world.fleet.stop_entry("s-song1")
    with pytest.raises(Refused, match="not running"):
        world.fleet.stop_entry("nobody")
