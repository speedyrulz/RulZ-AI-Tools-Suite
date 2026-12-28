"""What the rental scripts (scripts/vast) no longer do twice: fetch a training state this PC already has, write a state
file nothing changed, ask vast.ai for the list of instances with nothing to look up in it, parse rentals.json or a job's
status.json again within one look. Counts only, no timing: fake instances and a fake vast.ai, no ssh, no network, no GPU."""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
for folder in (REPO, REPO / "scripts" / "vast", REPO / "tests"):
    sys.path.insert(0, str(folder))

import rulz_agent as agent  # noqa: E402
import test_vast_send as sending  # noqa: E402
from rulz_fleet import Fleet  # noqa: E402
from rulz_send import SendManager  # noqa: E402
from test_vast_states import state_listing, state_world  # noqa: E402


# ---------------------------------------------------------------- the same training state again


def state_fetches(world):
    return [names for _, names in world.fetched if any("/state_" in name for name in names)]


@pytest.fixture
def states(tmp_path):
    """A run whose newest training state (step 4) is on this PC: pull() is one more look at it."""
    world, key = state_world(tmp_path)
    fleet = world.fleet
    inst = fleet.read()["instances"]["1"]
    state_listing(world, 4)

    def pull(final=False):
        world.clock.t += 1800
        return fleet.pull_states(inst, key, final=final)
    folder = Path(pull()["folder"])
    assert len(state_fetches(world)) == 1
    return SimpleNamespace(world=world, fleet=fleet, key=key, pull=pull, folder=folder)


def test_a_training_state_that_is_here_is_not_fetched_again(states):
    first = states.fleet.load_run(states.key)
    states.fleet.update_run(states.key, lambda r: r.update(state_pull_fails=2, state_pull_note="ssh"))
    assert states.pull() == {"folder": str(states.folder), "step": 4}
    during = states.fleet.load_run(states.key)
    assert during["states_pulled_at"] >= first["states_pulled_at"] + 1800 and during["states_pulled"] == first["states_pulled"]
    assert during["state_pull_fails"] == 0 and "state_pull_note" not in during and not during.get("states_final")
    assert states.pull(final=True) == {"folder": str(states.folder), "step": 4}
    assert states.fleet.load_run(states.key)["states_final"] is True
    assert len(state_fetches(states.world)) == 1 and len(states.world.kinds("state_pulled")) == 1
    entry = next(e for e in states.fleet.downloads() if e["run"] == states.key)
    assert entry["state"] == "done" and entry["bytes_total"] == 0


@pytest.mark.parametrize("name", ["train_state.pt", "lora.safetensors", "pulled.json"])
@pytest.mark.parametrize("how", ["other bytes", "shorter", "deleted"])
def test_one_that_was_changed_here_is_fetched_again(states, name, how):
    path = states.folder / name
    if how == "deleted":
        path.unlink()
    else:
        path.write_bytes(b"54321" if how == "other bytes" else b"1")
    assert states.pull(final=True)["step"] == 4
    assert len(state_fetches(states.world)) == 2
    assert (states.folder / "train_state.pt").read_bytes() == (states.folder / "lora.safetensors").read_bytes() == b"12345"
    assert json.loads((states.folder / "pulled.json").read_text(encoding="utf-8"))["run"] == states.key


def test_one_the_record_does_not_name_is_fetched(states):
    states.fleet.update_run(states.key, lambda r: r.update(states_pulled=[]))
    states.pull()
    assert len(state_fetches(states.world)) == 2


def test_a_newer_one_is_fetched_and_an_old_one_that_was_in_use_goes_at_the_next_look(states):
    lock = states.folder.parent / ".state_000004.lock"
    lock.write_text("", encoding="utf-8")  # (a Continue is sending it to another instance)
    state_listing(states.world, 5)
    newer = Path(states.pull()["folder"])
    assert newer.name == "state_000005" and states.folder.exists() and len(state_fetches(states.world)) == 2
    lock.unlink()
    states.pull()
    assert not states.folder.exists() and newer.exists() and len(state_fetches(states.world)) == 2
    assert [s["step"] for s in states.fleet.load_run(states.key)["states_pulled"]] == [5]


def test_the_download_does_not_look_dead_while_a_large_state_is_read(states, monkeypatch):
    """The run's entry in downloads.json keeps another program from fetching the same run: it must stay fresh."""
    import rulz_fleet
    real, written = rulz_fleet.file_sha256, []

    def slow(path, beat=None):
        states.world.clock.t += rulz_fleet.STALE_DOWNLOAD - 1
        return real(path, beat)
    monkeypatch.setattr(rulz_fleet, "file_sha256", slow)
    store = Fleet._download_store
    monkeypatch.setattr(Fleet, "_download_store", lambda self, e: written.append((e["updated"], e["state"])) or store(self, e))
    states.pull()
    times = [t for t, _ in written]
    assert written[-1][1] == "done" and max(b - a for a, b in zip(times, times[1:])) < rulz_fleet.STALE_DOWNLOAD


# ---------------------------------------------------------------- writes with nothing changed


@pytest.fixture
def writes(monkeypatch):
    """The names of the state files written, in order."""
    out: list[str] = []
    fleet_write, send_write = Fleet._write_json, SendManager._write_file

    def write_json(path, data):
        out.append(Path(path).name)
        return fleet_write(path, data)

    def write_file(self, data):
        out.append(self.path.name)
        return send_write(self, data)
    monkeypatch.setattr(Fleet, "_write_json", staticmethod(write_json))
    monkeypatch.setattr(SendManager, "_write_file", write_file)
    return out


def test_the_beats_of_a_send_whose_run_trains_write_nothing(tmp_path, writes):
    w = sending.World(tmp_path)
    sid = w.create(after="stop")["id"]
    w.until(lambda: w.view(sid)["step"] == "run" and w.view(sid)["run"])
    w.tick()
    w.tick()
    writes.clear()
    before = w.view(sid)
    for _ in range(5):  # (no look of the Fleet between them, so nothing about the run is new)
        w.mgr.tick()
    assert writes == [] and w.view(sid) == before and not w.mgr.errors
    w.machines["1"].jobs["t1"].update(step=77)
    w.tick()
    assert "sends.json" in writes and "77" in next(s for s in w.view(sid)["steps"] if s["key"] == "run")["text"]


def test_the_fleets_state_is_written_when_it_changed_or_a_file_of_it_is_missing_or_bad(tmp_path, writes):
    fleet = Fleet(home=tmp_path / "fleet", list_instances=lambda: [])
    state, bak = fleet.state_file, fleet.bak_file

    def edit(change=lambda st: None):
        writes.clear()
        with fleet.edit() as st:
            change(st)
        return list(writes)
    both = [state.name, bak.name]
    assert edit() == both  # (no file yet)
    assert edit() == []
    assert edit(lambda st: st["queue"].update(paused=True)) == both and fleet.read()["queue"]["paused"] is True
    assert edit(lambda st: st["queue"].update(paused=True)) == []
    bak.unlink()
    assert edit() == both and bak.read_bytes() == state.read_bytes()
    bak.write_text("{damaged", encoding="utf-8")
    assert edit() == both and bak.read_bytes() == state.read_bytes() and edit() == []
    state.unlink()
    assert edit() == both and state.is_file()
    edit(lambda st: st["queue"].update(paused=True))
    state.write_text("{damaged", encoding="utf-8")
    assert edit() == both and json.loads(state.read_text(encoding="utf-8"))["queue"]["paused"] is True
    with pytest.raises(RuntimeError):
        edit(lambda st: (st["queue"].update(paused=False), (_ for _ in ()).throw(RuntimeError())))
    assert fleet.read()["queue"]["paused"] is True


def test_a_write_of_the_fleets_backup_that_failed_is_made_up_for_at_the_next_edit(tmp_path, monkeypatch):
    fleet, real = Fleet(home=tmp_path / "fleet", list_instances=lambda: []), Fleet._write_json
    with fleet.edit():
        pass

    def in_use(path, data):  # (Windows, while a virus scanner reads the old one)
        if Path(path) == fleet.bak_file:
            raise PermissionError("in use")
        return real(path, data)
    monkeypatch.setattr(Fleet, "_write_json", staticmethod(in_use))
    with fleet.edit() as st:
        st["queue"]["paused"] = True
    monkeypatch.setattr(Fleet, "_write_json", staticmethod(real))
    with fleet.edit():
        pass
    fleet.state_file.write_text("{damaged", encoding="utf-8")
    assert fleet.read()["queue"]["paused"] is True


def test_the_sends_file_is_made_and_written_when_it_changed(tmp_path, writes):
    w = sending.World(tmp_path)
    writes.clear()

    def edit(change=lambda data: None):
        with w.mgr._edit() as data:
            change(data)
        out = list(writes)
        writes.clear()
        return out
    w.mgr.path.unlink(missing_ok=True)
    assert edit() == ["sends.json"] and edit() == []
    assert edit(lambda data: data["alerted"].append("5")) == ["sends.json"]
    assert w.mgr._shared()["alerted"] == ["5"] and edit() == []


# ---------------------------------------------------------------- vast.ai's list


@pytest.fixture
def asked(tmp_path):
    """The world of the sends, with how often vast.ai's list of instances was asked for: w.beats(n) are n beats of 3 s."""
    w = sending.World(tmp_path)
    real, w.lists = w.market.instances, 0

    def instances():
        w.lists += 1
        return real()
    w.market.instances = instances

    def beats(n=20):
        w.lists = 0
        for _ in range(n):
            w.clock.t += 3
            assert w.mgr.step() is True
        return w.lists
    w.beats = beats
    yield w
    w.mgr.release()


def test_vast_ai_is_not_asked_with_nothing_to_look_up(asked):
    assert asked.beats() == 0
    sid = asked.create(after="stop")["id"]
    asked.until(lambda: asked.view(sid)["step"] == "run")
    assert asked.beats() in (2, 3)  # (a run on its way: once in LIST_EVERY, as before)
    asked.run_to_end(sid)
    assert asked.view(sid)["state"] == "done"
    asked.until(lambda: not asked.mgr._read_stops())
    assert asked.beats() == 0


def test_vast_ai_is_asked_while_a_stop_is_followed(asked):
    asked.mgr.follow_stop(1)
    assert asked.beats() in (2, 3)
    asked.market.rows[1].update(status="exited", actual_status="exited", intended_status="stopped", billing=False)
    asked.beats(45)
    assert asked.mgr._read_stops() == [] and asked.beats() == 0


@pytest.mark.parametrize("rental, looked_up", [
    ({"send": "gone"}, True),
    ({"send": "gone", "destroyed": 5.0, "limits": {"hours": 1}}, True),  # (it may turn up again: rental_back)
    ({"send": "gone", "destroyed": 5.0}, False),
    ({}, False),
], ids=["no send owns it", "gone, of a workflow", "destroyed", "rented by hand"])
def test_a_rental_no_send_owns_is_still_looked_up(asked, rental, looked_up):
    asked.market.rented.append({"id": 77, "label": "x", **rental})
    assert (asked.beats() > 0) is looked_up


def test_a_rental_no_send_owns_still_gets_its_alert(asked):
    asked.market.rows[77] = sending.mrow(77)
    asked.market.rented.append({"id": 77, "label": "x", "send": "gone"})
    asked.beats()
    alerts = [e for e in asked.fleet.events() if e["kind"] == "send_alert"]
    assert [e["instance"] for e in alerts] == [77] and "no send is using it" in alerts[0]["error"]


# ---------------------------------------------------------------- one read is enough


def test_rentals_json_is_read_once_per_version(tmp_path, monkeypatch):
    fleet, path, reads = Fleet(home=tmp_path / "fleet", list_instances=lambda: []), tmp_path / "rentals.json", []
    real = Fleet._read_json
    monkeypatch.setattr(Fleet, "_read_json", staticmethod(
        lambda p, default=None: reads.append(Path(p).name) or real(p, default)))

    def put(text, age=100):
        tmp = path.with_name("rentals.new")
        tmp.write_text(text if isinstance(text, str) else json.dumps({"rentals": text}), encoding="utf-8")
        os.utime(tmp, (time.time() - age,) * 2)
        os.replace(tmp, path)
        reads.clear()

    def bids():
        return [iid for iid in (1, "1", 2, 3, None) if fleet.interruptible({"instance": iid})]
    assert bids() == []  # (no file)
    put([{"id": 1, "type": "bid"}, {"id": 2, "type": "ask"}, "x", {"id": 1, "type": "ask"}])
    assert bids() == bids() == [1, "1"] and reads == ["rentals.json"]
    put([{"id": 2, "type": "bid"}, {"id": 3, "type": "bid"}], age=50)
    assert bids() == [2, 3] and reads == ["rentals.json"]
    put([{"id": 3, "type": "bid"}], age=-100)  # (not older than 2 s: a coarse clock may hide a second write)
    assert bids() == [3] and len(reads) == 5
    put("{half", age=100)  # (not kept as "no rentals")
    assert fleet.interruptible({"instance": 3}) is False
    put([{"id": 3, "type": "bid"}], age=100)
    assert bids() == [3]
    path.unlink()
    assert bids() == []


@pytest.mark.parametrize("command", [["snapshot"], ["jobs", "--all"]], ids=lambda c: c[0])
def test_a_look_reads_each_jobs_status_once(tmp_path, monkeypatch, capsys, command):
    monkeypatch.chdir(tmp_path)
    for n in range(4):
        job = tmp_path / "output" / f"job{n}"
        job.mkdir(parents=True)
        status = {"run_id": f"r{n}", "step": n, "total": 9, "done": n == 3, "likeness": {"best": 50 + n, "best_step": n}}
        (job / "status.json").write_text(json.dumps(status), encoding="utf-8")
    (tmp_path / "output" / "job1" / "status.json").write_text("{half", encoding="utf-8")
    monkeypatch.setattr(agent, "machine_status", lambda: {"now": time.time()})
    monkeypatch.setattr(agent, "current_job_dir", lambda: None)
    monkeypatch.setattr(agent, "running_dir", lambda: tmp_path / "output" / "job2")
    reads, real = [], agent.read_json
    monkeypatch.setattr(agent, "read_json", lambda p, default=None: reads.append(Path(p)) or real(p, default))
    assert agent.main(command) == 0
    said = json.loads(capsys.readouterr().out)
    jobs = {j["job"]: j for j in (said["jobs"] if isinstance(said, dict) else said)}
    assert sorted(p.parent.name for p in reads if p.name == "status.json") == ["job0", "job1", "job2", "job3"]
    assert [jobs[f"job{n}"]["state"] for n in range(4)] == ["ended", "ended", "running", "done"]
    assert jobs["job3"]["best"] == 53 and jobs["job3"]["run_id"] == "r3" and "step" not in jobs["job1"]
