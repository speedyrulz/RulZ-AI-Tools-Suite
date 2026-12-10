"""Offline checks for the agent's training-state listing."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "vast"))
import rulz_agent as agent


def test_newest_stable_complete_state(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    job = tmp_path / "output" / "job"
    job.mkdir(parents=True)
    (job / "config.yaml").write_text("{}", encoding="utf-8")
    for step in (1, 2, 3, 4):
        folder = job / f"state_{step:06d}"
        folder.mkdir()
        (folder / "train_state.pt").write_bytes(f"state{step}".encode())
        os.utime(folder / "train_state.pt", (time.time() - 30, time.time() - 30))
        if step != 3:
            (folder / "lora.safetensors").write_bytes(f"lora{step}".encode())
    os.utime(job / "state_000004" / "train_state.pt", None)
    assert agent.main(["files", "job", "--what", "states"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert {f["path"] for f in listing["files"]} == {
        "job/state_000002/train_state.pt", "job/state_000002/lora.safetensors"}
    for item in listing["files"]:
        assert item["sha256"] == hashlib.sha256((tmp_path / "output" / item["path"]).read_bytes()).hexdigest()
    assert agent.main(["files", "job", "--what", "all"]) == 0
    assert not any("state_" in f["path"] for f in json.loads(capsys.readouterr().out)["files"])


def test_unknown_kind_is_refused(capsys):
    with pytest.raises(SystemExit) as exc:
        agent.main(["files", "job", "--what", "unknown-kind"])
    assert exc.value.code != 0
    assert "invalid choice" in capsys.readouterr().err


def state_world(tmp_path):
    from test_vast_fleet import World
    world = World(tmp_path, 1)
    world.machines["1"].run("job")
    world.tick()
    return world, world.fleet.find_run("job")["key"]


def state_listing(world, step=4, bad_hash=False):
    machine = world.machines["1"]
    answer = machine.answer
    def respond(args, config):
        if args[0] == "files" and "states" in args:
            digest = hashlib.sha256(b"12345").hexdigest()
            return 0, {"base": "/out", "files": [
                {"path": f"job/state_{step:06d}/{name}", "size": 5,
                 "sha256": "0" * 64 if bad_hash else digest}
                for name in ("train_state.pt", "lora.safetensors")]}, b""
        return answer(args, config)
    machine.answer = respond


def test_state_default_rental_modes(tmp_path):
    world, key = state_world(tmp_path)
    fleet = world.fleet
    rec = fleet.load_run(key)
    rentals = tmp_path / "rentals.json"
    for kind, expected in (("bid", "during"), ("ask", "end"), ("reserved", "end")):
        rentals.write_text(json.dumps({"rentals": [{"id": 1, "type": kind}]}), encoding="utf-8")
        assert fleet.states_mode(rec, {"download": {}}) == expected
    assert fleet.states_mode(dict(rec, download={"states": "off"}), {"download": {"states": "during"}}) == "off"


def test_states_never_is_stored_and_auto_restores_the_rental_default(tmp_path):
    """The Automatic downloads card used to show Never for a missing states rule, so picking Never stored nothing
    and the state still came down at the end. Never must be stored, and auto must drop it again."""
    import rulz_fleet
    world, key = state_world(tmp_path)
    fleet = world.fleet
    (tmp_path / "rentals.json").write_text(json.dumps({"rentals": [{"id": 1, "type": "ask"}]}), encoding="utf-8")
    assert "states" not in fleet.read()["settings"]["download"]
    assert fleet.states_mode(fleet.load_run(key), fleet.read()["settings"]) == "end"
    assert fleet.set_download({"states": "off"})["download"]["states"] == "off"
    assert fleet.states_mode(fleet.load_run(key), fleet.read()["settings"]) == "off"
    assert "states" not in fleet.set_download({"states": rulz_fleet.STATES_AUTO})["download"]
    assert fleet.states_mode(fleet.load_run(key), fleet.read()["settings"]) == "end"
    fleet.set_download({"states": "off"}, run=key)
    assert fleet.load_run(key)["download"]["states"] == "off"
    assert "states" not in fleet.set_download({"states": rulz_fleet.STATES_AUTO}, run=key)["download"]
    with pytest.raises(rulz_fleet.Refused):
        fleet.set_download({"logs": rulz_fleet.STATES_AUTO})


@pytest.mark.parametrize("rule, pulled", [(None, True), ("off", False)])
def test_state_never_skips_the_final_state_pull(tmp_path, rule, pulled):
    world, key = state_world(tmp_path)
    fleet = world.fleet
    (tmp_path / "rentals.json").write_text(json.dumps({"rentals": [{"id": 1, "type": "ask"}]}), encoding="utf-8")
    if rule:
        fleet.set_download({"states": rule})
    pulls = []
    fleet.pull_states = lambda inst, key, final=False: pulls.append((key, final)) or {}
    world.machines["1"].finish()
    for _ in range(3):
        world.tick()
    fleet.drain()
    assert bool(pulls) is pulled and all(final for _, final in pulls)


def test_empty_states_soft_retry_then_final_success(tmp_path):
    world, key = state_world(tmp_path)
    fleet = world.fleet
    inst = fleet.read()["instances"]["1"]
    machine = world.machines["1"]
    answer = machine.answer
    machine.answer = lambda args, config: (0, {"base": "/out", "files": []}, b"") if args[0] == "files" and "states" in args else answer(args, config)
    assert "error" in fleet.pull_states(inst, key)
    assert fleet.load_run(key).get("state_pull_fails", 0) == 0
    assert "note" in fleet.pull_states(inst, key, final=True)
    rec = fleet.load_run(key)
    assert rec["states_final"] and rec["state_pull_fails"] == 0


def test_states_success_marker_and_pruning(tmp_path):
    world, key = state_world(tmp_path)
    fleet = world.fleet
    inst = fleet.read()["instances"]["1"]
    state_listing(world, 4)
    first = fleet.pull_states(inst, key)
    old = Path(first["folder"])
    root = old.parent
    foreign = root / "state_000001"
    foreign.mkdir()
    unmarked = root / "state_000002"
    unmarked.mkdir()
    fleet.update_run(key, lambda r: r["states_pulled"].append({"path": str(unmarked), "step": 2, "at": 1}))
    state_listing(world, 5)
    result = fleet.pull_states(inst, key, final=True)
    marker = json.loads((Path(result["folder"]) / "pulled.json").read_text(encoding="utf-8"))
    rec = fleet.load_run(key)
    assert marker == {"v": 1, "run": key, "instance": 1, "job": "job", "step": 5,
                      "sha256": {n: hashlib.sha256(b"12345").hexdigest() for n in
                                 ("train_state.pt", "lora.safetensors")}, "at": rec["states_pulled_at"]}
    assert not old.exists() and foreign.exists() and unmarked.exists()
    assert any(e["path"] == str(Path(result["folder"]).resolve()) for e in rec["states_pulled"])
    assert fleet.events(kinds=["state_pulled"])[-1]["step"] == 5


def test_bad_hash_preserves_existing_files_and_normal_failures(tmp_path):
    world, key = state_world(tmp_path)
    fleet = world.fleet
    inst = fleet.read()["instances"]["1"]
    folder = fleet.pull_folder(fleet.load_run(key)) / "state_000004"
    folder.mkdir(parents=True)
    (folder / "train_state.pt").write_bytes(b"existing")
    (folder / "other").write_bytes(b"untouched")
    state_listing(world, bad_hash=True)
    assert "mismatch" in fleet.pull_states(inst, key)["error"]
    assert (folder / "train_state.pt").read_bytes() == b"existing"
    assert (folder / "other").read_bytes() == b"untouched"
    assert not (folder / "lora.safetensors").exists()
    rec = fleet.load_run(key)
    assert rec["state_pull_fails"] == 1 and rec.get("pull_fails", 0) == 0


def test_interrupted_state_publish_keeps_marker(tmp_path, monkeypatch):
    world, key = state_world(tmp_path)
    fleet = world.fleet
    inst = fleet.read()["instances"]["1"]
    state_listing(world)
    replace = os.replace

    def interrupted(src, dst):
        if Path(dst).name == "lora.safetensors":
            raise OSError("interrupted publish")
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", interrupted)
    assert "interrupted publish" in fleet.pull_states(inst, key)["error"]
    folder = fleet.pull_folder(fleet.load_run(key)) / "state_000004"
    assert (folder / "train_state.pt").is_file()
    assert not (folder / "lora.safetensors").exists()
    assert json.loads((folder / "pulled.json").read_text(encoding="utf-8"))["run"] == key


def test_old_agent_refusal_stops_state_retries(tmp_path):
    world, key = state_world(tmp_path)
    fleet = world.fleet
    machine = world.machines["1"]
    answer = machine.answer
    def refuse(args, config):
        if args[0] == "files" and "states" in args:
            return 2, b"", b"argument --what: invalid choice: 'states'"
        return answer(args, config)
    machine.answer = refuse
    inst = fleet.read()["instances"]["1"]
    fleet.pull_states(inst, key)
    rec = fleet.load_run(key)
    assert rec["state_pull_note"] == "the instance's agent is older than 4.21.0"
    assert rec["state_pull_unsupported"] and fleet.pull_states(inst, key) == {}


def test_state_loop_has_own_mark_and_interval(tmp_path):
    world, key = state_world(tmp_path)
    fleet = world.fleet
    fleet.set_download({"states": "during", "logs": "during"})
    calls = []
    fleet.submit = lambda iid, lane, mark, func: calls.append(mark) or True
    fleet.update_run(key, lambda r: r.update(states_pulled_at=0, pulled_at=0))
    world.tick()
    assert ("pull_states", key) in calls and ("pull", key) in calls
    calls.clear()
    fleet.update_run(key, lambda r: r.update(states_pulled_at=world.clock.t))
    world.tick()
    assert ("pull_states", key) not in calls


def test_continue_same_instance_and_refusals(tmp_path):
    from rulz_fleet import Refused
    world, key = state_world(tmp_path)
    fleet = world.fleet
    fleet.update_run(key, lambda r: r.update(state="ended"))
    state_listing(world)
    entry = fleet.continue_run(key)[0]
    assert entry["set"] == ["resume_state=/out/job/state_000004"]
    assert entry["continued_from"] == key and entry["continues"] == 1
    with pytest.raises(Refused, match="already queued"):
        fleet.continue_run(key)
    fleet.queue_edit("clear")
    for field in ("race", "finetune"):
        fleet.update_run(key, lambda r: r["config"].update({field: True}))
        with pytest.raises(Refused, match="Races"):
            fleet.continue_run(key)
        fleet.update_run(key, lambda r: r["config"].pop(field))
    world.machines["1"].answer = lambda args, config: (0, {"files": []}, b"")
    with pytest.raises(Refused, match="no complete training state"):
        fleet.continue_run(key)


def test_continue_local_upload_and_conflict(tmp_path, monkeypatch):
    import rulz_files
    from rulz_fleet import Refused
    from test_vast_fleet import World
    world = World(tmp_path, 1, 2)
    world.machines["1"].run("job")
    world.tick()
    fleet = world.fleet
    key = fleet.find_run("job")["key"]
    fleet.update_run(key, lambda r: r.update(state="ended"))
    folder = tmp_path / "state_000004"
    folder.mkdir()
    for name in ("lora.safetensors", "train_state.pt"):
        (folder / name).write_bytes(b"data")
    with pytest.raises(Refused, match="does not belong"):
        fleet.continue_run(key, 2, folder)
    (folder / "pulled.json").write_text(json.dumps({"run": key}), encoding="utf-8")
    machine = world.machines["2"]
    answer = machine.answer
    machine.answer = lambda args, config: (0, [{"job": "job"}], b"") if args[0] == "jobs" else answer(args, config)
    with pytest.raises(Refused, match="job folder"):
        fleet.continue_run(key, 2, folder)
    machine.answer = lambda args, config: (0, [], b"") if args[0] == "jobs" else answer(args, config)
    calls = []
    def upload(target, path, dest):
        assert (folder.parent / f".{folder.name}.lock").exists()
        calls.append(dest)
    monkeypatch.setattr(rulz_files, "upload_file", upload)
    entry = fleet.continue_run(key, 2, folder)[0]
    assert len(calls) == 3 and all(__import__("re").fullmatch(
        r"models/sent/[0-9a-f]{12}/state_000004/(pulled.json|lora.safetensors|train_state.pt)", p) for p in calls)
    assert [p.rsplit("/", 1)[-1] for p in calls] == ["pulled.json", "lora.safetensors", "train_state.pt"]
    assert entry["set"] == ["resume_state=" + calls[0].rsplit("/", 1)[0]]


def test_auto_continue_and_stop(tmp_path):
    world, key = state_world(tmp_path)
    fleet, machine = world.fleet, world.machines["1"]
    fleet.stop_run("job")
    assert fleet.load_run(key)["stopped_by_user"]
    fleet.update_run(key, lambda r: r.update(state="lost", lost_at=world.clock.t, lost_intended="running",
                                            auto_continue=True, stopped_by_user=False))
    machine.running = None
    state_listing(world)
    answer = machine.answer
    machine.answer = lambda args, config: (0, {"done": False, "step": 4, "total": 100}, b"") if args[0] == "job" else answer(args, config)
    snap = dict(machine.snapshot(), ok=True)
    fleet.auto_continue({"1": snap})
    fleet.auto_continue({"1": snap})
    assert len(fleet.read()["queue"]["waiting"]) == 1
    assert fleet.load_run(key).get("auto_continued_at") is not None


@pytest.mark.parametrize("condition", ["done", "stopped", "limit", "not_back", "busy", "queued"])
def test_auto_continue_guards(tmp_path, condition):
    world, key = state_world(tmp_path)
    fleet, machine = world.fleet, world.machines["1"]
    fleet.update_run(key, lambda r: r.update(state="lost", lost_at=world.clock.t, lost_intended="running", auto_continue=True,
                                            stopped_by_user=condition == "stopped",
                                            continues=3 if condition == "limit" else 0))
    if condition == "not_back":
        fleet.set_instance(1, status="stopped")
    machine.running = None
    state_listing(world)
    answer = machine.answer
    machine.answer = lambda args, config: (0, {"done": condition == "done", "step": 4, "total": 100}, b"") if args[0] == "job" else answer(args, config)
    snap = dict(machine.snapshot(), ok=True, job_running=condition == "busy")
    if condition == "queued":
        fleet.enqueue(entries=[dict(fleet.plan("job", {"steps": 100})[0], continued_from=key)])
    fleet.auto_continue({"1": snap})
    assert len(fleet.read()["queue"]["waiting"]) == (1 if condition == "queued" else 0)
    assert (fleet.load_run(key).get("auto_continued_at") is not None) == (condition == "done")


def test_continue_cli_exit_codes(tmp_path, monkeypatch, capsys):
    import rulz_fleet
    world, key = state_world(tmp_path)
    monkeypatch.setattr(rulz_fleet, "Fleet", lambda **kw: world.fleet)
    world.fleet.update_run(key, lambda r: r.update(state="ended"))
    state_listing(world)
    assert rulz_fleet.main(["continue", key]) == 0
    assert json.loads(capsys.readouterr().out)[0]["continued_from"] == key
    assert rulz_fleet.main(["continue", key]) == 1
    assert "[refused]" in capsys.readouterr().err


def test_continue_count_reaches_new_run(tmp_path):
    world, key = state_world(tmp_path)
    fleet, machine = world.fleet, world.machines["1"]
    fleet.update_run(key, lambda r: r.update(continues=1, state="ended"))
    machine.running = None
    state_listing(world)
    fleet.continue_run(key)
    world.tick()
    world.tick()
    new = fleet.find_run("job")
    assert new["key"] != key
    assert new["continued_from"] == key and new["continues"] == 2


@pytest.mark.parametrize("state,message", [("running", "still running"), ("done", "finished")])
def test_continue_rejects_live_or_finished_run(tmp_path, state, message):
    from rulz_fleet import Refused
    world, key = state_world(tmp_path)
    world.fleet.update_run(key, lambda r: r.update(state=state))
    with pytest.raises(Refused, match=message):
        world.fleet.continue_run(key)


def test_failed_stop_does_not_mark_run(tmp_path):
    from rulz_fleet import Refused
    world, key = state_world(tmp_path)
    world.machines["1"].answer = lambda args, config: (1, b"", b"refused")
    with pytest.raises(Refused):
        world.fleet.stop_run("job")
    assert not world.fleet.load_run(key).get("stopped_by_user")


def test_auto_continue_refusal_is_recorded_once(tmp_path):
    world, key = state_world(tmp_path)
    fleet, machine = world.fleet, world.machines["1"]
    fleet.update_run(key, lambda r: r.update(state="lost", lost_at=world.clock.t, lost_intended="running", auto_continue=True))
    machine.running = None
    calls = []
    answer = machine.answer
    def reply(args, config):
        if args[0] == "job":
            calls.append(1)
            return 0, {"done": True, "step": 100, "total": 100}, b""
        return answer(args, config)
    machine.answer = reply
    snap = dict(machine.snapshot(), ok=True)
    fleet.auto_continue({"1": snap})
    fleet.auto_continue({"1": snap})
    assert len(calls) == 1
    assert fleet.load_run(key)["auto_continue_note"]


def test_auto_continue_rejects_user_stop_and_nonrunning_intent(tmp_path):
    world, key = state_world(tmp_path)
    fleet, machine = world.fleet, world.machines["1"]
    machine.running = None
    snap = dict(machine.snapshot(), ok=True)
    fleet.update_run(key, lambda r: r.update(state="lost", lost_at=world.clock.t, lost_intended="stopped", auto_continue=True))
    fleet.auto_continue({"1": snap})
    assert not fleet.read()["queue"]["waiting"]
    fleet.update_run(key, lambda r: r.update(lost_intended="running"))
    (fleet.home.parent / "instance_actions.jsonl").write_text(json.dumps({"id": 1, "action": "stop", "at": world.clock.t}) + "\n", encoding="utf-8")
    fleet.auto_continue({"1": snap})
    assert not fleet.read()["queue"]["waiting"]


def test_state_pruning_skips_upload_lock(tmp_path):
    world, key = state_world(tmp_path)
    fleet = world.fleet
    inst = fleet.read()["instances"]["1"]
    state_listing(world, 4)
    old = Path(fleet.pull_states(inst, key)["folder"])
    (old.parent / f".{old.name}.lock").touch()
    state_listing(world, 5)
    fleet.pull_states(inst, key)
    assert old.exists()


def test_lost_run_closes_when_instance_returns(tmp_path):
    world, key = state_world(tmp_path)
    fleet, machine = world.fleet, world.machines["1"]
    fleet.update_run(key, lambda r: r.update(state="lost", lost_at=world.clock.t, lost_intended="running"))
    machine.finish("ended")
    with fleet.edit() as st:
        fleet.observe(st, st["instances"]["1"], dict(machine.snapshot(), ok=True))
    assert fleet.load_run(key)["state"] == "ended"
    assert fleet.load_run(key)["lost_intended"] == "running"


def test_lost_run_is_not_revived_by_old_status(tmp_path):
    world, key = state_world(tmp_path)
    fleet, machine = world.fleet, world.machines["1"]
    fleet.update_run(key, lambda r: r.update(state="lost", lost_at=world.clock.t, lost_intended="running"))
    snap = dict(machine.snapshot(), ok=True)
    snap["job"]["run_id"] = "new-run"
    with fleet.edit() as st:
        fleet.observe(st, st["instances"]["1"], snap)
    assert fleet.load_run(key)["state"] == "lost"


def test_send_waits_for_state_pull_and_queued_pull(tmp_path):
    from test_vast_send import World
    world = World(tmp_path)
    rec = {"key": "1-job", "instance": 1, "job": "job", "state": "done", "download": {"states": "end"}}
    world.fleet.save_run(rec)
    settings = world.fleet.read()["settings"]
    assert world.mgr._states_due(rec, settings)
    with world.fleet.guard:
        world.fleet.busy.add(("pull_states", rec["key"]))
    assert world.mgr._downloading(1)
    from rulz_fleet import PULL_RETRIES
    rec["state_pull_fails"] = PULL_RETRIES
    assert not world.mgr._states_due(rec, settings)


@pytest.mark.parametrize("changes,failed", [
    ({}, True),
    ({"download": {"states": "off"}}, False),
    ({"states_final": True}, False),
    ({"state_pull_unsupported": True}, True),
    ({"imported": True}, False),
])
def test_send_only_counts_relevant_exhausted_state_pulls_as_failed(tmp_path, changes, failed):
    from test_vast_send import World
    from rulz_fleet import PULL_RETRIES
    world = World(tmp_path)
    rec = {"download": {"states": "end"}, "state_pull_fails": PULL_RETRIES, **changes}
    settings = world.fleet.read()["settings"]
    assert world.mgr._states_failed(rec, settings) is failed
    assert not world.mgr._states_due(rec, settings)


def test_imported_states_are_skipped_and_returned_lost_run_is_pulled(tmp_path):
    world, key = state_world(tmp_path)
    fleet, machine = world.fleet, world.machines["1"]
    machine.running = None
    fleet.update_run(key, lambda r: r.update(state="lost", ended=world.clock.t, imported=True,
                                            download={"states": "end"}))
    calls = []
    fleet.submit = lambda iid, lane, mark, func: calls.append(mark) or True
    snap = dict(machine.snapshot(), ok=True)
    fleet.schedule(fleet.read(), {"1": snap})
    assert ("pull_states", key) not in calls
    fleet.update_run(key, lambda r: r.update(imported=False))
    world.clock.t += 15
    fleet.schedule(fleet.read(), {"1": snap})
    assert ("pull_states", key) in calls


def test_final_state_pull_waits_for_local_end_observation(tmp_path):
    world, key = state_world(tmp_path)
    fleet, machine = world.fleet, world.machines["1"]
    machine.running = None
    fleet.update_run(key, lambda r: r.update(state="ended", ended=1, download={"states": "end"}))
    state_listing(world)
    calls = []
    fleet.submit = lambda iid, lane, mark, func: calls.append((mark, func)) or True
    snap = dict(machine.snapshot(), ok=True)
    fleet.schedule(fleet.read(), {"1": snap})
    world.clock.t += 14
    fleet.schedule(fleet.read(), {"1": snap})
    assert not any(mark == ("pull_states", key) for mark, _ in calls)
    world.clock.t += 1
    fleet.schedule(fleet.read(), {"1": snap})
    next(func for mark, func in calls if mark == ("pull_states", key))()
    assert fleet.load_run(key)["states_final"]


def test_final_pull_rejects_state_older_than_previously_pulled(tmp_path):
    world, key = state_world(tmp_path)
    fleet = world.fleet
    inst = fleet.read()["instances"]["1"]
    state_listing(world, 5)
    fleet.pull_states(inst, key)
    state_listing(world, 4)
    assert "older" in fleet.pull_states(inst, key, final=True)["error"]
    assert not fleet.load_run(key).get("states_final")


def test_second_state_pull_refuses_while_first_download_is_active(tmp_path):
    world, key = state_world(tmp_path)
    fleet = world.fleet
    entry = {"run": key, "state": "going", "updated": world.clock.t, "pid": os.getpid()}
    assert fleet._download_begin(entry, exclusive_run=True)
    assert "already downloading" in fleet.pull_states(fleet.read()["instances"]["1"], key)["error"]


def test_auto_continue_retries_transient_failure_at_most_three_times(tmp_path, monkeypatch):
    world, key = state_world(tmp_path)
    fleet, machine = world.fleet, world.machines["1"]
    fleet.update_run(key, lambda r: r.update(state="lost", lost_at=world.clock.t, lost_intended="running", auto_continue=True))
    machine.running = None
    answer = machine.answer
    machine.answer = lambda args, config: (0, {"done": False, "step": 4, "total": 100}, b"") if args[0] == "job" else answer(args, config)
    calls = []
    def fail(*args):
        calls.append(1)
        raise OSError("temporary failure")
    monkeypatch.setattr(fleet, "continue_run", fail)
    for _ in range(4):
        fleet.auto_continue({"1": dict(machine.snapshot(), ok=True)})
    rec = fleet.load_run(key)
    assert len(calls) == 3 and rec["auto_continue_tries"] == 3
    assert "temporary failure" in rec["auto_continue_note"] and "auto_continued_at" not in rec


def test_auto_continue_refused_continue_is_not_retried(tmp_path, monkeypatch):
    from rulz_fleet import Refused
    world, key = state_world(tmp_path)
    fleet, machine = world.fleet, world.machines["1"]
    fleet.update_run(key, lambda r: r.update(state="lost", lost_at=world.clock.t, lost_intended="running", auto_continue=True))
    machine.running = None
    answer = machine.answer
    machine.answer = lambda args, config: (0, {"done": False, "step": 4, "total": 100}, b"") if args[0] == "job" else answer(args, config)
    calls = []
    def refuse(*args):
        calls.append(1)
        raise Refused("not continuable")
    monkeypatch.setattr(fleet, "continue_run", refuse)
    for _ in range(2):
        fleet.auto_continue({"1": dict(machine.snapshot(), ok=True)})
    rec = fleet.load_run(key)
    assert len(calls) == 1 and rec.get("auto_continued_at") is not None
    assert rec["auto_continue_note"] == "not continuable"
