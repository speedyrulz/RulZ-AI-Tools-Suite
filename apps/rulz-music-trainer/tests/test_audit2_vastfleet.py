"""scripts/vast/rulz_fleet.py, rulz_agent.py, rulz_remote.py and music_plan.py: runs and races whose instance goes away,
comes back or leaves the fleet, run ids that arrive late, final downloads, names given back, the CLI's --set, a race's
numbers in the snapshot, and what of a dataset travels. No network: test_vast_fleet.py's fake instances."""
import base64
import hashlib
import json
import sys
import threading
import types
from pathlib import Path

import pytest
import yaml

import test_vast_fleet as tf
from test_vast_agent import _restore_import_state, agent_run, install, record, write_run  # noqa: F401  (fixtures)
from test_vast_fleet import Refused, World, listing, queue_race

import rulz_agent as agent
import rulz_remote as remote


@pytest.fixture
def world(tmp_path):
    return World(tmp_path, 1)


def vast_says(world, status=None):
    """vast.ai's listing: the instance with this status, or (None) not there any more."""
    world.listed = lambda: listing(world.machines.values(), **{"1": status}) if status else []
    world.fleet.discover()


def own_run(world, job="a", **options):
    entries = world.fleet.plan(job, {"output_dir": f"output/{job}", "train": {"steps": 500}}, output_root=world.out,
                               **options)
    return world.fleet.enqueue(entries=entries)[0]


def run_state(world, job="a"):
    return world.fleet.find_run(job)["state"]


# ---------------------------------------------------------------- a run id that comes late


def test_a_run_seen_before_its_run_id_stays_one_record_and_downloads(world):
    world.send_entry("a")
    world.tick()
    job = world.machines["1"].jobs["a"]
    rid = job.pop("run_id")
    world.tick()
    job["run_id"] = rid
    world.tick()
    job.pop("run_id")  # status.json caught half written
    world.tick()
    job["run_id"] = rid
    world.tick()
    world.machines["1"].finish()
    world.tick()
    world.tick()
    rec, = world.fleet.runs()
    assert rec["state"] == "done" and rec["run_id"] == rid and rec["send"] == "s-a" and rec["pulled_final"]
    assert any((world.out / "a").rglob("*.bin")) and not world.kinds("run_ended")


def test_a_new_run_of_an_old_name_is_not_taken_for_the_old_one(world):
    m = world.machines["1"]
    job = m.run("a", entry="e1")
    rid = job.pop("run_id")
    world.tick()
    job["run_id"] = rid
    world.tick()
    m.finish()
    world.tick()
    m.run("a", entry="e2").pop("run_id")
    world.tick()
    assert sorted((r["entry"], r["state"]) for r in world.fleet.runs()) == [("e1", "done"), ("e2", "running")]


# ---------------------------------------------------------------- an instance that goes away, and comes back


@pytest.mark.parametrize("split", [False, True])
def test_an_instance_vast_only_lost_sight_of_loses_nothing(world, split):
    queue_race(world, split=split)
    world.tick()
    if not split:
        world.machines["1"].race_next("r1")
    world.tick()
    vast_says(world, "offline")
    assert run_state(world, "r1-lr-0") == "running" and world.fleet.races()[0]["state"] == "running"
    vast_says(world)  # destroyed after all
    assert run_state(world, "r1-lr-0") == "lost" and not world.fleet.runs(state="running")


def test_a_lost_race_and_its_run_go_on_when_the_instance_comes_back(world):
    queue_race(world)
    world.tick()
    m = world.machines["1"]
    m.race_next("r1")
    world.tick()
    vast_says(world, "exited")
    assert run_state(world, "r1-lr-0") == "lost" and world.fleet.races()[0]["state"] == "lost"
    vast_says(world, "running")
    world.tick()
    assert run_state(world, "r1-lr-0") == "running" and "error" not in world.fleet.find_run("r1-lr-0")
    assert world.fleet.races()[0]["state"] == "running"
    m.race_end_run("r1")
    m.race_next("r1")
    world.tick()
    m.race_end_run("r1")
    world.tick()
    world.tick()
    race = world.fleet.read()["races"]["r1"]
    assert race["state"] == "done" and race["pulled_final"] and world.fleet.race_final("r1")


def test_a_lost_run_that_ended_meanwhile_is_downloaded_when_the_instance_comes_back(world):
    world.send_entry("a")
    world.tick()
    world.tick()
    vast_says(world, "exited")
    assert run_state(world) == "lost"
    world.machines["1"].finish("ended")
    vast_says(world, "running")
    world.tick()
    world.tick()
    rec = world.fleet.find_run("a")
    assert rec["state"] == "ended" and rec["pulled_final"]


def test_a_split_race_ends_when_all_its_instances_are_gone_and_goes_on_when_one_returns(tmp_path):
    world = World(tmp_path, 1, 2)
    queue_race(world, split=True)
    world.tick()
    world.tick()
    both, world.listed = world.listed, lambda: []
    world.fleet.discover()
    race = world.fleet.races()[0]
    assert race["state"] == "ended" and [r["state"] for r in race["runs"]] == ["lost", "lost"]
    assert world.fleet.race_final("r1") and len(world.kinds("race_ended")) == 1
    world.listed = both
    world.fleet.discover()
    world.tick()
    assert world.fleet.races()[0]["state"] == "running"


def test_a_split_race_with_a_run_still_waiting_is_not_over(world):
    queue_race(world, split=True)
    world.tick()
    world.tick()
    vast_says(world)
    race = world.fleet.races()[0]
    assert race["state"] == "running" and [r["state"] for r in race["runs"]] == ["lost", "pending"]


def test_a_run_whose_instance_went_before_the_first_look_is_on_record_as_lost(world):
    world.send_entry("a")
    world.tick()  # started; no look since
    assert not world.fleet.runs()
    vast_says(world)
    vast_says(world)
    rec, = world.fleet.runs()
    assert rec["state"] == "lost" and rec["send"] == "s-a" and rec["folder"] == str(world.out / "a")
    assert [e["job"] for e in world.kinds("run_lost")] == ["a"]
    vast_says(world, "running")  # it is there after all: the same record
    world.tick()
    assert [r["state"] for r in world.fleet.runs()] == ["running"]


def test_a_download_due_on_a_destroyed_instance_is_given_up_but_kept_on_a_stopped_one(world):
    world.send_entry("a")
    world.tick()
    world.tick()
    m = world.machines["1"]
    m.files_fail.add("a")
    m.finish()
    world.tick()
    assert world.fleet.find_run("a")["final_pull"]
    vast_says(world, "exited")
    assert world.fleet.find_run("a")["final_pull"]  # the files are on its disk
    vast_says(world)
    rec = world.fleet.find_run("a")
    assert rec["state"] == "done" and not rec["final_pull"] and "destroyed" in rec["pull_error"]
    m.files_fail.clear()
    vast_says(world, "running")  # a listing that was wrong
    world.tick()
    world.tick()
    assert world.fleet.find_run("a")["pulled_final"]
    world.fleet.forget_run("a")


# ---------------------------------------------------------------- leaving the fleet


def test_an_instance_with_a_run_going_or_a_download_due_stays_in_the_fleet(world):
    world.send_entry("a")
    world.tick()
    with pytest.raises(Refused, match="a is still going"):  # started, no look has shown it yet
        world.fleet.remove_instance(1)
    world.tick()
    with pytest.raises(Refused, match="a is still going"):
        world.fleet.remove_instance(1)
    m = world.machines["1"]
    m.files_fail.add("a")
    m.finish()
    world.tick()
    with pytest.raises(Refused, match="last download of a"):
        world.fleet.remove_instance(1)
    m.files_fail.clear()
    world.tick()
    world.fleet.remove_instance(1)
    assert not world.fleet.read()["instances"]


def test_removing_an_instance_that_was_destroyed_closes_its_run(world):
    world.machines["1"].run("a")
    world.tick()
    world.listed = lambda: []  # destroyed since the last discovery
    world.fleet.remove_instance(1)
    assert run_state(world) == "lost"
    world.fleet.forget_run("a")


def test_a_run_left_open_on_a_removed_instance_is_closed_only_once_the_instance_is_gone(world):
    world.machines["1"].run("a")
    world.tick()
    with world.fleet.edit() as st:  # as an earlier version left it
        st["instances"].pop("1")
        st["ignored"].append("1")
    with pytest.raises(Refused, match="Add the instance again"):
        world.fleet.forget_run("a")
    with pytest.raises(Refused, match="Add the instance again"):
        world.fleet.delete_run("a")
    world.listed = lambda: []
    world.fleet.forget_run("a")
    assert not world.fleet.runs()


def start_goes_dark(world, iid="1", lands=True):
    """The next start on this instance loses its reply, and the instance stops answering."""
    m = world.machines[iid]
    real = m.answer

    def drops(args, config):
        if args[0] != "start":
            return real(args, config)
        if lands:
            real(args, config)
        m.down, m.answer = True, real
        return 255, b"", b"dropped"

    m.answer = drops
    return m


@pytest.fixture
def pair(tmp_path):
    """Two instances; the second takes nothing until told to."""
    world = World(tmp_path, 1, 2)
    world.fleet.set_instance(2, accept=False)
    return world


@pytest.mark.parametrize("queue", [own_run, queue_race])
def test_an_unanswered_start_waits_for_an_instance_vast_only_lost_sight_of(pair, queue):
    m = start_goes_dark(pair)
    queue(pair)
    pair.tick()
    vast_says(pair, "offline")
    pair.fleet.set_instance(2, accept=True)
    pair.tick()
    pair.tick()
    two = pair.machines["2"]
    assert not two.started and not two.races
    m.down = False
    vast_says(pair, "running")
    pair.tick()
    assert not pair.fleet.read()["queue"]["waiting"] and not two.started and not two.races


@pytest.mark.parametrize("status", ["exited", None])
def test_an_unanswered_start_goes_on_once_its_instance_is_surely_gone(pair, status):
    start_goes_dark(pair)
    own_run(pair)
    pair.tick()
    vast_says(pair, "offline")
    rest = listing([pair.machines["2"]])
    pair.listed = lambda: (listing([pair.machines["1"]], **{"1": status}) if status else []) + rest
    pair.fleet.discover()
    pair.fleet.set_instance(2, accept=True)
    pair.tick()
    assert pair.machines["2"].started == ["a"]


@pytest.mark.parametrize("queue", [own_run, queue_race])
@pytest.mark.parametrize("status", ["running", "offline"])
def test_an_instance_with_an_unanswered_start_stays_until_that_is_settled(pair, queue, status):
    m = start_goes_dark(pair)
    queue(pair)
    pair.tick()
    vast_says(pair, status)
    with pytest.raises(Refused, match="was not answered.*take the run out of the queue"):
        pair.fleet.remove_instance(1)
    entry, = pair.fleet.read()["queue"]["waiting"]
    assert entry["uncertain"] == "1"
    m.down = False
    vast_says(pair, "running")
    with pytest.raises(Refused, match="still going there"):  # found there, on record
        pair.fleet.remove_instance(1)
    assert not pair.fleet.read()["queue"]["waiting"]


def test_the_ways_out_of_an_unanswered_start_let_the_instance_leave(tmp_path):
    for i, way in enumerate(("queue", "destroyed", "not there")):
        world = World(tmp_path / str(i), 1)
        m = start_goes_dark(world, lands=False)
        entry = own_run(world)
        world.tick()
        if way == "queue":
            world.fleet.queue_edit("remove", entry["id"])
        elif way == "destroyed":
            world.listed = lambda: []
        else:
            m.down = False  # it answers, and the run is not there
        world.fleet.remove_instance(1)
        assert not world.fleet.read()["instances"], way


def test_a_switched_off_instance_can_leave_once_its_run_has_ended(world):
    world.machines["1"].run("a")
    world.tick()
    world.fleet.set_instance(1, enabled=False)
    with pytest.raises(Refused, match="Stop it first"):
        world.fleet.remove_instance(1)
    world.machines["1"].finish()
    world.tick()
    world.fleet.remove_instance(1)
    assert run_state(world) == "done"


def test_a_download_due_on_a_switched_off_instance_says_to_switch_it_on(world):
    own_run(world)
    world.tick()
    world.tick()
    world.fleet.set_instance(1, enabled=False)
    world.machines["1"].finish()
    with pytest.raises(Refused, match="last download of a.*rulz_fleet.py enable 1"):
        world.fleet.remove_instance(1)
    world.fleet.set_instance(1, enabled=True)
    world.tick()
    world.fleet.remove_instance(1)
    assert world.fleet.find_run("a")["pulled_final"]


@pytest.mark.parametrize("enabled", [True, False])
def test_a_run_on_an_instance_that_does_not_answer_names_the_way_out(world, enabled):
    world.machines["1"].run("a")
    world.tick()
    world.fleet.set_instance(1, enabled=enabled)
    world.machines["1"].down = True
    world.tick()
    with pytest.raises(Refused, match="does not answer.*stop or destroy it on vast.ai"):
        world.fleet.remove_instance(1)
    listed = world.listed

    def no_key():
        raise remote.Unreachable("no api key")

    world.listed = no_key
    with pytest.raises(Refused, match="could not be asked.*no api key"):
        world.fleet.remove_instance(1)
    world.listed = lambda: [dict(listed()[0], actual_status="exited")]
    world.fleet.remove_instance(1)
    assert run_state(world) == "lost"


# ---------------------------------------------------------------- downloads, names, listings


def test_a_plain_pull_of_the_race_folder_does_not_cancel_the_final_one(world):
    queue_race(world)
    world.tick()
    world.tick()
    with world.fleet.edit() as st:
        st["races"]["r1"].update(state="done", final_pull=True)
    inst = world.fleet.read()["instances"]["1"]
    assert world.fleet.pull_race(inst, "r1")["fetched"] == 2
    race = world.fleet.read()["races"]["r1"]
    assert race["final_pull"] and "pulled_final" not in race
    world.fleet.pull_race(inst, "r1", True)
    assert not world.fleet.read()["races"]["r1"]["final_pull"]


def test_a_run_whose_start_reply_was_lost_can_be_deleted_with_its_files(world, monkeypatch):
    m, real, binned = world.machines["1"], world.machines["1"].answer, []

    def drops(args, config):
        answer = real(args, config)
        if args[0] != "start":
            return answer
        m.down, m.answer = True, real
        return 255, b"", b"dropped"

    m.answer = drops
    own_run(world)
    world.tick()
    m.down = False
    world.tick()
    m.finish()
    world.tick()
    world.tick()
    assert json.loads((world.out / "a" / "remote.json").read_text(encoding="utf-8"))["instance"] == 1
    monkeypatch.setitem(sys.modules, "send2trash", types.SimpleNamespace(send2trash=binned.append))
    assert world.fleet.delete_run("a")["binned"] and len(binned) == 1


@pytest.mark.parametrize("queue", [own_run, queue_race, lambda w: queue_race(w, split=True)])
def test_a_run_every_instance_refuses_gives_its_names_back(world, queue):
    world.machines["1"].refuse = "wrong setting"
    queue(world)
    world.tick()
    world.tick()
    assert not world.fleet.read()["queue"]["waiting"] and not list(world.out.iterdir())
    world.machines["1"].refuse = ""
    queue(world)


def test_the_queue_shows_the_steps_and_the_card_the_last_probe(world):
    own_run(world)
    assert world.fleet.queue_view()["waiting"][0]["steps"] == 500
    probe = {"step": 50, "drift": 0.4}
    world.machines["1"].run("b", last_probe=probe)
    world.tick()
    assert world.fleet.overview()["instances"][0]["job"]["last_probe"] == probe
    rec = world.fleet.find_run("b")
    world.fleet.update_run(rec["key"], lambda r: r.update(group="g", last_probe=probe, probes=[]))
    assert world.fleet.group("g")["parts"][0]["last_probe"] == probe


def test_cli_queue_add_applies_its_changes_and_names_the_run(world, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tf.fleet_module, "Fleet", lambda **kw: world.fleet)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"name": "old", "output_dir": "output/old", "train": {"steps": 100}}),
                    encoding="utf-8")
    add = ["queue", "add", "--job", "t1", "--config", str(path), "--output-root", str(world.out)]
    assert tf.fleet_module.main([*add, "--set", "train"]) == 1
    assert tf.fleet_module.main([*add, "--set", "name.x=1"]) == 1
    assert tf.fleet_module.main([*add, "--set", "train.steps=300", "--set", "train.lr=1e-4",
                                 "--set", "probes.enabled=true"]) == 0
    world.tick()
    world.tick()
    config = world.machines["1"].configs["t1"]
    assert config["name"] == "t1" and config["train"] == {"steps": 300, "lr": 1e-4}
    assert config["probes"] == {"enabled": True}
    assert world.fleet.find_run("t1")["own"] and world.machines["1"].started == ["t1"]


# ---------------------------------------------------------------- the agent


def test_a_look_during_a_race_reports_the_races_run(install, monkeypatch):  # noqa: F811
    record(install, ".webui_job.json", 999999, write_run(install, "old", state="done", step=10))
    run = write_run(install, "r1-lr-0", state="training", step=7)
    state = {"busy": True, "what": [{"kind": "race-run", "pid": 1, "job_dir": str(run)}]}
    monkeypatch.setattr(agent, "busy", lambda root=None: state)
    snap, status = agent_run("snapshot")[1], agent_run("status")[1]
    assert (snap["job"]["job"], snap["job"]["step"], snap["job"]["running"]) == ("r1-lr-0", 7, True)
    assert status["job"]["job"] == "r1-lr-0"
    state.update(busy=False, what=[])
    assert agent_run("snapshot")[1]["job"]["job"] == "old"


def test_a_sent_folder_with_a_damaged_file_is_repaired_by_the_next_send(install, monkeypatch):  # noqa: F811
    rel = "models/sent/aaaaaaaaaaaa/m"
    (install / rel).mkdir(parents=True)
    (install / rel / "a.txt").write_bytes(b"hellX")
    rows = {"files": [["a.txt", 5, hashlib.sha256(b"hello").hexdigest()]]}
    monkeypatch.setattr(agent, "SENT_CONFIG", base64.b64encode(json.dumps(rows).encode()).decode())
    code, answer, _ = agent_run("file-done", rel, "--tree")
    assert code == 1 and answer["state"] == "mismatch"
    assert agent_run("file-state", rel, "--tree")[1]["missing"] == ["a.txt"]
    (install / rel / "a.txt").write_bytes(b"hello")
    assert agent_run("file-done", rel, "--tree")[1]["state"] == "done"


def test_the_downloaders_threads_write_its_progress_one_at_a_time(tmp_path):
    program = types.ModuleType("fetch_program")
    exec(compile(agent.FETCH_PROGRAM, "fetch_program", "exec"), program.__dict__)
    progress = program.Progress({"dest": "x", "state": str(tmp_path / "s.json")}, 10)
    inside, overlaps, real = [], [], json.dump

    def dump(data, f):
        inside.append(1)
        if len(inside) > 1:
            overlaps.append(1)
        threading.Event().wait(0.005)
        real(data, f)
        inside.pop()

    program.json = types.SimpleNamespace(dump=dump)
    threads = [threading.Thread(target=lambda: progress.write(force=True)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not overlaps and json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))["state"] == "running"


# ---------------------------------------------------------------- what travels


def test_the_lyric_timings_travel_and_the_rest_of_the_preparation_folder_stays(tmp_path):
    import music_plan
    from rulzmusic.prep import timing

    song = tmp_path / "set" / "sub" / "a.wav"
    song.parent.mkdir(parents=True)
    song.write_bytes(b"song")
    d = tmp_path / "set"
    bare = remote.dataset_digest(d)
    made = timing.write_timing(d, song, "la la", [{"line": 0, "start": 1.0}], "test")
    (made.parent / "report.json").write_text("{}", encoding="utf-8")
    (made.parent / "old").mkdir()
    (made.parent / "old" / "x.timing.json").write_text("{}", encoding="utf-8")
    sent = [p.relative_to(d) for p in d.rglob("*") if p.is_file() and remote.travels(p.relative_to(d).parts)
            and all(remote.travels(q.parts, True) for q in list(p.relative_to(d).parents)[:-1])]
    assert {p.as_posix() for p in sent} == {"sub/a.wav", f".rulz_prep/{made.name}"}
    assert music_plan._inventory(d)[0] == 2 and remote.dataset_digest(d) != bare
    assert (remote.PREP_DIR, remote.TIMING_SUFFIX) == (Path(made).parent.name, timing.SUFFIX)


def test_an_instance_stays_while_a_long_upload_to_it_goes_on(world):
    own_run(world)
    with world.fleet.edit() as st:
        entry = st["queue"]["waiting"].pop()
        entry["sent_to"] = 1
        st["queue"]["active"].append(entry)
        st["instances"]["1"]["dispatching"] = {"entry": entry["id"], "job": "a", "since": world.fleet.now() - 5000}
    with pytest.raises(Refused, match="a is being sent to it"):
        world.fleet.remove_instance(1)
