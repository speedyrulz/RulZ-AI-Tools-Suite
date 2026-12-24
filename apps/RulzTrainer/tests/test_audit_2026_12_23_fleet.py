"""What an instance answers is data, not something to trust: one that sends a malformed snapshot, text where a number
belongs, NaN, Infinity or an integer of hundreds of digits must not stop the other instances, the Fleet's lists or the
Runs page, and a record already spoiled by such an answer must read again. No ssh and no GPU (fake instances)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[1]
for folder in (REPO / "scripts", REPO / "scripts" / "vast", REPO / "tests"):
    sys.path.insert(0, str(folder))

import demo_runs  # noqa: E402
from test_app_fleet_routes import make_app  # noqa: E402
from test_vast_fleet import World  # noqa: E402

from rulztrainer import history  # noqa: E402
from rulztrainer.app import api, live, remoterun, runlist  # noqa: E402
from rulztrainer.app.state import Hooks  # noqa: E402

INF, NAN, HUGE = float("inf"), float("nan"), 10 ** 400
kind = (lambda v: str(v)[:12])  # (a short test name for a number of 400 digits)
BASE, HERE = "http://127.0.0.1:7870", ("127.0.0.1", 50000)


@pytest.fixture
def world(tmp_path):
    """Two instances; `spoil(iid, change)` changes what one answers to every look."""
    w = World(tmp_path, 1, 2)

    def spoil(iid, change=None):
        machine = w.machines[str(iid)]
        machine.__dict__.pop("snapshot", None)
        if change:
            real = machine.snapshot

            def snapshot():
                snap = real()
                return change(snap) or snap
            machine.snapshot = snapshot
    w.spoil = spoil
    return w


def record_text(w, key):
    return w.fleet.run_path(key).read_text(encoding="utf-8")


# ---------------------------------------------------------------- one bad instance (vast2-2, api2-3)


BAD = {"jobs": {"jobs": ["x"]}, "jobs_text": {"jobs": "x"}, "gpus": {"gpus": ["x"]}, "gpus_number": {"gpus": 5},
       "job": {"job": "x"}, "update": {"update": [1]},
       "update_to": {"update": {"state": "done", "started": 1, "to": "x"}},
       "queue": {"queue": [1]}, "queue_waiting": {"queue": {"waiting": ["x"]}}, "series": {"series": [1]},
       "last_probe": {"job": {"job": "bad", "last_probe": [1]}, "job_running": True},
       "state": {"jobs": [{"job": "a", "state": ["x"]}]}, "not_an_object": None}


@pytest.mark.parametrize("name", BAD)
def test_a_malformed_snapshot_is_that_instances_failed_look_and_the_others_go_on(world, name):
    world.tick()
    world.fleet.add_watch("disk_free_gb", "below", 50.0)
    world.machines["1"].disk = 20.0
    world.spoil(2, (lambda s: ["x"]) if BAD[name] is None else (lambda s: s.update(BAD[name])))
    seen = world.fleet.read()["instances"]["1"]["last_seen"]
    world.fleet.enqueue(job="queued", config={"steps": 10})
    for _ in range(3):
        world.tick()
    st = world.fleet.read()
    assert st["ticked"] > seen and st["instances"]["1"]["last_seen"] > seen
    assert world.starts(1) == ["queued"] and world.starts(2) == []
    assert len(world.kinds("watch")) == 1
    down = world.kinds("instance_down")  # the user is told which instance, once
    assert [e["instance"] for e in down] == [2] and "could not be read" in down[0]["error"]
    assert "could not be read" in next(i for i in world.fleet.overview()["instances"] if i["id"] == 2)["error"]
    world.spoil(2)
    world.tick()
    assert not world.fleet.read()["instances"]["2"].get("down")


def test_an_answer_nested_without_end_is_a_failed_look(world):
    machine = world.machines["2"]
    real = machine.answer
    machine.answer = lambda args, config: (0, b'{"x": ' + b"[" * 200000 + b"]" * 200000 + b"}", b"") \
        if args[0] == "snapshot" else real(args, config)
    snaps = world.tick()
    assert snaps["1"]["ok"] and not snaps["2"]["ok"] and "could not be read" in snaps["2"]["error"]


def test_an_answer_that_only_fails_while_it_is_recorded_stops_nobody(world, monkeypatch):
    """The second line of defence: whatever the check of the snapshot lets through."""
    real = world.fleet.observe

    def observe(st, inst, snap):
        if inst["id"] == 2 and snap.get("ok"):
            inst["gpu"] = "half done"
            raise TypeError("odd")
        return real(st, inst, snap)

    monkeypatch.setattr(world.fleet, "observe", observe)
    world.fleet.enqueue(job="queued", config={"steps": 10}, instance=2)
    snaps = world.tick()
    st = world.fleet.read()
    assert st["ticked"] and st["instances"]["1"]["last_seen"] and st["instances"]["2"]["gpu"] != "half done"
    assert not snaps["2"]["ok"] and st["instances"]["2"]["down"] and world.starts(2) == []


@pytest.mark.parametrize("value", ["soon", [1], {"a": 1}, NAN, INF, HUGE], ids=kind)
def test_a_wrong_number_is_left_out_and_the_last_good_one_stays(world, value):
    machine = world.machines["2"]
    machine.run("a", step=10, best=50.0, best_step=80, modified=999_000)
    world.tick()
    fields = ("step", "total", "avg_loss", "elapsed", "best", "best_step", "modified")

    def change(s):
        s["jobs"][0].update({k: value for k in fields})
        s["job"].update({k: value for k in (*fields, "loss", "lr", "eta", "step_time", "probes_count")})
        s["gpus"][0]["temperature"] = s["disk_free_gb"] = s["booted"] = value
        s["series"]["losses"] = [[1, 0.5], [2, value], value]
    world.spoil(2, change)
    snaps = world.tick()
    assert snaps["1"]["ok"] and snaps["2"]["ok"]
    rec = world.fleet.find_run("a")
    assert [rec[k] for k in fields] == [10, 100, 0.3, 10.0, 50.0, 80, 999_000]
    assert rec["losses"] == [[1, 0.5]]
    json.dumps(rec, allow_nan=False)
    json.dumps(world.fleet.overview(), allow_nan=False)


def test_a_run_id_too_long_for_a_file_name_is_left_out(world):
    world.machines["2"].run("a", run_id="r" * 5000)
    world.machines["1"].run("b")
    world.tick()
    assert [r["job"] for r in world.fleet.runs()] == ["b"]


def test_a_fetched_record_with_odd_parts_does_not_spoil_the_run(world):
    machine = world.machines["2"]
    real = machine.answer
    odd = {"config": ["x"], "status": {"step": INF, "total": "x", "likeness": "x", "loss": 0.25},
           "probes": ["x", {"step": 5}], "losses": "x"}
    machine.answer = lambda args, config: (0, odd, b"") if args[0] == "record" else real(args, config)
    machine.run("a")
    world.tick()
    world.tick()
    rec = world.fleet.find_run("a")
    assert rec["fill"] is False and rec["config"] == {} and rec["step"] == 0 and rec["total"] == 100
    json.dumps(rec, allow_nan=False)


def test_an_infinite_setting_of_a_run_is_kept(world):
    """hull_clip: .inf is a setting like any other: Continue and Queue again need it as it was."""
    machine = world.machines["2"]
    real = machine.answer

    def answer(args, config):
        code, out, err = real(args, config)
        if args[0] == "record":
            out = {**out, "config": {"hull_clip": INF, "steps": 100}}
        return code, out, err
    machine.answer = answer
    machine.run("a")
    world.tick()
    assert world.fleet.find_run("a")["config"] == {"hull_clip": INF, "steps": 100}


# ---------------------------------------------------------------- records already spoiled on disk (api2-1)


@pytest.mark.parametrize("value", ["yesterday", [1], {"a": 1}, NAN, INF, HUGE], ids=kind)
def test_a_spoiled_record_does_not_stop_the_fleet(world, value):
    for iid in ("1", "2"):
        world.machines[iid].run("a")
    world.tick()
    rec = world.fleet.runs(instance=2)[0]
    rec.update(modified=value, step=value, elapsed=value, cost=value)
    if value != "yesterday":
        rec.update(error=value, config=[1], last_probe=[1])
    world.fleet._write_json(world.fleet.run_path(rec["key"]), rec)
    fleet = world.new_fleet(world.fleet.home.parent)  # (the next start of the app)
    assert len(fleet.runs()) == 2 and "modified" not in fleet.load_run(rec["key"])
    world.machines["2"].jobs["a"]["modified"] = 5
    world.tick()
    assert world.fleet.load_run(rec["key"])["modified"] == 5
    json.dumps(world.fleet.load_run(rec["key"]), allow_nan=False)
    world.fleet.remove_instance(2)
    assert "2" not in world.fleet.read()["instances"]


# ---------------------------------------------------------------- a record that is held for a moment (vast2-3)


def labelled(world, state="running"):
    machine = world.machines["1"]
    machine.run("a")
    world.tick()
    if state == "done":
        machine.finish()
        world.tick()
    rec = world.fleet.find_run("a")
    world.fleet.update_run(rec["key"], lambda r: r.update(label="keep", group="g1", download={"loras": "off"},
                                                          final_pull=False, fill=False))
    return rec["key"]


@pytest.mark.parametrize("state", ["running", "done"])
def test_a_record_that_cannot_be_opened_for_one_look_is_left_as_it_is(world, monkeypatch, state):
    key = labelled(world, state)
    before, events = record_text(world, key), world.kinds()
    path, held = world.fleet.run_path(key), [True]
    for name in ("read_text", "read_bytes"):
        real = getattr(Path, name)

        def read(self, *a, _real=real, **kw):
            if held[0] and self == path:
                raise PermissionError(13, "in use", str(self))
            return _real(self, *a, **kw)
        monkeypatch.setattr(Path, name, read)
    world.tick()
    held[0] = False
    assert record_text(world, key) == before and world.kinds() == events
    world.machines["1"].jobs["a"]["avg_loss"] = 0.125
    world.tick()
    rec = world.fleet.load_run(key)
    assert (rec["label"], rec["group"], rec["download"], rec["avg_loss"]) == ("keep", "g1", {"loras": "off"}, 0.125)
    assert world.kinds() == events


def test_a_damaged_record_is_kept_aside_and_made_again(world):
    key = labelled(world)
    world.fleet.run_path(key).write_text('{"key": "1-a', encoding="utf-8")
    world.tick()
    assert world.fleet.load_run(key)["job"] == "a"
    kept = [p for p in world.fleet.runs_dir.iterdir() if ".json.corrupt-" in p.name]
    assert [p.read_text(encoding="utf-8") for p in kept] == ['{"key": "1-a']
    assert len(world.fleet.runs()) == 1


# ---------------------------------------------------------------- the Fleet's routes (api2-4, api2-6)


@pytest.fixture
def fleet_client(world):
    ui = SimpleNamespace(hooks=Hooks(fleet=lambda: world.fleet), draft=lambda: None)
    return TestClient(make_app(ui), base_url=BASE, client=HERE)


@pytest.mark.parametrize("value", [NAN, INF, HUGE, "x"], ids=kind)
def test_the_fleet_runs_list_answers_with_an_odd_number_in_a_record(world, fleet_client, monkeypatch, value):
    world.machines["1"].run("a")
    world.machines["2"].run("b")
    world.tick()
    fields = ("step", "total", "avg_loss", "best", "best_step", "elapsed", "cost", "ended", "error")
    odd = {k: value if k != "error" or value != "x" else 5 for k in fields}
    real = world.fleet.run_line
    monkeypatch.setattr(world.fleet, "run_line", lambda rec: {**real(rec), **(odd if rec["job"] == "a" else {})})
    r = fleet_client.get("/api/v1/fleet/runs")
    assert r.status_code == 200
    rows = {row["job"]: row for row in r.json()["runs"]}
    assert rows["b"]["total"] == 100 and not set(fields) & set(rows["a"])


def test_the_fleet_runs_list_answers_after_nan_from_an_instance(world, fleet_client):
    world.machines["1"].run("a")
    world.spoil(1, lambda s: s["jobs"][0].update(avg_loss=NAN, step=INF))
    world.tick()
    world.fleet.update_run(world.fleet.find_run("a")["key"], lambda r: r.update(config={"learning_rate": INF}))
    assert [r["job"] for r in fleet_client.get("/api/v1/fleet/runs").json()["runs"]] == ["a"]


@pytest.mark.parametrize("change", [{"queue": "x"}, {"trainer": "x"}, {"job": "x"}])
def test_the_fleet_queue_answers_with_a_bad_snapshot_already_saved(world, fleet_client, change):
    world.tick()
    snaps = json.loads(world.fleet.snaps_file.read_text(encoding="utf-8"))
    snaps["2"].update(change)
    world.fleet.snaps_file.write_text(json.dumps(snaps), encoding="utf-8")
    r = fleet_client.get("/api/v1/fleet/queue")
    assert r.status_code == 200
    assert {i["id"]: i["state"] for i in r.json()["instances"]} == {1: "idle", 2: "unreachable"}


# ---------------------------------------------------------------- the Runs list and a run's page (api2-2, api2-7)


@pytest.fixture
def app_world(tmp_path, monkeypatch):
    root = tmp_path / "demo"
    for k, v in demo_runs.env_for(root).items():
        monkeypatch.setenv(k, v)
    info = demo_runs.build(root)
    hooks = demo_runs.make_hooks(root, info, patch=monkeypatch, fleet=True)
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set(), timing=live.Timing())
    client = TestClient(app, base_url=BASE, client=HERE)
    return SimpleNamespace(ui=ui, fleet=hooks.fleet(), live=info["fleet"]["live"],
                           get=lambda path: client.get("/api/v1" + path))


@pytest.mark.parametrize("value", [INF, HUGE, NAN, "x"], ids=kind)
def test_the_runs_list_answers_with_an_odd_number_in_a_history_record(app_world, value):
    root = Path(app_world.ui.resolver.history_root())
    path = next(p for p in sorted(root.glob("*.json")) if "probes" in json.loads(p.read_text(encoding="utf-8")))
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec.update(step=value, total=value, updated=value)
    if value != "x":
        rec["started"] = value
    rec["probes"]["combined"] = [[value, 60.0]]
    path.write_text(json.dumps(rec), encoding="utf-8")
    r = app_world.get("/runs")
    assert r.status_code == 200
    row = next(x for x in r.json()["runs"] if x["id"] == f"history:{rec['id']}")
    json.dumps(row, allow_nan=False)


def test_infinity_from_an_instance_reaches_neither_the_history_nor_the_runs_list(tmp_path, world, app_world):
    probes = [{"step": n, "face_ema": 60.0, "combined_ema": 60.0} for n in (50, 100, 150)]
    machine = world.machines["1"]
    machine.run("a", step=INF)  # (its snapshot, and the record fetched from it)
    world.spoil(1, lambda s: s["series"].update(probes=probes))
    world.tick()
    machine.finish("error")
    world.tick()
    root = Path(app_world.ui.resolver.history_root())
    key = world.fleet.find_run("a")["key"]
    for path in world.fleet.runs_dir.glob("*.json"):  # (with its probe rows, or the import has nothing to keep)
        world.fleet.update_run(path.stem, lambda r: r.update(probes=probes))
    assert history.import_fleet_runs(world.fleet.runs_dir, root) == 1
    r = app_world.get("/runs")
    assert r.status_code == 200 and any(x["job"] == "a" for x in r.json()["runs"])
    assert app_world.get(f"/runs/history:vast-{key}").status_code == 200


@pytest.mark.parametrize("value", [INF, NAN, HUGE], ids=kind)
def test_a_remote_runs_page_shows_an_odd_number_as_unknown(app_world, monkeypatch, value):
    key = app_world.live.split(":", 1)[1]
    fields = ("step", "total", "best_step", "loss", "avg_loss", "eta", "elapsed", "best", "cost", "lr")
    real = app_world.fleet.load_run(key)
    odd = {**real, **{k: value for k in fields}}
    monkeypatch.setattr(app_world.fleet, "load_run", lambda k: dict(odd) if k == key else None)
    monkeypatch.setattr(app_world.fleet, "runs", lambda **kw: [dict(odd)])
    app_world.ui.relay.forget_read()
    r = app_world.get(f"/runs/{app_world.live}/status")
    assert r.status_code == 200
    summary = r.json()["remote"]["summary"]
    whole = fields[:3] if value == HUGE else ()  # (a whole number may be any size)
    assert not any(summary[k] for k in fields if k not in whole)
    assert app_world.get("/runs").status_code == 200


def test_the_number_helpers_take_anything():
    for value in (INF, -INF, NAN, HUGE, "x", None, [1], True):
        assert remoterun._num(value) is None and runlist._num(value) is None
    for value in (INF, NAN, "x", None, [1]):
        assert remoterun._int(value) is None and runlist._int(value) is None
