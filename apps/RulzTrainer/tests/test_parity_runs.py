"""Parity release 4.105.0, slices C and D: Queue again on the Fleet (POST /api/v1/runs/queue-again/plan and /fleet, GET
/runs/queue-again/targets) and Import old runs (POST /api/v1/runs/import-old and its jobs), in rulztrainer/app/runactions.py.
The classic functions come through Hooks.classic (webui's own again_runs / again_variant / parse_again_seeds /
again_summary for the Fleet routes; fakes for the history importer), the Fleet is a fake that records its calls (no ssh,
no network, no GPU, nothing under ~/.rulz_vast), every folder is in tmp_path."""
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import APIRouter, Depends, FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))

import rulz_fleet  # noqa: E402
import webui  # noqa: E402

from rulztrainer.app import api, runactions, security  # noqa: E402
from rulztrainer.app.security import ApiError  # noqa: E402
from rulztrainer.app.state import Hooks  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
TOKEN = "page-token"
HEAD = {security.TOKEN_HEADER: TOKEN}
PART = "only some of its settings were recorded"


class FakeFleet:
    """The Fleet calls Queue again makes: read, plan, enqueue (rulz_fleet.check_entries and uploads_of are replaced)."""

    def __init__(self):
        self.calls: list = []
        self.instances = {"1": {"enabled": True}}
        self.waiting: list[dict] = []
        self.active: list[dict] = []
        self.enqueued: list[list[dict]] = []
        self.refuse_plan: dict[str, str] = {}
        self.refuse_enqueue: dict[str, str] = {}
        self.uploads: dict[str, list[dict]] = {}  # job -> what its entries would upload
        self.n = 0

    def read(self):
        return {"instances": dict(self.instances), "queue": {"waiting": list(self.waiting), "active": list(self.active)}}

    def plan(self, job, config, **kw):
        self.calls.append(("plan", job, dict(kw)))
        if job in self.refuse_plan:
            raise rulz_fleet.Refused(self.refuse_plan[job])
        self.n += 1
        return [{"id": f"e{self.n}", "job": job, "config": dict(config), "instance": None}]

    def enqueue(self, job="", config=None, entries=None, **options):
        self.calls.append(("enqueue", [e["job"] for e in entries]))
        for e in entries:
            if e["job"] in self.refuse_enqueue:
                raise rulz_fleet.Refused(self.refuse_enqueue[e["job"]])
        self.enqueued.append(entries)
        self.waiting += entries
        return entries


class FakeHistory:
    """webui.history's two importers; import_jobs notes whether the lock was held while it ran."""

    def __init__(self, lock):
        self.lock, self.calls = lock, []
        self.local, self.fleet = 0, 0
        self.fail_jobs = None
        self.fail_fleet = None

    def unhide_folders(self):  # (4.136.1: Import old runs by hand empties the list of removed job folders first)
        self.calls.append(("unhide", self.lock.locked()))
        return 0

    def import_jobs(self):
        self.calls.append(("jobs", self.lock.locked()))
        if self.fail_jobs:
            raise self.fail_jobs
        return self.local

    def import_fleet_runs(self):
        self.calls.append(("fleet", self.lock.locked()))
        if self.fail_fleet:
            raise self.fail_fleet
        return self.fleet


class FakeResolver:
    def __init__(self, recs):
        self.recs = {r["id"]: r for r in recs}

    def resolve(self, rid):
        rec = self.recs.get(rid.split(":", 1)[1]) if rid.startswith("history:") else None
        return SimpleNamespace(record=rec) if rec else None

    def refuses(self, rid):
        return False

    def history_index(self):
        return SimpleNamespace(records=list(self.recs.values()))


def full(job, out, **kw):
    return TrainConfig(**{"job_name": job, "output_dir": str(out), "seed": 42, **kw}).to_dict()


def record(tmp, rid, job, complete=True, **kw):
    rec = {"id": rid, "job": job, "label": job.title(), "job_dir": str(tmp / "gone" / rid), "started": 1000.0,
           "updated": 1000.0, "state": "finished", "identity": {}, "probes": {}, "config": {"job_name": job}}
    if complete:
        rec["config_all"] = full(job, tmp / "out")
    rec.update(kw)
    return rec


def make_world(tmp_path, monkeypatch, with_fleet=True):
    fleet = FakeFleet() if with_fleet else None
    lock = threading.Lock()
    history = FakeHistory(lock)
    table = {"parse_again_seeds": webui.parse_again_seeds, "again_runs": webui.again_runs,
             "again_variant": webui.again_variant, "again_summary": webui.again_summary,
             "busy_job_names": lambda: set(), "_history_importing": lock, "history": history}
    hooks = Hooks(fleet=(lambda: fleet) if fleet is not None else None, classic=table.get)
    recs = [record(tmp_path, "alice-1", "alice"), record(tmp_path, "bob-1", "bob"),
            record(tmp_path, "part-1", "part", complete=False)]
    ui = SimpleNamespace(hooks=hooks, resolver=FakeResolver(recs), lister=None)
    app = FastAPI()
    app.add_exception_handler(ApiError, api.api_error_handler)

    def need_token(request: Request):
        if request.method not in security.SAFE_METHODS and request.headers.get(security.TOKEN_HEADER) != TOKEN:
            raise ApiError(401, "token", "This page's token is missing or no longer valid: reload the page.")

    router = APIRouter(prefix="/api/v1", dependencies=[Depends(need_token)])
    runactions.register(router, ui, json_body=api.json_body, no_store=api.NO_STORE)
    app.include_router(router)
    checked: list = []

    def check_entries(f, entries):
        checked.append([e["job"] for e in entries])
        if world.check_fail and entries[0]["job"] in world.check_fail:
            raise world.check_fail[entries[0]["job"]]
        return []

    def uploads_of(entries, push=()):
        return [dict(u) for e in entries for u in fleet.uploads.get(e["job"], [])]

    monkeypatch.setattr(rulz_fleet, "check_entries", check_entries)
    monkeypatch.setattr(rulz_fleet, "uploads_of", uploads_of)
    monkeypatch.setattr(runactions, "_spawn", lambda fn: fn())
    world = SimpleNamespace(fleet=fleet, lock=lock, history=history, hooks=hooks, ui=ui, checked=checked,
                            check_fail={}, client=TestClient(app, base_url=BASE, client=HERE), app=app)
    return world


@pytest.fixture
def world(tmp_path, monkeypatch):
    return make_world(tmp_path, monkeypatch)


_keys = iter(range(1, 10_000))


def plan(w, ids=("history:alice-1",), seeds="", experiment="", headers=None):
    return w.client.post("/api/v1/runs/queue-again/plan", json={"ids": list(ids), "seeds": seeds, "experiment": experiment},
                         headers=headers or HEAD)


def commit(w, p, confirm=False, key=None, **extra):
    body = {"plan": p["plan"], "start_key": key or f"press-{next(_keys):06d}", **extra}
    if confirm:
        body.update(confirm_uploads=True, uploads_hash=p["uploads_hash"])
    return w.client.post("/api/v1/runs/queue-again/fleet", json=body, headers=HEAD)


def up(path, size, kind="file"):
    return {"path": path, "size": size, "kind": kind}


# ---------------------------------------------------------------- the choice

def test_targets_offer_the_fleet_only_when_it_has_instances(world):
    r = world.client.get("/api/v1/runs/queue-again/targets")
    assert r.status_code == 200 and r.json() == {"fleet": True, "local": True}
    world.fleet.instances.clear()
    assert world.client.get("/api/v1/runs/queue-again/targets").json()["fleet"] is False


def test_targets_without_a_fleet_or_from_another_device(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch, with_fleet=False)
    assert w.client.get("/api/v1/runs/queue-again/targets").json() == {"fleet": False, "local": True}
    far = w.client.get("/api/v1/runs/queue-again/targets", headers={security.PROXY_HEADERS[0]: "100.64.0.9"})
    assert far.json() == {"fleet": False, "local": False}


# ---------------------------------------------------------------- the plan

def test_a_plan_makes_every_run_and_seed_and_queues_and_writes_nothing(world):
    r = plan(world, ["history:alice-1", "history:bob-1"], "1-2", " exp ")
    assert r.status_code == 200, r.text
    p = r.json()
    assert p["plan"] and p["needs_confirm"] is False and p["uploads_hash"] and p["refused"] == []
    assert [x["job"] for x in p["runs"]] == ["alice_s1", "alice_s2", "bob_s1", "bob_s2"]
    assert [x["id"] for x in p["runs"]] == ["history:alice-1"] * 2 + ["history:bob-1"] * 2
    assert all(x["uploads"] == [] and x["upload_text"] == "" for x in p["runs"])
    calls = [c for c in world.fleet.calls if c[0] == "plan"]
    assert [c[1] for c in calls] == ["alice_s1", "alice_s2", "bob_s1", "bob_s2"]
    assert all(c[2] == {"local": "refuse", "take_known": True} for c in calls)  # (a past run's paths of this PC refused)
    assert world.fleet.enqueued == [] and world.checked == []


def test_the_experiment_tags_ride_in_the_planned_configs(world, monkeypatch):
    seen = []
    real = world.fleet.plan
    world.fleet.plan = lambda job, config, **kw: (seen.append(dict(config)), real(job, config, **kw))[1]
    assert plan(world, ["history:alice-1"], "5", "my-exp").status_code == 200
    assert seen[0]["experiment"] == "my-exp" and seen[0]["experiment_arm"] and seen[0]["seed"] == 5


def test_a_plan_lists_each_upload_with_its_size_and_counts_a_shared_one_once(world):
    world.fleet.uploads = {"alice_s1": [up("D:/data/a", 3_000_000, "folder"), up("D:/m/x.safetensors", 1_000_000)],
                           "bob_s1": [up("D:/data/a", 3_000_000, "folder")]}
    p = plan(world, ["history:alice-1", "history:bob-1"], "1").json()
    assert p["needs_confirm"] is True
    assert p["runs"][0]["uploads"] == [up("D:/data/a", 3_000_000, "folder"), up("D:/m/x.safetensors", 1_000_000)]
    assert p["runs"][0]["upload_text"].startswith("2 items, ") and p["runs"][1]["upload_text"].startswith("1 item, ")
    assert p["upload_bytes"] == 4_000_000 and p["upload_text"].startswith("2 items, ")


def test_the_plan_says_which_runs_are_refused_and_why_and_still_plans_the_rest(world):
    world.fleet.refuse_plan = {"bob": "its settings name a path of this PC (D:/x)"}
    r = plan(world, ["history:alice-1", "history:bob-1", "history:part-1", "history:nope"])
    assert r.status_code == 200, r.text
    p = r.json()
    assert [x["job"] for x in p["runs"]] == ["alice"]
    got = {x["id"]: x["message"] for x in p["refused"]}
    assert got["history:nope"] == "history:nope: No such run."
    assert PART in got["history:part-1"] and got["history:part-1"].startswith("Part")
    assert got["history:bob-1"].startswith("Bob (bob): ") and "path of this PC" in got["history:bob-1"]


def test_a_plan_of_runs_that_are_all_refused_has_nothing_to_commit(world):
    p = plan(world, ["history:part-1"]).json()
    assert p["plan"] is None and p["uploads_hash"] is None and p["runs"] == [] and len(p["refused"]) == 1


def test_a_second_run_of_a_name_gets_the_next_free_one_as_in_the_classic_loop(world):
    p = plan(world, ["history:alice-1", "history:alice-1"]).json()  # (one run ticked twice is one run)
    assert [x["job"] for x in p["runs"]] == ["alice"]
    world.fleet.waiting = [{"id": "w1", "job": "alice"}]  # (a name the Fleet queue holds is busy)
    p2 = plan(world, ["history:alice-1"]).json()
    assert p2["runs"][0]["job"] != "alice"


def test_bad_bodies_and_seeds_are_400_and_a_missing_fleet_is_503(world, tmp_path, monkeypatch):
    assert plan(world, ["history:alice-1"], "abc").status_code == 400
    r = plan(world, ["history:alice-1"], "4-1")
    assert r.status_code == 400 and r.json()["error"] == "bad_request"
    assert plan(world, []).json()["message"] == "Tick the runs to queue again."
    assert world.client.post("/api/v1/runs/queue-again/plan", json={"ids": "x"}, headers=HEAD).status_code == 400
    assert world.client.post("/api/v1/runs/queue-again/plan", json={"ids": ["a"], "more": 1}, headers=HEAD).status_code == 400
    assert world.client.post("/api/v1/runs/queue-again/plan", json={"ids": ["history:alice-1"]}).status_code == 401
    assert world.fleet.calls == []
    w = make_world(tmp_path, monkeypatch, with_fleet=False)
    assert plan(w).status_code == 503


def test_a_missing_classic_function_is_503_not_a_crash(world):
    world.hooks.classic = {}.get
    assert plan(world).status_code == 503
    world.hooks.classic = None
    assert plan(world).status_code == 503


def test_planning_is_this_pc_only(world):
    for h in security.PROXY_HEADERS:
        r = plan(world, headers={**HEAD, h: "100.64.0.9"})
        assert r.status_code == 403 and r.json()["error"] == "local_only"
    far = TestClient(world.app, base_url=BASE, client=("203.0.113.50", 50000))
    assert far.post("/api/v1/runs/queue-again/plan", json={"ids": ["history:alice-1"]}, headers=HEAD).status_code == 403
    assert world.fleet.calls == []
    assert ("POST", "/api/v1/runs/queue-again/plan") in security.LOCAL_ONLY_ROUTES
    assert ("POST", "/api/v1/runs/queue-again/fleet") in security.LOCAL_ONLY_ROUTES
    assert ("POST", "/api/v1/runs/import-old") in security.LOCAL_ONLY_ROUTES


# ---------------------------------------------------------------- the commit

def test_the_commit_queues_exactly_the_planned_entries_after_the_checks(world):
    p = plan(world, ["history:alice-1", "history:bob-1"], "1-2").json()
    planned = [e for c in world.fleet.calls if c[0] == "plan" for e in [c[1]]]
    r = commit(world, p)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["queued"] == 4 and out["refused"] == [] and out["message"] == "Queued 4 runs in the Fleet queue."
    assert world.checked == [[j] for j in planned] and [e[0]["job"] for e in world.fleet.enqueued] == planned
    assert [e[0]["id"] for e in world.fleet.enqueued] == ["e1", "e2", "e3", "e4"]  # (the planned entries, never planned again)
    assert [c for c in world.fleet.calls if c[0] == "plan"] == [("plan", j, {"local": "refuse", "take_known": True}) for j in planned]


def test_uploads_need_the_confirm_and_the_plans_hash(world):
    world.fleet.uploads = {"alice": [up("D:/data/a", 5, "folder")]}
    p = plan(world).json()
    assert p["needs_confirm"] is True
    for extra in ({}, {"confirm_uploads": True}, {"uploads_hash": p["uploads_hash"]}, {"confirm_uploads": False, "uploads_hash": p["uploads_hash"]}):
        r = commit(world, p, **extra)
        assert r.status_code == 409 and r.json()["error"] == "confirm_uploads", extra
    r = commit(world, p, confirm_uploads=True, uploads_hash="0" * 64)
    assert r.status_code == 409 and r.json()["error"] == "plan_changed"
    assert world.fleet.enqueued == [] and world.checked == []
    assert commit(world, p, confirm=True).status_code == 200  # (the refusals left the plan in place)
    assert len(world.fleet.enqueued) == 1


def test_a_plan_is_used_once(world):
    p = plan(world).json()
    assert commit(world, p).status_code == 200
    r = commit(world, p)
    assert r.status_code == 409 and r.json()["error"] == "plan_gone"
    assert len(world.fleet.enqueued) == 1
    assert commit(world, {"plan": "nothing", "uploads_hash": ""}).json()["error"] == "plan_gone"


def test_the_same_start_key_gets_the_first_answer_and_queues_once(world):
    p = plan(world).json()
    first = commit(world, p, key="press-000001")
    again = commit(world, p, key="press-000001")
    assert first.status_code == 200 and again.status_code == 200
    assert again.json() == {**first.json(), "repeat": True}
    assert len(world.fleet.enqueued) == 1
    other = commit(world, {**p, "plan": "other"}, key="press-000001")  # (the same key for something else)
    assert other.status_code == 409 and other.json()["error"] == "start_key_reused"


def test_files_that_changed_since_the_plan_refuse_the_commit_and_the_plan_is_gone(world):
    world.fleet.uploads = {"alice": [up("D:/data/a", 5, "folder")]}
    p = plan(world).json()
    world.fleet.uploads = {"alice": [up("D:/data/a", 6, "folder")]}  # (the folder grew after the person looked)
    r = commit(world, p, confirm=True)
    assert r.status_code == 409 and r.json()["error"] == "plan_changed"
    assert world.fleet.enqueued == [] and world.checked == []
    assert commit(world, p, confirm=True).json()["error"] == "plan_gone"


def test_a_real_file_that_grew_or_vanished_after_the_plan_refuses_the_commit(tmp_path, monkeypatch):
    real_uploads_of = rulz_fleet.uploads_of  # (before make_world replaces it)
    for change in ("grow", "vanish"):
        w = make_world(tmp_path, monkeypatch)
        f = tmp_path / f"data-{change}.bin"
        f.write_bytes(b"x" * 10)
        orig_plan = w.fleet.plan

        def plan_with_files(job, config, _f=f, _o=orig_plan, **kw):
            entries = _o(job, config, **kw)
            for e in entries:  # the size is recorded here, at plan time, as the real Fleet does
                e["files"] = [{"path": str(_f), "size": _f.stat().st_size, "kind": "file"}]
            return entries

        w.fleet.plan = plan_with_files
        monkeypatch.setattr(rulz_fleet, "uploads_of", real_uploads_of)  # the real one: echoes the recorded size
        p = plan(w).json()
        assert p["plan"] and p["uploads_hash"]
        if change == "grow":
            f.write_bytes(b"x" * 25)
        else:
            f.unlink()
        r = commit(w, p, confirm=True)
        assert r.status_code == 409 and r.json()["error"] == "plan_changed"
        assert w.fleet.enqueued == []


def test_an_unreadable_file_after_the_plan_is_a_changed_plan_not_a_silent_upload(world, monkeypatch):
    world.fleet.uploads = {"alice": [up("D:/data/a", 5)]}
    p = plan(world).json()

    def broken(entries, push=()):
        raise OSError("gone")

    monkeypatch.setattr(rulz_fleet, "uploads_of", broken)
    assert commit(world, p, confirm=True).json()["error"] == "plan_changed"
    assert world.fleet.enqueued == []


def test_a_run_the_instance_refuses_does_not_stop_the_others_and_is_reported(world):
    p = plan(world, ["history:alice-1", "history:bob-1", "history:part-1"]).json()
    world.check_fail = {"bob": rulz_fleet.Refused("The model folder does not exist on the instance.")}
    r = commit(world, p)
    assert r.status_code == 200
    out = r.json()
    assert out["queued"] == 1 and [e[0]["job"] for e in world.fleet.enqueued] == ["alice"]
    msgs = {x["id"]: x["message"] for x in out["refused"]}
    assert msgs["history:part-1"].startswith("Part") and PART in msgs["history:part-1"]  # (the plan's refusal rides along)
    assert msgs["history:bob-1"] == "Bob (bob): The model folder does not exist on the instance."
    assert out["message"].startswith("Queued 1 run in the Fleet queue. 2 not queued: ")


def test_an_unreachable_instance_is_a_refused_run_with_its_address_taken_out(world):
    p = plan(world).json()
    world.check_fail = {"alice": rulz_fleet.remote.Unreachable("ssh to https://203.0.113.9:42000/?token=abcdef0123456789 failed")}
    out = commit(world, p).json()
    assert out["queued"] == 0
    text = out["refused"][0]["message"]
    assert text.startswith("Alice (alice): ") and "203.0.113.9" not in text and "abcdef0123456789" not in text


def test_a_name_the_queue_took_meanwhile_is_a_refused_run(world):
    p = plan(world, ["history:alice-1", "history:bob-1"]).json()
    world.fleet.refuse_enqueue = {"alice": "Already queued: alice"}
    out = commit(world, p).json()
    assert out["queued"] == 1 and out["refused"][0]["message"] == "Alice (alice): Already queued: alice"


def test_commit_bodies_and_this_pc_only(world):
    p = plan(world).json()
    url = "/api/v1/runs/queue-again/fleet"
    assert world.client.post(url, json={"plan": p["plan"]}, headers=HEAD).status_code == 400  # (no start_key)
    assert world.client.post(url, json={"plan": p["plan"], "start_key": "press-000099", "x": 1}, headers=HEAD).status_code == 400
    assert world.client.post(url, json={"start_key": "press-000099"}, headers=HEAD).status_code == 400
    assert world.client.post(url, json={"plan": p["plan"], "start_key": "press-000099"}).status_code == 401
    for h in security.PROXY_HEADERS:
        r = world.client.post(url, json={"plan": p["plan"], "start_key": "press-000099"}, headers={**HEAD, h: "100.64.0.9"})
        assert r.status_code == 403 and r.json()["error"] == "local_only"
    assert world.fleet.enqueued == [] and world.checked == []
    assert commit(world, p).status_code == 200  # (none of those used the plan up)


def test_an_old_plan_is_dropped_and_the_store_is_bounded():
    store = runactions.FleetPlans(cap=2, keep_for=1.0, clock=lambda: 1000.0)
    pid, digest = store.put([{"job": "j", "entries": [{"id": "e1"}], "uploads": []}], [])
    assert store.get(pid) is not None and len(digest) == 64
    store.clock = lambda: 5000.0
    assert store.get(pid) is None  # (it waited too long)
    store.clock = lambda: 6000.0
    ids = [store.put([{"job": f"j{i}", "entries": [], "uploads": []}], [])[0] for i in range(3)]
    assert store.get(ids[0]) is None and store.get(ids[1]) is not None and store.get(ids[2]) is not None


# ---------------------------------------------------------------- Import old runs

def test_import_old_runs_in_the_background_under_the_shared_lock(world):
    world.history.local, world.history.fleet = 3, 2
    r = world.client.post("/api/v1/runs/import-old", headers=HEAD)
    assert r.status_code == 202, r.text
    job = r.json()["job"]
    assert job["state"] == "done" and job["result"] == {"local": 3, "fleet": 2}
    assert job["message"] == "Imported 3 earlier run(s) from the output folder and 2 from vast.ai"
    # (the lock is held for the import, not for the sync; the removed job folders count again before the import reads)
    assert world.history.calls == [("unhide", True), ("jobs", True), ("fleet", False)]
    assert not world.lock.locked()
    assert world.client.get(f"/api/v1/runs/import-old/jobs/{job['id']}").json()["job"] == job
    listing = world.client.get("/api/v1/runs/import-old/jobs").json()
    assert listing == {"busy": False, "jobs": [job]}


def test_nothing_new_and_only_local_say_so(world):
    job = world.client.post("/api/v1/runs/import-old", headers=HEAD).json()["job"]
    assert job["result"] == {"local": 0, "fleet": 0} and job["message"].startswith("Nothing new to import: every job folder")
    world.history.local = 1
    job = world.client.post("/api/v1/runs/import-old", headers=HEAD).json()["job"]
    assert job["message"] == "Imported 1 earlier run(s) from the output folder"


def test_a_job_that_is_still_going_is_returned_instead_of_a_second_import(world, monkeypatch):
    later = []
    monkeypatch.setattr(runactions, "_spawn", later.append)  # (the thread has not run yet)
    first = world.client.post("/api/v1/runs/import-old", headers=HEAD)
    assert first.status_code == 202 and first.json()["job"]["state"] == "running"
    assert world.lock.locked() and world.client.get("/api/v1/runs/import-old/jobs").json()["busy"] is True
    second = world.client.post("/api/v1/runs/import-old", headers=HEAD)
    assert second.status_code == 202 and second.json()["job"]["id"] == first.json()["job"]["id"]
    assert len(later) == 1 and world.history.calls == []
    world.history.local = 2
    later[0]()  # (the job's thread runs)
    done = world.client.get(f"/api/v1/runs/import-old/jobs/{first.json()['job']['id']}").json()["job"]
    assert done["state"] == "done" and done["result"] == {"local": 2, "fleet": 0}
    assert not world.lock.locked()


def test_the_start_up_import_running_is_the_classic_busy_notice_and_nothing_starts(world):
    world.lock.acquire()  # (webui.start_history_import's thread holds it)
    try:
        r = world.client.post("/api/v1/runs/import-old", headers=HEAD)
        assert r.status_code == 200
        job = r.json()["job"]
        assert job["state"] == "busy" and job["id"] is None
        assert job["message"] == "The earlier runs are being imported already; they show up here when it is done."
        assert world.history.calls == []
        assert world.client.get("/api/v1/runs/import-old/jobs").json()["busy"] is True
    finally:
        world.lock.release()
    assert world.lock.locked() is False


def test_a_failed_import_releases_the_lock_and_says_so_without_a_traceback(world):
    world.history.fail_jobs = RuntimeError("disk gone at C:/x?token=abcdef0123456789")
    job = world.client.post("/api/v1/runs/import-old", headers=HEAD).json()["job"]
    assert job["state"] == "failed" and job["message"].startswith("The earlier runs could not be imported")
    assert "abcdef0123456789" not in job["message"]
    assert not world.lock.locked()
    world.history.fail_jobs = None
    assert world.client.post("/api/v1/runs/import-old", headers=HEAD).json()["job"]["state"] == "done"


def test_a_broken_fleet_sync_never_breaks_the_import(world):
    world.history.local = 1
    world.history.fail_fleet = ValueError("a bad record")
    job = world.client.post("/api/v1/runs/import-old", headers=HEAD).json()["job"]
    assert job["state"] == "done" and job["result"] == {"local": 1, "fleet": 0}


def test_import_is_this_pc_only_and_needs_the_classic_page(world, tmp_path, monkeypatch):
    for h in security.PROXY_HEADERS:
        r = world.client.post("/api/v1/runs/import-old", headers={**HEAD, h: "100.64.0.9"})
        assert r.status_code == 403 and r.json()["error"] == "local_only"
    assert world.client.post("/api/v1/runs/import-old").status_code == 401
    assert world.history.calls == []
    assert world.client.get("/api/v1/runs/import-old/jobs/none").status_code == 404
    world.hooks.classic = {}.get
    assert world.client.post("/api/v1/runs/import-old", headers=HEAD).status_code == 503
    assert world.client.get("/api/v1/runs/import-old/jobs").json() == {"busy": False, "jobs": []}


def test_a_start_failure_gives_the_lock_back(world, monkeypatch):
    def boom(fn):
        raise RuntimeError("no thread")

    monkeypatch.setattr(runactions, "_spawn", boom)
    with pytest.raises(RuntimeError):
        world.client.post("/api/v1/runs/import-old", headers=HEAD)
    assert not world.lock.locked()
