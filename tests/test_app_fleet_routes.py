"""Phase 6, slice S3: /api/v1/fleet/* (rulztrainer/app/fleetroutes.py), the Fleet queue and its automation, over a real
Fleet on the fake instances of test_vast_fleet.World (no ssh, no network, no GPU; the Fleet's folder, its downloads and
the history are in tmp_path, never ~/.rulz_vast). Each action is checked to call the Fleet method with the right
arguments, and the confirms, the start keys and the redaction are checked on the way."""
import itertools
import shutil
import sys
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
import rulz_remote as remote  # noqa: E402
from test_vast_fleet import RACE, World  # noqa: E402

from rulztrainer.app import api, fleetroutes, security  # noqa: E402
from rulztrainer.app.security import ApiError  # noqa: E402
from rulztrainer.app.state import Hooks  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
TOKEN = "page-token"
HEAD = {security.TOKEN_HEADER: TOKEN}
SECRET = "sk_" + "live_" + "0123456789abcdef" * 2  # a made-up key, split so secret scanners skip the test


class FakeDraft:
    """ui.draft(): config_checked(id, rev) as Draft answers it."""

    def __init__(self):
        self.config = {"steps": 100, "job_name": "mine"}
        self.id, self.rev = "d1", 3

    def config_checked(self, ident, rev):
        if (ident, rev) != (self.id, self.rev):
            return 409, {"error": "conflict"}
        return 200, SimpleNamespace(to_dict=lambda: dict(self.config), job_name=self.config.get("job_name", ""))


class FakeHelpers:
    """webui.render_helpers(): renderhelper_ctl.RenderHelpers without a process or a GPU."""

    def __init__(self):
        self.calls, self.on, self.refuse = [], set(), None
        self.gpus = [{"index": 0, "name": "RTX 5090", "total_gb": 32.0, "free_gb": 30.0},
                     {"index": 1, "name": "RTX 4090", "total_gb": 24.0, "free_gb": 20.0}]

    def cached_gpus(self):
        return list(self.gpus)

    def list_gpus(self, force=False):
        self.calls.append(("list_gpus", force))
        return list(self.gpus), ""

    def running(self, iid):
        return str(iid) in self.on

    def view(self, iid):
        on = str(iid) in self.on
        return {"running": on, "word": "Ready" if on else "Stopped", "icon": "check_circle", "level": "ok",
                "text": "", "gpu_name": "RTX 5090" if on else "", "gpus": []}

    def start(self, iid, gpus, model="", quant="", models_dir=""):
        self.calls.append(("start", str(iid), [g["index"] for g in gpus], model, quant))
        if self.refuse:
            from rulztrainer import renderhelper_ctl

            raise renderhelper_ctl.Refused(self.refuse)
        self.on.add(str(iid))
        return []

    def stop(self, iid, wait=10.0):
        self.calls.append(("stop", str(iid)))
        self.on.discard(str(iid))


def make_app(ui):
    app = FastAPI()
    app.add_exception_handler(ApiError, api.api_error_handler)

    def need_token(request: Request):  # (api.mount's rule: every method but GET and HEAD)
        if request.method not in security.SAFE_METHODS and request.headers.get(security.TOKEN_HEADER) != TOKEN:
            raise ApiError(401, "token", "This page's token is missing or no longer valid: reload the page.")

    router = APIRouter(prefix="/api/v1", dependencies=[Depends(need_token)])
    fleetroutes.register(router, ui, json_body=api.json_body, no_store=api.NO_STORE)
    app.include_router(router)
    app.state.router = router  # (the routes, as declared: newer FastAPI wraps an included router)
    return app


@pytest.fixture
def env(tmp_path, monkeypatch):
    world = World(tmp_path, 1, 2)
    assert str(world.fleet.home).startswith(str(tmp_path))  # (never the real ~/.rulz_vast)
    hooks = Hooks(fleet=lambda: world.fleet)
    helpers = FakeHelpers()
    hooks.render_helpers = lambda: helpers
    draft = FakeDraft()
    ui = SimpleNamespace(hooks=hooks, draft=lambda: draft)
    calls: list = []
    for name in ("queue_edit", "plan", "enqueue", "set_instance", "set_download", "add_watch", "remove_watch",
                 "pull_now", "forget_run", "delete_run"):
        real = getattr(world.fleet, name)

        def spy(*a, _real=real, _name=name, **k):
            calls.append((_name, a, k))
            return _real(*a, **k)

        monkeypatch.setattr(world.fleet, name, spy)
    real_check = rulz_fleet.check_entries

    def spy_check(fleet, entries):
        calls.append(("check_entries", (), {"jobs": [e["job"] for e in entries]}))
        return real_check(fleet, entries)

    monkeypatch.setattr(rulz_fleet, "check_entries", spy_check)
    binned: list = []

    def fake_bin(path):
        binned.append(Path(path))
        shutil.rmtree(path)
        return True

    monkeypatch.setattr(rulz_fleet, "move_to_recycle_bin", fake_bin)
    monkeypatch.setattr(fleetroutes, "_spawn", lambda fn: fn())  # (jobs run at once, in the request)
    reports: list = []

    def fake_report(folder):
        reports.append(Path(folder))
        out = Path(folder) / "report"
        out.mkdir(exist_ok=True)
        (out / "a_report.png").write_bytes(b"\x89PNG fake")
        (out / "a_report.pdf").write_bytes(b"%PDF fake")
        return {"image": out / "a_report.png", "pdf": out / "a_report.pdf"}

    monkeypatch.setattr(fleetroutes, "make_report", fake_report)
    client = TestClient(make_app(ui), base_url=BASE, client=HERE)
    return SimpleNamespace(world=world, fleet=world.fleet, hooks=hooks, ui=ui, helpers=helpers, draft=draft,
                           calls=calls, binned=binned, reports=reports, client=client, tmp=tmp_path)


_counter = itertools.count(1)


def new_key() -> str:
    return f"press-{next(_counter):06d}"


def get(env, path, **kw):
    return env.client.get("/api/v1" + path, **kw)


def post(env, path, body=None, key=True, method="POST"):
    body = {} if body is None else dict(body)
    if key is True:
        body["start_key"] = new_key()
    elif key:
        body["start_key"] = key
    return env.client.request(method, "/api/v1" + path, json=body, headers=HEAD)


def called(env, name):
    return [(a, k) for n, a, k in env.calls if n == name]


def finished_run(env, name="a", best=55.5):
    machine = env.world.machines["1"]
    machine.run(name)
    env.world.tick()
    machine.finish(best=best)
    env.world.tick()
    return env.fleet.find_run(name)


def downloaded_run(env, name="a"):
    rec = finished_run(env, name)
    env.fleet.pull_now(rec["key"], ["best"])
    env.calls.clear()
    return env.fleet.load_run(rec["key"])


@pytest.fixture
def lora(tmp_path):
    path = tmp_path / "Downloads" / "refusal.safetensors"
    path.parent.mkdir()
    path.write_bytes(b"lora weights")
    return path


def plan_add(env, source_body, confirm=False, **extra):
    r = post(env, "/fleet/queue/plan", source_body, key=False)
    assert r.status_code == 200, r.text
    plan = r.json()
    body = {"plan": plan["plan"], **extra}
    if confirm:
        body.update(confirm_uploads=True, uploads_hash=plan["uploads_hash"])
    return plan, post(env, "/fleet/queue/add", body)


# ---------------------------------------------------------------- the queue


def test_the_queue_lists_waiting_runs_per_instance_and_the_instances_that_take_them(env):
    env.fleet.queue_edit("pause")
    env.fleet.enqueue("free", {"steps": 5})
    env.fleet.enqueue("pinned", {"steps": 6}, instance=2)
    env.fleet.set_instance(1, accept=False)
    env.calls.clear()
    r = get(env, "/fleet/queue")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    q = r.json()
    assert q["paused"] is True and [e["job"] for e in q["waiting"]] == ["free", "pinned"]
    assert [e["position"] for e in q["waiting"]] == [1, 2]
    free, pinned = q["waiting"]
    assert q["by_instance"] == {"any": [free["id"]], "1": [], "2": [pinned["id"]]}
    assert {i["id"]: i["accept"] for i in q["instances"]} == {1: False, 2: True}
    assert called(env, "queue_edit") == []  # (a read changes nothing)


def test_pause_and_resume_call_the_fleet(env):
    assert post(env, "/fleet/queue/pause", key=False).json()["paused"] is True
    assert env.fleet.read()["queue"]["paused"] is True
    assert post(env, "/fleet/queue/resume", key=False).json()["paused"] is False
    assert [a for a, _ in called(env, "queue_edit")] == [("pause",), ("resume",)]


def test_clear_needs_the_confirm_and_the_count_the_person_saw(env):
    env.fleet.queue_edit("pause")
    env.fleet.enqueue("a", {"steps": 1})
    env.fleet.enqueue("b", {"steps": 1})
    env.calls.clear()
    assert post(env, "/fleet/queue/clear", {"expect": 2}).status_code == 400  # no confirm
    assert post(env, "/fleet/queue/clear", {"confirm": True}).status_code == 400  # no count
    stale = post(env, "/fleet/queue/clear", {"confirm": True, "expect": 3})
    assert stale.status_code == 409 and stale.json()["error"] == "changed"
    assert called(env, "queue_edit") == [] and len(env.fleet.read()["queue"]["waiting"]) == 2
    key = new_key()
    done = post(env, "/fleet/queue/clear", {"confirm": True, "expect": 2}, key=key)
    assert done.status_code == 200 and done.json()["cleared"] == 2 and done.json()["waiting"] == []
    assert called(env, "queue_edit") == [(("clear",), {})]
    env.fleet.enqueue("later", {"steps": 1})
    again = post(env, "/fleet/queue/clear", {"confirm": True, "expect": 2}, key=key)  # (a retry of the same press)
    assert again.status_code == 200 and again.json()["repeat"] is True
    assert [e["job"] for e in env.fleet.read()["queue"]["waiting"]] == ["later"]  # not cleared a second time


def test_an_entry_moves_and_leaves_once_per_press(env):
    env.fleet.queue_edit("pause")
    ids = [env.fleet.enqueue(n, {"steps": 1})[0]["id"] for n in ("a", "b", "c")]
    env.calls.clear()
    key = new_key()
    r = post(env, f"/fleet/queue/entries/{ids[2]}/move", {"delta": -2}, key=key)
    assert r.status_code == 200 and [e["job"] for e in r.json()["waiting"]] == ["c", "a", "b"]
    again = post(env, f"/fleet/queue/entries/{ids[2]}/move", {"delta": -2}, key=key)
    assert again.json()["repeat"] is True and [e["job"] for e in again.json()["waiting"]] == ["c", "a", "b"]
    assert called(env, "queue_edit") == [(("move", ids[2], -2), {})]  # (moved once, not twice)
    other = post(env, f"/fleet/queue/entries/{ids[2]}/move", {"delta": 1}, key=key)
    assert other.status_code == 409 and other.json()["error"] == "start_key_reused"
    assert post(env, f"/fleet/queue/entries/{ids[0]}/move", {"delta": 0}).status_code == 400
    assert post(env, f"/fleet/queue/entries/{ids[0]}/move", {"delta": True}).status_code == 400
    gone = post(env, f"/fleet/queue/entries/{ids[0]}/remove")
    assert gone.status_code == 200 and [e["job"] for e in gone.json()["waiting"]] == ["c", "b"]
    assert called(env, "queue_edit")[-1] == (("remove", ids[0]), {})
    missing = post(env, f"/fleet/queue/entries/{ids[0]}/remove", key="retry-key-000001")
    assert missing.status_code == 409 and missing.json()["error"] == "refused"
    assert post(env, "/fleet/queue/entries/..%2F..%2Fx/remove").status_code in (404, 405)
    assert post(env, "/fleet/queue/entries/bad id/remove").status_code == 404
    assert post(env, f"/fleet/queue/entries/{ids[1]}/remove", key=False).status_code == 400  # (a start key is needed)


# ---------------------------------------------------------------- adding a run: plan, confirm, queue


def test_a_past_runs_settings_are_planned_then_queued_pinned_to_an_instance(env):
    rec = finished_run(env)
    env.fleet.queue_edit("pause")
    env.calls.clear()
    plan = post(env, "/fleet/queue/plan", {"source": "run", "run": rec["key"], "job": "again", "instance": 2,
                                           "set": ["steps=300", "probe_every=50"]}, key=False).json()
    assert plan["needs_confirm"] is False and plan["uploads"] == [] and plan["upload_text"] == "0 items, 0 B in all"
    [entry] = plan["entries"]
    assert entry["job"] == "again" and entry["instance"] == 2 and entry["set"] == ["steps=300", "probe_every=50"]
    assert env.fleet.read()["queue"]["waiting"] == []  # (planning queued nothing)
    [(args, kwargs)] = called(env, "plan")
    assert args[0] == "again" and args[1] == rec["config"] and kwargs["local"] == "refuse"
    assert kwargs["instance"] == 2 and kwargs["take_known"] is True and kwargs["push"] == [] and kwargs["split"] == 0
    added = post(env, "/fleet/queue/add", {"plan": plan["plan"]})
    assert added.status_code == 200, added.text
    assert added.json()["queued"] == [entry["id"]] and [e["job"] for e in added.json()["waiting"]] == ["again"]
    [(_, k)] = called(env, "check_entries")
    assert k["jobs"] == ["again"]
    [(args, kwargs)] = called(env, "enqueue")
    assert [e["id"] for e in kwargs["entries"]] == [entry["id"]]  # (exactly the planned entries)
    assert env.fleet.read()["queue"]["waiting"][0]["instance"] == 2
    assert any("--dry-run" in c for m in env.world.machines.values() for c in m.calls)  # (the instance's own check)
    used = post(env, "/fleet/queue/add", {"plan": plan["plan"]})
    assert used.status_code == 409 and used.json()["error"] == "plan_gone"


def test_the_draft_is_the_source_and_a_changed_draft_is_refused(env):
    stale = post(env, "/fleet/queue/plan", {"source": "draft", "id": "d1", "rev": 2}, key=False)
    assert stale.status_code == 409 and stale.json()["error"] == "changed"
    assert post(env, "/fleet/queue/plan", {"source": "draft", "id": "d1"}, key=False).status_code == 400
    plan, added = plan_add(env, {"source": "draft", "id": "d1", "rev": 3})
    assert plan["entries"][0]["job"] == "mine"  # (the draft's job name when none is given)
    assert added.status_code == 200
    [(args, kwargs)] = called(env, "plan")
    assert kwargs["local"] == "upload"  # (the person's own settings may name files of this PC)


def test_files_of_this_pc_are_listed_and_need_the_confirm_before_the_checks_and_the_queue(env, lora):
    env.draft.config = {"steps": 100, "job_name": "up", "sample_lora": str(lora)}
    env.fleet.queue_edit("pause")
    env.calls.clear()
    plan = post(env, "/fleet/queue/plan", {"source": "draft", "id": "d1", "rev": 3}, key=False).json()
    assert plan["needs_confirm"] is True
    assert [(u["path"], u["size"], u["kind"]) for u in plan["uploads"]] == [(str(lora), len(b"lora weights"), "file")]
    assert plan["upload_bytes"] == len(b"lora weights") and plan["upload_text"].startswith("1 item")
    for body in ({"plan": plan["plan"]}, {"plan": plan["plan"], "confirm_uploads": True},
                 {"plan": plan["plan"], "confirm_uploads": True, "uploads_hash": "0" * 64},
                 {"plan": plan["plan"], "confirm_uploads": "yes", "uploads_hash": plan["uploads_hash"]}):
        r = post(env, "/fleet/queue/add", body)
        assert r.status_code == 409 and r.json()["error"] == "confirm_uploads", body
    assert called(env, "check_entries") == [] and called(env, "enqueue") == []  # (nothing asked of an instance)
    done = post(env, "/fleet/queue/add", {"plan": plan["plan"], "confirm_uploads": True,
                                          "uploads_hash": plan["uploads_hash"]})
    assert done.status_code == 200, done.text
    assert any("uploads 1 item" in n for n in done.json()["notes"])
    assert [n for n, *_ in env.calls if n in ("check_entries", "enqueue")] == ["check_entries", "enqueue"]
    assert env.fleet.read()["queue"]["waiting"][0]["files"]  # (the entry carries what goes up)


def test_a_past_run_cannot_name_a_file_of_this_pc(env):
    rec = finished_run(env)
    env.fleet.update_run(rec["key"], lambda r: r["config"].update(sample_lora="C:/Users/someone/x.safetensors"))
    r = post(env, "/fleet/queue/plan", {"source": "run", "run": rec["key"], "job": "x"}, key=False)
    assert r.status_code == 409 and r.json()["error"] == "refused" and "Changes" in r.json()["message"]
    assert post(env, "/fleet/queue/plan", {"source": "run", "run": "no-such-key", "job": "x"},
                key=False).status_code == 404
    no_config = post(env, "/fleet/queue/plan", {"source": "run", "run": "../x"}, key=False)
    assert no_config.status_code == 404


def test_a_config_file_is_a_source_through_the_path_guard(env, tmp_path):
    cfg = tmp_path / "run.yaml"
    cfg.write_text("steps: 7\njob_name: fromfile\n", encoding="utf-8")
    seen = []
    env.hooks.config_path_guard = lambda kind, path: seen.append((kind, Path(path).name)) or None
    plan = post(env, "/fleet/queue/plan", {"source": "file", "path": str(cfg)}, key=False)
    assert plan.status_code == 200 and plan.json()["entries"][0]["job"] == "fromfile" and seen == [("load", "run.yaml")]
    env.hooks.config_path_guard = lambda kind, path: "Not inside the demo folder."
    refused = post(env, "/fleet/queue/plan", {"source": "file", "path": str(cfg)}, key=False)
    assert refused.status_code == 400 and "demo folder" in refused.json()["message"]
    env.hooks.config_path_guard = None
    assert post(env, "/fleet/queue/plan", {"source": "file", "path": str(tmp_path / "gone.yaml")},
                key=False).status_code == 400
    folder = tmp_path / "data"
    folder.mkdir()
    env.hooks.config_path_guard = lambda kind, path: seen.append((kind, Path(path).name)) or None
    pushed = post(env, "/fleet/queue/plan", {"source": "file", "path": str(cfg), "push": [str(folder)]}, key=False)
    assert pushed.status_code == 200 and ("dataset", "data") in seen
    assert called(env, "plan")[-1][1]["push"] == [str(folder)]


def test_a_race_is_split_into_parts_one_per_instance_or_as_many_as_asked(env):
    env.draft.config = dict(RACE, job_name="r")
    one_each = post(env, "/fleet/queue/plan", {"source": "draft", "id": "d1", "rev": 3, "split": True}, key=False)
    assert one_each.status_code == 200
    jobs = [(e["job"], e["race_rows"], e["group"]) for e in one_each.json()["entries"]]
    assert jobs == [("r_part1", ["lo", "hi"], "r"), ("r_c2", ["c2"], "r")]  # (two instances in the fleet)
    assert called(env, "plan")[-1][1]["split"] == 2
    three = post(env, "/fleet/queue/plan", {"source": "draft", "id": "d1", "rev": 3, "split": True, "parts": 3},
                 key=False)
    assert [e["job"] for e in three.json()["entries"]] == ["r_lo", "r_c2", "r_hi"]
    assert called(env, "plan")[-1][1]["split"] == 3
    added = post(env, "/fleet/queue/add", {"plan": three.json()["plan"]})
    assert added.status_code == 200 and len(added.json()["queued"]) == 3
    env.draft.config = {"steps": 1, "job_name": "plain"}
    not_a_race = post(env, "/fleet/queue/plan", {"source": "draft", "id": "d1", "rev": 3, "split": True}, key=False)
    assert not_a_race.status_code == 409 and "Only a configuration race" in not_a_race.json()["message"]
    assert post(env, "/fleet/queue/plan", {"source": "draft", "id": "d1", "rev": 3, "parts": 2},
                key=False).status_code == 400


def test_plan_checks_its_body(env):
    for body in ({}, {"source": "other"}, {"source": "run"}, {"source": "draft", "id": "d1", "rev": 3, "bogus": 1},
                 {"source": "draft", "id": "d1", "rev": 3, "set": ["no equals"]},
                 {"source": "draft", "id": "d1", "rev": 3, "set": 5},
                 {"source": "draft", "id": "d1", "rev": 3, "push": "folder"},
                 {"source": "draft", "id": "d1", "rev": 3, "instance": "x"}):
        r = post(env, "/fleet/queue/plan", body, key=False)
        assert r.status_code in (400, 404), body
    unknown = post(env, "/fleet/queue/plan", {"source": "draft", "id": "d1", "rev": 3, "instance": 99}, key=False)
    assert unknown.status_code == 409 and "not in the fleet" in unknown.json()["message"]
    assert env.fleet.read()["queue"]["waiting"] == []


def test_a_press_that_repeats_queues_once_and_another_plan_cannot_reuse_its_key(env):
    rec = finished_run(env)
    env.fleet.queue_edit("pause")
    env.calls.clear()
    first = post(env, "/fleet/queue/plan", {"source": "run", "run": rec["key"], "job": "once"}, key=False).json()
    other = post(env, "/fleet/queue/plan", {"source": "run", "run": rec["key"], "job": "twice"}, key=False).json()
    key = new_key()
    a = post(env, "/fleet/queue/add", {"plan": first["plan"]}, key=key)
    b = post(env, "/fleet/queue/add", {"plan": first["plan"]}, key=key)
    assert a.status_code == b.status_code == 200 and b.json()["repeat"] is True and a.json()["queued"] == b.json()["queued"]
    assert len(called(env, "enqueue")) == 1 and len(env.fleet.read()["queue"]["waiting"]) == 1
    reused = post(env, "/fleet/queue/add", {"plan": other["plan"]}, key=key)
    assert reused.status_code == 409 and reused.json()["error"] == "start_key_reused"
    assert post(env, "/fleet/queue/add", {"plan": other["plan"]}, key="short").status_code == 400


def test_an_instance_that_refuses_the_run_keeps_the_plan_and_queues_nothing(env):
    rec = finished_run(env)
    env.fleet.queue_edit("pause")
    plan = post(env, "/fleet/queue/plan", {"source": "run", "run": rec["key"], "job": "nope"}, key=False).json()
    for machine in env.world.machines.values():
        machine.refuse = f"dataset missing https://api.vast.ai/x?api_key={SECRET}"
    r = post(env, "/fleet/queue/add", {"plan": plan["plan"]})
    assert r.status_code == 409 and r.json()["error"] == "refused" and "dataset missing" in r.json()["message"]
    assert SECRET not in r.text and "api.vast.ai" not in r.text
    assert env.fleet.read()["queue"]["waiting"] == [] and called(env, "enqueue") == []
    for machine in env.world.machines.values():
        machine.refuse = ""
    assert post(env, "/fleet/queue/add", {"plan": plan["plan"]}).status_code == 200  # (the same plan, a new press)


def test_an_instance_out_of_reach_is_a_502_without_its_text(env, monkeypatch):
    rec = finished_run(env)
    plan = post(env, "/fleet/queue/plan", {"source": "run", "run": rec["key"], "job": "far"}, key=False).json()

    def down(fleet, entries):
        raise remote.Unreachable(f"ssh to 10.0.0.5:22 failed, api_key={SECRET}")

    monkeypatch.setattr(rulz_fleet, "check_entries", down)
    r = post(env, "/fleet/queue/add", {"plan": plan["plan"]})
    assert r.status_code == 502 and r.json()["error"] == "unreachable"
    assert SECRET not in r.text and "10.0.0.5" not in r.text


# ---------------------------------------------------------------- accept, render helper


def test_an_instance_accepts_or_refuses_queued_runs(env):
    r = post(env, "/fleet/instances/1/accept", {"accept": False}, key=False)
    assert r.status_code == 200 and r.json() == {"id": 1, "accept": False}
    assert called(env, "set_instance")[-1] == ((1,), {"accept": False})
    assert env.fleet.read()["instances"]["1"]["accept"] is False
    assert post(env, "/fleet/instances/1/accept", {"accept": "no"}, key=False).status_code == 400
    assert post(env, "/fleet/instances/1/accept", {}, key=False).status_code == 400
    assert post(env, "/fleet/instances/77/accept", {"accept": True}, key=False).status_code == 409
    assert post(env, "/fleet/instances/x/accept", {"accept": True}, key=False).status_code == 404
    assert post(env, "/fleet/instances/01/accept", {"accept": True}, key=False).status_code == 404


def test_render_on_this_pc_lists_gpus_and_switches_with_a_confirm(env):
    listed = get(env, "/fleet/render").json()
    assert [g["index"] for g in listed["gpus"]] == [0, 1] and set(listed["instances"]) == {"1", "2"}
    assert listed["instances"]["1"]["running"] is False and "auto" in listed["quants"]
    assert post(env, "/fleet/render/gpus", key=False).json()["gpus"][0]["name"] == "RTX 5090"
    assert ("list_gpus", True) in env.helpers.calls
    path = "/fleet/instances/1/render"
    assert post(env, path, {"on": True, "gpus": [1]}, key=False).status_code == 400  # (no confirm)
    assert post(env, path, {"on": True, "confirm": True}, key=False).status_code == 400  # (no GPU named)
    assert post(env, path, {"on": True, "confirm": True, "gpus": ["1"]}, key=False).status_code == 400
    assert post(env, path, {"on": True, "confirm": True, "gpus": [1], "quant": "fp3"}, key=False).status_code == 400
    for model in ("--status-file=x", "\\\\host\\share\\m.safetensors", "a\nb", "m\x00"):
        assert post(env, path, {"on": True, "confirm": True, "gpus": [1], "model": model},
                    key=False).status_code == 400, model
    none = post(env, path, {"on": True, "confirm": True, "gpus": [7]}, key=False)
    assert none.status_code == 409 and none.json()["error"] == "no_gpu"
    assert not [c for c in env.helpers.calls if c[0] == "start"]
    on = post(env, path, {"on": True, "confirm": True, "gpus": [1, 0], "model": "m.safetensors", "quant": "int8"},
              key=False)
    assert on.status_code == 200 and on.json()["running"] is True
    assert [c for c in env.helpers.calls if c[0] == "start"] == [("start", "1", [0, 1], "m.safetensors", "int8")]
    off = post(env, path, {"on": False}, key=False)
    assert off.json()["running"] is False and env.helpers.calls[-1] == ("stop", "1")
    env.helpers.refuse = "GPU 0 (RTX 5090) is already rendering for instance 2."
    refused = post(env, path, {"on": True, "confirm": True, "gpus": [0]}, key=False)
    assert refused.status_code == 409 and "already rendering" in refused.json()["message"]
    assert post(env, "/fleet/instances/55/render", {"on": False}, key=False).status_code == 409


def test_render_is_unavailable_without_the_helpers(env):
    env.hooks.render_helpers = lambda: None
    assert get(env, "/fleet/render").status_code == 503


# ---------------------------------------------------------------- downloads, watches, events


def test_automatic_downloads_read_and_change_through_set_download(env):
    r = get(env, "/fleet/downloads").json()
    assert r["download"]["logs"] == "during" and r["every"] == 300 and set(r["kinds"]) >= {"logs", "states"}
    assert r["modes"] == {"off": "Never", "end": "When the run ends", "during": "While it runs"} and r["going"] == []
    assert Path(r["folder"]).is_relative_to(env.tmp)
    put = env.client.put("/api/v1/fleet/downloads", json={"modes": {"loras": "end", "logs": "off"}, "every": 120},
                         headers=HEAD)
    assert put.status_code == 200 and put.json()["download"]["loras"] == "end" and put.json()["every"] == 120
    assert called(env, "set_download")[-1] == (({"loras": "end", "logs": "off"},), {"every": 120, "run": None})
    for body in ({}, {"modes": {"loras": "sometimes"}}, {"modes": {"nope": "end"}}):
        bad = env.client.put("/api/v1/fleet/downloads", json=body, headers=HEAD)
        assert bad.status_code in (400, 409), body
    assert env.client.put("/api/v1/fleet/downloads", json={"every": 5}, headers=HEAD).status_code == 400
    assert env.client.put("/api/v1/fleet/downloads", json={"modes": {"logs": "end"}, "every": 60, "run": "x"},
                          headers=HEAD).status_code in (400, 404)
    rec = finished_run(env)
    own = env.client.put("/api/v1/fleet/downloads", json={"modes": {"samples": "off"}, "run": rec["key"]},
                         headers=HEAD)
    assert own.status_code == 200 and called(env, "set_download")[-1][1]["run"] == rec["key"]
    assert env.fleet.load_run(rec["key"])["download"] == {"samples": "off"}
    states = env.client.put("/api/v1/fleet/downloads", json={"modes": {"states": "auto"}}, headers=HEAD)
    assert states.status_code == 200


def test_watches_are_added_and_removed_once_per_press(env):
    assert get(env, "/fleet/watches").json()["watches"] == []
    key = new_key()
    body = {"metric": "avg_loss", "op": "above", "value": 0.5, "job": "a*", "repeat": True, "note": "diverging?"}
    r = post(env, "/fleet/watches", body, key=key)
    assert r.status_code == 200, r.text
    watch = r.json()["watch"]
    assert watch["metric"] == "avg_loss" and watch["value"] == 0.5 and watch["by"] == "new UI" and "seen" not in watch
    assert called(env, "add_watch") == [(("avg_loss", "above", 0.5),
                                         {"job": "a*", "instance": None, "repeat": True, "note": "diverging?",
                                          "by": "new UI"})]
    again = post(env, "/fleet/watches", body, key=key)
    assert again.json()["repeat"] is True and len(called(env, "add_watch")) == 1
    assert len(env.fleet.read()["watches"]) == 1
    listed = get(env, "/fleet/watches").json()
    assert "avg_loss" in listed["metrics"]["run"] and "disk_free_gb" in listed["metrics"]["machine"]
    for bad in ({"metric": "losss", "op": "above", "value": 1}, {"metric": "loss", "op": "over", "value": 1},
                {"metric": "loss", "op": "above", "value": "1"}, {"metric": "loss", "op": "above", "value": True},
                {"metric": "loss", "op": "above", "value": 1, "repeat": "yes"},
                {"metric": "loss", "op": "above", "value": 1, "extra": 1}):
        assert post(env, "/fleet/watches", bad).status_code in (400, 409), bad
    pinned = post(env, "/fleet/watches", {"metric": "disk_free_gb", "op": "below", "value": 10, "instance": 2})
    assert pinned.status_code == 200 and called(env, "add_watch")[-1][1]["instance"] == 2
    assert post(env, "/fleet/watches", {"metric": "loss", "op": "above", "value": 1, "instance": 9}).status_code == 409
    assert post(env, "/fleet/watches/all/remove").status_code == 404
    gone = post(env, f"/fleet/watches/{watch['id']}/remove")
    assert gone.status_code == 200 and [w["id"] for w in gone.json()["watches"]] != [] and \
        watch["id"] not in [w["id"] for w in gone.json()["watches"]]
    assert called(env, "remove_watch")[-1] == ((watch["id"],), {})
    assert post(env, f"/fleet/watches/{watch['id']}/remove").status_code == 409


def test_events_come_oldest_first_with_texts_redacted(env):
    older = env.fleet.events()[-1]["seq"]  # (the instances joining wrote some)
    with env.fleet.edit() as st:
        env.fleet.event(st, "download_failed", instance=1, job="a", error=f"https://x.test/?api_key={SECRET} failed "
                                                                       "at 10.1.2.3:22 in /home/u/out")
        env.fleet.event(st, "run_done", instance=2, job="b", best=51.2)
    r = get(env, f"/fleet/events?after={older}&last=10")
    assert r.status_code == 200
    events = r.json()["events"]
    assert [e["kind"] for e in events] == ["download_failed", "run_done"] and events[1]["best"] == 51.2
    assert SECRET not in r.text and "10.1.2.3" not in r.text and "/home/u" not in r.text and "x.test" not in r.text
    after = get(env, f"/fleet/events?after={events[0]['seq']}").json()
    assert [e["kind"] for e in after["events"]] == ["run_done"] and after["last_seq"] == events[1]["seq"]
    assert get(env, "/fleet/events?last=x").status_code == 400


# ---------------------------------------------------------------- past runs


def test_past_runs_list_with_their_files_and_forget_keeps_the_files(env):
    rec = downloaded_run(env)
    listed = get(env, "/fleet/runs").json()["runs"]
    [row] = listed
    assert row["key"] == rec["key"] and row["state"] == "done" and row["has_files"] is True
    assert row["downloading"] is False and "folder" not in row
    folder = env.fleet.run_folder(rec)
    assert get(env, "/fleet/runs?state=error").json()["runs"] == []
    assert get(env, "/fleet/runs?limit=x").status_code == 400
    assert post(env, "/fleet/runs/a/forget").status_code == 404  # (a job name is not a key)
    key = new_key()
    r = post(env, f"/fleet/runs/{rec['key']}/forget", key=key)
    assert r.status_code == 200 and r.json()["forgot"] == rec["key"]
    assert called(env, "forget_run") == [((rec["key"],), {})]
    assert post(env, f"/fleet/runs/{rec['key']}/forget", key=key).json()["repeat"] is True
    assert len(called(env, "forget_run")) == 1
    assert get(env, "/fleet/runs").json()["runs"] == [] and folder.is_dir()  # (the files stay)


def test_a_running_run_is_not_forgotten(env):
    env.world.machines["1"].run("live")
    env.world.tick()
    rec = env.fleet.find_run("live")
    r = post(env, f"/fleet/runs/{rec['key']}/forget")
    assert r.status_code == 409 and "still going" in r.json()["message"]
    assert env.fleet.load_run(rec["key"]) is not None


def test_remove_with_files_plans_confirms_against_a_fresh_read_and_calls_delete_run(env):
    rec = downloaded_run(env)
    folder = env.fleet.run_folder(rec)
    assert folder.is_dir()
    plan = post(env, "/fleet/runs/remove-plan", {"keys": [rec["key"]]}, key=False).json()
    assert plan["runs"][0]["key"] == rec["key"] and plan["runs"][0]["skip"] == "" and plan["runs"][0]["mb"] >= 0
    body = {"keys": [rec["key"]], "plan_hash": plan["plan_hash"]}
    assert post(env, "/fleet/runs/remove", body).status_code == 400  # (no confirm)
    assert post(env, "/fleet/runs/remove", {**body, "confirm": False}).status_code == 400
    assert post(env, "/fleet/runs/remove", {"keys": [rec["key"]], "confirm": True}).status_code == 400
    assert called(env, "delete_run") == [] and folder.is_dir()
    stale = post(env, "/fleet/runs/remove", {**body, "confirm": True, "plan_hash": "0" * 64})
    assert stale.status_code == 409 and stale.json()["error"] == "changed" and folder.is_dir()
    key = new_key()
    done = post(env, "/fleet/runs/remove", {**body, "confirm": True}, key=key)
    assert done.status_code == 200, done.text
    assert done.json()["removed"][0]["key"] == rec["key"] and done.json()["removed"][0]["binned"] is True
    assert [a for a, _ in called(env, "delete_run")] == [(rec["key"],)]  # (the Fleet's own method)
    assert called(env, "delete_run")[0][1] == {"expect_folder": str(folder)}  # (bound to the confirmed folder)
    assert env.binned == [folder.resolve()] or env.binned == [folder]
    assert env.fleet.load_run(rec["key"]) is None and not folder.exists()
    again = post(env, "/fleet/runs/remove", {**body, "confirm": True}, key=key)
    assert again.json()["repeat"] is True and len(called(env, "delete_run")) == 1


def test_a_run_that_is_going_or_downloading_is_skipped_never_removed(env):
    done = downloaded_run(env, "old")
    env.world.machines["1"].run("live")
    env.world.tick()
    live = env.fleet.find_run("live")
    keys = [live["key"], done["key"], "no-such-run"]
    plan = post(env, "/fleet/runs/remove-plan", {"keys": keys}, key=False).json()
    assert [r["skip"] for r in plan["runs"]] == ["still going", "", "not on record"]
    r = post(env, "/fleet/runs/remove", {"keys": keys, "confirm": True, "plan_hash": plan["plan_hash"]})
    assert r.status_code == 200 and [d["key"] for d in r.json()["removed"]] == [done["key"]]
    assert len(r.json()["failed"]) == 2 and [a for a, _ in called(env, "delete_run")] == [(done["key"],)]
    assert env.fleet.load_run(live["key"]) is not None
    for bad in ({"keys": []}, {"keys": "a"}, {"keys": [1]}, {"keys": ["../x"]}, {"keys": ["a"] * 0 + [str(i) for i in range(51)]}):
        assert post(env, "/fleet/runs/remove-plan", bad, key=False).status_code == 400, bad


def test_a_download_runs_as_a_job_and_refuses_what_the_fleet_would(env):
    rec = finished_run(env)
    env.calls.clear()
    r = post(env, f"/fleet/runs/{rec['key']}/download", {"kinds": ["loras"]})  # (its rule is off: not fetched yet)
    assert r.status_code == 200, r.text
    jid = r.json()["job"]
    assert called(env, "pull_now") == [((rec["key"], ["loras"]), {})]
    job = get(env, f"/fleet/jobs/{jid}").json()
    assert job["state"] == "done" and job["kind"] == "download" and job["run"] == rec["key"]
    assert job["result"]["fetched"] == 1
    assert [j["id"] for j in get(env, "/fleet/jobs").json()["jobs"]] == [jid]
    assert post(env, f"/fleet/runs/{rec['key']}/download", {"kinds": ["states", "logs"]}).status_code == 409
    assert post(env, f"/fleet/runs/{rec['key']}/download", {"kinds": ["tree"]}).status_code == 400
    assert post(env, f"/fleet/runs/{rec['key']}/download", {"kinds": []}).status_code == 400
    assert post(env, f"/fleet/runs/{rec['key']}/download", {"kinds": ["logs", "logs"]}).status_code == 400
    assert post(env, "/fleet/runs/nope/download", {"kinds": ["logs"]}).status_code == 404
    assert get(env, "/fleet/jobs/zzz").status_code == 404
    env.fleet.busy.add(("pull", rec["key"]))  # (the looker is pulling it: the job says so)
    busy = post(env, f"/fleet/runs/{rec['key']}/download", {"kinds": ["best"]})
    assert busy.status_code == 200 and get(env, f"/fleet/jobs/{busy.json()['job']}").json()["state"] == "failed"
    env.fleet.busy.discard(("pull", rec["key"]))
    env.fleet.remove_instance(1)
    with env.fleet.edit() as st:
        st["instances"].setdefault("1", {"id": 1, "gone": True})
        st["instances"]["1"]["gone"] = True
    gone = post(env, f"/fleet/runs/{rec['key']}/download", {"kinds": ["logs"]})
    assert gone.status_code == 409 and "gone" in gone.json()["message"]


def test_a_run_left_running_by_an_instance_out_of_the_fleet_is_closed_by_the_list_and_removed(env):
    env.world.machines["2"].run("a")
    env.world.tick()
    rec = env.fleet.find_run("a")
    with env.fleet.edit() as st:  # (as an earlier version's Remove from the Fleet left it)
        st["instances"].pop("2")
    assert env.fleet.load_run(rec["key"])["state"] == "running"
    plan = post(env, "/fleet/runs/remove-plan", {"keys": [rec["key"]]}, key=False).json()
    assert plan["runs"][0]["skip"] == "still going"  # (a plan changes nothing)
    [row] = get(env, "/fleet/runs").json()["runs"]
    assert row["key"] == rec["key"] and row["state"] == "lost"
    assert get(env, "/fleet/runs?state=running").json()["runs"] == []
    plan = post(env, "/fleet/runs/remove-plan", {"keys": [rec["key"]]}, key=False).json()
    assert plan["runs"][0]["skip"] == ""
    r = post(env, "/fleet/runs/remove", {"keys": [rec["key"]], "plan_hash": plan["plan_hash"], "confirm": True})
    assert r.status_code == 200 and [x["key"] for x in r.json()["removed"]] == [rec["key"]], r.text
    assert get(env, "/fleet/runs").json()["runs"] == []


def test_a_report_downloads_what_is_missing_then_serves_only_its_own_files(env):
    rec = finished_run(env)
    assert get(env, f"/fleet/runs/{rec['key']}/report/image").status_code == 404  # (none made yet)
    env.calls.clear()
    r = post(env, f"/fleet/runs/{rec['key']}/report")
    assert r.status_code == 200, r.text
    job = get(env, f"/fleet/jobs/{r.json()['job']}").json()
    assert job["state"] == "done" and job["result"]["files"] == ["image", "pdf"]
    assert called(env, "pull_now")[0][0] == (rec["key"], ["logs", "probes"])  # (what an empty folder lacks)
    assert len(env.reports) == 1
    png = get(env, f"/fleet/runs/{rec['key']}/report/image")
    assert png.status_code == 200 and png.content.startswith(b"\x89PNG") and png.headers["content-type"] == "image/png"
    assert png.headers["x-content-type-options"] == "nosniff" and "attachment" in png.headers["content-disposition"]
    assert "sandbox" in png.headers["content-security-policy"]
    pdf = get(env, f"/fleet/runs/{rec['key']}/report/pdf")
    assert pdf.status_code == 200 and pdf.headers["content-type"] == "application/pdf"
    for kind in ("html", "svg", "..%2Fx", "a_report.png"):
        assert get(env, f"/fleet/runs/{rec['key']}/report/{kind}").status_code == 404
    assert get(env, "/fleet/runs/nope/report/image").status_code == 404
    report = env.fleet.run_folder(env.fleet.load_run(rec["key"])) / "report"
    (report / "evil_report.png").write_bytes(b"x")  # (the newest report file wins, nothing outside is reachable)
    assert get(env, f"/fleet/runs/{rec['key']}/report/image").status_code == 200


def test_a_report_that_cannot_be_made_says_why_without_a_secret(env, monkeypatch):
    rec = finished_run(env)

    def broken(folder):
        raise RuntimeError(f"matplotlib is missing, api_key={SECRET}")

    monkeypatch.setattr(fleetroutes, "make_report", broken)
    jid = post(env, "/fleet/runs/" + rec["key"] + "/report").json()["job"]
    job = get(env, "/fleet/jobs/" + jid).json()
    assert job["state"] == "failed" and job["message"].startswith("No report")
    assert SECRET not in job["message"]


# ---------------------------------------------------------------- what is mounted, who may, what leaves


def test_no_route_of_this_slice_is_local_only_and_none_takes_a_run_id(env):
    before = list(security.LOCAL_ONLY_ROUTES)
    make_app(env.ui)  # (registering again adds no local-only route either)
    assert security.LOCAL_ONLY_ROUTES == before
    routes = [r for r in env.client.app.state.router.routes if getattr(r, "path", "").startswith("/api/v1/fleet")]
    assert len(routes) > 25
    for r in routes:
        assert "{run_id}" not in r.path, r.path  # (a fleet: run id is S1's, never one of these)
        assert not any(d.call is security.local_only for d in r.dependant.dependencies), r.path


def test_a_change_needs_the_pages_token_but_a_read_does_not(env):
    assert env.client.post("/api/v1/fleet/queue/pause", json={}).status_code == 401
    assert env.client.put("/api/v1/fleet/downloads", json={"every": 60}).status_code == 401
    assert env.client.post("/api/v1/fleet/queue/pause", json={}, headers={security.TOKEN_HEADER: "no"}).status_code == 401
    assert env.client.get("/api/v1/fleet/queue").status_code == 200


def test_every_change_that_adds_or_removes_needs_a_start_key(env):
    rec = finished_run(env)
    env.fleet.queue_edit("pause")
    eid = env.fleet.enqueue("a", {"steps": 1})[0]["id"]
    wid = env.fleet.add_watch("loss", "above", 1)["id"]
    plan = post(env, "/fleet/queue/plan", {"source": "run", "run": rec["key"], "job": "k"}, key=False).json()
    shut = [("/fleet/queue/clear", {"confirm": True, "expect": 1}), (f"/fleet/queue/entries/{eid}/move", {"delta": 1}),
            (f"/fleet/queue/entries/{eid}/remove", {}), ("/fleet/queue/add", {"plan": plan["plan"]}),
            ("/fleet/watches", {"metric": "loss", "op": "above", "value": 1}), (f"/fleet/watches/{wid}/remove", {}),
            (f"/fleet/runs/{rec['key']}/forget", {}), (f"/fleet/runs/{rec['key']}/download", {"kinds": ["logs"]}),
            (f"/fleet/runs/{rec['key']}/report", {}),
            ("/fleet/runs/remove", {"keys": [rec["key"]], "confirm": True, "plan_hash": "0" * 64})]
    for path, body in shut:
        r = post(env, path, body, key=False)
        assert r.status_code == 400 and "start_key" in r.json()["message"], path


def test_without_a_fleet_the_routes_answer_503_and_on_an_instance_they_are_not_mounted(env, tmp_path):
    env.hooks.fleet = None
    assert get(env, "/fleet/queue").status_code == 503
    assert post(env, "/fleet/queue/pause", key=False).status_code == 503
    on_instance = Hooks(fleet=None, instance=lambda: {"id": 31337})
    client = TestClient(make_app(SimpleNamespace(hooks=on_instance, draft=lambda: None)), base_url=BASE, client=HERE)
    assert client.get("/api/v1/fleet/queue").status_code == 404
    assert client.post("/api/v1/fleet/queue/pause", json={}, headers=HEAD).status_code == 404
    assert client.get("/api/v1/fleet/runs").status_code == 404


def test_an_answer_never_carries_an_error_text_of_an_instance(env):
    with env.fleet.edit() as st:
        st["queue"]["recent"].insert(0, {"job": "x", "instance": 1, "time": 1.0,
                                        "error": f"refused https://console.vast.ai/?api_key={SECRET} from 10.9.8.7"})
    r = get(env, "/fleet/queue")
    assert r.status_code == 200 and "error" in r.json()["recent"][0]
    assert SECRET not in r.text and "10.9.8.7" not in r.text and "console.vast.ai" not in r.text


def test_a_gone_instance_does_not_stop_a_report_made_from_what_is_downloaded(env):
    rec = downloaded_run(env)
    with env.fleet.edit() as st:
        st["instances"]["1"]["gone"] = True
    jid = post(env, "/fleet/runs/" + rec["key"] + "/report").json()["job"]
    job = get(env, "/fleet/jobs/" + jid).json()
    assert job["state"] == "done" and job["message"].startswith("Made from what is there; missing:")
    assert "gone" in job["message"] and len(env.reports) == 1


def test_a_folder_that_changed_after_the_confirm_is_never_deleted(env):
    mine = downloaded_run(env, "mine")
    other = downloaded_run(env, "other")
    other_folder = env.fleet.run_folder(other)
    plan = post(env, "/fleet/runs/remove-plan", {"keys": [mine["key"]]}, key=False).json()
    real, seen = env.fleet.load_run, {"n": 0}

    def racing(key):  # (another Fleet process points the record at another folder after the plan was read)
        rec = real(key)
        seen["n"] += 1
        if key == mine["key"] and seen["n"] > 1 and rec is not None:
            rec = dict(rec, folder=str(other_folder))
        return rec

    env.fleet.load_run = racing
    r = post(env, "/fleet/runs/remove", {"keys": [mine["key"]], "confirm": True, "plan_hash": plan["plan_hash"]})
    assert r.status_code == 200 and r.json()["removed"] == [] and "changed" in r.json()["failed"][0]
    assert other_folder.is_dir() and env.binned == []  # (delete_run refused: its own re-read found another folder)


def test_many_runs_are_forgotten_at_once_and_a_running_one_is_left(env):
    """Remove from the list on Runs with vast.ai rows ticked (4.147.0): one call forgets up to 50 records; their
    downloaded files stay; a run still going and a key not on record are left and said."""
    done = downloaded_run(env, "old")
    folder = env.fleet.run_folder(done)
    env.world.machines["1"].run("live")
    env.world.tick()
    live = env.fleet.find_run("live")
    keys = [done["key"], live["key"], "no-such-run"]
    assert post(env, "/fleet/runs/forget", {"keys": keys}, key=False).status_code == 400  # (a start key is needed)
    key = new_key()
    r = post(env, "/fleet/runs/forget", {"keys": keys}, key=key)
    assert r.status_code == 200, r.text
    assert r.json()["forgot"] == [done["key"]] and len(r.json()["failed"]) == 2
    assert any("still going" in t for t in r.json()["failed"]) and any("not on record" in t for t in r.json()["failed"])
    assert env.fleet.load_run(done["key"]) is None and folder.is_dir()  # (the files stay)
    assert env.fleet.load_run(live["key"]) is not None
    assert post(env, "/fleet/runs/forget", {"keys": keys}, key=key).json()["repeat"] is True
    assert [a for a, _ in called(env, "forget_run")] == [(done["key"],), (live["key"],)]
    for bad in ({"keys": []}, {"keys": "a"}, {"keys": [1]}, {"keys": ["../x"]}, {"keys": [str(i) for i in range(51)]}):
        assert post(env, "/fleet/runs/forget", bad, key=new_key()).status_code == 400, bad


def test_one_run_the_fleet_cannot_forget_costs_the_others_nothing(env, monkeypatch):
    """A lost instance while a record is settled (Unreachable, SystemExit) is that run's failure, not the batch's."""
    a, b = downloaded_run(env, "one"), downloaded_run(env, "two")
    real = env.fleet.forget_run

    def flaky(key):
        if key == a["key"]:
            raise rulz_fleet.remote.Unreachable("lost")
        return real(key)

    monkeypatch.setattr(env.fleet, "forget_run", flaky)
    r = post(env, "/fleet/runs/forget", {"keys": [a["key"], b["key"]]}, key=new_key())
    assert r.status_code == 200, r.text
    assert r.json()["forgot"] == [b["key"]] and len(r.json()["failed"]) == 1
    assert env.fleet.load_run(a["key"]) is not None and env.fleet.load_run(b["key"]) is None
