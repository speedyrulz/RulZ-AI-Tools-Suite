"""The new UI's model cleanup routes (rulztrainer/app/modelroutes.py): GET /models/downloaded, POST /models/checklist,
POST /models/delete, GET / PUT /models/settings. tmp_path only, CPU only: the models folder, the hub cache, the lock and
the settings file are all in the test's folder; the rental is the hooks' `instance`."""
import sys
import threading
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402
from rulztrainer import modelstore as ms  # noqa: E402
from rulztrainer.app import api, security  # noqa: E402
from rulztrainer.app.jobs import JobState  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
BIG = 2000


class World:
    def __init__(self, tmp: Path, rental: bool = True):
        self.tmp = tmp
        self.rental = rental
        self.models = tmp / "install" / "models"
        self.models.mkdir(parents=True)
        self.settings = tmp / "install" / ".rulz_settings.json"
        self.calls: list = []
        hooks = api.Hooks(version="t", job=JobState(job_file=tmp / "job.json"), history_root=lambda: tmp / "history",
                          form_factory=webui.headless_form, draft_file=tmp / ".webui_draft.json", gpus=lambda: ["cpu"],
                          instance=lambda: {"id": 7} if self.rental else None, models_dir=lambda: self.models,
                          settings_file=self.settings)
        self.app = FastAPI()
        self.ui = api.mount(self.app, hooks, dist_dir=tmp / "dist", names=set())
        self.client = TestClient(self.app, base_url=BASE, client=HERE, raise_server_exceptions=False)
        self.token = {security.TOKEN_HEADER: self.ui.tokens.issue()}

    def model(self, name: str, size: int = BIG) -> Path:
        f = self.models / name / "model.safetensors"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"\0" * size)
        return f.parent

    def draft_ids(self) -> dict:
        d = self.ui.draft()
        return {"id": d.id, "rev": d.rev}


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "MIN_BYTES", 1000)
    monkeypatch.setattr(ms, "_cmdlines", lambda: [])
    monkeypatch.setattr(ms, "LOCK_FILE", tmp_path / "cleanup.lock")
    monkeypatch.setattr(ms, "_default_hf_cache", lambda: tmp_path / "hfcache")
    (tmp_path / "hfcache").mkdir()
    ms._size_cache.clear()
    return World(tmp_path)


def names(out: dict) -> list:
    return [e["id"] for e in out["entries"]]


def test_the_list_shows_the_models_on_a_rental(world):
    world.model("acme__one")
    r = world.client.get("/api/v1/models/downloaded")
    assert r.status_code == 200
    out = r.json()
    assert out["on_rental"] is True and names(out) == ["models:acme__one"]
    assert out["entries"][0]["size_bytes"] == BIG and out["ask_on_model_change"] is True


def test_a_home_pc_lists_nothing_and_deletes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "MIN_BYTES", 1000)
    w = World(tmp_path, rental=False)
    folder = w.model("acme__one")
    out = w.client.get("/api/v1/models/downloaded").json()
    assert out["on_rental"] is False and out["entries"] == []
    r = w.client.post("/api/v1/models/delete", json={"ids": ["models:acme__one"]}, headers=w.token)
    assert r.status_code == 409 and folder.exists()
    out = w.client.post("/api/v1/models/checklist", json=w.draft_ids(), headers=w.token).json()
    assert out["on_rental"] is False and out["entries"] == []


def test_checklist_for_the_draft_marks_what_the_pick_needs(world, monkeypatch):
    world.model("acme__one")
    world.model("acme__two")
    seen = []

    def needed(configs, *a, **k):
        seen.append(list(configs))
        return {"models:acme__two": "the new model"}, []

    monkeypatch.setattr(ms, "needed_reasons", needed)
    r = world.client.post("/api/v1/models/checklist", json=world.draft_ids(), headers=world.token)
    assert r.status_code == 200
    rows = {e["id"]: e for e in r.json()["entries"]}
    assert rows["models:acme__two"]["selectable"] is False and rows["models:acme__two"]["status"] == "needed by the new model"
    assert rows["models:acme__one"]["selectable"] is True
    assert len(seen) == 1 and len(seen[0]) == 1 and seen[0][0].__class__.__name__ == "TrainConfig"


def test_checklist_refuses_when_the_draft_cannot_be_read(world):
    r = world.client.post("/api/v1/models/checklist", json={"id": "nope", "rev": 0}, headers=world.token)
    assert r.status_code == 409
    r = world.client.post("/api/v1/models/checklist", json={"id": 3, "rev": 0}, headers=world.token)
    assert r.status_code == 400


def test_delete_takes_ids_only_and_frees_the_folder(world):
    one = world.model("acme__one")
    keep = world.model("acme__two")
    r = world.client.post("/api/v1/models/delete", json={"ids": ["models:acme__one"], "manual": True}, headers=world.token)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["deleted"] == ["models:acme__one"] and out["freed_bytes"] == BIG and not one.exists() and keep.exists()


def test_delete_refuses_a_path_and_an_unknown_id(world):
    folder = world.model("acme__one")
    r = world.client.post("/api/v1/models/delete", json={"ids": [str(folder)], "manual": True}, headers=world.token)
    assert r.status_code == 200 and r.json()["deleted"] == [] and folder.exists()
    assert r.json()["refused"]
    for body in ({"ids": [], "manual": True}, {"ids": "models:acme__one", "manual": True}, {"ids": [1], "manual": True}, {}, []):
        r = world.client.post("/api/v1/models/delete", json=body, headers=world.token)
        assert r.status_code == 400, body
    assert folder.exists()


def test_delete_keeps_what_the_new_pick_needs(world, monkeypatch):
    folder = world.model("acme__one")
    monkeypatch.setattr(ms, "needed_reasons", lambda configs, *a, **k: ({"models:acme__one": "the new model"}, []))
    body = {"ids": ["models:acme__one"], **world.draft_ids()}
    r = world.client.post("/api/v1/models/delete", json=body, headers=world.token)
    assert r.status_code == 200 and r.json()["deleted"] == [] and folder.exists()
    assert r.json()["refused"][0][0] == "models:acme__one"


def test_delete_needs_the_draft_or_manual(world):
    folder = world.model("acme__one")
    ids = ["models:acme__one"]
    for body in ({"ids": ids}, {"ids": ids, "manual": False}, {"ids": ids, "manual": "yes"},
                 {"ids": ids, "manual": "yes", **world.draft_ids()}):
        r = world.client.post("/api/v1/models/delete", json=body, headers=world.token)
        assert r.status_code == 400, body
    assert folder.exists()
    r = world.client.post("/api/v1/models/delete", json={"ids": ids, **world.draft_ids()}, headers=world.token)
    assert r.status_code == 200 and r.json()["deleted"] == ids


def test_delete_with_an_unreadable_draft_deletes_nothing(world):
    folder = world.model("acme__one")
    r = world.client.post("/api/v1/models/delete", json={"ids": ["models:acme__one"], "id": "x", "rev": 0},
                          headers=world.token)
    assert r.status_code == 409 and folder.exists()


def test_a_busy_machine_deletes_nothing(world, monkeypatch):
    folder = world.model("acme__one")
    monkeypatch.setattr(ms, "global_busy", lambda root=None: ["a training job is running"])
    out = world.client.get("/api/v1/models/downloaded").json()
    assert out["busy"] == ["a training job is running"] and out["entries"][0]["ticked"] is False
    r = world.client.post("/api/v1/models/delete", json={"ids": ["models:acme__one"], "manual": True}, headers=world.token)
    assert r.json()["deleted"] == [] and r.json()["error"] and folder.exists()


def test_the_routes_run_off_the_event_loop(world, monkeypatch):
    world.model("acme__one")
    seen = []
    real = ms.checklist

    def spy(*a, **k):
        try:
            import asyncio

            asyncio.get_running_loop()
            seen.append("loop")
        except RuntimeError:
            seen.append("worker")
        return real(*a, **k)

    monkeypatch.setattr(ms, "checklist", spy)
    assert world.client.get("/api/v1/models/downloaded").status_code == 200
    assert seen == ["worker"] and threading.current_thread().name  # (a plain def runs in the worker pool)


def test_post_routes_need_the_page_token(world):
    for route, body in (("/models/delete", {"ids": ["models:x"]}), ("/models/checklist", world.draft_ids()),
                        ("/models/settings", {"ask_on_model_change": False})):
        method = world.client.put if route.endswith("settings") else world.client.post
        assert method("/api/v1" + route, json=body).status_code == 401


def test_the_ask_setting_round_trips_and_keeps_other_keys(world):
    world.settings.write_text('{"other": 1}', encoding="utf-8")
    assert world.client.get("/api/v1/models/settings").json() == {"ask_on_model_change": True}
    r = world.client.put("/api/v1/models/settings", json={"ask_on_model_change": False}, headers=world.token)
    assert r.status_code == 200 and r.json() == {"ask_on_model_change": False}
    assert world.client.get("/api/v1/models/downloaded").json()["ask_on_model_change"] is False
    assert '"other"' in world.settings.read_text(encoding="utf-8")
    for body in ({"ask_on_model_change": "no"}, {}, {"ask_on_model_change": True, "x": 1}):
        assert world.client.put("/api/v1/models/settings", json=body, headers=world.token).status_code == 400


def test_manual_delete_with_a_draft_keeps_what_the_draft_needs(world, monkeypatch):
    folder = world.model("acme__one")
    other = world.model("acme__two")
    monkeypatch.setattr(ms, "needed_reasons", lambda configs, *a, **k: ({"models:acme__one": "the new model"} if configs else {}, []))
    body = {"ids": ["models:acme__one", "models:acme__two"], "manual": True, **world.draft_ids()}
    r = world.client.post("/api/v1/models/delete", json=body, headers=world.token)
    assert r.status_code == 200 and r.json()["deleted"] == ["models:acme__two"]
    assert folder.exists() and not other.exists()


def test_a_raw_manual_delete_still_keeps_the_servers_draft_model(world, monkeypatch):
    folder = world.model("acme__one")
    seen = []

    def needed(configs, *a, **k):
        seen.append(len(list(configs)))
        return ({"models:acme__one": "the new model"} if configs else {}), []

    monkeypatch.setattr(ms, "needed_reasons", needed)
    r = world.client.post("/api/v1/models/delete", json={"ids": ["models:acme__one"], "manual": True}, headers=world.token)
    assert r.status_code == 200 and r.json()["deleted"] == [] and folder.exists()
    assert seen and all(n >= 1 for n in seen)
    out = world.client.get("/api/v1/models/downloaded").json()
    assert out["entries"][0]["selectable"] is False and out["draft_unreadable"] is False


def test_an_unreadable_server_draft_refuses_manual_delete_and_freezes_the_list(world, monkeypatch):
    folder = world.model("acme__one")
    monkeypatch.setattr(type(world.ui.draft()), "config_checked", lambda self, i, rev: (_ for _ in ()).throw(ValueError("bad")))
    r = world.client.post("/api/v1/models/delete", json={"ids": ["models:acme__one"], "manual": True}, headers=world.token)
    assert r.status_code == 409 and "could not be read" in r.json()["message"] and folder.exists()
    out = world.client.get("/api/v1/models/downloaded").json()
    assert out["draft_unreadable"] is True and out["ticked_bytes"] == 0
    assert all(not e["selectable"] and not e["ticked"] for e in out["entries"])
