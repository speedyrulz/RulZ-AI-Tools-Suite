"""Suggest prompts and the race-length summary (parity release 4.105.0, slice L): rulztrainer/app/raceextrasroutes.py,
POST /suggested-prompts and GET /race/summary, mounted on a bare FastAPI app (api.py registers them in the real one).
The summary is compared with the classic function itself (webui.race_summary_text). Nothing touches a draft, a file or
the network."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402

from rulztrainer.app import api as api_mod  # noqa: E402
from rulztrainer.app import guide as G  # noqa: E402
from rulztrainer.app import raceextrasroutes  # noqa: E402
from rulztrainer.app.security import ApiError  # noqa: E402
from rulztrainer.app.state import Hooks  # noqa: E402

HERE = ("127.0.0.1", 50000)


def client(classic="real", remote=False, draft=lambda: SimpleNamespace(trigger=lambda: "")) -> TestClient:
    hooks = Hooks(classic=(lambda n: getattr(webui, n, None)) if classic == "real" else classic)
    app = FastAPI()
    app.add_exception_handler(ApiError, api_mod.api_error_handler)
    router = APIRouter(prefix="/api/v1")
    raceextrasroutes.register(router, SimpleNamespace(hooks=hooks, draft=draft), json_body=api_mod.json_body, no_store=api_mod.NO_STORE)
    app.include_router(router)
    return TestClient(app, base_url="http://127.0.0.1:7870", client=("100.64.0.9", 5) if remote else HERE,
                      raise_server_exceptions=False)


SUMMARY = dict(rows=3, steps=3000, probe_every=250, race_warmup_probes=1, race_patience=3, race_drop_lowest=True,
               race_follow=False, race_pick=False, race_patience_drop=False, race_patience_rising=False)


def qs(body: dict) -> dict:
    return {k: (str(v).lower() if isinstance(v, bool) else v) for k, v in body.items()}


def classic_text(**over) -> str:
    a = {**SUMMARY, **over}
    n = a.pop("rows")
    return webui.race_summary_text(n, **a)


# ---------------------------------------------------------------- Suggest prompts

@pytest.mark.parametrize("goal,focus", [("character", "face_focus"), ("character", "face_only"), ("style", "face_focus"),
                                        ("object", "face_focus"), (None, "face_focus")])
def test_suggested_prompts_are_the_classic_ones(goal, focus):
    r = client().post("/api/v1/suggested-prompts", json={"goal": goal, "trigger": " ohwx ", "focus": focus})
    assert r.status_code == 200
    want = G.suggested_prompts(goal, "ohwx", focus)
    assert r.json() == {"prompts": want, "text": "\n".join(want)}
    assert len(want) == 3 and all(isinstance(p, str) for p in want)


def test_suggested_prompts_use_the_trigger_and_the_focus():
    c = client()
    face = c.post("/api/v1/suggested-prompts", json={"goal": "character", "trigger": "zq", "focus": "face_only"}).json()
    body = c.post("/api/v1/suggested-prompts", json={"goal": "character", "trigger": "zq"}).json()
    assert all("zq" in p for p in face["prompts"]) and all("zq" in p for p in body["prompts"])
    assert face["prompts"] != body["prompts"]  # (a face-only focus has no full-body prompt: the default focus has)
    assert any("full body" in p for p in body["prompts"]) and not any("full body" in p for p in face["prompts"])
    none = c.post("/api/v1/suggested-prompts", json={}).json()
    assert none["prompts"] == G.suggested_prompts(None, "", "face_focus")


def test_the_classic_button_writes_the_same_text():
    """webui's own Suggest prompts calls guide.suggested_prompts joined with newlines: the same text."""
    assert webui.suggested_prompts is G.suggested_prompts
    r = client().post("/api/v1/suggested-prompts", json={"goal": "style", "trigger": "oil", "focus": "face_focus"})
    assert r.json()["text"] == "\n".join(webui.suggested_prompts("style", "oil", "face_focus"))


@pytest.mark.parametrize("body", [{"goal": "nonsense"}, {"goal": 3}, {"focus": "x"}, {"trigger": 5}, {"trigger": "a" * 401},
                                  {"extra": 1}, []])
def test_suggested_prompts_refuse_bad_bodies(body):
    r = client().post("/api/v1/suggested-prompts", json=body)
    assert r.status_code == 400 and r.json()["error"] == "bad_request"


def test_without_a_trigger_word_the_drafts_own_is_used():
    """The word may be set on a dataset only: the page sends the one it shows, and any other caller that sends none gets
    the prompts for the run the draft starts, not for "the character"."""
    from rulztrainer.app import draft

    d = draft.Draft(webui.headless_form, None, log=lambda _line: None, gpus=lambda: ["cpu"])
    row = {"path": "data/anna", "resolutions": [], "repeats": 1, "trigger": "anna1"}
    assert d.patch({"id": d.id, "rev": d.rev, "set": {"datasets": [row]}})[0] == 200
    c, rev = client(draft=lambda: d), d.rev
    for body in ({"goal": "character"}, {"goal": "character", "trigger": " "}, {"goal": "character", "trigger": None}):
        r = c.post("/api/v1/suggested-prompts", json=body)
        assert r.json()["prompts"] == G.suggested_prompts("character", "anna1", "face_focus")
    sent = c.post("/api/v1/suggested-prompts", json={"goal": "character", "trigger": "bob7"}).json()
    assert sent["prompts"] == G.suggested_prompts("character", "bob7", "face_focus")
    assert d.rev == rev


def test_suggested_prompts_read_only_so_a_remote_browser_may_ask():
    assert client(remote=True).post("/api/v1/suggested-prompts", json={"goal": "style"}).status_code == 200


# ---------------------------------------------------------------- the race summary

@pytest.mark.parametrize("over", [
    {}, {"rows": 1}, {"rows": 0}, {"probe_every": 0}, {"race_drop_lowest": False}, {"race_follow": True},
    {"race_follow": True, "race_pick": True}, {"race_patience_drop": True, "race_patience_rising": True},
    {"race_drop_lowest": False, "race_patience_drop": True}, {"steps": 100, "probe_every": 250, "rows": 4},
    {"steps": 3001, "race_follow": True}, {"race_warmup_probes": 3, "rows": 8}])
def test_the_summary_is_the_classic_text(over):
    r = client().get("/api/v1/race/summary", params=qs({**SUMMARY, **over}))
    assert r.status_code == 200
    assert r.json() == {"text": classic_text(**over)}


def test_the_summary_says_what_the_classic_says():
    c = client()
    assert c.get("/api/v1/race/summary", params=qs({**SUMMARY, "rows": 1})).json()["text"] == "Add at least two configurations."
    assert "Set 'Probe every N'" in c.get("/api/v1/race/summary", params=qs({**SUMMARY, "probe_every": 0})).json()["text"]
    assert "3 configurations: 3 rounds and 8 probes" in c.get("/api/v1/race/summary", params=qs(SUMMARY)).json()["text"]


def test_missing_numbers_are_zero_and_missing_switches_off():
    r = client().get("/api/v1/race/summary", params=qs({"rows": 3}))
    assert r.json()["text"] == classic_text(rows=3, steps=0, probe_every=0, race_warmup_probes=0, race_patience=0,
                                           race_drop_lowest=False)


@pytest.mark.parametrize("over", [{"rows": -1}, {"rows": 65}, {"rows": "x"}, {"rows": "3.5"}, {"steps": "x"},
                                  {"race_follow": "1"}, {"race_pick": "yes"}, {"surprise": 1}])
def test_the_summary_refuses_bad_bodies(over):
    r = client().get("/api/v1/race/summary", params=qs({**SUMMARY, **over}))
    assert r.status_code == 400 and r.json()["error"] == "bad_request"


def test_the_summary_is_unavailable_without_the_classic_function():
    for classic in (None, {}.get):
        r = client(classic).get("/api/v1/race/summary", params=qs(SUMMARY))
        assert r.status_code == 503 and r.json()["error"] == "unavailable"


def test_the_summary_passes_exactly_the_body_to_the_classic_function():
    seen = []

    def fake(n, **kw):
        seen.append((n, kw))
        return "fake"

    r = client({"race_summary_text": fake}.get).get("/api/v1/race/summary", params=qs({**SUMMARY, "race_follow": True}))
    assert r.json() == {"text": "fake"}
    assert seen == [(3, {"steps": 3000, "probe_every": 250, "race_warmup_probes": 1, "race_patience": 3,
                         "race_drop_lowest": True, "race_follow": True, "race_pick": False, "race_patience_drop": False,
                         "race_patience_rising": False})]


def test_a_classic_function_that_raises_is_a_refusal_not_a_crash():
    def boom(n, **kw):
        raise ZeroDivisionError("x")

    r = client({"race_summary_text": boom}.get).get("/api/v1/race/summary", params=qs(SUMMARY))
    assert r.status_code == 400 and "ZeroDivisionError" in r.json()["message"]
