"""Test LoRAs on an instance: a job trained twice there is the newest run's (its files are the ones in the job folder)."""
import json

from test_test_routes import _pulled, draft_of, get, isolated_home, post, start, webui, world  # noqa: F401 (fixtures)

NEW = "vast-4242-vast-run-20261129-180000"


def test_a_job_run_twice_on_an_instance_is_tested_as_the_newest_run(world, monkeypatch):
    hist = world.root / "history"
    rec = json.loads((hist / f"{NEW}.json").read_text(encoding="utf-8"))
    old = {**rec, "id": "vast-4242-vast-run-20261101-000000", "started": rec["started"] - 86400}
    (hist / f"{old['id']}.json").write_text(json.dumps(old), encoding="utf-8")
    sent = []

    def start_remote(remote_of, iid, spec, *a, **k):
        sent.append(spec)
        return {"started": False, "test_id": None, "message": "not sent"}

    monkeypatch.setattr(webui, "lt_start_remote", start_remote)
    r = start(world, draft_of(world, keys=["job:vast-run::vast-run.safetensors"], target="4242"))
    assert sent, r.text
    assert [c["run_id"] for c in sent[0]["contestants"]] == [NEW]


def test_a_number_too_large_for_a_float_in_an_instance_test_breaks_nothing(world):
    """A test copied from an instance holds that instance's numbers: one no float holds is not a number."""
    huge = 10 ** 400
    t, _dir = _pulled(world, status={"state": "done", "done": huge, "total": huge, "started": huge, "finished": huge},
                spec={"name": "pulled", "contestants": [{"id": "c1", "label": "ok"}], "prompts": ["p"], "seeds": [1],
                      "prompt_kinds": ["face"], "strengths": [1.0, huge]},
                results={"cells": [{"contestant": "c1", "strength": huge, "prompt": 0, "seed": 1, "face": huge}]})
    r = get(world, "/tests")
    assert r.status_code == 200, r.text
    assert any(x["id"] == t for x in r.json()["tests"])
    page = get(world, f"/tests/4242/{t}")
    assert page.status_code == 200, page.text
    assert page.json()["spec"]["strengths"] == [1.0]
    r = post(world, f"/tests/4242/{t}/blind", {"x": {"contestant": "c1", "strength": huge},
                                               "y": {"contestant": "c1", "strength": 1.0}})
    assert r.status_code == 400, r.text
