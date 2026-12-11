"""Phase 4, release 4a (Compare): GET /api/v1/compare/scale (the classic "Compare on one scale", ids only), the module
the classic page and the route share (rulztrainer/app/comparescale.py), and the `race` flag of a Runs list row. On the
fake runs of scripts/demo_runs.py, in a temporary folder."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import demo_runs  # noqa: E402

from rulztrainer.app import api, comparescale, live, runs  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    for k, v in demo_runs.env_for(tmp_path / "demo").items():
        monkeypatch.setenv(k, v)


@pytest.fixture
def world(tmp_path, monkeypatch):
    root = tmp_path / "demo"
    info = demo_runs.build(root)
    hooks = demo_runs.make_hooks(root, info, patch=monkeypatch)
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set(),
                   timing=live.Timing(hello_timeout=10.0, runs_every=0.05, queue_every=0.05, run_status_every=0.05,
                                      run_log_every=0.05, run_images_every=0.05, gpus_every=0.05, current_every=0.05,
                                      machine_every=0.5, ping_every=0.2))
    return SimpleNamespace(info=info, ui=ui, client=TestClient(app, base_url=BASE, client=HERE))


def scale(world, ids):
    return world.client.get("/api/v1/compare/scale", params={"runs": ",".join(ids)})


def rid(world, name):
    r = world.info["runs"][name]
    return r.get("id") or runs.local_id(r["folder"])


def test_the_classic_page_and_the_route_share_one_module():
    import webui

    assert webui.rescaled_runs is comparescale.rescaled_runs
    assert webui.history_label is comparescale.history_label
    assert webui.COMMON_SCALE_KEYS is comparescale.COMMON_SCALE_KEYS
    assert set(comparescale.default_scale()) == set(comparescale.COMMON_SCALE_KEYS)


def test_the_common_scale_is_the_trainers_defaults():
    from rulztrainer.config import TrainConfig

    d = TrainConfig()
    assert comparescale.default_scale() == {
        "face_scale_span": d.face_scale_span, "face_scale_curve": d.face_scale_curve,
        "body_scale_span": d.body_scale_span, "body_scale_curve": d.body_scale_curve, "face_weight": d.face_weight}


def test_a_run_with_raw_scores_is_rebuilt_exactly_as_the_classic_does(world):
    a, b = rid(world, "finished"), rid(world, "big")
    body = scale(world, [a, b]).json()
    assert body["unknown"] == [] and body["own"] == []
    assert set(body["runs"]) == {a, b}
    for r in (a, b):
        rec = world.ui.resolver.resolve(r).record
        (view,), left = comparescale.rescaled_runs([rec], comparescale.default_scale())
        assert left == []
        assert body["runs"][r]["probes"] == view["probes"]  # the very numbers of the classic Compare on one scale
        assert body["runs"][r]["probes"]["combined"], "a rebuilt series has points"
    assert body["scale"] == comparescale.default_scale()


def test_a_run_without_raw_scores_stays_on_its_own_scale_and_is_named(world):
    local, finished = rid(world, "local"), rid(world, "finished")
    body = scale(world, [finished, local]).json()
    assert list(body["runs"]) == [finished]
    assert [o["id"] for o in body["own"]] == [local]
    assert body["own"][0]["label"]  # a name to put in the note
    # a record without probe_raw says the same
    rec = world.ui.resolver.resolve(finished).record
    assert comparescale.rescaled_runs([{**rec, "probe_raw": {}}], comparescale.default_scale())[1] == [
        comparescale.history_label(rec)]


def test_a_queue_entry_and_a_gone_folder_are_answered(world):
    queued = f"queue:{world.info['queue'][0]}"
    gone = rid(world, "gone")
    body = scale(world, [queued, gone]).json()
    assert queued in [o["id"] for o in body["own"]]  # no record, no raw scores
    assert gone in body["runs"] or gone in [o["id"] for o in body["own"]]  # the record is all it needs


def test_unknown_ids_are_listed_and_the_rest_is_answered(world):
    good = rid(world, "finished")
    r = scale(world, ["history:nope", good, "queue:nope", "local:0123456789abcdef01234567", "bad"])
    assert r.status_code == 200
    body = r.json()
    assert body["unknown"] == ["history:nope", "queue:nope", "local:0123456789abcdef01234567", "bad"]
    assert list(body["runs"]) == [good]


def test_ids_only_no_path_is_ever_read(world, tmp_path):
    secret = tmp_path / "secret.json"
    secret.write_text("{}", encoding="utf-8")
    for bad in (str(secret), secret.as_posix(), "../secret.json", "..\\secret.json", "history:../../secret",
                "history:%2e%2e", "local:" + str(secret), "file:///etc/passwd", "C:/Windows/win.ini", "history:CON",
                "history:a b"):
        r = scale(world, [bad])
        assert r.status_code == 200, bad
        assert r.json()["unknown"] == [bad] and r.json()["runs"] == {} and r.json()["own"] == [], bad


def test_the_limits(world):
    assert world.client.get("/api/v1/compare/scale").status_code == 400
    assert world.client.get("/api/v1/compare/scale", params={"runs": ""}).status_code == 400
    assert world.client.get("/api/v1/compare/scale", params={"runs": " , ,"}).status_code == 400
    twelve = [f"history:x{n}" for n in range(12)]
    assert scale(world, twelve).status_code == 200
    r = scale(world, twelve + ["history:x12"])
    assert r.status_code == 400 and r.json()["error"] == "bad_request"
    # the same id twice is one run
    good = rid(world, "finished")
    assert scale(world, [good] * 20).status_code == 200


def test_a_race_is_rebuilt_with_its_configurations(world):
    race = rid(world, "race")
    body = scale(world, [race]).json()
    if race in body["runs"]:
        assert set(body["runs"][race]["probes"]) >= {"face", "body", "combined"}
    else:
        assert [o["id"] for o in body["own"]] == [race]


def test_the_list_flags_race_runs(world):
    listed = {r["id"]: r for r in world.client.get("/api/v1/runs").json()["runs"]}
    assert listed[rid(world, "race")]["race"] is True
    assert listed[rid(world, "race_pick")]["race"] is True
    assert listed[rid(world, "finished")]["race"] is False
    assert listed[rid(world, "local")]["race"] is False
    assert listed[rid(world, "gone")]["race"] is False
