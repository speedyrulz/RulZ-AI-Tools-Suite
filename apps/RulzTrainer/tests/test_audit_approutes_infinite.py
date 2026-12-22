"""A setting written as .inf in a config file (the trainer takes it: hull_clip .inf is no clipping) is shown as text, as
the draft shows it: JSON has no infinity, and the run's page failed on it."""
import json

import pytest
from test_app_runs_api import get, world  # noqa: F401 (world: the fixture)

from rulztrainer import history as H


@pytest.fixture
def run_id(world):  # noqa: F811
    rid = world.info["runs"]["finished"]["id"]
    path = H.history_dir() / f"{rid.split(':', 1)[1]}.json"
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["config_all"] = {**(rec.get("config_all") or rec["config"]), "hull_clip": float("inf")}
    rec["config"] = {**rec["config"], "probe_cfg": float("inf")}
    path.write_text(json.dumps(rec), encoding="utf-8")
    return rid


def test_the_settings_of_a_run_with_an_infinite_setting(world, run_id):  # noqa: F811
    r = get(world, f"/runs/{run_id}/config")
    assert r.status_code == 200, r.text
    assert r.json()["config"]["hull_clip"] == "inf" and "hull_clip" in r.json()["changed"]


def test_the_status_of_a_run_with_an_infinite_setting(world, run_id):  # noqa: F811
    r = get(world, f"/runs/{run_id}/status")
    assert r.status_code == 200, r.text
    assert r.json()["record"]["config"]["probe_cfg"] == "inf"


def test_compare_settings_with_an_infinite_setting(world, run_id):  # noqa: F811
    r = get(world, f"/compare/settings?runs={run_id},{world.info['runs']['finished_b']['id']}")
    assert r.status_code == 200, r.text


def test_the_settings_of_a_running_vast_run_with_an_infinite_setting():
    from types import SimpleNamespace

    from rulztrainer.app import remoterun

    run = SimpleNamespace(fleet_record=lambda: {"config": {"hull_clip": float("inf"), "steps": 7}})
    got = remoterun.config_answer(run)
    assert got["config"] == {"hull_clip": "inf", "steps": 7} and "hull_clip" in got["changed"]
    json.dumps(got, allow_nan=False)  # (what the answer is written with)
