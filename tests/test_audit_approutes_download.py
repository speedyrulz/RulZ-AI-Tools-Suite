"""A run downloaded from vast.ai: its folder's status.json carries the instance's run id, its record is "vast-<key>"."""
import json
from pathlib import Path

from test_app_runs_api import get, isolated_home, post, world  # noqa: F401 (fixtures)

from rulztrainer import history as H


def downloaded(world) -> tuple[str, Path]:
    """The finished demo run as the Fleet's download imports it: the record vast-9-finished, source vast, job_dir its folder."""
    r = world.info["runs"]["finished"]
    root = H.history_dir()
    rec = json.loads((root / f"{r['record']}.json").read_text(encoding="utf-8"))
    (root / f"{r['record']}.json").unlink()
    rid = "vast-9-finished"
    rec.update(id=rid, job_dir=r["folder"], source={"kind": "vast", "key": "9-finished", "instance": 9, "gpu": "RTX"})
    (root / f"{rid}.json").write_text(json.dumps(rec), encoding="utf-8")
    assert json.loads((Path(r["folder"]) / "status.json").read_text(encoding="utf-8"))["run_id"] != rid
    return f"history:{rid}", Path(r["folder"])


def test_a_downloaded_runs_folder_is_its_own(world):
    rid, folder = downloaded(world)
    st = get(world, f"/runs/{rid}/status").json()
    assert st["files"] is True and st["status"]["probes"]
    pics = get(world, f"/runs/{rid}/pictures").json()
    assert pics["source"] == "folder" and pics["probes"]


def test_a_downloaded_runs_files_can_be_used(world, monkeypatch, tmp_path):
    rid, folder = downloaded(world)
    plan = post(world, f"/runs/{rid}/trim", {"keep": 1, "apply": False})
    assert plan.status_code == 200, plan.text
    r = post(world, f"/runs/{rid}/report")
    assert "later run" not in r.text
    name = get(world, f"/runs/{rid}/saved").json()["groups"][0]["files"][0]["name"]
    r = post(world, f"/runs/{rid}/comfyui", {"name": name})
    assert "later run" not in r.text


def test_a_folder_a_later_run_took_is_still_not_this_runs(world):
    r = world.info["runs"]["finished"]
    p = Path(r["folder"]) / "status.json"
    st = json.loads(p.read_text(encoding="utf-8"))
    p.write_text(json.dumps({**st, "run_id": "finished-run-20990101-000000"}), encoding="utf-8")
    assert get(world, f"/runs/{r['id']}/status").json()["files"] is False
    assert post(world, f"/runs/{r['id']}/trim", {"keep": 1, "apply": False}).status_code == 409
