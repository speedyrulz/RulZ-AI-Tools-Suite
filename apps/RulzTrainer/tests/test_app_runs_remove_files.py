"""Remove from the list with the files (rulztrainer/app/runremove.py; 4.137.0): the plan, which folders may be deleted
and which never, and what stays when something goes wrong. On the fake runs of scripts/demo_runs.py in a temporary
folder; the delete is the demo's own (inside that folder only), never a Recycle Bin."""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from rulztrainer import history as H  # noqa: E402
from rulztrainer.app import runremove, runs  # noqa: E402
from test_app_runs_api import get, go_live, isolated_home, post, rid_of, rows, world  # noqa: E402,F401


def plan_of(world, ids) -> dict:
    r = post(world, "/runs/remove-plan", {"ids": ids})
    assert r.status_code == 200, r.text
    return r.json()


def remove(world, plan: dict, ids=None):
    ids = ids if ids is not None else [r["id"] for r in plan["runs"]]
    return post(world, "/runs/remove", {"ids": ids, "files": True, "plan": {r["id"]: r["token"] for r in plan["runs"]}})


def tree(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))


def test_the_plan_says_what_would_go_and_changes_nothing(world):
    listed = rows(world)
    before = tree(world.root)
    plan = plan_of(world, list(listed))
    by_id = {r["id"]: r for r in plan["runs"]}
    failed = by_id[world.info["runs"]["failed"]["id"]]
    folder = Path(world.info["runs"]["failed"]["folder"])
    assert failed["files"] == "delete" and failed["why"] == ""
    assert failed["bytes"] == sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) > 0
    assert by_id[rid_of(world, "local")]["files"] == "delete"  # a job folder with no record
    assert by_id[world.info["runs"]["gone"]["id"]]["files"] == "none"  # a record whose folder is gone
    vast = by_id[world.info["runs"]["split_hi"]["id"]]  # a downloaded vast.ai run: the Fleet's files
    assert vast["files"] == "keep" and vast["why"] == runremove.VAST and vast["bytes"] == 0
    deleted = [r for r in plan["runs"] if r["files"] == "delete"]
    assert plan["folders"] == len(deleted) >= 15 and plan["bytes"] == sum(r["bytes"] for r in deleted)
    assert plan["disposal"] == ("recycle" if os.name == "nt" else "permanent")
    assert all("folder" not in r for r in plan["runs"]) and str(world.root) not in json.dumps(plan)  # (no path)
    assert tree(world.root) == before


def test_remove_with_files_deletes_the_planned_folders_and_nothing_else(world):
    keep = world.info["runs"]["finished"]["id"]
    keep_folder = Path(world.info["runs"]["finished"]["folder"])
    vast_folder = Path(world.info["runs"]["split_hi"]["folder"])
    ids = [i for i, r in rows(world).items() if i != keep and r["state"] != "running"]
    plan = plan_of(world, ids)
    going = {name: Path(r["folder"]) for name, r in world.info["runs"].items()
             if r.get("folder") and Path(r["folder"]).is_dir() and Path(r["folder"]) not in (keep_folder, vast_folder)}
    kept_before = tree(keep_folder)
    done = remove(world, plan).json()
    assert done["ok"] and done["failed"] == [] and done["skipped"] == []
    assert done["removed"] == len(ids)
    assert done["deleted"] == {"folders": plan["folders"], "bytes": plan["bytes"], "recycled": 0}
    gone = [n for n, f in going.items() if not f.exists()]
    assert len(gone) == plan["folders"] and "failed" in gone and "local" in gone
    assert tree(keep_folder) == kept_before and vast_folder.is_dir()  # an unticked run and a vast.ai download: whole
    after = rows(world)
    assert set(after) == {i for i, r in rows(world).items() if i == keep or r["state"] == "running"}
    assert (world.root / "output" / "_queue.json").is_file() and (world.root / "history").is_dir()
    out = world.root / "output"
    assert H.import_jobs(output=out, root=world.ui.resolver.history_root()) == 0  # nothing left to import


def _record(world, name: str) -> tuple[Path, dict]:
    path = world.ui.resolver.history_root() / f"{world.info['runs'][name]['record']}.json"
    return path, json.loads(path.read_text(encoding="utf-8"))


def test_a_record_that_points_outside_the_runs_folders_never_deletes_that_folder(world, tmp_path):
    """A record's job_dir is text in a JSON file: a folder outside the runs folders stays, whatever the record says."""
    path, rec = _record(world, "failed")
    elsewhere = tmp_path / "elsewhere" / "precious"
    elsewhere.mkdir(parents=True)
    (elsewhere / "status.json").write_text(json.dumps({"run_id": rec["id"], "step": 1}), encoding="utf-8")
    (elsewhere / "keep.txt").write_text("mine", encoding="utf-8")
    path.write_text(json.dumps({**rec, "job_dir": str(elsewhere)}), encoding="utf-8")
    rid = f"history:{rec['id']}"
    plan = plan_of(world, [rid])
    assert plan["runs"][0]["files"] == "keep" and plan["runs"][0]["why"] == runremove.OUTSIDE and plan["folders"] == 0
    done = remove(world, plan).json()
    assert done["removed"] == 1 and done["deleted"]["folders"] == 0 and rid not in rows(world)
    assert tree(elsewhere) == ["keep.txt", "status.json"]
    assert Path(world.info["runs"]["failed"]["folder"]).is_dir()  # (and the job folder of that name was not its own)


def test_a_record_with_an_empty_job_name_never_deletes_the_runs_folder(world):
    """output/<empty job name> is the runs folder itself: it is never a job folder to delete."""
    path, rec = _record(world, "failed")
    out = world.root / "output"
    (out / "status.json").write_text(json.dumps({"step": 1}), encoding="utf-8")
    made = {k: v for k, v in rec.items() if k != "job_dir"}
    made.update(job="", started=(rec.get("started") or 0) + 10**9)
    path.write_text(json.dumps(made), encoding="utf-8")
    before = tree(out)
    plan = plan_of(world, [f"history:{rec['id']}"])
    assert plan["runs"][0]["files"] in ("keep", "none") and plan["folders"] == 0
    remove(world, plan)
    assert tree(out) == before
    assert runremove.folder_refusal(out, [out], [world.root], set()) == runremove.OUTSIDE


def test_the_running_job_is_left_whole_and_stays_listed(world):
    go_live(world, "stopped")
    rid = world.info["runs"]["stopped"]["id"]
    folder = Path(world.info["runs"]["stopped"]["folder"])
    other = world.info["runs"]["failed"]["id"]
    plan = plan_of(world, [rid, other])
    assert [r["files"] for r in plan["runs"]] == ["skip", "delete"] and plan["runs"][0]["why"] == runremove.RUNNING
    done = remove(world, plan).json()
    assert done["skipped"] == [{"id": rid, "why": runremove.RUNNING}] and done["removed"] == 1
    assert (folder / "status.json").is_file() and rid in rows(world)


def test_a_folder_that_holds_other_job_folders_or_is_in_use_is_kept(world):
    rid = world.info["runs"]["failed"]["id"]
    folder = Path(world.info["runs"]["failed"]["folder"])
    inner = folder / "another-job"
    inner.mkdir()
    (inner / "status.json").write_text(json.dumps({"step": 3}), encoding="utf-8")
    plan = plan_of(world, [rid])
    assert plan["runs"][0]["files"] == "keep" and plan["runs"][0]["why"] == runremove.HOLDS
    assert remove(world, plan).json()["deleted"]["folders"] == 0 and (inner / "status.json").is_file()
    # a waiting or running run that uses a folder's name keeps the folder
    other = world.info["runs"]["stopped"]["id"]
    name = Path(world.info["runs"]["stopped"]["folder"]).name
    world.hooks.busy_job_names = lambda: {name}
    plan = plan_of(world, [other])
    assert plan["runs"][0]["files"] == "keep" and plan["runs"][0]["why"] == runremove.IN_USE
    assert remove(world, plan).json()["removed"] == 1 and Path(world.info["runs"]["stopped"]["folder"]).is_dir()


def test_a_run_that_changed_since_the_plan_is_left_alone(world):
    """The plan's token is checked per run right before the delete: a new run trained in the folder meanwhile is not
    the run that was ticked."""
    rid = world.info["runs"]["failed"]["id"]
    other = world.info["runs"]["stopped"]["id"]
    folder = Path(world.info["runs"]["failed"]["folder"])
    plan = plan_of(world, [rid, other])
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    (folder / "status.json").write_text(json.dumps({**status, "run_id": "failed-run-20270101-000000"}), encoding="utf-8")
    done = remove(world, plan).json()
    assert done["failed"] == [{"id": rid, "why": runremove.CHANGED}] and done["removed"] == 1
    assert (folder / "status.json").is_file() and rid in rows(world) and other not in rows(world)
    # a token that is not the plan's, or none: nothing of that run goes
    again = plan_of(world, [rid])
    bad = post(world, "/runs/remove", {"ids": [rid], "files": True, "plan": {rid: "x" * 32}}).json()
    assert bad["failed"] == [{"id": rid, "why": runremove.CHANGED}] and folder.is_dir()
    assert post(world, "/runs/remove", {"ids": [rid], "files": True}).status_code == 400
    assert post(world, "/runs/remove", {"ids": [rid], "files": True, "plan": {}}).status_code == 400
    assert post(world, "/runs/remove", {"ids": [rid], "files": "yes", "plan": {rid: again["runs"][0]["token"]}}).status_code == 400
    assert folder.is_dir() and rid in rows(world)


def test_a_folder_that_could_not_be_deleted_keeps_its_run_listed(world):
    rid = world.info["runs"]["failed"]["id"]
    other = world.info["runs"]["stopped"]["id"]
    folder = Path(world.info["runs"]["failed"]["folder"])
    real = world.hooks.dispose_folder

    def dispose(path):
        if Path(path).name == folder.name:
            raise PermissionError(13, "The file is in use", str(Path(path) / "lora.safetensors"))
        return real(path)

    world.hooks.dispose_folder = dispose
    plan = plan_of(world, [rid, other])
    done = remove(world, plan).json()
    assert done["removed"] == 1 and done["deleted"]["folders"] == 1
    (fail,) = done["failed"]
    assert fail["id"] == rid and "could not be deleted" in fail["why"] and "lora.safetensors" in fail["why"]
    assert str(world.root) not in fail["why"]  # (the file's name, not the path)
    assert rid in rows(world) and folder.is_dir() and other not in rows(world)
    world.hooks.dispose_folder = None
    assert remove(world, plan_of(world, [rid])).status_code == 503 and folder.is_dir()


def test_a_delete_that_raises_anything_fails_that_run_only(world):
    """Not an OSError either: the request still answers, the other run goes, and no path reaches the page."""
    rid = world.info["runs"]["failed"]["id"]
    other = world.info["runs"]["stopped"]["id"]
    folder = Path(world.info["runs"]["failed"]["folder"])
    real = world.hooks.dispose_folder

    def dispose(path):
        if Path(path).name == folder.name:
            raise RuntimeError(f"broke at {path}")
        return real(path)

    world.hooks.dispose_folder = dispose
    r = remove(world, plan_of(world, [rid, other]))
    assert r.status_code == 200
    done = r.json()
    assert done["removed"] == 1 and [f["id"] for f in done["failed"]] == [rid]
    assert "RuntimeError" in done["failed"][0]["why"] and str(world.root) not in done["failed"][0]["why"]
    assert rid in rows(world) and folder.is_dir() and other not in rows(world)


def test_the_demo_delete_stays_inside_the_demo(world, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(OSError):
        world.hooks.dispose_folder(outside)
    with pytest.raises(OSError):
        world.hooks.dispose_folder(world.root / "output")
    assert outside.is_dir() and (world.root / "output").is_dir()


def test_what_is_never_a_folder_to_delete(tmp_path):
    out = tmp_path / "app" / "output"
    job = out / "job"
    (job / "samples").mkdir(parents=True)
    (job / "status.json").write_text("{}", encoding="utf-8")
    app, hist = tmp_path / "app", out / "_history"
    hist.mkdir()
    ok = lambda f, roots=(out,), keep=(app, hist), busy=frozenset(): runremove.folder_refusal(f, list(roots), list(keep), set(busy))  # noqa: E731
    assert ok(job) == ""
    assert ok(out) == runremove.OUTSIDE  # a runs folder itself
    assert ok(app) == runremove.OUTSIDE and ok(tmp_path / "elsewhere") == runremove.OUTSIDE
    assert ok(out / ".." / "output" / "job") == ""  # (the real path is what counts)
    assert ok(job, keep=(app, job / "samples")) == runremove.PROTECTED  # something of the trainer's inside it
    assert ok(job, roots=(out, job / "deeper")) == runremove.PROTECTED  # another runs folder inside it
    assert ok(job, busy={"job"}) == runremove.IN_USE
    link = out / "link"
    try:
        os.symlink(job, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("no symlinks here")
    assert ok(link) == runremove.LINK and job.is_dir()
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, out / "to-outside", target_is_directory=True)
    assert ok(out / "to-outside") == runremove.LINK
    assert ok(out / "to-outside" / "x") == runremove.OUTSIDE  # reached through a link: its real place is outside
    assert runs.local_token(job) == H.folder_key(job)


@pytest.mark.parametrize("name", [H.HIDDEN_FOLDERS, H.HIDDEN_VAST])
@pytest.mark.parametrize("files", [True, False])
def test_nothing_goes_while_a_list_of_removed_runs_is_held(world, monkeypatch, name, files):
    """Another program holds a hidden list: the removal is refused before a folder or a record goes, and says so."""
    rid = world.info["runs"]["failed"]["id"]
    folder = Path(world.info["runs"]["failed"]["folder"])
    plan = plan_of(world, [rid])
    read = Path.read_text

    def held(self, *a, **k):
        if self.name == name:
            raise PermissionError(13, "held", str(self))
        return read(self, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", held)
        got = remove(world, plan) if files else post(world, "/runs/remove", {"ids": [rid]})
    assert got.status_code == 409 and "nothing was removed" in got.text
    assert folder.is_dir() and rid in rows(world)
