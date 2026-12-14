"""The helper's `history` command and bridge.history_runs, run on fake records through COPIES of the trainer's real
history / votes / likeness modules (no torch: those modules import none)."""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from rulz_optimizer import _trainer_helper, bridge, yourruns

REAL = Path(__file__).resolve().parents[2] / "RulzTrainer" / "rulztrainer"
# what history.py, votes.py and rescore() import, and what those import
MODULES = ("history.py", "votes.py", "likeness.py", "likeness_export.py", "clarity.py", "storage.py",
           "trainclock.py", "train_queue.py")
OLD = 1_600_000_000  # a file time long before any test run (seconds)

SCALE = {"face": [60.0, 80.0], "body": [75.0, 90.0], "span": {"face": 1.35, "body": 1.35},
         "curve": {"face": 1.5, "body": 1.5}}


def make_trainer(tmp_path: Path, modules=MODULES) -> bridge.TrainerInstall:
    root = tmp_path / "trainer"
    pkg = root / "rulztrainer"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('__version__ = "4.110.1"\n', encoding="utf-8")
    (pkg / "config.py").write_text("", encoding="utf-8")
    for name in modules:
        shutil.copyfile(REAL / name, pkg / name)
    return bridge.TrainerInstall(root, Path(sys.executable), "4.110.1")


@pytest.fixture(autouse=True)
def trainer_home(tmp_path, monkeypatch):
    """The trainer's per-user storage.json (which can point the history elsewhere) is never the real one."""
    home = tmp_path / "trainer_home"
    home.mkdir()
    monkeypatch.setenv("RULZ_TRAINER_HOME", str(home))
    bridge.HISTORY_CACHE.clear()
    return home


def record(rid, job="elena_v1", arch="krea2", state="finished", started=1000.0, raw=None, config_all=None,
           config=None, names=None, job_dir=None):
    cfg_all = {"job_name": job, "optimizer": "adamw", "learning_rate": 1e-4, "lora_rank": 16, "lora_alpha": 16.0,
               "network_type": "lora", "warmup_steps": 50, "trigger_word": "elena", "face_model": "buffalo_l",
               "body_score": "appearance", "steps": 1000, "save_every": 100,
               "datasets": [{"path": "F:\\data\\nvrss_elena", "repeats": 1}]}
    if config_all is not None:
        cfg_all = config_all
    if raw is None:
        raw = [{"step": 0, "face": 60.0, "body": 75.0, "scale": SCALE}, {"step": 100, "face": 72.0, "body": 85.0},
               {"step": 200, "face": 70.0, "body": 84.0}]
    return {"version": 1, "id": rid, "job": job, "job_dir": job_dir or f"C:\\out\\{job}", "label": "", "arch": arch,
            "started": started, "updated": started, "state": state, "step": 200, "total": 1000,
            "config": config if config is not None else {"job_name": job, "probe_ema": 0.5, "lora_rank": 16},
            "config_all": cfg_all, "identity": {}, "probes": {"combined": [[100, 50.0]]},
            "probe_raw": {"names": names or [], "records": raw}}


def write_history(folder: Path, records, votes=None):
    folder.mkdir(parents=True, exist_ok=True)
    for rec in records:
        (folder / f"{rec['id']}.json").write_text(json.dumps(rec), encoding="utf-8")
    if votes is not None:
        (folder / "_votes.json").write_text(json.dumps(votes), encoding="utf-8")
    for p in folder.iterdir():
        os.utime(p, (OLD, OLD))
    os.utime(folder, (OLD, OLD))  # the folder's own time is part of the cache key too (a deleted run changes it)


def vote(a, b, winner, step_a=100, step_b=100, blind=True, probe="face", seed=1, kind_b="probe"):
    item_b = {"kind": "probe", "run": b, "step": step_b} if kind_b == "probe" else \
        {"kind": "test", "test": "t1", "contestant": "x", "strength": 1.0}
    return {"a": {"kind": "probe", "run": a, "step": step_a}, "b": item_b, "winner": winner, "probe": probe,
            "seed": seed, "blind": blind}


def run_helper(inst):
    code, text = bridge._run([str(inst.python), str(bridge.HELPER), "history", str(inst.root)], inst.root, 120)
    return code, json.loads(text.strip().splitlines()[-1])


def snapshot(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in sorted(folder.rglob("*")) if p.is_file()}


# ---- the helper's output

def test_shape_best_and_subject_fields(tmp_path):
    inst = make_trainer(tmp_path)
    hist = inst.root / "output" / "_history"
    write_history(hist, [record("r1")])
    code, out = run_helper(inst)
    assert code == 0 and out["ok"] is True and out["votes"] is True
    assert Path(out["history_dir"]) == hist
    [run] = out["runs"]
    assert set(run) >= {"id", "job", "job_dir", "arch", "state", "started", "step", "total", "race", "config",
                        "datasets", "best", "votes", "trigger"}
    assert run["id"] == "r1" and run["arch"] == "krea2" and run["race"] is False and run["votes"] == []
    assert run["datasets"] == ["nvrss_elena"] and run["trigger"] == "elena"
    # only the copyable keys and the subject / scoring keys; no steps, datasets or config_all dump
    assert set(run["config"]) == {"optimizer", "learning_rate", "lora_rank", "lora_alpha", "network_type",
                                  "warmup_steps", "trigger_word", "face_model", "body_score"}
    best = run["best"]
    # unsmoothed: with the run's smoothing (0.5) the best would be the last probe (200); raw it is 100
    assert best["step"] == 100
    assert 0 < best["combined"] < 100
    assert best["combined"] == pytest.approx(0.7 * best["face"] + 0.3 * best["body"], abs=0.11)
    assert "probe_raw" not in json.dumps(out) and "config_all" not in json.dumps(out)


def test_record_without_scale_has_no_best(tmp_path):
    inst = make_trainer(tmp_path)
    raw = [{"step": 0, "face": 60.0, "body": 75.0}, {"step": 100, "face": 72.0, "body": 85.0}]
    write_history(inst.root / "output" / "_history", [record("r1", raw=raw)])
    _, out = run_helper(inst)
    assert out["runs"][0]["best"] is None


def test_race_flagged_by_config_or_names(tmp_path):
    inst = make_trainer(tmp_path)
    cfg_race = dict(record("x")["config_all"], race=[{"name": "a"}])
    write_history(inst.root / "output" / "_history",
                  [record("r1"), record("r2", config_all=cfg_race), record("r3", names=["fast", "slow"])])
    _, out = run_helper(inst)
    race = {r["id"]: r["race"] for r in out["runs"]}
    assert race == {"r1": False, "r2": True, "r3": True}
    assert all(r["best"] is None for r in out["runs"] if r["race"])


def test_votes_counting_and_skips(tmp_path):
    inst = make_trainer(tmp_path)
    votes = [
        vote("r1", "r2", "b"),  # replaced by the later vote of the same comparison
        vote("r1", "r2", "a"),
        vote("r1", "r3", "tie", probe="body"),
        vote("r2", "r3", "bad"),
        vote("r1", "r1", "a", step_b=200),  # same run: skipped
        vote("r1", "", "a", kind_b="test"),  # a Test LoRAs column: skipped
        vote("r3", "r2", "a", blind=False),  # not blind: does not count
    ]
    write_history(inst.root / "output" / "_history", [record("r1"), record("r2"), record("r3")], votes)
    _, out = run_helper(inst)
    by = {r["id"]: sorted((v["opponent"], v["result"]) for v in r["votes"]) for r in out["runs"]}
    assert by["r1"] == [("r2", "won"), ("r3", "tie")]
    assert by["r2"] == [("r1", "lost"), ("r3", "bad")]
    assert by["r3"] == [("r1", "tie"), ("r2", "bad")]


def test_old_trainer_without_votes_module(tmp_path):
    inst = make_trainer(tmp_path, tuple(m for m in MODULES if m != "votes.py"))
    write_history(inst.root / "output" / "_history", [record("r1")], [vote("r1", "r2", "a")])
    code, out = run_helper(inst)
    assert code == 0 and out["ok"] is True and out["votes"] is False and out["runs"][0]["votes"] == []


def test_trainer_without_history_module(tmp_path):
    inst = make_trainer(tmp_path, ())
    code, out = run_helper(inst)
    assert code == 1 and out == {"ok": False, "message": _trainer_helper.HISTORY_MISSING}


def test_broken_record_skipped_and_bad_raw_gives_no_best(tmp_path):
    inst = make_trainer(tmp_path)
    broken = record("r2", config=[1, 2])  # "config" not a mapping: the entry cannot be built
    odd_raw = record("r3", raw=[{"step": 0, "face": "x", "body": 75.0, "scale": SCALE}])
    write_history(inst.root / "output" / "_history", [record("r1"), broken, odd_raw])
    (inst.root / "output" / "_history" / "junk.json").write_text("{not json", encoding="utf-8")
    _, out = run_helper(inst)
    ids = {r["id"]: r for r in out["runs"]}
    assert set(ids) == {"r1", "r3"} and ids["r3"]["best"] is None


def test_record_without_config_all_offers_no_recipe_keys(tmp_path):
    inst = make_trainer(tmp_path)
    rec = record("r1", config={"job_name": "j", "lora_rank": 8, "face_model": "antelopev2", "body_score": "anchored"})
    rec.pop("config_all")
    write_history(inst.root / "output" / "_history", [rec])
    _, out = run_helper(inst)
    [run] = out["runs"]
    assert run["config"] == {"face_model": "antelopev2", "body_score": "anchored"}
    assert run["datasets"] == [] and run["trigger"] == ""


def test_trigger_from_dataset_entry_and_posix_paths(tmp_path):
    inst = make_trainer(tmp_path)
    cfg = dict(record("x")["config_all"], trigger_word="",
               datasets=[{"path": "/workspace/data/Elena Set/", "trigger": "ElenaX"}, {"path": "/w/other"}])
    write_history(inst.root / "output" / "_history", [record("r1", config_all=cfg)])
    _, out = run_helper(inst)
    assert out["runs"][0]["datasets"] == ["Elena Set", "other"] and out["runs"][0]["trigger"] == "ElenaX"


def test_vast_record_alias_from_download_folder(tmp_path):
    inst = make_trainer(tmp_path)
    folder = tmp_path / "vast_dl" / "job"
    folder.mkdir(parents=True)
    (folder / "status.json").write_text(json.dumps({"run_id": "elena-20261201-1"}), encoding="utf-8")
    write_history(inst.root / "output" / "_history", [record("vast-abc", job_dir=str(folder)), record("r1")])
    _, out = run_helper(inst)
    ids = {r["id"]: r for r in out["runs"]}
    assert ids["vast-abc"]["alias"] == "elena-20261201-1" and "alias" not in ids["r1"]
    assert yourruns.arch_map(out)["elena-20261201-1"] == "krea2"
    assert str(folder / "status.json") in out["status_files"]


def put_status(folder: Path, rid: str, when=OLD) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "status.json"
    path.write_text(json.dumps({"run_id": rid, "done": True}), encoding="utf-8")
    os.utime(path, (when, when))
    return path


def test_alias_only_for_the_newest_record_of_a_folder(tmp_path):
    inst = make_trainer(tmp_path)
    folder = tmp_path / "out" / "elena"
    put_status(folder, "elena-20261202-1")  # the folder now holds the newer run, trained on vast.ai and pulled
    write_history(inst.root / "output" / "_history",
                  [record("vast-old", job_dir=str(folder), started=1000.0),
                   record("vast-new", job_dir=str(folder) + os.sep, started=2000.0),  # the same folder, written apart
                   record("r1", job_dir=str(tmp_path / "out" / "nofolder"))])
    _, out = run_helper(inst)
    ids = {r["id"]: r for r in out["runs"]}
    assert ids["vast-new"]["alias"] == "elena-20261202-1"
    assert "alias" not in ids["vast-old"] and "alias" not in ids["r1"]
    # one read per folder; the missing status of r1's folder is listed too, so its appearing is noticed
    # one read per folder; a non-vast folder's config.yaml too (its time decides the alias), so a re-run is noticed
    assert len(out["status_files"]) == 3
    assert str(tmp_path / "out" / "nofolder" / "config.yaml") in out["status_files"]
    assert str(tmp_path / "out" / "nofolder" / "status.json") in out["status_files"]


def put_config(folder: Path, when: float) -> Path:
    """The run folder's config.yaml, saved (by the trainer, as the run starts) at `when`."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "config.yaml"
    path.write_text("job_name: x\n", encoding="utf-8")
    os.utime(path, (when, when))
    return path


def test_imported_and_normal_records_get_their_folder_run_id(tmp_path):
    inst = make_trainer(tmp_path)
    imp, here, same = tmp_path / "imp", tmp_path / "here", tmp_path / "same"
    put_status(imp, "elena-20261130-1")  # the id the trainer gave the run; its import is "...-imported"
    put_status(here, "elena-20261203-9")
    put_status(same, "r-same")
    # the runs that wrote these statuses saved config.yaml as they started (the records start at 1000.0)
    for folder in (imp, here, same):
        put_config(folder, 1000.0 + 5)
    write_history(inst.root / "output" / "_history",
                  [record("elena-20261130-2-imported", job_dir=str(imp)), record("r-here", job_dir=str(here)),
                   record("r-same", job_dir=str(same)), record("r-old", job_dir=str(here), started=10.0)])
    _, out = run_helper(inst)
    ids = {r["id"]: r for r in out["runs"]}
    assert ids["elena-20261130-2-imported"]["alias"] == "elena-20261130-1"
    assert ids["r-here"]["alias"] == "elena-20261203-9" and "alias" not in ids["r-old"]
    assert "alias" not in ids["r-same"]  # its own id: no alias


def test_status_of_a_later_run_without_a_record_is_no_alias(tmp_path):
    inst = make_trainer(tmp_path)
    here, gone, edge, dl = tmp_path / "here", tmp_path / "gone", tmp_path / "edge", tmp_path / "dl"
    t0 = 1_700_000_000.0
    put_status(here, "elena-20261210-3")  # written by a later re-run in the same folder that has no record yet
    put_config(here, t0 + 86_400)
    put_status(gone, "elena-20261210-4")  # no config.yaml: nothing ties the status to the record
    put_status(edge, "elena-20261210-5")
    put_config(edge, t0 + _trainer_helper.FOLDER_MARK_WINDOW)
    put_status(dl, "inst-run-1")  # a vast.ai download folder: config.yaml has the download time, the rule is unchanged
    put_config(dl, t0 + 86_400)
    write_history(inst.root / "output" / "_history",
                  [record("r-here", job_dir=str(here), started=t0), record("r-gone", job_dir=str(gone), started=t0),
                   record("r-edge", job_dir=str(edge), started=t0), record("vast-dl", job_dir=str(dl), started=t0),
                   record("r-nostart", job_dir=str(tmp_path / "ns"), started=None)])
    put_status(tmp_path / "ns", "elena-20261210-6")
    put_config(tmp_path / "ns", t0)
    _, out = run_helper(inst)
    ids = {r["id"]: r for r in out["runs"]}
    assert "alias" not in ids["r-here"] and "alias" not in ids["r-gone"] and "alias" not in ids["r-nostart"]
    assert ids["r-edge"]["alias"] == "elena-20261210-5"  # within the window
    assert ids["vast-dl"]["alias"] == "inst-run-1"


def test_folder_mark_window_matches_yourruns():
    assert _trainer_helper.FOLDER_MARK_WINDOW == yourruns.FOLDER_MARK_WINDOW


def test_relative_job_dir_is_resolved_against_the_trainer_root(tmp_path):
    from rulz_optimizer import marks

    inst = make_trainer(tmp_path)
    write_history(inst.root / "output" / "_history",
                  [record("r-rel", job_dir=os.path.join("output", "rel")), record("r-none", job_dir=None)])
    hist = inst.root / "output" / "_history"
    data = json.loads((hist / "r-none.json").read_text(encoding="utf-8"))
    data["job_dir"] = ""
    (hist / "r-none.json").write_text(json.dumps(data), encoding="utf-8")
    os.utime(hist / "r-none.json", (OLD, OLD))
    os.utime(hist, (OLD, OLD))
    _, out = run_helper(inst)
    ids = {r["id"]: r for r in out["runs"]}
    assert ids["r-rel"]["job_dir"] == str(inst.root / "output" / "rel")
    assert marks.folder_key(ids["r-rel"]["job_dir"]) == marks.folder_key(inst.root / "output" / "rel")
    assert ids["r-none"]["job_dir"] == ""


def test_alias_never_another_records_id_nor_for_a_running_folder(tmp_path):
    inst = make_trainer(tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    put_status(a, "r-a1")  # names the OLDER record of the folder: not given to the newer one as well
    put_status(b, "x-1")
    write_history(inst.root / "output" / "_history",
                  [record("r-a1", job_dir=str(a), started=1.0), record("r-a2", job_dir=str(a), started=2.0),
                   record("r-b", job_dir=str(b), state="running")])
    _, out = run_helper(inst)
    assert not any("alias" in r for r in out["runs"])
    assert out["status_files"] == [str(a / "config.yaml"), str(a / "status.json")]  # a running folder's is not read


def test_history_folder_chosen_in_storage_json(tmp_path, trainer_home):
    inst = make_trainer(tmp_path)
    chosen = tmp_path / "elsewhere"
    write_history(chosen, [record("r9")])
    write_history(inst.root / "output" / "_history", [record("r1")])
    (trainer_home / "storage.json").write_text(json.dumps({"history_dir": str(chosen)}), encoding="utf-8")
    _, out = run_helper(inst)
    assert Path(out["history_dir"]) == chosen and [r["id"] for r in out["runs"]] == ["r9"]
    assert Path(out["storage_file"]) == trainer_home / "storage.json"


def test_read_only(tmp_path):
    inst = make_trainer(tmp_path)
    hist = inst.root / "output" / "_history"
    write_history(hist, [record("r1"), record("vast-x", job_dir=str(tmp_path / "gone")), record("r2")],
                  [vote("r1", "r2", "a")])
    (hist / "r1").mkdir()  # the kept probe images folder of a run
    (hist / "r1" / "p.png").write_bytes(b"png")
    before, trainer_before = snapshot(hist), snapshot(inst.root)
    code, _ = run_helper(inst)
    assert code == 0
    assert snapshot(hist) == before  # no new lock, marker, import or label file; nothing rewritten
    assert snapshot(inst.root) == trainer_before  # not even a __pycache__ folder
    assert not (inst.root / "output" / "_history" / "_votes.lock").exists()


def test_copyable_matches_yourruns():
    assert _trainer_helper.COPYABLE == yourruns.COPYABLE


def test_missing_root_argument():
    assert _trainer_helper.main(["x", "history"]) == 1


# ---- bridge.history_runs: cache

def counting_run(monkeypatch):
    calls = []
    real = bridge._run

    def fake(args, cwd, timeout):
        calls.append((args, timeout))
        return real(args, cwd, timeout)

    monkeypatch.setattr(bridge, "_run", fake)
    return calls


def test_bridge_parses_and_caches(tmp_path, monkeypatch):
    inst = make_trainer(tmp_path)
    hist = inst.root / "output" / "_history"
    write_history(hist, [record("r1")])
    calls = counting_run(monkeypatch)
    first = bridge.history_runs(inst)
    assert first["ok"] is True and [r["id"] for r in first["runs"]] == ["r1"]
    assert calls[0][0][2] == "history" and calls[0][1] == bridge.HISTORY_TIMEOUT == 120
    assert bridge.history_runs(inst) is first and len(calls) == 1  # nothing changed: no helper run
    # a new run in the folder: asked again
    write_history(hist, [record("r2", started=2000.0)])
    second = bridge.history_runs(inst)
    assert len(calls) == 2 and {r["id"] for r in second["runs"]} == {"r1", "r2"}
    # a new vote: asked again
    (hist / "_votes.json").write_text(json.dumps([vote("r1", "r2", "a")]), encoding="utf-8")
    os.utime(hist / "_votes.json", (OLD + 5, OLD + 5))
    third = bridge.history_runs(inst)
    assert len(calls) == 3 and third["runs"][0]["votes"]


def test_bridge_asks_again_when_the_history_folder_setting_changes(tmp_path, monkeypatch, trainer_home):
    inst = make_trainer(tmp_path)
    write_history(inst.root / "output" / "_history", [record("r1")])
    chosen = tmp_path / "elsewhere"
    write_history(chosen, [record("r9")])
    calls = counting_run(monkeypatch)
    assert [r["id"] for r in bridge.history_runs(inst)["runs"]] == ["r1"]
    storage = trainer_home / "storage.json"
    storage.write_text(json.dumps({"history_dir": str(chosen)}), encoding="utf-8")
    os.utime(storage, (OLD, OLD))
    assert [r["id"] for r in bridge.history_runs(inst)["runs"]] == ["r9"] and len(calls) == 2


def test_bridge_does_not_keep_a_fresh_folder_or_a_failure(tmp_path, monkeypatch):
    inst = make_trainer(tmp_path)
    hist = inst.root / "output" / "_history"
    write_history(hist, [record("r1")])
    os.utime(hist / "r1.json")  # written "now": it may have changed while the helper read it
    calls = counting_run(monkeypatch)
    bridge.history_runs(inst)
    bridge.history_runs(inst)
    assert len(calls) == 2
    monkeypatch.setattr(bridge, "_run", lambda *a: (1, '{"ok": false, "message": "nope"}'))
    assert bridge.history_runs(inst) == {"ok": False, "message": "nope"}
    assert str(inst.root) not in bridge.HISTORY_CACHE


def test_bridge_failure_messages(tmp_path, monkeypatch):
    inst = make_trainer(tmp_path, ())
    assert bridge.history_runs(inst) == {"ok": False, "message": _trainer_helper.HISTORY_MISSING}
    assert str(inst.root) not in bridge.HISTORY_CACHE
    monkeypatch.setattr(bridge, "_run", lambda *a: (-1, "Timed out"))
    assert bridge.history_runs(inst) == {"ok": False, "message": "Reading your runs took too long."}
    monkeypatch.setattr(bridge, "_run", lambda *a: (0, "garbage"))
    assert bridge.history_runs(inst)["ok"] is False
    monkeypatch.setattr(bridge, "_run", lambda *a: (0, '{"ok": true}'))
    assert bridge.history_runs(inst)["ok"] is False


def test_bridge_asks_again_when_a_status_file_changes_or_appears(tmp_path, monkeypatch):
    inst = make_trainer(tmp_path)
    hist = inst.root / "output" / "_history"
    a, b = tmp_path / "a", tmp_path / "b"
    put_status(a, "vast-inst-1")
    write_history(hist, [record("vast-x", job_dir=str(a)), record("vast-y", job_dir=str(b))])
    calls = counting_run(monkeypatch)
    first = bridge.history_runs(inst)
    assert {r["id"]: r.get("alias") for r in first["runs"]} == {"vast-x": "vast-inst-1", "vast-y": None}
    assert bridge.history_runs(inst) is first and len(calls) == 1  # nothing changed: kept
    put_status(a, "vast-inst-2", OLD + 7)  # the folder's run changed
    second = bridge.history_runs(inst)
    assert len(calls) == 2 and {r["id"]: r.get("alias") for r in second["runs"]}["vast-x"] == "vast-inst-2"
    assert bridge.history_runs(inst) is second and len(calls) == 2
    put_status(b, "vast-inst-3")  # a status appears where there was none
    third = bridge.history_runs(inst)
    assert len(calls) == 3 and {r["id"]: r.get("alias") for r in third["runs"]}["vast-y"] == "vast-inst-3"
    (b / "status.json").unlink()  # and goes away
    fourth = bridge.history_runs(inst)
    assert len(calls) == 4 and {r["id"]: r.get("alias") for r in fourth["runs"]}["vast-y"] is None
    assert bridge.history_runs(inst) is fourth and len(calls) == 4


def test_bridge_does_not_keep_an_answer_whose_status_is_fresh(tmp_path, monkeypatch):
    inst = make_trainer(tmp_path)
    a = tmp_path / "a"
    status = put_status(a, "vast-inst-1")
    os.utime(status)  # written "now": it may have changed while the helper read it
    write_history(inst.root / "output" / "_history", [record("vast-x", job_dir=str(a))])
    calls = counting_run(monkeypatch)
    bridge.history_runs(inst)
    bridge.history_runs(inst)
    assert len(calls) == 2


def test_bridge_key_of_an_answer_without_status_files(tmp_path):
    inst = make_trainer(tmp_path)
    assert bridge._history_key(inst, {"history_dir": ""})[5] == ()
    assert bridge._history_key(inst, {"history_dir": "", "status_files": "junk"})[5] == ()
    assert bridge._history_key(inst, {"history_dir": ""})[6] == ()


def test_bridge_does_not_keep_an_answer_read_while_a_run_was_deleted(tmp_path, monkeypatch):
    inst = make_trainer(tmp_path)
    hist = inst.root / "output" / "_history"
    write_history(hist, [record("r1"), record("r2", started=2000.0)])
    calls = []
    real = bridge._run

    def deleting(args, cwd, timeout):
        calls.append(1)
        result = real(args, cwd, timeout)
        if len(calls) == 1:
            (hist / "r2.json").unlink()  # deleted while the helper ran: its answer still holds r2
        return result

    monkeypatch.setattr(bridge, "_run", deleting)
    first = bridge.history_runs(inst)
    assert {r["id"] for r in first["runs"]} == {"r1", "r2"}
    assert str(inst.root) not in bridge.HISTORY_CACHE  # the folder's own time is fresh: not kept
    second = bridge.history_runs(inst)
    assert len(calls) == 2 and [r["id"] for r in second["runs"]] == ["r1"]


def test_status_paths_are_absolute_for_a_relative_job_dir(tmp_path):
    inst = make_trainer(tmp_path)
    put_status(inst.root / "output" / "rel", "rel-inst-1")
    write_history(inst.root / "output" / "_history", [record("vast-rel", job_dir=os.path.join("output", "rel"))])
    _, out = run_helper(inst)  # the helper runs in the trainer root
    assert out["status_files"] == [str(inst.root / "output" / "rel" / "status.json")]
    assert out["runs"][0]["alias"] == "rel-inst-1"


def test_bridge_never_raises(tmp_path, monkeypatch):
    inst = make_trainer(tmp_path)

    def boom(*a):
        raise RuntimeError("x")

    monkeypatch.setattr(bridge, "_run", boom)
    assert bridge.history_runs(inst) == {"ok": False, "message": "RuntimeError: x"}
