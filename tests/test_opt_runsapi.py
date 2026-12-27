"""Speed fixes in the Runs back end that must leave every answer as it was: the list looks at the history files and a
folder's run_id once per build, a finished run's status, log and picture stamp are made again only when a file they
come from changed, history.signature lists the folder once, the dead names are gone and HISTORY_STATES is one table.
Counted (reads, parses, scans, calls), never timed; on the fake runs of scripts/demo_runs.py in a temporary folder."""
import json
import os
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

from rulztrainer import clarity, history as H  # noqa: E402
from rulztrainer.app import api, jobs, live, runs, runview, security  # noqa: E402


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
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set(), timing=live.Timing())
    return SimpleNamespace(root=root, info=info, hooks=hooks, ui=ui, app=app)


def folder_of(world, name: str) -> Path:
    return Path(world.info["runs"][name]["folder"])


def resolve(world, name: str):
    run = world.ui.resolver.resolve(world.info["runs"][name]["id"])
    assert run is not None
    return run


def replace_atomically(path: Path, text: str, keep_time: bool = False) -> None:
    """What the trainer does to status.json: a new file moved over the old one (keep_time: with the old file's time)."""
    old = path.stat()
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    if keep_time:
        os.utime(tmp, ns=(old.st_atime_ns, old.st_mtime_ns))
    os.replace(tmp, path)


class Counter:
    """Wraps module attributes so that every call is counted."""

    def __init__(self, monkeypatch):
        self.mp, self.calls = monkeypatch, {}

    def wrap(self, owner, name: str, label: str | None = None):
        real = getattr(owner, name)
        label = label or name
        self.calls[label] = []

        def counted(*a, **k):
            self.calls[label].append(a)
            return real(*a, **k)

        self.mp.setattr(owner, name, counted)
        return self.calls[label]


# ---------------------------------------------------------------- P18, P70b: one table, dead names gone


def test_history_states_is_one_table():
    assert runview.HISTORY_STATES is runs.HISTORY_STATES


def test_the_dead_names_are_gone():
    from rulztrainer.app import blindpairs, buildstamp, configfiles, helperroutes, schema, subruns

    assert not hasattr(buildstamp, "read_stamp") and buildstamp.compute_stamp
    assert not hasattr(blindpairs, "nearest_step")
    assert not hasattr(schema, "config_fields")
    assert not hasattr(subruns.RaceConfigRun, "owns_picture") and hasattr(subruns.RaceConfigRun, "owns_probe")
    assert not hasattr(configfiles, "CLASSIC_PAGE_KEYS") and configfiles.ENGINE_KEYS
    assert not hasattr(helperroutes, "LOCAL_NOTE")


# ---------------------------------------------------------------- P17: the signature


def old_signature(root: Path) -> tuple:
    """history.signature as it was: a glob, sorted, one stat per file."""
    if not root.is_dir():
        return ()
    return tuple((p.name, st.st_mtime_ns, st.st_size) for p, st in ((p, p.stat()) for p in sorted(root.glob("*.json"))
                                                                    if not p.name.startswith("_")))


def test_signature_stats_no_file_of_its_own(tmp_path, monkeypatch):
    for i in range(12):
        (tmp_path / f"r{i:02d}.json").write_text("{}", encoding="utf-8")
    stats = []
    real = Path.stat
    monkeypatch.setattr(Path, "stat", lambda self, *a, **k: (stats.append(self), real(self, *a, **k))[1])
    globs = []
    real_glob = Path.glob
    monkeypatch.setattr(Path, "glob", lambda self, *a, **k: (globs.append(self), real_glob(self, *a, **k))[1])
    sig = H.signature(tmp_path)
    assert len(sig) == 12
    assert not [p for p in stats if p.parent == tmp_path] and not globs


def test_signature_is_what_it_was_and_sees_the_same_changes(tmp_path):
    names = ["b.json", "a.json", "C.json", "_hidden.json", "x.JSON", "note.txt", "r.json.1234-ab.tmp", "d.json"]
    for n in names:
        (tmp_path / n).write_text("{}", encoding="utf-8")
    (tmp_path / "sub.json").mkdir()  # (a folder with a .json name: the glob listed it too)
    assert H.signature(tmp_path) == old_signature(tmp_path)
    assert [row[0] for row in H.signature(tmp_path)][:3] == ["a.json", "b.json", "C.json"]  # (sorted as paths are)
    seen = [H.signature(tmp_path)]
    (tmp_path / "e.json").write_text("{}", encoding="utf-8")  # added
    seen.append(H.signature(tmp_path))
    (tmp_path / "e.json").write_text('{"a": 1}', encoding="utf-8")  # changed
    seen.append(H.signature(tmp_path))
    (tmp_path / "e.json").unlink()  # removed
    seen.append(H.signature(tmp_path))
    old = (tmp_path / "a.json").stat()
    replace_atomically(tmp_path / "a.json", '{"b": 22}')  # a record written whole over the old one
    seen.append(H.signature(tmp_path))
    assert seen[0] != seen[1] != seen[2] != seen[3] == seen[0]
    assert seen[4] != seen[3] and old.st_size != (tmp_path / "a.json").stat().st_size
    assert H.signature(tmp_path) == old_signature(tmp_path)


def test_signature_of_a_missing_folder_is_empty(tmp_path):
    assert H.signature(tmp_path / "nope") == () == old_signature(tmp_path / "nope")


# ---------------------------------------------------------------- P14: status_run_id and the list


def old_holder(res, folder):
    """Resolver.holder as it was: the history index, the whole status.json read and parsed for its run_id."""
    index = res.history_index()
    if not index.records:
        return None
    status = jobs.read_status(folder)
    rid = status.get("run_id") if isinstance(status, dict) else None
    if rid:
        rec = index.by_id.get(rid)
        src = rec.get("source") if rec else None
        return rec if rec is not None and not (isinstance(src, dict) and src.get("kind") == "vast") else None
    if res.history_job_dir is None:
        return None
    tok = runs.local_token(folder)
    for rec in sorted(index.by_token.get(tok, []), key=lambda r: r.get("started") or 0, reverse=True):
        try:
            found = res.history_job_dir(rec, index.records)
        except Exception:  # noqa: BLE001
            found = None
        if found and runs.local_token(found) == tok:
            return rec
    return None


def test_status_run_id_answers_and_reads_again_only_when_the_file_changed(tmp_path, monkeypatch):
    reads = Counter(monkeypatch).wrap(jobs, "read_status")
    folder = tmp_path / "job"
    folder.mkdir()
    assert runs.status_run_id(folder) == (False, None) and runs.status_run_id(None) == (False, None)
    (folder / "status.json").write_text(json.dumps({"run_id": "r-1", "step": 3}), encoding="utf-8")
    assert runs.status_run_id(folder) == (True, "r-1")
    n = len(reads)
    for _ in range(5):
        assert runs.status_run_id(folder) == (True, "r-1")
    assert len(reads) == n  # unchanged: not read again
    # (a new file in its place, as the trainer writes it: the same size, maybe within the same clock tick)
    (folder / "new.json").write_text(json.dumps({"run_id": "r-2", "step": 3}), encoding="utf-8")
    os.replace(folder / "new.json", folder / "status.json")
    assert runs.status_run_id(folder) == (True, "r-2") and len(reads) == n + 1
    (folder / "status.json").write_text(json.dumps({"step": 3}), encoding="utf-8")
    assert runs.status_run_id(folder) == (True, None)
    (folder / "status.json").write_text("[1, 2]", encoding="utf-8")
    assert runs.status_run_id(folder) == (False, None)  # (valid JSON, not an object)
    (folder / "status.json").write_text("{torn", encoding="utf-8")
    assert runs.status_run_id(folder) == (False, None)
    (folder / "status.json").write_text(json.dumps({"run_id": "r-3"}), encoding="utf-8")
    assert runs.status_run_id(folder) == (True, "r-3")
    (folder / "status.json").unlink()
    assert runs.status_run_id(folder) == (False, None)


def test_status_run_id_sees_a_rewrite_of_the_same_size_and_time(tmp_path):
    """The trainer moves a new status.json over the old one: a run that starts again in the folder is seen at once,
    even when the new file has the old one's size and time (it is another file)."""
    folder = tmp_path / "job"
    folder.mkdir()
    path = folder / "status.json"
    path.write_text(json.dumps({"run_id": "run-aaaa", "step": 1}), encoding="utf-8")
    assert runs.status_run_id(folder) == (True, "run-aaaa")
    replace_atomically(path, json.dumps({"run_id": "run-bbbb", "step": 1}), keep_time=True)
    assert runs.status_run_id(folder) == (True, "run-bbbb")


def test_status_run_id_is_bounded_and_never_hands_out_what_it_keeps(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "STATUS_IDS_KEEP", 4)
    monkeypatch.setattr(runs, "_status_ids", runs.OrderedDict())
    for i in range(10):
        d = tmp_path / f"j{i}"
        d.mkdir()
        (d / "status.json").write_text(json.dumps({"run_id": f"r{i}"}), encoding="utf-8")
        assert runs.status_run_id(d) == (True, f"r{i}")
    assert len(runs._status_ids) == 4
    odd = tmp_path / "odd"
    odd.mkdir()
    (odd / "status.json").write_text(json.dumps({"run_id": ["a"]}), encoding="utf-8")
    got = runs.status_run_id(odd)[1]
    got.append("changed")
    assert runs.status_run_id(odd)[1] == ["a"]


def test_a_long_runs_list_reads_no_unchanged_status_again(tmp_path, monkeypatch):
    """The list asks for every job folder in the same order at each look: with more folders than places (512 once),
    every look read and parsed every status.json again."""
    monkeypatch.setattr(runs, "_status_ids", runs.OrderedDict())
    folders = [tmp_path / f"j{i}" for i in range(600)]
    for d in folders:
        d.mkdir()
        (d / "status.json").write_text(json.dumps({"run_id": d.name}), encoding="utf-8")
    assert [runs.status_run_id(d)[1] for d in folders] == [d.name for d in folders]
    reads = Counter(monkeypatch).wrap(jobs, "read_status")
    assert [runs.status_run_id(d)[1] for d in folders] == [d.name for d in folders]
    assert not reads


def test_a_build_looks_at_the_history_once_and_reads_no_status_of_a_folder_with_a_record(world, monkeypatch):
    lister = world.ui.lister
    first = lister.build(local=True)  # (the kept answers are made)
    held = {Path(r["folder"]) for r in world.info["runs"].values() if r.get("record") and r.get("folder")}
    assert len(held) >= 8
    counter = Counter(monkeypatch)
    sigs = counter.wrap(H, "signature")
    reads = counter.wrap(jobs, "read_status")
    again = lister.build(local=True)
    assert again == first
    assert len(sigs) <= 2, len(sigs)
    assert not [a for a in reads if Path(a[0]) in held], [a[0] for a in reads]


def test_a_folder_that_holds_another_run_now_is_its_own_row_at_the_next_build(world):
    """The list is as it was when a folder's status.json is rewritten: a folder that held a record's run and now holds
    one nobody saved is a row of its own; put back, it is the record's again."""
    lister, res = world.ui.lister, world.ui.resolver
    name = "finished"
    folder, rid = folder_of(world, name), world.info["runs"][name]["id"]
    ids = lambda: {r["id"] for r in lister.build(local=True)["runs"]}  # noqa: E731
    token = runs.local_id(folder)
    assert rid in ids() and token not in ids()
    path = folder / "status.json"
    text = path.read_text(encoding="utf-8")
    run_id = json.loads(text)["run_id"]
    other = text.replace(run_id, "x" * len(run_id), 1)
    assert len(other) == len(text)
    replace_atomically(path, other, keep_time=True)
    assert token in ids() and old_holder(res, folder) is None and res.holder(folder) is None
    replace_atomically(path, text, keep_time=True)
    assert rid in ids() and token not in ids()


def test_holder_is_what_it_was_for_every_folder_of_the_demo(world):
    res = world.ui.resolver
    folders = list(Path(world.info["output"]).iterdir())
    assert len(folders) >= 12
    index = res.history_index()
    for folder in folders:
        if not folder.is_dir():
            continue
        assert res.holder(folder, index) is old_holder(res, folder) or res.holder(folder, index) == old_holder(res, folder)
        assert res.holder(folder) == old_holder(res, folder)
        assert res.local_id(folder, index) == res.local_id(folder)


# ---------------------------------------------------------------- P16: the answers of a run that is not running


def make_status_calls(monkeypatch):
    counter = Counter(monkeypatch)
    return (counter.wrap(jobs, "read_status"), counter.wrap(runview, "clean_status"),
            counter.wrap(clarity, "merged_records"))


def test_a_finished_runs_status_is_made_once_while_its_files_hold(world, monkeypatch):
    run = resolve(world, "finished")
    first = runview.status_answer(run, world.hooks)
    reads, cleans, merges = make_status_calls(monkeypatch)
    for _ in range(6):
        again = runview.status_answer(resolve(world, "finished"), world.hooks)
        assert again == first
    assert not reads and not cleans and not merges
    assert again["status"]["step"] == 300 and again["state"] == "finished"


def test_a_changed_status_json_shows_at_once(world, monkeypatch):
    run = resolve(world, "finished")
    path = folder_of(world, "finished") / "status.json"
    before = runview.status_answer(run, world.hooks)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["loss"] = 0.123456
    data["avg_loss"] = 0.5
    text = json.dumps(data)
    replace_atomically(path, text, keep_time=True)
    after = runview.status_answer(resolve(world, "finished"), world.hooks)
    assert after["status"]["loss"] == 0.123456 and after["status"] != before["status"]
    # the same bytes through the uncached path (a run that is running reads fresh every time)
    monkeypatch.setattr(runs.FolderRun, "live", lambda self: True)
    live_answer = runview.status_answer(resolve(world, "finished"), world.hooks)
    assert live_answer["status"] == after["status"]


def test_a_new_clarity_sidecar_shows_at_once(world):
    rid = world.info["runs"]["finished"]["id"]
    folder = folder_of(world, "finished")
    run = resolve(world, "finished")
    plain = runview.status_answer(run, world.hooks)
    assert all(p.get("face_clarity") is None for p in plain["status"]["probes"])
    client = TestClient(world.app, base_url="http://127.0.0.1:7870", client=("127.0.0.1", 50000))
    r = client.post(f"/api/v1/runs/{rid}/clarity", json={},
                    headers={security.TOKEN_HEADER: world.ui.tokens.issue(), "origin": "http://127.0.0.1:7870"})
    assert r.status_code == 200 and (folder / "clarity.jsonl").is_file()
    after = runview.status_answer(resolve(world, "finished"), world.hooks)
    assert all(p["face_clarity"] is not None for p in after["status"]["probes"])
    assert after["record"]["probes"]["face_clarity"]


def test_a_changed_record_shows_at_once(world):
    rid = world.info["runs"]["finished"]["id"]
    before = runview.status_answer(resolve(world, "finished"), world.hooks)
    assert before["record"]["label"] == "Finished with probes"
    assert H.set_label(world.info["runs"]["finished"]["record"], "A new name", root=Path(world.info["history"]))
    after = runview.status_answer(resolve(world, "finished"), world.hooks)
    assert after["record"]["label"] == "A new name" and after["id"] == rid
    assert {k: v for k, v in after.items() if k != "record"} == {k: v for k, v in before.items() if k != "record"}


def test_a_run_that_runs_keeps_the_path_it_had(world, monkeypatch):
    monkeypatch.setattr(runs.FolderRun, "live", lambda self: True)
    run = resolve(world, "finished")
    runview.status_answer(run, world.hooks)
    reads, cleans, merges = make_status_calls(monkeypatch)
    for _ in range(3):
        runview.status_answer(run, world.hooks)
    assert len(cleans) == 3 and len(reads) >= 3


def test_a_run_that_starts_again_in_the_folder_is_seen_at_once(world, monkeypatch):
    path = folder_of(world, "finished") / "status.json"
    first = runview.status_answer(resolve(world, "finished"), world.hooks)
    assert first["state"] == "finished"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(run_id="finished-elena-20261230-090000", step=2, done=False, stage="training")
    replace_atomically(path, json.dumps(data))
    monkeypatch.setattr(runs.FolderRun, "live", lambda self: True)
    answer = runview.status_answer(resolve(world, "finished"), world.hooks)
    # (the folder holds a later run than the record: its status is not the record's run's)
    assert answer["status"] is None and answer["state"] == "running" and answer["files"] is False


def test_the_status_of_a_picture_outside_the_folder_is_not_kept(world, monkeypatch):
    """A path that is not under the folder is looked for on the disk (a run brought back from another computer): what
    that finds can change with no status.json change, so the answer is made again each time."""
    path = folder_of(world, "finished") / "status.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["loss_watch"] = {"rows": [{"image": "a.png", "path": "/elsewhere/data/a.png"}]}
    replace_atomically(path, json.dumps(data))
    run = resolve(world, "finished")
    runview.status_answer(run, world.hooks)
    cleans = Counter(monkeypatch).wrap(runview, "clean_status")
    runview.status_answer(run, world.hooks)
    runview.status_answer(run, world.hooks)
    assert len(cleans) == 2


def test_the_kept_status_answers_are_few(world):
    runview._kept_status._keep = 3
    for name in ("finished", "finished_b", "failed", "stopped", "interrupted"):
        runview.status_answer(resolve(world, name), world.hooks)
    assert len(runview._kept_status._items) == 3


def test_a_finished_runs_log_is_read_once_while_its_files_hold(world, monkeypatch):
    run = resolve(world, "failed")
    first = runview.log_answer(run, world.hooks)
    assert first["lines"] and first["url"]
    counter = Counter(monkeypatch)
    tails = counter.wrap(runview, "tail_lines")
    reads = counter.wrap(jobs, "read_status")
    for _ in range(5):
        again = runview.log_answer(resolve(world, "failed"), world.hooks)
        assert again == first
    assert not tails and not reads
    again["lines"].append("changed by a caller")
    assert runview.log_answer(resolve(world, "failed"), world.hooks) == first


def test_a_console_log_that_could_not_be_read_is_asked_again(world, monkeypatch):
    """Locked for a moment: the answer without it is not kept, so the next look shows it."""
    (folder_of(world, "failed") / "console.log").write_text("console one\n", encoding="utf-8")
    real = runview.tail_lines
    with monkeypatch.context() as m:
        m.setattr(runview, "tail_lines", lambda path, n: [] if path.name == "console.log" else real(path, n))
        assert runview.log_answer(resolve(world, "failed"), world.hooks)["console"] is None
    assert runview.log_answer(resolve(world, "failed"), world.hooks)["console"] == ["console one"]


def test_a_log_that_grew_or_a_run_that_changed_shows_at_once(world):
    folder = folder_of(world, "failed")
    first = runview.log_answer(resolve(world, "failed"), world.hooks)
    with open(folder / "train.log", "a", encoding="utf-8") as f:
        f.write("[failed-run] one more line\n")
    after = runview.log_answer(resolve(world, "failed"), world.hooks)
    assert after["lines"][-1] == "[failed-run] one more line" and after["size"] > first["size"]
    (folder / "console.log").write_text("console one\nconsole two\n", encoding="utf-8")  # (a failed run adds it)
    assert runview.log_answer(resolve(world, "failed"), world.hooks)["console"] == ["console one", "console two"]
    path = folder / "status.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(error=None, done=True)  # (finished now: no console tail)
    replace_atomically(path, json.dumps(data))
    assert runview.log_answer(resolve(world, "failed"), world.hooks)["console"] is None


def test_the_pictures_stamp_reads_status_json_only_when_it_changed(world, monkeypatch):
    run = resolve(world, "finished")
    first = runview.images_rev(run, world.hooks)
    reads = Counter(monkeypatch).wrap(jobs, "read_status")
    for _ in range(4):
        assert runview.images_rev(resolve(world, "finished"), world.hooks) == first
    assert not reads
    path = folder_of(world, "finished") / "status.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["samples"] = data["samples"][:-1]
    replace_atomically(path, json.dumps(data))
    second = runview.images_rev(resolve(world, "finished"), world.hooks)
    assert second != first and len(reads) == 2  # (the run_id that says whose folder it is, and the counts)
    assert runview.images_rev(resolve(world, "finished"), world.hooks) == second and len(reads) == 2
