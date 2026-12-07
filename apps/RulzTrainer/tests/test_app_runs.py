"""rulztrainer/app/runs.py: run ids (local:, history:, fleet:), the resolver, and files kept inside a run's folder."""
import json
import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.app import runs  # noqa: E402
from rulztrainer.app.jobs import JobState  # noqa: E402


def make_job(tmp_path, name="elena", status=None) -> Path:
    d = tmp_path / "output" / name
    d.mkdir(parents=True)
    if status is not None:
        (d / "status.json").write_text(json.dumps(status), encoding="utf-8")
    return d


def history_record(root: Path, rid: str, job_dir: Path | None, **kw) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    rec = {"version": 1, "id": rid, "job": kw.pop("job", "elena"), "job_dir": str(job_dir) if job_dir else "",
           "state": "finished", "step": 300, "total": 300, "started": 1.0, "identity": {}, "probes": {}, **kw}
    (root / f"{rid}.json").write_text(json.dumps(rec), encoding="utf-8")
    return rec


# ---------------------------------------------------------------- ids


def test_a_local_id_is_url_safe_path_free_and_stable(tmp_path):
    d = make_job(tmp_path)
    rid = runs.local_id(d)
    assert re.fullmatch(r"local:[0-9a-f]{24}", rid)
    assert "elena" not in rid and "output" not in rid
    assert runs.local_id(d) == rid == runs.local_id(str(d) + os.sep)  # the same folder, the same id (a restart too)
    assert runs.local_id(d / ".." / "elena") == rid
    if os.name == "nt":  # one folder whatever the case
        assert runs.local_id(str(d).upper()) == rid
    assert runs.local_id(make_job(tmp_path, "other")) != rid


@pytest.mark.parametrize("rid,ok", [("local:abc123", True), ("history:elena-20261207-101010", True),
                                    ("fleet:12345-elena-20261207-101010", True), ("history:a.b_c-d", True),
                                    ("local:", False), ("nope:abc", False), ("history:..", False),
                                    ("history:../x", False), ("history:a/b", False), ("fleet:a b", False),
                                    ("history:a\\b", False), ("abc", False), ("", False), (None, False),
                                    ("history:" + "a" * 256, False), ("history:" + "a" * 255, True),
                                    ("fleet:%2e%2e", False), ("fleet:CON", False), ("fleet:nul.x", False),
                                    ("history:con-20261207-101010", True), ("fleet:COM1", False)])
def test_split_id(rid, ok):
    assert (runs.split_id(rid) is not None) == ok


# ---------------------------------------------------------------- containment


@pytest.mark.parametrize("rel", ["..", "../x", "a/../b", "a/..", "/etc/passwd", "C:/Windows/win.ini", "C:x", "c:",
                                 "a\\b", "..\\x", "a:b", "status.json::$DATA", "", "a//b", "a/", "./a", "x.",
                                 "x ", "NUL", "nul.txt", "con", "COM1.log", "lpt9", "a/\x00b", "a\nb", 42, None,
                                 "a" * 1100])
def test_unsafe_relative_paths_are_refused(rel):
    assert runs.safe_parts(rel) is None


@pytest.mark.parametrize("rel,parts", [("status.json", ["status.json"]), ("samples/step_0100.png",
                                                                          ["samples", "step_0100.png"]),
                                       ("%2e%2e", ["%2e%2e"]), (".hidden", [".hidden"]), ("a..b", ["a..b"]),
                                       ("console.log", ["console.log"])])
def test_plain_relative_paths_pass(rel, parts):
    assert runs.safe_parts(rel) == parts


def test_contained_keeps_to_the_folder(tmp_path):
    root = tmp_path / "run"
    (root / "samples").mkdir(parents=True)
    (root / "samples" / "a.png").write_bytes(b"png")
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    assert runs.contained(root, "samples/a.png") == (root / "samples" / "a.png").resolve()
    assert runs.contained(root, "samples") is None  # a folder is not a file
    assert runs.contained(root, "samples", want_dir=True) == (root / "samples").resolve()
    assert runs.contained(root, "", want_dir=True) == root.resolve()
    assert runs.contained(root, "../secret.txt") is None and runs.contained(root, "missing.png") is None
    assert runs.contained(tmp_path / "gone", "a.png") is None
    assert runs.contained(root, str((tmp_path / "secret.txt").resolve())) is None


def test_a_link_out_of_the_folder_is_refused(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    made = []
    try:
        (root / "link.txt").symlink_to(outside / "secret.txt")
        made.append("link.txt")
    except (OSError, NotImplementedError):
        pass
    try:  # a directory junction (Windows: no rights needed)
        import _winapi

        _winapi.CreateJunction(str(outside), str(root / "junction"))
        made.append("junction/secret.txt")
    except (ImportError, AttributeError, OSError):
        pass
    if not made:
        pytest.skip("this system allows neither symlinks nor junctions here")
    for rel in made:
        assert runs.contained(root, rel) is None, rel
    (root / "inside.txt").write_text("ok", encoding="utf-8")
    try:
        (root / "inner_link.txt").symlink_to(root / "inside.txt")
        assert runs.contained(root, "inner_link.txt") == (root / "inside.txt").resolve()  # a link inside is fine
    except (OSError, NotImplementedError):
        pass


# ---------------------------------------------------------------- the resolver


def test_the_current_job_resolves_by_its_local_id(tmp_path):
    d = make_job(tmp_path, status={"step": 120, "total": 300, "stage": "training"})
    (d / "train.log").write_text("".join(f"line {i}\n" for i in range(100)), encoding="utf-8")
    (d / "samples").mkdir()
    (d / "samples" / "s.png").write_bytes(b"png")
    job = JobState(job_file=tmp_path / "job.json")
    job.job_dir = d
    res = runs.Resolver(job=job, history_root=lambda: tmp_path / "history")
    rid = res.local_id(d)
    run = res.resolve(rid)
    assert run.summary() == {"id": rid, "kind": "local", "job": "elena", "state": "stopped", "step": 120,
                             "total": 300, "where": "this PC"}
    assert run.status()["step"] == 120 and run.log_tail(3) == ["line 97", "line 98", "line 99"]
    names = {e["name"]: e for e in run.list_files()}
    assert set(names) == {"status.json", "train.log", "samples"} and names["samples"]["dir"]
    assert [e["name"] for e in run.list_files("samples")] == ["s.png"]
    f = run.open_file("samples/s.png")
    assert f.name == "s.png" and f.size == 3 and f.path.read_bytes() == b"png"
    assert run.open_file("../job.json") is None and run.list_files("..") is None
    assert not hasattr(run, "folder")  # the folder stays inside: callers get operations, not a path

    class Live:
        pid = 1

        def poll(self):
            return None

    job.proc = Live()
    assert run.summary()["state"] == "running"


def test_an_unknown_or_malformed_id_resolves_to_nothing(tmp_path):
    job = JobState(job_file=tmp_path / "job.json")
    res = runs.Resolver(job=job, history_root=lambda: tmp_path / "history")
    for rid in ("local:" + "0" * 24, "history:nope", "fleet:nope", "local:../..", "x", None):
        assert res.resolve(rid) is None, rid


def test_history_records_and_their_local_folders(tmp_path):
    d = make_job(tmp_path, status={"step": 300, "total": 300, "done": True, "run_id": "elena-1"})
    hist = tmp_path / "history"
    rec = history_record(hist, "elena-1", d)
    history_record(hist, "vast-run", None, job="far", state="error",
                   source={"kind": "vast", "instance": 31337})
    job = JobState(job_file=tmp_path / "job.json")  # (no current job: the folder is known from the record)
    seen = []
    res = runs.Resolver(job=job, history_root=lambda: hist,
                        history_job_dir=lambda r, records: seen.append(len(records)) or (Path(r["job_dir"]) if
                                                                                         r["job_dir"] else None))
    h = res.resolve("history:elena-1")
    assert h.summary() == {"id": "history:elena-1", "kind": "history", "job": "elena", "state": "finished",
                           "step": 300, "total": 300, "where": "this PC"}
    assert h.open_file("status.json").path.name == "status.json" and seen == [2]
    far = res.resolve("history:vast-run")
    assert far.summary()["where"] == "vast.ai 31337" and far.summary()["state"] == "failed"
    assert far.open_file("status.json") is None and far.list_files() is None
    local = res.resolve(runs.local_id(d))
    assert local is not None and local.summary()["state"] == "finished" and local.summary()["job"] == rec["job"]


def test_a_downloaded_vast_run_is_a_history_run_never_a_local_one(tmp_path):
    d = make_job(tmp_path, name="far", status={"step": 900, "total": 900, "done": True})
    hist = tmp_path / "history"
    history_record(hist, "vast-far", d, job="far", source={"kind": "vast", "instance": 31337, "key": "k"})
    res = runs.Resolver(job=JobState(job_file=tmp_path / "job.json"), history_root=lambda: hist,
                        history_job_dir=lambda r, records: Path(r["job_dir"]))
    assert res.resolve(runs.local_id(d)) is None  # its folder is no run of this PC
    far = res.resolve("history:vast-far")
    assert far.summary()["where"] == "vast.ai 31337" and far.open_file("status.json") is not None


def test_the_history_is_read_again_only_when_it_changed(tmp_path, monkeypatch):
    from rulztrainer import history as H

    hist = tmp_path / "history"
    history_record(hist, "a-1", None)
    calls = []
    real = H.list_runs
    monkeypatch.setattr(H, "list_runs", lambda root=None: calls.append(1) or real(root))
    res = runs.Resolver(job=JobState(job_file=tmp_path / "j.json"), history_root=lambda: hist)
    assert res.resolve("history:a-1") and res.resolve("history:a-1") and len(calls) == 1
    history_record(hist, "b-2", None)
    assert res.resolve("history:b-2") is not None and len(calls) == 2


class FakeFleet:
    def __init__(self, records):
        self.records = records
        self.asked = []

    def load_run(self, key):
        self.asked.append(key)
        return self.records.get(key)


def test_fleet_runs_from_the_fleets_record_only(tmp_path):
    fl = FakeFleet({"31337-elena-20261207-101010": {"key": "31337-elena-20261207-101010", "instance": 31337,
                                                    "job": "elena", "state": "running", "step": 50, "total": 900},
                    "liar": {"key": "someone-else"}})
    res = runs.Resolver(job=JobState(job_file=tmp_path / "j.json"), history_root=lambda: tmp_path, fleet=lambda: fl)
    run = res.resolve("fleet:31337-elena-20261207-101010")
    assert run.summary() == {"id": "fleet:31337-elena-20261207-101010", "kind": "fleet", "job": "elena",
                             "state": "running", "step": 50, "total": 900, "where": "vast.ai 31337"}
    assert run.open_file("status.json") is None and run.list_files() is None and run.log_tail() == []
    assert res.resolve("fleet:liar") is None  # a record must be the one asked for
    assert res.resolve("fleet:..") is None and ".." not in fl.asked  # a bad key never reaches the fleet
    nofleet = runs.Resolver(job=JobState(job_file=tmp_path / "j.json"), history_root=lambda: tmp_path)
    assert nofleet.resolve("fleet:31337-elena-20261207-101010") is None  # (an instance has no fleet)


def test_state_of_follows_the_run_strip():
    assert runs.state_of({}, True) == "running" and runs.state_of(None, False) == "idle"
    assert runs.state_of({"error": "x", "done": True}, False) == "failed"
    assert runs.state_of({"done": True}, False) == "finished" and runs.state_of({"step": 3}, False) == "stopped"
