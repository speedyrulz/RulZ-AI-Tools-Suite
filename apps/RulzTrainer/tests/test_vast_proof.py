"""The proof before a delete (rulz_agent.py `proof`, rulz_proof.py, docs/vast-send-contract.md section 15): real files
in a temp folder, no machine."""
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_agent as agent  # noqa: E402
import rulz_proof as proof  # noqa: E402
import rulz_remote  # noqa: E402


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **kw):
        raise AssertionError("a test tried to reach the network")
    monkeypatch.setattr("urllib.request.urlopen", refuse)


def put(root, name, data=b"x"):
    p = Path(root) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def entry(path, data=b"x"):
    return {"path": path, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def listing(*files, problems=()):
    return {"v": 1, "complete": True, "output": True, "files": list(files), "problems": list(problems)}


def check(there, here, jobs=(), tests=(), problems=()):
    jobs = jobs or sorted({e["path"].split("/")[0] for e in there} & {"run"})
    return proof.verdict(proof.sort_out(listing(*there, problems=problems), jobs, tests), lambda p: here / p)


# ---------------------------------------------------------------- on the machine


def test_everything_is_hashed_hidden_part_and_state_files_included(tmp_path, monkeypatch, capsys):
    out = tmp_path / "output"
    names = ["run/a.safetensors", "run/.hidden", "run/x.part", "run/state_000100/train_state.pt", "_tests/t1/grid.png",
             "_queue.json", "loose.txt"]
    for i, name in enumerate(names):
        put(out, name, name.encode() * (i + 1))
    monkeypatch.setattr(agent, "OUTPUT", out)
    assert agent.main(["proof"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["v"] == 1 and got["complete"] is True and got["problems"] == [] and got["base"] == str(out.resolve())
    assert sorted(got["files"], key=lambda f: f["path"]) == sorted(
        (dict(entry(n, n.encode() * (i + 1)), mtime=(out / n).stat().st_mtime_ns) for i, n in enumerate(names)),
        key=lambda f: f["path"])


def test_no_output_folder_is_said_and_proves_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(agent, "OUTPUT", tmp_path / "nothing")
    assert agent.main(["proof"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["files"] == [] and got["output"] is False
    with pytest.raises(ValueError, match="no output folder"):
        proof.sort_out(got, [])


def test_the_quick_list_has_the_same_mark_until_something_changes(tmp_path, monkeypatch, capsys):
    out = tmp_path / "output"
    put(out, "run/a", b"1")
    put(out, "_watchdog/alive")
    monkeypatch.setattr(agent, "OUTPUT", out)

    def mark(*args):
        assert agent.main(["proof", *args]) == 0
        return proof.mark_of(json.loads(capsys.readouterr().out))
    first = mark()
    put(out, "_watchdog/alive", b"later")
    put(out, "_queue.json")
    assert mark("--list") == first
    monkeypatch.setattr(agent, "sha256_file", None)  # (nothing is hashed for it)
    os.utime(out / "run/a", ns=(5, 5))
    touched = mark("--list")
    put(out, "run/b")
    assert len({first, touched, mark("--list")}) == 3
    for bad in (None, {}, {"v": 1, "complete": True, "output": True, "files": [{"path": "a"}], "problems": []}):
        with pytest.raises(ValueError):
            proof.mark_of(bad)


@pytest.mark.parametrize("what", ["written", "replaced", "gone", "new"])
def test_a_file_that_changes_while_it_is_hashed_is_not_proven(tmp_path, monkeypatch, what):
    a, b = put(tmp_path, "run/a", b"1"), put(tmp_path, "run/b", b"2")
    real = agent.sha256_file

    def during(path):
        digest = real(path)
        if Path(path) == a:
            if what == "written":
                a.write_bytes(b"3")
                os.utime(a, (1, 1))
            elif what == "replaced":  # after b may have been hashed already: only the second walk sees it
                os.utime(b, (5, 5))
            elif what == "gone":
                a.unlink()
            else:
                put(tmp_path, "run/c", b"4")
        return digest
    monkeypatch.setattr(agent, "PROOF_THREADS", 1)
    monkeypatch.setattr(agent, "sha256_file", during)
    got = agent.proof_of(tmp_path)
    bad = {"written": "run/a", "replaced": "run/b", "gone": "run/a", "new": "run/c"}[what]
    if what == "replaced":  # b was hashed after the change, so it is the same all along: it must be in one of the lists
        assert {p["path"] for p in got["problems"]} | {f["path"] for f in got["files"]} >= {"run/b"}
    assert bad in {p["path"] for p in got["problems"]} and bad not in {f["path"] for f in got["files"]}


def test_links_and_unreadable_files_are_problems(tmp_path, monkeypatch):
    put(tmp_path, "run/a")
    put(tmp_path, "run/b")
    real = agent.sha256_file

    def locked(p):
        if p.name == "b":
            raise PermissionError()
        return real(p)
    monkeypatch.setattr(agent, "sha256_file", locked)
    try:
        (tmp_path / "run" / "link").symlink_to(tmp_path / "run" / "a")
        (tmp_path / "linked").symlink_to(tmp_path / "run", target_is_directory=True)
        links = {"run/link", "linked"}
    except OSError:
        links = set()  # (Windows without the right to make links)
    got = agent.proof_of(tmp_path)
    assert {p["path"] for p in got["problems"]} == links | {"run/b"} and [f["path"] for f in got["files"]] == ["run/a"]


def test_the_command_is_known_and_has_no_short_time_limit():
    assert "proof" in rulz_remote.AGENT_COMMANDS and "proof" not in rulz_remote.SHORT_COMMANDS


# ---------------------------------------------------------------- against this PC


def test_all_here_is_proven(tmp_path):
    put(tmp_path, "run/a", b"1")
    put(tmp_path, "_tests/t1/g.png", b"2")
    assert check([entry("run/a", b"1"), entry("_tests/t1/g.png", b"2")], tmp_path, tests=["t1"]) == {
        "proven": True, "missing": [], "left_out": [], "foreign": []}


def test_missing_and_different_files_are_named(tmp_path):
    put(tmp_path, "run/size", b"123")
    put(tmp_path, "run/bytes", b"b")
    got = check([entry("run/none"), entry("run/size", b"12"), entry("run/bytes", b"a")], tmp_path)
    assert not got["proven"] and [(m["path"], m["why"]) for m in got["missing"]] == [
        ("run/none", "not on this PC"), ("run/size", "different on this PC"), ("run/bytes", "different on this PC")]
    assert "run/none (not on this PC)" in proof.named(got["missing"])


def test_a_file_the_machine_could_not_check_is_not_proven_although_it_is_here(tmp_path):
    put(tmp_path, "run/a")
    got = check([], tmp_path, problems=[{"path": "run/a", "why": "changed while it was read"}])
    assert not got["proven"] and got["missing"] == [{"path": "run/a", "size": None, "why": "changed while it was read"}]


@pytest.mark.parametrize("path, name", [("other/a", "other"), ("_tests/mine/a", "_tests/mine")])
def test_a_run_or_a_test_of_somebody_else_blocks_the_delete(tmp_path, path, name):
    put(tmp_path, path)
    got = check([entry(path)], tmp_path, tests=["t1"])
    assert not got["proven"] and got["foreign"] == [name]


def test_the_programs_own_notes_are_named_and_may_change(tmp_path):
    put(tmp_path, "run/a")
    got = check([entry(p) for p in ("_queue.json", "_watchdog/watch.log", "_watchdog/a", "run/remote_render/x", "run/a")],
                tmp_path, problems=[{"path": "_watchdog/alive", "why": "changed while it was read"},
                                    {"path": "_update.log", "why": "changed while it was read"}])
    assert got["proven"] and [(r["what"], r["files"]) for r in got["left_out"]] == [
        ("_queue.json", 1), ("_update.log", 1), ("_watchdog", 3), ("run/remote_render", 1)]
    assert all(r["why"] for r in got["left_out"])


@pytest.mark.parametrize("path", ["_compare/x/scores.json", "_intruders/a/run.json", "_new_thing/a", "_new.json",
                                  "loose.txt", "_tests/picks.json"])
def test_anything_unknown_has_to_be_here(tmp_path, path):
    assert not check([entry(path)], tmp_path)["proven"]


def test_older_training_states_are_left_out_by_name_only_when_the_newest_is_here(tmp_path):
    there = [entry(f"run/{d}state_{n:06d}/{f}", b"1") for d in ("", "arm1/") for n in (100, 200)
             for f in ("train_state.pt", "lora.safetensors")]
    for d in ("", "arm1/"):
        for f in ("train_state.pt", "lora.safetensors"):
            put(tmp_path, f"run/{d}state_000200/{f}", b"1")
    got = check(there, tmp_path)
    assert got["proven"] and [r["what"] for r in got["left_out"]] == ["run/state_000100", "run/arm1/state_000100"]
    assert all("older training state" in r["why"] and r["files"] == 2 for r in got["left_out"])
    (tmp_path / "run/arm1/state_000200/train_state.pt").unlink()
    got = check(there, tmp_path)
    assert not got["proven"] and [r["what"] for r in got["left_out"]] == ["run/state_000100"]
    assert {m["path"] for m in got["missing"]} == {"run/arm1/state_000200/train_state.pt",
                                                   "run/arm1/state_000100/train_state.pt",
                                                   "run/arm1/state_000100/lora.safetensors"}


def test_a_newest_state_that_was_not_written_to_its_end_does_not_stand_for_the_older_ones(tmp_path):
    there = [entry("run/state_000100/train_state.pt"), entry("run/state_000100/lora.safetensors"),
             entry("run/state_000200/lora.safetensors")]
    put(tmp_path, "run/state_000200/lora.safetensors")
    got = check(there, tmp_path)
    assert not got["proven"] and {m["path"] for m in got["missing"]} == {
        "run/state_000100/train_state.pt", "run/state_000100/lora.safetensors"} and got["left_out"] == []


@pytest.mark.parametrize("bad", [None, [], {}, {"v": 2, "complete": True, "files": [], "problems": []},
                                 {"v": 1, "files": [], "problems": []}, listing({"path": "run/a"}), listing("run/a"),
                                 listing(entry("run/a"), entry("run/a")), listing({**entry("run/a"), "sha256": "x"}),
                                 listing({**entry("run/a"), "size": True}), listing(problems=[{"why": "x"}])])
def test_a_list_that_is_not_one_proves_nothing(bad):
    with pytest.raises(ValueError):
        proof.sort_out(bad, ["run"])


@pytest.mark.parametrize("path", ["run/../../x", "run/a:b", "run/CON", "run/a\\b", "run/a ", "run/a\nb"])
def test_a_name_this_pc_cannot_store_is_a_problem_and_never_a_path_here(path):
    def place(p):
        raise AssertionError(f"looked up {p!r}")
    got = proof.verdict(proof.sort_out(listing(entry(path)), ["run"]), place)
    assert not got["proven"] and got["missing"][0]["why"] == "has a name this PC cannot store"


def test_a_run_that_left_nothing_is_not_proven(tmp_path):
    put(tmp_path, "run/a")
    got = check([entry("run/a")], tmp_path, jobs=["run", "run_2"])
    assert not got["proven"] and got["missing"] == [
        {"path": "run_2", "size": None, "why": "this run left nothing on the machine"}]


@pytest.mark.parametrize("what", ["replaced", "written"])
def test_a_file_here_that_changes_while_it_is_hashed_is_not_proven(tmp_path, monkeypatch, what):
    here = put(tmp_path, "run/a", b"1")
    real = proof.sha256_here

    def during(path):
        digest = real(path)
        if what == "replaced":  # by another file of the same size and time
            st = here.stat()
            other = put(tmp_path, "run/other", b"2")
            os.utime(other, ns=(st.st_atime_ns, st.st_mtime_ns))
            os.replace(other, here)
        else:
            here.write_bytes(b"2")
            os.utime(here, ns=(7, 7))
        return digest
    monkeypatch.setattr(proof, "sha256_here", during)
    got = check([entry("run/a", b"1")], tmp_path)
    assert not got["proven"] and "changed on this PC" in got["missing"][0]["why"]


def test_a_fetched_file_never_replaces_one_that_is_here(tmp_path):
    assert proof.put_in_place(put(tmp_path, "s/a", b"new"), tmp_path / "run/a") == ""
    for n in (1, 2):
        assert proof.put_in_place(put(tmp_path, "s/a", b"new%d" % n), tmp_path / "run/a") == f"a.pc-copy-{n}"
    assert [(tmp_path / "run" / f).read_bytes() for f in ("a", "a.pc-copy-1", "a.pc-copy-2")] == [
        b"new2", b"new", b"new1"]


def test_the_names_the_agent_uses_for_its_own_files_are_all_known():
    for p in (agent.QUEUE_FILE, agent.UPDATE_STATE, agent.UPDATE_LOG, agent.UPDATE_LOCK, agent.AUTOSTOP_FILE):
        assert proof.note_of(p.relative_to(agent.OUTPUT).as_posix()), p
    for d in (agent.WATCH_DIR, agent.FETCH_DIR, agent.CACHEPACK_DIR):
        assert proof.note_of(d.relative_to(agent.OUTPUT).as_posix() + "/x"), d
    assert proof.note_of("_test-start.lock") and not proof.note_of("_tests/t1/a") and not proof.note_of("run/a")
