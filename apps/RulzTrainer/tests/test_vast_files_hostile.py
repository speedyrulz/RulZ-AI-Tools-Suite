"""scripts/vast/rulz_files.py against an instance that answers what it likes (its host can): every agent answer the
upload uses (file-state, file-done, the folder's file-state --tree) is checked before it is used, an answer that is not
one ends the transfer as the instance's fault (FilesError "remote"), and an instance that keeps asking for the same
bytes is stopped after twice the file (or folder) and a piece. No ssh: a scripted remote answers."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_files as files  # noqa: E402
import rulz_remote as rr  # noqa: E402

SIZE = 10_240
PIECE = 1_024


def result(code=0, out=b"", err=b""):
    return SimpleNamespace(returncode=code, stdout=out, stderr=err)


class Scripted:
    """A remote whose agent answers come from answer(args, call number) -> (exit status, JSON value). It takes every byte
    of a put and then says put(put number) -> exit status."""

    def __init__(self, answer, put=lambda n: 0):
        self.answer, self.put = answer, put
        self.calls, self.puts = [], []

    def agent(self, *args, config=None, retry=True, timeout="auto"):
        self.calls.append(args)
        code, data = self.answer(args, len(self.calls))
        return result(code, json.dumps(data).encode())

    def feed(self, shell, blocks, tick, stall=None):
        self.puts.append(sum(map(len, blocks)))
        return self.put(len(self.puts))


@pytest.fixture
def model(tmp_path, monkeypatch):
    monkeypatch.setattr(rr, "STATE", tmp_path / "state")
    path = tmp_path / "model.safetensors"
    path.write_bytes(bytes(range(256)) * (SIZE // 256))
    return path


def upload(remote, path):
    return files.upload_file(remote, path, piece=PIECE, sleep=lambda s: None, home=path.parent / "home")


@pytest.mark.parametrize("state", [[], "text", 5, None, {"have": "x"}, {"have": -1}, {"have": SIZE + 1},
                                   {"have": True}, {"have": 1.5}, {"done": "yes"}, {"done": 1}],
                         ids=lambda s: repr(s))
def test_a_file_state_answer_that_is_not_one_ends_the_upload_before_a_byte_goes(model, state):
    remote = Scripted(lambda args, n: (0, state))
    if state is None:  # ("null": no usable answer at all, asked again until the drops run out)
        with pytest.raises(files.FilesError) as e:
            upload(remote, model)
        assert e.value.kind == "ssh" and remote.puts == []
        return
    with pytest.raises(files.FilesError) as e:
        upload(remote, model)
    assert e.value.kind == "remote" and remote.puts == []


def test_a_file_state_after_a_drop_is_checked_too(model):
    answers = iter([{"done": False, "have": 0, "size": None}, {"done": False, "have": SIZE * 2, "size": None}])
    remote = Scripted(lambda args, n: (0, next(answers)), put=lambda n: 1)
    with pytest.raises(files.FilesError) as e:
        upload(remote, model)
    assert e.value.kind == "remote" and remote.puts == [SIZE]


def test_an_instance_that_keeps_asking_for_the_same_bytes_is_stopped_after_twice_the_file(model):
    """It takes the whole file each time, and then the part is said to be empty again. Stopped once twice the file and
    a piece went up, long before the drops run out."""
    remote = Scripted(lambda args, n: (0, {"done": False, "have": 0, "size": None}), put=lambda n: 1)
    with pytest.raises(files.FilesError, match="keeps asking for the same bytes") as e:
        upload(remote, model)
    assert e.value.kind == "remote" and 2 * SIZE <= sum(remote.puts) <= 2 * SIZE + PIECE


def test_an_instance_that_says_a_piece_more_is_there_after_every_drop_is_stopped_too(model):
    """Each PIECE more starts the count of drops again, so an instance could have the rest of the file sent for each one
    it admits: about size / PIECE times the file. The same cap ends it."""
    asked = []

    def answer(args, n):
        asked.append(n)
        return 0, {"done": False, "have": (len(asked) - 1) * PIECE, "size": None}
    remote = Scripted(answer, put=lambda n: 1)
    with pytest.raises(files.FilesError, match="keeps asking for the same bytes") as e:
        upload(remote, model)
    assert e.value.kind == "remote" and SIZE < sum(remote.puts) <= 2 * SIZE + PIECE


@pytest.mark.parametrize("answer", [[], "done", {"state": ["done"]}], ids=repr)
def test_a_file_done_answer_that_is_not_one_is_refused(model, answer):
    def respond(args, n):
        return (0, {"done": False, "have": 0, "size": None}) if args[0] == "file-state" else (0, answer)
    with pytest.raises(files.FilesError) as e:
        upload(Scripted(respond), model)
    assert e.value.kind == "remote"


def test_the_real_agents_answers_still_go_through(model):
    """The agent's own shapes: file-state with "size": None, then file-done done (exit 0); a mismatch (exit 1) once,
    then done."""
    done = iter([(1, {"path": "x", "state": "mismatch"}), (0, {"path": "x", "state": "done", "size": SIZE})])

    def respond(args, n):
        if args[0] == "file-state":
            return 0, {"path": "x", "done": False, "have": 0, "size": None}
        return next(done)
    remote = Scripted(respond)
    out = upload(remote, model)
    assert out["skipped"] is False and sum(remote.puts) == 2 * SIZE  # (the mismatch sends it once more)
    there = Scripted(lambda args, n: (0, {"path": "x", "done": True, "have": SIZE, "size": SIZE}))
    assert upload(there, model)["skipped"] is True and there.puts == []


# ---------------------------------------------------------------- folders


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(rr, "STATE", tmp_path / "state")
    root = tmp_path / "set"
    root.mkdir()
    for name in ("a.png", "b.png"):
        (root / name).write_bytes(b"x" * 600)
    return root


def tree(remote, path, sender):
    return files.upload_tree(remote, path, piece=PIECE, sleep=lambda s: None, home=path.parent / "home",
                             sender=sender)


@pytest.mark.parametrize("state", [[], {"missing": "a.png"}, {"missing": [1]}, {"missing": {"a.png": 1}},
                                   {"done": "no", "missing": []}], ids=repr)
def test_a_tree_state_answer_that_is_not_one_ends_the_folder_upload(folder, state):
    sent = []
    with pytest.raises(files.FilesError) as e:
        tree(Scripted(lambda args, n: (0, state)), folder, lambda *a, **kw: sent.append(a))
    assert e.value.kind == "remote" and sent == []


def test_a_tree_done_answer_that_is_not_one_is_refused(folder):
    def respond(args, n):
        return (0, {"done": True, "missing": []}) if args[0] == "file-state" else (0, ["done"])
    with pytest.raises(files.FilesError) as e:
        tree(Scripted(respond), folder, lambda *a, **kw: None)
    assert e.value.kind == "remote"


def test_an_instance_that_keeps_asking_for_the_same_folder_is_stopped(tmp_path, monkeypatch):
    """Two subfolders, so two copies a pass: the first gets through and the second drops (so no pass is clean and
    the 'keeps coming up incomplete' count never starts), and every file is said to be missing after every pass.
    Stopped once twice the folder and a piece got through (here before the drops run out)."""
    monkeypatch.setattr(rr, "STATE", tmp_path / "state")
    root = tmp_path / "set"
    for rel in ("a/x.png", "b/y.png"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"x" * 600)
    calls = []

    def sender(remote, items, where, **kw):
        calls.append(sum((Path(p).stat().st_size for p, _ in items)))
        if len(calls) % 2 == 0:
            raise SystemExit("dropped")
    remote = Scripted(lambda args, n: (0, {"done": False, "missing": ["a/x.png", "b/y.png"]}))
    with pytest.raises(files.FilesError, match="keeps asking for the same bytes") as e:
        tree(remote, root, sender)
    through = sum(b for n, b in enumerate(calls, 1) if n % 2)
    assert e.value.kind == "remote" and 2 * 1200 - 600 < through <= 2 * 1200 + PIECE and len(calls) > 4


def test_a_copy_of_empty_files_does_not_clear_the_drop_count(tmp_path, monkeypatch):
    """As above, but the copy that gets through holds only an empty file: it moves no bytes, so it neither counts
    toward the cap nor clears the drop count, and the copy that drops each pass ends the upload once MAX_FAILURES
    drops are reached (it would otherwise go on for ever)."""
    monkeypatch.setattr(rr, "STATE", tmp_path / "state")
    root = tmp_path / "set"
    (root / "a").mkdir(parents=True)
    (root / "b").mkdir()
    (root / "a" / "x.txt").write_bytes(b"")
    (root / "b" / "y.png").write_bytes(b"x" * 600)
    calls = []

    def sender(remote, items, where, **kw):
        calls.append(where)
        if where.endswith("/b"):
            raise SystemExit("dropped")
    remote = Scripted(lambda args, n: (0, {"done": False, "missing": ["a/x.txt", "b/y.png"]}))
    with pytest.raises(files.FilesError) as e:
        tree(remote, root, sender)
    assert e.value.kind == "ssh" and len(calls) <= 2 * (files.MAX_FAILURES + 1)


def test_a_one_byte_copy_through_each_pass_does_not_clear_the_drop_count(tmp_path, monkeypatch):
    """As above with a 1-byte file and the default piece (64 MiB): the byte cap (twice the folder and a piece) would
    let this go on for years, so a copy that gets through must not clear the drop count. Only fewer files missing
    than ever before does: the drops run out within MAX_FAILURES and a pass or two."""
    monkeypatch.setattr(rr, "STATE", tmp_path / "state")
    root = tmp_path / "set"
    (root / "a").mkdir(parents=True)
    (root / "b").mkdir()
    (root / "a" / "x.txt").write_bytes(b"1")
    (root / "b" / "y.png").write_bytes(b"x" * 600)
    calls = []

    def sender(remote, items, where, **kw):
        calls.append(where)
        if where.endswith("/b"):
            raise SystemExit("dropped")
    remote = Scripted(lambda args, n: (0, {"done": False, "missing": ["a/x.txt", "b/y.png"]}))
    with pytest.raises(files.FilesError) as e:
        files.upload_tree(remote, root, sleep=lambda s: None, home=tmp_path / "home", sender=sender)
    assert e.value.kind == "ssh" and len(calls) <= 2 * (files.MAX_FAILURES + 2)


def test_drops_with_real_progress_still_go_on_past_max_failures_in_all(tmp_path, monkeypatch):
    """An honest instance on a bad connection: each pass one copy gets through and the next drops, and the instance
    says truthfully which files are still missing (one fewer each pass). More drops than MAX_FAILURES in all, never
    that many without progress: the folder arrives."""
    monkeypatch.setattr(rr, "STATE", tmp_path / "state")
    root = tmp_path / "set"
    names = [f"f{i:02d}/x.png" for i in range(files.MAX_FAILURES + 3)]
    for rel in names:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"x" * 10)
    arrived, calls = set(), []

    def sender(remote, items, where, **kw):
        calls.append(where)
        if len(calls) % 2 == 0:
            raise SystemExit("dropped")
        arrived.add(where.rsplit("/", 1)[-1] + "/x.png")

    def respond(args, n):
        if args[0] == "file-state":
            missing = [r for r in names if r not in arrived]
            return 0, {"done": not missing, "missing": missing}
        return 0, {"state": "done"}
    out = files.upload_tree(Scripted(respond), root, sleep=lambda s: None, home=tmp_path / "home", sender=sender)
    drops = len(calls) // 2
    assert out["files"] == len(names) and arrived == set(names) and drops > files.MAX_FAILURES


def test_drops_before_the_first_answer_are_not_carried_into_the_copies(tmp_path, monkeypatch):
    """The first `file-state --tree` ask drops MAX_FAILURES times and then gets through: that first answer starts the
    drop count again (the asks dropped, not the copies), so the first folder's copy going through and the second's
    dropping once is one drop, and the next pass (one file fewer missing) sends the rest."""
    monkeypatch.setattr(rr, "STATE", tmp_path / "state")
    root = tmp_path / "set"
    names = ["a/x.png", "b/y.png"]
    for rel in names:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"x" * 10)
    arrived, calls = set(), []

    def sender(remote, items, where, **kw):
        calls.append(where)
        if where.endswith("/b") and calls.count(where) == 1:
            raise SystemExit("dropped")
        arrived.add(where.rsplit("/", 1)[-1] + "/" + items[0][1])

    def respond(args, n):
        if n <= files.MAX_FAILURES:
            return rr.SSH_FAILED, None  # (the first file-state asks: dropped)
        if args[0] == "file-state":
            missing = [r for r in names if r not in arrived]
            return 0, {"done": not missing, "missing": missing}
        return 0, {"state": "done"}
    remote = Scripted(respond)
    out = files.upload_tree(remote, root, sleep=lambda s: None, home=tmp_path / "home", sender=sender)
    assert out["files"] == 2 and arrived == set(names)
    assert [c[-1] for c in calls] == ["a", "b", "b"]  # (a went, b dropped, then b went)
    assert [c[0] for c in remote.calls[files.MAX_FAILURES:]] == ["file-state"] * 3 + ["file-done"]
