"""Marks on reference pictures: pinned, hidden, used (posematch/library/marks.py)."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.library import (
    MARKS,
    DataLock,
    LibraryError,
    Mark,
    Marks,
    MarksError,
    add_sources,
    clear_analyses,
    connect,
    index_library,
    prune,
    remove_library,
)
from posematch.library import marks as marks_module
from posematch.library.datadir import MARKS_LOCK_NAME, MARKS_NAME
from posematch.library.store import file_key

ROOT = Path(__file__).resolve().parents[1]


def _raw(data):
    return json.loads((data / MARKS_NAME).read_text(encoding="utf-8"))


def _put(data, content):
    data.mkdir(parents=True, exist_ok=True)
    text = content if isinstance(content, (str, bytes)) else json.dumps(content)
    (data / MARKS_NAME).write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))


def _load(data):
    marks, warnings = Marks.load(data)
    assert warnings == []
    return marks


def test_round_trip(tmp_path):
    data = tmp_path / "d"
    empty = _load(data)
    assert len(empty) == 0 and not data.exists()  # loading creates nothing
    marks = empty.change(["a", "b"], pinned=True).change(["b", "c"], used=True)
    assert len(empty) == 0 and empty.get("a") == Mark()  # the old object stays as it was
    for m in (marks, _load(data)):
        assert m.get("a") == Mark(pinned=True)
        assert m.get("b") == Mark(pinned=True, used=True)
        assert m.get("c") == Mark(used=True)
        assert m.keys("pinned") == {"a", "b"} and m.keys("used") == {"b", "c"} and m.keys("hidden") == set()
        assert isinstance(m.keys("used"), frozenset) and len(m) == 3
    assert _raw(data) == {"version": 1, "files": {
        "a": {"pinned": True}, "b": {"pinned": True, "used": True}, "c": {"used": True}}}
    marks = marks.change(["a"], pinned=False).clear("used")
    assert _raw(data) == {"version": 1, "files": {"b": {"pinned": True}}}
    assert marks.keys("used") == set() and len(marks) == 1
    assert MARKS == ("pinned", "hidden", "used") and issubclass(MarksError, LibraryError)


def test_pinned_and_hidden_exclude_each_other(tmp_path):
    marks = _load(tmp_path).change(["a"], pinned=True, used=True).change(["a"], hidden=True)
    assert marks.get("a") == Mark(hidden=True, used=True)
    assert _raw(tmp_path)["files"]["a"] == {"hidden": True, "used": True}
    assert marks.change(["a"], pinned=True).get("a") == Mark(pinned=True, used=True)
    with pytest.raises(ValueError):
        marks.change(["a"], pinned=True, hidden=True)


def test_wrong_calls(tmp_path):
    marks = _load(tmp_path)
    with pytest.raises(TypeError):
        marks.change("abc", used=True)
    with pytest.raises(ValueError):
        marks.change(["a"], starred=True)
    with pytest.raises(ValueError):
        marks.change(["a"], used=1)
    with pytest.raises(ValueError):
        marks.clear("starred")
    with pytest.raises(MarksError):
        marks.change(["ok", "bad\udc80name"], used=True)
    assert not (tmp_path / MARKS_NAME).exists()


def test_nothing_is_written_when_nothing_changes(tmp_path, monkeypatch):
    marks = _load(tmp_path)
    marks.change(["a"], used=False).clear("used").change([], used=True).change(["a"])
    assert not (tmp_path / MARKS_NAME).exists()
    marks = marks.change(["a"], pinned=True)
    monkeypatch.setattr(marks_module, "_write", lambda *a: pytest.fail("written"))
    marks.change(["a"], pinned=True)
    marks.change(["a", "b"], hidden=False)
    marks.clear("used")


def test_two_objects_in_turn_lose_nothing(tmp_path):
    one, two = _load(tmp_path), _load(tmp_path)
    one.change(["a"], used=True)
    two = two.change(["b"], pinned=True)
    assert two.keys("used") == {"a"}
    after = one.change(["c"], hidden=True)
    assert (after.keys("used"), after.keys("pinned"), after.keys("hidden")) == ({"a"}, {"b"}, {"c"})


def test_several_threads_lose_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(marks_module, "_LOCK_WAIT_S", 60.0)  # a slow disk must not fail the test
    errors = []

    def work(n):
        try:
            marks = _load(tmp_path)
            for i in range(15):
                marks = marks.change([f"{n}-{i}"], used=True)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert _load(tmp_path).keys("used") == {f"{n}-{i}" for n in range(6) for i in range(15)}


def test_several_processes_lose_nothing(tmp_path):
    code = (
        "import sys\n"
        "from posematch.library import marks as m\n"
        "m._LOCK_WAIT_S = 60.0\n"
        "marks = m.Marks.load(sys.argv[1])[0]\n"
        "for i in range(15):\n"
        "    marks = marks.change([sys.argv[2] + '-' + str(i)], used=True)\n"
    )
    procs = [subprocess.Popen([sys.executable, "-B", "-c", code, str(tmp_path), str(n)], cwd=ROOT)
             for n in range(4)]
    assert [p.wait(timeout=120) for p in procs] == [0, 0, 0, 0]
    assert _load(tmp_path).keys("used") == {f"{n}-{i}" for n in range(4) for i in range(15)}


@pytest.mark.parametrize("content", [
    "", "{", "[1, 2]", "null", "5", "{}", '{"version": "1", "files": {}}', '{"version": true, "files": {}}',
    '{"version": 1}', '{"version": 1, "files": []}', b"\xff\xfe\x00garbage",
])
def test_damaged_file_is_kept_aside(tmp_path, content):
    raw = content if isinstance(content, bytes) else content.encode()
    _put(tmp_path, raw)
    marks, warnings = Marks.load(tmp_path)
    assert len(marks) == 0 and len(warnings) == 1 and "damaged" in warnings[0]
    copies = list(tmp_path.glob(MARKS_NAME + ".corrupt-*"))
    assert [c.read_bytes() for c in copies] == [raw] and not (tmp_path / MARKS_NAME).exists()
    marks.change(["a"], used=True)
    assert _load(tmp_path).keys("used") == {"a"} and copies[0].read_bytes() == raw


def test_damaged_after_load_is_not_overwritten(tmp_path):
    marks = _load(tmp_path).change(["a"], used=True)
    _put(tmp_path, "{broken")
    with pytest.raises(MarksError, match="damaged"):
        marks.change(["b"], used=True)
    assert [c.read_text() for c in tmp_path.glob(MARKS_NAME + ".corrupt-*")] == ["{broken"]
    assert not (tmp_path / MARKS_NAME).exists()


def test_damaged_file_that_cannot_be_moved_stays(tmp_path, monkeypatch):
    _put(tmp_path, "{broken")

    def refuse(*args):
        raise PermissionError("in use")

    monkeypatch.setattr(marks_module.os, "rename", refuse)
    marks, warnings = Marks.load(tmp_path)
    assert "could not be moved" in warnings[0]
    with pytest.raises(MarksError, match="could not be moved"):
        marks.change(["a"], used=True)
    assert (tmp_path / MARKS_NAME).read_text() == "{broken"


def test_unreadable_file_is_left_alone(tmp_path):
    (tmp_path / MARKS_NAME).mkdir()  # reading a folder raises an OSError on every system
    marks, warnings = Marks.load(tmp_path)
    assert len(marks) == 0 and len(warnings) == 1
    with pytest.raises(MarksError, match="cannot be read"):
        marks.change(["a"], used=True)
    assert (tmp_path / MARKS_NAME).is_dir()


def test_bom(tmp_path):
    _put(tmp_path, b"\xef\xbb\xbf" + b'{"version": 1, "files": {"a": {"used": true}}}')
    assert _load(tmp_path).keys("used") == {"a"}


def test_unknown_and_wrong_typed_content_is_kept(tmp_path):
    _put(tmp_path, {"version": 1, "note": "x\ud800", "files": {
        "a": {"starred": True, "used": True}, "b": {"pinned": "yes"}, "c": 7,
        "d": {"pinned": True, "hidden": True}, "e": {"rating": 3}}})
    marks = _load(tmp_path)
    assert marks.get("b") == Mark() and marks.get("c") == Mark() and marks.get("d") == Mark(pinned=True)
    assert len(marks) == 2
    marks = marks.change(["a"], used=False).change(["f"], used=True)
    assert _raw(tmp_path) == {"version": 1, "note": "x\ud800", "files": {
        "a": {"starred": True}, "b": {"pinned": "yes"}, "c": 7, "d": {"pinned": True, "hidden": True},
        "e": {"rating": 3}, "f": {"used": True}}}
    marks.change(["b", "c"], pinned=True)
    assert _raw(tmp_path)["files"]["b"] == {"pinned": True} == _raw(tmp_path)["files"]["c"]


@pytest.mark.parametrize("files", [{"a": {"used": True, "new": 1}}, ["another", "shape"]])
def test_newer_version_is_read_but_never_overwritten(tmp_path, files):
    _put(tmp_path, {"version": 2, "files": files})
    before = (tmp_path / MARKS_NAME).read_bytes()
    marks, warnings = Marks.load(tmp_path)
    assert len(warnings) == 1 and "newer" in warnings[0]
    assert marks.keys("used") == ({"a"} if isinstance(files, dict) else set())
    with pytest.raises(MarksError, match="newer"):
        marks.change(["b"], used=True)
    with pytest.raises(MarksError, match="newer"):
        marks.clear("used")
    assert (tmp_path / MARKS_NAME).read_bytes() == before


@pytest.mark.parametrize("fail", ["fsync", "replace"])
def test_failed_write_keeps_the_old_file(tmp_path, monkeypatch, fail):
    marks = _load(tmp_path).change(["a"], used=True)
    before = (tmp_path / MARKS_NAME).read_bytes()

    def broken(*args):
        raise OSError("disk full")

    monkeypatch.setattr(marks_module.os, fail, broken)
    with pytest.raises(MarksError, match="disk full"):
        marks.change(["b"], used=True)
    assert (tmp_path / MARKS_NAME).read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([MARKS_NAME, MARKS_LOCK_NAME])


def test_replace_is_tried_again(tmp_path, monkeypatch):
    real, calls = os.replace, []

    def held_twice(src, dst):
        calls.append(src)
        if len(calls) < 3:
            raise PermissionError("scanner")
        real(src, dst)

    monkeypatch.setattr(marks_module.os, "replace", held_twice)
    _load(tmp_path).change(["a"], used=True)
    assert len(calls) == 3 and _load(tmp_path).keys("used") == {"a"}


def test_lock_held_by_another_process_times_out(tmp_path, monkeypatch):
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from posematch.library.marks import _MarksLock\n"
        "with _MarksLock(Path(sys.argv[1])):\n"
        "    print('held', flush=True)\n"
        "    sys.stdin.read()\n"
    )
    proc = subprocess.Popen([sys.executable, "-B", "-c", code, str(tmp_path)], cwd=ROOT,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "held"
        monkeypatch.setattr(marks_module, "_LOCK_WAIT_S", 0.2)
        with pytest.raises(MarksError, match="Try again"):
            _load(tmp_path).change(["a"], used=True)
        assert not (tmp_path / MARKS_NAME).exists()
        _put(tmp_path, "{broken")  # load cannot move it aside without the lock: it stays
        marks, warnings = Marks.load(tmp_path)
        assert len(marks) == 0 and len(warnings) == 1 and (tmp_path / MARKS_NAME).exists()
    finally:
        proc.communicate(timeout=30)


def test_marking_works_while_the_data_folder_is_locked(tmp_path):
    with DataLock(tmp_path):
        assert _load(tmp_path).change(["a"], used=True).keys("used") == {"a"}


def test_marks_survive_clearing_removing_and_pruning_and_use_the_database_keys(tmp_path, monkeypatch):
    data, folder = tmp_path / "d", tmp_path / "Bilder ä 写真"
    image = folder / "pose é.png"
    make_fake_image(image, 40)
    add_sources(data, "L", [folder])
    index_library(data, "L", FakeEngine(), "cpu")
    conn = connect(data)
    try:
        (db_key,) = [r["key"] for r in conn.execute("SELECT key FROM files")]
    finally:
        conn.close()
    monkeypatch.chdir(tmp_path)
    spellings = [image, str(image), os.path.join(folder.name, ".", image.name),
                 f"{folder}{os.sep}..{os.sep}{folder.name}{os.sep}{os.sep}{image.name}"]
    if os.name == "nt":
        spellings.append(str(image).upper())
    assert {file_key(s) for s in spellings} == {db_key}
    marks = _load(data).change([file_key(spellings[2])], pinned=True, used=True)
    before = (data / MARKS_NAME).read_bytes()
    assert "写真" in before.decode("utf-8")
    for step in (lambda: clear_analyses(data), lambda: remove_library(data, "L"), lambda: prune(data)):
        step()
        assert (data / MARKS_NAME).read_bytes() == before
    assert _load(data).get(db_key) == marks.get(db_key) == Mark(pinned=True, used=True)
