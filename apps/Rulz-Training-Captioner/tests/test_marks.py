"""The store of review marks (captioner/marks.py)."""
import os
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

from captioner import config, filelock, marks
from captioner.vision_check import Finding

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def app_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "APP_DIR", tmp_path / "app")
    monkeypatch.setattr(marks, "TIMEOUT", 0.05)
    monkeypatch.setattr(marks, "WAIT", 0.001)
    return tmp_path / "app"


def _db(app_dir):
    return app_dir / "marks.sqlite3"


def _bad(app_dir):
    return sorted(p for p in app_dir.iterdir() if p.name.startswith("marks.bad-"))


def _write(path, data=b"this is not a database, it is long enough to be read as a header " * 20):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def test_fingerprint_is_of_the_tidied_caption():
    assert marks.fingerprint("\na cat\r\n") == marks.fingerprint("a cat")
    assert marks.fingerprint("  \n ") == marks.fingerprint("")
    assert marks.fingerprint("a cat") != marks.fingerprint("a cat ")
    assert "cat" not in marks.fingerprint("a cat")


def test_set_get_remove_and_a_restart(tmp_path, app_dir):
    a, b = str(tmp_path / "a.png"), tmp_path / "b.png"
    store = marks.Marks()
    store.set_many([(a, "a cat", ["length", "duplicate"]), (b, "a dog", [])])
    store.close()
    store = marks.Marks()
    assert store.get_many([a, b, str(tmp_path / "c.png")]) == {
        a: (marks.fingerprint("a cat"), frozenset({"length", "duplicate"})),
        b: (marks.fingerprint("a dog"), frozenset())}
    store.set_many([(a, "a black cat", ["length"])])
    store.remove_many([b])
    assert store.get_many([a, b]) == {a: (marks.fingerprint("a black cat"), frozenset({"length"}))}
    assert store.problem is None and not store.memory_only and not store.busy and store.pending == 0
    assert b"black cat" not in _db(app_dir).read_bytes()


def test_the_key_is_the_absolute_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = marks.Marks()
    store.set_many([("a.png", "x", [])])
    full = os.path.join(str(tmp_path), ".", "a.png")
    assert list(store.get_many([full])) == [full]
    if os.name == "nt":
        assert store.get_many([full.upper()])


def test_an_odd_file_name(tmp_path):
    name = str(tmp_path / "a\udcff.png")
    store = marks.Marks()
    store.set_many([(name, "x", [])])
    assert name in store.get_many([name]) and store.problem is None


def test_prune(tmp_path, monkeypatch):
    store = marks.Marks()
    now = time.time()
    monkeypatch.setattr(marks.time, "time", lambda: now - marks.KEEP_SECONDS - 5)
    store.set_many([(tmp_path / "old.png", "x", [])])
    monkeypatch.setattr(marks.time, "time", lambda: now)
    store.set_many([(tmp_path / "new.png", "x", [])])
    store.prune_before(now - marks.KEEP_SECONDS)
    assert list(store.get_many([tmp_path / "old.png", tmp_path / "new.png"])) == [tmp_path / "new.png"]


@pytest.mark.parametrize("kind", ["EXCLUSIVE", "IMMEDIATE"])
def test_a_held_lock_is_not_damage(tmp_path, app_dir, kind):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    store = marks.Marks()
    store.set_many([(a, "old", [])])
    other = sqlite3.connect(_db(app_dir), isolation_level=None)
    other.execute(f"BEGIN {kind}")
    try:
        store.set_many([(b, "new", ["length"])])
        store.remove_many([a])
        assert store.busy and store.pending == 2 and not store.flush()
        assert store.get_many([a, b]) == {b: (marks.fingerprint("new"), frozenset({"length"}))}
        assert store.problem is None and not store.memory_only and not _bad(app_dir)
    finally:
        other.execute("ROLLBACK")
        other.close()
    assert store.get_many([a, b]) == {b: (marks.fingerprint("new"), frozenset({"length"}))}  # the next call writes
    assert not store.busy and store.pending == 0
    assert list(marks.Marks().get_many([a, b])) == [b]


def test_a_damaged_file_is_set_aside_and_never_over_an_earlier_one(tmp_path, app_dir, monkeypatch):
    monkeypatch.setattr(marks.time, "strftime", lambda f: "20260101-000000")
    a = tmp_path / "a.png"
    for n in (1, 2):
        data = _write(_db(app_dir), b"rubbish %d " % n * 100)
        store = marks.Marks()
        store.set_many([(a, "x", [])])
        assert "damaged" in store.problem and not store.memory_only
        assert a in marks.Marks().get_many([a])
        assert _bad(app_dir)[-1 if n == 1 else 0].read_bytes() == data  # "-2.sqlite3" sorts before ".sqlite3"
    assert [p.name for p in _bad(app_dir)] == ["marks.bad-20260101-000000-2.sqlite3", "marks.bad-20260101-000000.sqlite3"]


def test_a_malformed_table(tmp_path, app_dir):
    store = marks.Marks()
    store.set_many([(tmp_path / f"{i}.png", "x", []) for i in range(500)])
    data = bytearray(_db(app_dir).read_bytes())
    size = int.from_bytes(data[16:18], "big")
    data[size:] = b"\xff" * (len(data) - size)  # the header page stays
    _db(app_dir).write_bytes(data)
    assert store.get_many([tmp_path / "1.png"]) == {}
    assert "damaged" in store.problem and len(_bad(app_dir)) == 1 and not store.memory_only


def test_a_damaged_file_that_cannot_be_moved(tmp_path, app_dir, monkeypatch):
    data = _write(_db(app_dir))
    monkeypatch.setattr(marks.os, "rename", lambda *a: (_ for _ in ()).throw(PermissionError("in use")))
    store = marks.Marks()
    a = tmp_path / "a.png"
    store.set_many([(a, "x", [])])
    assert store.memory_only and "could not be set aside" in store.problem
    assert a in store.get_many([a])
    store.remove_many([a])
    assert store.get_many([a]) == {} and _db(app_dir).read_bytes() == data


def test_another_window_setting_it_aside_is_waited_for(tmp_path, app_dir):
    data = _write(_db(app_dir))
    held = filelock.take(app_dir / "marks.lock")
    store = marks.Marks()
    try:
        store.set_many([(tmp_path / "a.png", "x", [])])
        assert store.busy and store.problem is None and _db(app_dir).read_bytes() == data
    finally:
        filelock.release(held)
    assert store.flush() and len(_bad(app_dir)) == 1


def test_a_newer_version_is_left_alone(tmp_path, app_dir):
    app_dir.mkdir()
    con = sqlite3.connect(_db(app_dir))
    con.executescript("CREATE TABLE marks(something, other); PRAGMA user_version = 3;")
    con.close()
    before = _db(app_dir).read_bytes()
    store = marks.Marks()
    a = tmp_path / "a.png"
    store.set_many([(a, "x", ["length"])])
    assert store.memory_only and "newer version" in store.problem and not _bad(app_dir)
    assert store.get_many([a]) == {a: (marks.fingerprint("x"), frozenset({"length"}))}
    store.prune_before(time.time() + 1)
    assert store.get_many([a]) == {}
    store.close()
    assert _db(app_dir).read_bytes() == before


def test_an_unwritable_folder(tmp_path, app_dir):
    app_dir.write_bytes(b"a file where the folder should be")  # chmod does not stop root or Windows
    store = marks.Marks()
    a = tmp_path / "a.png"
    assert store.get_many([a]) == {}
    store.set_many([(a, "x", [])])
    assert store.memory_only and "could not be saved" in store.problem
    assert a in store.get_many([a])
    store.close()


WRITER = """
import sys, time
sys.path.insert(0, sys.argv[1])
from captioner import marks
store = marks.Marks()
print(flush=True)
sys.stdin.readline()
for i in range(100):
    store.set_many([(f"{sys.argv[2]}-{i}-{j}.png", "x", []) for j in range(5)])
end = time.time() + 30
while not store.flush() and time.time() < end:
    time.sleep(0.01)
store.close()
assert store.pending == 0 and store.problem is None, (store.pending, store.problem)
"""


def test_two_processes_writing_at_once(tmp_path, app_dir):
    env = dict(os.environ, RULZ_CAPTIONER_DIR=str(app_dir))
    procs = [subprocess.Popen([sys.executable, "-c", WRITER, APP, str(tmp_path / name)], env=env, text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
             for name in ("one", "two")]
    for p in procs:
        p.stdout.readline()
    for p in procs:
        p.stdin.write("\n")
        p.stdin.flush()
    for p in procs:
        _, err = p.communicate(timeout=60)
        assert p.returncode == 0, err
    paths = [tmp_path / f"{n}-{i}-{j}.png" for n in ("one", "two") for i in range(100) for j in range(5)]
    assert len(marks.Marks().get_many(paths)) == 1000
    assert not _bad(app_dir)


def test_a_writer_thread_and_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(marks, "TIMEOUT", 0.25)
    store = marks.Marks()
    paths = [tmp_path / f"{i}.png" for i in range(200)]
    errors = []

    def write():
        try:
            for p in paths:
                store.set_many([(p, "x", [])])
        except Exception as e:
            errors.append(e)

    t = threading.Thread(target=write)
    t.start()
    while t.is_alive():
        store.get_many(paths)
    t.join()
    assert not errors and len(store.get_many(paths)) == 200


def test_20000_paths_are_quick(tmp_path, monkeypatch):
    monkeypatch.setattr(marks, "TIMEOUT", 0.25)
    paths = [str(tmp_path / f"img_{i:05}.png") for i in range(20000)]
    store = marks.Marks()
    start = time.perf_counter()
    store.set_many([(p, "a caption " * 20, ["length"]) for p in paths])
    assert len(store.get_many(paths)) == 20000
    store.remove_many(paths)
    assert time.perf_counter() - start < 10  # about half a second; room for a slow CI disk
    assert store.get_many(paths) == {}


def test_the_file_can_be_deleted_after_close(tmp_path, app_dir):
    store = marks.Marks()
    store.set_many([(tmp_path / "a.png", "x", [])])
    store.get_many([tmp_path / "a.png"])
    store.close()
    _db(app_dir).unlink()  # Windows refuses this while a handle is open
    store.set_many([(tmp_path / "a.png", "x", [])])
    assert store.get_many([tmp_path / "a.png"]) == {} and not _db(app_dir).exists()


# ------------------------------------------------------------------ findings of the image check (2.14.0)
RED = Finding((("a red dress", "it is blue"),), ("a dog",))
FINE = Finding()


def _version_1(app_dir, rows=()):
    """The file as 2.11.0 makes it, with [(path, fingerprint, codes, made)]."""
    app_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(_db(app_dir))
    con.execute("CREATE TABLE marks(path TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,"
                " codes TEXT NOT NULL, made REAL NOT NULL) WITHOUT ROWID")
    con.executemany("INSERT INTO marks VALUES (?, ?, ?, ?)", [(marks._key(p), *row) for p, *row in rows])
    con.execute("PRAGMA user_version = 1")
    con.commit()
    con.close()


def _read(app_dir, sql):
    con = sqlite3.connect(_db(app_dir))
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def test_findings_are_kept_by_caption_and_survive_a_restart(tmp_path, app_dir):
    a, b, c = str(tmp_path / "a.png"), tmp_path / "b.png", tmp_path / "c.png"
    store = marks.Marks()
    store.set_findings([(a, "a woman in a red dress", RED), (b, "a cat", FINE)])
    store.set_many([(a, "a woman in a red dress", ["length", RED.mark_code])])
    store.close()
    store = marks.Marks()
    assert store.get_findings([a, b, c]) == {a: (marks.fingerprint("a woman in a red dress"), RED),
                                             b: (marks.fingerprint("a cat"), FINE)}
    assert store.get_many([a, b]) == {a: (marks.fingerprint("a woman in a red dress"),
                                          frozenset({"length", RED.mark_code}))}
    store.remove_many([a])  # a mark taken off leaves the finding
    assert not store.get_many([a]) and store.get_findings([a])[a][1] == RED
    store.set_findings([(a, "another caption", FINE)])
    store.remove_findings([b])
    assert store.get_findings([a, b]) == {a: (marks.fingerprint("another caption"), FINE)}
    assert store.pending == 0 and store.problem is None
    assert b"woman" not in _db(app_dir).read_bytes()  # only the words that were called wrong are kept


def test_odd_text_in_a_finding_and_an_odd_row(tmp_path, app_dir):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    odd = Finding((("half \ud83d", "a 'quote', \"too\"\n"),), ("é",))
    store = marks.Marks()
    store.set_findings([(a, "x", odd), (b, "x", FINE)])
    assert store.get_findings([a])[a][1] == odd and store.problem is None
    con = sqlite3.connect(_db(app_dir))
    for bad in ("", "null", "[]", "[[], null]", "[[[1, 2]], []]", '{"wrong": []}', "[[], [3]]"):
        con.execute("UPDATE findings SET finding = ? WHERE path = ?", (bad, marks._key(b)))
        con.commit()
        assert list(store.get_findings([a, b])) == [a], bad  # not checked, never "nothing wrong"
    con.close()


def test_prune_forgets_old_findings_too(tmp_path, app_dir, monkeypatch):
    now, old, new = time.time(), tmp_path / "old.png", tmp_path / "new.png"
    for memory in (False, True):
        store = marks.Marks()
        store.memory_only = memory
        monkeypatch.setattr(marks.time, "time", lambda: now - 100)
        store.set_findings([(old, "x", RED)])
        monkeypatch.setattr(marks.time, "time", lambda: now)
        store.set_findings([(new, "x", RED)])
        store.prune_before(now - 50)
        assert list(store.get_findings([old, new])) == [new]


def test_a_held_lock_keeps_findings_waiting(tmp_path, app_dir):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    store = marks.Marks()
    store.set_findings([(a, "x", RED)])
    other = sqlite3.connect(_db(app_dir), isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")
    try:
        store.set_findings([(b, "x", FINE)])
        store.remove_findings([a])
        store.set_many([(a, "x", [])])
        assert store.busy and store.pending == 2 and not store.flush()
        assert store.get_findings([a, b]) == {b: (marks.fingerprint("x"), FINE)}
    finally:
        other.execute("ROLLBACK")
        other.close()
    assert store.flush() and store.pending == 0
    again = marks.Marks()
    assert list(again.get_findings([a, b])) == [b] and list(again.get_many([a, b])) == [a]


# ------------------------------------------------------------------ from version 1 to 2
def test_a_version_1_file_is_upgraded_and_keeps_its_marks(tmp_path, app_dir):
    paths = [tmp_path / f"{i}.png" for i in range(1200)]
    rows = [(p, marks.fingerprint(f"caption {i}"), "duplicate,length" if i % 2 else "", 1000.5 + i)
            for i, p in enumerate(paths)]
    _version_1(app_dir, rows)
    before = _read(app_dir, "SELECT * FROM marks")
    store = marks.Marks()
    assert store.get_findings(paths) == {}  # looking is enough to upgrade it
    assert _read(app_dir, "PRAGMA user_version") == [(2,)] and _read(app_dir, "SELECT * FROM marks") == before
    assert store.get_many(paths) == {p: (print_, frozenset(filter(None, codes.split(","))))
                                     for p, print_, codes, _ in rows}
    store.set_findings([(paths[0], "caption 0", RED)])
    assert store.get_findings(paths) == {paths[0]: (marks.fingerprint("caption 0"), RED)}
    assert _read(app_dir, "SELECT * FROM marks") == before and store.problem is None and not _bad(app_dir)


def test_an_upgrade_that_breaks_off_leaves_version_1_whole(tmp_path, app_dir, monkeypatch):
    a = tmp_path / "a.png"
    _version_1(app_dir, [(a, marks.fingerprint("x"), "length", 5.0)])
    real = marks._connect

    class Con:
        def __init__(self):
            self.con = real()

        def execute(self, sql, *args):
            if sql.startswith("PRAGMA user_version ="):
                raise sqlite3.OperationalError("disk I/O error")
            return self.con.execute(sql, *args)

        def close(self):
            self.con.close()
    monkeypatch.setattr(marks, "_connect", Con)
    store = marks.Marks()
    store.set_many([(a, "y", [])])
    assert store.memory_only and "could not be saved" in store.problem
    monkeypatch.undo()
    monkeypatch.setattr(config, "APP_DIR", app_dir)
    assert _read(app_dir, "PRAGMA user_version") == [(1,)]
    assert _read(app_dir, "SELECT name FROM sqlite_master WHERE type = 'table'") == [("marks",)]
    assert marks.Marks().get_many([a]) == {a: (marks.fingerprint("x"), frozenset({"length"}))}


def test_an_upgrade_waits_for_a_busy_file(tmp_path, app_dir):
    a = tmp_path / "a.png"
    _version_1(app_dir, [(a, marks.fingerprint("x"), "", 5.0)])
    other = sqlite3.connect(_db(app_dir), isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    store = marks.Marks()
    try:
        store.set_findings([(a, "x", RED)])
        assert store.busy and store.pending == 1 and store.problem is None
    finally:
        other.execute("ROLLBACK")
        other.close()
    assert store.flush() and a in store.get_many([a]) and a in store.get_findings([a])


UPGRADER = """
import sys, time
sys.path.insert(0, sys.argv[1])
from captioner import marks
from captioner.vision_check import Finding
store = marks.Marks()
print(flush=True)
sys.stdin.readline()
store.set_findings([(sys.argv[2] + ".png", "x", Finding((("red", sys.argv[2]),)))])
store.set_many([(sys.argv[2] + "-mark.png", "x", ["length"])])
end = time.time() + 30
while not store.flush() and time.time() < end:
    time.sleep(0.01)
store.close()
assert store.pending == 0 and store.problem is None, (store.pending, store.problem)
"""


def test_windows_upgrading_the_same_file_at_once(tmp_path, app_dir):
    old = [tmp_path / f"{i}.png" for i in range(300)]
    names = [str(tmp_path / f"w{n}") for n in range(4)]
    env = dict(os.environ, RULZ_CAPTIONER_DIR=str(app_dir))
    procs = [subprocess.Popen([sys.executable, "-c", UPGRADER, APP, name], env=env, text=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) for name in names]
    for p in procs:
        p.stdout.readline()
    _version_1(app_dir, [(p, marks.fingerprint("x"), "", 5.0) for p in old])
    for p in procs:
        p.stdin.write("\n")
        p.stdin.flush()
    for p in procs:
        _, err = p.communicate(timeout=60)
        assert p.returncode == 0, err
    store = marks.Marks()
    assert len(store.get_many(old + [n + "-mark.png" for n in names])) == 304 and not _bad(app_dir)
    assert {p: f[1].wrong[0][1] for p, f in store.get_findings([n + ".png" for n in names]).items()} == {
        n + ".png": n for n in names}


def test_an_older_window_leaves_a_version_2_file_alone(tmp_path, app_dir, monkeypatch):
    """What 2.11.0 does when a newer window upgraded the file: its check of the version, with its number."""
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    _version_1(app_dir, [(a, marks.fingerprint("x"), "length", 5.0)])
    older = marks.Marks()
    monkeypatch.setattr(marks, "VERSION", 1)
    assert a in older.get_many([a])
    monkeypatch.setattr(marks, "VERSION", 2)
    newer = marks.Marks()
    newer.set_findings([(a, "x", RED)])
    before = _db(app_dir).read_bytes()
    monkeypatch.setattr(marks, "VERSION", 1)
    older.set_many([(b, "y", [])])
    assert older.memory_only and "newer version" in older.problem and b in older.get_many([a, b])
    older.close()
    assert _db(app_dir).read_bytes() == before and not _bad(app_dir)
