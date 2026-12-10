"""The data folder, the version guard, the lock and the schema."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from posematch.contract import FORMAT_VERSION
from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.library import (
    DataLock,
    LibraryError,
    LibraryVersionError,
    LockHeldError,
    SourceError,
    add_sources,
    connect,
    index_library,
    list_libraries,
    prune,
    remove_library,
)

REPO = Path(__file__).resolve().parent.parent


def test_default_data_dir_is_blocked_inside_tests():
    from posematch.library import datadir

    with pytest.raises(AssertionError, match="without a test data folder"):
        datadir.default_data_dir()


def test_default_data_dir_value(monkeypatch):
    from posematch.library import datadir

    monkeypatch.undo()  # drop the guard to read the real function; no folder is created
    monkeypatch.setenv("LOCALAPPDATA", r"C:\Somewhere")
    assert datadir.default_data_dir() == Path(r"C:\Somewhere") / "RulZ Pose and Body Match"


def test_schema_and_settings(tmp_path):
    conn = connect(tmp_path / "d")
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"meta", "libraries", "sources", "files", "source_files", "engines", "analyses",
            "people"} <= tables
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
    assert meta == {"schema_version": "1", "format_version": str(FORMAT_VERSION)}
    conn.close()
    assert (tmp_path / "d" / "library.sqlite").is_file()


@pytest.mark.parametrize("key", ["schema_version", "format_version"])
def test_version_guard(tmp_path, key):
    data = tmp_path / "d"
    conn = connect(data)
    conn.execute("UPDATE meta SET value = '99' WHERE key = ?", (key,))
    conn.close()
    before = (data / "library.sqlite").read_bytes()
    with pytest.raises(LibraryVersionError) as e:
        connect(data)
    assert key in str(e.value) and "99" in str(e.value) and "schema_version=1" in str(e.value)
    with pytest.raises(LibraryVersionError):
        add_sources(data, "L", [tmp_path])
    assert (data / "library.sqlite").read_bytes()[:100] == before[:100]  # not overwritten


def test_a_foreign_database_is_refused(tmp_path):
    import sqlite3

    data = tmp_path / "d"
    data.mkdir()
    c = sqlite3.connect(data / "library.sqlite")
    c.execute("CREATE TABLE other (x)")
    c.commit()
    c.close()
    with pytest.raises(LibraryError, match="meta"):
        connect(data)


def test_lock_refuses_a_second_holder_and_frees_on_release(tmp_path):
    data = tmp_path / "d"
    make_fake_image(tmp_path / "refs" / "a.png", 0)
    add_sources(data, "L", [tmp_path / "refs"])
    with DataLock(data):
        with pytest.raises(LockHeldError, match="another"):
            index_library(data, "L", FakeEngine(), "cpu")
        with pytest.raises(LockHeldError):
            prune(data)
        with pytest.raises(LockHeldError):
            remove_library(data, "L")
        with pytest.raises(LockHeldError):
            DataLock(data).acquire()
        add_sources(data, "M", [tmp_path / "refs"])  # add and list need no lock
    assert index_library(data, "L", FakeEngine(), "cpu").analysed["ok"] == 1


def test_a_lock_file_left_behind_does_not_block(tmp_path):
    data = tmp_path / "d"
    make_fake_image(tmp_path / "refs" / "a.png", 0)
    add_sources(data, "L", [tmp_path / "refs"])
    (data / "index.lock").write_text("left by a killed run")
    assert index_library(data, "L", FakeEngine(), "cpu").analysed["ok"] == 1
    assert (data / "index.lock").exists()  # the file stays on disk, and that is fine


def test_a_lock_held_by_another_process_and_released_when_it_is_killed(tmp_path):
    data = tmp_path / "d"
    code = (
        "import sys; sys.path.insert(0, sys.argv[2]);"
        "from posematch.library.lock import DataLock;"
        "l = DataLock(sys.argv[1]); l.acquire(); print('locked', flush=True); sys.stdin.read()"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(data), str(REPO)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert child.stdout.readline().strip() == "locked"
        with pytest.raises(LockHeldError):
            DataLock(data).acquire()
        child.kill()  # a killed holder: the operating system releases the lock
        child.wait(timeout=30)
        deadline = time.monotonic() + 10  # Windows may take a moment to close the dead handle
        while True:
            try:
                with DataLock(data):
                    break
            except LockHeldError:
                assert time.monotonic() < deadline, "the lock of a killed process was never freed"
                time.sleep(0.1)
        assert (data / "index.lock").exists()
    finally:
        if child.poll() is None:
            child.kill()
        child.stdin.close()
        child.stdout.close()


def test_add_sources_checks_every_path_before_adding(tmp_path):
    (tmp_path / "notes.txt").write_text("x")
    folder = tmp_path / "refs"
    make_fake_image(folder / "a.png", 0)
    data = tmp_path / "d"
    with pytest.raises(SourceError, match="no such"):
        add_sources(data, "L", [folder, tmp_path / "missing"])
    with pytest.raises(SourceError, match="supported"):
        add_sources(data, "L", [tmp_path / "notes.txt"])
    from posematch.library import list_libraries

    assert list_libraries(data) == []  # nothing was added, not even the library
    r = add_sources(data, "L", [folder, folder / "a.png"])
    assert r.created and [s.kind for s in r.added] == ["folder", "file"]
    r = add_sources(data, "l", [folder])  # same library (case-insensitive), same path
    assert not r.created and r.added == [] and len(r.existing) == 1


def test_engine_session_moved_but_still_importable_from_the_harness():
    from posematch.engine.session import EngineSession
    from tools.bakeoff import analyse, pipeline

    assert analyse.EngineSession is EngineSession
    assert pipeline.EngineSession is EngineSession


def test_a_refused_database_keeps_its_journal_mode(tmp_path):
    import sqlite3

    data = tmp_path / "d"
    data.mkdir()
    c = sqlite3.connect(data / "library.sqlite")
    assert c.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    c.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    c.executemany("INSERT INTO meta VALUES (?, ?)",
                  [("schema_version", "99"), ("format_version", str(FORMAT_VERSION))])
    c.commit()
    c.close()
    with pytest.raises(LibraryVersionError):
        connect(data)
    c = sqlite3.connect(data / "library.sqlite")
    try:
        assert c.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    finally:
        c.close()
    conn = connect(tmp_path / "fresh")  # a new database still ends up in WAL mode
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    finally:
        conn.close()


# -- remove_source ---------------------------------------------------------------------------


def _count(data, table):
    conn = connect(data)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        conn.close()


def test_remove_source_removes_one_source_and_keeps_the_files_on_disk(tmp_path):
    from posematch.library import remove_source

    data, a, b = tmp_path / "d", tmp_path / "a", tmp_path / "b"
    make_fake_image(a / "x.png", 0)
    make_fake_image(a / "y.png", 30)
    make_fake_image(b / "z.png", 60)
    add_sources(data, "L", [a, b])
    index_library(data, "L", FakeEngine(), "cpu")
    analyses = _count(data, "analyses")
    res = remove_source(data, "l", str(a) + os.sep)  # name case and a trailing slash do not matter
    assert (res.library, res.path, res.kind, res.members_left) == ("L", str(a), "folder", 1)
    assert sorted(p.name for p in a.iterdir()) == ["x.png", "y.png"]  # images untouched
    assert _count(data, "sources") == 1 and _count(data, "source_files") == 1
    assert _count(data, "files") == 3 and _count(data, "analyses") == analyses  # prune clears them
    listed = list_libraries(data)[0]
    assert listed.members == 1 and [s.path for s in listed.sources] == [str(b)]
    prune(data)
    assert _count(data, "files") == 1
    # removing the last source leaves an empty library, not a missing one
    assert remove_source(data, "L", b).members_left == 0
    assert list_libraries(data)[0].members == 0


def test_a_file_reachable_through_two_sources_stays_a_member(tmp_path):
    from posematch.library import remove_source

    data, folder = tmp_path / "d", tmp_path / "refs"
    make_fake_image(folder / "x.png", 0)
    make_fake_image(folder / "y.png", 30)
    add_sources(data, "L", [folder, folder / "x.png"])
    index_library(data, "L", FakeEngine(), "cpu")
    assert list_libraries(data)[0].members == 2
    assert remove_source(data, "L", folder).members_left == 1  # x.png, through its own source
    assert _count(data, "files") == 2
    assert remove_source(data, "L", folder / "x.png").members_left == 0


def test_remove_source_matches_the_path_as_add_sources_does(tmp_path, monkeypatch):
    from posematch.library import remove_source

    data, folder = tmp_path / "d", tmp_path / "refs"
    make_fake_image(folder / "x.png", 0)
    add_sources(data, "L", [folder])
    monkeypatch.chdir(tmp_path)
    assert remove_source(data, "L", "refs").members_left == 0  # a relative path, as add_sources takes


def test_remove_source_errors(tmp_path):
    from posematch.library import LibraryNotFound, remove_source

    data, folder, other = tmp_path / "d", tmp_path / "refs", tmp_path / "other"
    make_fake_image(folder / "x.png", 0)
    other.mkdir()
    add_sources(data, "L", [folder])
    with pytest.raises(LibraryNotFound):
        remove_source(data, "Nope", folder)
    with pytest.raises(SourceError) as info:
        remove_source(data, "L", other)
    assert str(folder) in str(info.value) and "'L'" in str(info.value)
    assert _count(data, "sources") == 1  # nothing was removed
    with DataLock(data):
        with pytest.raises(LockHeldError):
            remove_source(data, "L", folder)
    assert _count(data, "sources") == 1
    assert remove_source(data, "L", folder).members_left == 0
