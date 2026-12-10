"""clear_analyses: delete every saved analysis and thumbnail, keep libraries and their folders."""

import os
import subprocess
import sys

import pytest

from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.library import (
    DataLock,
    LockHeldError,
    add_sources,
    clear_analyses,
    connect,
    index_library,
    list_libraries,
)
from posematch.library.datadir import DB_NAME
from posematch.library.thumbs import thumbs_dir


def _count(data, table):
    conn = connect(data)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        conn.close()


def _build(tmp_path, n=4):
    data, a, b = tmp_path / "d", tmp_path / "a", tmp_path / "b"
    for i in range(n):
        make_fake_image(a / f"x{i}.png", 20 * i)
    make_fake_image(b / "z.png", 100)
    add_sources(data, "L", [a, b])
    add_sources(data, "M", [b])
    index_library(data, "L", FakeEngine(), "cpu")
    index_library(data, "M", FakeEngine(), "cpu")
    return data, a, b


def _image_state(*folders):
    out = {}
    for folder in folders:
        for p in sorted(folder.iterdir()):
            st = p.stat()
            out[p] = (p.read_bytes(), st.st_mtime_ns)
    return out


def test_clear_deletes_results_and_keeps_libraries_and_images(tmp_path):
    data, a, b = _build(tmp_path)
    before_images = _image_state(a, b)
    analyses, people = _count(data, "analyses"), _count(data, "people")
    n_thumbs = len(list(thumbs_dir(data).iterdir()))
    assert analyses > 0 and people > 0 and n_thumbs > 0
    files, source_files, sources = _count(data, "files"), _count(data, "source_files"), _count(data, "sources")
    res = clear_analyses(data)
    assert (res.analyses, res.people, res.thumbnails) == (analyses, people, n_thumbs)
    assert res.compacted is True
    assert _count(data, "analyses") == 0 and _count(data, "people") == 0
    assert list(thumbs_dir(data).iterdir()) == []
    assert (_count(data, "files"), _count(data, "source_files"), _count(data, "sources")) == (
        files, source_files, sources)
    assert _count(data, "engines") > 0
    libs = {lib.name: lib for lib in list_libraries(data)}
    assert set(libs) == {"L", "M"}
    assert libs["L"].members == 5 and len(libs["L"].sources) == 2 and libs["M"].members == 1
    assert all(sum(lib.valid_by_engine.values()) == 0 for lib in libs.values())
    assert _image_state(a, b) == before_images


def test_analysing_again_analyses_every_file_again(tmp_path):
    data, a, b = _build(tmp_path)
    clear_analyses(data)
    summary = index_library(data, "L", FakeEngine(), "cpu")
    assert summary.analysed_now == 5 and summary.already_valid == 0
    assert _count(data, "analyses") == 5 and _count(data, "people") > 0
    assert len(list(thumbs_dir(data).iterdir())) == 5


def test_a_held_lock_raises_and_nothing_is_deleted(tmp_path):
    data, _a, _b = _build(tmp_path)
    analyses, people = _count(data, "analyses"), _count(data, "people")
    thumbs = sorted(os.listdir(thumbs_dir(data)))
    with DataLock(data):
        with pytest.raises(LockHeldError):
            clear_analyses(data)
    assert (_count(data, "analyses"), _count(data, "people")) == (analyses, people)
    assert sorted(os.listdir(thumbs_dir(data))) == thumbs


def test_no_database_gives_zero_counts_and_creates_nothing(tmp_path):
    data = tmp_path / "never"
    res = clear_analyses(data)
    assert (res.analyses, res.people, res.thumbnails, res.compacted) == (0, 0, 0, False)
    assert not data.exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    clear_analyses(empty)
    assert list(empty.iterdir()) == []


def _make_dir_link(link, target):
    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        done = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                              capture_output=True)
        return done.returncode == 0 and os.path.isjunction(link)
    return False


def test_a_link_as_the_thumbnails_folder_is_not_followed(tmp_path):
    data, _a, _b = _build(tmp_path)
    folder = thumbs_dir(data)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.jpg").write_bytes(b"precious")
    for p in folder.iterdir():
        p.unlink()
    folder.rmdir()
    if not _make_dir_link(folder, outside):
        pytest.skip("a directory link cannot be made here")
    try:
        res = clear_analyses(data)
        assert res.thumbnails == 0
        assert (outside / "keep.jpg").read_bytes() == b"precious"
        assert _count(data, "analyses") == 0
    finally:
        if os.path.isjunction(folder) or os.path.islink(folder):
            os.rmdir(folder) if os.name == "nt" else os.unlink(folder)


def test_a_link_inside_the_thumbnails_folder_is_not_followed(tmp_path):
    data, _a, _b = _build(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.jpg").write_bytes(b"precious")
    sub = thumbs_dir(data) / "sub"
    if not _make_dir_link(sub, outside):
        pytest.skip("a directory link cannot be made here")
    try:
        clear_analyses(data)
        assert (outside / "keep.jpg").read_bytes() == b"precious"
    finally:
        os.rmdir(sub) if os.name == "nt" else os.unlink(sub)


def test_a_thumbnail_that_cannot_be_deleted_is_counted_and_the_rest_still_goes(tmp_path, monkeypatch):
    from posematch.library import maintenance

    data, _a, _b = _build(tmp_path)
    names = sorted(os.listdir(thumbs_dir(data)))
    stuck = names[0]
    real = os.unlink

    def unlink(path, *a, **k):
        if os.path.basename(path) == stuck:
            raise PermissionError("in use")
        return real(path, *a, **k)

    monkeypatch.setattr(maintenance.os, "unlink", unlink)
    res = clear_analyses(data)
    monkeypatch.undo()
    assert res.thumbnails_failed == 1 and res.thumbnails == len(names) - 1
    assert res.compacted is True
    assert _count(data, "analyses") == 0 and _count(data, "people") == 0
    assert os.listdir(thumbs_dir(data)) == [stuck]


def test_a_thumbnails_folder_that_cannot_be_listed_is_counted_not_raised(tmp_path, monkeypatch):
    from posematch.library import maintenance

    data, _a, _b = _build(tmp_path)

    def scandir(path):
        raise PermissionError("denied")

    monkeypatch.setattr(maintenance.os, "scandir", scandir)
    res = clear_analyses(data)
    monkeypatch.undo()
    assert res.thumbnails_failed == 1 and res.thumbnails == 0 and res.compacted is True
    assert _count(data, "analyses") == 0


def _db_bytes(data):
    out = b""
    for suffix in ("", "-wal"):
        p = data / (DB_NAME + suffix)
        if p.is_file():
            out += p.read_bytes()
    return out


def test_the_database_shrinks_and_the_old_poses_are_gone_from_it(tmp_path):
    data, _a, _b = _build(tmp_path, n=40)
    conn = connect(data)
    try:
        blobs = [r[0] for r in conn.execute("SELECT joints3d FROM people")]
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    assert blobs
    size_before = (data / DB_NAME).stat().st_size
    raw = _db_bytes(data)
    assert all(blob in raw for blob in blobs[:3])
    res = clear_analyses(data)
    assert res.compacted
    assert (data / DB_NAME).stat().st_size < size_before
    raw = _db_bytes(data)
    assert not any(blob in raw for blob in blobs)


def test_a_reader_blocking_the_compaction_still_leaves_the_deletion(tmp_path):
    data, _a, _b = _build(tmp_path)
    reader = connect(data)
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM analyses").fetchall()  # an open read transaction
        res = clear_analyses(data)
        assert res.analyses > 0
        assert res.compacted is False
    finally:
        reader.close()
    assert _count(data, "analyses") == 0 and _count(data, "people") == 0
