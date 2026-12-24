"""The new-files check: its numbers equal what the next index run analyses, and it writes nothing."""

import hashlib
import os
import shutil
import threading

import pytest

from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.library import (
    CheckResult,
    LibraryError,
    add_sources,
    check_library,
    connect,
    index_library,
    remove_library,
    scan,
)
from posematch.library import check as check_module
from posematch.library.datadir import DB_NAME


def _engine(engine_id="fake-v1"):
    engine = FakeEngine()
    engine.engine_id = engine_id
    return engine


def _folder(path, n=3, first=0):
    for i in range(first, first + n):
        make_fake_image(path / f"img{i}.png", -60 + 10 * i)
    return path


def _lib(tmp_path, *sources, name="L"):
    data = tmp_path / "data"
    add_sources(data, name, list(sources))
    return data


def _index(data, name="L", engine_id="fake-v1"):
    return index_library(data, name, _engine(engine_id), "cpu")


def _db_bytes(data):
    return {
        n: hashlib.sha256((data / n).read_bytes()).hexdigest()
        for n in (DB_NAME, DB_NAME + "-wal") if (data / n).exists() and (data / n).stat().st_size
    }


def _tree(folder):
    return sorted(
        os.path.join(root, n) for root, dirs, files in os.walk(folder) for n in dirs + files
        if not n.endswith(("-wal", "-shm"))  # SQLite's own helper files of a read-only connection
    )


def _agrees(data, new, changed, unchecked=(), name="L", engine_id="fake-v1"):
    """Check, see that nothing was written, then index and compare. Returns the index summary."""
    before, names = _db_bytes(data), _tree(data)
    result = check_library(data, name, engine_id)
    assert _db_bytes(data) == before and _tree(data) == names
    assert result == CheckResult(new, changed, tuple(str(p) for p in unchecked))
    summary = _index(data, name, engine_id)
    assert result.todo == summary.to_do == summary.analysed_now
    return summary


def _retime(path, seconds=5):
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + seconds * 1_000_000_000))


def test_new_library_then_everything_done_then_new_and_changed_files(tmp_path):
    folder = _folder(tmp_path / "refs", 4)
    data = _lib(tmp_path, folder)
    _agrees(data, 4, 0)
    _agrees(data, 0, 0)
    make_fake_image(folder / "sub" / "new.png", 20)
    (folder / "img1.png").write_bytes((folder / "img1.png").read_bytes() + b"more")  # other size
    _retime(folder / "img2.png")  # same size, other mtime
    (folder / "img3.png").rename(folder / "renamed.png")
    (folder / "notes.txt").write_text("not an image")
    _agrees(data, 2, 2)
    _agrees(data, 0, 0)


def test_engine_errors_and_other_engines(tmp_path):
    data = _lib(tmp_path, _folder(tmp_path / "refs"))
    _index(data)
    conn = connect(data)
    try:
        conn.execute("UPDATE analyses SET status = 'engine_error' WHERE file_id = "
                     "(SELECT MIN(file_id) FROM analyses)")
    finally:
        conn.close()
    _agrees(data, 0, 1)
    _agrees(data, 3, 0, engine_id="fake-v2")


def test_overlapping_and_single_file_sources_and_another_library(tmp_path):
    folder = _folder(tmp_path / "refs")
    _folder(folder / "sub", 2, first=3)
    one = _folder(tmp_path / "single", 1, first=6) / "img6.png"
    data = _lib(tmp_path, folder, folder / "sub", folder / "img0.png", one)
    add_sources(data, "Other", [folder / "sub"])
    _index(data, "Other")
    _agrees(data, 4, 0)
    _agrees(data, 0, 0)


def test_a_member_no_longer_listed_and_missing_sources(tmp_path):
    folder, gone = _folder(tmp_path / "refs"), _folder(tmp_path / "gone", 2, first=3)
    one = _folder(tmp_path / "single", 1, first=6) / "img6.png"
    data = _lib(tmp_path, folder, gone, one)
    # indexed with another engine: they are members without a fake-v1 analysis
    _index(data, engine_id="fake-v2")
    (folder / "img0.png").unlink()
    shutil.rmtree(gone)
    one.unlink()
    _agrees(data, 2, 0, unchecked=(gone, one))


def test_a_file_in_a_missing_source_counts_through_another_one(tmp_path):
    folder = _folder(tmp_path / "refs")
    data = _lib(tmp_path, folder / "img0.png", folder)
    _index(data)
    _retime(folder / "img0.png")
    _agrees(data, 0, 1)


def test_partly_unreadable_folder(tmp_path, monkeypatch):
    folder = _folder(tmp_path / "refs")
    _folder(folder / "locked", 2, first=3)
    data = _lib(tmp_path, folder)
    real = os.scandir

    def flaky(path="."):
        if os.fspath(path).endswith("locked"):
            raise PermissionError("denied")
        return real(path)

    monkeypatch.setattr(os, "scandir", flaky)
    _agrees(data, 3, 0, unchecked=(folder,))


@pytest.mark.parametrize("known", [False, True])
def test_a_file_that_cannot_be_stat_ed(tmp_path, monkeypatch, known):
    """A new one is analysed (as unreadable); a known one keeps its analysis and is left alone."""
    folder = _folder(tmp_path / "refs")
    data = _lib(tmp_path, folder)
    if known:
        _index(data)
        _retime(folder / "img1.png")
    real = scan._stat

    def broken(path):
        return (None, None) if path.endswith("img1.png") else real(path)

    real_os_stat = os.stat

    def os_stat(path, *a, **k):
        if str(path).endswith("img1.png"):
            raise PermissionError("denied")
        return real_os_stat(path, *a, **k)

    monkeypatch.setattr(scan, "_stat", broken)
    monkeypatch.setattr(check_module, "_stat", broken)
    monkeypatch.setattr(os, "stat", os_stat)
    _agrees(data, 0 if known else 3, 0)
    _agrees(data, 0, 0)  # an unreadable analysis of a file without a size stays valid


def test_a_source_that_drops_while_its_files_are_stat_ed(tmp_path, monkeypatch):
    folder = _folder(tmp_path / "refs")
    data = _lib(tmp_path, folder)

    def lost(path):
        return None, None

    real = os.path.lexists
    monkeypatch.setattr(scan, "_stat", lost)
    monkeypatch.setattr(check_module, "_stat", lost)
    monkeypatch.setattr(scan.os.path, "lexists", lambda p: str(p) != str(folder) and real(p))
    _agrees(data, 0, 0, unchecked=(folder,))


def test_the_apps_own_folders_are_not_counted(tmp_path):
    root = _folder(tmp_path / "refs")
    data = root / "data"
    add_sources(data, "L", [root])
    for name in ("thumbs", "handover", "inputs"):
        make_fake_image(data / name / "own.png", 0)
    make_fake_image(data / "mine.png", 0)
    _agrees(data, 4, 0)
    _agrees(data, 0, 0)


@pytest.mark.skipif(os.name == "nt", reason="needs a file name that is not UTF-8")
def test_a_name_the_database_cannot_store_is_not_counted(tmp_path):
    folder = _folder(tmp_path / "refs")
    with open(os.fsencode(folder) + b"/bad\xff.png", "wb") as fh:
        fh.write((folder / "img0.png").read_bytes())
    data = _lib(tmp_path, folder)
    summary = _agrees(data, 3, 0)
    assert len(summary.unusable_names) == 1


@pytest.mark.parametrize("after", [0, 1, 3, 5])
def test_cancel(tmp_path, after):
    data = _lib(tmp_path, _folder(tmp_path / "a", 2), _folder(tmp_path / "b", 2))
    calls = []

    def cancelled():
        calls.append(threading.get_ident())
        return len(calls) > after

    result = check_library(data, "L", "fake-v1", cancelled)
    assert result == CheckResult(0, 0, (), cancelled=True)
    assert len(calls) == after + 1


def test_cancel_is_answered_inside_a_big_source(tmp_path, monkeypatch):
    folder = tmp_path / "big"
    folder.mkdir()
    for i in range(2000):
        (folder / f"{i}.png").write_bytes(b"")
    data = _lib(tmp_path, folder)
    stats, calls = [], []
    real = check_module._stat
    monkeypatch.setattr(check_module, "_stat", lambda p: (stats.append(p), real(p))[1])

    def cancelled():
        calls.append(threading.get_ident())
        return len(stats) >= 500

    assert check_library(data, "L", "fake-v1", cancelled).cancelled
    assert len(stats) < 2000
    assert set(calls) == {threading.get_ident()}
    assert check_library(data, "L", "fake-v1").todo == 2000


def test_no_library_and_a_library_removed_during_the_check(tmp_path):
    with pytest.raises(LibraryError):
        check_library(tmp_path / "data", "L", "fake-v1")
    assert not (tmp_path / "data").exists()
    data = _lib(tmp_path, _folder(tmp_path / "refs"))
    with pytest.raises(LibraryError):
        check_library(data, "nope", "fake-v1")

    def remove():
        remove_library(data, "L")  # works: the check holds no lock and no connection
        return False

    calls = iter([remove])
    with pytest.raises(LibraryError):
        check_library(data, "L", "fake-v1", lambda: next(calls, lambda: False)())
