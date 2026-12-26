"""atomic.writing's clean-up of what killed writers left: the folder is listed once in a while, not for every file
written (caching 19,000 latents spent 500 s listing the cache folder), and never at the cost of a file still written."""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import atomic  # noqa: E402


@pytest.fixture
def listings(monkeypatch):
    """Every folder listed while the test runs (Path.iterdir goes through os.listdir or os.scandir)."""
    seen: list[str] = []
    for name in ("listdir", "scandir"):
        real = getattr(os, name)

        def counted(path=".", real=real):
            seen.append(os.path.abspath(path))
            return real(path)

        monkeypatch.setattr(os, name, counted)
    return seen


def _write(path, text="x"):
    with atomic.writing(path) as tmp:
        tmp.write_text(text)


def _old(path, text="half"):
    path.write_text(text)
    then = time.time() - 2 * atomic.STALE_TMP_SECONDS
    os.utime(path, (then, then))
    return path


DEAD = 999999  # the pid of a writer that is gone


@pytest.fixture(autouse=True)
def dead(monkeypatch):
    real = psutil.pid_exists
    gone = {DEAD}
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: pid not in gone and real(pid))
    return gone


def test_many_writes_into_one_folder_list_it_once(tmp_path, listings):
    for i in range(50):
        _write(tmp_path / f"{i}.safetensors", str(i))
    assert listings.count(str(tmp_path)) == 1, len(listings)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"{i}.safetensors" for i in range(50))
    other = tmp_path / "text"  # another folder has its own turn
    other.mkdir()
    before = listings.count(str(other))
    for i in range(5):
        _write(other / f"{i}.safetensors")
    assert listings.count(str(other)) == before + 1


def test_the_folder_is_listed_again_after_the_time_a_leftover_takes_to_count_as_one(tmp_path, listings, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(atomic.time, "monotonic", lambda: now[0])
    _write(tmp_path / "a")
    now[0] += atomic.STALE_TMP_SECONDS - 1
    _write(tmp_path / "a")
    assert listings.count(str(tmp_path)) == 1
    left = _old(tmp_path / f"a.{DEAD}-0123abcd.tmp")  # (it was too young, or not there, the first time)
    now[0] += 1
    _write(tmp_path / "a")
    assert listings.count(str(tmp_path)) == 2 and not left.exists()


def test_the_one_listing_clears_the_leftovers_of_every_name(tmp_path):
    """Later writes skip the listing, so the first one looks at all names, not only at its own."""
    pid = DEAD
    mine = _old(tmp_path / f"a.safetensors.{pid}-0123abcd.tmp")
    others = [_old(tmp_path / f"{n}.{pid}-89abcdef.tmp") for n in ("b.safetensors", "faces.json", "c.d.e", ".hidden")]
    fresh = tmp_path / f"b.safetensors.{pid}-00000000.tmp"
    fresh.write_text("half")
    foreign = [_old(tmp_path / n) for n in ("b.safetensors.tmp", "notes.tmp", f"b.{pid}.tmp", f"b.{pid}-0123ABCD.tmp",
                                            f"{pid}-0123abcd.tmp", f"b.{pid}-0123abcd.tmp.txt",
                                            "b.99999999999999999999999-0123abcd.tmp")]
    folder = tmp_path / f"d.{pid}-0123abcd.tmp"  # not a file: left alone, and no error
    folder.mkdir()
    old_form = _old(tmp_path / "a.safetensors.tmp")  # what older versions named it: for the name written only
    _write(tmp_path / "a.safetensors")
    assert not mine.exists() and not any(p.exists() for p in others) and not old_form.exists()
    assert fresh.exists() and all(p.exists() for p in foreign) and folder.is_dir()
    _old(tmp_path / "b.safetensors.tmp")
    _write(tmp_path / "b.safetensors")  # its own old form goes with its own write, the folder not listed again
    assert not (tmp_path / "b.safetensors.tmp").exists()


def test_a_file_a_live_process_still_writes_is_never_removed(tmp_path, dead):
    """However old it looks (a slow disk, a clock set back): this process's own, from another thread, and another
    process's."""
    child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    try:
        theirs = _old(tmp_path / f"latent.{child.pid}-0123abcd.tmp")
        halfway, go_on, failed = threading.Event(), threading.Event(), []

        def slow_writer():
            try:
                with atomic.writing(tmp_path / "slow") as tmp:
                    _old(tmp, "whole")
                    halfway.set()
                    go_on.wait(30)
            except BaseException as e:  # noqa: BLE001
                failed.append(e)

        t = threading.Thread(target=slow_writer)
        t.start()
        assert halfway.wait(30)
        atomic._swept.clear()  # the next write lists the folder again
        _write(tmp_path / "quick")
        go_on.set()
        t.join(30)
        assert not failed and (tmp_path / "slow").read_text() == "whole"
        assert theirs.exists()
    finally:
        child.stdin.close()
        child.wait()
    dead.add(child.pid)
    atomic._swept.clear()
    _write(tmp_path / "quick")
    assert not theirs.exists()  # its writer is gone now


def test_threads_that_write_into_one_folder_share_the_one_listing(tmp_path, listings):
    """Latents are cached with one thread per GPU: one of them lists the folder, every file arrives whole."""
    left = _old(tmp_path / f"0-0.{DEAD}-0123abcd.tmp")
    start, failed = threading.Barrier(8), []

    def worker(n):
        try:
            start.wait(30)
            for i in range(25):
                _write(tmp_path / f"{n}-{i}", f"{n}-{i}")
        except BaseException as e:  # noqa: BLE001
            failed.append(e)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not failed, failed
    assert listings.count(str(tmp_path)) == 1 and not left.exists()
    assert {p.name for p in tmp_path.iterdir()} == {f"{n}-{i}" for n in range(8) for i in range(25)}
    assert all((tmp_path / f"{n}-{i}").read_text() == f"{n}-{i}" for n in range(8) for i in range(25))
