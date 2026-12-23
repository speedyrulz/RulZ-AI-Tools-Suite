"""Reading the next image of an index run while the engine works: same answers, never an old image."""

from __future__ import annotations

import os
import threading
import time

import numpy as np
import pytest

from posematch.engine import runner as runner_module
from posematch.engine.errors import EngineAnalyseError, WorkerCrashed
from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.engine.runner import InProcessRunner, ReadAhead
from posematch.imageio import ImageReadError, load_image
from posematch.library import add_sources, connect, index_library, load_people
from posematch.library.thumbs import thumbnail_jpeg
from test_worker import make, rec  # noqa: F401 - fixtures


@pytest.fixture
def reads(monkeypatch):
    """(file name, was it read ahead) of every image read in this process."""
    seen = []

    def load(path):
        seen.append((os.path.basename(path), threading.current_thread().name == "read-ahead"))
        return load_image(path)

    monkeypatch.setattr(runner_module, "load_image", load)
    return seen


def _images(tmp_path, n=4):
    return [make_fake_image(tmp_path / "refs" / f"r{i}.png", i * 25 - 60, second_person=bool(i % 2)) for i in range(n)]


def _saved(data):
    conn = connect(data)
    try:
        return [
            (row["path"], row["status"], row["error"],
             [p.joints3d.tobytes() for p in load_people(conn, row["id"], row["engine_id"])])
            for row in conn.execute(
                "SELECT f.id, f.path, a.status, a.error, a.engine_id FROM analyses a JOIN files f ON f.id = a.file_id "
                "ORDER BY f.key")
        ]
    finally:
        conn.close()


def test_an_index_run_reads_ahead_and_saves_the_same(tmp_path, reads):
    paths = _images(tmp_path)
    paths[2].write_bytes(b"not an image")
    results = []
    for name, ahead in (("with", True), ("without", False)):
        class Engine(FakeEngine):
            read_ahead = ahead

        reads.clear()
        add_sources(tmp_path / name, "L", [tmp_path / "refs"])
        index_library(tmp_path / name, "L", Engine())
        results.append(_saved(tmp_path / name))
        if ahead:  # r2 is no image: only its header is tried ahead; nothing is ahead of r3
            assert reads == [("r0.png", False), ("r1.png", True), ("r2.png", False), ("r3.png", False)]
        else:
            assert reads == [(p.name, False) for p in paths]
    assert results[0] == results[1]
    assert [r[1] for r in results[0]] == ["ok", "ok", "unreadable", "ok"]


def test_a_file_changed_after_it_was_read_is_read_again(tmp_path, reads):
    a, b = _images(tmp_path, 2)
    with InProcessRunner(FakeEngine(), "cpu") as run:
        run.analyse_file(a, thumbnail=True, next_path=b)
        assert run._ahead._job[2].wait(10)
        make_fake_image(b, 75.0)
        os.utime(b, ns=(1, 1))
        got = run.analyse_file(b, thumbnail=True)
    with InProcessRunner(FakeEngine(), "cpu") as run:
        expected = run.analyse_file(b, thumbnail=True)
    assert [p.joints3d.tobytes() for p in got.people] == [p.joints3d.tobytes() for p in expected.people]
    assert got.thumbnail_jpeg == expected.thumbnail_jpeg
    assert reads[:3] == [("r0.png", False), ("r1.png", True), ("r1.png", False)]


def test_it_holds_one_image_and_lets_go_of_it(tmp_path):
    a, b = _images(tmp_path, 2)
    ahead = ReadAhead()
    ahead.start(a, True)
    rgb, thumb = ahead.take(a, True)
    assert (rgb == load_image(a)).all() and thumb == thumbnail_jpeg(load_image(a)) and rgb.flags.writeable
    assert ahead.take(a, True) is None
    ahead.start(a, True)
    assert ahead.take(b, True) is None and ahead._job is None  # another image was asked for
    ahead.start(a, True)
    assert ahead.take(a, False) is None  # other work than was asked for
    ahead.start(tmp_path / "gone.png", True)
    assert ahead.take(tmp_path / "gone.png", True) is None


def test_the_worker_reads_ahead(make, tmp_path):  # noqa: F811
    a, b = _images(tmp_path, 2)
    worker = make("t-rec")
    worker.analyse_file(a, next_path=b)
    ahead = worker.analyse_file(b, next_path=tmp_path / "gone.png")
    again = worker.analyse_file(b)
    assert np.array_equal(ahead.people[0].joints3d, again.people[0].joints3d)
    with pytest.raises(ImageReadError):
        worker.analyse_file(tmp_path / "gone.png")
    assert worker.is_loaded


def test_an_image_is_not_blamed_for_a_crash_while_the_next_one_is_read(tmp_path):
    _images(tmp_path, 3)

    class Crashes(InProcessRunner):
        """Dies whenever r1 is read, ahead or not."""

        def analyse_file(self, path, *, next_path=None, **kwargs):
            if "r1.png" in (os.path.basename(path), os.path.basename(next_path or "")):
                raise WorkerCrashed("WorkerCrashed", "the worker process ended unexpectedly")
            return super().analyse_file(path, next_path=next_path, **kwargs)

    data = tmp_path / "data"
    add_sources(data, "L", [tmp_path / "refs"])
    summary = index_library(data, "L", runner=Crashes(FakeEngine(), "cpu"))
    assert summary.analysed["ok"] == 2 and summary.analysed["engine_error"] == 1
    assert [row[1] for row in _saved(data)] == ["ok", "engine_error", "ok"]


def _index(tmp_path, runner, **kwargs):
    data = tmp_path / "data"
    add_sources(data, "L", [tmp_path / "refs"])
    return index_library(data, "L", runner=runner, **kwargs), [row[1] for row in _saved(data)]


def test_nothing_is_read_ahead_before_the_engine_is_loaded(tmp_path, reads):
    """A next image that ends the process during the load would be a failed load: the run stops."""
    a, b = _images(tmp_path, 2)
    at_load = []

    class Engine(FakeEngine):
        def load(self, device):
            time.sleep(0.1)
            at_load.append(list(reads))
            super().load(device)

    with InProcessRunner(Engine(), "cpu") as run:
        run.analyse_file(a, next_path=b)
        assert run._ahead._job[2].wait(10)
    assert at_load == [[("r0.png", False)]]
    assert reads == [("r0.png", False), ("r1.png", True)]


def test_an_image_that_ends_the_real_worker_does_not_stop_the_run(make, tmp_path, monkeypatch):  # noqa: F811
    """The worker process dies whenever r1 is read; the engine takes a while to load."""
    hook = tmp_path / "hook"
    hook.mkdir()
    (hook / "dying_engine.py").write_text(
        "import os, sys, time\n"
        "from posematch.engine import runner\n"
        "from posematch.engine.fake import FakeEngine\n"
        "real = runner.load_image\n"
        "def load_image(path):\n"
        "    if os.path.basename(path) == 'r1.png':\n"
        "        time.sleep(0.05)\n"
        "        os._exit(9)\n"
        "    return real(path)\n"
        "if sys.modules['__main__'].__spec__.name == 'posematch.engine.worker':\n"
        "    runner.load_image = load_image\n"  # not in this process, which imports the module too
        "class Engine(FakeEngine):\n"
        "    engine_id = 't-dying-v1'\n"
        "    def load(self, device):\n"
        "        time.sleep(0.5)\n"
        "        super().load(device)\n"
        "    def analyse(self, rgb, boxes=None):\n"
        "        time.sleep(0.3)\n"
        "        return super().analyse(rgb, boxes)\n"
        "ENGINE_FACTORIES = {'t-dying': Engine}\n"
    )
    _images(tmp_path, 4)
    monkeypatch.setenv("POSEMATCH_EXTRA_ENGINES", "dying_engine")
    monkeypatch.setenv("PYTHONPATH", str(hook) + os.pathsep + os.environ["PYTHONPATH"])
    monkeypatch.syspath_prepend(str(hook))
    summary, statuses = _index(tmp_path, make("t-dying"))
    assert statuses == ["ok", "engine_error", "ok", "ok"] and not summary.stopped


def test_no_second_try_after_a_stop(tmp_path):
    _images(tmp_path, 3)
    calls = []

    class Crashes(InProcessRunner):
        def analyse_file(self, path, **kwargs):
            calls.append(os.path.basename(path))
            raise WorkerCrashed("WorkerCrashed", "the worker process ended unexpectedly")

    summary, statuses = _index(tmp_path, Crashes(FakeEngine(), "cpu"), should_stop=lambda: bool(calls))
    assert calls == ["r0.png"] and summary.stopped and statuses == ["engine_error"]


def test_running_out_of_memory_is_tried_again_without_the_next_image(tmp_path):
    _images(tmp_path, 3)

    class Tight(InProcessRunner):
        def analyse_file(self, path, *, next_path=None, **kwargs):
            if next_path is not None:
                raise EngineAnalyseError("MemoryError", "Unable to allocate 484. MiB")
            return super().analyse_file(path, **kwargs)

    assert _index(tmp_path, Tight(FakeEngine(), "cpu"))[1] == ["ok"] * 3


def test_a_very_large_image_is_not_read_ahead(tmp_path, reads, monkeypatch):
    a, b = _images(tmp_path, 2)
    monkeypatch.setattr(runner_module, "READ_AHEAD_MAX_PIXELS", 100)
    with InProcessRunner(FakeEngine(), "cpu") as run:
        run.analyse_file(a, next_path=b)
        run.analyse_file(b)
    assert reads == [("r0.png", False), ("r1.png", False)]


def test_an_image_nobody_asks_for_is_let_go(tmp_path, monkeypatch):
    a, b = _images(tmp_path, 2)
    monkeypatch.setattr(runner_module, "READ_AHEAD_HOLD_S", 0.05)
    ahead = ReadAhead()
    ahead.start(a, True)
    out = ahead._job[1]
    deadline = time.monotonic() + 10
    while (not ahead._job[2].is_set() or out) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert out == [] and ahead.take(a, True) is None
    monkeypatch.setattr(runner_module, "READ_AHEAD_HOLD_S", 60.0)
    ahead.start(a, True)
    out = ahead._job[1]
    assert ahead._job[2].wait(10)
    ahead.clear()
    deadline = time.monotonic() + 10
    while out and time.monotonic() < deadline:
        time.sleep(0.01)
    assert out == []
