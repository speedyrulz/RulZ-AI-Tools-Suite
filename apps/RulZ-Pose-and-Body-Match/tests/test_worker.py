"""The engine worker (the child process) and its client, with fake engines only.

Every test runs on the CPU, with the data in tmp_path. The test engines are in
tests/worker_engines.py; the worker process loads them through POSEMATCH_EXTRA_ENGINES.
"""

from __future__ import annotations

import io
import os
import struct
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pytest

TESTS_DIR = Path(__file__).resolve().parent
REPO_DIR = TESTS_DIR.parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import worker_engines as WE  # noqa: E402

from posematch import gpu  # noqa: E402
from posematch.engine import wire, worker_client  # noqa: E402
from posematch.engine.errors import (  # noqa: E402
    EngineAnalyseError,
    EngineLoadError,
    EngineWorkerError,
    NotEnoughVramError,
    WorkerCrashed,
    WorkerProtocolError,
    WorkerStopped,
    WorkerTimeout,
    classify_vram_failure,
)
from posematch.engine.fake import FakeEngine, make_fake_image  # noqa: E402
from posematch.engine.registry import create_engine, engine_names  # noqa: E402
from posematch.engine.runner import InProcessRunner  # noqa: E402
from posematch.engine.worker_client import EngineWorker  # noqa: E402
from posematch.gpu import Card  # noqa: E402
from posematch.imageio import ImageReadError, load_image  # noqa: E402
from posematch.library.thumbs import thumb_name, thumbnail_jpeg, write_thumbnail_bytes  # noqa: E402

UUID_A = "GPU-00000000-0000-0000-0000-00000000000a"
UUID_B = "GPU-00000000-0000-0000-0000-00000000000b"


# -- helpers --------------------------------------------------------------------------------


@pytest.fixture
def rec(tmp_path, monkeypatch) -> Path:
    """The folder the test engines write into; the worker process inherits the settings."""
    folder = tmp_path / "rec"
    folder.mkdir()
    monkeypatch.setenv("POSEMATCH_EXTRA_ENGINES", "worker_engines")
    old = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", str(TESTS_DIR) + (os.pathsep + old if old else ""))
    monkeypatch.setenv(WE.DIR_ENV, str(folder))
    return folder


@pytest.fixture
def make(rec):
    """Makes workers on the CPU with short timeouts and closes them all afterwards."""
    made: list[EngineWorker] = []

    def factory(name: str, device: str = "cpu", **kw) -> EngineWorker:
        kw.setdefault("start_timeout_s", 30)
        kw.setdefault("load_timeout_s", 30)
        kw.setdefault("analyse_timeout_s", 30)
        worker = EngineWorker(name, device, **kw)
        made.append(worker)
        return worker

    yield factory
    for worker in made:
        worker.close()


@pytest.fixture
def image(tmp_path) -> Path:
    return make_fake_image(tmp_path / "img" / "a.png", 40.0, second_person=True)


def lines(rec: Path, name: str) -> list[str]:
    path = rec / name
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def wait_for(predicate, timeout: float = 15.0, what: str = "the condition") -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def proc_of(worker: EngineWorker) -> subprocess.Popen:
    child = worker._child
    assert child is not None, "no worker process is running"
    return child.proc


def assert_gone(proc: subprocess.Popen) -> None:
    wait_for(lambda: proc.poll() is not None, 10, "the worker process to end")


def pid_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong(0)
        kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
        kernel32.CloseHandle(ctypes.c_void_p(handle))
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def same_people(a, b) -> None:
    assert len(a) == len(b)
    for p, q in zip(a, b):
        assert p.joints3d.tobytes() == q.joints3d.tobytes()  # exact, NaN included
        assert p.conf.tobytes() == q.conf.tobytes()
        assert p.joints2d.tobytes() == q.joints2d.tobytes()
        assert tuple(p.bbox) == tuple(q.bbox)
        assert float(p.det_score) == float(q.det_score)
        assert p.joints3d.dtype == np.float32 and q.joints3d.dtype == np.float32


# -- 1. same results as the in-process runner ----------------------------------------------


def test_worker_results_equal_in_process_results(rec, make, tmp_path):
    files = [
        make_fake_image(tmp_path / "img" / "front.png", 0.0),
        make_fake_image(tmp_path / "img" / "legs.png", 70.0, hide_legs=True, second_person=True),
        make_fake_image(tmp_path / "img" / "nobody.png", 10.0, no_person=True),
        make_fake_image(tmp_path / "img" / "big.png", -30.0, raised_arm=True, size=(700, 500)),
    ]
    worker = make("fake")
    with InProcessRunner(FakeEngine(), "cpu") as inproc:
        assert (worker.engine_id, worker.has_joint_conf) == (inproc.engine_id, inproc.has_joint_conf)
        saw_nan = False
        for path in files:
            for boxes in (None, [(5.0, 6.0, 60.0, 120.0)]):
                a = worker.analyse_file(path, boxes=boxes, thumbnail=True)
                b = inproc.analyse_file(path, boxes=boxes, thumbnail=True)
                assert (a.width, a.height) == (b.width, b.height)
                assert a.thumbnail_jpeg == b.thumbnail_jpeg and a.thumbnail_jpeg
                same_people(a.people, b.people)
                saw_nan |= any(np.isnan(p.joints3d).any() for p in a.people)
            # The thumbnail bytes are the bytes thumbnail_jpeg makes of the image.
            written = write_thumbnail_bytes(
                tmp_path / "data", str(path), 1, 2, thumbnail_jpeg(load_image(path)))
            assert written.read_bytes() == a.thumbnail_jpeg
            assert written.name == thumb_name(str(path), 1, 2)
        assert saw_nan, "the fixtures should include joints with NaN coordinates"
        assert worker.analyse_file(files[0]).thumbnail_jpeg is None
    assert worker.load_s is not None and worker.load_s >= 0


def test_arrays_with_awkward_bytes_and_nan_travel_exactly(rec, make, image):
    got = make("t-bytes").analyse_file(image).people
    same_people(got, [WE.bytes_person()])
    assert np.isnan(got[0].joints3d[0, 0])


def test_worker_starts_only_on_first_need(rec, make):
    worker = make("t-rec")
    assert worker.engine_id == "t-rec-v1" and worker._child is None
    worker.unload()  # nothing to end
    assert lines(rec, "loads.txt") == []


def test_ensure_loaded_loads_once(rec, make, image):
    worker = make("t-rec")
    worker.ensure_loaded()
    worker.ensure_loaded()
    assert len(lines(rec, "loads.txt")) == 1 and worker.load_s is not None
    worker.analyse_file(image)
    assert len(lines(rec, "loads.txt")) == 1


# -- 2. unreadable files never load the model ----------------------------------------------


def test_unreadable_file_raises_and_the_model_is_never_loaded(rec, make, tmp_path, image):
    bad = tmp_path / "img" / "bad.png"
    bad.write_bytes(b"this is not a png")
    worker = make("t-rec")
    for _ in range(2):
        with pytest.raises(ImageReadError, match="bad.png"):
            worker.analyse_file(bad, thumbnail=True)
    with pytest.raises(ImageReadError):
        worker.analyse_file(tmp_path / "img" / "missing.png")
    assert lines(rec, "loads.txt") == []
    assert worker.analyse_file(image).people  # the worker is fine afterwards
    assert len(lines(rec, "loads.txt")) == 1


# -- 3. load failures ----------------------------------------------------------------------


def test_load_raises(rec, make, image):
    worker = make("t-load-raise")
    with pytest.raises(EngineLoadError) as info:
        worker.analyse_file(image)
    assert str(info.value) == "ValueError: bad model file"
    assert (info.value.type_name, info.value.message) == ("ValueError", "bad model file")
    assert info.value.engine_load_failure == "t-load-raise-v1"
    with pytest.raises(EngineLoadError, match="bad model file"):  # again, without a retry
        worker.analyse_file(image)
    with pytest.raises(EngineLoadError):
        worker.ensure_loaded()
    assert len(lines(rec, "loads.txt")) == 1
    assert worker._child is None  # a failed load ends the worker


def test_load_crashes(rec, make, image):
    worker = make("t-load-crash")
    with pytest.raises(EngineLoadError, match="exit code 3") as info:
        worker.analyse_file(image)
    assert "about to die while loading" in str(info.value)
    assert info.value.engine_load_failure == "t-load-crash-v1"
    with pytest.raises(EngineLoadError):
        worker.analyse_file(image)
    assert len(lines(rec, "loads.txt")) == 1


def test_explicit_load_crash_is_a_load_error(rec, make):
    with pytest.raises(EngineLoadError, match="exit code 3"):
        make("t-load-crash").ensure_loaded()


def test_load_hangs(rec, make, image):
    worker = make("t-load-hang", load_timeout_s=1.5)
    t0 = time.monotonic()
    with pytest.raises(EngineLoadError, match="did not answer"):
        worker.analyse_file(image)
    assert time.monotonic() - t0 < 15
    # the process is gone: it is the only one that wrote the note
    pid = int(lines(rec, "loads.txt")[0].split("pid=")[1].split()[0])
    wait_for(lambda: not pid_alive(pid), 10, "the hung worker process to end")
    with pytest.raises(EngineLoadError):
        worker.analyse_file(image)


# -- 4. analyse failures -------------------------------------------------------------------


def test_a_failing_thumbnail_before_the_first_load_is_an_engine_error(rec, make, image):
    (rec / "thumb-fails").write_text("x")
    worker = make("t-thumb-fails")
    with pytest.raises(EngineAnalyseError) as info:
        worker.analyse_file(image, thumbnail=True)
    err = info.value
    assert not isinstance(err, EngineLoadError)
    assert (err.type_name, err.width, err.height, err.thumbnail_jpeg) == ("ValueError", 96, 144, None)
    assert lines(rec, "loads.txt") == []  # the model was not loaded for it
    assert not (rec / "thumb-fails").exists()  # the engine failed once and removed the marker
    assert len(worker.analyse_file(image, thumbnail=True).people) == 2  # not sticky
    assert len(lines(rec, "loads.txt")) == 1


@pytest.mark.parametrize("text, new_process", [
    ("CUDA error: unknown error", True),
    ("cuDNN error: CUDNN_STATUS_EXECUTION_FAILED", True),
    ("CUDA error: device-side assert triggered", True),
    ("index 5 is out of bounds", False),
])
def test_a_cuda_failure_ends_the_worker_so_the_next_call_works(rec, make, image, text, new_process):
    worker = make("t-cuda")
    worker.analyse_file(image)
    before = proc_of(worker).pid
    (rec / "cuda.txt").write_text(text, encoding="utf-8")
    with pytest.raises(EngineAnalyseError, match=text):
        worker.analyse_file(image)
    if new_process:
        assert worker.analyse_file(image).people and proc_of(worker).pid != before
    else:  # one image failed: the loaded model stays
        assert proc_of(worker).pid == before


def test_a_thumbnail_out_of_memory_is_an_engine_error_not_vram(rec, make, image, tmp_path):
    from posematch.library import add_sources, connect, index_library
    from posematch.library.thumbs import thumbs_dir

    folder = tmp_path / "refs"
    for i in range(3):
        make_fake_image(folder / f"r{i}.png", 10.0 * i)
    data = tmp_path / "data"
    add_sources(data, "L", [folder])
    (rec / "thumb-fails").write_text("oom")
    worker = make("t-thumb-fails")
    summary = index_library(data, "L", runner=worker)  # the run goes on after the first image
    assert summary.analysed["engine_error"] == 1 and summary.analysed["ok"] == 2
    conn = connect(data)
    try:
        rows = conn.execute("SELECT status, error FROM analyses ORDER BY status").fetchall()
    finally:
        conn.close()
    assert [r["status"] for r in rows] == ["engine_error", "ok", "ok"]
    assert "MemoryError: out of memory while making the thumbnail" in rows[0]["error"]
    assert len(list(thumbs_dir(data).iterdir())) == 2  # no thumbnail for the failed image
    # the same through the direct call, with a fresh failure
    (rec / "thumb-fails").write_text("oom")
    with pytest.raises(EngineAnalyseError) as info:
        worker.analyse_file(image, thumbnail=True)
    assert info.value.type_name == "MemoryError" and not isinstance(info.value, NotEnoughVramError)
    assert info.value.stage == "thumbnail"  # the stage crosses the wire
    worker.analyse_file(image)  # fine again, and an engine failure keeps stage "engine"
    with pytest.raises(EngineAnalyseError) as engine_failure:
        make("t-analyse-raise").analyse_file(image)
    assert engine_failure.value.stage == "engine"


def test_in_process_thumbnail_out_of_memory_is_an_engine_error_not_vram(rec, image, monkeypatch):
    from posematch.library import thumbs

    def broken(rgb):
        raise MemoryError("out of memory while making the thumbnail")

    monkeypatch.setattr(thumbs, "thumbnail_jpeg", broken)
    with InProcessRunner(FakeEngine(), "cpu") as runner:
        with pytest.raises(EngineAnalyseError) as info:
            runner.analyse_file(image, thumbnail=True)
        assert info.value.type_name == "MemoryError" and info.value.stage == "thumbnail"
        assert not isinstance(info.value, NotEnoughVramError)
        assert (info.value.width, info.value.height) == (96, 144)
        assert len(runner.analyse_file(image).people) == 2  # without a thumbnail it works


def test_in_process_index_records_a_thumbnail_failure_and_goes_on(rec, tmp_path, monkeypatch):
    from posematch.library import add_sources, connect, index_library, thumbs

    folder = tmp_path / "refs"
    for i in range(3):
        make_fake_image(folder / f"r{i}.png", 10.0 * i)
    add_sources(tmp_path / "data", "L", [folder])
    real, calls = thumbs.thumbnail_jpeg, []

    def fails_first(rgb):
        calls.append(1)
        if len(calls) == 1:
            raise MemoryError("out of memory while making the thumbnail")
        return real(rgb)

    monkeypatch.setattr(thumbs, "thumbnail_jpeg", fails_first)
    summary = index_library(tmp_path / "data", "L", FakeEngine(), "cpu")
    assert summary.analysed["engine_error"] == 1 and summary.analysed["ok"] == 2
    conn = connect(tmp_path / "data")
    try:
        assert sorted(r[0] for r in conn.execute("SELECT status FROM analyses")) == [
            "engine_error", "ok", "ok"]
    finally:
        conn.close()


# -- review fixes: reload after unload, sticky in-process load failure ----------------------


class _FlakyLoad(FakeEngine):
    """Loads fine until `fail_load` is set; counts analyse calls."""

    def __init__(self) -> None:
        super().__init__()
        self.fail_load = False
        self.loads = 0

    def load(self, device: str) -> None:
        self.loads += 1
        if self.fail_load:
            raise FileNotFoundError("model file went away")
        super().load(device)


def test_a_failed_reload_after_unload_never_analyses_on_an_unloaded_engine(rec, image):
    engine = _FlakyLoad()
    with InProcessRunner(engine, "cpu") as runner:
        assert len(runner.analyse_file(image).people) == 2
        runner.unload()
        engine.fail_load = True
        for _ in range(3):  # the failed reload, then two more calls
            with pytest.raises(FileNotFoundError) as info:
                runner.analyse_file(image)
            assert info.value.engine_load_failure == "fake-v1"
        assert engine.loads == 2 and engine.analyse_calls == 1  # no analyse on the dead engine
        with pytest.raises(FileNotFoundError):
            runner.ensure_loaded()


def test_session_does_not_keep_the_old_load_time_when_a_reload_fails():
    from posematch.engine.session import EngineSession

    engine = _FlakyLoad()
    session = EngineSession(engine, "cpu")
    session.ensure_loaded()
    assert session.load_s is not None
    session.close()
    engine.fail_load = True
    with pytest.raises(FileNotFoundError):
        session.ensure_loaded()
    assert session.load_s is None
    with pytest.raises(RuntimeError, match="failed to load") as info:
        session.ensure_loaded()
    assert info.value.engine_load_failure == "fake-v1"
    assert isinstance(info.value.__cause__, FileNotFoundError)


def test_in_process_load_failure_is_sticky_and_marked(rec, image):
    with InProcessRunner(WE.LoadRaises(), "cpu") as runner:
        first = None
        for n in range(3):
            with pytest.raises(ValueError, match="bad model file") as info:
                runner.analyse_file(image)
            assert info.value.engine_load_failure == "t-load-raise-v1"
            first = first or info.value
            assert info.value is first  # the first failure again, as EngineWorker does
        assert len(lines(rec, "loads.txt")) == 1
    # not enough VRAM at load is sticky too, with the same marker
    with InProcessRunner(WE.VramAtLoad(), "cpu") as runner:
        errors = []
        for _ in range(2):
            with pytest.raises(NotEnoughVramError) as info:
                runner.ensure_loaded()
            errors.append(info.value)
        assert errors[0] is errors[1] and errors[0].engine_load_failure == "t-vram-load-v1"


# -- review fixes: unload()/close() while the worker is being started -----------------------


class _Gate:
    """Blocks the starting thread at one step until the test lets it go."""

    def __init__(self) -> None:
        self.reached = threading.Event()
        self.go = threading.Event()

    def wait(self) -> None:
        self.reached.set()
        assert self.go.wait(30), "the test never let the start go on"


def start_in_thread(worker, image):
    outcome: list[BaseException | object] = []

    def call():
        try:
            outcome.append(worker.analyse_file(image))
        except BaseException as exc:  # noqa: BLE001
            outcome.append(exc)

    thread = threading.Thread(target=call)
    thread.start()
    return thread, outcome


@pytest.mark.parametrize("stop", ["unload", "close"])
@pytest.mark.parametrize("where", ["resolve", "launched", "hello"])
def test_a_stop_during_start_is_not_lost(rec, make, image, monkeypatch, where, stop):
    worker = make("t-rec")
    gate = _Gate()
    procs: list[subprocess.Popen] = []
    if where == "resolve":
        real_resolve = worker._resolve

        def slow_resolve():
            gate.wait()
            return real_resolve()

        monkeypatch.setattr(worker, "_resolve", slow_resolve)
    elif where == "launched":  # the process exists but is not published yet
        real_child = worker_client._Child

        def slow_child(proc):
            procs.append(proc)
            gate.wait()
            return real_child(proc)

        monkeypatch.setattr(worker_client, "_Child", slow_child)
    else:  # published, hello not read yet
        real_recv = worker._recv
        first = []

        def slow_recv(child, deadline):
            if not first:
                first.append(child.proc)
                procs.append(child.proc)
                gate.wait()
            return real_recv(child, deadline)

        monkeypatch.setattr(worker, "_recv", slow_recv)

    thread, outcome = start_in_thread(worker, image)
    assert gate.reached.wait(30)
    getattr(worker, stop)()  # from another thread, while the start is stalled
    gate.go.set()
    thread.join(30)
    assert not thread.is_alive()
    assert len(outcome) == 1 and isinstance(outcome[0], WorkerStopped), outcome
    assert worker._child is None
    assert lines(rec, "loads.txt") == []  # the model was never loaded
    for proc in procs:
        assert_gone(proc)
    if stop == "close":
        with pytest.raises(EngineWorkerError, match="closed"):
            worker.analyse_file(image)
    else:  # unload is not close: the next call starts a fresh worker
        assert len(worker.analyse_file(image).people) == 2  # the gate is open now


def test_a_stop_after_the_lock_is_taken_but_before_the_start_is_not_lost(rec, make, image, monkeypatch):
    worker = make("t-rec")
    gate = _Gate()
    real = worker._raise_if_load_failed
    calls = []

    def paused():
        if not calls:
            calls.append(1)
            gate.wait()  # the request holds the lock; _start has not begun
        return real()

    monkeypatch.setattr(worker, "_raise_if_load_failed", paused)
    thread, outcome = start_in_thread(worker, image)
    assert gate.reached.wait(30)
    worker.unload()
    gate.go.set()
    thread.join(30)
    assert len(outcome) == 1 and isinstance(outcome[0], WorkerStopped), outcome
    assert worker._child is None and lines(rec, "loads.txt") == []
    assert len(worker.analyse_file(image).people) == 2  # a later call starts a fresh worker


@pytest.mark.parametrize("failure", ["resolve", "popen"])
def test_a_start_failure_during_a_stop_is_a_stop_not_a_cached_load_error(
    rec, make, image, monkeypatch, failure
):
    worker = make("t-rec")
    gate = _Gate()
    real_resolve, real_popen = worker._resolve, worker_client.subprocess.Popen
    first = []

    def failing_resolve():
        if not first:
            first.append(1)
            gate.wait()
            raise gpu.GpuError("no such card")
        return real_resolve()

    def failing_popen(*args, **kwargs):
        if not first:
            first.append(1)
            gate.wait()
            raise OSError("cannot launch")
        return real_popen(*args, **kwargs)

    if failure == "resolve":
        monkeypatch.setattr(worker, "_resolve", failing_resolve)
    else:
        monkeypatch.setattr(worker_client.subprocess, "Popen", failing_popen)
    thread, outcome = start_in_thread(worker, image)
    assert gate.reached.wait(30)
    worker.unload()
    gate.go.set()
    thread.join(30)
    assert len(outcome) == 1 and isinstance(outcome[0], WorkerStopped), outcome
    assert worker._load_failure is None  # nothing sticky was cached
    assert len(worker.analyse_file(image).people) == 2  # a later call can start a worker


def test_analyse_raises_like_in_process(rec, make, image):
    worker = make("t-analyse-raise")
    with pytest.raises(EngineAnalyseError) as a:
        worker.analyse_file(image, thumbnail=True)
    with InProcessRunner(WE.AnalyseRaises(), "cpu") as inproc:
        with pytest.raises(EngineAnalyseError) as b:
            inproc.analyse_file(image, thumbnail=True)
    assert (a.value.type_name, a.value.message) == ("RuntimeError", "analyse blew up")
    assert (a.value.type_name, a.value.message) == (b.value.type_name, b.value.message)
    assert (a.value.width, a.value.height) == (b.value.width, b.value.height) == (96, 144)
    assert a.value.thumbnail_jpeg == b.value.thumbnail_jpeg and a.value.thumbnail_jpeg
    assert isinstance(b.value.__cause__, RuntimeError)
    # an engine error does not end the worker: the model stays loaded
    with pytest.raises(EngineAnalyseError):
        worker.analyse_file(image)
    assert len(lines(rec, "loads.txt")) == 2  # one in the worker, one in process


def test_analyse_crash_then_a_fresh_worker(rec, make, image):
    worker = make("t-analyse-crash")
    with pytest.raises(WorkerCrashed, match="exit code 7") as info:
        worker.analyse_file(image)
    assert isinstance(info.value, EngineAnalyseError)
    assert "about to die while analysing" in str(info.value)
    assert not isinstance(info.value, EngineLoadError)
    assert len(lines(rec, "loads.txt")) == 1
    with pytest.raises(WorkerCrashed):
        worker.analyse_file(image)  # a new worker, which loads again
    assert len(lines(rec, "loads.txt")) == 2


def test_analyse_hangs(rec, make, image):
    worker = make("t-analyse-hang", analyse_timeout_s=1.5)
    t0 = time.monotonic()
    with pytest.raises(WorkerTimeout) as info:
        worker.analyse_file(image)
    assert isinstance(info.value, EngineAnalyseError)
    assert time.monotonic() - t0 < 15
    wait_for(lambda: worker._child is None, 5, "the worker to be dropped")
    pid = int(lines(rec, "loads.txt")[0].split("pid=")[1].split()[0])
    wait_for(lambda: not pid_alive(pid), 10, "the hung worker process to end")


# -- 5. noise on standard output -----------------------------------------------------------


def test_prints_never_break_the_frame_stream(rec, make, image):
    worker = make("t-prints")
    for _ in range(2):
        assert len(worker.analyse_file(image).people) == 2
    assert worker._child is not None  # no protocol error, no restart
    assert len(lines(rec, "loads.txt")) == 1


def test_win32_write_after_the_redirect_goes_to_stderr(rec, make, image):
    if os.name != "nt":
        pytest.skip("Win32 handles")
    worker = make("t-prints")
    worker.analyse_file(image)
    child = worker._child
    wait_for(lambda: "Win32 WriteFile from analyse" in "\n".join(child.stderr_tail), 10,
             "the Win32 write to show up on standard error")
    tail = "\n".join(child.stderr_tail)
    assert "print from analyse" in tail and "os.write(1) from load" in tail


# -- 6. frames and protocol errors ---------------------------------------------------------


@pytest.mark.parametrize("length", [10, 13, 26, 0x0A0D, 0x0D0A, 0x1A1A, 0x0D0A1A])
def test_frame_round_trip_with_awkward_lengths_and_bytes(length):
    obj = {"p": "a" * (length - len('{"p":""}'))}
    data = wire.encode_frame(obj)
    assert data[:4] == struct.pack("<I", length) and len(data) == 4 + length
    # through a real binary pipe, as the worker's pipes are
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as reader, os.fdopen(write_fd, "wb") as writer:
        def send():  # a pipe holds only a few KiB: write from another thread
            wire.write_frame(writer, obj)
            wire.write_frame(writer, {"bytes": wire.bytes_to_b64(bytes([0x0A, 0x0D, 0x1A]) * 5)})
            writer.close()

        threading.Thread(target=send, daemon=True).start()
        assert wire.read_frame(reader) == obj
        second = wire.read_frame(reader)
        assert wire.bytes_from_b64(second["bytes"]) == bytes([0x0A, 0x0D, 0x1A]) * 5
        assert wire.read_frame(reader) is None


def test_person_wire_round_trip_is_exact():
    person = WE.bytes_person()
    back = wire.person_from_wire(wire.person_to_wire(person))
    same_people([person], [back])


@pytest.mark.parametrize(
    "raw",
    [
        struct.pack("<I", wire.MAX_FRAME_BYTES + 1),  # over the cap
        b"\x05\x00",  # header cut short
        struct.pack("<I", 10) + b"{}",  # payload cut short
        struct.pack("<I", 4) + b"nope",  # not JSON
        struct.pack("<I", 2) + b"[]",  # JSON, but not an object
        struct.pack("<I", 2) + b"\xff\xfe",  # not UTF-8
    ],
)
def test_broken_frames_are_protocol_errors(raw):
    with pytest.raises(wire.ProtocolError):
        wire.read_frame(io.BytesIO(raw))


def test_a_clean_end_is_none():
    assert wire.read_frame(io.BytesIO(b"")) is None


@pytest.mark.parametrize("name", ["t-bigframe", "t-junkframe", "t-wrongid"])
def test_protocol_errors_kill_the_worker(rec, make, image, name):
    worker = make(name)
    with pytest.raises(WorkerProtocolError) as info:
        worker.analyse_file(image)
    assert isinstance(info.value, WorkerCrashed)
    assert worker._child is None
    pid = int(lines(rec, "loads.txt")[0].split("pid=")[1].split()[0])
    wait_for(lambda: not pid_alive(pid), 10, "the worker process to end")


# -- 7. idle unload, unload, close ---------------------------------------------------------


def test_idle_unload(rec, make, image):
    worker = make("t-rec", idle_unload_s=0.5)
    worker.analyse_file(image)
    proc = proc_of(worker)
    assert_gone(proc)
    assert len(lines(rec, "unloads.txt")) == 1  # a polite shutdown unloaded the engine
    worker.analyse_file(image)  # starts again and loads again
    assert len(lines(rec, "loads.txt")) == 2
    assert proc_of(worker) is not proc


def test_idle_unload_waits_for_a_request_in_flight(rec, make, image):
    (rec / "hang-once").write_text("x")
    worker = make("t-hang-once", idle_unload_s=0.3, analyse_timeout_s=2)
    with pytest.raises(WorkerTimeout):  # in flight for 2 s: the idle timer must not end it
        worker.analyse_file(image)


def test_unload_ends_the_process_and_the_next_call_starts_again(rec, make, image):
    worker = make("t-rec")
    worker.analyse_file(image)
    proc = proc_of(worker)
    worker.unload()
    assert proc.poll() is not None
    worker.unload()  # safe with nothing running
    worker.analyse_file(image)
    assert len(lines(rec, "loads.txt")) == 2


def test_close_twice_and_calls_after_close(rec, make, image):
    worker = make("t-rec")
    worker.analyse_file(image)
    proc = proc_of(worker)
    worker.close()
    worker.close()
    assert proc.poll() is not None
    for call in (lambda: worker.analyse_file(image), worker.ensure_loaded):
        with pytest.raises(EngineWorkerError, match="closed"):
            call()


def test_context_manager_closes(rec, image):
    with EngineWorker("t-rec", "cpu") as worker:
        worker.analyse_file(image)
        proc = proc_of(worker)
    assert proc.poll() is not None


def test_unload_from_another_thread_ends_a_hanging_analyse(rec, make, image):
    worker = make("t-analyse-hang")
    outcome: list[BaseException] = []

    def call():
        try:
            worker.analyse_file(image)
        except BaseException as exc:  # noqa: BLE001
            outcome.append(exc)

    thread = threading.Thread(target=call)
    thread.start()
    wait_for(lambda: lines(rec, "state.txt") == ["analysing"], 15, "the analyse to start")
    proc = proc_of(worker)
    t0 = time.monotonic()
    worker.unload()
    thread.join(10)
    assert not thread.is_alive() and time.monotonic() - t0 < 10
    assert len(outcome) == 1 and isinstance(outcome[0], WorkerStopped)
    assert_gone(proc)


# -- 8. the child dies with its parent -----------------------------------------------------

_HELPER = textwrap.dedent(
    """
    import sys, threading, time
    from pathlib import Path
    from posematch.engine.worker_client import EngineWorker

    name, mode, state = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    worker = EngineWorker(name, "cpu")
    if mode == "idle":
        worker.ensure_loaded()
    else:  # a load that does not finish
        threading.Thread(target=worker.ensure_loaded, daemon=True).start()
        while worker._child is None or not state.exists():
            time.sleep(0.02)
    print(worker._child.proc.pid, flush=True)
    time.sleep(300)
    """
)


@pytest.mark.parametrize("name, mode", [("t-rec", "idle"), ("t-slow-load", "slow")])
def test_the_child_exits_when_the_parent_is_killed(rec, tmp_path, name, mode):
    script = tmp_path / "helper.py"
    script.write_text(_HELPER, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_DIR) + os.pathsep + env["PYTHONPATH"]
    helper = subprocess.Popen(
        [sys.executable, str(script), name, mode, str(rec / "state.txt")],
        stdout=subprocess.PIPE, env=env,
    )
    pid = 0
    try:
        pid = int(helper.stdout.readline().strip())
        assert pid_alive(pid)
        helper.kill()
        helper.wait(10)
        wait_for(lambda: not pid_alive(pid), 10, "the worker to exit after its parent died")
    finally:
        helper.kill()
        helper.stdout.close()


# -- 9. engine id --------------------------------------------------------------------------


def test_engine_id_mismatch_is_a_load_error(rec, make, image):
    worker = make("t-mismatch")
    with pytest.raises(EngineLoadError, match="t-mismatch-child") as info:
        worker.analyse_file(image)
    assert info.value.type_name == "EngineIdMismatch"
    assert worker._child is None
    with pytest.raises(EngineLoadError):
        worker.ensure_loaded()


# -- 10. the card --------------------------------------------------------------------------


def fake_cards(monkeypatch, free=(13000, 20000)) -> None:
    cards = [
        Card(0, "NVIDIA GeForce RTX 3090", UUID_A, free[1], 24576),
        Card(1, "NVIDIA GeForce RTX 4060 Ti", UUID_B, free[0], 16380),
    ]
    monkeypatch.setattr(gpu, "list_cards", lambda: cards)


def read_env(rec: Path) -> dict:
    import json

    return json.loads((rec / "env.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("device", ["cpu", "CPU"])
def test_cpu_hides_every_card(rec, make, image, device):
    make("t-env", device).analyse_file(image)
    assert read_env(rec) == {
        "device": "cpu", "CUDA_VISIBLE_DEVICES": "-1",
        "CUDA_DEVICE_ORDER": os.environ.get("CUDA_DEVICE_ORDER"),
    }


def test_a_card_name_becomes_its_uuid(rec, make, image, monkeypatch):
    fake_cards(monkeypatch)
    make("t-env", "RTX 4060 Ti").analyse_file(image)
    assert read_env(rec) == {
        "device": UUID_B, "CUDA_VISIBLE_DEVICES": UUID_B, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    }


def test_auto_device_takes_the_preferred_card(rec, make, image, monkeypatch):
    fake_cards(monkeypatch)
    make("t-env", "auto").analyse_file(image)
    assert read_env(rec)["device"] == UUID_B


def test_auto_device_takes_the_first_card_when_the_preferred_one_is_missing(rec, make, image, monkeypatch):
    monkeypatch.setattr(gpu, "list_cards", lambda: [Card(0, "NVIDIA GeForce RTX 3090", UUID_A, 20000, 24576)])
    make("t-env", "auto").analyse_file(image)
    assert read_env(rec)["device"] == UUID_A


def test_an_unknown_card_fails_before_any_process_starts(rec, make, image, monkeypatch):
    fake_cards(monkeypatch)

    def no_process(*args, **kwargs):
        raise AssertionError("a process was started")

    monkeypatch.setattr(worker_client.subprocess, "Popen", no_process)
    worker = make("t-env", "RTX 9999")
    with pytest.raises(EngineLoadError, match="RTX 3090.*RTX 4060 Ti") as info:
        worker.analyse_file(image)
    assert info.value.type_name == "GpuError"
    assert worker._child is None


# -- 11. not enough VRAM -------------------------------------------------------------------


def test_not_enough_vram_at_load(rec, make, image, monkeypatch):
    fake_cards(monkeypatch)
    worker = make("t-vram-load")
    with pytest.raises(NotEnoughVramError) as info:
        worker.analyse_file(image)
    err = info.value
    assert (err.phase, err.card_name, err.free_mib, err.need_mib) == ("load", "Card X", 1000, 3072)
    assert err.cards == [("NVIDIA GeForce RTX 3090", 20000), ("NVIDIA GeForce RTX 4060 Ti", 13000)]
    assert err.engine_load_failure == "t-vram-load-v1"
    with pytest.raises(NotEnoughVramError):  # raised again, no retry
        worker.analyse_file(image)
    assert len(lines(rec, "loads.txt")) == 1 and worker._child is None


def test_the_card_list_is_none_when_it_cannot_be_read(rec, make, image):
    # tests/conftest.py makes the real nvidia-smi helper raise, so listing fails here
    with pytest.raises(NotEnoughVramError) as info:
        make("t-vram-load").analyse_file(image)
    assert info.value.cards is None


@pytest.mark.parametrize("name", ["t-oom-analyse", "t-oom-torch"])
def test_out_of_memory_in_analyse_ends_the_worker(rec, make, image, monkeypatch, name):
    if name == "t-oom-torch":
        pytest.importorskip("torch")  # this fake engine raises PyTorch's own out-of-memory error
    fake_cards(monkeypatch)
    worker = make(name)
    with pytest.raises(NotEnoughVramError) as info:
        worker.analyse_file(image, thumbnail=True)
    assert info.value.phase == "analyse" and info.value.cards is not None
    assert info.value.engine_load_failure is None
    assert worker._child is None
    pid = int(lines(rec, "loads.txt")[0].split("pid=")[1].split()[0])
    wait_for(lambda: not pid_alive(pid), 10, "the worker process to end")
    with pytest.raises(NotEnoughVramError):  # not sticky: a fresh worker tries and loads again
        worker.analyse_file(image)
    assert len(lines(rec, "loads.txt")) == 2


def test_in_process_runner_classifies_the_same_way(rec, image, monkeypatch):
    fake_cards(monkeypatch)
    with InProcessRunner(WE.VramAtLoad(), "cpu") as runner:
        with pytest.raises(NotEnoughVramError) as info:
            runner.analyse_file(image)
        assert info.value.phase == "load" and info.value.free_mib == 1000
        assert info.value.engine_load_failure == "t-vram-load-v1"
    with InProcessRunner(WE.OomAtAnalyse(), "cpu") as runner:
        with pytest.raises(NotEnoughVramError) as info:
            runner.analyse_file(image)
        assert info.value.phase == "analyse"
    with InProcessRunner(WE.LoadRaises(), "cpu") as runner:
        with pytest.raises(ValueError, match="bad model file") as plain:
            runner.analyse_file(image)
        assert plain.value.engine_load_failure == "t-load-raise-v1"


class _JitError(RuntimeError):
    """Stands in for torch.jit.Error: a plain RuntimeError subclass with the CUDA text."""


def test_classify_vram_failure():
    assert classify_vram_failure(RuntimeError("CUDA out of memory. Tried to allocate 1 GiB"))
    assert classify_vram_failure(_JitError("The following operation failed in the TorchScript "
                                           "interpreter ... CUDA Out Of Memory ..."))
    assert classify_vram_failure(ValueError("nothing to see")) is None
    nlf = gpu.NotEnoughVram("low", card_name="C", free_mib=1, need_mib=2)
    got = classify_vram_failure(nlf)
    assert (got.card_name, got.free_mib, got.need_mib) == ("C", 1, 2)
    try:  # found through the cause chain
        try:
            raise RuntimeError("CUDA out of memory")
        except RuntimeError as inner:
            raise EngineAnalyseError("X", "wrapped") from inner
    except EngineAnalyseError as outer:
        assert classify_vram_failure(outer)
    torch = pytest.importorskip("torch")
    assert classify_vram_failure(torch.cuda.OutOfMemoryError("x"))


# -- 12. Ctrl+C in the caller's thread -----------------------------------------------------


def test_keyboard_interrupt_arrives_promptly_and_kills_the_worker(rec, make, image):
    import _thread

    (rec / "hang-once").write_text("x")
    worker = make("t-hang-once", analyse_timeout_s=120)

    def interrupt_when_analysing():
        wait_for(lambda: lines(rec, "state.txt") == ["analysing"], 30, "the analyse to start")
        _thread.interrupt_main()

    timer = threading.Thread(target=interrupt_when_analysing)
    timer.start()
    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        worker.analyse_file(image)
    elapsed = time.monotonic() - t0
    timer.join(5)
    assert worker._child is None
    assert elapsed < 20, f"the interrupt took {elapsed:.1f} s"
    pid = int(lines(rec, "loads.txt")[0].split("pid=")[1].split()[0])
    wait_for(lambda: not pid_alive(pid), 10, "the interrupted worker process to end")
    assert len(worker.analyse_file(image).people) == 2  # a fresh worker, which loads again
    assert len(lines(rec, "loads.txt")) == 2


# -- registry hook -------------------------------------------------------------------------


def test_extra_engines_hook(rec, monkeypatch):
    assert "t-rec" in engine_names() and create_engine("t-rec").engine_id == "t-rec-v1"
    monkeypatch.delenv("POSEMATCH_EXTRA_ENGINES")
    assert "t-rec" not in engine_names()
    with pytest.raises(ValueError, match="unknown engine"):
        create_engine("t-rec")


# -- 13. load status for a window: on_event and is_loaded -----------------------------------


def test_on_event_arrives_in_order_on_the_first_load_only(rec, make, image):
    worker = make("t-rec")
    seen: list[str] = []
    worker.analyse_file(image, on_event=seen.append)
    assert seen == ["loading", "loaded"]
    worker.analyse_file(image, on_event=seen.append)
    worker.ensure_loaded(on_event=seen.append)
    assert seen == ["loading", "loaded"]  # nothing on later calls
    assert len(lines(rec, "loads.txt")) == 1


def test_ensure_loaded_reports_its_own_load(rec, make, image):
    worker = make("t-rec")
    seen: list[str] = []
    worker.ensure_loaded(on_event=seen.append)
    assert seen == ["loading", "loaded"] and worker.is_loaded
    worker.ensure_loaded(on_event=seen.append)
    worker.analyse_file(image, on_event=seen.append)
    assert seen == ["loading", "loaded"]
    assert len(lines(rec, "loads.txt")) == 1
    # after an unload the next call loads, and says so, again
    worker.unload()
    worker.analyse_file(image, on_event=seen.append)
    assert seen == ["loading", "loaded"] * 2


def test_on_event_runs_on_the_calling_thread(rec, make, image):
    worker = make("t-rec")
    threads: list[int] = []
    done: list[str] = []

    def call() -> None:
        worker.analyse_file(image, on_event=lambda name: threads.append(threading.get_ident()))
        done.append(str(threading.get_ident()))

    t = threading.Thread(target=call)
    t.start()
    t.join(30)
    assert done and threads == [int(done[0])] * 2 and threads[0] != threading.get_ident()


@pytest.mark.parametrize("via", ["analyse", "ensure"])
def test_a_callback_that_raises_does_not_kill_the_worker(rec, make, image, capsys, via):
    worker = make("t-rec")

    def boom(name: str) -> None:
        raise RuntimeError(f"window broke on {name}")

    if via == "analyse":
        assert worker.analyse_file(image, on_event=boom).people
    else:
        worker.ensure_loaded(on_event=boom)
    proc = proc_of(worker)
    assert proc.poll() is None and worker.is_loaded
    assert worker.analyse_file(image).people  # the same process answers
    assert proc_of(worker) is proc and proc.poll() is None
    assert len(lines(rec, "loads.txt")) == 1
    err = capsys.readouterr().err
    assert "window broke on loading" in err and "window broke on loaded" in err
    worker.close()
    assert_gone(proc)


def test_a_failed_load_reports_loading_but_not_loaded(rec, make, image):
    worker = make("t-load-raise")
    seen: list[str] = []
    with pytest.raises(EngineLoadError):
        worker.analyse_file(image, on_event=seen.append)
    assert seen == ["loading"] and not worker.is_loaded
    seen.clear()
    with pytest.raises(EngineLoadError):
        worker.ensure_loaded(on_event=seen.append)  # the first failure again, no new attempt
    assert seen == []


def test_is_loaded_before_after_unload_and_after_a_crash(rec, make, image):
    worker = make("t-rec")
    assert worker.is_loaded is False and worker._child is None  # never starts anything
    worker.analyse_file(image)
    assert worker.is_loaded is True
    worker.unload()
    assert worker.is_loaded is False
    worker.ensure_loaded()
    assert worker.is_loaded is True
    proc = proc_of(worker)
    proc.kill()  # a crash from outside
    assert_gone(proc)
    assert worker.is_loaded is False
    assert worker.analyse_file(image).people  # a fresh process
    assert worker.is_loaded is True and proc_of(worker) is not proc
    worker.close()
    assert worker.is_loaded is False


def test_is_loaded_is_false_after_an_analyse_crash(rec, make, image):
    worker = make("t-analyse-crash")
    with pytest.raises(WorkerCrashed):
        worker.analyse_file(image)
    assert worker.is_loaded is False


def test_in_process_runner_on_event_and_is_loaded(rec, image):
    runner = InProcessRunner(FakeEngine(), "cpu")
    seen: list[str] = []
    try:
        assert runner.is_loaded is False
        runner.analyse_file(image, on_event=seen.append)
        assert seen == ["loading", "loaded"] and runner.is_loaded is True
        runner.analyse_file(image, on_event=seen.append)
        runner.ensure_loaded(on_event=seen.append)
        assert seen == ["loading", "loaded"]
        runner.unload()
        assert runner.is_loaded is False
        runner.ensure_loaded(on_event=seen.append)
        assert seen == ["loading", "loaded"] * 2 and runner.is_loaded is True
    finally:
        runner.close()
    assert runner.is_loaded is False


def test_in_process_runner_survives_a_raising_callback_and_a_failed_load(rec, image, capsys):
    def boom(name: str) -> None:
        raise RuntimeError("window broke")

    with InProcessRunner(FakeEngine(), "cpu") as runner:
        assert runner.analyse_file(image, on_event=boom).people
        assert runner.is_loaded
    assert "window broke" in capsys.readouterr().err
    seen: list[str] = []
    with InProcessRunner(WE.LoadRaises(), "cpu") as bad:
        with pytest.raises(ValueError):
            bad.ensure_loaded(on_event=seen.append)
        assert seen == ["loading"] and bad.is_loaded is False
