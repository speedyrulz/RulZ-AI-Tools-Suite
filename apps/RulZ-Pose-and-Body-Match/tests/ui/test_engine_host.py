"""The engine thread of the window, headless: fake engines, tokens, stop and unload, shutdown.

In-process tests use an InProcessRunner with a fake engine through an injected factory. The
unload and shutdown tests use a real EngineWorker process running a test engine from
tests/worker_engines.py (on the CPU, with the data in tmp_path).
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent.parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import worker_engines as WE  # noqa: E402
from test_worker import pid_alive  # noqa: E402

from posematch import gpu  # noqa: E402
from posematch.contract import ScoreWeights  # noqa: E402
from posematch.engine.errors import NotEnoughVramError  # noqa: E402
from posematch.engine.fake import FakeEngine, make_fake_image  # noqa: E402
from posematch.engine.runner import InProcessRunner  # noqa: E402
from posematch.engine.worker_client import EngineWorker  # noqa: E402
from posematch.imageio import load_image  # noqa: E402
from posematch.library import DataLock, add_sources  # noqa: E402
from posematch.ui import engine_host  # noqa: E402
from posematch.ui.engine_host import EngineHost, is_thread_safe_runner  # noqa: E402
from posematch.ui.errors import HostError  # noqa: E402

SIGNALS = (
    "engine_status", "input_ready", "input_failed", "index_progress", "index_finished",
    "index_failed", "references_ready", "references_failed", "ranked", "rank_failed",
)


# -- helpers --------------------------------------------------------------------------------


def pump(qapp, predicate, timeout: float = 20.0, what: str = "the condition") -> None:
    """Run the Qt event loop (the host's replies arrive through it) until `predicate()`."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError(f"timed out waiting for {what}")


def settle(qapp, seconds: float = 0.3) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.005)


class Events:
    """Every signal of a host, in order, as (name, args)."""

    def __init__(self, host: EngineHost) -> None:
        self.items: list[tuple[str, tuple]] = []
        for name in SIGNALS:
            getattr(host, name).connect(lambda *args, _n=name: self.items.append((_n, args)))

    def names(self) -> list[str]:
        return [n for n, _ in self.items]

    def of(self, name: str) -> list[tuple]:
        return [a for n, a in self.items if n == name]

    def tokens(self, name: str) -> list:
        return [a[0] for a in self.of(name)]

    def index_of(self, name: str) -> int:
        return self.names().index(name)


class GateEngine(FakeEngine):
    """The fake engine, slowed or held back. `delay` sleeps in every analyse; `gate`, when
    given, makes analyse wait until it is set (`entered` is set as soon as analyse is reached)."""

    def __init__(self, delay: float = 0.0, gate: threading.Event | None = None) -> None:
        super().__init__()
        self.delay = delay
        self.gate = gate
        self.entered = threading.Event()
        self.analysed: list[int] = []

    def analyse(self, image_rgb, boxes=None):
        self.analysed.append(int(image_rgb[0, 0, 0]))
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(30), "the test never opened the gate"
        if self.delay:
            time.sleep(self.delay)
        return super().analyse(image_rgb, boxes)


@pytest.fixture
def hosts(qapp):
    made: list[EngineHost] = []
    yield made
    for host in made:
        host.shutdown(10)
        assert not host._engine_thread.is_alive() and not host._score_thread.is_alive()


@pytest.fixture
def make_host(tmp_path, hosts):
    """make_host(engines=[...]) -> (host, events, engines): each runner the factory makes uses the
    next engine of the list (the last one again when the list runs out)."""

    def build(engines=None, *, factory=None, engine_name="fake", device="cpu"):
        engines = list(engines or [GateEngine()])
        made: list[GateEngine] = []

        def fake_factory(name, dev, idle_s):
            engine = engines[min(len(made), len(engines) - 1)]
            made.append(engine)
            return InProcessRunner(engine, dev)

        host = EngineHost(tmp_path / "data", engine_name, device, 5, factory=factory or fake_factory)
        hosts.append(host)
        return host, Events(host), made

    return build


def make_library(tmp_path: Path, n: int = 4, name: str = "L") -> tuple[Path, Path]:
    folder = tmp_path / "refs"
    for i in range(n):
        make_fake_image(folder / f"img{i}.png", -60 + 20 * i)
    data = tmp_path / "data"
    add_sources(data, name, [folder])
    return data, folder


def an_image(tmp_path: Path, name: str = "input.png") -> Path:
    return make_fake_image(tmp_path / name, 35.0)


def a_query():
    engine = FakeEngine()
    engine.load("cpu")
    return engine.analyse(load_image(make_fake_image(Path(os.environ["TEMP"]) / "posematch-ui-q.png", 40)))[0]


# -- indexing --------------------------------------------------------------------------------


def test_index_reports_progress_and_finishes(qapp, tmp_path, make_host):
    make_library(tmp_path, 4)
    host, ev, _ = make_host()
    host.start_index(1, "L")
    pump(qapp, lambda: ev.of("index_finished") or ev.of("index_failed"), what="the index run")
    assert not ev.of("index_failed")
    progress = ev.of("index_progress")
    assert [(a[1], a[2]) for a in progress] == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert all(a[0] == 1 and str(a[4]) == "ok" for a in progress)
    summary = ev.of("index_finished")[0][1]
    assert summary.analysed["ok"] == 4 and not summary.stopped
    assert host.status in ("loaded", "analysing", "not loaded")


def test_stop_mid_run_then_start_again_resumes(qapp, tmp_path, make_host):
    make_library(tmp_path, 8)
    host, ev, _ = make_host([GateEngine(delay=0.03)])
    host.index_progress.connect(lambda *a: host.stop_index() if (a[0], a[1]) == (1, 2) else None)
    host.start_index(1, "L")
    pump(qapp, lambda: ev.of("index_finished"), what="the stopped run")
    first = ev.of("index_finished")[0][1]
    assert first.stopped and 2 <= first.analysed_now < 8
    done_first = first.analysed_now

    host.start_index(2, "L")
    pump(qapp, lambda: len(ev.of("index_finished")) == 2, what="the resumed run")
    second = ev.of("index_finished")[1][1]
    assert not second.stopped
    assert second.already_valid == done_first and second.analysed_now == 8 - done_first


def test_search_during_index_is_answered_before_the_run_ends(qapp, tmp_path, make_host):
    make_library(tmp_path, 6)
    query_image = an_image(tmp_path)
    host, ev, _ = make_host([GateEngine(delay=0.05)])
    host.index_progress.connect(lambda *a: host.search(7, str(query_image)) if a[1] == 1 else None)
    host.start_index(1, "L")
    pump(qapp, lambda: ev.of("index_finished"), what="the index run")
    assert ev.of("input_ready"), "the search was never answered"
    assert ev.index_of("input_ready") < ev.index_of("index_finished")
    token, analysis = ev.of("input_ready")[0]
    assert token == 7 and len(analysis.people) == 1 and (analysis.width, analysis.height) == (96, 144)
    assert not ev.of("index_failed") and not ev.of("input_failed")
    assert ev.of("index_finished")[0][1].analysed["ok"] == 6


def test_unreadable_search_input_fails_the_search_not_the_run(qapp, tmp_path, make_host):
    make_library(tmp_path, 5)
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"this is not an image")
    host, ev, _ = make_host([GateEngine(delay=0.05)])
    host.index_progress.connect(lambda *a: host.search(3, str(bad)) if a[1] == 1 else None)
    host.start_index(1, "L")
    pump(qapp, lambda: ev.of("index_finished") or ev.of("index_failed"), what="the index run")
    assert not ev.of("index_failed")
    summary = ev.of("index_finished")[0][1]
    assert summary.analysed["ok"] == 5 and not summary.stopped
    failed = ev.of("input_failed")
    assert len(failed) == 1 and failed[0][0] == 3 and failed[0][1].kind == "unreadable"


def test_search_asked_as_the_run_ends_is_still_answered(qapp, tmp_path, make_host):
    make_library(tmp_path, 2)
    image = an_image(tmp_path)
    host, ev, _ = make_host([GateEngine(delay=0.05)])
    host.index_progress.connect(lambda *a: host.search(5, str(image)) if a[1] == 2 else None)
    host.start_index(1, "L")
    pump(qapp, lambda: ev.of("input_ready") and ev.of("index_finished"), what="both replies")


# -- searches --------------------------------------------------------------------------------


def test_search_answers_and_reports_status(qapp, tmp_path, make_host):
    image = an_image(tmp_path)
    host, ev, _ = make_host()
    assert host.status == "not loaded"
    host.search(1, image)
    pump(qapp, lambda: ev.of("input_ready"), what="the search")
    assert ev.tokens("input_ready") == [1]
    pump(qapp, lambda: host.status == "loaded", what="the status")  # sent just after the answer
    statuses = [a[0] for a in ev.of("engine_status")]
    assert "loading" in statuses and "loaded" in statuses and statuses[-1] == "loaded"
    assert statuses.index("loading") < statuses.index("loaded")
    assert host.status == "loaded"


def test_latest_search_only_is_analysed(qapp, tmp_path, make_host):
    gate = threading.Event()
    engine = GateEngine(gate=gate)
    host, ev, _ = make_host([engine])
    images = [make_fake_image(tmp_path / f"s{i}.png", 10 * i) for i in range(1, 5)]
    host.search(1, images[0])
    pump(qapp, engine.entered.is_set, what="the engine to be busy")
    for token, path in zip((2, 3, 4), images[1:]):
        host.search(token, path)  # three while busy
    gate.set()
    pump(qapp, lambda: ev.of("input_ready"), what="the last search")
    settle(qapp)
    assert ev.tokens("input_ready") == [4]  # the first one is no longer current; 2 and 3 never ran
    assert len(engine.analysed) == 2  # the one in flight, and the last


def test_a_reply_from_before_set_engine_is_dropped(qapp, tmp_path, make_host):
    gate = threading.Event()
    first, second = GateEngine(gate=gate), GateEngine()
    host, ev, made = make_host([first, second])
    image = an_image(tmp_path)
    host.search(1, image)
    pump(qapp, first.entered.is_set, what="the first engine to be busy")
    generation = host.generation
    host.set_engine("fake", "cpu", 5)
    assert host.generation == generation + 1
    gate.set()  # the old analysis now finishes: its reply must not appear
    host.search(2, image)
    pump(qapp, lambda: ev.of("input_ready"), what="the new search")
    settle(qapp)
    assert ev.tokens("input_ready") == [2]
    assert not ev.of("input_failed")
    assert len(made) == 2  # a new runner was made lazily after the change


def test_set_engine_exposes_the_new_engine_id(qapp, tmp_path, make_host, monkeypatch):
    monkeypatch.setenv("POSEMATCH_EXTRA_ENGINES", "worker_engines")
    monkeypatch.setenv("PYTHONPATH", str(TESTS_DIR) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    host, ev, _ = make_host()
    assert host.engine_id == "fake-v1"
    host.set_engine("t-rec", "cpu", 1)
    assert host.engine_id == "t-rec-v1" and host.engine_name == "t-rec" and host.has_joint_conf is True
    with pytest.raises(Exception):
        host.set_engine("no-such-engine", "cpu", 1)
    assert host.engine_id == "t-rec-v1"  # nothing changed


def test_set_engine_stops_a_running_index(qapp, tmp_path, make_host):
    make_library(tmp_path, 8)
    host, ev, _ = make_host([GateEngine(delay=0.05)])
    host.index_progress.connect(lambda *a: host.set_engine("fake", "cpu", 5) if a[1] == 1 else None)
    host.start_index(1, "L")
    settle(qapp, 1.0)
    # the run belonged to the old engine generation: none of its later replies are emitted
    assert len(ev.of("index_progress")) == 1
    assert not ev.of("index_finished") and not ev.of("index_failed")


def test_search_after_set_engine_is_not_served_on_the_old_runner(qapp, tmp_path, make_host):
    make_library(tmp_path, 8)
    image = an_image(tmp_path)
    host, ev, made = make_host([GateEngine(delay=0.1), GateEngine()])
    host.start_index(1, "L")
    pump(qapp, lambda: ev.of("index_progress"), what="the first image of the old run")
    host.set_engine("fake", "cpu", 5)  # the old run is still going: its runner is closed
    host.search(2, image)  # asked under the new generation, before the old run has ended
    pump(qapp, lambda: ev.of("input_ready") or ev.of("input_failed"), what="the search")
    settle(qapp)
    assert ev.tokens("input_ready") == [2]
    assert not ev.of("input_failed")
    assert len(made) == 2  # the search ran on the new engine's runner


# -- unload, shutdown ------------------------------------------------------------------------


def test_unload_now_with_an_in_process_runner_is_queued_for_the_engine_thread(qapp, tmp_path, make_host):
    image = an_image(tmp_path)
    host, ev, _ = make_host()
    assert not is_thread_safe_runner(InProcessRunner(FakeEngine(), "cpu"))
    host.search(1, image)
    pump(qapp, lambda: host.status == "loaded", what="a loaded engine")
    host.unload_now()
    pump(qapp, lambda: host._runner is not None and not host._runner.is_loaded, what="the unload")
    host.poll_status()
    assert host.status == "not loaded"


def test_idle_unload_shows_as_not_loaded(qapp, tmp_path, make_host):
    image = an_image(tmp_path)
    host, ev, _ = make_host()
    host.search(1, image)
    pump(qapp, lambda: host.status == "loaded", what="a loaded engine")
    host._runner.unload()  # what an idle unload does, from outside the host
    host.poll_status()  # what the 1-second timer does
    assert host.status == "not loaded"


@pytest.fixture
def worker_env(tmp_path, monkeypatch):
    rec = tmp_path / "rec"
    rec.mkdir()
    monkeypatch.setenv("POSEMATCH_EXTRA_ENGINES", "worker_engines")
    monkeypatch.setenv("PYTHONPATH", str(TESTS_DIR) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv(WE.DIR_ENV, str(rec))
    return rec


def worker_factory(name, device, idle_s):
    return EngineWorker(
        name, device, idle_unload_s=idle_s, start_timeout_s=30, load_timeout_s=30, analyse_timeout_s=30
    )


def test_unload_now_during_an_index_run_stops_it_at_once(qapp, tmp_path, make_host, worker_env):
    make_library(tmp_path, 3)
    host, ev, _ = make_host(factory=worker_factory, engine_name="t-wait-release")
    host.start_index(1, "L")
    state = worker_env / "state.txt"
    pump(qapp, lambda: state.exists() and "analysing" in state.read_text(), what="the worker to be busy")
    assert is_thread_safe_runner(host._runner)
    t0 = time.monotonic()
    host.unload_now()
    assert time.monotonic() - t0 < 3.0  # acts at once: no waiting for the image
    pump(qapp, lambda: ev.of("index_finished") or ev.of("index_failed"), what="the run to end")
    (worker_env / "release").write_text("go")  # nothing may stay blocked
    assert not ev.of("index_failed")
    summary = ev.of("index_finished")[0][1]
    assert summary.stopped
    assert host.status == "not loaded"


def test_shutdown_joins_threads_and_leaves_no_worker_process(qapp, tmp_path, make_host, worker_env):
    image = an_image(tmp_path)
    host, ev, _ = make_host(factory=worker_factory, engine_name="t-rec")
    host.search(1, image)
    pump(qapp, lambda: ev.of("input_ready") or ev.of("input_failed"), what="the search")
    assert ev.of("input_ready")
    child = host._runner._child
    assert child is not None
    pid = child.proc.pid
    assert pid_alive(pid)
    host.shutdown(10)
    assert not host._engine_thread.is_alive() and not host._score_thread.is_alive()
    end = time.monotonic() + 10
    while pid_alive(pid) and time.monotonic() < end:
        time.sleep(0.05)
    assert not pid_alive(pid)
    host.search(2, image)  # after shutdown nothing happens
    host.shutdown()  # twice is fine


def test_shutdown_during_an_in_process_index_run(qapp, tmp_path, make_host):
    make_library(tmp_path, 8)
    host, ev, _ = make_host([GateEngine(delay=0.05)])
    host.start_index(1, "L")
    pump(qapp, lambda: ev.of("index_progress"), what="the first image")
    t0 = time.monotonic()
    host.shutdown(10)
    assert time.monotonic() - t0 < 5
    assert not host._engine_thread.is_alive()


# -- errors ----------------------------------------------------------------------------------


class VramRunner:
    engine_id = "fake-v1"
    has_joint_conf = True
    load_s = None
    is_loaded = False

    def analyse_file(self, path, **kwargs):
        raise NotEnoughVramError(
            "no room", phase="load", card_name="RTX 4060 Ti", free_mib=1000, need_mib=3072,
            cards=[("RTX 4060 Ti", 1000), ("RTX 5060 Ti", 15000)],
        )

    def close(self):
        pass


def test_not_enough_vram_becomes_a_host_error_with_its_numbers(qapp, tmp_path, make_host):
    host, ev, _ = make_host(factory=lambda n, d, i: VramRunner())
    host.search(1, an_image(tmp_path))
    pump(qapp, lambda: ev.of("input_failed"), what="the failure")
    error = ev.of("input_failed")[0][1]
    assert isinstance(error, HostError) and error.kind == "not_enough_vram"
    assert (error.card_name, error.free_mib, error.need_mib) == ("RTX 4060 Ti", 1000, 3072)
    assert error.cards == (("RTX 4060 Ti", 1000), ("RTX 5060 Ti", 15000))
    assert "1000" in error.message and "3072" in error.message and "RTX 5060 Ti" in error.message


def test_a_failed_model_load_is_tried_again_with_a_fresh_runner(qapp, tmp_path, make_host):
    """The failed runner remembers its load error and would raise it again; the host drops it."""
    made, closed = [], []

    class Remembers(VramRunner):
        def close(self):
            closed.append(self)

    def factory(name, device, idle_s):
        runner = Remembers() if not made else InProcessRunner(GateEngine(), device)
        made.append(runner)
        return runner

    host, ev, _ = make_host(factory=factory)
    host.search(1, an_image(tmp_path))
    pump(qapp, lambda: ev.of("input_failed"), what="the first failure")
    assert closed == made[:1]
    host.search(2, an_image(tmp_path))
    pump(qapp, lambda: ev.of("input_ready"), what="the second search")
    assert len(made) == 2 and ev.of("input_ready")[0][0] == 2


def test_a_failed_model_load_in_an_index_run_is_tried_again(qapp, tmp_path, make_host):
    make_library(tmp_path, 2)
    made = []

    def factory(name, device, idle_s):
        made.append(1)
        return VramRunner() if len(made) == 1 else InProcessRunner(GateEngine(), device)

    host, ev, _ = make_host(factory=factory)
    host.start_index(1, "L")
    pump(qapp, lambda: ev.of("index_failed"), what="the failed run")
    host.start_index(2, "L")
    pump(qapp, lambda: ev.of("index_finished"), what="the second run")
    assert len(made) == 2


class StopRunner:
    """A runner that can be stopped from another thread: analyse waits until unload() or close(),
    then raises WorkerStopped. Counts its calls."""

    engine_id = "fake-v1"
    has_joint_conf = True
    load_s = None
    is_loaded = False
    safe_to_stop_from_any_thread = True

    def __init__(self) -> None:
        self.calls = 0
        self.entered = threading.Event()
        self.stopped = threading.Event()

    def analyse_file(self, path, **kwargs):
        from posematch.engine.errors import WorkerStopped

        self.calls += 1
        self.entered.set()
        self.stopped.wait(30)
        raise WorkerStopped("unloaded")

    def unload(self) -> None:
        self.stopped.set()

    def close(self) -> None:
        self.stopped.set()


def test_unload_now_answers_a_waiting_search_as_stopped_and_starts_nothing(qapp, tmp_path, make_host):
    make_library(tmp_path, 3)
    runners = []

    def factory(name, device, idle_s):
        runners.append(StopRunner())
        return runners[-1]

    host, ev, _ = make_host(factory=factory)
    host.start_index(1, "L")
    pump(qapp, lambda: runners and runners[0].entered.is_set(), what="the run to be busy")
    host.search(5, an_image(tmp_path))  # waits in the slot while the run analyses an image
    host.unload_now()
    pump(qapp, lambda: ev.of("index_finished") and ev.of("input_failed"), what="both answers")
    settle(qapp, 0.3)
    assert ev.of("index_finished")[0][1].stopped
    failed = ev.of("input_failed")
    assert [(a[0], a[1].kind) for a in failed] == [(5, "stopped")]
    assert len(runners) == 1 and runners[0].calls == 1  # no new runner, no analyse after the unload
    assert not ev.of("input_ready") and host.status == "not loaded"


def test_unload_now_answers_a_search_waiting_behind_a_running_search(qapp, tmp_path, make_host):
    runners = []

    def factory(name, device, idle_s):
        runners.append(StopRunner())
        return runners[-1]

    host, ev, _ = make_host(factory=factory)
    image = an_image(tmp_path)
    host.search(1, image)
    pump(qapp, lambda: runners and runners[0].entered.is_set(), what="the search to be busy")
    host.search(2, image)  # waits behind it
    host.unload_now()
    pump(qapp, lambda: ev.of("input_failed"), what="the answers")
    settle(qapp, 0.3)
    kinds = {a[0]: a[1].kind for a in ev.of("input_failed")}
    assert kinds == {2: "stopped"}  # token 1 was replaced by 2; the waiting one is answered as stopped
    assert len(runners) == 1 and runners[0].calls == 1 and not ev.of("input_ready")
    assert host.status == "not loaded"


def test_a_load_failure_in_a_search_inside_a_run_does_not_close_the_runs_runner(qapp, tmp_path, make_host, monkeypatch):
    from posematch.engine.errors import EngineLoadError

    make_library(tmp_path, 3)
    made, closed = [], []

    class Fails:
        engine_id = "fake-v1"
        has_joint_conf = True
        load_s = None
        is_loaded = False

        def analyse_file(self, path, **kwargs):
            if self in closed:
                raise RuntimeError("the runner was closed under the run")
            raise EngineLoadError("ValueError", "model file is damaged")

        def close(self):
            closed.append(self)

    def factory(name, device, idle_s):
        if not made:
            made.append(Fails())
        else:
            made.append(InProcessRunner(GateEngine(), device))
        return made[-1]

    real_index = engine_host.index_library

    def held_back(*args, **kwargs):
        host.search(2, an_image(tmp_path))  # asked inside the run: it waits for the first should_stop
        return real_index(*args, **kwargs)

    monkeypatch.setattr(engine_host, "index_library", held_back)
    host, ev, _ = make_host(factory=factory)
    host.start_index(1, "L")
    pump(qapp, lambda: ev.of("index_failed") and ev.of("input_failed"), what="both failures")
    assert ev.of("input_failed")[0][1].kind == "load_failed"
    assert ev.of("index_failed")[0][1].kind == "load_failed"  # not stopped, not a closed-runner error
    host.search(3, an_image(tmp_path))
    pump(qapp, lambda: ev.of("input_ready"), what="a search on a fresh runner")
    assert len(made) == 2

def test_real_gpu_check_error_from_a_fake_engine_becomes_not_enough_vram(qapp, tmp_path, make_host):
    class Full(GateEngine):
        def load(self, device):
            raise gpu.NotEnoughVram("only 900 MiB free", card_name="Card X", free_mib=900, need_mib=3000)

    host, ev, _ = make_host([Full()])
    host.search(1, an_image(tmp_path))
    pump(qapp, lambda: ev.of("input_failed"), what="the failure")
    error = ev.of("input_failed")[0][1]
    assert error.kind == "not_enough_vram" and error.card_name == "Card X" and error.need_mib == 3000


def test_a_held_data_lock_becomes_lock_held(qapp, tmp_path, make_host):
    data, _ = make_library(tmp_path, 2)
    host, ev, _ = make_host()
    with DataLock(data):
        host.start_index(1, "L")
        pump(qapp, lambda: ev.of("index_failed") or ev.of("index_finished"), what="the failure")
    assert ev.of("index_failed")[0][1].kind == "lock_held"
    host.start_index(2, "L")  # the lock is free again
    pump(qapp, lambda: ev.of("index_finished"), what="the run")


def test_unknown_library_is_a_library_error(qapp, tmp_path, make_host):
    make_library(tmp_path, 1)
    host, ev, _ = make_host()
    host.start_index(1, "No such library")
    pump(qapp, lambda: ev.of("index_failed"), what="the failure")
    assert ev.of("index_failed")[0][1].kind == "library_error"


def test_the_default_factory_guard_fires_when_a_test_forgets_its_own(qapp, tmp_path, hosts):
    with pytest.raises(AssertionError, match="default runner factory"):
        engine_host.default_runner_factory("fake", "cpu", None)
    host = EngineHost(tmp_path / "data", "fake", "cpu", 5)  # no factory
    hosts.append(host)
    events = Events(host)
    host.search(1, an_image(tmp_path))
    pump(qapp, lambda: events.of("input_failed"), what="the failure")
    error = events.of("input_failed")[0][1]
    assert error.kind == "other" and "default runner factory" in error.detail


def test_host_error_kinds_and_texts():
    from posematch.engine.errors import EngineAnalyseError, EngineLoadError, WorkerCrashed, WorkerStopped
    from posematch.library import LibraryError, LockHeldError
    from posematch.imageio import ImageReadError

    cases = {
        EngineLoadError("ValueError", "bad model file"): "load_failed",
        EngineAnalyseError("RuntimeError", "boom"): "engine_error",
        WorkerCrashed("WorkerCrashed", "exit code 3"): "engine_error",
        WorkerStopped("stopped"): "stopped",
        ImageReadError("cannot read x.png"): "unreadable",
        LockHeldError("busy"): "lock_held",
        LibraryError("bad db"): "library_error",
        RuntimeError("odd"): "other",
    }
    for exc, kind in cases.items():
        error = HostError.from_exception(exc)
        assert error.kind == kind, exc
        assert error.title and error.message and error.detail


# -- scoring thread ---------------------------------------------------------------------------


def test_load_references_and_rank(qapp, tmp_path, make_host):
    make_library(tmp_path, 4)
    host, ev, _ = make_host()
    host.start_index(1, "L")
    pump(qapp, lambda: ev.of("index_finished"), what="the index run")
    host.load_references(1, "L")
    pump(qapp, lambda: ev.of("references_ready"), what="the reference set")
    refset = ev.of("references_ready")[0][1]
    assert refset.scored == 4
    host.score(1, refset, a_query(), ScoreWeights(), True)
    pump(qapp, lambda: ev.of("ranked"), what="the ranking")
    result = ev.of("ranked")[0][1]
    assert ev.tokens("ranked") == [1] and len(result.ranked) == 4
    host.load_references(2, "Nope")
    pump(qapp, lambda: ev.of("references_failed"), what="the failure")
    assert ev.of("references_failed")[0][1].kind == "library_error"


def test_score_is_latest_wins(qapp, tmp_path, make_host, monkeypatch):
    make_library(tmp_path, 3)
    host, ev, _ = make_host()
    host.start_index(1, "L")
    pump(qapp, lambda: ev.of("index_finished"), what="the index run")
    host.load_references(1, "L")
    pump(qapp, lambda: ev.of("references_ready"), what="the reference set")
    refset = ev.of("references_ready")[0][1]
    query = a_query()

    release = threading.Event()
    entered = threading.Event()
    calls: list[float] = []
    real = engine_host.rank_references

    def slow_rank(rs, q, *, weights, **kwargs):
        calls.append(weights.pose)
        entered.set()
        assert release.wait(30)
        return real(rs, q, weights=weights, **kwargs)

    monkeypatch.setattr(engine_host, "rank_references", slow_rank)
    host.score(1, refset, query, ScoreWeights(pose=1.0, facing=1.0), True)
    pump(qapp, entered.is_set, what="the first ranking to start")
    for token in range(2, 32):  # a slider drag
        host.score(token, refset, query, ScoreWeights(pose=float(token), facing=1.0), True)
    release.set()
    pump(qapp, lambda: ev.of("ranked"), what="the newest ranking")
    settle(qapp)
    assert ev.tokens("ranked") == [31]
    assert calls == [1.0, 31.0]  # the one in flight and the newest: nothing in between was computed


# -- the window ------------------------------------------------------------------------------


def test_window_close_shuts_the_host_down(qapp, tmp_path):
    from posematch.ui import app as ui_app

    window = ui_app.create_window(["--data-dir", str(tmp_path)])
    window.show()
    assert window.host.engine_id.startswith("nlf-l")  # from create_engine: nothing was loaded
    assert window.host._runner is None
    assert window.host._engine_thread.is_alive()
    window.close()
    assert not window.host._engine_thread.is_alive() and not window.host._score_thread.is_alive()
