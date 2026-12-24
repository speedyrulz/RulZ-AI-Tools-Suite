"""2.7.0: switch to this server. No Qt: a fake manager stands in for the window."""
from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

import pytest

from rulz_comfy_launcher import switcher as sw_mod
from rulz_comfy_launcher.command import validate_together
from rulz_comfy_launcher.model import (GPU_AUTO, GPU_CPU, GPU_LEAST, GPU_SELECT, GpuRef, Profile)
from rulz_comfy_launcher.switcher import (CANCEL, CANCELLED, CHECKING, FAILED, LATER, NOW, PORT_WAIT, QUEUED,
                                          RUNNING, STARTED, STARTING, STOPPING, STOP_MARGIN, Server, Switcher,
                                          in_the_way, refusal)


def profile(pid, port, mode=GPU_SELECT, gpus=("g0",), name=None, backend="wsl"):
    p = Profile()
    p.id, p.name, p.port, p.gpu_mode, p.backend = pid, name or pid.upper(), port, mode, backend
    p.gpus = [GpuRef(uuid=g, name=g) for g in gpus]
    return p


def server(pid, port, state=RUNNING, **kw):
    settings = kw.pop("settings", None) or (profile(pid, port, **kw),)
    return Server(pid, pid.upper(), state, settings)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class Rec:
    """One fake server."""
    def __init__(self, p, state, busy=False, restart_on_crash=False):
        self.profile, self.state, self.busy = p, state, busy
        self.run = 1
        self.stop_timeout = 10
        self.restart_asked = False
        self.held = False
        self.restart_on_crash = restart_on_crash
        self.stop_takes = 2.0
        self.ends_at = None


class Fake:
    def __init__(self, clock):
        self.clock = clock
        self.recs: dict[str, Rec] = {}
        self.deleted: set[str] = set()
        self.allowed = True
        self.port_held = False
        self.answer = NOW
        self.latest: dict[str, tuple[int, bool]] = {}   # the latest answered reading: (run, busy)
        self.during_question = None
        self.problems: list[str] = []
        self.look_later = False
        self.pending_looks: list = []
        self.prepare_later = False
        self.pending_prepare: list = []
        self.prepares = 0
        self.started_with = None
        self.on_stop = None
        self.questions: list = []
        self.stops: list[str] = []
        self.starts: list = []
        self.released: list[str] = []
        self.dropped: list[str] = []
        self.logs: list[tuple[str, str]] = []
        self.results: list = []

    def add(self, pid, port, state=RUNNING, busy=False, **kw):
        crash = kw.pop("restart_on_crash", False)
        rec = self.recs[pid] = Rec(profile(pid, port, **kw), state, busy, crash)
        return rec

    # -- Host
    def servers(self):
        return [Server(i, r.profile.name, r.state, (r.profile,), r.run, r.stop_timeout, r.restart_asked)
                for i, r in self.recs.items()]

    def exists(self, pid):
        return pid not in self.deleted

    def may_act(self):
        return self.allowed

    def rendering(self, pid):
        return pid in self.recs and self.latest.get(pid) == (self.recs[pid].run, True)

    def read(self, switcher, pid, busy):
        """A regular reading of a running server."""
        if busy is not None:
            self.latest[pid] = (self.recs[pid].run, busy)
        switcher.reading(pid, busy)

    def look(self, ids, done):
        # The answer is what was true when the look went out, however late it arrives.
        said = {i for i in ids if i in self.recs and self.recs[i].busy}
        for i in said:
            self.latest[i] = (self.recs[i].run, True)

        def answer():
            done(said | {i for i in ids if self.rendering(i)})
        if self.look_later:
            self.pending_looks.append(answer)
        else:
            answer()

    def ask(self, question):
        self.questions.append(question)
        if self.during_question:
            self.during_question()
        return self.answer

    def hold(self, pid):
        if pid in self.recs:
            self.recs[pid].held = True

    def release(self, pid):
        self.released.append(pid)
        if pid in self.recs:
            self.recs[pid].held = False

    def drop_restart(self, pid, reason):
        self.dropped.append(pid)
        self.recs[pid].restart_asked = False

    def stop(self, pid):
        self.stops.append(pid)
        rec = self.recs.get(pid)
        if rec is not None:
            rec.restart_asked = False
            if rec.state == QUEUED:
                del self.recs[pid]
            elif rec.state != STOPPING:
                rec.state = STOPPING
                rec.ends_at = self.clock() + rec.stop_takes
        if self.on_stop:
            self.on_stop()

    def port_in_use(self, port):
        return self.port_held

    def prepare(self, payload, done):
        self.prepares += 1
        said = f"reading {self.prepares}"
        if self.prepare_later:
            self.pending_prepare.append(lambda: done(said))
        else:
            done(said)

    def start(self, payload, reading):
        self.started_with = reading
        self.starts.append((payload, sorted(self.recs)))
        return list(self.problems)

    def log(self, pid, message):
        self.logs.append((pid, message))

    def ended(self, result):
        self.results.append(result)

    # -- the world
    def advance(self, switcher, seconds, step=0.5, readings=True):
        for _ in range(int(seconds / step)):
            self.clock.now += step
            for pid, rec in list(self.recs.items()):
                if rec.state == STOPPING and rec.ends_at is not None and self.clock() >= rec.ends_at:
                    del self.recs[pid]
            if readings:
                for pid, rec in list(self.recs.items()):
                    if rec.state == RUNNING:
                        self.read(switcher, pid, rec.busy)
            switcher.tick()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def fake(clock):
    return Fake(clock)


@pytest.fixture
def sw(fake, clock):
    return Switcher(fake, clock)


TARGET = profile("t", 8000)
PAYLOAD = object()


def begin(sw, target=TARGET):
    assert sw.begin(target, PAYLOAD) == ""


def only_result(fake):
    assert len(fake.results) == 1
    return fake.results[0]


def test_no_qt():
    code = "import sys, rulz_comfy_launcher.switcher; print(any(m.startswith('PySide6') for m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert out.stdout.strip() == "False"


# ---------------------------------------------------------------- what is in the way
MODES = [(GPU_AUTO, ()), (GPU_CPU, ()), (GPU_SELECT, ("g0",)), (GPU_SELECT, ("g1",)), (GPU_SELECT, ("g0", "g1"))]


@pytest.mark.parametrize("a", MODES)
@pytest.mark.parametrize("b", MODES)
@pytest.mark.parametrize("port", [8000, 8001])
def test_in_the_way_is_what_validate_together_calls_a_clash(a, b, port):
    target = profile("t", 8000, a[0], a[1])
    other = server("o", port, mode=b[0], gpus=b[1])
    assert bool(in_the_way(target, [other])) == bool(validate_together([target], [other.settings[0]]))


def test_gpu_rules_by_example():
    def hit(mine, theirs):
        return bool(in_the_way(profile("t", 1, *mine), [server("o", 2, mode=theirs[0], gpus=theirs[1])]))

    every, cpu, g0, g1 = (GPU_AUTO, ()), (GPU_CPU, ()), (GPU_SELECT, ("g0",)), (GPU_SELECT, ("g1",))
    assert hit(every, every) and hit(every, g0) and hit(g0, every) and hit(g0, g0)
    assert not hit(g0, g1) and not hit(cpu, every) and not hit(every, cpu) and not hit(cpu, cpu)


def test_windows_and_wsl_share_cards_and_ports():
    assert in_the_way(TARGET, [server("o", 8001, backend="windows")])
    assert in_the_way(TARGET, [server("o", 8000, mode=GPU_CPU, gpus=(), backend="windows")])


@pytest.mark.parametrize("allowed,target,hit", [
    (("g0",), (GPU_SELECT, ("g0",)), True), (("g1",), (GPU_SELECT, ("g0",)), False),
    ((), (GPU_SELECT, ("g0",)), True), (("g1",), (GPU_AUTO, ()), True), ((), (GPU_CPU, ()), False)])
def test_unresolved_least_used_counts_when_it_might_take_the_card(allowed, target, hit):
    other = server("o", 8001, QUEUED, mode=GPU_LEAST, gpus=allowed)
    assert bool(in_the_way(profile("t", 8000, *target), [other])) == hit


def test_either_settings_of_a_server_with_a_waiting_restart_count():
    other = server("o", 0, settings=(profile("o", 8001, gpus=("g1",)), profile("o", 8001, gpus=("g0",))))
    assert in_the_way(TARGET, [other]) == [other]


def test_the_target_itself_is_never_in_the_way():
    assert in_the_way(TARGET, [server("t", 8000)]) == []


def test_refused_targets(fake, sw):
    assert "Least used GPU" in refusal(profile("t", 1, GPU_LEAST), [])
    for state, words in ((RUNNING, "already running"), (STOPPING, "still stopping"), (QUEUED, "waiting to start"),
                         (CHECKING, "being checked"), (STARTING, "already starting")):
        fake.add("t", 8000, state)
        assert words in sw.begin(TARGET, PAYLOAD)
        assert not sw.active and not fake.stops


# ---------------------------------------------------------------- the normal way
def test_nothing_in_the_way_starts_at_once(fake, sw):
    fake.add("a", 8001, gpus=("g1",), busy=True)
    begin(sw)
    assert fake.starts == [(PAYLOAD, ["a"])] and not fake.stops and not fake.questions
    assert only_result(fake).kind == STARTED and not sw.active


def test_idle_and_waiting_are_stopped_without_a_question(fake, sw):
    fake.add("a", 8001)
    fake.add("q", 8002, QUEUED)
    begin(sw)
    assert sorted(fake.stops) == ["a", "q"] and not fake.questions and not fake.starts
    assert sw.status().text == "Waiting for A to stop"
    fake.advance(sw, 1.5)
    assert not fake.starts                      # STOPPING is not gone
    fake.advance(sw, 1)
    assert fake.starts == [(PAYLOAD, [])]
    assert sorted(only_result(fake).stopped) == ["A", "Q"]


def test_log_lines_for_target_and_stopped(fake, sw):
    fake.add("a", 8001)
    begin(sw)
    fake.advance(sw, 3)
    assert ("t", "Switching to this server: 'A' is stopped first.") in fake.logs
    assert ("a", "Stopping: switching to 'T'.") in fake.logs
    assert ("t", "The switch to 'T' is done. It is starting.") in fake.logs


def test_one_question_for_all_busy_servers_then_now(fake, sw):
    fake.add("a", 8001, busy=True)
    fake.add("b", 8002, busy=True)
    fake.add("c", 8003)
    fake.add("q", 8004, QUEUED)
    fake.during_question = lambda: fake.stops and pytest.fail("stopped before the answer")
    begin(sw)
    assert len(fake.questions) == 1
    q = fake.questions[0]
    assert [s.id for s in q.rendering] == ["a", "b"] and [s.id for s in q.idle] == ["c"]
    assert [s.id for s in q.waiting] == ["q"]
    assert sorted(fake.stops) == ["a", "b", "c", "q"]
    fake.advance(sw, 3)
    assert only_result(fake).kind == STARTED


def test_cancel_in_the_box_stops_nothing(fake, sw):
    fake.add("a", 8001, busy=True)
    fake.add("c", 8002)
    fake.answer = CANCEL
    begin(sw)
    assert not fake.stops and only_result(fake).kind == CANCELLED and "Nothing was started" in fake.results[0].message


def test_when_the_queue_is_done_idle_servers_are_stopped_last(fake, sw):
    a = fake.add("a", 8001, busy=True)
    b = fake.add("b", 8002, busy=True)
    fake.add("c", 8003)
    fake.add("q", 8004, QUEUED)
    fake.answer = LATER
    begin(sw)
    assert fake.stops == ["q"]                  # a waiting start is dropped with the answer
    assert sw.status().text == "Waiting for the queues of A and B"
    fake.advance(sw, 60)
    assert fake.stops == ["q"] and all(r.held for r in fake.recs.values())
    a.busy = False
    fake.advance(sw, 15)
    assert fake.stops == ["q"]                  # not yet 15 idle seconds
    fake.advance(sw, 5)
    assert fake.stops == ["q", "a"]
    assert sw.status().text == "Waiting for B's queue"
    b.busy = False
    fake.advance(sw, 25)
    assert fake.stops == ["q", "a", "b", "c"]
    fake.advance(sw, 5)
    assert only_result(fake).kind == STARTED


def test_no_answer_or_a_new_job_starts_the_queue_wait_again(fake, sw, clock):
    a = fake.add("a", 8001, busy=True)
    fake.answer = LATER
    begin(sw)
    a.busy = False
    fake.advance(sw, 14)
    sw.reading("a", None)
    fake.advance(sw, 14)
    assert not fake.stops
    fake.advance(sw, 3)
    assert fake.stops == ["a"]


def test_the_last_fresh_reading_holds_the_stop_back(fake, sw, clock):
    a = fake.add("a", 8001, busy=True)
    fake.answer = LATER
    begin(sw)
    a.busy = False
    fake.advance(sw, 14)
    a.busy = True                                # no regular reading tells of it
    fake.advance(sw, 5, readings=False)
    sw.reading("a", False)
    assert not fake.stops and sw.status().phase == sw_mod.WAITING_QUEUE


@pytest.mark.parametrize("answer", [NOW, LATER])
def test_an_idle_server_that_began_to_render_is_not_stopped_unasked(fake, sw, answer):
    a = fake.add("a", 8001, busy=True)
    c = fake.add("c", 8002)
    fake.answer = answer
    fake.during_question = lambda: setattr(c, "busy", True)
    begin(sw)
    a.busy = False
    fake.advance(sw, 40)
    assert "c" not in fake.stops and sw.status().text == "Waiting for C's queue"
    c.busy = False
    fake.advance(sw, 25)
    assert "c" in fake.stops


def test_a_checking_server_that_may_render_is_asked_about(fake, sw):
    fake.add("a", 8001, CHECKING, busy=True)
    fake.answer = CANCEL
    begin(sw)
    assert [s.id for s in fake.questions[0].rendering] == ["a"]


def test_a_look_that_answers_later(fake, sw):
    fake.add("a", 8001)
    fake.look_later = True
    begin(sw)
    assert sw.status().phase == sw_mod.LOOKING and not fake.stops
    fake.pending_looks.pop()()
    assert fake.stops == ["a"]


def test_a_look_that_never_answers_ends_the_switch(fake, sw):
    fake.add("a", 8001)
    fake.look_later = True
    begin(sw)
    fake.advance(sw, 20)
    assert only_result(fake).kind == FAILED and not fake.stops
    fake.pending_looks.pop()()                   # late: nothing happens
    assert not fake.stops and not fake.starts


# ---------------------------------------------------------------- what ends it
def test_a_second_switch_is_refused(fake, sw):
    fake.add("a", 8001)
    begin(sw)
    assert "Already switching to 'T'" in sw.begin(profile("u", 9000), PAYLOAD)
    assert sw.target_id == "t" and sw.concerns("a") and sw.concerns("t") and not sw.concerns("u")


@pytest.mark.parametrize("state", [QUEUED, STARTING, RUNNING])
def test_a_new_server_in_the_way_is_not_stopped(fake, sw, state):
    fake.add("a", 8001, busy=True)
    fake.add("c", 8002)
    fake.answer = LATER
    begin(sw)
    fake.add("n", 8003, state)
    sw.tick()
    r = only_result(fake)
    assert r.kind == FAILED and "'N' started meanwhile" in r.message
    assert not fake.stops and sorted(fake.released) == ["a", "c"]


def test_a_new_server_during_the_question_stops_nothing(fake, sw):
    fake.add("a", 8001, busy=True)
    fake.during_question = lambda: fake.add("n", 8003)
    begin(sw)
    assert not fake.stops and "'N'" in only_result(fake).message


def test_an_unrelated_server_may_start(fake, sw):
    fake.add("a", 8001)
    begin(sw)
    fake.add("n", 8003, gpus=("g1",))
    fake.advance(sw, 3)
    assert only_result(fake).kind == STARTED and "n" not in fake.stops


@pytest.mark.parametrize("how", ["between ticks", "seen gone first"])
def test_a_stopped_server_started_again_ends_the_switch(fake, sw, how):
    a = fake.add("a", 8001)
    fake.add("b", 8002).stop_takes = 30
    begin(sw)
    if how == "seen gone first":
        fake.advance(sw, 3)
        fake.add("a", 8001)
    else:
        a.state, a.run = STARTING, 2
    sw.tick()
    r = only_result(fake)
    assert "'A' was started again" in r.message and "not undone" in r.message and not fake.starts


def test_a_dropped_start_that_is_started_by_hand_ends_it(fake, sw):
    fake.add("q", 8002, QUEUED)
    fake.add("a", 8001)
    begin(sw)
    fake.add("q", 8002, STARTING)
    sw.tick()
    assert "'Q' was started again" in only_result(fake).message


def test_a_restart_asked_for_ends_it(fake, sw):
    a = fake.add("a", 8001, busy=True)
    fake.answer = LATER
    begin(sw)
    a.restart_asked = True
    sw.tick()
    assert only_result(fake).kind == CANCELLED and "restart of 'A'" in fake.results[0].message
    assert a.restart_asked and not fake.stops


def test_a_restart_that_waited_at_the_click_is_dropped(fake, sw):
    a = fake.add("a", 8001)
    a.restart_asked = True
    begin(sw)
    assert fake.dropped == ["a"] and fake.stops == ["a"]


def test_a_server_that_crashes_is_held_and_the_switch_goes_on(fake, sw):
    a = fake.add("a", 8001, busy=True, restart_on_crash=True)
    fake.answer = LATER
    begin(sw)
    assert a.held
    del fake.recs["a"]                           # crashed; held, so no crash restart
    sw.tick()
    assert only_result(fake).kind == STARTED and not fake.stops


def test_a_crash_restart_that_waits_is_dropped(fake, sw):
    fake.add("a", 8001, QUEUED)
    begin(sw)
    assert fake.stops == ["a"] and only_result(fake).kind == STARTED


@pytest.mark.parametrize("timeout", [10, 60])
def test_a_server_that_does_not_stop(fake, sw, timeout):
    a = fake.add("a", 8001)
    a.stop_timeout, a.stop_takes = timeout, 10_000
    fake.add("b", 8002)
    begin(sw)
    fake.advance(sw, timeout + STOP_MARGIN - 1)
    assert sw.active
    fake.advance(sw, 2)
    r = only_result(fake)
    assert r.kind == FAILED and "'A' did not stop" in r.message and "Already stopped for it: 'B'" in r.message
    assert fake.stops == ["a", "b"] and not fake.starts      # no force stop, nothing more


def test_a_server_someone_else_is_stopping_has_the_same_limit(fake, sw):
    a = fake.add("a", 8001, busy=True)
    fake.answer = LATER
    begin(sw)
    a.state = STOPPING
    fake.advance(sw, 41)
    assert "did not stop" in only_result(fake).message


@pytest.mark.parametrize("phase", ["look", "question", "queue", "stop", "port"])
def test_cancel_at_any_time_starts_nothing(fake, sw, phase):
    a = fake.add("a", 8001, busy=phase in ("question", "queue"))
    fake.look_later = phase == "look"
    fake.answer = LATER
    fake.port_held = phase == "port"
    if phase == "question":
        fake.answer = NOW
        fake.during_question = lambda: sw.cancel("Stop all was pressed.")
    begin(sw)
    if phase == "port":
        fake.advance(sw, 4)
    if phase != "question":
        sw.cancel("Stop all was pressed.")
    sw.cancel("again")
    for look in fake.pending_looks:
        look()
    a.busy = False
    fake.port_held = False
    fake.advance(sw, 60)
    assert only_result(fake).kind == CANCELLED and "Stop all was pressed." in fake.results[0].message
    assert not fake.starts and len(fake.stops) == (1 if phase in ("stop", "port") else 0)


def test_cancel_from_inside_a_stop(fake, sw):
    fake.add("a", 8001)
    fake.add("b", 8002)
    fake.on_stop = lambda: sw.cancel("x")
    begin(sw)
    fake.advance(sw, 10)
    assert fake.stops == ["a"] and not fake.starts and fake.released == ["b"]


def test_a_deleted_or_started_target_ends_it(fake, clock):
    for end in (lambda f: f.deleted.add("t"), lambda f: f.add("t", 8000, QUEUED)):
        fake = Fake(clock)
        sw = Switcher(fake, clock)
        fake.add("a", 8001)
        begin(sw)
        end(fake)
        fake.advance(sw, 10)
        assert only_result(fake).kind == CANCELLED and not fake.starts


def test_nothing_is_done_while_the_launcher_may_not_act(fake, sw):
    a = fake.add("a", 8001, busy=True)
    fake.answer = LATER
    begin(sw)
    fake.allowed = False
    a.busy = False
    fake.advance(sw, 60)
    assert not fake.stops and not fake.starts
    fake.allowed = True
    fake.advance(sw, 30)
    assert only_result(fake).kind == STARTED


def test_a_port_held_for_a_moment_is_waited_for(fake, sw):
    fake.add("a", 8000)
    fake.port_held = True
    begin(sw)
    fake.advance(sw, 6)
    assert not fake.starts and sw.status().text == "Starting"
    fake.port_held = False
    fake.advance(sw, 1)
    assert only_result(fake).kind == STARTED


def test_a_port_that_stays_busy(fake, sw):
    fake.add("a", 8000)
    fake.port_held = True
    begin(sw)
    fake.advance(sw, 2 + PORT_WAIT + 1)
    assert "Port 8000 is still in use" in only_result(fake).message and not fake.starts


def test_a_refused_start_is_reported_once(fake, sw):
    fake.add("a", 8001)
    fake.problems = ["The folder is missing."]
    begin(sw)
    fake.advance(sw, 20)
    r = only_result(fake)
    assert r.kind == FAILED and "The folder is missing." in r.message and "It stays stopped" in r.message
    assert len(fake.starts) == 1


def test_the_target_is_a_snapshot(fake, sw):
    fake.add("a", 8001)
    target = profile("t", 8000)
    begin(sw, target)
    target.port = 1234
    fake.add("n", 1234, gpus=("g1",))
    fake.advance(sw, 3)
    assert only_result(fake).kind == STARTED


@pytest.mark.parametrize("meanwhile, words", [
    (lambda f, s: f.add("n", 8003), "'N' started meanwhile"),
    (lambda f, s: f.add("t", 8000, STARTING), "'T' was started meanwhile"),
    (lambda f, s: s.cancel("You chose Cancel."), "You chose Cancel.")])
def test_everything_is_checked_again_after_the_reading_before_the_start(fake, sw, meanwhile, words):
    fake.add("a", 8001)
    fake.prepare_later = True
    begin(sw)
    fake.advance(sw, 3)
    assert sw.status().text == "Starting" and not fake.starts and len(fake.pending_prepare) == 1
    meanwhile(fake, sw)
    fake.pending_prepare.pop()()
    sw.tick()
    assert words in only_result(fake).message and not fake.starts


def test_the_port_is_looked_at_again_after_that_reading(fake, sw):
    fake.add("a", 8000)
    fake.prepare_later = True
    begin(sw)
    fake.advance(sw, 3)
    fake.port_held = True
    fake.pending_prepare.pop()()
    assert not fake.starts
    fake.port_held = False
    sw.tick()
    assert only_result(fake).kind == STARTED


def test_a_reading_before_the_start_that_never_answers(fake, sw):
    fake.add("a", 8001)
    fake.prepare_later = True
    begin(sw)
    fake.advance(sw, 25)
    assert only_result(fake).kind == FAILED and not fake.starts
    fake.pending_prepare.pop()()
    assert not fake.starts


# ---------------------------------------------------------------- answers that are out of date
def box_while_the_look_is_answered(fake, sw, then):
    """A look goes out, a question opens, the look answers, ``then()`` happens, the question closes."""
    fake.allowed = False
    fake.pending_looks.pop()()
    then()
    sw.tick()
    fake.allowed = True
    fake.look_later = False
    sw.tick()


def test_a_queue_look_answered_during_a_question_is_not_used_after_it(fake, sw):
    a = fake.add("a", 8001, busy=True)
    fake.answer = LATER
    begin(sw)
    a.busy = False
    fake.look_later = True
    fake.advance(sw, 16)
    assert fake.pending_looks

    def job():
        a.busy = True
        fake.read(sw, "a", True)

    box_while_the_look_is_answered(fake, sw, job)
    assert not fake.stops and sw.status().text == "Waiting for A's queue"


def test_an_idle_look_answered_during_a_question_is_not_used_after_it(fake, sw):
    c = fake.add("c", 8001)
    fake.add("a", 8002, busy=True)
    fake.look_later = True
    begin(sw)
    fake.pending_looks.pop()()                   # the first look, then "Switch now" for a
    assert fake.stops == ["a"] and fake.pending_looks

    def job():
        c.busy = True                            # no regular reading tells of it

    box_while_the_look_is_answered(fake, sw, job)
    assert "c" not in fake.stops and sw.status().text == "Waiting for C's queue"


def test_a_newer_busy_reading_wins_over_the_look_just_before_a_stop(fake, sw):
    fake.add("a", 8001)
    c = fake.add("c", 8002)

    def job():                                   # arrives while the first of the two is told to stop
        fake.on_stop = None
        c.busy = True
        fake.read(sw, "c", True)

    fake.on_stop = job
    begin(sw)
    fake.advance(sw, 10)
    assert fake.stops == ["a"] and sw.status().text == "Waiting for C's queue"


@pytest.mark.parametrize("answer", [NOW, LATER])
def test_switch_now_covers_only_the_run_that_was_asked_about(fake, sw, answer):
    a = fake.add("a", 8001, busy=True)
    fake.answer = answer
    fake.during_question = lambda: setattr(a, "run", a.run + 1)   # crashed, started again, rendering again
    begin(sw)
    fake.advance(sw, 20)
    assert not fake.stops and sw.status().text == "Waiting for A's queue"


def test_the_reading_before_the_start_is_made_again_after_a_question(fake, sw):
    fake.add("a", 8001)
    fake.prepare_later = True
    begin(sw)
    fake.advance(sw, 3)
    fake.allowed = False
    sw.tick()
    fake.allowed = True
    sw.tick()
    old, new = fake.pending_prepare
    old()
    assert not fake.starts
    new()
    assert only_result(fake).kind == STARTED and fake.started_with == "reading 2"


def test_cancel_while_its_own_question_is_open_leaves_every_server_alone(fake, sw):
    a = fake.add("a", 8001, busy=True)
    a.restart_asked = True
    fake.add("c", 8002)
    fake.answer = LATER
    fake.during_question = lambda: sw.cancel("Stop all was pressed.")
    begin(sw)
    assert not fake.stops and not fake.dropped and not any(r.held for r in fake.recs.values())
    assert not any("Stops when its queue is done" in message for _pid, message in fake.logs)


# ---------------------------------------------------------------- random walks
def _walk(seed):
    rnd = random.Random(seed)
    clock = Clock()
    fake = Fake(clock)
    sw = Switcher(fake, clock)
    pool = {"a": 8001, "b": 8002, "c": 8000, "q": 8003, "z": 8004, "n": 8005}
    cards = [(GPU_SELECT, ("g0",)), (GPU_SELECT, ("g1",)), (GPU_AUTO, ()), (GPU_CPU, ())]

    def add():
        pid = rnd.choice(list(pool))
        if pid not in fake.recs:
            mode, gpus = rnd.choice(cards)
            rec = fake.add(pid, pool[pid], rnd.choice([QUEUED, STARTING, RUNNING, RUNNING, CHECKING]),
                           rnd.random() < 0.5, mode=mode, gpus=gpus, restart_on_crash=rnd.random() < 0.5)
            rec.stop_takes = rnd.choice([1, 3, 12, 10_000])
            rec.run = rnd.randrange(10_000)

    for _ in range(rnd.randrange(1, 6)):
        add()
    target = TARGET
    asked = {s.id for s in in_the_way(target, fake.servers())}
    stopped_exit = []
    over = []                                    # cancelled or exited: no start afterwards

    stop = fake.stop

    now_for: set[tuple[str, int]] = set()         # the runs the user chose "Switch now" for
    ask = fake.ask

    def noted_ask(question):
        runs = {(s.id, s.run) for s in question.rendering}
        answer = ask(question)
        if answer == NOW:
            now_for.update(runs)
        return answer

    fake.ask = noted_ask

    def checked_stop(pid):
        assert pid in asked, (seed, "stopped a server nobody was asked about", pid)
        assert not over, (seed, "stop after cancel")
        rec = fake.recs.get(pid)
        if rec is not None and rec.state not in (QUEUED, STOPPING) and fake.rendering(pid):
            assert (pid, rec.run) in now_for, (seed, "stopped a busy server", pid)
        stop(pid)

    start = fake.start

    def checked_start(payload, reading):
        assert reading == f"reading {fake.prepares}", (seed, "an old reading used", reading)
        assert not over, (seed, "start after cancel")
        assert not in_the_way(target, fake.servers()), (seed, "start with a server in the way")
        return start(payload, reading)

    def cancel():
        if sw.active:
            sw.cancel("x")
            over.append(True)

    def box():
        """Someone else's question: the world goes on behind it, the switch is ticked and answers arrive."""
        fake.allowed = False
        for _ in range(rnd.randrange(1, 30)):
            chaos(True)
            fake.allowed = False
            turn()
        fake.allowed = True

    def chaos(inside_question=False):
        kind = rnd.choice(["add", "busy", "busy", "idle", "crash", "run", "restart", "cancel", "port", "block",
                           "box", "read", "nothing", "nothing", "nothing"])
        pid = rnd.choice(list(fake.recs)) if fake.recs else None
        rec = fake.recs.get(pid)
        if kind == "add" and rnd.random() < 0.4:
            add()
        elif kind in ("busy", "idle") and rec:
            rec.busy = kind == "busy"
        elif kind == "crash" and rec and rec.state != QUEUED:
            if rec.restart_on_crash and not rec.held and rec.state != STOPPING:
                rec.state = QUEUED
            else:
                del fake.recs[pid]
        elif kind == "run" and rec and rec.state in (QUEUED, STARTING, CHECKING):
            if rec.state == QUEUED:
                rec.run += 1
                rec.state = STARTING
            else:
                rec.state = RUNNING
        elif kind == "restart" and rec and rnd.random() < 0.2:
            rec.restart_asked = True
        elif kind == "cancel" and rnd.random() < 0.15:
            cancel()
        elif kind == "port":
            fake.port_held = rnd.random() < 0.3
        elif kind == "block":
            fake.allowed = inside_question or rnd.random() < 0.7
        elif kind == "read" and rec and rec.state == RUNNING:
            fake.read(sw, pid, rnd.choice([rec.busy, rec.busy, None]))
        elif kind == "box" and not inside_question and rnd.random() < 0.5:
            box()

    fake.stop, fake.start = checked_stop, checked_start
    fake.answer = rnd.choice([NOW, LATER, LATER, CANCEL])
    fake.look_later = rnd.random() < 0.5
    fake.prepare_later = rnd.random() < 0.5
    fake.during_question = lambda: [chaos(True) for _ in range(rnd.randrange(4))]
    assert sw.begin(target, PAYLOAD) == ""

    def turn():
        if fake.pending_looks and rnd.random() < 0.8:
            fake.pending_looks.pop(0)()
        if fake.pending_prepare and rnd.random() < 0.5:
            fake.pending_prepare.pop(0)()
        fake.advance(sw, 0.5, readings=rnd.random() < 0.7)

    for _ in range(rnd.randrange(150)):
        chaos()
        turn()
    # The world settles: queues run dry, nothing new happens. A switch has to end in a bounded time.
    fake.allowed, fake.port_held = True, False
    for rec in fake.recs.values():
        rec.busy = False
        if rec.state in (CHECKING, STARTING):
            rec.state = RUNNING
    for _ in range(300):                         # 150 s: looks, 15 s of idle, a stop limit, the port
        if not sw.active:
            break
        turn()
        fake.advance(sw, 0.5)
    assert not sw.active, (seed, "did not end", sw.status())
    assert len(fake.results) == 1 and len(fake.starts) <= 1, seed
    assert (fake.results[0].kind == STARTED) == bool(fake.starts), seed
    return fake.results[0].kind


def test_random_walks():
    kinds = [_walk(seed) for seed in range(1500)]
    assert set(kinds) == {STARTED, CANCELLED, FAILED}
    assert kinds.count(STARTED) > 100
