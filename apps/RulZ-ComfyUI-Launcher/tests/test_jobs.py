"""2.4.0: "Queue finished" and "Job failed" (jobs.py, comfyapi.read_jobs and the window). The sample answers
have the shape that ComfyUI's own comfy_execution/jobs.py gives for this history."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from rulz_comfy_launcher import jobs as jobs_mod
from rulz_comfy_launcher import notify
from rulz_comfy_launcher.comfyapi import StatusPoller
from rulz_comfy_launcher.jobs import (CANCELLED, DONE, FAILED, FailureLimiter, Job, JobTracker, QueueSummary,
                                      duration_text, failed_message, job_line, job_lines, parse_history,
                                      parse_jobs)
from rulz_comfy_launcher.model import Settings
from rulz_comfy_launcher.notify import Notifier
from rulz_comfy_launcher.ui import main_window
from test_comfyapi_idle import STATS_OK, pump, pump_for, qapp   # noqa: F401
from test_control import log_text
from test_render_guard import cpu, rig   # noqa: F401

UPSTREAM_JOBS = {'jobs': [{'create_time': 1800000000002,
           'execution_end_time': 1800000165000,
           'execution_start_time': 1800000160000,
           'id': 'c',
           'outputs_count': 1,
           'priority': 1,
           'status': 'cancelled'},
          {'create_time': 1800000000001,
           'execution_end_time': 1800000152000,
           'execution_error': {'current_inputs': {'text': ['secret prompt']},
                               'current_outputs': [],
                               'exception_message': 'Allocation on device \n'
                                                    'This error means you ran out of memory.',
                               'exception_type': 'torch.OutOfMemoryError',
                               'executed': [],
                               'node_id': '3',
                               'node_type': 'KSampler',
                               'prompt_id': 'b',
                               'timestamp': 1800000152000,
                               'traceback': ['secret trace']},
           'execution_start_time': 1800000140000,
           'id': 'b',
           'outputs_count': 1,
           'priority': 1,
           'status': 'failed'},
          {'create_time': 1800000000000,
           'execution_end_time': 1800000130010,
           'execution_start_time': 1800000000010,
           'id': 'a',
           'outputs_count': 1,
           'priority': 1,
           'status': 'completed'}],
 'pagination': {'has_more': False, 'limit': 100, 'offset': 0, 'total': 3}}

UPSTREAM_HISTORY = {'a': {'outputs': {'9': {'images': [{'filename': 'a.png', 'subfolder': '', 'type': 'output'}]}},
       'prompt': [1,
                  'a',
                  {'3': {'class_type': 'KSampler', 'inputs': {}}},
                  {'create_time': 1800000000000},
                  ['9']],
       'status': {'completed': True,
                  'messages': [['execution_start', {'prompt_id': 'a', 'timestamp': 1800000000010}],
                               ['execution_success', {'prompt_id': 'a', 'timestamp': 1800000130010}]],
                  'status_str': 'success'}},
 'b': {'outputs': {'9': {'images': [{'filename': 'a.png', 'subfolder': '', 'type': 'output'}]}},
       'prompt': [1,
                  'b',
                  {'3': {'class_type': 'KSampler', 'inputs': {}}},
                  {'create_time': 1800000000001},
                  ['9']],
       'status': {'completed': False,
                  'messages': [['execution_start', {'prompt_id': 'b', 'timestamp': 1800000140000}],
                               ['execution_error',
                                {'current_inputs': {'text': ['secret prompt']},
                                 'current_outputs': [],
                                 'exception_message': 'Allocation on device \n'
                                                      'This error means you ran out of memory.',
                                 'exception_type': 'torch.OutOfMemoryError',
                                 'executed': [],
                                 'node_id': '3',
                                 'node_type': 'KSampler',
                                 'prompt_id': 'b',
                                 'timestamp': 1800000152000,
                                 'traceback': ['secret trace']}]],
                  'status_str': 'error'}},
 'c': {'outputs': {'9': {'images': [{'filename': 'a.png', 'subfolder': '', 'type': 'output'}]}},
       'prompt': [1,
                  'c',
                  {'3': {'class_type': 'KSampler', 'inputs': {}}},
                  {'create_time': 1800000000002},
                  ['9']],
       'status': {'completed': False,
                  'messages': [['execution_start', {'prompt_id': 'c', 'timestamp': 1800000160000}],
                               ['execution_interrupted',
                                {'executed': [],
                                 'node_id': '3',
                                 'node_type': 'KSampler',
                                 'prompt_id': 'c',
                                 'timestamp': 1800000165000}]],
                  'status_str': 'error'}}}


def done(job_id, ended, **kw):
    return Job(job_id, DONE, ended - 1000, ended - 500, ended, **kw)


def fail(job_id, ended, node="KSampler", reason="out of memory"):
    return Job(job_id, FAILED, ended - 13000, ended - 12000, ended, node, reason)


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


# ================================================================ parsing
@pytest.mark.parametrize("parse, data", [(parse_jobs, UPSTREAM_JOBS), (parse_history, UPSTREAM_HISTORY)])
def test_upstreams_two_shapes_give_the_same_jobs(parse, data):
    got = {j.id: j for j in parse(data)}
    assert [got[i].outcome for i in "abc"] == [DONE, FAILED, CANCELLED]
    assert got["a"].seconds == 130 and got["b"].seconds == 12 and got["c"].seconds == 5
    assert (got["b"].node, got["b"].reason) == ("KSampler", "out of memory")
    assert got["a"].created == 1800000000000
    assert "secret" not in repr(got)          # inputs and traceback never leave the parser


def test_a_failed_job_without_an_error_is_not_a_failure():
    data = {"jobs": [{"id": "x", "status": "failed"}, {"id": "y", "status": "failed", "execution_error": {}}]}
    assert [j.outcome for j in parse_jobs(data)] == [CANCELLED, CANCELLED]
    history = {"x": {"status": {"status_str": "error", "messages": []}},
               "y": {"outputs": {}, "status": None}}
    assert [j.outcome for j in parse_history(history)] == [CANCELLED, DONE]


def test_waiting_and_running_jobs_are_not_finished_ones():
    data = {"jobs": [{"id": "p", "status": "pending"}, {"id": "r", "status": "in_progress"},
                     {"id": "d", "status": "completed"}]}
    assert [j.id for j in parse_jobs(data)] == ["d"]


JUNK = [None, 0, 1.5, "x", b"x", [], [1], {}, {"jobs": None}, {"jobs": 3}, {"error": "no"}, True,
        {"jobs": [None, 1, "a", [], {}, {"id": 1, "status": "completed"}, {"id": "a", "status": []}]},
        {"a": 1}, {"a": {"status": 5}}, {"a": {"status": {"messages": 7}}},
        {"a": {"status": {"messages": [None, [1], ["execution_error", 3], [[], {}]]}}},
        {"a": {"prompt": "x", "status": {"status_str": []}}},
        {"a": {"prompt": [1, 2, 3, "no dict"]}},
        {"jobs": [{"id": "a", "status": "failed", "create_time": float("inf"), "execution_start_time": "1",
                   "execution_end_time": float("nan"),
                   "execution_error": {"node_type": 5, "exception_message": ["x"], "exception_type": None}}]}]


@pytest.mark.parametrize("data", JUNK)
def test_junk_never_raises(data):
    for parse in (parse_jobs, parse_history):
        got = parse(data)
        assert got is None or all(isinstance(j, Job) and j.seconds is None for j in got)
        for job in got or ():
            job_line(job), failed_message(job)


def test_shapes_that_are_not_an_answer():
    for bad in (None, [], "x", {"jobs": "no"}):
        assert parse_jobs(bad) is None
    assert parse_history({"error": "nothing here"}) is None and parse_history([]) is None
    assert parse_history({}) == [] and parse_jobs({"jobs": []}) == []


def test_the_reason_is_one_short_line():
    error = {"node_type": "Load\nImage", "exception_type": "builtins.ValueError",
             "exception_message": "\n  bad\x1b\tvalue " + "x" * 300 + "\nTraceback: secret"}
    job, = parse_jobs({"jobs": [{"id": "a", "status": "failed", "execution_error": error}]})
    assert job.node == "Load" and job.reason.startswith("bad value x") and len(job.reason) == 120
    assert job.reason.endswith("...") and "secret" not in job.reason
    error = {"node_type": "N", "exception_type": "builtins.ValueError", "exception_message": " "}
    job, = parse_jobs({"jobs": [{"id": "a", "status": "failed", "execution_error": error}]})
    assert job.reason == "ValueError"


# ================================================================ texts
def test_texts():
    assert [duration_text(s) for s in (0.2, 12, 60, 130, 3600, 7800)] == \
        ["less than 1 s", "12 s", "1 min", "2 min 10 s", "1 h", "2 h 10 min"]
    assert job_line(Job("a", DONE, started=1000, ended=131000)) == "Job finished in 2 min 10 s."
    assert job_line(fail("a", 100000)) == "Job failed after 12 s: KSampler: out of memory."
    assert job_line(Job("a", CANCELLED, started=1000, ended=6000)) == "Job cancelled after 5 s."
    assert job_line(Job("a", DONE)) == "Job finished." and job_line(Job("a", FAILED)) == "Job failed."
    assert failed_message(fail("a", 100000)) == "Job failed in KSampler: out of memory."
    assert failed_message(fail("a", 100000), 1).endswith(". 1 more job failed.")
    assert failed_message(fail("a", 100000), 3).endswith(". 3 more jobs failed.")
    assert QueueSummary(6, 1, 7800).text() == "Queue finished: 6 jobs, 1 failed, 2 h 10 min"
    assert QueueSummary(1, 0, 90).text() == "Queue finished: 1 job, 1 min 30 s"


def test_a_long_gap_does_not_flood_the_log():
    lines = job_lines([done(str(i), 100000 + i) for i in range(50)])
    assert len(lines) == 21 and lines[0] == "30 more jobs finished before these."
    assert len(job_lines([done("a", 2000)])) == 1 and job_lines([]) == []


@pytest.mark.parametrize("summary, told", [
    (QueueSummary(3, 0, 59), False), (QueueSummary(3, 0, 60), True),
    (QueueSummary(3, 1, 5), True), (QueueSummary(3, 1, 5, failure_told=True), True),
    (QueueSummary(1, 1, 5), True),                          # no "job failed" message was shown for it
    (QueueSummary(1, 1, 5, failure_told=True), False),      # it has had its message
    (QueueSummary(1, 1, 7200, failure_told=True), False),
    (QueueSummary(1, 0, 7200), True), (QueueSummary(0, 0, 7200), False)])
def test_when_a_finished_queue_is_worth_a_message(summary, told):
    assert summary.worth_telling() is told


# ================================================================ the tracker
class Run:
    """A tracker fed like the window feeds it: every round one reading, and the answer when it asks."""

    def __init__(self, history=()):
        self.clock, self.history, self.reads, self.new, self.summaries = Clock(), list(history), 0, [], []
        self.tracker = JobTracker(self.clock)
        self.ok = True

    def round(self, running=0, pending=0, seconds=5.0):
        read = self.tracker.reading(running, pending)
        self._take(self.tracker.finished())
        if read:
            self.tracker.sent()
            self.reads += 1
            self.new += self.tracker.answer(list(self.history) if self.ok else None)
            self._take(self.tracker.finished())
        self.clock.now += seconds

    def _take(self, summary):
        if summary:
            self.summaries.append(summary)

    def idle(self, rounds=4):
        for _ in range(rounds):
            self.round()


def test_old_jobs_are_not_new_and_a_queue_is_counted():
    run = Run([done("old", 1_000_000)])
    run.round()
    assert run.new == []
    for i in range(13):                       # 65 s busy
        if i == 3:
            run.history.append(done("a", 2_010_000))
        if i == 9:
            run.history += [fail("b", 2_040_000), Job("c", CANCELLED, ended=2_040_001)]
        run.round(1, 2 if i < 6 else 1)
    run.history.append(done("d", 2_060_000))
    run.idle(3)                               # 0, 5 and 10 s idle: not yet
    assert run.summaries == []
    run.idle(1)
    assert [j.id for j in run.new] == ["a", "b", "c", "d"]
    assert run.summaries == [QueueSummary(3, 1, 65.0)]
    run.idle(20)
    assert len(run.summaries) == 1


def test_auto_queue_gaps_and_missed_readings_do_not_end_a_queue():
    run = Run()
    run.round()
    run.round(1)
    run.round()          # a short gap
    run.round()
    run.round(1)
    run.round()
    run.tracker.no_answer()
    run.clock.now += 3600                     # not answering for an hour
    run.tracker.no_answer()
    run.round(1)
    assert run.summaries == []
    run.history.append(done("a", 5_000_000))
    run.idle(4)
    summary, = run.summaries
    assert summary.jobs == 1 and summary.seconds == 3600 + 6 * 5


def test_reading_rhythm():
    run = Run()
    run.round()
    assert run.reads == 1                     # as soon as the server answers
    run.idle(9)
    assert run.reads == 4                     # idle: every third round
    run.round(1, 3)
    assert run.reads == 5                     # the count changed
    run.round(1, 3)
    run.round(1, 3)
    assert run.reads == 5
    run.round(1, 3)
    assert run.reads == 6                     # every third round while busy
    run.round()
    assert run.reads == 7


def test_the_first_successful_read_is_the_baseline():
    run = Run([done("old", 1_000_000)])
    run.ok = False
    run.idle(3)
    run.history.append(done("also old", 1_100_000))
    run.ok = True
    run.idle(3)
    assert run.new == []
    run.history.append(done("new", 1_200_000))
    run.idle(3)
    assert [j.id for j in run.new] == ["new"]


def test_the_message_waits_for_a_read_after_the_queue_went_idle():
    run = Run()
    run.round()
    for _ in range(13):
        run.round(1)
    run.ok = False
    run.round()
    run.clock.now += 100
    run.round()
    assert run.summaries == []                # due, but nothing was read since it went idle
    run.history.append(done("a", 9_000_000))
    run.ok = True
    run.round()
    assert run.summaries == [QueueSummary(1, 0, 65.0)]


def test_reads_that_keep_failing_do_not_hold_the_message_for_ever():
    run = Run()
    run.round()
    run.history.append(done("a", 9_000_000))
    for _ in range(13):
        run.round(1)
    run.ok = False
    run.idle(2)
    assert run.summaries == []
    run.idle(2)
    assert run.summaries == [QueueSummary(1, 0, 65.0)]


def test_a_read_sent_while_busy_is_not_the_read_after_idle():
    clock = Clock()
    tracker = JobTracker(clock)
    tracker.reading(1, 0)
    tracker.sent()
    tracker.reading(0, 0)                     # that read is still out
    clock.now += 60
    tracker.answer([])
    tracker.reading(0, 0)
    assert tracker.finished() is None


def test_only_cancelled_jobs_make_no_message():
    run = Run()
    run.round()
    for _ in range(20):
        run.round(1)
    run.history.append(Job("c", CANCELLED, ended=9_000_000))
    run.idle(6)
    assert run.new and run.summaries == [QueueSummary(0, 0, 100.0)]
    assert not run.summaries[0].worth_telling()


def test_a_short_job_while_idle_is_found_but_is_no_queue():
    run = Run()
    run.round()
    run.history.append(fail("a", 9_000_000))
    run.idle(6)
    assert [j.id for j in run.new] == ["a"] and run.summaries == []


def test_old_entries_that_move_into_the_list_are_not_new():
    run = Run([done("b", 10_000_000)])
    run.round()
    run.history = [done("a", 1_000_000), done("b", 10_000_000)]     # a newer entry was deleted
    run.idle(3)
    assert run.new == []
    run.history.append(done("c", 10_000_001))
    run.history.append(Job("no time", DONE))                        # an old ComfyUI
    run.idle(3)
    assert sorted(j.id for j in run.new) == ["c", "no time"]


def test_the_ids_remembered_are_limited(monkeypatch):
    monkeypatch.setattr(jobs_mod, "MAX_SEEN", 5)
    tracker = JobTracker()
    for i in range(40):
        tracker.answer([done(str(i), 1000 + i), done(str(i + 1), 1001 + i)])
    assert len(tracker._seen) == 5


def test_one_failure_message_a_minute():
    clock = Clock()
    limit = FailureLimiter(clock)
    assert limit.take("a", 1) == 0
    assert limit.take("b", 3) == 2            # each server has its own minute
    clock.now += 59
    assert limit.take("a", 2) is None
    clock.now += 1
    assert limit.take("a", 1) == 2
    clock.now += 1
    assert limit.take("a", 4) is None
    limit.forget("a")
    clock.now += 60
    assert limit.take("a", 1) == 0


# ================================================================ reading over HTTP
class JobsServer:
    """Answers by path without the query; ``codes`` gives a status, ``delay`` holds the jobs back."""

    def __init__(self):
        self.hits, self.codes, self.delay = [], {}, 0.0
        self.answers = {"/prompt": {"exec_info": {"queue_remaining": 0}}, "/system_stats": STATS_OK,
                        "/api/jobs": UPSTREAM_JOBS, "/history": UPSTREAM_HISTORY}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                outer.hits.append(self.path)
                path = self.path.split("?")[0]
                if path in ("/api/jobs", "/history"):
                    time.sleep(outer.delay)
                code = outer.codes.get(path, 200 if path in outer.answers else 404)
                if path == "/api/jobs" and "status=" not in self.path:
                    code = outer.codes.get("/api/jobs unfiltered", code)
                body = json.dumps(outer.answers.get(path, {})).encode() if code == 200 else b""
                try:
                    self.send_response(code)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def asked(self):
        return [h for h in self.hits if h.startswith(("/api/jobs", "/history"))]


@pytest.fixture
def server(qapp):   # noqa: F811
    s = JobsServer()
    yield s
    s.httpd.shutdown()
    s.httpd.server_close()


def watched(server, **kwargs):
    poller = StatusPoller(interval_ms=60_000, **kwargs)
    answers, statuses, failed = [], [], []
    poller.jobs.connect(lambda _pid, jobs: answers.append(jobs))
    poller.status.connect(lambda _pid, st: statuses.append(st))
    poller.round_failed.connect(failed.append)
    poller.watch("a", server.url + "/")
    assert pump(lambda: statuses)
    return poller, answers, failed


def read(poller, answers):
    count = len(answers)
    assert poller.read_jobs("a") is True
    assert pump(lambda: len(answers) > count)
    return answers[-1]


def test_the_jobs_are_asked_for_newest_first(server):
    poller, answers, _ = watched(server)
    assert len(read(poller, answers)) == 3
    assert server.asked() == ["/api/jobs?status=completed,failed,cancelled&sort_by=created_at&sort_order=desc"
                              "&limit=100"]
    poller.unwatched_all()


def test_a_version_without_the_cancelled_status(server):
    server.codes = {"/api/jobs": 400, "/api/jobs unfiltered": 200}
    poller, answers, _ = watched(server)
    assert len(read(poller, answers)) == 3 and len(read(poller, answers)) == 3
    assert ["status=" in h for h in server.asked()] == [True, False, False]     # remembered
    poller.unwatched_all()


@pytest.mark.parametrize("code", [404, 405])
def test_a_version_without_api_jobs(server, code):
    server.codes = {"/api/jobs": code}
    poller, answers, _ = watched(server)
    assert len(read(poller, answers)) == 3 and len(read(poller, answers)) == 3
    assert [h.split("?")[0] for h in server.asked()] == ["/api/jobs", "/history", "/history"]
    assert server.asked()[-1] == "/history?max_items=10"
    poller.unwatched_all()


def test_a_failed_read_is_not_a_missed_round(server):
    server.codes = {"/api/jobs": 500}
    poller, answers, failed = watched(server)
    for _ in range(4):
        assert read(poller, answers) is None
    assert failed == [] and poller._watches["a"].fails == 0 and len(server.asked()) == 4
    poller.unwatched_all()


def test_a_slow_read_holds_nothing_up_and_one_is_out_at_a_time(server):
    server.delay = 1.0
    poller, answers, failed = watched(server, jobs_timeout_ms=300)
    assert poller.read_jobs("a") is True and poller.read_jobs("a") is False
    poller.poll_now()                          # the rounds go on
    assert pump(lambda: server.hits.count("/prompt") == 2, 0.25) and answers == []
    assert pump(lambda: answers, 2) and answers == [None] and failed == []
    assert poller.read_jobs("other") is False
    poller.unwatched_all()


@pytest.mark.parametrize("again", [False, True])
def test_a_late_answer_after_unwatch_is_dropped(server, again):
    server.delay = 0.3
    poller, answers, _ = watched(server)
    assert poller.read_jobs("a")
    assert pump(lambda: server.asked())
    poller.unwatch("a")
    if again:
        poller.watch("a", server.url)
    pump_for(0.6)
    assert answers == []
    poller.unwatched_all()


# ================================================================ in the window
class Tray:
    def __init__(self, events):
        self.events = events

    def showMessage(self, title, text, *args):   # noqa: N802
        self.events.append((title, text))

    def hide(self):
        pass


class Window:
    def __init__(self, rig_, profile, **settings):
        self.r, self.a = rig_([profile]), profile
        w = self.r.w
        for key, value in settings.items():
            setattr(w.store.settings, key, value)
        self.events: list = []
        w.notifier = Notifier(Tray(self.events), lambda: w.store.settings)
        self.asked: list = []
        w.status_poller.read_jobs = lambda pid: self.asked.append(pid) or True
        w._job_failures._clock = self.r.clock
        self.inst = self.r.start(profile)
        w._jobs[profile.id]._clock = self.r.clock
        self.history: list = []
        self.answering = True
        self.round(False)

    def round(self, busy, seconds=5):
        before = len(self.asked)
        self.r.read(self.a, busy)
        if len(self.asked) > before and self.answering:
            self.r.w._on_jobs(self.a.id, list(self.history))
        self.r.clock.now += seconds

    def busy(self, rounds):
        for _ in range(rounds):
            self.round(True)

    def idle(self, rounds=4):
        for _ in range(rounds):
            self.round(False)

    def log(self):
        return log_text(self.r.w, self.a)


def test_window_queue_finished_and_log_lines(rig):   # noqa: F811
    t = Window(rig, cpu("A", 8188))
    t.busy(13)
    t.history = [done("a", 2_000_000), done("b", 2_000_001)]
    t.idle()
    assert t.events == [("A", "Queue finished: 2 jobs, 1 min 5 s")]
    assert t.log().count("Job finished in ") == 2


def test_window_a_short_queue_is_silent_but_logged(rig):   # noqa: F811
    t = Window(rig, cpu("A", 8188))
    t.busy(2)
    t.history = [done("a", 2_000_000)]
    t.idle()
    assert t.events == [] and "Job finished" in t.log()


def test_window_job_failed_at_once_and_no_second_message_for_one_job(rig):   # noqa: F811
    t = Window(rig, cpu("A", 8188))
    t.busy(2)
    t.history = [fail("a", 2_000_000)]
    t.round(False)
    assert t.events == [("A", "Job failed in KSampler: out of memory.")]
    t.idle()
    assert len(t.events) == 1
    assert "Job failed after 12 s: KSampler: out of memory." in t.log()


def test_window_failures_are_held_back_and_counted_in_the_queue_message(rig, monkeypatch):   # noqa: F811
    t = Window(rig, cpu("A", 8188))
    monkeypatch.setattr(notify, "_clock", t.r.clock)   # so the same text may be shown again later
    t.busy(1)
    t.history = [fail("a", 2_000_000)]
    t.busy(3)
    t.history += [fail("b", 2_000_001)]
    t.busy(3)
    assert len(t.events) == 1                 # the second one within a minute
    t.idle()
    assert t.events[1:] == [("A", "Queue finished: 2 jobs, 2 failed, 35 s")]
    t.r.clock.now += 60
    t.history += [fail("c", 2_000_002)]
    t.idle(3)
    assert t.events[-1] == ("A", "Job failed in KSampler: out of memory.")   # nothing is owed any more


@pytest.mark.parametrize("settings, texts", [
    ({"notify_job_failed": False}, ["Queue finished: 1 job, 1 failed, 12 s"]),
    ({"notify_queue_done": False}, ["Job failed in KSampler: out of memory."]),
    ({"notify_job_failed": False, "notify_queue_done": False}, [])])
def test_window_preferences_switch_the_messages_off(rig, settings, texts):   # noqa: F811
    t = Window(rig, cpu("A", 8188), **settings)
    t.busy(2)
    t.history = [fail("a", 2_000_000)]
    t.idle()
    assert [text for _title, text in t.events] == texts


@pytest.mark.parametrize("how", ["crash", "stop", "restart"])
def test_window_a_server_that_ends_drops_its_queue(rig, how):   # noqa: F811
    t = Window(rig, cpu("A", 8188))
    t.busy(13)
    t.history = [done("a", 2_000_000)]
    t.idle(2)
    if how == "crash":
        t.inst.end(1)
    else:
        (t.r.manager.stop if how == "stop" else lambda i: t.r.manager.restart(t.a, t.r.w.catalog_for(t.a)))(
            t.a.id)
        t.inst.end(0)
    assert t.a.id not in t.r.w._jobs or t.r.w._jobs[t.a.id]._queue is None
    t.r.clock.now += 100
    t.r.w._on_jobs(t.a.id, list(t.history))   # a late answer
    assert not [e for e in t.events if "Queue finished" in e[1]]


@pytest.mark.parametrize("answering", [True, False])
def test_window_stop_when_done_does_not_swallow_the_message(rig, answering):   # noqa: F811
    """With ``answering`` off, no read after the queue went idle has come back when the server is stopped."""
    t = Window(rig, cpu("A", 8188))
    t.busy(13)
    t.history = [done("a", 2_000_000)]
    t.busy(3)
    t.r.guard.stop_when_done(t.a.id)
    real_stop = t.r.manager.stop
    t.r.manager.stop = lambda pid: (t.events.append("stop"), real_stop(pid))
    t.answering = answering
    t.idle(4)
    t.r.looks[-1].answer((0, 0))
    assert t.events == [("A", "Queue finished: 1 job, 1 min 20 s"), "stop"]
    t.inst.end(0)
    assert len(t.events) == 2


def test_window_idle_stop_comes_after_the_message(rig):   # noqa: F811
    t = Window(rig, cpu("A", 8188, idle_stop_minutes=1))
    t.r.w.idle._clock = t.r.clock
    t.busy(13)
    t.history = [done("a", 2_000_000)]
    t.busy(3)
    t.answering = False                       # the read after idle never comes back
    real_stop = t.r.manager.stop
    t.r.manager.stop = lambda pid: (t.events.append("stop"), real_stop(pid))
    t.idle(20)
    assert t.events[0] == ("A", "Queue finished: 1 job, 1 min 20 s") and "stop" in t.events


def test_window_not_answering_does_not_end_a_queue(rig):   # noqa: F811
    t = Window(rig, cpu("A", 8188))
    t.busy(13)
    t.history = [done("a", 2_000_000)]
    t.round(False)
    t.r.silence(t.a)
    t.r.clock.now += 600
    t.round(False)
    assert not [e for e in t.events if "Queue finished" in e[1]]


def test_the_two_preferences_are_saved_and_default_to_on(rig, monkeypatch):   # noqa: F811
    monkeypatch.setattr(main_window.QSystemTrayIcon, "isSystemTrayAvailable", lambda: True)
    old = Settings.from_dict({})
    assert old.notify_queue_done is True and old.notify_job_failed is True
    off = Settings.from_dict(Settings(notify_queue_done=False, notify_job_failed=False).to_dict())
    assert off.notify_queue_done is False and off.notify_job_failed is False
    r = rig([cpu("A", 8188)])
    dialog = main_window.PreferencesDialog(r.w.store.settings, r.w)
    assert dialog.notify_queue_done.isChecked() and dialog.notify_job_failed.isChecked()
    assert "less than a minute" in dialog.notify_queue_done.toolTip()
    dialog.notify_queue_done.setChecked(False)
    r.w._apply_preferences(dialog)
    assert r.w.store.settings.notify_queue_done is False and r.w.store.settings.notify_job_failed is True
    dialog.deleteLater()


def test_preferences_scroll_only_when_the_screen_is_too_low(rig, qapp, monkeypatch):   # noqa: F811
    r = rig([cpu("A", 8188)])
    dialog = main_window.PreferencesDialog(r.w.store.settings, r.w, startup_state="off")
    body = dialog._body.sizeHint().height()

    class Screen:
        def __init__(self, height):
            self.height_ = height

        def availableGeometry(self):   # noqa: N802
            from PySide6.QtCore import QRect
            return QRect(0, 0, 1920, self.height_)

    monkeypatch.setattr(dialog, "screen", lambda: Screen(700))
    dialog._fit_to_screen()
    assert dialog.height() <= 700 - 48         # room for the window's own frame
    monkeypatch.setattr(dialog, "screen", lambda: Screen(3000))
    dialog.show()
    assert dialog.height() > body
    pump_for(0.1)
    assert not dialog._scroll.verticalScrollBar().isVisible()
    dialog.resize(dialog.width(), 500)
    pump_for(0.1)
    assert dialog._scroll.verticalScrollBar().isVisible()
    dialog.close()
    dialog.deleteLater()


# ================================================================ review fixes
class ServerRun(Run):
    """A Run whose answers carry the server's time, a clock of its own."""

    def __init__(self, history=(), server_time=True):
        super().__init__(history)
        self.server_time = server_time

    def ms(self):
        return int(self.clock.now * 1000) + 7_000_000_000

    def round(self, running=0, pending=0, seconds=5.0):
        read = self.tracker.reading(running, pending)
        self._take(self.tracker.finished())
        if read:
            self.tracker.sent()
            self.reads += 1
            now = self.ms() if self.server_time else None
            self.new += self.tracker.answer(list(self.history) if self.ok else None, now)
            self._take(self.tracker.finished())
        self.clock.now += seconds

    def ends(self, job_id, outcome=DONE, ago=0.0, took=2.0):
        """A job that ended ``ago`` seconds ago on the server."""
        ended = self.ms() - int(ago * 1000)
        self.history.append(Job(job_id, outcome, started=ended - int(took * 1000), ended=ended))


@pytest.mark.parametrize("server_time, counted", [(True, (1, 0)), (False, (2, 1))])
def test_a_job_that_ran_before_the_queue_is_logged_but_not_counted(server_time, counted):
    run = ServerRun(server_time=server_time)
    run.round()                               # baseline
    run.round()
    run.ends("earlier", FAILED, ago=3)        # ran between two readings, not read yet
    run.round()                               # idle: no read in this round
    assert run.new == []
    run.round(1)                              # the next queue: the count changes, both are read later
    run.ends("mine")
    run.round(1)
    run.idle(5)
    assert [j.id for j in run.new] == ["earlier", "mine"]      # logged and reported all the same
    summary, = run.summaries
    assert (summary.jobs, summary.failed) == counted           # without the server's time it counts


def test_a_job_that_ended_before_the_first_busy_reading_still_counts():
    run = ServerRun()
    run.round()
    run.ends("quick", ago=-1)                 # ends after the last idle reading (5 s before the next one)
    run.round(1)
    run.ends("second")
    run.idle(5)
    assert run.summaries[0].jobs == 2


def test_a_server_time_that_makes_no_sense_is_not_used():
    clock = Clock()
    tracker = JobTracker(clock)
    tracker.reading(0, 0)
    tracker.sent()
    tracker.answer([], 5_000_000)
    tracker.reading(1, 0)
    tracker.sent()
    tracker.answer([done("a", 900_000_000)], 1000)     # "now" is long before the job ended
    assert tracker._queue.jobs == 1
    assert jobs_mod.server_time(b"Thu, 24 Dec 2026 10:00:00 GMT") == 1798106400000
    for bad in (b"", b"soon", b"\xff", b"Thu, 99 Zzz 2026", b"Mon, 01 Jan 1601 00:00:00 GMT"):
        assert jobs_mod.server_time(bad) is None


def test_the_reply_carries_the_servers_time(server):
    poller, _answers, _ = watched(server)
    times = []
    poller.jobs.connect(lambda _pid, _jobs, ms: times.append(ms))
    assert poller.read_jobs("a") and pump(lambda: times)
    assert abs(times[0] - time.time() * 1000) < 60_000
    poller.unwatched_all()


def test_a_message_for_an_uncounted_job_does_not_silence_the_queue(rig):   # noqa: F811
    t = Window(rig, cpu("A", 8188))
    server_ms = lambda: int(t.r.clock.now * 1000)
    t.round(False)
    old = Job("old", FAILED, started=server_ms() - 2000, ended=server_ms() - 500, node="N", reason="x")
    t.round(False)
    t.round(False)
    t.answering = False
    t.r.clock.now += 1
    t.round(True)
    t.history = [old]
    t.r.w._on_jobs(t.a.id, list(t.history), server_ms())
    assert t.events == [("A", "Job failed in N: x.")]
    assert t.r.w._jobs[t.a.id]._queue.told is False and t.r.w._jobs[t.a.id]._queue.jobs == 0


def test_held_failures_expire_and_are_dropped_with_the_run():
    clock = Clock()
    limit = FailureLimiter(clock)
    limit.take("a", 1)
    assert limit.take("a", 2) is None and limit.due("a") == 0
    clock.now += 60
    assert limit.due("a") == 2 and limit.due("a") == 0
    clock.now += 1
    assert limit.take("a", 1) is None                  # the minute starts again with that message
    clock.now += 3600
    assert limit.due("a") == 0 and limit.take("a", 1) == 0     # yesterday's are not told
    limit.take("a", 5)
    limit.forget("a")                                  # the run ended
    assert limit.take("a", 1) is None                  # but a restart does not allow a message sooner
    clock.now += 60
    assert limit.due("a") == 1


def test_window_held_failures_are_told_after_the_minute(rig, monkeypatch):   # noqa: F811
    t = Window(rig, cpu("A", 8188), notify_queue_done=False)
    monkeypatch.setattr(notify, "_clock", t.r.clock)
    t.busy(1)
    t.history = [fail("a", 2_000_000)]
    t.busy(3)
    t.history += [fail("b", 2_000_001), fail("c", 2_000_002)]
    t.busy(15)
    assert [text for _n, text in t.events] == ["Job failed in KSampler: out of memory.", "2 more jobs failed."]


def test_window_held_failures_do_not_survive_the_run(rig):   # noqa: F811
    t = Window(rig, cpu("A", 8188))
    t.busy(1)
    t.history = [fail("a", 2_000_000)]
    t.busy(3)
    t.history += [fail("b", 2_000_001)]        # within the minute: held back
    t.busy(3)
    assert len(t.events) == 1
    t.inst.end(1)
    t.r.clock.now += 120
    assert t.r.w._job_failures.due(t.a.id) == 0


def test_a_server_found_again_takes_the_time_from_its_jobs():
    run = ServerRun()
    run.round(1)                              # rendering for two hours already
    run.round(1)
    run.ends("long", took=7200)
    run.idle(5)
    summary, = run.summaries
    assert summary.seconds == 7200 and summary.worth_telling()


def test_job_times_from_a_wrong_clock_are_ignored():
    run = ServerRun()
    run.round(1)
    run.ends("odd", took=30 * 24 * 3600)
    run.idle(5)
    assert run.summaries[0].seconds < 60


def restart_run():
    run = ServerRun()
    run.round()
    run.ends("old", ago=600)
    run.idle(3)
    run.round(1, 5)
    run.ends("a")
    for _ in range(3):
        run.round(1, 4)
    return run


def test_a_restart_inside_the_process_drops_the_queue():
    run = restart_run()
    run.tracker.no_answer()
    run.tracker.no_answer()
    run.history = []                          # the new run has no history, and the queue is empty
    run.idle(6)
    assert run.summaries == []
    run.round(1)
    run.ends("new", FAILED)
    run.idle(5)
    assert [j.id for j in run.new][-1] == "new"
    assert run.summaries[-1].jobs == 1 and run.summaries[-1].failed == 1


def test_jobs_of_the_new_run_count_when_it_is_busy_at_once():
    run = restart_run()
    run.tracker.no_answer()
    run.history = []
    run.ends("new")
    for _ in range(14):
        run.round(1)
    run.idle(5)
    assert run.summaries[0].jobs == 1


@pytest.mark.parametrize("missed", [False, True])
def test_a_cleared_history_or_a_missed_reading_alone_is_no_restart(missed):
    run = restart_run()
    if missed:
        run.tracker.no_answer()               # loading a model: the history stays
    else:
        run.history = []                      # the user cleared it
    run.round(1, 4)
    run.round(1, 4)
    run.round(1, 4)
    run.idle(5)
    assert [s.jobs for s in run.summaries] == [1]


def test_window_a_second_ready_line_is_a_restart(rig):   # noqa: F811
    t = Window(rig, cpu("A", 8188))
    w, pid = t.r.w, t.a.id
    w._on_output(pid, "To see the GUI go to: http://127.0.0.1:8188\n")   # the start's own
    t.busy(13)
    t.history = [done("a", 2_000_000)]
    t.busy(3)
    assert w._jobs[pid]._queue is not None
    w._on_output(pid, "Restarting...\nTo see the G")          # split across two pieces of output
    w._on_output(pid, "UI go to: http://127.0.0.1:8188\n")
    assert w._jobs[pid]._queue is None
    t.idle(6)
    assert not [e for e in t.events if "Queue finished" in e[1]]
    t.inst.end(0)
    assert pid not in w._ready_lines


def test_the_wheel_scrolls_preferences_and_changes_nothing(rig, qapp):   # noqa: F811
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QAbstractSpinBox, QComboBox

    r = rig([cpu("A", 8188)])
    dialog = main_window.PreferencesDialog(r.w.store.settings, r.w, control_service=r.w.control_http,
                                           token_file=r.w._control_token_path())
    dialog.control_enabled.setChecked(True)    # the port field is greyed out otherwise
    dialog.show()
    dialog.resize(dialog.width(), 300)
    pump_for(0.1)
    fields = dialog.findChildren(QComboBox) + dialog.findChildren(QAbstractSpinBox)
    assert len(fields) == 9   # with the free-space limit of the drive check
    bar = dialog._scroll.verticalScrollBar()

    def value(f):
        return f.currentIndex() if isinstance(f, QComboBox) else f.value()

    for field in fields:
        for delta in (120, -120):
            dialog._scroll.ensureWidgetVisible(field)
            field.setFocus()
            at, before = bar.value(), value(field)
            centre = field.mapTo(dialog, QPoint(field.width() // 2, field.height() // 2))
            # Through the window system, as the mouse does it: a sent event is not passed on to the parents.
            QTest.wheelEvent(dialog.windowHandle(), QPointF(centre), QPoint(0, delta))
            qapp.processEvents()
            assert value(field) == before, field
            if (delta > 0 and at > 0) or (delta < 0 and at < bar.maximum()):
                assert bar.value() != at, field
    for spin in dialog.findChildren(QAbstractSpinBox):
        assert spin.buttonSymbols() == QAbstractSpinBox.ButtonSymbols.UpDownArrows
    assert dialog._scroll.focusPolicy() == Qt.FocusPolicy.NoFocus
    dialog.close()
    dialog.deleteLater()
