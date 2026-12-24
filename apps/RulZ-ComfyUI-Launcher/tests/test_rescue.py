"""2.9.0: the queue rescue (rescue.py) against a fake ComfyUI that keeps its queue the way the real one does.

``FakeComfy`` follows server.py and execution.py of ComfyUI: a heap of (number, id, ...), a job that is taken from it
is running until it is in the history, a delete of a job that is not waiting does nothing, a job that is sent
twice is there twice, and a restarted server knows nothing. The flows are driven step by step, so the worker, a
lost answer or a crash of the launcher can come between any two requests."""
from __future__ import annotations

import copy
import heapq
import json
import os
import random
import stat
import sys
import uuid

import pytest

from rulz_comfy_launcher import rescue
from rulz_comfy_launcher.rescue import (GONE, LOST, OFF, REFUSED, RUNNING, SKIP_RENDER, SKIP_SIGNIN, SKIP_UNKNOWN,
                                        TOO_BIG, UNSENT, UNSURE, Answer, Book, Event, Look, LookFirst, Pause, PutBack,
                                        Refused, RescueStore, Send, TakeOff)

SECRET = "a very private prompt"


@pytest.fixture(autouse=True)
def flushed(monkeypatch):
    """Counts the flushes instead of making them: thousands of real ones take minutes on some disks."""
    calls = []
    monkeypatch.setattr(rescue.os, "fsync", calls.append)
    return calls


# --------------------------------------------------------------------------
# the fake server
# --------------------------------------------------------------------------
class FakeComfy:
    def __init__(self, own_ids=False, items=5, api_only=False):
        self.queue: list = []
        self.running: list = []
        self.history: dict = {}
        self.number = 0
        self.own_ids = own_ids             # an older version: ignores the id a client gives
        self.items = items
        self.api_only = api_only
        self.classes = {"Sampler": {"input": {"required": {}, "hidden": {"p": "PROMPT"}}},
                        "Paid": {"input": {"hidden": {"auth": ["AUTH_TOKEN_COMFY_ORG"]}}, "api_node": True}}
        self.finished: list[str] = []      # names of the jobs, in the order in which they finished
        self.started: list[str] = []
        self.late: list = []               # requests that arrive later
        self.said = ""

    # -- the worker ------------------------------------------------------------
    def start(self):
        if not self.running and self.queue:
            self.running.append(heapq.heappop(self.queue))
            self.started.append(name_of(self.running[0]))

    def finish(self):
        if self.running:
            item = self.running.pop()
            self.history[item[1]] = {"prompt": list(item), "outputs": {}, "status": {"status_str": "success"}}
            self.finished.append(name_of(item))
            self.said += "Prompt executed in 1.00 seconds\n"

    def work(self, count=1):
        for _ in range(count):
            self.start()
            self.finish()

    def drain(self):
        self.finish()
        while self.queue:
            self.work()

    # -- requests ---------------------------------------------------------------
    def handle(self, method, path, body=None):
        if path.startswith("/api/"):
            path = path[4:]
        elif self.api_only:
            return 404, None
        if method == "GET" and path == "/queue":
            pad = [{}] if self.items == 6 else []
            return 200, {"queue_running": [list(i) + pad for i in self.running],
                         "queue_pending": [list(i) + pad for i in self.queue]}
        if method == "GET" and path.startswith("/object_info/"):
            node = rescue_unquote(path[13:])
            return 200, {node: self.classes[node]} if node in self.classes else {}
        if method == "GET" and path.startswith("/history?max_items="):
            keep = list(self.history)[-int(path.split("=")[1]):]
            return 200, {k: self.history[k] for k in keep}
        if method == "GET" and path.startswith("/history/"):
            key = rescue_unquote(path[9:])
            return 200, {key: self.history[key]} if key in self.history else {}
        if method == "POST" and path == "/queue":
            assert set(body) == {"delete"}
            for job_id in body["delete"]:
                for n, item in enumerate(self.queue):
                    if item[1] == job_id:
                        self.queue.pop(n)
                        heapq.heapify(self.queue)
                        break
            return 200, None
        if method == "POST" and path == "/prompt":
            return self.post_prompt(body)
        raise AssertionError((method, path))

    def post_prompt(self, body):
        self.said += "got prompt\n"
        body = json.loads(json.dumps(body))
        if "number" in body:
            number = float(body["number"])
        else:
            number = -self.number if body.get("front") else self.number
            self.number += 1
        job_id = str(uuid.uuid4())
        if body.get("prompt_id") is not None and not self.own_ids:
            job_id = body["prompt_id"]
            assert str(uuid.UUID(job_id)) == job_id
        for key, node in body["prompt"].items():
            if node["class_type"] not in self.classes:
                return 400, {"error": {"type": "missing_node_type", "message": f"Node '{SECRET}' not found.",
                                       "extra_info": {"node_id": key, "class_type": node["class_type"],
                                                      "node_title": SECRET}}, "node_errors": {}}
        extra = body.get("extra_data", {})
        if "client_id" in body:
            extra["client_id"] = body["client_id"]
        extra.pop("workflow_metadata", None)
        if isinstance(body.get("workflow_metadata"), dict):
            extra["workflow_metadata"] = body["workflow_metadata"]
        for key in rescue.SIGNIN_KEYS:
            extra.pop(key, None)
        extra["create_time"] = 1
        outputs = body.get("partial_execution_targets") or [k for k in body["prompt"]]
        heapq.heappush(self.queue, (number, job_id, body["prompt"], extra, outputs))
        return 200, {"prompt_id": job_id, "number": number, "node_errors": {}}

    # -- the user -----------------------------------------------------------------
    def add(self, name, node="Sampler", front=False, job_id=None, extra=None, outputs=None, prefix=None):
        """One job from the browser."""
        prompt = {"9": {"class_type": node, "inputs": {"name": name, "text": SECRET}},
                  "10": {"class_type": "Sampler", "inputs": {}}}
        if prefix:
            prompt["9"]["inputs"]["filename_prefix"] = prefix
        if extra is None:
            extra = {"extra_pnginfo": {"workflow": {"id": "w", "nodes": [SECRET]}}, "preview_method": "auto"}
        body = {"prompt": prompt, "client_id": "browser", "extra_data": extra, "front": front,
                "prompt_id": job_id or str(uuid.uuid4()), "partial_execution_targets": outputs or ["9"]}
        own, self.own_ids = self.own_ids, False
        if job_id:
            self.queue_raw(job_id, body)
        else:
            assert self.post_prompt(body)[0] == 200
        self.own_ids = own
        return body["prompt_id"]

    def queue_raw(self, job_id, body):
        number = -self.number if body["front"] else self.number
        self.number += 1
        heapq.heappush(self.queue, (number, job_id, body["prompt"], {**body["extra_data"], "client_id": "browser"},
                                    body["partial_execution_targets"]))

    def names(self):
        """The waiting jobs in the order in which they would run."""
        heap, out = list(self.queue), []
        heapq.heapify(heap)
        while heap:
            out.append(name_of(heapq.heappop(heap)))
        return out


def rescue_unquote(text):
    from urllib.parse import unquote
    return unquote(text)


def name_of(item):
    return item[2]["9"]["inputs"]["name"]


# --------------------------------------------------------------------------
# driving a flow
# --------------------------------------------------------------------------
class Crash(Exception):
    """The launcher is gone."""


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class Driver:
    """Runs flows against a server. ``before(n, request)`` runs before each request and may return a fault:

    "dropped": it never arrives; "after": it is carried out and the answer is lost; "late" or ("late", n): the answer
    is lost and it is carried out n requests later; "error after": carried out, but the answer is HTTP 500; "unsent";
    an Answer: given instead of the server's."""

    def __init__(self, server=None, before=None):
        self.server = server
        self.before = before or (lambda n, request: None)
        self.clock = Clock()
        self.events: list[Event] = []
        self.requests: list = []

    def run(self, flow):
        steps, value = flow.run(), None
        try:
            while True:
                step = steps.send(value)
                value = None
                if isinstance(step, Event):
                    self.events.append(step)
                elif isinstance(step, Pause):
                    self.clock.now += step.seconds
                else:
                    value = self.answer(step)
        except StopIteration as stop:
            return stop.value

    def answer(self, request):
        assert 0 < request.seconds <= rescue.SEND_SECONDS
        n = len(self.requests)
        self.requests.append(request)
        fault = self.before(n, request)
        server = self.server
        if server is not None:
            for due in [x for x in server.late if x[0] <= n]:
                server.late.remove(due)
                server.handle(*due[1])
        if isinstance(fault, Answer):
            return fault
        if server is None or fault == "unsent":
            return Answer(error=UNSENT)
        call = (request.method, request.path, copy.deepcopy(request.body))
        delay = 3
        if isinstance(fault, tuple):
            fault, delay = fault
        if fault == "error after":
            server.handle(*call)
            return Answer(500)
        if fault in ("dropped", "late", "after"):
            self.clock.now += request.seconds
            if fault == "late":
                server.late.append((n + delay, call))
            elif fault == "after":
                server.handle(*call)
            return Answer(error=LOST)
        status, data = server.handle(*call)
        return Answer(status, json.loads(json.dumps(data)))


@pytest.fixture
def store(tmp_path):
    return RescueStore(tmp_path / "config.json")


def look(server):
    found = Driver(server).run(LookFirst())
    assert isinstance(found, Look)
    return found


def take(store, driver, with_running=False, asked=None, book=None):
    asked = asked or look(driver.server)
    book = book or store.new("p1", "My server", "run1")
    outcome = driver.run(TakeOff(store, book, asked, with_running, clock=driver.clock))
    return book, outcome


def send(book, driver, run="run2", **options):
    options.setdefault("clock", driver.clock)
    return driver.run(Send(book, run, **options))


def auto(book, driver, run="run2"):
    return send(book, driver, run, auto=True, token=book.token, profile_id="p1")


def reload(store):
    again = RescueStore(store._folder / "config.json")
    again.load()
    return again


def filled(count=4, running=True, **options):
    server = FakeComfy(**options)
    if running:
        server.add("r")
        server.start()
    for n in range(count):
        server.add(f"j{n}")
    return server


def files(store):
    return sorted(p.name for p in store._folder.iterdir())


# --------------------------------------------------------------------------
# reading the queue
# --------------------------------------------------------------------------
GOOD = [3, "id", {"9": {"class_type": "Sampler", "inputs": {}}}, {"client_id": "c"}, ["9"]]


def test_a_queue_is_sorted_the_way_comfyui_runs_it():
    server = FakeComfy()
    for name, front in (("a", False), ("b", False), ("c", True), ("d", True), ("e", False)):
        server.add(name, front=front)
    view = rescue.read_queue(server.handle("GET", "/queue")[1])
    names = [i.prompt["9"]["inputs"]["name"] for i in view.waiting]
    assert names == server.names() == ["d", "c", "a", "b", "e"]


def test_entries_of_five_and_six_parts_are_known_and_the_sixth_is_not_kept():
    view = rescue.read_queue({"queue_running": [], "queue_pending": [GOOD + [{"api_key_comfy_org": "key"}]]})
    assert view.waiting[0].outputs == ["9"] and "key" not in repr(vars(view.waiting[0]))


@pytest.mark.parametrize("change", [
    lambda i: i[:4], lambda i: i + [{}, 1], lambda i: "job", lambda i: [None] + i[1:], lambda i: [True] + i[1:],
    lambda i: [float("nan")] + i[1:], lambda i: [3, 7] + i[2:], lambda i: [3, ""] + i[2:],
    lambda i: [3, "id", {}] + i[3:], lambda i: [3, "id", {"9": {"inputs": {}}}] + i[3:],
    lambda i: [3, "id", {"9": "x"}] + i[3:], lambda i: i[:3] + [None, ["9"]], lambda i: i[:4] + [None],
    lambda i: i[:4] + [[]], lambda i: i[:4] + [[9]]])
def test_an_entry_that_is_not_understood_is_refused(change):
    with pytest.raises(Refused):
        rescue.read_queue({"queue_running": [], "queue_pending": [change(list(GOOD))]})


def test_other_answers_and_double_ids_are_refused():
    for bad in (None, [], {}, {"queue_running": []}, {"queue_running": 1, "queue_pending": []}):
        with pytest.raises(Refused):
            rescue.read_queue(bad)
    with pytest.raises(Refused):
        rescue.read_queue({"queue_running": [GOOD], "queue_pending": [GOOD]})


def test_an_unknown_queue_changes_nothing(store):
    server = filled()
    asked = look(server)
    driver = Driver(server, lambda n, r: Answer(200, {"queue_running": [], "queue_pending": [[1, "x"]]}))
    _book, outcome = take(store, driver, asked=asked)
    assert not outcome.ok and not outcome.stop_now and "does not know" in outcome.text
    assert server.names() == ["j0", "j1", "j2", "j3"] and files(store) == []


# --------------------------------------------------------------------------
# what cannot be saved
# --------------------------------------------------------------------------
def test_sign_in_nodes_are_recognised():
    assert rescue.needs_signin({"A": {"api_node": True, "input": {}}}, "A") is True
    assert rescue.needs_signin({"A": {"input": {"hidden": {"x": "API_KEY_COMFY_ORG"}}}}, "A") is True
    assert rescue.needs_signin({"A": {"input": {"hidden": {"x": ["AUTH_TOKEN_COMFY_ORG"]}}}}, "A") is True
    assert rescue.needs_signin({"A": {"input": {"hidden": {"x": ["PROMPT"]}}, "api_node": False}}, "A") is False
    assert rescue.needs_signin({"A": {"input": {"required": {}}}}, "A") is False
    for silent in ({}, None, {"A": 3}, {"A": {}}):
        assert rescue.needs_signin(silent, "A") is None


def test_the_look_sorts_the_jobs_and_changes_nothing():
    server = filled(2)
    server.add("paid", node="Paid")
    server.add("render", prefix="RulZ Studio/abc", extra={"preview_method": "auto"})
    server.add("opened in the browser", prefix="RulZ Studio/abc")
    server.classes["Odd"] = {}
    server.add("odd", node="Odd")
    before = copy.deepcopy(server.queue)
    found = look(server)
    assert server.queue == before
    assert len(found.waiting_ids) == 3 and len(found.running_ids) == 1
    assert sorted(reason for _i, reason in found.skipped) == sorted([SKIP_SIGNIN, SKIP_RENDER, SKIP_UNKNOWN])
    assert found.can_offer and found.can_save_running
    assert len(found.lost_lines()) == 3 and SECRET not in " ".join(found.lost_lines()) + repr(found)


def test_a_job_under_renders_client_id_is_renders(tmp_path):
    (tmp_path / "RulZ Studio").mkdir()
    settings = tmp_path / "RulZ Studio" / "settings.json"
    assert rescue.render_client_ids(str(tmp_path)) == frozenset()
    for bad in ("nonsense", "[]", '{"clientId": 5}', '{"clientId": ""}'):
        settings.write_text(bad, encoding="utf-8")
        assert rescue.render_client_ids(str(tmp_path)) == frozenset()
    settings.write_text('{"clientId": "render-client"}', encoding="utf-8")
    ids = rescue.render_client_ids(str(tmp_path))
    item = rescue.read_queue({"queue_running": [], "queue_pending": [
        [1, "x", GOOD[2], {"client_id": "render-client"}, ["9"]]]}).waiting[0]
    assert rescue.is_render_job(item, ids) and not rescue.is_render_job(item)


def test_no_rescue_is_offered_when_the_look_fails():
    server = filled()
    for fault in (Answer(error=LOST), Answer(500), Answer(200, "x"), Answer(error=TOO_BIG)):
        for at in range(5):
            driver = Driver(server, lambda n, r: fault if n == at else None)
            found = driver.run(LookFirst(clock=driver.clock))
            if at >= len(driver.requests):
                assert not found.refused and at > 2
            elif driver.requests[at].path.startswith("/object_info/") and fault.status:
                assert found.skipped or found.running_skipped     # that node only
            else:
                assert found.refused and not found.can_offer
    assert "MB" in Driver(server, lambda n, r: Answer(error=TOO_BIG)).run(LookFirst()).refused
    assert not look(FakeComfy()).can_offer


# --------------------------------------------------------------------------
# there and back again
# --------------------------------------------------------------------------
def test_the_jobs_come_back_in_their_order_with_everything_they_had(store):
    server = filled(3)
    server.add("front", front=True, outputs=["10"])
    server.add("extras", extra={"workflow_metadata": {"workflow_id": "w"}, "comfy_usage_source": "x"})
    server.queue = [(*i[:3], {**i[3], **({"workflow_metadata": {"a": 1}} if name_of(i) == "extras" else {})}, i[4])
                    for i in server.queue]
    before = {name_of(i): i for i in server.queue}
    order = server.names()
    driver = Driver(server)
    book, outcome = take(store, driver)
    assert outcome.ok and outcome.stop_now and outcome.left == 5 and outcome.text == "Saved 5 jobs."
    assert server.queue == [] and len(server.running) == 1
    assert [e.text for e in driver.events] == ["Saving 5 waiting jobs", "Taking 5 jobs off the server"]

    new = FakeComfy()
    new.add("typed meanwhile")
    driver = Driver(new)
    outcome = auto(book, driver)
    assert outcome.ok and outcome.text == "5 jobs queued again." and files(store) == []
    assert driver.events[-1].text == "Queued 5 of 5 again" and driver.events[1].text == "Queued 1 of 5 again"
    assert new.names() == order + ["typed meanwhile"]
    new.add("later")
    new.add("urgent", front=True)
    assert new.names() == ["urgent"] + order + ["typed meanwhile", "later"]
    for item in new.queue:
        old = before.get(name_of(item))
        if old:
            assert item[1] == old[1] and item[2] == old[2] and item[4] == old[4]
            extra = dict(item[3])
            assert extra.pop(rescue.MARK_KEY)
            assert extra == old[3]


def test_the_running_job_goes_first_when_that_is_wanted(store):
    server = filled(2)
    server.add("front", front=True)
    book, outcome = take(store, Driver(server), with_running=True)
    assert outcome.stop_now and outcome.left == 4
    book.old_server_said("50%\n")
    book.old_server_ended()
    new = FakeComfy()
    assert auto(book, Driver(new)).ok
    assert new.names() == ["r", "front", "j0", "j1"]


def test_the_running_job_is_left_alone_otherwise(store):
    server = filled(2)
    book, outcome = take(store, Driver(server))
    assert [j.prompt["9"]["inputs"]["name"] for j in book.left] == ["j0", "j1"] and outcome.stop_now


@pytest.mark.parametrize("said", ["Prompt executed in 5 seconds\n", "Prompt exec", "Prompt executed in 3 s"])
def test_a_running_job_that_may_have_finished_after_the_last_look_is_not_sent_by_itself(store, said):
    server = filled(1)
    book, _outcome = take(store, Driver(server), with_running=True)
    for part in (said[:7], said[7:]):
        book.old_server_said(part)
    book.old_server_said("" if "executed" in said else "uted in 9 seconds")
    book.old_server_ended()
    new = FakeComfy()
    outcome = auto(book, Driver(new))
    assert new.names() == ["j0"] and outcome.left == 1 and outcome.reasons == (rescue.WHY_RAN,)
    outcome = send(book, Driver(new), with_unsure=True)
    assert outcome.ok and new.names() == ["j0", "r"] and files(store) == []


def test_a_job_that_arrives_while_the_server_stops_is_reported(store):
    server = filled(1)
    book, _outcome = take(store, Driver(server))
    book.old_server_said("got prompt\n")
    book.old_server_ended()
    book.old_server_said("got prompt\nPrompt executed in 1\n")       # the new server: not counted
    assert "1 job may have arrived" in auto(book, Driver(FakeComfy())).text


def test_the_file_is_on_the_disk_before_anything_is_removed(store):
    server = filled(3)

    def before(n, request):
        if request.path == "/queue" and request.method == "POST":
            saved = [b for b in reload(store).books]
            assert [len(b.left) for b in saved] == [3]
            assert request.body["delete"] == [i[1] for i in sorted(server.queue, reverse=True)]
    _book, outcome = take(store, Driver(server, before))
    assert outcome.stop_now


def test_the_last_look_is_really_the_last_request(store):
    """Found by the random stories: looking up a new node type comes after the look at the queue."""
    server = filled(1)
    server.classes["Other"] = {"input": {}}
    seen = []

    def before(n, request):
        seen.append(request.path)
        if len(seen) == 3:
            server.add("render", node="Other", prefix="RulZ Studio/x", extra={})
        elif request.path == "/object_info/Other":
            server.add("late")
    _book, outcome = take(store, Driver(server, before), asked=look(server))
    assert outcome.stop_now and seen[-1] == "/queue" and "/object_info/Other" in seen
    assert server.names() == ["render"] and outcome.left == 2


def test_putting_back_ends_in_time_and_what_is_left_is_certain(store):
    server = filled(12)
    order = server.names()
    asked = look(server)
    deletes = []
    driver = Driver(server)

    def before(n, request):
        if request.path == "/queue" and request.method == "POST":
            deletes.append(n)
        elif deletes and n == deletes[0] + 1:
            return Answer(200, "?")
        if request.path == "/prompt":
            driver.clock.now += 9                  # it answers, but slowly
            assert request.seconds >= rescue.READ_SECONDS
    driver.before = before
    book, outcome = take(store, driver, asked=asked)
    assert driver.clock.now - 100 < 80 and "too long" in outcome.text
    assert server.names() == order[:7] and outcome.left == 5 and book.unsure == 0


def test_late_arrivals_are_saved_too_and_auto_queue_ends_it(store):
    server = filled(2)
    added = []

    def once(n, request):
        if request.method == "POST" and not added:
            added.append(server.add("late"))
    book, outcome = take(store, Driver(server, once))
    assert outcome.stop_now and outcome.left == 3

    server = filled(2)
    order = server.names()

    def always(n, request):
        if request.method == "GET" and request.path == "/queue" and not server.queue:
            server.add(f"late{n}")
    driver = Driver(server, always)
    book, outcome = take(store, driver)
    assert not outcome.ok and not outcome.stop_now and "auto-queue" in outcome.text and outcome.left == 0
    assert server.names()[:2] == order and len(set(server.names())) == len(server.names())


def test_a_job_that_starts_meanwhile_is_seen(store):
    """The running job finishes and the first one starts between the look and the delete."""
    for with_running in (False, True):
        server = filled(3)

        def before(n, request):
            if request.method == "POST":
                server.finish()
                server.start()
        book, outcome = take(store, Driver(server, before), with_running)
        assert outcome.stop_now and server.started == ["r", "j0"]
        states = {j.prompt["9"]["inputs"]["name"]: j.state for j in book.jobs}
        assert states == {"j1": OFF, "j2": OFF, "j0": RUNNING if with_running else UNSURE,
                          **({"r": GONE} if with_running else {})}
        new = FakeComfy()
        outcome = auto(book, Driver(new))
        assert new.names() == (["j0"] if with_running else []) + ["j1", "j2"]
        assert outcome.reasons == (() if with_running else (rescue.WHY_STARTED,))
        book.discard()


def test_jobs_that_finish_meanwhile_are_not_sent_again(store):
    server = filled(6)
    book, outcome = take(store, Driver(server, lambda n, r: server.work(4) if r.method == "POST" else None),
                         asked=look(server))
    assert outcome.stop_now and server.finished == ["r", "j0", "j1", "j2"]
    assert outcome.counts == {GONE: 3, OFF: 3}


def test_a_late_arrival_that_finishes_at_once_is_not_sent_again(store):
    """Found by the random stories: jobs taken off before it do not show that it was taken off too."""
    server = filled(5)
    seen = []

    def before(n, request):
        if request.method == "POST":
            seen.append(n)
            if len(seen) == 2:
                server.work(2)                     # the running job, and the late one before its delete
    def and_arrive(n, request):
        before(n, request)
        if request.method == "GET" and len(seen) == 1 and not server.queue and "late" not in server.finished:
            server.add("late")
    book, outcome = take(store, Driver(server, and_arrive))
    assert outcome.stop_now and server.finished == ["r", "late"]
    assert outcome.counts == {OFF: 5, GONE: 1}


def test_a_job_that_its_program_sends_again_meanwhile(store):
    """A program sees its job vanish and sends it again under the same id; this time it runs."""
    server = filled(2)
    sent = []

    def before(n, request):
        if request.path == "/queue" and request.method == "GET" and not server.queue and len(sent) < 2:
            sent.append(n)
            if len(sent) == 2:                          # j0 is known as taken off by now
                heapq.heappush(server.queue, first)
        elif request.method == "POST" and sent:
            server.finish()
            server.work()                               # and it runs before it is taken off again
    first = min(server.queue)
    book, outcome = take(store, Driver(server, before))
    assert outcome.stop_now and server.finished == ["r", "j0"] and outcome.counts == {GONE: 1, OFF: 1}


def test_a_started_job_that_is_nowhere_any_more_is_left_to_the_user(store):
    server = filled(2)

    def before(n, request):
        if request.method == "POST":
            server.finish()
            server.start()
        elif request.path.startswith("/history/") and server.running:
            server.finish()
            server.history.clear()         # "clear history" in the browser
    book, outcome = take(store, Driver(server, before), with_running=True)
    assert outcome.stop_now and book.by_id() and rescue.WHY_RAN in outcome.reasons
    new = FakeComfy()
    auto(book, Driver(new))
    assert "j0" not in new.names()


def test_new_losses_are_not_accepted_for_the_user(store):
    server = filled(2)
    asked = look(server)
    server.add("paid", node="Paid")
    _book, outcome = take(store, Driver(server), asked=asked)
    assert not outcome.ok and "cannot be saved" in outcome.text and len(server.queue) == 3 and files(store) == []

    server = filled(2)                             # the same, after the jobs were taken off
    order = server.names()
    done = []
    _book, outcome = take(store, Driver(server, lambda n, r: done or r.method != "POST" or done.append(
        server.add("paid", node="Paid")) and None))
    assert not outcome.ok and outcome.left == 0 and server.names() == order + ["paid"]


def test_a_paid_job_that_starts_ends_it(store):
    server = filled(0)
    server.add("paid", node="Paid")
    server.add("j0")

    def before(n, request):
        if request.method == "POST" and request.path == "/queue":
            server.finish()
            server.start()
    _book, outcome = take(store, Driver(server, before))
    assert not outcome.ok and "paid nodes has started" in outcome.text and server.names() == ["j0"]


def test_the_sign_in_and_the_time_are_never_saved(store):
    server = filled(0)
    server.add("j", extra={"auth_token_comfy_org": "TOKEN", "x": 1})
    job = server.queue[0]
    job[3]["auth_token_comfy_org"] = "TOKEN"           # an older version shows it
    book, outcome = take(store, Driver(server))
    assert outcome.stop_now and b"TOKEN" not in book.path.read_bytes()
    assert book.jobs[0].extra == {"x": 1, "client_id": "browser"}


# --------------------------------------------------------------------------
# older and newer versions
# --------------------------------------------------------------------------
def test_an_older_server_that_chooses_its_own_ids(store):
    server = filled(3, own_ids=True, items=6)
    book, _outcome = take(store, Driver(server))
    new = FakeComfy(own_ids=True, items=6)
    lost = Driver(new, lambda n, r: "after" if r.path == "/prompt" else None)     # every answer is lost
    outcome = auto(book, lost)
    assert outcome.ok and new.names() == ["j0", "j1", "j2"] and files(store) == []


def test_a_lost_job_that_ran_already_is_found_by_its_mark(store):
    server = filled(1, own_ids=True)
    book, _outcome = take(store, Driver(server))
    new = FakeComfy(own_ids=True)

    def before(n, request):
        if request.path == "/prompt":
            return "after"
        new.work()
    assert auto(book, Driver(new, before)).ok and new.finished == ["j0"]


def test_an_id_the_server_would_refuse_gets_a_new_one(store):
    server = FakeComfy()
    server.add("a", job_id="not-a-uuid")
    server.add("b", job_id="7D9F0F6E-5F0C-4E0B-8C1E-0A7E3B1C2D3E")     # not lowercase
    book, _outcome = take(store, Driver(server))
    new = FakeComfy()
    assert auto(book, Driver(new)).ok and new.names() == ["a", "b"]


def test_a_server_without_the_short_addresses(store):
    server = filled(2, api_only=True)
    book, outcome = take(store, Driver(server))
    assert outcome.stop_now and server.queue == []
    new = FakeComfy(api_only=True)
    assert auto(book, Driver(new)).ok and new.names() == ["j0", "j1"]


# --------------------------------------------------------------------------
# failures while the jobs are taken off
# --------------------------------------------------------------------------
@pytest.mark.parametrize("fault", ["dropped", "after", "late", "unsent", Answer(500), Answer(200, "?"),
                                   Answer(error=TOO_BIG)])
def test_one_failure_at_every_step_loses_and_doubles_nothing(store, fault):
    for at in range(40):
        server = filled(4)
        server.add("front", front=True)
        order = server.names()
        asked = look(server)
        driver = Driver(server, lambda n, r: fault if n == at else None)
        book, outcome = take(store, driver, asked=asked)
        assert driver.clock.now - 100 <= rescue.TAKE_OFF_SECONDS + rescue.PUT_BACK_SECONDS + 5
        if outcome.stop_now:
            assert server.queue == [] and len(book.left) == 5
            assert [j.prompt["9"]["inputs"]["name"] for j in book.left] == order
            assert [len(b.left) for b in reload(store).books] == [5]
        else:
            assert server.names() == order and outcome.left == 0 and files(store) == []
            assert "not restarted" in outcome.text
        for call in server.late:
            server.handle(*call[1])                    # a lost request that arrives after everything else
        assert server.names() == ([] if outcome.stop_now else order)
        book.discard()
        if at >= len(driver.requests):
            break
    else:
        raise AssertionError("never without the fault")


@pytest.mark.parametrize("fault", ["dropped", "after", "late", Answer(500), "unsent"])
def test_a_second_failure_while_they_are_put_back(store, fault):
    """The put back fails at every step too: each job is on the server, or in the file, and never sent twice."""
    for at in range(3, 40):
        server = filled(3)
        order = server.names()
        asked = look(server)
        failing = []

        def before(n, request):
            if request.method == "POST" and request.path == "/queue" and not failing:
                failing.append(n)
                return None
            if failing and n == failing[0] + 1:
                return Answer(200, "?")                # this ends the take-off
            return fault if n == at else None
        driver = Driver(server, before)
        _book, outcome = take(store, driver, asked=asked)
        assert not outcome.stop_now
        for call in server.late:
            server.handle(*call[1])
        kept = [j.prompt["9"]["inputs"]["name"] for b in store.open_books() for j in b.left]
        assert len(kept) == outcome.left and set(kept) | set(server.names()) == set(order)
        assert len(server.names()) == len(set(server.names()))
        assert server.names() == [n for n in order if n in server.names()]
        for name in set(kept) & set(server.names()):
            assert outcome.reasons == (rescue.WHY_LOST,)      # it says that it may be there
        # Queue again: only what is certain is sent, and what is there already is recognised.
        for book in store.open_books():
            send(book, Driver(server), run="run1")
        server.drain()
        assert len(server.finished) == len(set(server.finished))
        for book in list(store.books):
            book.discard()
        if at > len(driver.requests):
            break


@pytest.mark.parametrize("arrives", range(1, 16))
def test_a_delete_that_arrives_much_later_hits_no_job_that_was_put_back(store, arrives):
    """The answer to the delete is lost, the next step fails, and the delete is carried out at any later moment."""
    server = filled(3)
    order = server.names()
    asked = look(server)
    deletes = []

    def before(n, request):
        if request.path == "/queue" and request.method == "POST" and not deletes:
            deletes.append(n)
            return "late", arrives
        if deletes and n == deletes[0] + 1:
            return Answer(200, "?")
    _book, outcome = take(store, Driver(server, before), asked=asked)
    assert not outcome.stop_now and outcome.left == 0
    for call in server.late:
        server.handle(*call[1])
    assert server.names() == order and files(store) == []


def test_a_server_that_dies_meanwhile_leaves_the_jobs_in_the_file(store):
    server = filled(3)
    asked = look(server)
    driver = Driver(server)

    def before(n, request):
        if n and driver.requests[n - 1].method == "POST":
            driver.server = None
    driver.before = before
    _book, outcome = take(store, driver, asked=asked)
    assert not outcome.ok and outcome.left == 3 and "kept in a file" in outcome.text
    book, = reload(store).open_books("p1")
    assert len(book.left) == book.unsure == 3 and book.reasons() == (rescue.WHY_CLOSED,)


def test_cancel_at_every_step(store):
    for at in range(30):
        server = filled(3)
        order = server.names()
        asked = look(server)
        book = store.new("p1", "x", "run1")
        flow = TakeOff(store, book, asked, False)
        cancelled = []
        driver = Driver(server, lambda n, r: cancelled.append(flow.cancel()) if n == at else None)
        outcome = driver.run(flow)
        assert outcome.stop_now == (not cancelled)     # also when it comes during the very last look
        if outcome.stop_now:
            return
        assert "Cancelled" in outcome.text and server.names() == order and files(store) == []
    raise AssertionError


def test_the_server_is_not_stopped_after_all(store):
    server = filled(3)
    order = server.names()
    ids = {i[1] for i in server.queue}
    book, outcome = take(store, Driver(server), with_running=True)
    server.add("new")
    outcome = Driver(server).run(PutBack(book))
    assert not outcome.ok and outcome.left == 0 and files(store) == []
    assert server.names() == order + ["new"] and ids < {i[1] for i in server.queue} and server.started == ["r"]


# --------------------------------------------------------------------------
# sending
# --------------------------------------------------------------------------
@pytest.mark.parametrize("fault", ["dropped", "after", "late", Answer(500), Answer(200, "?"), Answer(200, {}),
                                   "unsent", Answer(403), Answer(error=TOO_BIG)])
def test_one_failure_at_every_step_of_sending(store, fault):
    for at in range(12):
        server = filled(3)
        book, _outcome = take(store, Driver(server), book=store.new("p1", "x", "run1"))
        new = FakeComfy()
        driver = Driver(new, lambda n, r: fault if n == at else None)
        outcome = auto(book, driver)
        assert driver.clock.now - 100 < 400
        for call in new.late:
            new.handle(*call[1])
        names = new.names()
        kept = [j.prompt["9"]["inputs"]["name"] for j in book.left]
        assert len(names) == len(set(names)) and set(names) | set(kept) == {"j0", "j1", "j2"}
        assert outcome.left == len(kept) and outcome.ok == (not kept)
        # On the server and in the file at once: only when the file says that this may be so.
        assert all(j.state == UNSURE for j in book.left if j.prompt["9"]["inputs"]["name"] in names)
        again = send(book, Driver(new)) if kept else outcome          # "Queue again"
        names = new.names()
        assert len(names) == len(set(names)) and set(names) | {
            j.prompt["9"]["inputs"]["name"] for j in book.left} == {"j0", "j1", "j2"}
        assert all(j.state == UNSURE for j in book.left) and again.left == len(book.left)
        book.discard()


def test_a_job_that_was_not_found_is_only_sent_again_when_the_user_accepts_it(store):
    book, _outcome = take(store, Driver(filled(1)))
    new = FakeComfy()
    outcome = auto(book, Driver(new, lambda n, r: "dropped" if r.path == "/prompt" else None))
    assert outcome.left == 1 and outcome.reasons == (rescue.WHY_LOST,) and book.unsure == 1
    assert send(book, Driver(new)).left == 1 and new.queue == []
    assert send(book, Driver(new), with_unsure=True).ok and new.names() == ["j0"]


def test_sending_stops_when_the_server_does_not_answer(store):
    book, _outcome = take(store, Driver(filled(6)))
    new = FakeComfy()
    driver = Driver(new, lambda n, r: "dropped" if n else None)
    outcome = auto(book, driver)
    assert outcome.left == 6 and len([r for r in driver.requests if r.path == "/prompt"]) == 1
    assert "does not answer" in outcome.text


def test_a_refused_job_does_not_stop_the_others(store):
    server = filled(1)
    server.classes["Gone"] = {"input": {}}
    server.add("lost its node", node="Gone")
    server.add("j1")
    book, _outcome = take(store, Driver(server))
    new = FakeComfy()
    outcome = auto(book, Driver(new))
    assert new.names() == ["j0", "j1"] and outcome.left == 1 and not outcome.ok
    assert outcome.reasons == ("The node type Gone does not exist on the server any more.",)
    book, = reload(store).open_books("p1")
    assert book.jobs[1].state == REFUSED and book.unsure == 0
    new.classes["Gone"] = {"input": {}}                # the user installed it again
    assert send(book, Driver(new)).ok and new.names() == ["j0", "j1", "lost its node"] and files(store) == []


def test_the_reason_for_a_refusal_holds_nothing_from_the_job():
    data = {"error": {"type": "prompt_outputs_failed_validation", "message": SECRET, "details": SECRET},
            "node_errors": {"9": {"class_type": "Loader", "errors": [
                {"type": "value_not_in_list", "message": SECRET, "details": SECRET}]}}}
    assert rescue._refusal(data) == "The server refused it: Loader (value_not_in_list)."
    for odd in (None, "x", {}, {"error": SECRET}, {"error": {}, "node_errors": {"9": None}},
                {"node_errors": {"9": {"class_type": 3, "errors": [None]}}}):
        assert SECRET not in rescue._refusal(odd)


def test_a_server_error_does_not_mean_that_the_job_was_not_taken(store):
    book, _outcome = take(store, Driver(filled(2)))
    new = FakeComfy()
    assert auto(book, Driver(new, lambda n, r: "error after" if r.path == "/prompt" else None)).ok
    assert new.names() == ["j0", "j1"] and files(store) == []


def test_it_is_only_sent_by_itself_by_its_own_restart(store):
    server = filled(2)
    book, _outcome = take(store, Driver(server))
    new = FakeComfy()
    driver = Driver(new)
    good = {"auto": True, "token": book.token, "profile_id": "p1"}
    for run, options in (("run1", good), ("run2", {**good, "token": "other"}), ("run2", {**good, "profile_id": "p2"})):
        assert send(book, driver, run, **options).left == 2
    loaded, = reload(store).open_books()
    assert send(loaded, driver, "run2", **{**good, "token": loaded.token}).left == 2       # a new session
    assert driver.requests == [] and new.queue == []
    assert send(book, driver, "run2", **good).ok
    assert new.names() == ["j0", "j1"]


def test_only_the_first_restart_sends_by_itself(store):
    book, _outcome = take(store, Driver(filled(2)))
    assert auto(book, Driver(None)).left == 2          # never became ready
    new = FakeComfy()
    assert auto(book, Driver(new), "run3").left == 2 and new.queue == []
    assert send(book, Driver(new), "run3").ok and new.names() == ["j0", "j1"]


def test_queue_again_puts_them_behind_what_waits(store):
    book, _outcome = take(store, Driver(filled(2)))
    new = filled(2, running=False)
    new.queue = [(i[0], i[1], {"9": {**i[2]["9"], "inputs": {"name": "mine"}}, "10": i[2]["10"]}, *i[3:])
                 for i in new.queue]
    assert send(book, Driver(new), "run5").ok
    assert new.names() == ["mine", "mine", "j0", "j1"]


def test_cancel_while_sending_keeps_the_rest(store):
    book, _outcome = take(store, Driver(filled(3)))
    new = FakeComfy()
    flow = Send(book, "run2", auto=True, token=book.token, profile_id="p1")
    outcome = Driver(new, lambda n, r: flow.cancel() if r.path == "/prompt" else None).run(flow)
    assert new.names() == ["j0"] and outcome.left == 2 and "Cancelled" in outcome.text and book.unsure == 0


def test_a_book_is_worked_on_by_one_flow_at_a_time(store):
    book, _outcome = take(store, Driver(filled(2)))
    new, inner = FakeComfy(), []

    def before(n, request):
        if request.path == "/prompt" and not inner:
            inner.append(None)
            assert store.open_books() == []
            assert send(book, Driver(new)).left == 2
    assert auto(book, Driver(new, before)).ok and new.names() == ["j0", "j1"]


# --------------------------------------------------------------------------
# the file
# --------------------------------------------------------------------------
def saved_book(store, count=3):
    book, outcome = take(store, Driver(filled(count)))
    assert outcome.stop_now
    return book


@pytest.mark.skipif(sys.platform == "win32", reason="the access list is tested in test_httpcontrol.py")
def test_the_file_is_private_and_messages_hold_no_prompt(store):
    book = saved_book(store)
    assert stat.S_IMODE(os.stat(book.path).st_mode) == 0o600
    assert SECRET.encode() in book.path.read_bytes()
    os.chmod(book.path, 0o644)
    again = reload(store)
    assert stat.S_IMODE(os.stat(book.path).st_mode) == 0o600
    assert SECRET not in repr(vars(again.books[0]))


def test_every_write_is_flushed(store, flushed):
    book = saved_book(store)
    assert len(flushed) >= 2
    count = len(flushed)
    book.set(book.jobs[0], GONE)
    assert len(flushed) == count + 1


def test_a_second_rescue_has_its_own_file(store):
    first = saved_book(store, 2)
    second = saved_book(store, 3)
    assert first.path != second.path and [len(b.left) for b in reload(store).books] == [2, 3]
    assert store.open_books("p1") == [first, second] and store.open_books("p2") == []
    second.discard()
    assert store.open_books() == [first] and len(files(store)) == 1


def test_there_is_a_limit_on_kept_files(store, monkeypatch):
    monkeypatch.setattr(rescue, "MAX_FILES", 1)
    saved_book(store)
    assert store.full
    with pytest.raises(Refused):
        store.new("p1", "x", "run1")


def test_too_much_is_refused_before_anything_is_removed(store, monkeypatch):
    for name, value in (("MAX_JOBS", 2), ("MAX_BYTES", 500)):
        with monkeypatch.context() as m:
            server = filled(3)
            asked = look(server)
            m.setattr(rescue, name, value)
            _book, outcome = take(store, Driver(server), asked=asked)
            assert not outcome.ok and not outcome.stop_now and len(server.queue) == 3 and files(store) == []


def test_a_disk_that_is_full(store, monkeypatch):
    server = filled(3)
    order = server.names()

    def full(*_args):
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as m:
        m.setattr(rescue, "write_private_file", full)
        _book, outcome = take(store, Driver(server))
    assert "No space left" in outcome.text and server.names() == order and files(store) == []
    # A file that is shorter than what was written (POSIX may write only a part of it).
    with monkeypatch.context() as m:
        m.setattr(rescue, "write_private_file", lambda path, data: path.write_bytes(data[:-5]))
        _book, outcome = take(store, Driver(server))
    assert not outcome.ok and server.names() == order and files(store) == []


def test_nothing_is_sent_when_that_cannot_be_written_first(store, monkeypatch):
    book = saved_book(store)

    def full(self, data):
        raise rescue.StoreError("full")
    new = FakeComfy()
    with monkeypatch.context() as m:
        m.setattr(Book, "_append", full)
        assert auto(book, Driver(new)).left == 3 and new.queue == []
    assert send(book, Driver(new)).ok and new.names() == ["j0", "j1", "j2"]


def test_an_answer_that_cannot_be_written_down_is_not_forgotten(store, monkeypatch):
    book = saved_book(store)
    append, calls = Book._append, []

    def fails_from_the_second(self, data):
        calls.append(data)
        if len(calls) > 1:
            raise rescue.StoreError("full")
        append(self, data)
    new = FakeComfy()
    with monkeypatch.context() as m:
        m.setattr(Book, "_append", fails_from_the_second)
        assert auto(book, Driver(new)).left == 2 and new.names() == ["j0"]
    loaded, = reload(store).open_books()
    assert loaded.unsure == 1                         # after a crash it is only known that it was sent
    assert send(loaded, Driver(new)).ok and new.names() == ["j0", "j1", "j2"]


def test_a_write_that_was_cut_off_is_ignored_and_repaired(store):
    book = saved_book(store)
    whole = book.path.read_bytes()
    lines = whole.split(b"\n")
    for cut in range(len(whole) - len(lines[-2]), len(whole)):
        book.path.write_bytes(whole[:cut])
        loaded, = reload(store).open_books()
        assert len(loaded.left) == 3
        loaded.set(loaded.jobs[0], GONE)
        assert len(reload(store).open_books()[0].left) == 2


def test_a_damaged_file_is_kept_aside(store):
    whole = saved_book(store).path.read_bytes()
    path = store.books[0].path
    lines = whole.split(b"\n")
    assert len(lines) == 8                            # the header, three jobs, three states, and the end
    damaged = [b"", b"\0" * 100, b"nonsense\n", whole[:60], lines[0] + b"\n", b"\n".join(lines[:3]) + b"\n",
               whole.replace(b"j1", b"jX", 1), b"\n".join(lines[1:]), lines[0] + b"\n" + lines[2] + b"\n" + lines[1]
               + b"\n" + lines[3] + b"\n", whole[:len(lines[0]) + 100]]
    for data in damaged:
        path.write_bytes(data)
        again = reload(store)
        assert again.books == [] and len(again.problems) == 1 and "damaged" in again.problems[0]
        name, = files(store)
        assert ".broken-" in name and (store._folder / name).read_bytes() == data
        assert SECRET not in again.problems[0]
        (store._folder / name).unlink()


def test_a_damaged_last_line_makes_the_jobs_unsure(store):
    book = saved_book(store)
    data = bytearray(book.path.read_bytes())
    data[-4] ^= 1
    book.path.write_bytes(bytes(data))
    loaded, = reload(store).open_books()
    assert loaded.unsure == 3 == len(loaded.left)


def test_a_file_of_a_newer_launcher_and_unfinished_files(store):
    path = saved_book(store).path
    path.write_bytes(rescue._line({"rescue": 2}))
    (store._folder / (path.name + ".tmp")).write_bytes(b"half")
    (store._folder / "config.json").write_text("{}")
    again = reload(store)
    assert again.books == [] and "newer version" in again.problems[0]
    assert files(store) == ["config.json", path.name]


def test_a_file_that_cannot_be_deleted_says_so_itself(store, monkeypatch):
    book = saved_book(store)
    with monkeypatch.context() as m:
        m.setattr(Book, "_unlink", lambda self: None)
        book.discard()
    assert len(files(store)) == 1
    assert reload(store).open_books() == [] and files(store) == []


def test_odd_characters_and_numbers_survive(store):
    server = FakeComfy()
    server.add("j", extra={"extra_pnginfo": {"seed": 18446744073709551615, "f": 0.1, "s": "\ud800 \u2028 \x00 é"}})
    extra = copy.deepcopy(server.queue[0][3])
    book, _outcome = take(store, Driver(server))
    loaded, = reload(store).open_books()
    extra.pop("create_time")
    assert loaded.jobs[0].extra == extra == book.jobs[0].extra


# --------------------------------------------------------------------------
# a crash of the launcher at every step
# --------------------------------------------------------------------------
@pytest.mark.parametrize("restarted", [False, True])
@pytest.mark.parametrize("phase", ["take", "send"])
@pytest.mark.parametrize("when", ["request", "write", "written"])
def test_the_launcher_crashes_at_every_step(tmp_path, monkeypatch, phase, when, restarted):
    """Afterwards the user presses "Queue again", without accepting the uncertain ones."""
    real_append, real_create = Book._append, Book._create
    crashed = 0
    for at in range(60):
        folder = tmp_path / f"{at}"
        folder.mkdir()
        store = RescueStore(folder / "config.json")
        old, new = filled(4), FakeComfy()
        asked = look(old)
        count, armed = [0], [phase == "take"]

        def tick():
            if armed[0]:
                count[0] += 1
                if count[0] == at + 1:
                    raise Crash

        def writes(real):
            def wrapped(self, data):
                if when == "write":
                    tick()
                real(self, data)
                if when == "written":
                    tick()
            return wrapped
        monkeypatch.setattr(Book, "_append", writes(real_append))
        monkeypatch.setattr(Book, "_create", writes(real_create))

        def before(n, request):
            if when == "request":
                tick()
        server = old
        try:
            book, outcome = take(store, Driver(old, before), with_running=True, asked=asked)
            assert outcome.stop_now
            server = new
            armed[0] = True
            count[0] = 0 if phase == "send" else count[0]
            auto(book, Driver(new, before))
            armed[0] = False
            if at > 40:
                break
            continue
        except Crash:
            crashed += 1
        armed[0] = False
        if server is old and restarted:
            old.drain()                               # it went on by itself, and has ended since
        if restarted and server is new:
            new.drain()
        live = FakeComfy() if restarted else server
        run = "run9" if restarted else "run1" if server is old else "run2"
        books = reload(store).open_books()
        unsure = sum(b.unsure for b in books)
        for loaded in books:
            before_send = [name_of(i) for i in live.queue + live.running]
            outcome = send(loaded, Driver(live), run)
            assert outcome.left <= unsure
            assert len(before_send) <= len(live.queue) + len(live.running)
        kept = {j.prompt["9"]["inputs"]["name"] for b in books for j in b.left}
        everywhere = [n for s in {id(x): x for x in (old, new, live)}.values() for n in
                      s.finished + ([] if s is old and server is new else s.names() + [name_of(i) for i in s.running])]
        assert len(everywhere) == len(set(everywhere)), "twice"
        assert set(everywhere) | kept == {"r", "j0", "j1", "j2", "j3"}, "lost"
    assert crashed >= (3 if when != "request" else 4)


# --------------------------------------------------------------------------
# anything at any moment
# --------------------------------------------------------------------------
class World:
    """One random story: jobs, a look, a restart with a rescue, faults, crashes, and "Queue again" at the end."""

    def __init__(self, seed, folder):
        self.random = random.Random(seed)
        self.store = RescueStore(folder / "config.json")
        self.old = self.server = FakeComfy(own_ids=self.random.random() < 0.3, items=self.random.choice((5, 6)))
        self.faults = self.random.choice((0.0, 0.05, 0.3))
        self.pace = self.random.choice((0.0, 0.2, 0.6))
        self.crash = self.random.random() < 0.4
        self.serial = 0
        self.savable: dict[str, str] = {}      # name -> id
        self.cancelled: set[str] = set()       # by the user, in the browser
        self.finished: list[str] = []
        self.calm = False
        self.late_posts = False
        self.gone: list[str] = []

    def add(self):
        self.serial += 1
        kind = self.random.random()
        name = f"n{self.serial}"
        front = self.random.random() < 0.25
        if kind < 0.08:
            self.server.add("paid-" + name, node="Paid", front=front)
        elif kind < 0.16:
            self.server.add("render-" + name, prefix="RulZ Studio/x", extra={}, front=front)
        else:
            self.savable[name] = self.server.add(name, front=front)

    def before(self, n, request):
        if self.calm:
            return None
        r = self.random
        if r.random() < self.pace:
            r.choice((self.server.start, self.server.finish, self.server.work))()
        if r.random() < self.pace / 6:
            self.add()
        if r.random() < self.pace / 12 and self.server.queue:
            self.cancelled.add(name_of(r.choice(self.server.queue)))
            victim = next(i for i in self.server.queue if name_of(i) in self.cancelled)
            self.server.handle("POST", "/queue", {"delete": [victim[1]]})
        if self.crash and r.random() < 0.03:
            raise Crash
        if r.random() < self.faults:
            fault = r.choice(("dropped", "after", "late", "unsent", Answer(500), Answer(200, "?")))
            self.late_posts |= fault == "late" and request.path == "/prompt"
            return fault
        return None

    def story(self):
        r = self.random
        for _ in range(r.randint(0, 7)):
            self.add()
        for _ in range(r.randint(0, 2)):
            self.server.work() if r.random() < 0.3 else self.server.start()
        asked = look(self.server)
        with_running = r.random() < 0.5
        self.accepted = {name_of(i) for i in self.server.running}       # the user was told these are lost
        driver = Driver(self.server, self.before)
        self.excused: set[str] = set()
        run = "run1"
        try:
            book = self.store.new("p1", "x", "run1")
            outcome = driver.run(TakeOff(self.store, book, asked, with_running, clock=driver.clock))
            assert driver.clock.now - 100 < 130
            if outcome.stop_now:
                self.stop(book, r.random() < 0.3)
                run = "run2"
                driver = Driver(self.server, self.before)
                waiting = [j.prompt["9"]["inputs"]["name"] for j in sorted(
                    book.left, key=lambda j: (j.state != RUNNING, *j.order))]
                auto(book, driver)
                self.check_order(waiting)
            else:
                assert "not restarted" in outcome.text
        except Crash:
            self.store = reload(self.store)
            if r.random() < 0.5:
                self.end_server()
                run = "run3"
        assert self.store.problems == []
        self.calm = True
        for call in list(self.server.late):
            self.server.late.remove(call)
            self.server.handle(*call[1])
        for book in self.store.open_books():
            send(book, Driver(self.server), run)
        self.end()

    def stop(self, book, more):
        """Every job that was taken off is safely in the file at this moment."""
        old = self.server
        on_disk = {j.id for b in reload(self.store).books for j in b.jobs}
        assert {j.id for j in book.left} <= on_disk
        here = {i[1] for i in old.queue}
        for name, job_id in self.savable.items():
            assert job_id not in here or name in self.cancelled
        names = {j.prompt["9"]["inputs"]["name"] for j in book.left}
        for name in map(name_of, old.running):        # and what ends with the server was accepted
            assert name in names or name in self.accepted or name.startswith("render-")
        old.said = ""
        if more:                                      # the server goes on for a moment before it ends
            if self.random.random() < 0.5:
                name = f"last{self.serial}"
                self.savable[name] = old.add(name)
                self.excused.add(name)
            old.finish()
        book.old_server_said(old.said)
        assert book.arrived_late == len(self.excused)
        self.end_server()
        self.gone = []
        book.old_server_ended()

    def end_server(self):
        self.finished += self.server.finished
        # What was running or waiting on it is gone, unless a file has it.
        self.gone = [name_of(i) for i in self.server.queue + self.server.running]
        self.server = FakeComfy(own_ids=self.server.own_ids, items=self.server.items)

    def check_order(self, waiting):
        if self.late_posts:
            return
        there = self.server.finished + [name_of(i) for i in self.server.running] + self.server.names()
        sent = [n for n in there if n in waiting]
        assert sent == [n for n in waiting if n in sent]

    def end(self):
        kept = {j.prompt["9"]["inputs"]["name"] for b in self.store.open_books() for j in b.left}
        self.server.drain()
        finished = self.finished + self.server.finished
        assert len(finished) == len(set(finished)), "rendered twice"
        missing = (set(self.savable) - set(finished) - kept - self.cancelled - self.excused
                   - self.accepted - set(self.gone))
        assert not missing, "lost"
        for book in self.store.open_books():
            assert all(j.state == UNSURE and j.why for j in book.left)   # and it says why


@pytest.mark.parametrize("block", range(10))
def test_random_stories(tmp_path, block):
    for seed in range(block * 80, block * 80 + 80):
        folder = tmp_path / str(seed)
        folder.mkdir()
        try:
            World(seed, folder).story()
        except AssertionError as exc:
            raise AssertionError(f"seed {seed}: {exc}") from exc
