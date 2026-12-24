"""2.9.0: the queue rescue (rescue.py) against a fake ComfyUI that keeps its queue the way the real one does.

``FakeComfy`` follows server.py and execution.py of ComfyUI: a heap of (number, id, ...), a job that is taken from it
is running until it is in the history, a delete of a job that is not waiting does nothing, a job that is sent
twice is there twice, and a restarted server knows nothing. It checks a prompt like validate_inputs: a packed list is
unpacked in the prompt it queues, any other list is a link, and an output that is not valid is left out. The flows
are driven step by step, so the worker, a lost answer or a crash of the launcher can come between any two requests."""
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
from rulz_comfy_launcher.rescue import (GONE, LOST, OFF, REFUSED, RUNNING, SKIP_MERGE, SKIP_RENDER, SKIP_SIGNIN,
                                        SKIP_UNKNOWN, SKIP_VALUE, TOO_BIG, UNSENT, UNSURE, Answer, Book, Event, Look,
                                        LookFirst, Pause, PutBack, Refused, RescueStore, Send, TakeOff)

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
INPUTS = {"required": {"name": ["STRING", {}], "text": ["STRING", {}]},
          "optional": {"picks": ["COMBO", {"multiselect": True}], "src": ["IMAGE", {}], "filename_prefix": ["STRING"]}}


class FakeComfy:
    def __init__(self, own_ids=False, items=5, api_only=False, job_list=True, argv=("main.py",)):
        self.queue: list = []
        self.running: list = []
        self.history: dict = {}
        self.number = 0
        self.own_ids = own_ids             # an older version: ignores the id a client gives
        self.items = items
        self.api_only = api_only
        self.job_list = job_list           # a newer version: has /api/jobs, and says when it got a job
        self.argv = argv                   # None: a version that does not say it
        self.silent = False                # its log level hides the lines about jobs
        self.classes = {"Sampler": {"input": {**INPUTS, "hidden": {"p": "PROMPT"}}},
                        "Extra": {"input": INPUTS},
                        "Dynamic": {"input": {"required": {"mode": ["COMFY_DYNAMICCOMBO_V3", {}]}}},
                        "Paid": {"input": {**INPUTS, "hidden": {"auth": ["AUTH_TOKEN_COMFY_ORG"]}}, "api_node": True}}
        self.invalid: set[str] = set()     # node types whose values it refuses
        self.finished: list[str] = []      # names of the jobs, in the order in which they finished
        self.started: list[str] = []
        self.done: list = []               # the jobs themselves
        self.late: list = []               # requests that arrive later
        self.names_since_look: list[str] = []      # jobs that came after the last answer about the queue
        self.said = ""

    def say(self, line):
        if not self.silent:
            self.said += line + "\n"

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
            self.done.append(item)
            self.say("Prompt executed in 1.00 seconds")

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
            self.names_since_look = []
            pad = [{}] if self.items == 6 else []
            return 200, {"queue_running": [list(i) + pad for i in self.running],
                         "queue_pending": [list(i) + pad for i in self.queue]}
        if method == "GET" and path == "/jobs" and not self.job_list:
            return 404, None
        if method == "GET" and path == "/jobs":
            jobs = [{"id": i[1], "status": status, "priority": i[0], "create_time": i[3].get("create_time")}
                    for status, items in (("pending", self.queue), ("in_progress", self.running),
                                          ("completed", [e["prompt"] for e in self.history.values()]))
                    for i in items]
            return 200, {"jobs": jobs, "pagination": {"offset": 0, "limit": None, "total": len(jobs),
                                                      "has_more": False}}
        if method == "GET" and path == "/system_stats":
            return 200, {"system": {} if self.argv is None else {"argv": list(self.argv)}, "devices": []}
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

    def check(self, prompt, key, errors):
        """validate_inputs, as far as it matters here. Changes the prompt."""
        node = prompt[key]
        if node["class_type"] in self.invalid:
            errors.setdefault(key, "value_not_in_list")
        known = self.classes[node["class_type"]].get("input", {})
        for name in [n for group in ("required", "optional") for n in known.get(group, {})]:
            value = node["inputs"].get(name)
            if isinstance(value, list):
                if len(value) != 2:
                    errors.setdefault(key, "bad_linked_input")
                elif not isinstance(value[0], str) or value[0] not in prompt:
                    errors.setdefault(key, "exception_during_validation")
                else:
                    self.check(prompt, value[0], errors)
            elif isinstance(value, dict) and "__value__" in value:
                node["inputs"][name] = value["__value__"]

    def post_prompt(self, body):
        self.say("got prompt")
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
        extra.pop("create_time", None)
        if self.job_list:
            FakeComfy.time += 1
            extra["create_time"] = FakeComfy.time
        good, node_errors = [], {}
        for output in body.get("partial_execution_targets") or list(body["prompt"]):
            errors = {}
            self.check(body["prompt"], output, errors)
            if not errors:
                good.append(output)
            for key, kind in errors.items():
                node_errors.setdefault(key, {"class_type": body["prompt"][key]["class_type"], "dependent_outputs": [],
                                             "errors": [{"type": kind, "message": SECRET, "details": SECRET}]})
                node_errors[key]["dependent_outputs"].append(output)
        if not good:
            return 400, {"error": {"type": "prompt_outputs_failed_validation", "message": SECRET},
                         "node_errors": node_errors}
        heapq.heappush(self.queue, (number, job_id, body["prompt"], extra, good))
        return 200, {"prompt_id": job_id, "number": number, "node_errors": node_errors}

    time = 1000

    # -- the user -----------------------------------------------------------------
    def add(self, name, node="Sampler", front=False, job_id=None, extra=None, outputs=None, prefix=None, second=None,
            **inputs):
        """One job from the browser."""
        prompt = {"9": {"class_type": node, "inputs": {"name": name, "text": SECRET, **inputs}},
                  "10": {"class_type": "Sampler", "inputs": {}}}
        if second:
            prompt["10"] = {"class_type": second, "inputs": {}}
            outputs = ["9", "10"]
        if prefix:
            prompt["9"]["inputs"]["filename_prefix"] = prefix
        if extra is None:
            extra = {"extra_pnginfo": {"workflow": {"id": "w", "nodes": [SECRET]}}, "preview_method": "auto"}
        body = {"prompt": prompt, "client_id": "browser", "extra_data": extra, "front": front,
                "prompt_id": job_id or str(uuid.uuid4()), "partial_execution_targets": outputs or ["9"]}
        self.names_since_look.append(name)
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
        self.say("got prompt")
        FakeComfy.time += 1
        extra = {**body["extra_data"], "client_id": "browser", **({"create_time": FakeComfy.time} if self.job_list
                                                                  else {})}
        heapq.heappush(self.queue, (number, job_id, body["prompt"], extra, body["partial_execution_targets"]))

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


class Drop(Exception):
    """RescueRunner.drop(): the flow is closed, the launcher goes on."""


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class Driver:
    """Runs flows against a server. ``before(n, request)`` runs before each request and may return a fault:

    "dropped": it never arrives; "after": it is carried out and the answer is lost; "late" or ("late", n): the answer
    is lost and it is carried out n requests later; "error after": carried out, but the answer is HTTP 500; "unsent";
    an Answer: given instead of the server's. ``after(n, request)`` runs when the server has answered, before the flow
    knows it. ``slow``: seconds for each answer."""

    def __init__(self, server=None, before=None, after=None, slow=0.0):
        self.server = server
        self.after = after or (lambda n, request: None)
        self.slow = slow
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
        except Drop:
            steps.close()
            return None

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
        if fault is None and self.slow > request.seconds:
            fault = "after"
        self.clock.now += self.slow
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
        data = json.loads(json.dumps(data))
        self.after(n, request)
        return Answer(status, data)


@pytest.fixture
def store(tmp_path):
    return RescueStore(tmp_path / "config.json")


def look(server):
    driver = Driver(server)
    found = driver.run(LookFirst(clock=driver.clock))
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
    """What the launcher does once the restarted server is there."""
    book.old_server_ended()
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


def names_of(book):
    return [j.prompt["9"]["inputs"]["name"] for j in book.left]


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
        for at in range(7):
            driver = Driver(server, lambda n, r: fault if n == at else None)
            found = driver.run(LookFirst(clock=driver.clock))
            if at >= len(driver.requests):
                assert not found.refused and found.log_shows_jobs and at > 4
            elif driver.requests[at].path in ("/system_stats", "/api/jobs"):
                assert found.can_offer and found.log_shows_jobs == (driver.requests[at].path == "/api/jobs")
            elif driver.requests[at].path.startswith("/object_info/") and fault.status:
                assert found.skipped or found.running_skipped     # that node only
            else:
                assert found.refused and not found.can_offer
    assert "MB" in Driver(server, lambda n, r: Answer(error=TOO_BIG)).run(LookFirst()).refused
    assert not look(FakeComfy()).can_offer


MERGE = {"extra_pnginfo": {"modelmerger_recipe": {"jobId": "m"}}}


def test_merges_of_model_merger_are_not_saved_and_stop_nothing(store):
    server = filled(1)
    server.add("merge 1", extra=MERGE)
    server.add("grid render", extra={"extra_pnginfo": {"workflow": {}}})
    server.add("merge 2", extra=MERGE)
    asked = look(server)
    assert [reason for _i, reason in asked.skipped] == [SKIP_MERGE] * 2 and len(asked.waiting_ids) == 2
    assert asked.lost_lines() == ["2 merges from RulZ Model Merger. Start them again there."]
    server.add("merge 3", extra=MERGE)                 # after the question
    book, outcome = take(store, Driver(server), asked=asked)
    assert outcome.stop_now and server.names() == ["merge 1", "merge 2", "merge 3"]
    assert names_of(book) == ["j0", "grid render"] and b"modelmerger_recipe" not in book.path.read_bytes()

    server = FakeComfy()
    server.add("merge", extra=MERGE)
    server.start()
    server.add("j0")
    asked = look(server)
    assert asked.running_skipped == (SKIP_MERGE,) and not asked.can_save_running and asked.can_offer
    server.finish()
    server.add("merge 2", front=True, extra=MERGE)
    server.start()                                     # another merge has started since the question
    book, outcome = take(store, Driver(server), with_running=True, asked=asked)
    assert outcome.stop_now and names_of(book) == ["j0"]
    server.finish()
    server.add("one", extra=MERGE)
    assert look(server).lost_lines() == ["1 merge from RulZ Model Merger. Start it again there."]


# --------------------------------------------------------------------------
# values that are lists
# --------------------------------------------------------------------------
def packed(value):
    return {"__value__": value}


@pytest.mark.parametrize("picks", [["a", "b"], [], ["a"], [1, 2], ["a", "b", "c"], [["a", 0]], {"__value__": 3}])
def test_a_list_that_is_a_value_comes_back_as_it_was(store, picks):
    """The server unpacks it in the prompt it queues, and would read the bare list as a link."""
    server = filled(0)
    server.add("j", picks=packed(picks), src=["10", 0])
    queued = copy.deepcopy(server.queue[0])
    assert queued[2]["9"]["inputs"]["picks"] == picks
    book, outcome = take(store, Driver(server))
    assert outcome.stop_now
    new = FakeComfy()
    assert auto(book, Driver(new)).ok and new.queue[0][2] == queued[2]
    book, outcome = take(store, Driver(new), book=store.new("p1", "x", "run2"))       # and once more
    server.add("k")
    outcome = Driver(new).run(PutBack(book))
    assert outcome.left == 0 and new.queue[0][2] == queued[2] and new.names() == ["j"]


def test_a_job_with_a_list_is_recognised_on_the_old_server(store):
    """It is saved packed and is unpacked there. When it never left the queue it must not be put back as well."""
    server = filled(1)
    server.add("list", picks=packed(["a", "b"]))
    before = list(server.queue)
    book, _outcome = take(store, Driver(server))
    server.queue = list(before)                                 # it is there after all
    assert Driver(server).run(PutBack(book)).left == 0 and server.queue == before


def nodes_of(server):
    return {name: rescue.read_node({name: info}, name) for name, info in server.classes.items()}


def test_which_values_are_packed():
    nodes = nodes_of(FakeComfy())

    def prompt(more=None, kind="Sampler", **inputs):
        return {"9": {"class_type": kind, "inputs": inputs}, "10": {"class_type": "Sampler", "inputs": more or {}}}
    # Links stay links, also one to a node that is not there at an input that is not known.
    for same in (prompt(src=["10", 0]), prompt(src=["10", 0.0]), prompt(old=["77", 0]), prompt(x=1, picks="a"),
                 prompt(old=["a", "b"]),                                     # unknown input: never unpacked
                 prompt({"picks": ["a", "b"]}, src=5)):                      # a node the outputs do not need
        assert rescue.sendable(same, ["9"], nodes) == same
    linked = prompt({"picks": ["a", "b"]}, src=["10", 0])
    assert rescue.sendable(linked, ["9"], nodes)["10"]["inputs"] == {"picks": packed(["a", "b"])}
    assert linked["10"]["inputs"] == {"picks": ["a", "b"]}                   # the server's own is not changed
    # Not clear: a "link" to nothing that was a value, and names that the server makes up while it checks.
    for odd in (prompt(picks=["77", 0]), prompt(kind="Dynamic", mode=["a", "b"]),
                prompt(kind="Dynamic", **{"mode.x": ["a", "b"]}),
                prompt({"picks": ["a", "b"]}, kind="Dynamic", **{"mode.x": ["10", 0]})):
        assert rescue.sendable(odd, ["9"], nodes) is None
    fine = prompt(kind="Dynamic", mode="x", **{"mode.x": ["10", 0]})
    assert rescue.sendable(fine, ["9"], nodes) == fine
    circle = prompt({"src": ["9", 0], "picks": ["a"]}, src=["10", 0])
    assert rescue.sendable(circle, ["9"], nodes)["10"]["inputs"]["picks"] == packed(["a"])


def test_a_value_that_is_not_clear_is_told_before_the_question(store):
    server = filled(1)
    server.add("odd", node="Dynamic", **{"mode.x": ["a", "b"]})
    asked = look(server)
    assert [reason for _i, reason in asked.skipped] == [SKIP_VALUE] and "different job" in asked.lost_lines()[0]
    book, outcome = take(store, Driver(server), asked=asked)
    assert outcome.stop_now and names_of(book) == ["j0"] and server.names() == ["odd"]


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
            assert extra.pop(rescue.MARK_KEY) and extra.pop("create_time") > old[3]["create_time"]
            assert extra == {k: v for k, v in old[3].items() if k != "create_time"}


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
    assert "1 job may have arrived" in book.old_server_ended()
    book.old_server_said("got prompt\nPrompt executed in 1\n")       # the new server: not counted
    assert book.old_server_ended() == "" and auto(book, Driver(FakeComfy())).text == "1 job queued again."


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
    assert driver.clock.now - 100 < 60 + 12 / 2 + 15 and "too long" in outcome.text
    assert server.names() == order[:8] and outcome.left == 4 and book.unsure == 0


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
# what the old server says at the end
# --------------------------------------------------------------------------
def test_a_job_that_arrives_when_nothing_is_left_to_send_is_reported_too(store):
    server = filled(1, running=False)
    asked = look(server)
    book, outcome = take(store, Driver(server, lambda n, r: server.work() if n == 0 else None), asked=asked)
    assert outcome.stop_now and outcome.left == 0 and outcome.text == ""
    book.old_server_said("got prompt\ngot pro")
    book.old_server_said("mpt")
    assert book.old_server_ended().startswith("2 jobs may have arrived") and store.open_books() == []
    assert book.old_server_ended() == ""


@pytest.mark.parametrize("feed", ["at once", "later"])
def test_what_happens_right_after_the_last_look_counts(store, feed):
    """The server has answered the last look, the flow does not know it yet, and the caller gives all output."""
    server = filled(1)
    book = store.new("p1", "x", "run1")
    server.said = ""
    looks, asked = [], look(server)

    def after(n, request):
        looks.append(request.path) if request.method == "GET" and request.path == "/queue" else None
        if len(looks) == 4 and request.path == "/queue":
            server.finish()
            server.add("late")
            if feed == "at once":
                book.old_server_said(server.said)
    driver = Driver(server, None, after)
    _book, outcome = take(store, driver, with_running=True, asked=asked, book=book)
    assert outcome.stop_now and len(looks) == 4        # so that was the last one
    if feed == "later":
        book.old_server_said(server.said)
    assert "1 job may have arrived" in book.old_server_ended()
    new = FakeComfy()
    outcome = auto(book, Driver(new))
    assert new.names() == ["j0"] and outcome.reasons == (rescue.WHY_RAN,)


def test_what_was_said_before_the_last_look_does_not_count(store):
    server = filled(2)
    book = store.new("p1", "x", "run1")
    added = []

    def before(n, request):
        if request.method == "POST" and not added:
            added.append(server.add("late"))
            server.finish()
            server.start()
        book.old_server_said(server.said)              # everything, from the start of the take-off
        server.said = ""
    _book, outcome = take(store, Driver(server, before), with_running=True, book=book)
    assert outcome.stop_now and book.old_server_ended() == ""
    new = FakeComfy()
    assert auto(book, Driver(new)).ok and new.names() == ["j0", "j1", "late"]


def test_the_running_job_is_left_to_the_user_when_the_caller_did_not_listen(store):
    for forgotten in (True, False):
        server = filled(1)
        book, _outcome = take(store, Driver(server), with_running=True)
        if not forgotten:
            assert book.old_server_ended(heard=False) == ""
        new = FakeComfy()
        outcome = send(book, Driver(new), auto=True, token=book.token, profile_id="p1")
        assert new.names() == ["j0"] and outcome.reasons == (rescue.WHY_UNSEEN,)
        book.discard()
    book, _outcome = take(store, Driver(filled(1)))
    book.old_server_said("got prompt\n")               # and what it did hear is still told
    assert "may have arrived" in send(book, Driver(FakeComfy()), auto=True, token=book.token, profile_id="p1").text


def test_the_end_does_not_count_while_a_flow_is_at_work(store):
    server = filled(1)
    book = store.new("p1", "x", "run1")
    book_ended = []
    driver = Driver(server, None, lambda n, r: book_ended.append(book.old_server_ended()))
    _book, outcome = take(store, driver, with_running=True, book=book)
    assert outcome.stop_now and set(book_ended) == {""}
    book.old_server_said("got prompt\nPrompt executed in 1\n")
    assert "1 job may" in book.old_server_ended() and book.reasons() == (rescue.WHY_RAN,)


def test_a_log_level_that_hides_the_jobs():
    shows = rescue.log_shows_jobs
    for argv in (["main.py"], ["main.py", "--port", "8188", "--listen"], ["main.py", "--verbose"],
                 ["main.py", "--verbose", "INFO", "--cpu"], ["main.py", "--verbose=DEBUG"],
                 ["main.py", "--verbose", "DETAIL"], ["main.py", "--verbose", "WARNING", "a file.log"],
                 ["main.py", "--output-directory", "ERROR"]):
        assert shows(argv), argv
    for argv in (["main.py", "--verbose", "WARNING"], ["main.py", "--cpu", "--verbose", "ERROR", "--port", "1"],
                 ["main.py", "--verbose=CRITICAL"], ["main.py", "--verb", "WARNING"], ["main.py", "--verbose", "x"],
                 ["main.py", "--verbose", "WARNING", "--verbose", "DEBUG", "file"], None, [], "main.py", [1]):
        assert not shows(argv), argv


@pytest.mark.parametrize("argv", [("main.py", "--verbose", "WARNING"), None])
def test_silence_is_no_proof_when_the_log_cannot_show_it(store, argv):
    server = filled(1, argv=argv)
    server.silent = True
    asked = look(server)
    assert asked.can_offer and "--verbose" in asked.log_note and look(filled(1)).log_note == ""
    book, outcome = take(store, Driver(server), with_running=True, asked=asked)
    assert outcome.stop_now and outcome.reasons == (rescue.WHY_UNSEEN,)
    server.said = ""
    server.finish()
    book.old_server_said(server.said)
    new = FakeComfy()
    outcome = auto(book, Driver(new))
    assert new.names() == ["j0"] and outcome.left == 1 and book.unsure == 1


# --------------------------------------------------------------------------
# ids that are used again
# --------------------------------------------------------------------------
ID = "0f0e0d0c-0b0a-4900-8807-060504030201"


@pytest.mark.parametrize("job_list", [True, False])
@pytest.mark.parametrize("count", [0, 6])
def test_an_earlier_run_under_the_same_id_is_no_proof(store, job_list, count):
    """A script sends its job under a fixed id. The job of its first run is in the history."""
    server = FakeComfy(job_list=job_list)
    server.add("first", job_id=ID)
    server.work()
    server.add("second", job_id=ID)
    for n in range(count):
        server.add(f"j{n}")
    order = server.names()
    book, outcome = take(store, Driver(server))
    assert outcome.stop_now and outcome.counts == {OFF: count + 1}
    new = FakeComfy()
    assert auto(book, Driver(new)).ok and new.names() == order


@pytest.mark.parametrize("job_list", [True, False])
def test_the_same_id_when_it_did_run(store, job_list):
    server = FakeComfy(job_list=job_list)
    server.add("first", job_id=ID)
    server.work()
    server.add("second", job_id=ID)
    for n in range(4):
        server.add(f"j{n}")
    _book, outcome = take(store, Driver(server, lambda n, r: server.work() if r.method == "POST" else None))
    assert outcome.stop_now and outcome.counts == {OFF: 4, GONE: 1} and server.finished == ["first", "second"]


def test_a_new_job_under_the_id_of_one_that_was_accepted_as_lost(store):
    """Found by the random stories: the job that was running at the question has finished, and a script has queued its
    next one under the same id. That one is not what the user was told about."""
    server = FakeComfy()
    server.add("first", job_id=ID)
    server.start()
    server.add("j0")
    asked = look(server)
    server.finish()
    server.add("second", job_id=ID, front=True)
    server.start()
    book, outcome = take(store, Driver(server), asked=asked)
    assert outcome.stop_now and names_of(book) == ["second", "j0"]

    server = FakeComfy()
    server.add("paid", job_id=ID, node="Paid")
    server.add("j0")
    asked = look(server)
    server.work()
    server.add("paid again", job_id=ID, node="Paid")
    _book, outcome = take(store, Driver(server), asked=asked)
    assert not outcome.stop_now and "cannot be saved" in outcome.text


def test_the_same_id_and_number_are_told_apart_by_the_time(store):
    server = FakeComfy()
    for name in ("first", "second"):
        server.number = 0
        server.add(name, job_id=ID)
        server.work() if name == "first" else None
    book, outcome = take(store, Driver(server))
    assert outcome.counts == {OFF: 1} and names_of(book) == ["second"]


def test_another_job_under_the_id_of_one_that_was_taken_off(store):
    """It is not mistaken for the saved one: both are on the server in the end."""
    server = FakeComfy()
    server.add("first", job_id=ID)
    server.add("j0")
    done = []

    def before(n, request):
        if request.path == "/queue" and request.method == "GET" and not server.queue and not done:
            done.append(server.add("second", job_id=ID))
    _book, outcome = take(store, Driver(server, before))
    assert not outcome.stop_now and "has changed" in outcome.text and outcome.left == 0
    assert sorted(server.names()) == ["first", "j0", "second"]


def test_a_sent_job_is_only_found_by_its_mark(store):
    """Its answer is lost, it never arrived, and an earlier run with its id is in the new server's history."""
    server = FakeComfy()
    server.add("j", job_id=ID)
    book, _outcome = take(store, Driver(server))
    new = FakeComfy()
    new.add("earlier", job_id=ID)
    new.work()
    outcome = auto(book, Driver(new, lambda n, r: "dropped" if r.path == "/prompt" else None))
    assert outcome.left == 1 and outcome.reasons == (rescue.WHY_LOST,)


# --------------------------------------------------------------------------
# many jobs and slow servers
# --------------------------------------------------------------------------
def test_five_hundred_jobs_on_a_slow_server(store):
    server = filled(500)
    order = server.names()
    driver = Driver(server, slow=0.1)
    asked = driver.run(LookFirst(clock=driver.clock))
    assert asked.can_offer
    begin = driver.clock.now
    book, outcome = take(store, driver, asked=asked)
    assert outcome.stop_now and outcome.left == 500 and driver.clock.now - begin < 5
    outcome = driver.run(PutBack(book, clock=driver.clock))
    assert outcome.left == 0 and server.names() == order


@pytest.mark.parametrize("job_list, slow", [(False, 0.1), (True, 1.0)])
def test_a_server_that_is_too_slow_is_refused_before_anything_is_removed(store, job_list, slow):
    server = filled(300, job_list=job_list)
    before = list(server.queue)
    driver = Driver(server, slow=slow)
    found = driver.run(LookFirst(clock=driver.clock))
    assert "too slowly" in found.refused and "300 jobs" in found.refused
    book, outcome = take(store, driver, asked=look(server))            # it was fast enough at the question
    assert "too slowly" in outcome.text and server.queue == before and files(store) == []
    assert not [r for r in driver.requests if r.method == "POST"]


def test_a_few_jobs_may_take_their_time(store):
    server = filled(3, job_list=False)
    assert take(store, Driver(server, slow=2.0), asked=look(server))[1].stop_now


@pytest.mark.parametrize("job_list", [True, False])
def test_a_server_that_becomes_slow_gets_its_jobs_back(store, job_list):
    """It looks up what it can, writes that down, and the put back goes on from there."""
    server = filled(400, job_list=job_list)
    order = server.names()
    asked, driver = look(server), Driver(server)

    def before(n, request):
        if request.method == "POST" and request.path == "/queue":
            driver.slow = 0.2
            flow.cancel() if job_list else None
    driver.before = before
    flow = TakeOff(store, store.new("p1", "x", "run1"), asked, False, clock=driver.clock)
    outcome = driver.run(flow)
    assert not outcome.stop_now and outcome.left == 0 and server.names() == order and files(store) == []
    assert driver.clock.now - 100 < rescue.TAKE_OFF_SECONDS + rescue.PUT_BACK_SECONDS + 400 * rescue.PER_JOB_SECONDS
    if not job_list:
        looked = [r.path for r in driver.requests if r.path.startswith("/history/")]
        assert len(looked) < 410                                        # hardly any was looked up twice


def test_what_is_known_is_written_before_it_is_too_late(store):
    server = filled(20, job_list=False)
    asked, driver = look(server), Driver(server)

    def before(n, request):
        looked = [r for r in driver.requests if r.path.startswith("/history/")]
        if len(looked) > 10:
            driver.server = None
    driver.before = before
    book, outcome = take(store, driver, asked=asked)
    assert outcome.left == 20 and outcome.counts[OFF] >= 9 and book.unsure == 20 - outcome.counts[OFF]
    assert reload(store).books[0].counts() == outcome.counts


def test_the_list_of_ended_jobs_is_only_used_when_it_is_understood():
    good = {"jobs": [{"id": "a", "status": "completed", "priority": 3, "create_time": 5},
                     {"id": "b", "status": "failed", "priority": 0.5}, {"id": "c", "status": "pending", "priority": 9},
                     {"id": "d", "status": "in_progress", "priority": 9}], "pagination": {"has_more": False}}
    assert rescue._ended_jobs(good) == {"a": (3, 5), "b": (0.5, None)}
    for bad in (None, [], {}, {"jobs": []}, {**good, "pagination": {"has_more": True}}, {**good, "pagination": {}},
                *({**good, "jobs": [job]} for job in ("x", {}, {"id": "a", "status": "completed"},
                                                      {"id": 1, "status": "completed", "priority": 1},
                                                      {"id": "a", "priority": 1}))):
        assert rescue._ended_jobs(bad) is None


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
    assert outcome.reasons == (rescue.WHY_UNCHECKED,)                    # the launcher has not closed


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


def steps_of(driver, flow):
    """Runs a flow one request at a time."""
    steps, value = flow.run(), None
    while True:
        try:
            step = steps.send(value)
        except StopIteration as stop:
            return stop.value
        value = driver.answer(step) if isinstance(step, rescue.Request) else None
        if value:
            yield


def together(*runs):
    results, live = {}, dict(enumerate(runs))
    while live:
        for n, steps in list(live.items()):
            try:
                next(steps)
            except StopIteration as stop:
                results[n] = stop.value
                del live[n]
    return [results[n] for n in range(len(runs))]


def test_two_put_backs_at_once_and_one_after_the_other(store):
    server = filled(3)
    order = server.names()
    book, _outcome = take(store, Driver(server))
    driver = Driver(server)
    first, second = together(*(steps_of(driver, PutBack(book, clock=driver.clock)) for _ in range(2)))
    assert server.names() == order and first.left == 0 and "worked on already" in second.text
    assert "nothing to put back" in driver.run(PutBack(book)).text and server.names() == order


def test_no_flow_touches_a_book_that_another_one_works_on(store):
    """Every flow is started at every step of every other one."""
    def others(book, server, asked):
        yield TakeOff(store, book, asked, False)
        yield PutBack(book)
        yield Send(book, "run2", auto=True, token=book.token, profile_id="p1")
        yield Send(book, "run2", with_unsure=True)

    for kind in ("take", "put back", "send"):
        old, new = filled(3), FakeComfy()
        order, asked = old.names(), look(old)
        book = store.new("p1", "x", "run1")
        checks = []

        def before(n, request):
            flags = book.busy, book.ready, book.auto, book._listening, [j.state for j in book.jobs]
            for flow in others(book, old, asked):
                quiet = Driver(old)
                outcome = quiet.run(flow)
                assert not outcome.ok and not outcome.stop_now and quiet.requests == []
                assert flags == (book.busy, book.ready, book.auto, book._listening, [j.state for j in book.jobs])
            checks.append(n)
        driver = Driver(old, before if kind == "take" else None)
        assert driver.run(TakeOff(store, book, asked, False, clock=driver.clock)).stop_now
        if kind == "put back":
            Driver(old, before).run(PutBack(book))
            assert old.names() == order
        else:
            auto(book, Driver(new, before if kind == "send" else None))
            assert new.names() == order and old.names() == []
        assert len(checks) > 3 and not book.busy


def test_a_book_is_for_one_take_off(store):
    server = filled(2)
    book, _outcome = take(store, Driver(server))
    server.add("new")
    _book, outcome = take(store, Driver(server), book=book)
    assert not outcome.stop_now and outcome.left == 2 and server.names() == ["new"] and book.ready


@pytest.mark.parametrize("at", range(8))
def test_a_put_back_that_is_dropped_leaves_nothing_to_be_sent_by_itself(store, at):
    server = filled(2)
    book, _outcome = take(store, Driver(server), with_running=True)

    def before(n, request):
        if n == at:
            raise Drop
    outcome = Driver(server, before).run(PutBack(book))
    assert not book.busy and not book.ready and not book.auto and not book.can_put_back
    if outcome is not None:
        assert at >= 3 and server.names() == ["j0", "j1"]
        return
    server.finish()                                    # it was never stopped
    new = FakeComfy()
    assert auto(book, Driver(new)).left == len(book.left) and new.queue == []
    send(book, Driver(server), run="run1")             # "Queue again"
    server.drain()
    assert len(server.finished) == len(set(server.finished))
    assert set(server.finished) | set(names_of(book)) == {"r", "j0", "j1"}


def test_putting_back_is_not_counted_as_late_arrivals(store):
    server = filled(3)
    book, _outcome = take(store, Driver(server))
    server.said = ""

    def before(n, request):
        book.old_server_said(server.said)
        server.said = ""
        if request.path == "/prompt" and name_of([0, 0, request.body["prompt"]]) == "j2":
            return Answer(400, {"error": {"type": "x"}})
    outcome = Driver(server, before).run(PutBack(book))
    book.old_server_said(server.said)
    assert outcome.left == 1 and book.old_server_ended() == ""
    assert send(book, Driver(server), run="run1").text == "1 job queued again."


def test_nothing_is_queued_on_a_server_that_is_being_stopped(store):
    server = filled(2)
    book, _outcome = take(store, Driver(server))
    outcome = send(book, Driver(server), run="run1")
    assert outcome.left == 2 and "being restarted" in outcome.text and server.queue == [] and book.ready
    book.old_server_ended()
    driver = Driver(FakeComfy())
    assert "nothing to put back" in driver.run(PutBack(book)).text and driver.requests == []


# --------------------------------------------------------------------------
# sending
# --------------------------------------------------------------------------
@pytest.mark.parametrize("fault", [None, "after", "error after"])
@pytest.mark.parametrize("ran", [False, True])
def test_outputs_that_the_server_leaves_out_are_told(store, fault, ran):
    server = filled(1)
    server.add("two outputs", second="Extra")
    book, _outcome = take(store, Driver(server))
    new = FakeComfy()
    new.invalid = {"Extra"}

    def before(n, request):
        if request.path == "/prompt":
            return fault
        new.drain() if ran else None
    outcome = auto(book, Driver(new, before))
    assert not outcome.ok and outcome.partial == 1 and outcome.left == 0 and files(store) == []
    assert outcome.text == "2 jobs queued again. 1 job was queued without some outputs."
    assert outcome.reasons == ("The server left out some outputs" + (
        ": Extra (value_not_in_list)." if fault is None else "."),)
    new.drain()
    assert new.finished == ["j0", "two outputs"]


def test_outputs_that_are_left_out_when_the_jobs_are_put_back(store):
    server = filled(1)
    server.add("two outputs", second="Extra")
    book, _outcome = take(store, Driver(server))
    server.invalid = {"Extra"}
    outcome = Driver(server).run(PutBack(book))
    assert outcome.partial == 1 and "1 job was queued without some outputs." in outcome.text
    assert outcome.reasons == ("The server left out some outputs: Extra (value_not_in_list).",)


def test_a_complaint_about_an_output_that_the_job_never_had_is_no_loss():
    """Older versions do not know partial_execution_targets and check every output again."""
    def errors(*outputs):
        return {"node_errors": {"5": {"errors": [], "class_type": "X", "dependent_outputs": list(outputs)}}}
    assert not rescue._outputs_lost(errors("10"), ["9"]) and not rescue._outputs_lost({"node_errors": {}}, ["9"])
    for data in (errors("9", "10"), errors(), {"node_errors": {"5": None}}, {"node_errors": ["?"]}):
        assert rescue._outputs_lost(data, ["9"])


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


def test_sending_that_is_dropped_is_not_taken_up_by_itself(store):
    book, _outcome = take(store, Driver(filled(2)), with_running=True)
    book.old_server_ended()
    new = FakeComfy()

    def before(n, request):
        raise Drop
    assert auto(book, Driver(new, before)) is None and not book.busy and not book.ready
    assert auto(book, Driver(new)).left == 3 and new.queue == [] and book.unsure == 1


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
    loaded.set(loaded.jobs[0], GONE)                   # the next write replaces the damaged line
    again, = reload(store).open_books()
    assert again.unsure == 2 == len(again.left) and rescue.WHY_DAMAGED in again.reasons()


def test_a_damaged_file_that_cannot_be_written_is_not_used(store, monkeypatch):
    path = saved_book(store).path
    data = bytearray(path.read_bytes())
    data[-4] ^= 1
    path.write_bytes(bytes(data))

    def full(self, data):
        raise rescue.StoreError("full")
    with monkeypatch.context() as m:
        m.setattr(Book, "_append", full)
        again = reload(store)
    assert again.books == [] and "cannot be used" in again.problems[0] and path.read_bytes() == bytes(data)


def test_a_number_that_is_too_large_for_a_float(store):
    path = saved_book(store, 1).path
    lines = path.read_bytes().split(b"\n")
    record = rescue._record(lines[1])
    path.write_bytes(lines[0] + b"\n" + rescue._line({**record, "number": 10 ** 400}))
    again = reload(store)
    assert again.books == [] and "damaged" in again.problems[0]
    with pytest.raises(Refused):
        rescue.read_queue({"queue_running": [], "queue_pending": [[10 ** 400] + GOOD[1:]]})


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
        self.old = self.server = FakeComfy(own_ids=self.random.random() < 0.3, items=self.random.choice((5, 6)),
                                           job_list=self.random.random() < 0.6)
        if self.random.random() < 0.25:
            self.server.silent, self.server.argv = True, self.random.choice((None, ["main.py", "--verbose", "ERROR"]))
        self.slow = self.random.choice((0.0, 0.0, 0.3, 4.0, 15.0))
        self.book = None
        self.fed = 0                           # how much of the old server's output the book has got
        self.truth: dict[str, dict] = {}       # name -> the prompt as the server queued it first
        self.faults = self.random.choice((0.0, 0.05, 0.3))
        self.pace = self.random.choice((0.0, 0.2, 0.6))
        self.crash = self.random.random() < 0.4
        self.serial = 0
        self.savable: dict[str, str] = {}      # name -> id
        self.cancelled: set[str] = set()       # by the user, in the browser
        self.finished: list[str] = []
        self.calm = False
        self.drops = False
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
        elif kind < 0.22:
            self.server.add("merge-" + name, front=front, extra=MERGE)
        elif kind < 0.27:
            self.server.add("odd-" + name, front=front, node="Dynamic", **{"mode.x": ["a", "b"]})
        else:
            options = {}
            if self.random.random() < 0.3:
                options["picks"] = packed(self.random.choice((["a", "b"], [], ["a", 1, "c"], [2, 3])))
            if self.random.random() < 0.2:
                options["second"] = "Extra"
            used = [i[1] for i in self.server.done]
            waiting = {i[1] for i in self.server.queue + self.server.running}
            if used and self.random.random() < 0.5 and used[-1] not in waiting | set(self.savable.values()):
                options["job_id"] = used[-1]              # a program that uses its id again
            if "job_id" in options:
                options.pop("picks", None)
            self.savable[name] = self.server.add(name, front=front, **options)
            self.truth[name] = copy.deepcopy(next(i[2] for i in self.server.queue if name_of(i) == name))

    def feed(self):
        if self.book is not None and self.server is self.old:
            self.book.old_server_said(self.old.said[self.fed:])
            self.fed = len(self.old.said)

    def after(self, n, request):
        """Between the server's answer and the moment the flow gets it."""
        if not self.calm and self.random.random() < self.pace / 4:
            self.random.choice((self.server.start, self.server.finish, self.server.work, self.add))()
        if self.random.random() < 0.7:
            self.feed()

    def intrude(self):
        """Another flow on the book that is being worked on."""
        book, quiet = self.book, Driver(self.server)
        flags = book.busy, book.ready, book.auto, book._listening
        flow = self.random.choice((PutBack(book), Send(book, "run2", with_unsure=True), Send(
            book, "run2", auto=True, token=book.token, profile_id="p1"), TakeOff(self.store, book, Look(), True)))
        assert not quiet.run(flow).ok and not quiet.requests
        assert flags == (book.busy, book.ready, book.auto, book._listening), "flags of a running flow"

    def before(self, n, request):
        if self.calm:
            return None
        r = self.random
        if self.book is not None and self.book.busy and r.random() < 0.1:
            self.intrude()
        if self.drops and r.random() < 0.1:
            raise Drop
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
        # The user was told that these are lost.
        self.accepted = {name_of(i) for i in self.server.running + self.server.queue
                         if i in self.server.running or i[1] in dict(asked.skipped)}
        driver = Driver(self.server, self.before, self.after, self.slow)
        self.excused: set[str] = set()
        run = "run1"
        try:
            book = self.book = self.store.new("p1", "x", "run1")
            self.fed = r.choice((0, len(self.old.said)))       # it also gets what was said before the take-off
            outcome = driver.run(TakeOff(self.store, book, asked, with_running, clock=driver.clock))
            assert driver.clock.now - 100 < 45 + 60 + 0.5 * len(book.jobs) + 50
            if outcome.stop_now and r.random() < 0.2:
                self.drops = r.random() < 0.5
                driver = Driver(self.server, self.before, self.after, self.slow)
                outcome = driver.run(PutBack(book, clock=driver.clock))
                self.feed()
                assert outcome is None or not outcome.ok
                assert book.old_server_ended() == "" and not book.auto
                assert auto(book, Driver(self.server)).text and not book.busy
            elif outcome.stop_now:
                self.stop(book, r.random() < 0.3)
                run = "run2"
                driver = Driver(self.server, self.before, self.after, self.slow)
                waiting = [j.prompt["9"]["inputs"]["name"] for j in sorted(
                    book.left, key=lambda j: (j.state != RUNNING, *j.order))]
                outcome = auto(book, driver)
                self.check_order(waiting)
                there = self.server.done + self.server.queue + self.server.running
                sure = {j.prompt["9"]["inputs"]["name"] for j in book.jobs if j.state == rescue.QUEUED}
                cut = {name_of(i) for i in there if len(i[4]) < len(self.wanted(name_of(i)))}
                away = {n for n in self.cancelled & sure if len(self.wanted(n)) > 1}     # nobody can see it now
                assert len(cut & sure) <= outcome.partial <= len(cut & sure | away), "a lost output was not told"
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

    def wanted(self, name):
        return ["9", "10"] if self.truth.get(name, {}).get("10", {}).get("class_type") == "Extra" else ["9"]

    def stop(self, book, more):
        """Every job that was taken off is safely in the file at this moment."""
        old = self.server
        on_disk = {j.id for b in reload(self.store).books for j in b.jobs}
        assert {j.id for j in book.left} <= on_disk
        here = {name_of(i) for i in old.queue}
        # What is still there came after the last look, and that is told, unless the log cannot show it.
        late = set(old.names_since_look)
        self.excused = {name for name in self.savable if name in here and name not in self.cancelled}
        assert self.excused <= late, "still on the server"
        names = {j.prompt["9"]["inputs"]["name"] for j in book.left}
        for name in map(name_of, old.running):        # and what ends with the server was accepted
            assert (name in names or name in self.accepted or name in self.savable
                    or name.split("-")[0] in ("render", "merge") or name in late), "it started unseen"
            if name not in names and name in self.savable and name not in self.accepted:
                self.excused.add(name)                # it came and started after the last look
        if more:                                      # the server goes on for a moment before it ends
            if self.random.random() < 0.5:
                name = f"last{self.serial}"
                self.savable[name] = old.add(name)
                self.truth[name] = {}
                self.excused.add(name)
            old.finish()
        self.feed()
        silent = self.old.silent
        self.end_server()
        self.gone = []
        text = book.old_server_ended()
        late = int(text.split()[0]) if text else 0
        assert silent or late >= len(self.excused), "a late arrival was not told"
        assert not silent or not [j for j in book.jobs if j.state == RUNNING]

    def end_server(self):
        self.finished += self.server.finished
        # What was running or waiting on it is gone, unless a file has it.
        self.gone = [name_of(i) for i in self.server.queue + self.server.running]
        self.server = FakeComfy(own_ids=self.server.own_ids, items=self.server.items, job_list=self.server.job_list)
        self.server.invalid = {"Extra"} if self.random.random() < 0.3 else set()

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
        for item in self.server.done:
            assert item[2] == self.truth.get(name_of(item), item[2]) or not self.truth[name_of(item)], "not the same"
        missing = (set(self.savable) - set(finished) - kept - self.cancelled - self.excused
                   - self.accepted - set(self.gone))
        assert not missing, "lost"
        for book in self.store.open_books():
            assert all(j.state == UNSURE and j.why for j in book.left)   # and it says why
            assert not book.ready and not book.auto and not book.busy


@pytest.mark.parametrize("block", range(10))
def test_random_stories(tmp_path, block):
    for seed in range(block * 80, block * 80 + 80):
        folder = tmp_path / str(seed)
        folder.mkdir()
        try:
            World(seed, folder).story()
        except AssertionError as exc:
            raise AssertionError(f"seed {seed}: {exc}") from exc
