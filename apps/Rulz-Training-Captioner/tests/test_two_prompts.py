"""Two prompts in one run (2.13.0): the engine asks twice about every image and saves one caption, or none.

Most tests talk over HTTP to a server on 127.0.0.1: tests/pretend_llama_server.py as a program of its own (it answers
with the user text and a full stop, and can die at a given request), or `Model`, which answers what the test tells it
to and keeps every request as it arrived."""
import base64
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import requests
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage

from captioner import backend, check, config, jobs, placeholders, rulz_job as rj

import test_jobs

PRETEND = Path(__file__).with_name("pretend_llama_server.py")
S = dict(config.DEFAULT_SETTINGS, max_image_side=64)
REFINE = {"system": "", "user": "Better: {previous}", "mode": "refine"}


def join(order="first", user="Second", system=""):
    return {"system": system, "user": user, "mode": "join", "order": order}


@pytest.fixture(autouse=True)
def _quick_retries(monkeypatch):
    monkeypatch.setattr(backend, "retry_delay", lambda attempt, retry_after=None: 0.02)


def _image(path, shade=90):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = QImage(40, 30, QImage.Format_RGB32)
    img.fill(QColor(shade, 90, 40))
    assert img.save(str(path))
    return str(path)


# ------------------------------------------------------------------ the servers
class Model:
    """A server whose answers are the test's. `answer(n, user)` (n counts from 1) gives a reply text, a
    (text, finish_reason) pair or an HTTP status. `raw` and `keys` keep each request's body and API key."""

    def __init__(self, answer):
        self.raw, self.keys, lock = [], [], threading.Lock()
        model = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                with lock:
                    model.raw.append(raw)
                    model.keys.append(self.headers.get("Authorization"))
                    n = len(model.raw)
                got = answer(n, _user(json.loads(raw)))
                text, finish = got if isinstance(got, tuple) else (got, "stop")
                body = {"choices": [{"message": {"content": text}, "finish_reason": finish}]}
                out = json.dumps(body if not isinstance(text, int) else {"error": "no"}).encode()
                self.send_response(text if isinstance(text, int) else 200)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def ep(self, slots=1):
        return {"url": f"http://127.0.0.1:{self.http.server_port}/v1", "model": "default", "slots": slots, "name": "m"}

    @property
    def bodies(self):
        return [json.loads(r) for r in self.raw]

    @property
    def users(self):
        return [_user(b) for b in self.bodies]


def _user(body):
    return next(p["text"] for p in body["messages"][-1]["content"] if p["type"] == "text")


def _system(body):
    return next((m["content"] for m in body["messages"] if m["role"] == "system"), None)


@pytest.fixture
def model():
    made = []

    def make(answer):
        made.append(Model(answer))
        return made[-1]
    yield make
    for m in made:
        m.http.shutdown()
        m.http.server_close()


@pytest.fixture
def pretend(tmp_path):
    """Starts tests/pretend_llama_server.py and gives its endpoint. All of a test share one log."""
    log, procs = tmp_path / "requests.jsonl", []

    def start(name="p", slots=1, **env):
        port = rj.free_port()
        p = subprocess.Popen([sys.executable, str(PRETEND), "--port", str(port)], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, env={**os.environ, "PRETEND_LOG": str(log),
                                                             **{"PRETEND_" + k: str(v) for k, v in env.items()}})
        procs.append(p)
        end = time.monotonic() + 30
        with backend.local_session() as http:
            while True:
                try:
                    if http.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                assert time.monotonic() < end and p.poll() is None, "the pretend server did not start"
                time.sleep(0.05)
        start.procs[name] = p
        return {"url": f"http://127.0.0.1:{port}/v1", "model": "default", "slots": slots, "name": name}
    start.procs = {}
    start.asked = lambda: [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    yield start
    for p in procs:
        p.kill()
        p.wait(10)


class Job:
    """One run of the engine and everything it said."""

    def __init__(self):
        self.eng, self.done = backend.CaptionEngine(), threading.Event()
        self.started, self.requeued, self.captions, self.failed, self.warned = [], [], [], [], []
        self.progress = []
        on = Qt.DirectConnection
        self.eng.started.connect(lambda p: self.started.append(p), on)
        self.eng.requeued.connect(lambda p: self.requeued.append(p), on)
        self.eng.captioned.connect(lambda p, t: self.captions.append((p, t)), on)
        self.eng.failed.connect(lambda p, e: self.failed.append((p, e)), on)
        self.eng.warning.connect(lambda p, m: self.warned.append((p, m)), on)
        self.eng.progress.connect(lambda d, t: self.progress.append((d, t)), on)
        self.eng.finished.connect(self.done.set, on)

    def run(self, paths, eps, system="", user="First", **s):
        self.eng.start(paths, eps if isinstance(eps, list) else [eps], system, user, dict(S, **s))
        return self.wait()

    def wait(self):
        assert self.done.wait(30), "the job did not end"
        for t in self.eng._threads:
            t.join(5)
        assert self.eng.in_flight == 0 and self.eng._held == 0 and not self.eng.active
        return self


# ------------------------------------------------------------------ {previous}
def test_the_tokens_and_the_hint_of_the_normal_prompts_are_as_before():
    assert placeholders.TOKENS == ("{folder}", "{filename}", "{trigger}")
    assert placeholders.HINT == "Placeholders: {folder} {filename} {trigger}"
    assert placeholders.fill("{previous} {trigger}", "C:/d/a.png", "ohwx") == "{previous} ohwx"
    assert not placeholders.has_placeholder("{previous}")


def test_has_and_fill_previous():
    assert placeholders.PREVIOUS == "{previous}"
    assert placeholders.has_previous("x {previous}") and not placeholders.has_previous("{Previous} {trigger}")
    assert not placeholders.has_previous("") and not placeholders.has_previous(None)
    def fill(text, reply):
        return placeholders.fill(text, "C:/d/a.png", "ohwx", previous=reply)
    assert fill("a {previous} b {previous}", "[{previous}]") == "a [{previous}] b [{previous}]"
    assert fill("{trigger} {previous}", r"\1 {trigger}") == r"ohwx \1 {trigger}"
    assert fill("", "x") == "" and fill(None, "x") is None


@pytest.mark.parametrize("path,trigger,template,want", [
    ("C:/d/red_dress/a_1.png", "ohwx", "{folder}|{filename}|{trigger}|{previous}",
     "red dress|a 1|ohwx|{trigger} {previous}"),
    ("C:/d/{previous}/{previous}.png", "ohwx", "{folder}|{filename}|{previous}",
     "{previous}|{previous}|{trigger} {previous}"),
    ("C:/d/x/a.png", "{previous}", "{trigger}|{previous}", "{previous}|{trigger} {previous}"),
])
def test_fill_with_previous_replaces_everything_in_one_pass(path, trigger, template, want):
    assert placeholders.fill(template, path, trigger, previous="{trigger} {previous}") == want


# ------------------------------------------------------------------ joining
@pytest.mark.parametrize("first,second,want", [
    ("cat, mat", "red, blue", "cat, mat, red, blue"),
    ("cat, mat", "A cat sits.", "cat, mat. A cat sits."),
    ("A cat sits.", "cat, mat", "A cat sits. cat, mat"),
    ("A cat sits.", "It sleeps.", "A cat sits. It sleeps."),
    ("Look!", "cat", "Look! cat"),
    ("Is it?", "Yes", "Is it? Yes"),
    ("cat, mat, ,  ", "red", "cat, mat, red"),
    ("A cat sits. ,", "Red", "A cat sits. Red"),
    ("cat", "Élan", "cat. Élan"),
    ("cat", "1girl", "cat, 1girl"),
    ("one\n\ntwo", "three\nfour", "one two, three four"),
])
def test_join_replies(first, second, want):
    assert backend.join_replies(first, second) == want


# ------------------------------------------------------------------ one caption from two requests
def test_refine_saves_the_second_reply_with_prefix_and_suffix_once(tmp_path, model):
    p = _image(tmp_path / "red_dress" / "a_1.png")
    m = model(lambda n, user: "<think>hm</think> A  cat\non a mat. " if n == 1 else " A red\ncat. ")
    second = {"system": "Fix {folder} {previous}", "user": "{trigger}/{filename}: {previous}", "mode": "refine"}
    j = Job().run([p], m.ep(), "Sys {trigger}", "First {filename}", trigger="ohwx", prefix="{trigger}, ",
                  suffix=" [{folder}]", second=second)
    assert j.captions == [(p, "ohwx, A red cat. [red dress]")]
    assert [_system(b) for b in m.bodies] == ["Sys ohwx", "Fix red dress A cat on a mat."]
    assert m.users == ["First a 1", "ohwx/a 1: A cat on a mat."]  # the first reply cleaned, without prefix and suffix
    assert j.started == [p] and j.progress == [(0, 1), (1, 1)] and not j.failed and not j.warned


@pytest.mark.parametrize("order,want", [("first", "P cat, mat. A cat sits. S"), ("second", "P A cat sits. cat, mat, S"),
                                        (None, "P cat, mat. A cat sits. S")])
def test_join_keeps_both_in_the_chosen_order_and_asks_the_first_prompt_first(tmp_path, model, order, want):
    p = _image(tmp_path / "a.png")
    m = model(lambda n, user: {1: "cat, mat,", 2: "A cat\nsits."}[n])
    second = join(order)
    if order is None:
        del second["order"]
    j = Job().run([p], m.ep(), prefix="P ", suffix=" S", second=second)
    assert j.captions == [(p, want)] and m.users == ["First", "Second"]


def test_without_one_line_a_refined_caption_keeps_its_lines_and_a_join_is_still_one_line(tmp_path, model):
    p = _image(tmp_path / "a.png")
    m = model(lambda n, user: "one\ntwo" if n % 2 else "Three\nfour")
    assert Job().run([p], m.ep(), single_line=False, second=REFINE).captions == [(p, "Three\nfour")]
    assert m.users[1] == "Better: one\ntwo"
    assert Job().run([p], m.ep(), single_line=False, second=join()).captions == [(p, "one two. Three four")]


def test_braces_in_the_first_reply_and_in_names_stay_as_written(tmp_path, model):
    p = _image(tmp_path / "{previous}" / "{previous}.png")
    m = model(lambda n, user: "a {trigger} {previous} \\1 {folder}" if n == 1 else user)
    second = {"system": "", "user": "{folder}|{filename}|{previous}|{trigger}", "mode": "refine"}
    j = Job().run([p], m.ep(), user="{previous} {folder}", trigger="ohwx", second=second)
    assert m.users[0] == "{previous} {previous}"  # not a placeholder of the first prompt
    assert j.captions == [(p, "{previous}|{previous}|a {trigger} {previous} \\1 {folder}|ohwx")]


def test_a_folders_own_prompt_replaces_the_first_prompt_only(tmp_path, model):
    from captioner import folder_settings
    p = _image(tmp_path / "own" / "a.png")
    folder = os.path.dirname(p)
    table = {folder_settings.key_of(folder): {"path": folder, "system": "own sys", "user": "own user", "trigger": "tok",
                                              "prefix": "{trigger}: "}}
    m = model(lambda n, user: f"reply {n}")
    second = {"system": "second sys {trigger}", "user": "second {previous}", "mode": "refine"}
    j = Job().run([p], m.ep(), "main sys", "main user", trigger="main", prefix="no ", folder_settings=table,
                  second=second)
    assert [(_system(b), _user(b)) for b in m.bodies] == [("own sys", "own user"), ("second sys tok", "second reply 1")]
    assert j.captions == [(p, "tok: reply 2")]


def test_both_requests_carry_the_same_picture_and_the_same_settings(tmp_path, model):
    p = _image(tmp_path / "a.png")
    m = model(lambda n, user: "a cat")
    Job().run([p], m.ep(), second=REFINE, api_key="k1", temperature=0.7, max_tokens=77, disable_thinking=False,
              thinking_budget=100)
    one, two = m.bodies
    assert one["messages"][-1]["content"][1] == two["messages"][-1]["content"][1]
    assert {k: v for k, v in one.items() if k != "messages"} == {k: v for k, v in two.items() if k != "messages"} == {
        "model": "default", "temperature": 0.7, "stream": False, "max_tokens": 177}
    assert m.keys == ["Bearer k1"] * 2


# ------------------------------------------------------------------ all or nothing
@pytest.mark.parametrize("second", [REFINE, join(), join("second")])
@pytest.mark.parametrize("which", ["First", "Second"])
@pytest.mark.parametrize("reply,why", [("  ", "empty caption"), ("<think>x</think>", "empty caption"),
                                       ("<think>never ends", "Ran out of tokens"), (400, "HTTP 400"),
                                       (500, "gave up after 4 attempts"), (("", "length"), "Ran out of tokens")])
def test_a_request_that_gives_no_caption_fails_the_image_and_names_the_prompt(tmp_path, model, second, which,
                                                                              reply, why):
    a, b = _image(tmp_path / "a.png"), _image(tmp_path / "b.png")
    m = model(lambda n, user: reply if user == f"{which.lower()} a" else "a cat")
    j = Job().run([a, b], m.ep(), user="first {filename}", prefix="P ", second=dict(second, user="second {filename}"))
    assert [p for p, _ in j.failed] == [a] and j.failed[0][1].startswith(f"{which} prompt: ") and why in j.failed[0][1]
    assert [p for p, _ in j.captions] == [b] and not j.warned
    assert j.started == [a, b] and j.progress == [(0, 2), (1, 2), (2, 2)]
    assert ("second a" in m.users) == (which == "Second")


def test_a_reply_of_commas_only_leaves_nothing_to_join(tmp_path, model):
    p = _image(tmp_path / "a.png")
    for bad, which in ((1, "First"), (2, "Second")):
        m = model(lambda n, user, bad=bad: " , ," if n == bad else "a cat")
        j = Job().run([p], m.ep(), second=join())
        assert not j.captions and j.failed == [(p, f"{which} prompt: Model returned an empty caption")]


@pytest.mark.parametrize("cut", [(1,), (2,), (1, 2), ()])
@pytest.mark.parametrize("second", [REFINE, join()])
def test_a_reply_cut_off_in_either_request_is_warned_about_once(tmp_path, model, cut, second):
    p = _image(tmp_path / "a.png")
    m = model(lambda n, user: ("a cat", "length" if n in cut else "stop"))
    j = Job().run([p], m.ep(), second=second)
    assert len(j.captions) == 1 and j.warned == ([(p, backend.CUT_OFF)] if cut else [])


def test_the_second_request_is_retried_like_the_first(tmp_path, model):
    p = _image(tmp_path / "a.png")
    m = model(lambda n, user: {1: 503, 2: "one", 3: 503, 4: 429, 5: "two"}[n])
    j = Job().run([p], m.ep(), second=REFINE)
    assert j.captions == [(p, "two")] and not j.failed and j.started == [p]
    assert m.users == ["First"] * 2 + ["Better: one"] * 3  # the first prompt is not asked again


def test_clips_and_revise_are_refused_for_that_image_and_nothing_is_sent(tmp_path, model, monkeypatch):
    clip, old, new = str(tmp_path / "c.mp4"), _image(tmp_path / "a.png"), _image(tmp_path / "b.png")
    monkeypatch.setattr(backend, "encode_clip", lambda *a: pytest.fail("a clip was cut into frames"))
    m = model(lambda n, user: f"reply {n}")
    j = Job().run([clip, old, new], m.ep(), revise_from={old: "a dog", new: ""}, second=REFINE)
    assert j.captions == [(new, "reply 2")] and j.started == [new] and len(m.raw) == 2
    assert [p for p, _ in j.failed] == [clip, old]
    assert "clip" in j.failed[0][1] and "Revise" in j.failed[1][1]
    assert j.progress[-1] == (3, 3)


@pytest.mark.parametrize("second", [{}, [], "Tags", {"system": "", "user": "x"}, dict(REFINE, mode="Refine"),
                                    dict(join(), order="last"), dict(REFINE, user=3)])
def test_a_second_prompt_that_is_not_one_starts_nothing(tmp_path, model, second):
    m, j = model(lambda n, user: "a cat"), Job()
    with pytest.raises(ValueError):
        j.eng.start([_image(tmp_path / "a.png")], [m.ep()], "", "u", dict(S, second=second))
    assert not j.eng.active and not m.raw and not j.progress


# ------------------------------------------------------------------ Stop
def test_stop_during_the_first_request_saves_nothing_and_sends_no_second_one(tmp_path, model):
    paths = [_image(tmp_path / f"{c}.png") for c in "abc"]
    j = Job()

    def answer(n, user):
        j.eng.cancel()
        assert j.eng.stopping and j.eng.in_flight == 1  # Stop waits for this one
        return "a cat"
    m = model(answer)
    j.run(paths, m.ep(), second=REFINE)
    assert m.users == ["First"] and not j.captions and not j.failed and not j.warned
    assert j.started == paths[:1] and j.eng.stop_reason == ""


def test_stop_between_the_two_requests_saves_nothing(tmp_path, model, monkeypatch):
    p, j, real, seen = _image(tmp_path / "a.png"), Job(), backend.clean_reply, []

    def clean(text, s):
        seen.append(j.eng.in_flight)
        j.eng.cancel()
        return real(text, s)
    monkeypatch.setattr(backend, "clean_reply", clean)
    m = model(lambda n, user: "a cat")
    j.run([p], m.ep(), second=join())
    assert m.users == ["First"] and seen == [0] and not j.captions and not j.failed


def test_stop_during_the_second_request_waits_for_it_and_keeps_the_whole_caption(tmp_path, model):
    paths, j = [_image(tmp_path / f"{c}.png") for c in "ab"], Job()

    def answer(n, user):
        if n == 2:
            j.eng.cancel()
            assert j.eng.in_flight == 1
        return f"reply {n}"
    m = model(answer)
    j.run(paths, m.ep(), second=join())
    assert j.captions == [(paths[0], "reply 1, reply 2")] and len(m.raw) == 2 and not j.failed  # as Stop does now


def test_stop_while_the_second_request_waits_to_be_retried_saves_nothing(tmp_path, model):
    p, j = _image(tmp_path / "a.png"), Job()

    def answer(n, user):
        if n == 2:
            j.eng.cancel()
            return 503
        return "a cat"
    m = model(answer)
    j.run([p], m.ep(), second=REFINE)
    assert len(m.raw) == 2 and not j.captions and not j.failed


def test_in_flight_counts_each_request_and_nothing_between_them(tmp_path, model, monkeypatch):
    p, j, real, during, between = _image(tmp_path / "a.png"), Job(), backend.clean_reply, [], []
    monkeypatch.setattr(backend, "clean_reply", lambda t, s: between.append(j.eng.in_flight) or real(t, s))
    m = model(lambda n, user: during.append(j.eng.in_flight) or "a cat")
    j.run([p, p], m.ep(), second=REFINE)
    assert during == [1] * 4 and between == [0] * 4


def test_two_slots_with_a_request_each(tmp_path, model):
    paths, j, most = [_image(tmp_path / f"{i}.png", i) for i in range(8)], Job(), []
    both = threading.Barrier(2)

    def answer(n, user):
        if n <= 2:
            both.wait(10)
            most.append(j.eng.in_flight)
            both.wait(10)
        return user
    m = model(answer)
    j.run(paths, m.ep(slots=2), user="{filename}", second=dict(REFINE, user="{filename} {previous}"))
    assert most == [2, 2] and len(m.raw) == 16
    assert sorted(j.captions) == [(p, f"{i} {i}") for i, p in enumerate(paths)]  # no image got another one's reply
    assert Counter(j.started) == Counter(paths) and sorted(j.progress) == [(i, 8) for i in range(9)]


# ------------------------------------------------------------------ a server that dies
def test_a_server_that_dies_at_the_second_request_hands_the_whole_image_to_the_other(tmp_path, pretend):
    paths = [_image(tmp_path / f"p{i}.png", i * 20) for i in range(5)]
    # a gets its first image to itself: b has nothing to do before a's server is gone
    a, b = pretend("a", DIE_AT=2), pretend("b")
    j = Job()
    real, hold = backend.request_with_retry, threading.Event()

    def request(ep, *args, **kw):
        if ep["name"] == "b":
            assert hold.wait(30)
        return real(ep, *args, **kw)
    j.eng.requeued.connect(lambda p: hold.set(), Qt.DirectConnection)
    mp = pytest.MonkeyPatch()
    mp.setattr(backend, "request_with_retry", request)
    try:
        j.run(paths, [a, b], user="ID={filename} one", second={"system": "", "user": "ID={filename} two: {previous}",
                                                               "mode": "refine"})
    finally:
        mp.undo()
    assert pretend.procs["a"].poll() is not None and pretend.procs["b"].poll() is None
    assert sorted(j.captions) == [(p, f"ID=p{i} two: ID=p{i} one..") for i, p in enumerate(paths)] and not j.failed
    lost = j.requeued
    assert len(lost) == 1 and Counter(j.started) == Counter(paths + lost)
    asked = {i: [r["user"].split()[1] for r in pretend.asked() if r["id"] == i] for i in (f"p{n}" for n in range(5))}
    # the lost image was asked both prompts again elsewhere, the others once each
    assert asked.pop(Path(lost[0]).stem) == ["one", "two:", "one", "two:"]
    assert all(v == ["one", "two:"] for v in asked.values())
    assert sorted(j.progress) == [(i, 5) for i in range(6)] and j.eng.stop_reason == ""
    assert [p for p, _ in j.warned] == [""] and "a stopped responding" in j.warned[0][1]


def test_the_only_server_dying_at_the_second_request_stops_the_job_and_saves_no_first_reply(tmp_path, pretend):
    paths = [_image(tmp_path / f"p{i}.png") for i in range(3)]
    j = Job().run(paths, pretend("a", DIE_AT=4), user="ID={filename}", second=join(user="ID={filename} two"))
    assert j.captions == [(paths[0], "ID=p0. ID=p0 two.")]
    assert not j.failed and not j.requeued and "No server is responding" in j.eng.stop_reason


def test_join_with_the_pretend_server(tmp_path, pretend):
    p = _image(tmp_path / "p0.png")
    ep = pretend("a", CUT="p0")
    j = Job().run([p], ep, user="ID={filename}", second=join("second", user="ID={filename} two"))
    assert j.captions == [(p, "ID=p0 two. ID=p0.")] and j.warned == [(p, backend.CUT_OFF)]


# ------------------------------------------------------------------ nothing changes without a second prompt
def test_without_a_second_prompt_the_request_and_the_caption_are_byte_for_byte_as_before(tmp_path, model):
    p = _image(tmp_path / "red_dress" / "a_1.png")
    m = model(lambda n, user: ("<think>x</think> A cat\n{previous} ", "length"))
    # the saved keys of the window, and None, are no second prompt
    for extra in ({}, {"second": None}, {"second_prompt": "Tags", "second_mode": "refine"}):
        j = Job().run([p], m.ep(), "Sys {folder}", "User {filename} {previous}", trigger="ohwx", prefix="{trigger}, ",
                      suffix=".", api_key="k", **extra)
        assert j.captions == [(p, "ohwx, A cat {previous}.")] and j.warned == [(p, backend.CUT_OFF)]
        assert j.started == [p] and j.progress == [(0, 1), (1, 1)]
    want = {"model": "default", "messages": [
        {"role": "system", "content": "Sys red dress"},
        {"role": "user", "content": [
            {"type": "text", "text": "User a 1 {previous}"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + backend.encode_image(p, 64)}}]}],
        "temperature": float(S["temperature"]), "stream": False, "max_tokens": int(S["max_tokens"]),
        "chat_template_kwargs": {"enable_thinking": False}}
    if not S["disable_thinking"]:
        want.pop("chat_template_kwargs")
        want["max_tokens"] += max(0, int(S["thinking_budget"]))
    assert m.raw == [json.dumps(want).encode()] * 3 and m.keys == ["Bearer k"] * 3
    assert base64.b64decode(backend.encode_image(p, 64))[:2] == b"\xff\xd8"


# ------------------------------------------------------------------ launcher workflows
SAVED = {"second_prompt": "Tags", "second_mode": "join_first",
         "second": {"system": "", "user": "ID={filename} SECOND {previous}", "mode": "join", "order": "first"}}


def test_a_launcher_job_asks_once_for_each_picture_whatever_the_settings_file_says(tmp_path, pretend, monkeypatch):
    """The step's own code from the settings file to the captions; only the start of the server is left out."""
    r = test_jobs.plain(tmp_path, 3, settings=SAVED)
    monkeypatch.setattr(config, "SETTINGS_FILE", str(r.data / "settings.json"))
    # as settings the app knows, the two saved ones do reach the engine
    monkeypatch.setattr(config, "DEFAULT_SETTINGS", {**config.DEFAULT_SETTINGS, "second_prompt": "", "second_mode": ""})
    given, real = [], backend.CaptionEngine.start
    monkeypatch.setattr(backend.CaptionEngine, "start", lambda self, paths, eps, system, user, s: (
        given.append(s), real(self, paths, eps, system, user, s))[1])
    ep = pretend("a")
    monkeypatch.setattr(jobs._Captions, "_server", lambda self: [ep])
    monkeypatch.setattr(rj, "_say", lambda event, **fields: True)
    r.out.mkdir()
    job = rj.Job(r.request, r.out, None)
    job.source = rj.Source(r.request)
    jobs.Caption().run(job)
    assert [x["id"] for x in pretend.asked()] == ["0001", "0002", "0003"]
    assert not any("SECOND" in x["user"] for x in pretend.asked())
    assert (r.out / "0001.txt").read_text(encoding="utf-8") == (
        "mira_v1, ID=0001 folder=2026-12-20-mira v1 trigger=mira_v1.")
    assert len(given) == 1 and "second" not in given[0] and given[0]["second_prompt"] == "Tags"


@test_jobs.win_only
def test_the_whole_launcher_program_asks_once_for_each_picture(tmp_path):
    r = test_jobs.plain(tmp_path, 3, settings=SAVED)
    assert r.finish() == 0, r.stderr()[-3000:]
    assert [x["id"] for x in r.asked()] == ["0001", "0002", "0003"]
    assert not any("SECOND" in x["user"] for x in r.asked())


# ------------------------------------------------------------------ joined answers and the caption check
@pytest.mark.parametrize("first, second, want", [
    ('A sign reads "Stop."', "Red paint", 'A sign reads "Stop." Red paint'), ("Tags:", "a, b", "Tags, a, b")])
def test_join_after_a_quote_or_a_colon(first, second, want):
    assert backend.join_replies(first, second) == want


@pytest.mark.parametrize("text, cut", [
    ("A dog runs across a park. The sun is low. dog, grass, collar", False),
    ("A dog runs across a park. The sun is low. 1dog, grass, collar", False),
    ("A dog runs across a park. The sun is low, and the", True),
    ('A dog runs across a park. The sun is low. "Stop, says', True),
    ("A dog runs across a park. The sun is", True)])
def test_a_tag_list_after_sentences_is_not_cut_off(text, cut):
    assert ("cut" in [code for code, _ in check.inspect(text)[0]]) == cut


@pytest.mark.parametrize("bad, why", [("I'm sorry, I can't identify people.", "refusal"),
                                      ("Sure, here are the tags: dog, park", "chat text")])
@pytest.mark.parametrize("which", [1, 2])
def test_a_refusal_or_chat_text_is_never_joined(tmp_path, model, bad, why, which):
    p = _image(tmp_path / "a.png")
    m = model(lambda n, user: bad if n == which else "Here is a dog in a park.")
    j = Job().run([p], m.ep(), second=join())
    assert not j.captions and len(j.failed) == 1
    assert why in j.failed[0][1] and j.failed[0][1].startswith(("First", "Second")[which - 1])
