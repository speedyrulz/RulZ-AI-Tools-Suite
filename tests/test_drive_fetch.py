"""A rental's download of a file that this app keeps in Google Drive (docs/drive-to-rentals-contract.md, section 3): the
address both sides take, the program on the instance (rulz_agent.FETCH_PROGRAM) against a Google that says no in every
way it knows, and rulz_files' fetch_signed, fetch_from_drive and fetch_zip against an instance that answers what it
likes. Loopback and temporary folders only."""
import contextlib
import io
import json
import re
import sys
import threading
import time
import traceback
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_agent as agent  # noqa: E402
import rulz_drive as rd  # noqa: E402
import rulz_files as files  # noqa: E402
from test_drive_google import drive as real_drive  # noqa: E402,F401
from test_drive_google import google, only_this_pc, put_file  # noqa: E402,F401
from test_vast_files import FakeRemote, ScriptedRemote, inst, run_agent, sha, subprocess_result  # noqa: E402,F401

CHUNK = 64 * 1024
COUNT = 13
BODY = bytes((i * 31 + 7) % 256 for i in range((COUNT - 1) * CHUNK + 123))
FID = "COPYIDcopyid_0-123456789"
GOOD = f"https://drive.usercontent.google.com/download?id={FID}&export=download&confirm=t"
DEST = "models/sent/0123456789ab/x.bin"
PAGE = b"<!DOCTYPE html><title>Google Drive - Quota exceeded</title>" * 50
HTML = {"Content-Type": "text/html; charset=utf-8"}


# ---------------------------------------------------------------- the address

BAD = [
    GOOD.replace("https", "http"), GOOD.replace("https", "HTTPS"), GOOD.replace(".com/", ".com:8443/"),
    GOOD.replace(".com/", ".com:80/"), GOOD.replace(".com/", ".com.evil.com/"), GOOD.replace("//drive", "//evil.drive"),
    GOOD.replace("drive.usercontent", "docs"), GOOD.replace("drive.usercontent.google.com", "drive.google.com"),
    GOOD.replace("//", "//user:pass@"), GOOD.replace("//drive", "//evil.com@drive"), GOOD + "#f", GOOD + "&x=1",
    GOOD.replace("/download", "/download/"), GOOD.replace("/download", "/uc"), GOOD.replace("/download", "//download"),
    GOOD.replace("/download", "/x/../download"), GOOD.replace("/download", "/%64ownload"),
    GOOD.replace("&confirm=t", ""), GOOD.replace("confirm=t", "confirm=x"), GOOD.replace("export=download&", ""),
    GOOD.replace("export=download", "export=view"), GOOD.replace(FID, "short"), GOOD.replace(FID, "a" * 201),
    GOOD.replace(FID, ""), GOOD.replace(FID, FID + "%2e"), GOOD.replace(FID, FID + "/x"), GOOD + "&id=other_file_id",
    GOOD.replace("?", f"?id={FID}&"), GOOD.replace(FID, "\u0430" * 20), GOOD + "\n", " " + GOOD, GOOD + "\r\nX: y", "",
    "https://drive.usercontent.google.com/download", f"http://127.0.0.1:80/download?id={FID}&export=download&confirm=t",
]


def test_the_pc_and_the_agent_take_the_same_addresses_and_only_the_one_form():
    program = agent.embedded(agent.FETCH_PROGRAM, "rulz_fetch_plain")
    assert program.ALLOW_LOOPBACK is False
    for url in (GOOD, GOOD.replace(".com/", ".com:443/"), rd.lent_address(FID)):
        assert program.lent_address_ok(url) and rd.lent_address_ok(url), url
    assert FID in rd.lent_address(FID)
    for url in BAD + [None, 5, b"x", ["x"]]:
        assert not program.lent_address_ok(url), url
        assert not rd.lent_address_ok(url), url
    for url in [GOOD, *BAD]:  # and the list for Hugging Face and Civitai has not grown, on either side
        assert not program.host_allowed(url) and not files.host_allowed(url), url


def test_file_fetch_refuses_look_alikes_without_repeating_them(inst, monkeypatch):  # noqa: F811
    monkeypatch.setattr(agent.subprocess, "Popen", lambda *a, **k: pytest.fail("started"))
    for url in BAD:
        config = json.dumps({"url": url, "size": 3, "sha256": "a" * 64}).encode()
        code, _, err = run_agent(FakeRemote(inst), "file-fetch", DEST, config=config)
        assert code == 1 and "[refused]" in err and FID not in err


# ---------------------------------------------------------------- the program on the instance


class Google:
    """Plays drive.usercontent.google.com: gives ranges of the body. say(number of the request, its Range header) ->
    None for the file, else (status, headers, body)."""

    def __init__(self, body=BODY, say=None, path=f"/download?id={FID}&export=download&confirm=t"):
        self.log, self.lock = [], threading.Lock()
        outer = self
        self.say = say or (lambda n, rng: None)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                with outer.lock:
                    outer.log.append((self.path, self.headers.get("Range")))
                    n = len(outer.log)
                answer = outer.say(n, self.headers.get("Range"))
                if answer is None:
                    a, b = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups())
                    answer = 206, {"Content-Range": f"bytes {a}-{b}/{len(body)}",
                                   "Content-Type": "application/octet-stream"}, body[a:b + 1]
                status, headers, data = answer
                self.send_response(status)
                for key, value in {"Content-Length": str(len(data)), **headers}.items():
                    if value is not None:
                        self.send_header(key, value)
                self.end_headers()
                with contextlib.suppress(OSError):  # the program does not read a no to its end
                    self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, args=(0.02,), daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.url = self.base + path

    def ranges(self):
        return [r for _, r in self.log if r != "bytes=0-0"]


@pytest.fixture
def serve():
    made = []

    def make(*args, **kw):
        made.append(Google(*args, **kw))
        return made[-1]

    yield make
    for g in made:
        g.httpd.shutdown()
        g.httpd.server_close()


@pytest.fixture
def program():
    module = agent.embedded(agent.FETCH_PROGRAM, "rulz_fetch_test")
    module.ALLOW_LOOPBACK, module.CHUNK, module.SLEEP = True, CHUNK, lambda s: None
    return module


def job_for(inst, url, body=BODY):  # noqa: F811
    (inst / "output" / "_fetch").mkdir(parents=True, exist_ok=True)
    return {"url": url, "size": len(body), "sha256": sha(body), "dest": DEST, "rel": DEST,
            "state": str(inst / "output" / "_fetch" / "s.json"), "record": str(agent.sent_record_path(DEST))}


def state_of(inst):  # noqa: F811
    text = (inst / "output" / "_fetch" / "s.json").read_text(encoding="utf-8")
    assert FID not in text and "http" not in text
    return json.loads(text)


def arrived(inst, done=(0, 1, 2, 12)):  # noqa: F811
    """A download that got this far before: (its part and map as bytes, now)."""
    part, mapf = inst / (DEST + ".fpart"), inst / (DEST + ".fmap")
    part.parent.mkdir(parents=True, exist_ok=True)
    data, marks = bytearray(len(BODY)), bytearray(b"0" * COUNT)
    for i in done:
        data[i * CHUNK:(i + 1) * CHUNK] = BODY[i * CHUNK:(i + 1) * CHUNK]
        marks[i] = ord("1")
    part.write_bytes(data)
    mapf.write_bytes(f"RULZ1 {len(BODY)} {CHUNK}\n".encode() + marks)
    return lambda: (part.read_bytes(), mapf.read_bytes())


NOS = {"not shared any more": (200, HTML, PAGE), "404": (404, {}, b""), "403": (403, {}, b""), "401": (401, {}, b""),
       "a page with 403": (403, HTML, PAGE), "a page with 429": (429, HTML, PAGE), "a page with 500": (500, HTML, PAGE),
       "a page called a range": (206, {**HTML, "Content-Range": f"bytes 0-0/{len(BODY)}"}, b"<"),
       "the way to a sign-in": (302, {**HTML, "Location": "https://accounts.google.com/ServiceLogin"}, PAGE),
       "no length": (200, {**HTML, "Content-Length": None}, PAGE),
       "TEXT/HTML": (200, {"Content-Type": "TEXT/HTML"}, PAGE)}


@pytest.mark.parametrize("no", NOS.values(), ids=NOS.keys())
def test_a_no_at_the_first_look_is_withheld_and_touches_nothing(inst, serve, program, no):  # noqa: F811
    g, now = serve(say=lambda n, rng: no), arrived(inst)
    before = now()
    assert program.run(job_for(inst, g.url)) == "withheld"
    assert now() == before and len(g.log) == 1 and not (inst / DEST).exists()
    assert state_of(inst)["state"] == "withheld" and "Google" in state_of(inst)["error"]


@pytest.mark.parametrize("no", [NOS[k] for k in ("not shared any more", "404", "a page with 429")])
def test_a_no_in_a_range_keeps_the_finished_ones_and_the_next_address_goes_on(inst, serve, program, no):  # noqa: F811
    program.LENT_CONNECTIONS = 1  # one range after the other: which ones are done is known
    g, now = serve(say=lambda n, rng: no if n >= 5 else None), arrived(inst)
    assert program.run(job_for(inst, g.url)) == "withheld"
    part, mapf = now()
    done = [i for i, mark in enumerate(mapf.split(b"\n", 1)[1]) if mark == ord("1")]
    assert done == [0, 1, 2, 3, 4, 5, 12] and len(g.log) == 5  # asked once: no second try of a no
    for i in done:
        assert part[i * CHUNK:(i + 1) * CHUNK] == BODY[i * CHUNK:(i + 1) * CHUNK]
    again = serve()
    assert program.run(job_for(inst, again.url)) == "done" and (inst / DEST).read_bytes() == BODY
    assert sorted(int(r[6:].split("-")[0]) // CHUNK for r in again.ranges()) == [6, 7, 8, 9, 10, 11]


def test_a_no_to_one_of_many_connections_wins_over_their_other_errors(inst, serve, program):  # noqa: F811
    def say(n, rng):
        if rng == "bytes=0-0":
            return None
        return (404, {}, b"") if rng.startswith(f"bytes={5 * CHUNK}-") else (503, {}, b"")

    program.SLEEP = lambda s: time.sleep(0.01)
    assert program.run(job_for(inst, serve(say=say).url)) == "withheld"


@pytest.mark.parametrize("second, state", [
    ((200, HTML, PAGE), "withheld"), ((404, {}, b""), "withheld"),
    ((200, {"Content-Length": None}, PAGE), "failed"), ((200, {}, PAGE), "failed")],
    ids=["a page", "404", "no type and no length", "another length"])
def test_a_no_in_the_single_stream_does_not_empty_the_part(inst, serve, program, second, state):  # noqa: F811
    first = (200, {"Content-Type": "application/zip"}, BODY)  # ranges are ignored: read as one stream, asked anew
    g, now = serve(say=lambda n, rng: first if n == 1 else second), arrived(inst)
    before = now()
    assert program.run(job_for(inst, g.url)) == state
    assert now() == before and [r for _, r in g.log] == ["bytes=0-0", None]
    g = serve(say=lambda n, rng: first)
    assert program.run(job_for(inst, g.url)) == "done" and (inst / DEST).read_bytes() == BODY


def test_a_dropped_first_look_at_a_lent_file_is_asked_again(inst, serve, program):  # noqa: F811
    g = serve(say=lambda n, rng: (503, {}, b"") if n < 4 else None)
    waits = []
    program.SLEEP = waits.append
    assert program.run(job_for(inst, g.url)) == "done" and waits[:3] == [1, 2, 4]
    g = serve(say=lambda n, rng: (503, {}, b""))
    (inst / DEST).unlink()
    assert program.run(job_for(inst, g.url)) == "failed" and len(g.log) == program.TRIES
    assert "503" in state_of(inst)["error"]


def test_other_hosts_answers_mean_what_they_always_did(inst, serve, program):  # noqa: F811
    for no, state in ((NOS["a page with 403"], "expired"), (NOS["401"], "expired"), (NOS["404"], "failed"),
                      ((503, HTML, PAGE), "failed"), (NOS["not shared any more"], "failed")):
        g = serve(say=lambda n, rng, no=no: no, path="/f.bin")
        assert program.run(job_for(inst, g.url)) == state and len(g.log) == 1, no[0]


@pytest.mark.parametrize("path, most", [(None, 8), ("/f.bin", 13)])
def test_a_lent_file_gets_eight_connections_at_most(inst, serve, program, monkeypatch, path, most):  # noqa: F811
    started = []

    def thread(**kw):
        started.append(1)
        return threading.Thread(**kw)

    counted = SimpleNamespace(Thread=thread, Lock=threading.Lock, Event=threading.Event)
    monkeypatch.setattr(program, "threading", counted)
    g = serve(**({"path": path} if path else {}))
    assert program.run(job_for(inst, g.url)) == "done" and len(started) == most
    assert agent.embedded(agent.FETCH_PROGRAM, "rulz_fetch_plain").CONNECTIONS == 16


def test_a_redirect_stays_in_its_family(inst, serve, program):  # noqa: F811
    def to(where):
        return lambda n, rng: (302, {"Location": where, **HTML}, PAGE) if n == 1 else None

    other = f"/download?id=another_{FID}&export=download&confirm=t"
    assert program.run(job_for(inst, serve(say=to(other)).url)) == "done"  # to the same form: followed
    (inst / DEST).unlink()
    plain = serve(path="/f.bin")
    g = serve(say=lambda n, rng: (302, {"Location": plain.url}, b""))
    assert program.run(job_for(inst, g.url)) == "failed" and "not allowed" in state_of(inst)["error"]
    assert not plain.log
    g, real, asked = serve(say=lambda n, rng: (302, {"Location": GOOD}, b""), path="/f.bin"), program.OPENER.open, []

    def here(request, timeout):
        asked.append(request.full_url)
        assert request.full_url.startswith("http://127.0.0.1")
        return real(request, timeout=timeout)

    program.OPENER = SimpleNamespace(open=here)  # Hugging Face never leads to Drive
    assert program.run(job_for(inst, g.url)) == "failed" and asked == [g.url]
    assert "not allowed" in state_of(inst)["error"]


@pytest.mark.parametrize("error, said", [
    (ValueError(f"URL can't contain control characters. '/download?id={FID}'"), "ValueError"),
    (urllib.error.URLError(f"no host for {GOOD}"), "URLError"),
    (OSError(28, "No space left on device"), "No space left")])
def test_no_text_of_an_error_holds_the_id(inst, program, error, said):  # noqa: F811
    program.OPENER = SimpleNamespace(open=lambda *a, **k: (_ for _ in ()).throw(error))
    assert program.run(job_for(inst, GOOD)) == "failed" and said in state_of(inst)["error"]


# ---------------------------------------------------------------- from this PC

ENTRY = {"id": "KEPTFILEkeptfile_0-12345", "name": "anna.zip", "parent": "folder_id_1", "size": 100, "sha256": "a" * 64}
OUT = {"dest": DEST, "size": 100, "sha256": "a" * 64}
NONE = {"state": "none"}


class Lender:
    """Plays rulz_drive.Drive: counts what it lends."""

    def __init__(self, address=GOOD, error=None):
        self.url, self.error = address, error
        self.lent, self.live, self.asked, self.seconds = 0, 0, 0, None

    @contextlib.contextmanager
    def lend(self, entry, seconds=None):
        assert entry == ENTRY
        self.lent, self.live, self.seconds = self.lent + 1, self.live + 1, seconds
        try:
            yield self.address
        finally:
            self.live -= 1

    def address(self):
        assert self.live == 1
        self.asked += 1
        if self.error:
            raise self.error
        return self.url


class Clock:
    """The PC's clock; every sleep moves it, and a question of the instance takes `answer` seconds."""

    def __init__(self, monkeypatch):
        self.t, self.sleeps = 1000.0, []
        monkeypatch.setattr(files, "CLOCK", lambda: self.t)

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


@pytest.fixture
def clock(monkeypatch):
    return Clock(monkeypatch)


def no_leak(error):
    text = "".join(traceback.format_exception(error)) + repr(vars(error))
    assert FID not in text and ENTRY["id"] not in text and "usercontent" not in text


def test_a_withheld_file_is_lent_again_after_growing_waits(clock):
    remote = ScriptedRemote([NONE] + [{"state": "withheld"}] * 7 + [{"state": "running", "done": 40},
                                                                   {"state": "done", "done": 100, "size": 100}])
    drive, seen = Lender(), []
    out = files.fetch_from_drive(remote, drive, ENTRY, DEST, sleep=clock.sleep,
                                 progress=lambda d, t: seen.append((d, t)))
    assert out == OUT and clock.sleeps == [2, 4, 8, 16, 32, 60, 60, 0.5] and seen == [(40, 100), (100, 100)]
    assert (drive.lent, drive.live, drive.asked, drive.seconds) == (1, 0, 8, rd.lend_seconds(100))
    sent = [json.loads(c) for c in remote.configs if c]
    assert sent == [{"url": GOOD, "size": 100, "sha256": "a" * 64}] * 8  # the kept file's id is not among it
    assert FID not in str(remote.calls)


def test_a_google_that_keeps_refusing_ends_it_readably(clock):
    drive, remote = Lender(), ScriptedRemote([NONE] + [{"state": "withheld"}] * 30)
    with pytest.raises(files.FilesError, match="did not hand out the file.*daily limit") as e:
        files.fetch_from_drive(remote, drive, ENTRY, DEST, sleep=clock.sleep, max_refresh=3)
    assert e.value.kind == "withheld" and clock.sleeps == [2, 4, 8] and (drive.asked, drive.live) == (4, 0)
    no_leak(e.value)


def test_an_expired_address_still_gets_a_fresh_one_at_once(clock):
    remote = ScriptedRemote([{"state": "expired"}, {"state": "interrupted"}, {"state": "none"}, {"state": "done"}])
    files.fetch_signed(remote, lambda: "https://a.hf.co/x", DEST, 100, "a" * 64, sleep=clock.sleep)
    assert clock.sleeps == []


def test_a_file_that_is_there_is_not_lent(clock):
    drive, seen = Lender(), []
    remote = ScriptedRemote([{"state": "done", "done": 100, "size": 100}, {"done": True, "have": 100, "size": 100}])
    assert files.fetch_from_drive(remote, drive, ENTRY, DEST, progress=lambda d, t: seen.append(d)) == OUT
    assert drive.lent == 0 and seen == [100]
    assert remote.calls == [("fetch-state", DEST), ("file-state", DEST, "--size", "100")]
    remote = ScriptedRemote([{"state": "done", "done": 9, "size": 9}, {"state": "done"}])  # another file of that name
    files.fetch_from_drive(remote, drive, ENTRY, DEST)
    assert drive.lent == 1


class Deleted(FakeRemote):
    """An instance with the real agent, whose download from Google is played (as the program there leaves it)."""

    def agent(self, *args, config=None, **kw):
        if args[0] != "file-fetch":
            return super().agent(*args, config=config, **kw)
        self.agent_calls.append(args)
        (self.root / DEST).parent.mkdir(parents=True, exist_ok=True)
        (self.root / DEST).write_bytes(b"n" * 100)
        agent.write_sent_record(DEST, 100, ENTRY["sha256"])
        return subprocess_result(0, b'{"state": "done", "done": 100, "size": 100}', b"")


@pytest.mark.parametrize("gone", ["both", "the file", "the record", "another size", ""])
def test_a_file_that_was_deleted_there_since_is_fetched_again(inst, clock, gone):  # noqa: F811
    """"Delete downloaded models" removes the file and its record; the old download's own state still says done."""
    remote, drive = Deleted(inst), Lender()
    files.fetch_from_drive(remote, drive, ENTRY, DEST, sleep=clock.sleep)
    agent.write_json(agent.fetch_paths(DEST)[0], {"dest": DEST, "state": "done", "done": 100, "size": 100})
    if gone in ("both", "the file"):
        (inst / DEST).unlink()
    if gone in ("both", "the record"):
        agent.sent_record_path(DEST).unlink()
    if gone == "another size":
        (inst / DEST).write_bytes(b"cut")
    assert agent.fetch_status(DEST)["state"] == "done"  # (what a rental with any version of the agent answers)
    assert files.fetch_from_drive(remote, drive, ENTRY, DEST, sleep=clock.sleep) == OUT
    assert drive.lent == (2 if gone else 1) and (inst / DEST).read_bytes() == b"n" * 100
    assert [c[0] for c in remote.agent_calls].count("file-fetch") == drive.lent


class Always:
    """An instance that gives one answer for ever; each takes `slow` seconds."""

    def __init__(self, clock, slow, *answers):
        self.clock, self.slow, self.answers, self.calls = clock, slow, answers, []

    def agent(self, *args, config=None, retry=True, timeout="auto"):
        self.calls.append(args)
        self.clock.t += self.slow
        answer = self.answers[len(self.calls) % len(self.answers)]
        return answer if isinstance(answer, SimpleNamespace) else subprocess_result(0, json.dumps(answer).encode(), b"")


DROP = subprocess_result(255, b"", b"")


@pytest.mark.parametrize("slow", [1, 120])
@pytest.mark.parametrize("answers", [
    [{"state": "running", "done": 5}], [{"state": "starting"}], [{"state": "withheld"}], [{}],
    [{"state": "interrupted"}], [{"state": ["done"]}], [{"state": "running", "done": 10 ** 30}, DROP],
    [DROP, DROP, {"state": "running"}]],
    ids=lambda a: str(len(a)) + str(a[0])[:30])
def test_the_hard_end_holds_whatever_the_instance_says(clock, monkeypatch, answers, slow):
    monkeypatch.setattr(rd, "lend_seconds", lambda size: 3000)
    drive, remote = Lender(), Always(clock, slow, *answers)
    began, asked = clock.t, []

    def address():
        asked.append(clock.t - began)
        return GOOD

    drive.address = address
    with pytest.raises(files.FilesError) as e:
        files.fetch_from_drive(remote, drive, ENTRY, DEST, sleep=clock.sleep, max_refresh=10 ** 6)
    assert e.value.kind == "expired" and "in time" in e.value.message and drive.live == 0
    assert 3000 <= clock.t - began <= 3000 + 2 * slow + 1  # the one question that was being asked, and no whole wait
    assert max(asked) < 3000  # (after the end an address would be another copy)
    no_leak(e.value)


def test_an_end_that_comes_while_google_is_asked_is_the_same_end(clock):
    drive = Lender(error=rd.DriveError("expired", "The time is over."))
    with pytest.raises(files.FilesError, match="in time") as e:
        files.fetch_from_drive(ScriptedRemote([NONE]), drive, ENTRY, DEST, sleep=clock.sleep)
    assert e.value.kind == "expired" and drive.live == 0


def test_a_cancel_ends_the_lending_and_is_no_hard_end(clock):
    drive, n = Lender(), []
    remote = Always(clock, 0, {"state": "running", "done": 5})
    with pytest.raises(files.Cancelled):
        files.fetch_from_drive(remote, drive, ENTRY, DEST, sleep=clock.sleep, cancel=lambda: n.append(1) or len(n) > 9)
    assert (drive.lent, drive.live) == (1, 0)
    with pytest.raises(files.Cancelled):
        files.fetch_from_drive(remote, drive, ENTRY, DEST, sleep=clock.sleep, cancel=lambda: True)
    assert drive.lent == 1


def test_a_cancel_during_the_wait_for_google_asks_for_no_other_copy(clock):
    drive, remote = Lender(), Always(clock, 0, {"state": "withheld"})
    with pytest.raises(files.Cancelled):
        files.fetch_from_drive(remote, drive, ENTRY, DEST, sleep=clock.sleep, cancel=lambda: len(clock.sleeps) == 3)
    assert drive.asked == 3 and drive.live == 0


def test_an_error_of_google_goes_through_and_ends_the_lending(clock):
    drive = Lender(error=rd.DriveError("rate", "Google asks for a pause."))
    with pytest.raises(rd.DriveError) as e:
        files.fetch_from_drive(ScriptedRemote([NONE]), drive, ENTRY, DEST, sleep=clock.sleep)
    assert e.value.waits and drive.live == 0
    drive = Lender(address=GOOD.replace("drive.", "evil."))
    remote = ScriptedRemote([NONE])
    with pytest.raises(files.FilesError) as e:
        files.fetch_from_drive(remote, drive, ENTRY, DEST, sleep=clock.sleep)
    assert e.value.kind == "local" and len(remote.calls) == 1  # it did not go to the instance
    no_leak(e.value)


@pytest.mark.parametrize("answer, said", [
    ({"state": "failed", "error": f"No space left on device {FID}"}, "disk is full"),
    ({"state": "failed", "error": f"The checksum differs. id={FID} {GOOD}"}, "checksum differs"),
    ({"state": "failed", "error": FID}, "could not download"), ({"state": "failed", "error": {"x": FID}}, "could not"),
    ({"state": "failed"}, "could not"), ([FID], "could not"), (5, "could not"),
    (subprocess_result(1, b"", f"[refused] {FID}".encode()), "could not")], ids=lambda a: str(a)[:40])
def test_the_instance_s_own_words_are_not_repeated(clock, answer, said):
    if not isinstance(answer, SimpleNamespace):
        answer = subprocess_result(0, json.dumps(answer).encode(), b"")
    answers = iter([subprocess_result(0, json.dumps(NONE).encode(), b""), answer])
    remote = SimpleNamespace(agent=lambda *a, **k: next(answers))
    drive = Lender()
    with pytest.raises(files.FilesError, match=said) as e:
        files.fetch_from_drive(remote, drive, ENTRY, DEST, sleep=clock.sleep)
    assert e.value.kind == "remote" and drive.live == 0
    no_leak(e.value)


@pytest.mark.parametrize("done, shown", [(40, 40), (-5, 0), (10 ** 30, 100), ("40", 0), (None, 0), (1.5, 0), ([], 0),
                                         (True, 0)])
def test_the_progress_is_a_number_of_the_file_s_bytes(clock, done, shown):
    seen = []
    remote = ScriptedRemote([{"state": "running", "done": done}, {"state": "done"}])
    files.fetch_signed(remote, lambda: GOOD, DEST, 100, "a" * 64, sleep=clock.sleep,
                       progress=lambda d, t: seen.append(d))
    assert seen == [shown, 100]


@pytest.mark.parametrize("change", [{"size": None}, {"size": -1}, {"size": True}, {"size": "100"}, {"sha256": ""},
                                    {"sha256": None}])
def test_an_entry_without_a_checked_size_or_checksum_is_refused(change):
    drive = Lender()
    with pytest.raises(files.FilesError) as e:
        files.fetch_from_drive(ScriptedRemote([]), drive, {**ENTRY, **change}, DEST)
    assert e.value.kind == "local" and not drive.lent
    with pytest.raises(files.FilesError):
        files.fetch_from_drive(ScriptedRemote([]), drive, ENTRY, "models/other/x")


# ---------------------------------------------------------------- a dataset's zip

SOURCE = {"store": "drive", "uid": "a" * 16, "path": "anna.zip", "size": 100, "sha256": "a" * 64, "commit": ""}


def test_fetch_zip_goes_where_the_source_is(clock, monkeypatch):
    drive, uids = Lender(), []
    remote = ScriptedRemote([NONE, {"state": "done"}])
    dest = files.zip_dest(SOURCE)
    out = files.fetch_zip(remote, SOURCE, dest, drive=drive, entry_of=lambda uid: uids.append(uid) or ENTRY,
                          sleep=clock.sleep)
    assert out == {**OUT, "dest": dest} and uids == ["a" * 16] and drive.lent == 1
    hub, seen = {"repo_type": "dataset", "repo_id": "me/x", "path": "a.zip", "commit": "c" * 40}, []
    monkeypatch.setattr(files, "fetch_from_repo", lambda *a, **k: seen.append((a, k)) or "hub")
    assert files.fetch_zip(remote, hub, dest, drive=drive, token="t", poll=3.0) == "hub" and drive.lent == 1
    assert seen[0][0] == (remote, hub, dest) and seen[0][1]["token"] == "t" and seen[0][1]["poll"] == 3.0


def test_fetch_zip_refuses_what_is_not_the_checked_file():
    def gone(uid):
        raise ValueError("That file is not in the Google Drive library (any more).")

    for kw in ({}, {"drive": Lender()}, {"entry_of": lambda uid: ENTRY},
               {"drive": Lender(), "entry_of": lambda uid: None}, {"drive": Lender(), "entry_of": gone},
               {"drive": Lender(), "entry_of": lambda uid: {**ENTRY, "sha256": "b" * 64}},
               {"drive": Lender(), "entry_of": lambda uid: {**ENTRY, "size": 101}}):
        with pytest.raises(files.FilesError) as e:
            files.fetch_zip(ScriptedRemote([]), SOURCE, DEST, **kw)
        assert e.value.kind == "local"
        no_leak(e.value)


def test_fetch_from_repo_refuses_a_file_in_drive_before_anything_else():
    source = {**SOURCE, "repo_type": "dataset", "repo_id": "me/x", "commit": "c" * 40}
    with pytest.raises(files.FilesError, match="Google Drive") as e:
        files.fetch_from_repo(ScriptedRemote([]), source, DEST, token="t", opener=lambda *a, **k: pytest.fail("asked"))
    assert e.value.kind == "local"


# ---------------------------------------------------------------- end to end


def test_end_to_end_a_withheld_download_goes_on_with_the_real_detached_program(inst, serve, monkeypatch):  # noqa: F811
    program = agent.FETCH_PROGRAM.replace("ALLOW_LOOPBACK = False", "ALLOW_LOOPBACK = True").replace(
        "CHUNK = 16 * 1024 * 1024", f"CHUNK = {CHUNK}").replace("LENT_CONNECTIONS = 8", "LENT_CONNECTIONS = 1")
    monkeypatch.setattr(agent, "FETCH_PROGRAM", program)
    module = agent.embedded(program, "rulz_fetch_test")
    monkeypatch.setattr(rd, "lent_address_ok", module.lent_address_ok)
    starts, real = [], agent.subprocess.Popen

    def popen(cmd, **kw):
        starts.append(cmd)
        return real(cmd, **kw)

    monkeypatch.setattr(agent.subprocess, "Popen", popen)
    g = serve(say=lambda n, rng: (200, HTML, PAGE) if n == 6 else None)  # the copy goes away under it, once
    entry = {**ENTRY, "size": len(BODY), "sha256": sha(BODY)}
    drive = Lender(address=g.url)
    drive.lend = contextlib.contextmanager(lambda e, seconds: (yield drive.address))
    drive.live = 1
    out = files.fetch_from_drive(FakeRemote(inst), drive, entry, DEST, sleep=lambda s: time.sleep(min(s, 0.2)))
    assert out["sha256"] == sha(BODY) and (inst / DEST).read_bytes() == BODY
    assert drive.asked == 2 and len(starts) == 2 and len(set(g.ranges())) == COUNT and len(g.ranges()) == COUNT + 1
    assert FID not in str(starts)  # no command line, and no file, holds it
    for f in inst.rglob("*"):
        assert not f.is_file() or FID.encode() not in f.read_bytes(), f


def test_with_the_real_lending_no_copy_is_left(inst, google, real_drive, monkeypatch):  # noqa: F811
    entry = put_file(google, real_drive, "Datasets/anna/anna.zip", BODY).entry()
    asked, sent = [], []

    class Proc:  # the detached program, in this process, with Google's address at the fake one
        def __init__(self, cmd, stdin=None, **kw):
            self.program, data = cmd[2], []
            self.stdin = SimpleNamespace(write=data.append, close=lambda: self.go(json.loads(b"".join(data))))

        def go(self, job):
            sent.append(job["url"])
            module = agent.embedded(self.program, "rulz_fetch_test")
            module.CHUNK, module.LENT_CONNECTIONS, module.SLEEP = CHUNK, 1, lambda s: None
            opener = module.OPENER

            def here(request, timeout):
                asked.append(request.full_url)
                if len(asked) == 5:  # someone deletes the copy
                    google.delete(google.shared()[0])
                request.full_url = google.here(request.full_url)
                return opener.open(request, timeout=timeout)

            module.OPENER = SimpleNamespace(open=here)
            module.run(job)

    monkeypatch.setattr(agent.subprocess, "Popen", Proc)
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    monkeypatch.setattr(files, "CLOCK", time.monotonic)
    out = files.fetch_from_drive(FakeRemote(inst), real_drive, entry, DEST, sleep=lambda s: None)
    assert out["sha256"] == entry["sha256"] and (inst / DEST).read_bytes() == BODY
    assert len(sent) == len(set(sent)) == 2 and entry["id"] not in str(sent)  # two copies, never the kept file
    assert google.shared() == [] and [i for i, f in google.files.items() if f["data"] == BODY] == [entry["id"]]
    for f in inst.rglob("*"):
        assert not f.is_file() or not re.search(rb"file_id_|usercontent", f.read_bytes()), f
    files.fetch_from_drive(FakeRemote(inst), real_drive, entry, DEST)  # it is there: nothing is lent
    assert len(sent) == 2


def test_the_files_stay_ascii():
    for name in ("rulz_agent.py", "rulz_files.py"):
        raw = (REPO / "scripts" / "vast" / name).read_bytes()
        assert raw.isascii() and b"\r" not in raw, name
    assert io.StringIO(agent.FETCH_PROGRAM).readline().startswith("#!")
