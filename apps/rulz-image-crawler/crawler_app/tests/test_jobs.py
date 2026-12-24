"""crawler_app/jobs.py, the `crawl` step of a workflow (docs/job-contract.md, docs/workflow-steps.md "Collect"), tested as a
REAL program: `python -m crawler_app.jobs` in a subprocess, on the local test site of conftest.py (real Chromium) and on
folders of small pictures. The model is a pretend llama-server (fake_llama_server.py, a small HTTP server that judges by
colour and counts what it answered) that LLAMA_SERVER_EXE names, as that variable does for the app's own script; the
model files are empty files in a temporary folder that LLAMA_MODEL_DIR names. CACHE_PATH and CRAWLER_SESSIONS point
into temporary folders. No GPU, nothing outside this PC.

The independent runs are started together (`batch`) and the tests look at what they left."""
from __future__ import annotations

import functools
import hashlib
import http.server
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from crawler_app import jobs
from crawler_app import rulz_job as rj

APP = Path(__file__).resolve().parents[2]
FAKE = Path(__file__).with_name("fake_llama_server.py")
GPU = "GPU-5f0c1a2b-0000-0000-0000-000000000000"


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class Site(http.server.ThreadingHTTPServer):
    """The test website. Python's default waiting line of 5 connections overflows when the crawls below all ask at
    once on a slow machine (CI), and Windows then refuses the connection: the crawl reports pages it could not read."""
    request_queue_size = 128


# ---- helpers -------------------------------------------------------------------------------------------------------


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def request(source: dict, keep: str = "", most: int = 300, sign_in: bool = False, gpu: str | None = None) -> dict:
    return {"contract": 1, "kind": "crawl", "workflow": "w1", "input": None, "where": {"place": "this-pc", "gpu": gpu},
            "settings": {"source": source, "keep": keep, "most": most, "signIn": sign_in}}


def make_env(tmp: Path, **extra) -> dict:
    """The environment of a command: the pretend model, empty model files, and a cache and sign-ins of its own."""
    tmp.mkdir(parents=True, exist_ok=True)
    shim = tmp / "llama-server.cmd"
    shim.write_text(f'@"{sys.executable}" "{FAKE}" %*\r\n', encoding="ascii")
    models = tmp / "models"
    models.mkdir(exist_ok=True)
    for name in (jobs.MODEL_FILE, jobs.MMPROJ_FILE):
        (models / name).write_bytes(b"")
    (tmp / "fake").mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FAKE_LLAMA", "CUDA_"))}
    env.update(PYTHONUTF8="1", RULZ_BACKGROUND="1", LLAMA_SERVER_EXE=str(shim), LLAMA_MODEL_DIR=str(models),
               CACHE_PATH=str(tmp / "cache.sqlite3"), CRAWLER_SESSIONS=str(tmp / "sessions"), FAKE_LLAMA_DIR=str(tmp / "fake"))
    env.update({k: str(v) for k, v in extra.items()})
    return env


class Cmd:
    """One real start of the command, with its lines of news."""

    def __init__(self, verb: str, req: dict, out: Path | None, env: dict, tmp: Path, tag: str = "cmd"):
        tmp.mkdir(parents=True, exist_ok=True)
        args = [sys.executable, "-m", "crawler_app.jobs", verb, "--kind", "crawl"]
        if req is not None:
            path = tmp / f"{tag}-request.json"
            path.write_text(json.dumps(req), encoding="utf-8")
            args += ["--request", str(path)]
        if out is not None:
            args += ["--out", str(out), "--watch-stdin"]
        self.log_path = tmp / f"{tag}.log"
        self.log = open(self.log_path, "wb")
        self.began = time.monotonic()
        self.p = subprocess.Popen(args, cwd=APP, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        self.events: list[dict] = []
        self.raw: list[bytes] = []
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        for line in self.p.stdout:
            self.raw.append(line.rstrip(b"\r\n"))
            e = rj.line_ok(line.rstrip(b"\r\n"))
            if e is not None:
                self.events.append(e)

    def wait(self, timeout: float = 120) -> int:
        try:
            code = self.p.wait(timeout)
        except subprocess.TimeoutExpired:
            self.p.kill()
            raise
        self._reader.join(10)
        self.seconds = time.monotonic() - self.began
        self.log.close()
        return code

    def of(self, name: str) -> list[dict]:
        return [e for e in self.events if e["event"] == name]

    @property
    def last(self) -> dict:
        return self.events[-1]

    def notes(self) -> list[str]:
        return [e["message"] for e in self.of("note")]


def descendants(pid: int) -> list[tuple[int, int]]:
    """(pid, start time) of everything the program has started, now. Windows hands out ids again, and a program keeps
    the id of a parent that has ended: as in rj.end_program, a child counts only when it started after its parent, or
    the programs of the other searches get into the list."""
    rows = rj._table()
    alive = {p: q.started_at for p, _ in rows if (q := rj.program(p)) is not None}
    same = set(rj._table())  # an id that went to another program since the first list has another parent now
    rows = [row for row in rows if row in same]
    if pid not in alive:
        return []
    tree = {pid: alive[pid]}
    grew = True
    while grew:
        grew = False
        for p, parent in rows:
            if p not in tree and parent in tree and p in alive and alive[p] >= tree[parent]:
                tree[p] = alive[p]
                grew = True
    del tree[pid]
    return list(tree.items())


def left_running(snapshot, wait: float = 15.0) -> list[int]:
    until = time.monotonic() + wait
    while True:
        alive = [p for p, at in snapshot if (q := rj.program(p)) is not None and q.started_at == at]
        if not alive or time.monotonic() > until:
            return alive
        time.sleep(0.2)


def until(test, timeout: float = 90.0, what: str = "") -> None:
    end = time.monotonic() + timeout
    while not test():
        if time.monotonic() > end:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.1)


def lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8").split()
    except OSError:
        return []


def matches_count(out: Path) -> int:
    """Pictures listed in the matches.json files of the search so far."""
    n = 0
    for f in (out / ".work" / "search").glob("*/matches.json"):
        try:
            n += len(json.loads(f.read_text(encoding="utf-8")).get("matches", []))
        except (OSError, ValueError):
            pass
    return n


def settled(out: Path, seconds: float = 2.0) -> None:
    """Waits until matches.json has stopped changing (the search flushes it twice a second)."""
    last, since = -1, time.monotonic()
    while True:
        n = matches_count(out)
        if n != last:
            last, since = n, time.monotonic()
        elif time.monotonic() - since >= seconds:
            return
        time.sleep(0.2)


def result(out: Path) -> dict:
    return json.loads((out / "result.json").read_text(encoding="utf-8"))


def result_shas(out: Path) -> list[str]:
    return sorted(sha((out / i["file"]).read_bytes()) for i in result(out)["items"] if i["state"] == "done")


def app_files() -> set[str]:
    skip = {"__pycache__", ".pytest_cache"}
    found = set()
    for root, dirs, files in os.walk(APP):
        dirs[:] = [d for d in dirs if d not in skip]
        found.update(os.path.join(root, f) for f in files)
        found.update(os.path.join(root, d) for d in dirs)
    return found


def picture(path: Path, color, kind="circle", size=(320, 240), fmt=None) -> None:
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    w, h = size
    (d.ellipse if kind == "circle" else d.rectangle)((w * 0.25, h * 0.2, w * 0.75, h * 0.8), fill=color)
    im.save(path, format=fmt)


def gallery(root: Path, red: int = 7, blue: int = 7) -> None:
    """A small site of distinct pictures (the near-duplicate filter would merge the plain shapes of conftest's site):
    red and blue boxes at random places, 8 pictures on the first page and the rest on the second, one too small."""
    import random

    (root / "img").mkdir(parents=True)
    names = []
    for n in range(red + blue):
        rnd = random.Random(n)
        im = Image.new("RGB", (400 + 8 * n, 300), "white")
        d = ImageDraw.Draw(im)
        color = (210, 10, 10) if n % 2 == 0 and n // 2 < red else (10, 10, 210)
        for _ in range(9):
            x, y = rnd.randint(0, 300), rnd.randint(0, 200)
            d.rectangle((x, y, x + rnd.randint(20, 100), y + rnd.randint(20, 90)), fill=color)
        im.save(root / "img" / f"p{n:02d}.png")
        names.append(f"p{n:02d}.png")
    picture(root / "img" / "tiny.png", (210, 10, 10), "circle", (50, 50))
    tags = lambda part: "".join(f'<img src="/img/{x}">' for x in part)
    (root / "index.html").write_text(f'<!doctype html><html><body>{tags(names[:8])}<img src="/img/tiny.png">'
                                     '<a href="/page2.html">Page 2</a></body></html>', encoding="utf-8")
    (root / "page2.html").write_text(f"<!doctype html><html><body>{tags(names[8:])}</body></html>", encoding="utf-8")


def boxes(path: Path, color, seed: int, size=(400, 300), fmt=None) -> None:
    import random

    rnd = random.Random(seed)
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    for _ in range(9):
        x, y = rnd.randint(0, 300), rnd.randint(0, 200)
        d.rectangle((x, y, x + rnd.randint(20, 100), y + rnd.randint(20, 90)), fill=color)
    im.save(path, format=fmt)


def make_folder(root: Path, red: int = 5, blue: int = 3, gif: bool = True) -> Path:
    root.mkdir(parents=True)
    for n in range(red):
        boxes(root / f"red{n}.png", (210, 10, 10), 100 + n)
    for n in range(blue):
        boxes(root / f"blue{n}.jpg", (10, 10, 210), 200 + n)
    if gif:
        boxes(root / "red-anim.gif", (210, 10, 10), 300, fmt="GIF")
    return root


# ---- the runs --------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    """Every real run of this file, started together. Returns the results by name."""
    tmp = tmp_path_factory.mktemp("jobs")
    before = app_files()
    root = tmp / "site"
    gallery(root)
    server = Site(("127.0.0.1", 0), functools.partial(Quiet, directory=str(root)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    results: dict = {"site": root}
    site = {"website": f"http://127.0.0.1:{server.server_address[1]}/"}
    red = request(site, "a red shape", 300, gpu=GPU)

    def one(name, req, **extra):
        t = tmp / name
        env = make_env(t, **extra)
        c = Cmd("run", req, t / "out", env, t, name)
        c.code = c.wait()
        c.out, c.tmp = t / "out", t
        return c

    def stop_resume(kill: bool):
        name = "kill" if kill else "stop"
        t = tmp / name
        out = t / "out"
        c1 = Cmd("run", red, out, make_env(t, FAKE_LLAMA_GATE_AFTER=4), t, name + "1")
        until(lambda: len(lines(t / "fake" / "calls.log")) >= 4, what="four answers")
        settled(out)
        known = descendants(c1.p.pid)
        results[name + "-children"] = len(known)
        if kill:
            c1.p.kill()
            c1.code = c1.wait()
        else:
            (out / "STOP").write_bytes(b"")
            c1.code = c1.wait(60)
        results[name + "-left"] = left_running(known)
        saved = {sha(f.read_bytes()) for f in (out / ".work" / "search").glob("*/*") if f.suffix == ".png"}
        results[name + "-first"] = {"matches": matches_count(out), "saved": saved, "calls": lines(t / "fake" / "calls.log")}
        try:
            (out / "STOP").unlink()
        except OSError:
            pass
        # a new cache: a picture judged twice cannot hide behind an answer the first start kept
        c2 = Cmd("run", red, out, make_env(t, CACHE_PATH=t / "cache2.sqlite3"), t, name + "2")
        c2.code = c2.wait()
        c2.out, c2.tmp, c2.first = out, t, c1
        return c2

    def stdin_closed():
        t = tmp / "stdin"
        out = t / "out"
        c = Cmd("run", request(site), out, make_env(t), t, "stdin")
        until(lambda: any(e["event"] == "progress" for e in c.events), what="the search to begin")
        known = descendants(c.p.pid)
        c.p.stdin.close()
        c.code = c.wait(60)
        c.out, c.left = out, left_running(known)
        return c

    def dies(always: bool):
        t = tmp / ("dies-always" if always else "dies-once")
        folder = make_folder(t / "pictures", red=6, blue=2, gif=False)
        extra = {"FAKE_LLAMA_DIE_AFTER": 2}
        if always:
            extra["FAKE_LLAMA_ALWAYS_DIE"] = 1
        env = make_env(t, **extra)
        c = Cmd("run", request({"folder": str(folder)}, "a red shape", 300, gpu=GPU), t / "out", env, t, "dies")
        c.code, c.out, c.tmp = c.wait(), t / "out", t
        return c

    folder_all = make_folder(tmp / "folder-all" / "pictures", 4, 2, True)
    folder_none = make_folder(tmp / "folder-none" / "pictures", red=0, blue=3, gif=False)
    with ThreadPoolExecutor(10) as pool:
        futures = {
            "all": pool.submit(one, "all", request(site)),
            "red": pool.submit(one, "red", red),
            "most": pool.submit(one, "most", request(site, most=3)),
            "folder": pool.submit(one, "folder-all", request({"folder": str(folder_all)})),
            "none": pool.submit(one, "folder-none", request({"folder": str(folder_none)}, "a red shape", 10, gpu=GPU)),
            "signin": pool.submit(one, "signin", request(site, sign_in=True)),
            "stop": pool.submit(stop_resume, False),
            "kill": pool.submit(stop_resume, True),
            "stdin": pool.submit(stdin_closed),
            "dies-once": pool.submit(dies, False),
            "dies-always": pool.submit(dies, True),
        }
        for name, f in futures.items():
            results[name] = f.result()
    server.shutdown()
    results["files-before"], results["files-after"] = before, app_files()
    return results


def n_is_red(f: Path) -> bool:
    return int(f.stem[1:]) % 2 == 0


def finished_ok(c: Cmd) -> None:
    assert c.code == 0, (c.code, c.raw[-3:], c.log_path.read_bytes()[-2000:])  # the step's own log says why
    assert c.last == {"event": "done"}
    assert (c.out / "result.json").is_file()
    assert not (c.out / ".work").exists()
    r = result(c.out)
    assert rj.result_ok(r)
    for i in r["items"]:
        if i["state"] == "done":
            assert sha((c.out / i["file"]).read_bytes()) == i["sha256"]


# ---- the whole search ----------------------------------------------------------------------------------------------


def test_a_website_without_a_description_keeps_every_picture_and_uses_no_model(batch):
    c = batch["all"]
    finished_ok(c)
    assert not (c.tmp / "fake" / "calls.log").exists()  # no model was started
    assert not (c.tmp / "fake" / "pids.log").exists()
    items = result(c.out)["items"]
    assert all(i["from"] is None for i in items)
    assert [i["id"] for i in items] == [f"{n:04d}" for n in range(1, len(items) + 1)]
    served = {sha(f.read_bytes()) for f in (batch["site"] / "img").glob("p*.png")}  # byte for byte what the site serves
    got = {i["sha256"] for i in items if i["state"] == "done"}
    assert len(got) == len(items) == 14 and got == served
    assert any("robots.txt" in n for n in c.notes())
    assert any("too small" in n for n in c.notes())  # said once, with the number


def test_a_description_keeps_only_what_the_model_said_yes_to(batch):
    c = batch["red"]
    finished_ok(c)
    calls = lines(c.tmp / "fake" / "calls.log")
    assert len(calls) == len(set(calls)) == 14  # every picture judged once (the tiny one is not sent)
    items = [i for i in result(c.out)["items"] if i["state"] == "done"]
    assert len(items) == 7
    assert {i["sha256"] for i in items} == {sha(f.read_bytes()) for f in (batch["site"] / "img").glob("p*.png")
                                             if n_is_red(f)}
    assert any(e["event"] == "progress" and e.get("total") == 300 for e in c.events)


def test_most_is_the_number_of_pictures_kept(batch):
    c = batch["most"]
    finished_ok(c)
    assert len([i for i in result(c.out)["items"] if i["state"] == "done"]) == 3


def test_a_folder_keeps_pictures_and_leaves_out_types_the_preparer_cannot_read(batch):
    c = batch["folder"]
    finished_ok(c)
    items = result(c.out)["items"]
    left = [i for i in items if i["state"] == "left-out"]
    assert len(left) == 1 and "GIF" in left[0]["reason"]
    done = [i for i in items if i["state"] == "done"]
    assert len(done) == 6
    for i in done:
        assert Path(i["file"]).suffix in (".png", ".jpg")
    assert not (c.tmp / "fake" / "calls.log").exists()


def test_a_start_cut_off_after_its_result_keeps_that_result_and_searches_nothing_again(tmp_path):
    folder = make_folder(tmp_path / "p", 3, 2, False)
    req = request({"folder": str(folder)})
    first = Cmd("run", req, tmp_path / "out", make_env(tmp_path / "a"), tmp_path / "a", "first")
    first.code, first.out, first.tmp = first.wait(), tmp_path / "out", tmp_path / "a"
    finished_ok(first)
    before = result(first.out)["items"]
    # cut off between removing .work and saying done: the runner removes result.json and starts it again
    (first.out / "result.json").unlink()
    for f in folder.iterdir():  # a new search would find other pictures now
        f.unlink()
    boxes(folder / "other.png", (0, 200, 0), 99)
    again = Cmd("run", req, tmp_path / "out", make_env(tmp_path / "b"), tmp_path / "b", "again")
    again.code, again.out, again.tmp = again.wait(), tmp_path / "out", tmp_path / "b"
    finished_ok(again)
    assert result(again.out)["items"] == before


def test_nothing_found_ends_with_nothing_left_and_the_crawlers_own_sentence(batch):
    c = batch["none"]
    assert c.code == 2
    assert c.last["event"] == "error" and c.last["code"] == "nothing-left"
    assert c.last["message"] == jobs.NOTHING_FOUND
    assert not (c.out / "result.json").exists()


def test_a_sign_in_that_is_not_saved_is_refused_not_ignored(batch):
    c = batch["signin"]
    assert c.code == 2 and c.last["code"] == "missing" and "sign-in" in c.last["message"]
    assert not (c.out / "result.json").exists()


# ---- stopped, ended by force, stdin closed -----------------------------------------------------------------------


@pytest.mark.parametrize("name", ["stop", "kill"])
def test_a_search_cut_off_in_the_middle_goes_on_without_doing_a_finished_picture_again(batch, name):
    c2 = batch[name]
    first = batch[name + "-first"]
    assert batch[name + "-children"] >= 3  # the pretend model's two programs, Chromium's
    assert batch[name + "-left"] == []  # nothing it started is left
    assert 0 < len(first["calls"]) <= 4
    finished_ok(c2)
    calls = lines(c2.tmp / "fake" / "calls.log")  # both starts, one counter
    assert len(calls) == len(set(calls)), "a picture was judged twice"
    assert len(calls) == 14 and len(calls) > len(first["calls"])
    assert first["matches"] == len(first["saved"]) and first["saved"] <= set(result_shas(c2.out))  # what was saved stays
    # the same pictures as an uninterrupted search, none twice
    assert result_shas(c2.out) == result_shas(batch["red"].out)


def test_the_first_start_ended_as_it_was_asked(batch):
    assert batch["stop"].first.code == 3
    assert batch["kill"].first.code not in (0, 2, 3)  # ended by force: no line, no exit code of the contract


def test_stdin_closed_ends_short_work_with_exit_3_and_leaves_nothing_running(batch):
    c = batch["stdin"]
    assert c.code == 3 and c.left == []
    assert not (c.out / "result.json").exists()


# ---- the model server dies ------------------------------------------------------------------------------------------


def test_a_model_server_that_dies_is_started_once_more(batch):
    c = batch["dies-once"]
    finished_ok(c)
    assert len(lines(c.tmp / "fake" / "starts.log")) == 2
    assert any("Starting it again" in n for n in c.notes())


def test_a_model_server_that_dies_twice_ends_the_step_as_failed_with_retry(batch):
    c = batch["dies-always"]
    assert c.code == 2 and c.last["code"] == "failed" and c.last["retry"] is True
    assert len(lines(c.tmp / "fake" / "starts.log")) == 2
    assert not (c.out / "result.json").exists()


def test_nothing_of_the_apps_own_folder_is_written(batch):
    assert batch["files-after"] - batch["files-before"] == set()


# ---- options and check --------------------------------------------------------------------------------------------


def test_options_lists_nothing_and_ends_at_once(tmp_path):
    c = Cmd("options", None, None, make_env(tmp_path), tmp_path, "options")
    assert c.wait(60) == 0 and c.seconds < 60
    assert c.events == [{"event": "done"}]


def checks(tmp_path) -> dict:
    site = {"website": "https://example.com/gallery"}
    pictures = make_folder(tmp_path / "pics", 1, 0, False)
    empty = tmp_path / "empty"
    empty.mkdir()
    bare = make_env(tmp_path / "bare", LLAMA_MODEL_DIR=tmp_path / "nothing", LLAMA_SERVER_EXE=tmp_path / "nothing.exe")
    cases = {
        "plain": (request(site), make_env(tmp_path / "plain")),
        "later-like-real": (request({"folder": str(pictures)}), make_env(tmp_path / "plain")),
        "model": (request(site, "a red shape", gpu=GPU), make_env(tmp_path / "model")),
        "no-model": (request(site, "a red shape", gpu=GPU), bare),
        "no-card": (request(site, "a red shape", gpu=None), make_env(tmp_path / "plain")),
        "no-folder": (request({"folder": str(tmp_path / "gone")}), make_env(tmp_path / "plain")),
        "empty-folder": (request({"folder": str(empty)}), make_env(tmp_path / "plain")),
        "folder-sign-in": (request({"folder": str(pictures)}, sign_in=True), make_env(tmp_path / "plain")),
        "no-sign-in": (request(site, sign_in=True), make_env(tmp_path / "plain")),
    }
    with ThreadPoolExecutor(9) as pool:
        def go(name):
            req, env = cases[name]
            c = Cmd("check", req, None, env, tmp_path, "check-" + name)
            c.code = c.wait(60)
            return c
        return {n: f.result() for n, f in {n: pool.submit(go, n) for n in cases}.items()}


@pytest.fixture(scope="module")
def check_runs(tmp_path_factory):
    return checks(tmp_path_factory.mktemp("checks"))


def answer(c: Cmd) -> dict:
    assert c.code == 0 and c.last == {"event": "done"} and c.seconds < 60
    return c.of("check")[0]


def codes(c: Cmd) -> list[str]:
    return [p["code"] for p in answer(c)["problems"]]


def test_check_of_a_website_without_a_description_needs_no_card_and_no_model(check_runs):
    a = answer(check_runs["plain"])
    assert a["problems"] == [] and a["needs"]["vramMb"] == 0 and a["needs"]["diskMb"] > 0
    assert a["contract"] == 1 and a["version"]
    assert answer(check_runs["later-like-real"])["problems"] == []


def test_check_with_a_description_asks_for_11800_mb_and_finds_the_model(check_runs):
    a = answer(check_runs["model"])
    assert a["needs"]["vramMb"] == 11800
    assert not [p for p in a["problems"] if "model" in p["message"] or "llama" in p["message"]]  # only the card may be missing


def test_check_names_a_missing_model_a_missing_program_and_a_missing_card(check_runs):
    msgs = [p["message"] for p in answer(check_runs["no-model"])["problems"]]
    assert any("llama-server" in m for m in msgs) and any("not downloaded" in m for m in msgs)
    assert [p["code"] for p in answer(check_runs["no-card"])["problems"]][:1] == ["bad-request"]


def test_check_of_folders_and_sign_ins(check_runs):
    assert codes(check_runs["no-folder"]) == ["missing"]
    assert codes(check_runs["empty-folder"]) == ["nothing-left"]
    assert codes(check_runs["folder-sign-in"]) == ["bad-request"]
    assert codes(check_runs["no-sign-in"]) == ["missing"]


def test_check_and_options_write_nothing_in_the_apps_folder(tmp_path):
    before = app_files()
    c = Cmd("check", request({"folder": str(make_folder(tmp_path / "p", 1, 0, False))}), None, make_env(tmp_path), tmp_path, "w")
    assert c.wait(60) == 0 and app_files() == before


def test_chromium_is_looked_for_in_the_folder_playwright_names(monkeypatch, tmp_path):
    assert jobs.chromium_ready()  # the tests need it
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path))
    assert not jobs.chromium_ready()


# ---- llama-server's flags ---------------------------------------------------------------------------------------


def test_the_flags_of_llama_server_are_those_of_start_llama_server_ps1():
    text = (APP / "image_detection" / "scripts" / "start_llama_server.ps1").read_text(encoding="utf-8")
    default = {n: re.search(rf"\${n}\s*=\s*\"?([^\s\"#,]+)", text).group(1) for n in ("Ctx", "Parallel", "KvType", "Port")}
    assert re.search(r'\$Model\s*=\s*"([^"]+)"', text).group(1) == jobs.MODEL_FILE
    assert re.search(r'\$MMProj\s*=\s*"([^"]+)"', text).group(1) == jobs.MMPROJ_FILE
    assert f'"LLM\\{jobs.MODEL_NAME}.Q8_0"' in text
    call = text.split("& $exe", 1)[1].replace("`", " ")
    flags = call[call.index("-ngl"):].split()
    flags = [default.get(t[1:], t) if t.startswith("$") else t for t in flags]
    args = jobs.server_args(Path("M"), Path("P"), int(default["Port"]))
    assert args[:4] == ["-m", "M", "--mmproj", "P"]
    assert args[4:] == flags
    assert jobs.SERVER_CONTEXT == int(default["Ctx"]) and jobs.SERVER_PARALLEL == int(default["Parallel"])


@pytest.mark.parametrize("edge, tokens", [(1024, "1024"), (768, "576"), (1000, "1024"), (1440, "2025"), (1441, None), (2048, None)])
def test_llama_server_gets_room_for_the_pictures_sent_and_no_more(edge, tokens):
    env = jobs.server_env({"PATH": "x"}, edge)
    assert env.pop("LLAMA_ARG_IMAGE_MAX_TOKENS", None) == tokens  # None: a bigger picture is never shrunk
    assert env == {"PATH": "x"}


@pytest.mark.parametrize("name, value", [("LLAMA_ARG_IMAGE_MAX_TOKENS", "2116"), ("LLAMA_ARG_IMAGE_MIN_TOKENS", "1024")])
def test_the_users_own_picture_size_for_llama_server_is_kept(name, value):
    # also a smallest size: with our largest one it would change how pictures are resized
    assert jobs.server_env({name: value}, 1024) == {name: value}


def test_start_llama_server_ps1_reserves_the_same_room():
    text = (APP / "image_detection" / "scripts" / "start_llama_server.ps1").read_text(encoding="utf-8")
    before_start = text.split("& $exe", 1)[0]
    assert (f"$side -lt {jobs.VISION_SIDE} -and -not $env:LLAMA_ARG_IMAGE_MAX_TOKENS "
            "-and -not $env:LLAMA_ARG_IMAGE_MIN_TOKENS") in before_start
    assert "[math]::Ceiling($edge / 32)" in before_start and '"$($side * $side)"' in before_start
