"""Audit 2026-12b, starting and the job command: the tray behind a proxy, Start Image Crawler.bat's arguments, an app
that ends with an error (start_app.ps1), and the `crawl` step's resume and what it tells when nothing was kept.

The .bat and the .ps1 are run for real, on Windows only, in a temporary folder with stand-ins for what they start."""
from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from crawler_app import jobs
from crawler_app import rulz_job as rj
from crawler_app.fetcher import FetchedImage
from crawler_app.neardup import fingerprint
from crawler_app.runs import RISKY_START_MESSAGE, SIGNED_OUT_MESSAGE
from crawler_app.storage import RunStorage

APP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APP))
import rulz_tray  # noqa: E402

windows = pytest.mark.skipif(sys.platform != "win32", reason="runs the .bat and PowerShell")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def serve():
    """serve({path: (status, json)}) -> the port of a small web server; any other path (a proxied address) is a 502."""
    servers = []

    def start(answers: dict) -> int:
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                status, doc = answers.get(self.path, (502, "bad gateway"))
                body = json.dumps(doc).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        servers.append(s)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        return s.server_address[1]

    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


# ---- F32: a proxy is set on this PC --------------------------------------------------------------------------------


def test_the_tray_asks_the_app_itself_and_not_the_proxy(serve, monkeypatch):
    proxy = f"http://127.0.0.1:{serve({})}"
    ours = serve({rulz_tray.STATUS_PATH: (200, {"busy": False, "what": "", "urls": ["http://192.168.1.2:8000"]})})
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, proxy)
    monkeypatch.setattr(urllib.request, "_opener", None)  # urlopen keeps the proxies it saw first
    assert rulz_tray.http_answers(rulz_tray.local_url(free_port())) is False  # a free port is free
    assert rulz_tray.is_our_app(ours) is True
    assert rulz_tray.fetch_status(ours)["urls"] == ["http://192.168.1.2:8000"]


# ---- F35: the arguments of Start Image Crawler.bat -----------------------------------------------------------------


def kill_tree(p: subprocess.Popen) -> None:
    if p.poll() is None:
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True, timeout=30)
        p.wait(10)


def run_quiet(command, cwd: Path, env: dict, timeout: float) -> tuple[int, str]:
    """(exit code, output); the output goes through a file, so a program left running cannot hold this up."""
    log = cwd / "output.txt"
    with open(log, "wb") as f:
        p = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                             creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            code = p.wait(timeout)
        finally:
            kill_tree(p)
    return code, log.read_text(encoding="utf-8", errors="replace")


@pytest.fixture(scope="module")
def tray_venv(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("venv") / ".venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(path)], check=True, timeout=100)
    return path


@windows
@pytest.mark.parametrize("tray", [True, False], ids=["tray", "console"])
@pytest.mark.parametrize("args, expected", [
    ("-Gpu 0,1", {"Gpu": "0,1"}),
    ("-Gpu 0,1,2 -Port 8123", {"Gpu": "0,1,2", "Port": 8123}),
    ("", {}),
    ("--console", {}),
    ("--console -Gpu 0,1 -Port 8123 -NoBrowser", {"Gpu": "0,1", "Port": 8123, "NoBrowser": True}),
    ("-Port 8123 --console", {"Port": 8123}),
    ('"--console" -Gpu 0,1', {"Gpu": "0,1"}),
    ('-Gpu "0,1" -Port 8123', {"Gpu": "0,1", "Port": 8123}),
])
def test_the_bat_hands_its_arguments_on_as_they_are(tmp_path, tray_venv, tray, args, expected):
    shutil.copy(APP / "Start Image Crawler.bat", tmp_path)
    script = (APP / "start_app.ps1").read_text(encoding="ascii")
    param = script[script.index("param("):script.index("\n)\n") + 3]
    record, trayed = tmp_path / "record.json", tmp_path / "tray.json"
    (tmp_path / "start_app.ps1").write_text(param + """
$doc = @{ Port = $Port; LlamaPort = $LlamaPort; Gpu = $Gpu; NoBrowser = $NoBrowser.IsPresent; Hidden = $Hidden.IsPresent }
[IO.File]::WriteAllText($env:TEST_RECORD, ($doc | ConvertTo-Json))
""", encoding="ascii")
    if tray:  # what the .bat looks for before it starts the tray, and a tray that only runs the command it is given
        shutil.copytree(tray_venv, tmp_path / ".venv")
        for name in ("pystray.py", "PIL.py"):
            (tmp_path / name).write_text("", encoding="ascii")
        (tmp_path / "rulz_tray.py").write_text(
            "import json, os, subprocess, sys\n"
            "at = sys.argv.index('--')\n"
            "json.dump(sys.argv[1:at], open(os.environ['TEST_TRAY'], 'w'))\n"
            "subprocess.run(sys.argv[at + 1:], stdin=subprocess.DEVNULL, timeout=60, creationflags=0x08000000)\n",
            encoding="ascii")
    env = {k: v for k, v in os.environ.items() if k.upper() != "RULZ_CONSOLE"}
    env.update(TEST_RECORD=str(record), TEST_TRAY=str(trayed), RULZ_BACKGROUND="1")
    code, output = run_quiet(f'cmd.exe /d /s /c ""{tmp_path / "Start Image Crawler.bat"}" {args}"', tmp_path.parent, env, 90)
    assert code == 0, output

    def recorded():
        try:
            return json.loads(record.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return None

    until = time.monotonic() + 60  # the tray runs on by itself
    while recorded() is None and time.monotonic() < until:
        time.sleep(0.2)
    in_tray = tray and "--console" not in args
    want = {"Port": 8000, "LlamaPort": 8080, "Gpu": "all", "NoBrowser": False, "Hidden": in_tray, **expected}
    assert recorded() == want, output
    assert trayed.exists() == in_tray
    if in_tray:
        given = json.loads(trayed.read_text(encoding="utf-8"))
        assert given[given.index("--port") + 1] == str(want["Port"])


@windows
@pytest.mark.parametrize("args", ["", "--console"])
def test_the_bat_works_in_a_folder_with_an_exclamation_mark(tmp_path, tray_venv, args):
    """1.17.8: delayed expansion took the "!" out of the folder's name. Started from another folder, as a shortcut can."""
    home = tmp_path / "Tools! (new)"
    home.mkdir()
    test_the_bat_hands_its_arguments_on_as_they_are(home, tray_venv, True, args, {})


@windows
def test_start_service_uses_the_apps_own_python(tmp_path, tray_venv):
    """1.17.8: it used the PATH's python, which has none of the app's packages after an install by the launcher."""
    scripts = tmp_path / "image_detection" / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy(APP / "image_detection" / "scripts" / "start_service.ps1", scripts)
    shutil.copytree(tray_venv, tmp_path / ".venv")
    (tmp_path / "image_detection" / "__main__.py").write_text(
        "import sys\nprint('PREFIX', sys.prefix, sys.argv[1:])\n", encoding="ascii")
    code, output = run_quiet(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                              str(scripts / "start_service.ps1"), "-Port", "8123"], tmp_path, dict(os.environ), 60)
    assert code == 0 and "'8123'" in output, output
    assert str(tmp_path / ".venv").lower() in output.replace("\n", "").lower()


# ---- F36: the app ends while it is running -------------------------------------------------------------------------


STAND_IN_APP = """
import http.server, json, os, sys, threading, time

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")
        self.wfile.flush()
        asked.set()

asked = threading.Event()
port = int(sys.argv[sys.argv.index("--port") + 1])
server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
if not asked.wait(60):
    os._exit(9)
time.sleep(3)  # it was ready; now it ends
os._exit(int(os.environ["TEST_EXIT"]))
"""


@windows
@pytest.mark.parametrize("hidden", [True, False], ids=["tray", "console"])
@pytest.mark.parametrize("app_code", [0, 3])
def test_start_app_ends_as_the_app_ended(tmp_path, serve, app_code, hidden):
    model = serve({"/health": (200, {"status": "ok"}),
                   "/props": (200, {"model_path": "C:/models/Fake.gguf", "modalities": {"vision": True}})})
    shutil.copy(APP / "start_app.ps1", tmp_path)
    (tmp_path / "crawler_app").mkdir()
    (tmp_path / "crawler_app" / "__init__.py").write_text("", encoding="ascii")
    (tmp_path / "crawler_app" / "__main__.py").write_text(STAND_IN_APP, encoding="ascii")
    env = dict(os.environ, RULZ_BACKGROUND="1", TEST_EXIT=str(app_code),
               PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"])
    command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "start_app.ps1", "-Gpu", "0",
               "-LlamaPort", str(model), "-Port", str(free_port()), "-NoBrowser", *(["-Hidden"] if hidden else [])]
    code, output = run_quiet(command, tmp_path, env, 110)
    said = re.sub(r"\s", "", output)  # PowerShell breaks an error's text at the width of the window
    assert "RulZImageCrawlerisrunning" in said, output
    if app_code:
        assert code != 0, output
        assert "Theappstoppedwithanerror(exitcode3)" in said and "crawler-app.log" in said
    else:
        assert code == 0, output
        assert "stoppedwithanerror" not in said


@windows
def test_start_app_loads_no_model_when_the_app_already_runs(tmp_path, serve):
    ours = serve({"/api/health": (200, {"server": "up"})})
    shutil.copy(APP / "start_app.ps1", tmp_path)
    scripts = tmp_path / "image_detection" / "scripts"
    scripts.mkdir(parents=True)
    started = tmp_path / "model-started.txt"
    (scripts / "start_llama_server.ps1").write_text(f"Set-Content '{started}' yes\nexit 1\n", encoding="ascii")
    env = dict(os.environ, RULZ_BACKGROUND="1",
               PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"])
    command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "start_app.ps1", "-Gpu", "0",
               "-LlamaPort", str(free_port()), "-Port", str(ours), "-NoBrowser"]
    code, output = run_quiet(command, tmp_path, env, 110)
    assert code == 0, output
    assert "alreadyrunningonport" in re.sub(r"\s", "", output), output
    assert not started.exists(), output


# ---- the `crawl` step ----------------------------------------------------------------------------------------------


@pytest.fixture
def notes(monkeypatch):
    said = []
    monkeypatch.setattr(rj, "_say", lambda event, **f: said.append(f["message"]) if event == "note" else None)
    return said


def picture(n: int, size, fmt="PNG") -> bytes:
    """Picture number n (a pattern of its own) at a size."""
    im = Image.new("L", (72, 64))
    d = ImageDraw.Draw(im)
    bits = hashlib.sha256(bytes([n])).digest()
    for y in range(8):
        for x in range(9):
            shade = 60 + 160 * (bits[y] >> (x % 8) & 1) + (x == 8) * 20
            d.rectangle((x * 8, y * 8, x * 8 + 7, y * 8 + 7), fill=shade)
    buf = io.BytesIO()
    im.resize(size, Image.Resampling.LANCZOS).convert("RGB").save(buf, fmt)
    return buf.getvalue()


SMALL, LARGE = (360, 320), (720, 640)


def job_for(tmp_path: Path, monkeypatch, source: dict, keep: str = "", most: int = 300) -> rj.Job:
    for name in ("CRAWLER_OUTPUT", "CRAWLER_QUEUE", "CRAWLER_CHECKLISTS", "CRAWLER_EXPORT_SETTINGS"):
        monkeypatch.setenv(name, "")  # the step sets them: put back after the test
    monkeypatch.setenv("CACHE_PATH", str(tmp_path / "cache.sqlite3"))
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return rj.Job({"kind": "crawl", "where": {"place": "this-pc", "gpu": None},
                   "settings": {"source": source, "keep": keep, "most": most, "signIn": False}}, out, None)


def earlier_start(job: rj.Job, name: str, pictures: list[tuple[bytes, str]]) -> None:
    """A stopped start of the search that saved these pictures (bytes, file extension)."""
    folder = job.work / "search" / name
    folder.mkdir(parents=True)
    st = RunStorage(folder, {"format": 2, "tags": [{"id": "all_pictures", "rubric": "", "threshold": 0.7, "prompt": ""}]})
    for k, (data, ext) in enumerate(pictures):
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
        st.save_match(FetchedImage(url=f"https://example.com/{name}-{k}{ext}", page="", data=data, mime="", ext=ext,
                                   sha256=hashlib.sha256(data).hexdigest(), width=w, height=h), 1.0, "",
                      {"all_pictures": {"match": True, "confidence": 1.0, "evidence": "", "passed": True}},
                      fp=fingerprint(data), max_distance=4)
    st.flush()


def plan_shas(plan: dict) -> list[str]:
    return [p["sha"] for p in plan["pictures"] if p["state"] == "done"]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# F33


def test_a_resumed_search_keeps_the_larger_of_two_copies_once(tmp_path, monkeypatch, notes):
    folder = tmp_path / "pictures"
    folder.mkdir()
    for n in range(4):
        (folder / f"{n}.png").write_bytes(picture(n, LARGE))
    job = job_for(tmp_path, monkeypatch, {"folder": str(folder)})
    earlier_start(job, "a", [(picture(n, SMALL), ".png") for n in range(4)])
    plan = jobs.Crawl()._search(job)
    assert plan_shas(plan) == [sha(picture(n, LARGE)) for n in range(4)]  # in the places of the small ones
    assert plan["extra"] == 0


def test_a_resumed_search_does_not_add_smaller_copies_and_goes_on_to_most(tmp_path, monkeypatch, notes):
    folder = tmp_path / "pictures"
    folder.mkdir()
    for n in range(6):  # 0 to 3 were saved larger; counting their copies would end the search before 4 and 5
        (folder / f"{n}.png").write_bytes(picture(n, SMALL))
    job = job_for(tmp_path, monkeypatch, {"folder": str(folder)}, most=6)
    earlier_start(job, "a", [(picture(n, LARGE), ".png") for n in range(4)])
    plan = jobs.Crawl()._search(job)
    assert plan_shas(plan)[:4] == [sha(picture(n, LARGE)) for n in range(4)]
    assert sorted(plan_shas(plan)[4:]) == sorted(sha(picture(n, SMALL)) for n in (4, 5))


def test_the_copy_that_stays(tmp_path):
    def entry(name: str, n: int, size, replaced=None) -> dict:
        e = {"file": name, "sha256": name, "dhash": fingerprint(picture(n, size)).to_json()}
        return {**e, "replaced_by": replaced} if replaced else e

    def files(found):
        return [p.entry["file"] for p in found]

    first = jobs._merge([], tmp_path, [entry("a.gif", 1, LARGE), entry("b.png", 2, SMALL), entry("c.png", 3, SMALL),
                                       {"file": "flat.png", "sha256": "flat"}], {})
    assert len(first) == 4 and jobs._count(first) == 3
    near_to: dict = {}
    second = [entry("a.png", 1, SMALL),  # smaller, but the next steps can read it
              entry("b2.png", 2, SMALL),  # the same size: the first one stays
              entry("hidden.png", 3, LARGE, replaced="x"),
              {"file": "flat2.png", "sha256": "flat2"}]  # no fingerprint: unique
    assert files(jobs._merge(first, tmp_path, second, near_to)) == ["a.png", "b.png", "c.png", "flat.png", "flat2.png"]
    # the live count asks again with more entries, and with the first answers kept
    second.append(entry("c.jpg", 3, LARGE))
    assert files(jobs._merge(first, tmp_path, second, near_to)) == ["a.png", "b.png", "c.jpg", "flat.png", "flat2.png"]
    assert files(first) == ["a.gif", "b.png", "c.png", "flat.png"]


# F34


FAILING_MODEL = """
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def answer(self, status, doc):
        body = json.dumps(doc).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        self.answer(200, {"model_path": "C:/models/Fake.gguf"} if self.path == "/props" else {"status": "ok"})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["response_format"]["json_schema"]["name"] == "rubric":
            text = json.dumps({"id": "red", "rubric": "SUBJECT: a shape. REQUIRE: red. EXCLUDE: blue. FALSE IF: not visible."})
            self.answer(200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})
        else:
            self.answer(500, {"error": {"message": "CUDA out of memory"}})

ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


def test_a_model_that_fails_on_every_picture_is_not_a_plain_no_match(tmp_path, monkeypatch, notes, capsys):
    script = tmp_path / "failing_model.py"
    script.write_text(FAILING_MODEL, encoding="ascii")
    for name in (jobs.MODEL_FILE, jobs.MMPROJ_FILE):
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setenv("LLAMA_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(jobs, "find_server", lambda: (sys.executable, []))
    monkeypatch.setattr(jobs, "server_args", lambda model, mmproj, port: [str(script), str(port)])
    monkeypatch.setattr(jobs._ModelServer, "start", lambda self: setattr(
        self, "proc", subprocess.Popen([self.program, *jobs.server_args(None, None, self.port)])))
    monkeypatch.setattr(jobs._ModelServer, "stop", lambda self: (self.proc.kill(), self.proc.wait(10)))
    folder = tmp_path / "pictures"
    folder.mkdir()
    for n in range(3):
        (folder / f"{n}.png").write_bytes(picture(n, SMALL))
    job = job_for(tmp_path, monkeypatch, {"folder": str(folder)}, keep="a red shape")
    with pytest.raises(rj.JobError) as e:
        jobs.Crawl()._search(job)
    assert (e.value.code, e.value.message, e.value.retry) == ("failed", jobs.NOTHING_CHECKED, True)
    assert "Not used: 3 pictures that could not be checked or saved." in notes
    assert "CUDA out of memory" in capsys.readouterr().err  # the log says more


@pytest.mark.parametrize("stats, message, expected", [
    ({"images_found": 5, "fetch_errors": 5}, "", ("nothing-left", jobs.NOTHING_LOADED)),
    ({"images_found": 5, "fetch_errors": 5}, SIGNED_OUT_MESSAGE, ("nothing-left", SIGNED_OUT_MESSAGE)),
    ({"images_found": 5, "images_fetched": 4, "classified": 3, "errors": 1, "fetch_errors": 1}, "",
     ("nothing-left", jobs.NOTHING_FOUND)),  # the model did say no
    ({"images_found": 22, "images_fetched": 21, "seen_before": 20, "errors": 1, "fetch_errors": 1}, "",
     ("nothing-left", jobs.NOTHING_FOUND)),  # it said no in an earlier start; one file is damaged
])
def test_nothing_kept_says_why(tmp_path, monkeypatch, notes, stats, message, expected):
    async def attempt(self, job, search, attempts, earlier, server):
        return message, stats

    monkeypatch.setattr(jobs.Crawl, "_attempt", attempt)
    monkeypatch.setattr(jobs.Crawl, "_problems", lambda self, request: [])
    job = job_for(tmp_path, monkeypatch, {"website": "https://example.com/"})
    with pytest.raises(rj.JobError) as e:
        jobs.Crawl()._search(job)
    assert (e.value.code, e.value.message) == expected
    assert any(f"{stats['fetch_errors']} pictures that could not be downloaded" in n for n in notes)


# F37


@pytest.mark.parametrize("message, why", [
    (SIGNED_OUT_MESSAGE, "the search ended early"), (RISKY_START_MESSAGE, "the search ended early"),
    (jobs.SOME_FAILED, "the search ended early"), ("", "the whole website was searched, up to 3 links deep"),
    (jobs.OWN_SENTENCES[0], "the whole website was searched, up to 3 links deep"),
])
def test_a_search_that_ended_early_does_not_say_it_saw_the_whole_website(tmp_path, monkeypatch, notes, message, why):
    job = job_for(tmp_path, monkeypatch, {"website": "https://example.com/"}, most=50)
    jobs.Crawl()._tell(job, {"pictures": [{"state": "done"}], "extra": 0}, {"pages_crawled": 4}, message)
    assert notes == [n for n in (message, f"Kept 1 of the 50 pictures asked for: {why}.") if n]
