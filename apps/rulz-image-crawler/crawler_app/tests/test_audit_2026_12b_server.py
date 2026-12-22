"""Audit 2026-12 (second part), the server side and the page: the sign-in window's snapshots, the dataset export, the
queue while the model is down or its file cannot be written, typed addresses, Past searches, and the page's form and
review. The page tests run the real page in Chromium against a made-up API (no server)."""

from __future__ import annotations

import asyncio
import errno
import http.server
import io
import json
import threading
from pathlib import Path
from urllib.parse import quote

import pytest
from PIL import Image
from playwright.sync_api import sync_playwright
from review_support import RED, TAG, PicFake, make_client, photos, run_folder, wait_until

import crawler_app
import crawler_app.dataset_export as de
from crawler_app import signin as signin_mod
from crawler_app.search_queue import QueueRunner, QueueStore
from crawler_app.server import HistoryIndex, RunIn
from crawler_app.signin import SigninManager, _with_scheme, load_session_state
from crawler_app.storage import RUN_FOLDER_RE


# ---- F21: the sign-in window --------------------------------------------------------------------------------------


class _StoreSite(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def do_GET(self) -> None:  # noqa: N802
        body = (b"<!doctype html><body><input id=pw><script>localStorage.setItem('who', location.hostname)</script>")
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Set-Cookie", "sid=v; Path=/")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def store_port():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StoreSite)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def _origins(state) -> set[str]:
    return {o["origin"] for o in state["origins"]}


@pytest.mark.parametrize("full_works", [True, False])
def test_snapshots_open_no_extra_page_while_the_user_signs_in(tmp_path, monkeypatch, store_port, full_works):
    monkeypatch.setattr(signin_mod, "SNAPSHOT_EVERY_S", 0.2)
    first, second = f"http://site.localhost:{store_port}", f"http://login.site.localhost:{store_port}"

    async def headless(pw):
        return await pw.chromium.launch(headless=True)

    async def until(pred):
        async with asyncio.timeout(15):
            while not pred():
                await asyncio.sleep(0.05)

    async def go():
        mgr = SigninManager(tmp_path / "sessions", headless)
        try:
            await mgr.start(first + "/")
            await until(lambda: _origins(mgr._snapshot) == {first})
            made: list[str] = []
            cdp = await mgr._browser.new_browser_cdp_session()
            await cdp.send("Target.setDiscoverTargets", {"discover": True})
            page = mgr._context.pages[0]
            await page.goto(second + "/")
            await asyncio.sleep(0.3)
            cdp.on("Target.targetCreated", lambda e: made.append(e["targetInfo"]["type"]))
            await asyncio.sleep(1.5)
            popup = await mgr._context.new_page()  # closing one tab of several looks at the window at once
            await popup.close()
            await asyncio.sleep(0.5)
            assert made.count("page") == 1  # the popup, and none of the snapshots'
            # the origin left behind is still in what is kept
            assert _origins(mgr._snapshot) == {first, second} and mgr.state()["cookies"] == 2
            if not full_works:
                async def broken():
                    raise RuntimeError("cannot be read")
                monkeypatch.setattr(mgr._context, "storage_state", broken)
            assert (await mgr.save())["cookies"] == 2
            assert _origins(load_session_state(tmp_path / "sessions", first)) == {first, second}
            assert mgr._origins == {}  # nothing of it is carried into the next sign-in
        finally:
            await mgr.aclose()

    asyncio.run(go())


def test_a_page_that_does_not_answer_does_not_lose_the_cookies(tmp_path, monkeypatch):
    monkeypatch.setattr(signin_mod, "PAGE_READ_TIMEOUT_S", 0.05)

    class Page:
        async def evaluate(self, _):
            await asyncio.sleep(30)

    class Context:
        pages = [Page()]

        async def cookies(self):
            return [{"name": "a", "value": "b", "domain": "e.com"}]

        async def storage_state(self):
            raise AssertionError("not while the user types")

    async def go():
        mgr = SigninManager(tmp_path)
        mgr._context, mgr._host = Context(), "e.com"
        return await mgr._take()

    assert len(asyncio.run(go())["cookies"]) == 1


# ---- the dataset export -------------------------------------------------------------------------------------------


class _Captions:
    def __init__(self) -> None:
        self.calls = 0

    async def caption(self, image, prompt):
        self.calls += 1
        return "A caption."


def _export(tmp_path: Path, files: dict[str, bytes], svc=None, **options) -> de.Job:
    src, target = tmp_path / "src", tmp_path / "ds"
    src.mkdir()
    target.mkdir()
    items = []
    for name, data in files.items():
        path = (src / name).resolve()
        path.write_bytes(data)
        items.append(de.Item(name, path, path.stem, de._ident(path)))
    job = de.Job("j", "run", target, items, de.ExportOptions(**options), "p", 1)
    asyncio.run(de._run_job(job, svc or _Captions()))
    return job


def _picture(fmt: str, size=(80, 60), **kw) -> bytes:
    buf = io.BytesIO()
    im = Image.new("RGB", size, "blue")
    im.paste("red", (0, 0, size[0] // 2, size[1]))  # red left, blue right
    im.save(buf, fmt, **kw)
    return buf.getvalue()


def test_a_gif_is_exported_as_png_and_other_pictures_stay_as_they_are(tmp_path):
    webp = _picture("WEBP")
    job = _export(tmp_path, {"a.gif": _picture("GIF"), "b.webp": webp, "c.GIF": _picture("GIF")})
    assert job.written == 3
    assert {p.name for p in job.target.iterdir()} == {"a.png", "a.txt", "b.webp", "b.txt", "c.png", "c.txt"}
    assert Image.open(job.target / "a.png").format == "PNG" and (job.target / "b.webp").read_bytes() == webp


def test_a_phone_jpeg_with_a_second_picture_in_it_stays_a_jpeg():
    data = _picture("MPO", save_all=True, append_images=[Image.new("RGB", (80, 60), "green")])
    assert Image.open(io.BytesIO(data)).format == "MPO"
    out, ext = de.render_image(data, False, None, 40)
    im = Image.open(io.BytesIO(out))
    assert ext == ".jpg" and im.format == "JPEG" and im.size == (40, 30) and im.getpixel((5, 15))[0] > 200


def _tiff(*entries: tuple[int, int, int, bytes]) -> bytes:
    """An EXIF block with these raw tags (number, type, count, the 4 value bytes)."""
    body = b"".join(t.to_bytes(2, "little") + k.to_bytes(2, "little") + n.to_bytes(4, "little") + v
                    for t, k, n, v in entries)
    return b"Exif\0\0II*\0\x08\0\0\0" + len(entries).to_bytes(2, "little") + body + b"\0\0\0\0"


_TURNED = (0x0112, 3, 1, b"\x06\0\0\0")
BAD_EXIF = {
    "text for a rational": _tiff(_TURNED, (0x011A, 2, 3, b"ab\0\0")),
    "text for a number": _tiff((0x0100, 2, 3, b"ab\0\0"), _TURNED),
}


@pytest.mark.parametrize("kind", list(BAD_EXIF))
def test_damaged_exif_still_turns_the_exported_jpeg(kind):
    data = _picture("JPEG", exif=BAD_EXIF[kind])
    assert de.inspect_image(data) == (60, 80, True)
    out, ext = de.render_image(data, False, None, None)
    im = Image.open(io.BytesIO(out))
    assert ext == ".jpg" and im.size == (60, 80)
    assert im.getpixel((30, 10))[0] > 200 and im.getpixel((30, 70))[2] > 200  # the left side is on top now


@pytest.mark.parametrize("fmt", ["PNG", "WEBP"])
def test_exif_that_is_no_exif_at_all_leaves_the_picture_upright(tmp_path, fmt):
    data = _picture(fmt, exif=b"Exif\0\0this is not a TIFF block")
    assert de.inspect_image(data) == (80, 60, False)
    out, ext = de.render_image(data, False, None, 40)
    assert ext == ".png" and Image.open(io.BytesIO(out)).size == (40, 30)
    assert _export(tmp_path, {f"a.{fmt.lower()}": data}).written == 1


def _full_disk_open(real_open, suffix: str):
    """open() whose files with this suffix take the data, and fail when they are closed (as a full disk does)."""
    class Full:
        def __init__(self, f):
            self.f = f

        def write(self, data):
            return len(data)

        def close(self):
            self.f.close()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.f.close()
            raise OSError(errno.ENOSPC, "No space left on device")

    def fake(path, mode="r", *a, **kw):
        f = real_open(path, mode, *a, **kw)
        return Full(f) if "x" in mode and str(path).endswith(suffix) else f

    return fake


@pytest.mark.parametrize("suffix", [".png", ".txt"])
def test_a_disk_full_at_close_leaves_no_file_behind(tmp_path, monkeypatch, suffix):
    monkeypatch.setattr(de, "open", _full_disk_open(open, suffix), raising=False)
    with pytest.raises(OSError):
        de.write_pair(tmp_path, "a", ".png", b"small", "caption")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("full", [True, False])
def test_a_full_disk_stops_the_export_and_says_so(tmp_path, monkeypatch, full):
    def fail(*_):
        raise OSError(errno.ENOSPC if full else errno.EIO, "no")

    monkeypatch.setattr(de, "write_pair", fail)
    svc = _Captions()
    job = _export(tmp_path, {f"{n}.png": _picture("PNG") for n in range(8)}, svc)
    if full:
        assert job.status == "failed" and "disk of the dataset folder is full" in job.message
        assert svc.calls <= de.EXPORT_PARALLEL and job.skipped["failed"] == job.done == svc.calls
    else:  # any other write error is that one picture's
        assert job.status == "done" and job.skipped["failed"] == job.done == svc.calls == 8


def test_disk_full_is_known_by_windows_codes_too():
    e = OSError("full")
    e.winerror = 112
    assert de._is_disk_full(e) and not de._is_disk_full(PermissionError(errno.EACCES, "no"))


# ---- the queue ----------------------------------------------------------------------------------------------------


def test_items_stay_waiting_and_removable_while_the_model_is_down(tmp_path):
    svc = PicFake()
    svc.down, svc.health_delay = True, 0.1  # a dead server takes a while to say so
    src = photos(tmp_path / "s", red=RED)
    with make_client(tmp_path, svc) as c:
        states, notes = set(), set()
        item = c.post("/api/queue", json={"folder": str(src), "tag": TAG}).json()["items"][0]

        def look():
            q = c.get("/api/queue").json()
            states.update(i["state"] for i in q["items"])
            notes.add(q["note"])
            return len(notes) > 1

        wait_until(look, what="the note")
        for _ in range(40):
            look()
        assert states == {"waiting"} and any("model" in n for n in notes)
        assert c.post("/api/queue/remove", json={"id": item["id"]}).status_code == 200
        wait_until(lambda: c.get("/api/queue").json()["note"] == "", what="no note for an empty queue")
        asked = svc.health_calls
        for _ in range(5):
            c.get("/api/queue")
        assert svc.health_calls <= asked + 1  # an empty queue asks nothing


@pytest.mark.parametrize("missing_drive", [False, True])
def test_a_queue_file_that_cannot_be_written_says_so_and_starts_nothing(tmp_path, missing_drive):
    folder = tmp_path / "data"
    store = QueueStore(folder / "queue.json")
    store.add({}, False, "one")
    started = []

    async def start(item):
        started.append(item)

    runner = QueueRunner(store, start, dict)
    if missing_drive:
        (folder / "queue.json").unlink()
        folder.rmdir()
        folder.write_text("in the way")
    else:
        (folder / "queue.json.part").mkdir()
    asyncio.run(runner.tick())
    assert "Could not save the queue" in runner.note and started == []
    assert store.items[0]["state"] == "waiting"


# ---- typed addresses, Past searches ----------------------------------------------------------------------------------


@pytest.mark.parametrize("typed, url, guessed", [
    ("web.archive.org/web/2020/https://example.com/", "https://web.archive.org/web/2020/https://example.com/", True),
    ("example.com/?u=http://a.b/", "https://example.com/?u=http://a.b/", True),
    ("  https://example.com/x", "https://example.com/x", False),
    ("HTTP://example.com/x", "http://example.com/x", False),
    ("localhost:8000/x", "https://localhost:8000/x", True),
])
def test_only_the_start_of_an_address_says_whether_a_scheme_was_typed(typed, url, guessed):
    body = RunIn(url=typed, tag={"id": "a", "rubric": "r"})
    assert (body.url, body.scheme_guessed) == (url, guessed)
    assert _with_scheme(typed).lower() == url


def test_ftp_is_still_refused():
    with pytest.raises(ValueError):
        RunIn(url="ftp://a.b/", tag={"id": "a", "rubric": "r"})


def test_plain_folder_names_only():
    for good in ("red hair (best)", "2026-01-01_0000_x_y", "rotes_haar-schön", "a", "x" * 200, "it's 100% [ok], #1", ".x"):
        assert RUN_FOLDER_RE.fullmatch(good), good
    for bad in ("", ".", "..", "...", " a", "a ", "a.", "a/b", "a\\b", "C:", "a:b", "a*", "a?", 'a"', "a<", "a>", "a|",
                "a\nb", "a\n", "a\0", "a\x7f", "x" * 201, "../x"):
        assert not RUN_FOLDER_RE.fullmatch(bad), repr(bad)


def test_a_renamed_run_folder_opens_everywhere(tmp_path):
    svc = PicFake()
    src = photos(tmp_path / "s", red=RED)
    run = run_folder(tmp_path, svc, src)
    new = "red hair (best) ü"
    run.storage.folder.rename(tmp_path / "out" / new)
    with make_client(tmp_path, svc) as c:
        assert [i["id"] for i in c.get("/api/history").json()] == [new]
        base = f"/api/history/{quote(new)}"
        doc = c.get(base).json()
        assert doc["id"] == new and c.get(f"{base}/files/{doc['matches'][0]['file']}").status_code == 200
        assert c.get(f"{base}/review").status_code == 200
        z = c.get(f"{base}/zip")
        assert z.status_code == 200 and quote(new) in z.headers["content-disposition"]
        assert c.post("/api/export/estimate", json={"run": new}).json()["total"] == 1
        again = c.post(f"{base}/rerun-new").json()["run_id"]  # runs.py reads the earlier search by the same rule
        wait_until(lambda: c.get(f"/api/runs/{again}").json()["status"] in ("done", "failed"))
        assert c.get(f"/api/runs/{again}").json()["status"] == "done"
        for bad in ("..", "a%3Ab", "red%20hair%20(best)%20%C3%BC.", "%2E%2E%5Cx"):
            assert c.get(f"/api/history/{bad}").status_code == 404, bad


def test_past_searches_lists_every_run(tmp_path):
    for n in range(305):
        folder = tmp_path / f"run{n:03}"
        folder.mkdir()
        (folder / "matches.json").write_text(json.dumps({"started": f"2026-01-01T00:{n:03}", "matches": []}))
    items = HistoryIndex(tmp_path).summaries()
    assert len(items) == 305 and items[0]["id"] == "run304"


# ---- the page -----------------------------------------------------------------------------------------------------

PAGE = (Path(crawler_app.__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
WEB = {"url": "https://example.com/", "folder": None, "tags": [{"id": "red", "rubric": "r", "threshold": 0.7, "prompt": "red"}],
       "mode": "any", "near_duplicates": "strict", "threshold": 0.7, "max_pages": 200, "max_depth": 7, "max_images": 450,
       "page_delay_s": 5, "prefer_originals": False, "stay_in_path": True, "respect_robots": True, "min_megapixels": 0.3,
       "follow_include": ["/a/", "/b/"], "follow_exclude": ["login"], "use_signin": False}


class Api:
    """The page's server, made up: answers by "METHOD /path" (a value, (status, value), or a list that collects the
    waiting requests so that the test answers them itself)."""

    def __init__(self, page, **answers):
        self.page, self.answers, self.sent = page, {
            "GET /api/health": {"server": "up", "slots_free": 2, "send_to_preparer": False},
            "GET /api/checklists": {"checklists": []}, "GET /api/runs": [], "GET /api/history": [],
            "GET /api/queue": {"items": [], "paused": False, "readonly": False, "note": ""},
            "GET /api/signins": {"signins": []}, "GET /api/export-running": {"export": None},
            "GET /api/signins/check": {"site": "example.com", "saved": False},
            "GET /api/signin/state": {"active": False},
        }, []
        page.route("**/*", self._handle)

    def _handle(self, route):
        path = route.request.url.split("http://crawler.test", 1)[-1].split("?")[0]
        if path == "/":
            return route.fulfill(status=200, content_type="text/html", body=PAGE)
        key = f"{route.request.method} {path}"
        if route.request.method == "POST":
            self.sent.append((path, json.loads(route.request.post_data or "null")))
        answer = self.answers.get(key, (404, {"detail": f"not made up: {key}"}))
        if isinstance(answer, list) and answer and answer[0] == "hold":
            return answer.append(route)
        self.reply(route, answer)

    @staticmethod
    def reply(route, answer):
        status, value = answer if isinstance(answer, tuple) else (200, answer)
        if isinstance(value, str):
            return route.fulfill(status=status, content_type="text/event-stream", body=value)
        route.fulfill(status=status, content_type="application/json", body=json.dumps(value))

    def held(self, key):
        end = 100
        while len(self.answers[key]) < 2:
            end -= 1
            assert end, f"{key} was not asked"
            self.page.wait_for_timeout(50)
        return self.answers[key][1]


@pytest.fixture
def web():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.set_default_timeout(10000)
            yield page
        finally:
            browser.close()


def _live(api, run_id="r1", options=WEB, status="running"):
    run = {"id": run_id, "status": status, "message": "", "options": options, "matches": [], "stats": {}, "errors": [],
           "current_page": None, "folder": "/out/live"}
    api.answers[f"GET /api/runs/{run_id}"] = run
    api.answers[f"GET /api/runs/{run_id}/events"] = (
        "retry: 60000\nevent: snapshot\ndata: " + json.dumps({"type": "snapshot", "run": run}) + "\n\n")
    return run


def _past(api, *names):
    api.answers["GET /api/history"] = [
        {"id": n, "started": "2026-01-01T00:00:00", "start_url": "https://e.com/", "source": "web", "tags": ["red"],
         "prompts": [n], "mode": "any", "status": "done", "matches": 1, "has_seen": True} for n in names]
    for n in names:
        api.answers[f"GET /api/history/{n}"] = {
            "id": n, "folder": f"/out/{n}", "mode": "any", "tags": WEB["tags"], "options": {},
            "matches": [{"file": "a.png", "sha256": "a", "confidence": 0.9, "page": "", "url": "",
                         "tags": {"red": {"match": True, "confidence": 0.9, "passed": True, "evidence": ""}}}]}
        api.answers[f"GET /api/history/{n}/review"] = {
            "near_misses": [], "near_misses_capped": False, "capped_message": "", "labels": {"red": {"a.png": False}}}


def _view(page, n):
    page.locator(".hrow button", has_text="View").nth(n).click()


def _title_is(page, name):
    page.wait_for_function("n => document.getElementById('resultsTitle').textContent.includes(n)", arg=name)


def _ready_form(page, **values):
    page.evaluate("""v => {
      document.getElementById('rubricBox').classList.remove('hidden');
      document.querySelector('.r-rubric') && (document.querySelector('.r-rubric').value = 'r');
      for (const [id, x] of Object.entries(v)) document.getElementById(id).value = x;
    }""", values)


BOXES = ["maxPages", "maxDepth", "maxImages", "delay", "minMp", "followInclude", "followExclude"]


def _form(page):
    return page.evaluate("""ids => [...ids.map(i => document.getElementById(i).value),
      ...['originals', 'stayInPath', 'robots'].map(i => document.getElementById(i).checked)]""", BOXES)


def test_a_reload_puts_the_limits_robots_and_patterns_back(web):
    api = Api(web)
    api.answers["GET /api/runs"] = [{"id": "r1", "status": "running"}]
    _live(api)
    web.goto("http://crawler.test/")
    web.wait_for_function("document.getElementById('url').value !== ''")
    assert _form(web) == ["200", "7", "450", "5", "0.3", "/a/\n/b/", "login", False, True, True]
    # and those values start the next search as they are (0.3 is not a step of the box)
    _live(api, status="done")
    api.answers["POST /api/runs"] = {"run_id": "r2"}
    _live(api, "r2")
    web.evaluate("document.getElementById('newBtn').click(); document.getElementById('startBtn').click()")
    web.wait_for_function("document.getElementById('startBtn').disabled")
    wait = 100
    while not api.sent and wait:
        wait -= 1
        web.wait_for_timeout(50)
    body = api.sent[0][1]
    assert {k: body[k] for k in WEB if k in body and k not in ("url", "tags")} == {
        k: v for k, v in WEB.items() if k in body and k not in ("url", "tags")}


@pytest.mark.parametrize("options, expected", [
    ({**WEB, "url": "", "folder": "D:\\pics", "max_images": 40},
     ["10", "3", "40", "1", "0.3", "", "", True, False, False]),  # the website boxes are not a folder scan's
    ({**WEB, "url": "", "recheck_from": "old", "max_images": 1_000_000},
     ["10", "3", "300", "1", "0", "", "", True, False, False]),
])
def test_a_folder_scan_and_a_recheck_leave_the_other_boxes(web, options, expected):
    api = Api(web)
    api.answers["GET /api/runs"] = [{"id": "r1", "status": "running"}]
    _live(api, options=options)
    web.goto("http://crawler.test/")
    web.wait_for_selector("#progress:not(.hidden)")
    assert _form(web) == expected


def _start(page, api):
    """Presses Start and gives (the error shown, the body sent)."""
    before = len(api.sent)
    page.evaluate("document.getElementById('startBtn').click()")
    page.wait_for_function("!document.getElementById('startBtn').disabled")
    return page.text_content("#startError"), (api.sent[before][1] if len(api.sent) > before else None)


def test_an_empty_or_wrong_number_box_is_refused_by_name(web):
    api = Api(web)
    api.answers["POST /api/runs"] = (500, {"detail": "stop here"})
    api.answers["GET /api/runs"] = [{"id": "r1", "status": "running"}]
    _live(api, options={**WEB, "min_megapixels": 0, "page_delay_s": 1})
    web.goto("http://crawler.test/")
    web.wait_for_selector("#progress:not(.hidden)")
    web.evaluate("document.getElementById('newBtn').click()")
    good = {"maxPages": "10", "maxDepth": "3", "maxImages": "300", "delay": "1", "minMp": "0"}
    for box, value, name in [
        ("maxPages", "", "Max pages"), ("maxDepth", "", "Max link depth"), ("delay", "", "Delay between pages"),
        ("maxImages", "", "Max images"), ("maxPages", "1001", "Max pages"), ("maxDepth", "-1", "Max link depth"),
        ("maxDepth", "2.5", "Max link depth"), ("minMp", "201", "Min size"),
    ]:
        _ready_form(web, **{**good, box: value})
        error, body = _start(web, api)
        assert f"'{name}'" in error and body is None, (box, value, error)
    for box, value, key, sent in [("delay", "0.25", "page_delay_s", 0.25), ("minMp", "0.3", "min_megapixels", 0.3),
                                  ("minMp", "", "min_megapixels", 0), ("maxDepth", "0", "max_depth", 0)]:
        _ready_form(web, **{**good, box: value})
        _, body = _start(web, api)
        assert body is not None and body[key] == sent, (box, value)
    # a folder scan does not show these three: an empty one neither stops it nor is sent
    web.evaluate("document.querySelector('input[name=\"source\"][value=\"folder\"]').click()")
    _ready_form(web, **{**good, "maxPages": "", "maxDepth": "", "delay": ""}, folderPath="D:\\pics")
    _, body = _start(web, api)
    assert body["folder"] == "D:\\pics" and not {"max_pages", "max_depth", "page_delay_s"} & set(body)
    RunIn(**body)


@pytest.mark.parametrize("late", [None, (500, {"detail": "slow failure"})])
def test_the_search_clicked_last_is_the_one_shown(web, late):
    alerts = []
    web.on("dialog", lambda d: (alerts.append(d.message), d.dismiss()))
    api = Api(web)
    _past(api, "one", "two")
    slow = api.answers["GET /api/history/one"]
    api.answers["GET /api/history/one"] = ["hold"]
    web.goto("http://crawler.test/")
    _view(web, 0)
    route = api.held("GET /api/history/one")
    _view(web, 1)
    _title_is(web, "Two")
    api.reply(route, late or slow)
    web.wait_for_timeout(400)
    assert "Two" in web.text_content("#resultsTitle") and alerts == []


def test_a_search_viewed_while_the_page_finds_the_running_one_stays(web):
    api = Api(web)
    _past(api, "one")
    past, run = api.answers["GET /api/history/one"], _live(api)
    api.answers["GET /api/runs"] = [{"id": "r1", "status": "running"}]
    api.answers["GET /api/runs/r1"], api.answers["GET /api/history/one"] = ["hold"], ["hold"]
    web.goto("http://crawler.test/")
    attach = api.held("GET /api/runs/r1")
    _view(web, 0)
    view = api.held("GET /api/history/one")
    api.reply(attach, run)
    web.wait_for_timeout(300)
    api.reply(view, past)
    _title_is(web, "One")


def test_a_slow_live_search_does_not_replace_the_one_clicked_after_it(web):
    api = Api(web)
    _past(api, "one", "two")
    web.goto("http://crawler.test/")
    web.wait_for_selector(".hrow")
    api.answers["GET /api/history"][0].update(status="running", run_id="r1")
    run = _live(api)
    api.answers["GET /api/runs/r1"] = ["hold"]
    web.click("#historyRefresh")
    web.wait_for_selector(".hrow .pill.running")
    _view(web, 0)
    route = api.held("GET /api/runs/r1")
    _view(web, 1)
    _title_is(web, "Two")
    api.reply(route, run)
    web.wait_for_timeout(400)
    assert "Two" in web.text_content("#resultsTitle") and web.is_hidden("#progress")
    api.answers["GET /api/runs/r1"] = run  # chosen on purpose, it opens
    _view(web, 0)
    _title_is(web, "4. Matches")


def _review_of(page, n, name):
    _view(page, n)
    _title_is(page, name)
    page.click("#tabReview")
    page.wait_for_selector("#rvMatches .card")


def test_a_failed_suggestion_stays_with_its_own_search(web):
    api = Api(web)
    _past(api, "one", "two")
    api.answers["POST /api/history/one/suggest"] = ["hold"]
    web.goto("http://crawler.test/")
    _review_of(web, 0, "One")
    web.click("#suggestBtn")
    route = api.held("POST /api/history/one/suggest")
    assert web.text_content("#suggestBtn") == "Suggesting…"
    _review_of(web, 1, "Two")
    assert web.text_content("#suggestBtn") == "Suggest a tighter checklist" and web.is_enabled("#suggestBtn")
    api.answers["POST /api/history/two/suggest"] = ["hold"]
    web.click("#suggestBtn")
    second = api.held("POST /api/history/two/suggest")
    api.reply(route, (502, {"detail": "One failed"}))
    web.wait_for_timeout(300)
    assert web.is_hidden("#reviewError")
    assert web.text_content("#suggestBtn") == "Suggesting…"  # the second search's own is still going
    api.reply(second, (502, {"detail": "Two failed"}))
    web.wait_for_selector("#reviewError:not(.hidden)")
    assert "Two failed" in web.text_content("#reviewError")
    assert web.text_content("#suggestBtn") == "Suggest a tighter checklist"
    web.click("#tabMatches")
    web.click("#tabReview")  # opened again: the old error is gone
    assert web.is_hidden("#reviewError")


def test_a_review_that_cannot_be_read_shows_nothing_of_the_one_before(web):
    api = Api(web)
    _past(api, "one", "two")
    api.answers["GET /api/history/two/review"] = (500, {"detail": "unreadable"})
    web.goto("http://crawler.test/")
    _review_of(web, 0, "One")
    assert web.is_enabled("#suggestBtn")
    _view(web, 1)
    _title_is(web, "Two")
    web.click("#tabReview")
    web.wait_for_selector("#reviewError:not(.hidden)")
    assert web.locator("#rvMatches .card").count() == 0
    assert web.is_disabled("#suggestBtn") and web.is_disabled("#recheckBtn")
    assert web.is_hidden("#exportBtn")


def test_a_mark_that_failed_after_leaving_names_its_search(web):
    api = Api(web)
    _past(api, "one", "two")
    api.answers["POST /api/history/one/labels"] = ["hold"]
    web.goto("http://crawler.test/")
    _review_of(web, 0, "One")
    web.click("#rvMatches .mark-right")
    route = api.held("POST /api/history/one/labels")
    _review_of(web, 1, "Two")
    api.reply(route, (500, {"detail": "disk"}))
    web.wait_for_selector("#historyError:not(.hidden)")
    assert "a mark in one" in web.text_content("#historyError") and web.is_hidden("#reviewError")
