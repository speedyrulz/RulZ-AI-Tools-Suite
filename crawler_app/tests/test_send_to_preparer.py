"""Send to RulZ Image Preparer (docs/send-to-contract.md): the route that hands a finished search's kept pictures to
the suite launcher, the state the page reads from /api/health, and the page's button in a real browser. The launcher is
a temporary folder and the starter is a recorder: nothing here starts explorer.exe, the launcher or an app."""

from __future__ import annotations

import io
import json
import os
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from review_support import LOCAL, PicFake, settings
from test_dataset_export import entry, make_run, solid

from crawler_app import rulz_sendto
from crawler_app.dataset_export import select_items, shown_matches
from crawler_app.server import create_app
from crawler_app.storage import RunStorage

RED = (255, 0, 0)
ROUTE = "/api/history/{}/send-to-preparer"


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    """A send folder with the launcher's shortcut and a requests folder, and the recorder that stands in for Explorer."""
    folder = tmp_path / "send"
    (folder / "requests").mkdir(parents=True)
    (folder / "launcher.lnk").write_bytes(b"shortcut")
    monkeypatch.setenv("RULZ_SEND_DIR", str(folder))
    return SimpleNamespace(root=folder, opened=[], start=None)


def client(tmp_path, launcher=None, svc=None, host="127.0.0.1", fail=None) -> TestClient:
    def start(link):
        if fail is not None:
            raise fail
        launcher.opened.append(link)

    app = create_app(settings(tmp_path), service=svc or PicFake(), browser=object(),
                     send_start=start if launcher is not None else None)
    return TestClient(app, base_url=LOCAL, client=(host, 50000))


def requests_in(launcher) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((launcher.root / "requests").iterdir())]


def three_pictures(tmp_path, name="run1", **meta) -> Path:
    files = {f"{n}.png": solid(RED, (50, 50 + i)) for i, n in enumerate("abc")}
    return make_run(tmp_path, name, files, [entry("a.png", 0.95), entry("b.png", 0.75), entry("c.png", 0.99)], **meta)


# ---- the route --------------------------------------------------------------------------------------------------


def test_the_kept_pictures_go_to_the_launcher_as_one_request(tmp_path, launcher):
    folder = three_pictures(tmp_path)
    with client(tmp_path, launcher) as c:
        r = c.post(ROUTE.format("run1"))
    assert r.status_code == 200 and r.json() == {"sent": 3, "skipped": 0, "status": "done", "incomplete": False}
    (req,) = requests_in(launcher)
    assert (req["from"], req["to"], req["kind"], req["version"]) == ("rulz-image-crawler", "image-preparer", "pictures", 1)
    assert req["paths"] == [str(folder / f"{n}.png") for n in "abc"]
    assert rulz_sendto.is_valid_request(req)
    assert launcher.opened == [launcher.root / "launcher.lnk"]  # opened after the request was there


def _zip_files(st: RunStorage, min_conf: float) -> set[str]:
    zf = zipfile.ZipFile(io.BytesIO(b"".join(st.iter_zip(min_conf))))
    return {n.rsplit("/", 1)[-1] for n in zf.namelist() if n != "matches.json"}


def test_it_sends_exactly_what_the_export_and_the_zip_keep(tmp_path, launcher):
    """Hidden near-duplicates (replaced_by) and a match without a usable confidence are left out, as in the export and
    in the zip; a low confidence that passed the search is kept (the slider plays no part)."""
    files = {f"{n}.png": solid(RED, (50, 50 + i)) for i, n in enumerate("abcdef")}
    folder = make_run(tmp_path, "run1", files, [
        entry("a.png", 0.95), entry("b.png", 0.71), entry("c.png", 0.99, replaced_by="a.png"),
        {**entry("d.png"), "confidence": "high"}, entry("e.png", 0.8), entry("f.png", 0.99, replaced_by="e.png"),
    ])
    st = RunStorage.load(folder)
    kept = {it.file for it in select_items(st, 0.0, None)}
    assert kept == set(shown_matches(st, 0.0)) == _zip_files(st, 0.0) == {"a.png", "b.png", "e.png"}
    with client(tmp_path, launcher) as c:
        assert c.post(ROUTE.format("run1")).json()["sent"] == 3
    (req,) = requests_in(launcher)
    assert {Path(p).name for p in req["paths"]} == kept


def test_several_descriptions_send_every_picture_that_passed_one(tmp_path, launcher):
    tags = [{"id": "red_shape", "rubric": "r", "threshold": 0.7, "prompt": "red"},
            {"id": "blue_shape", "rubric": "r", "threshold": 0.7, "prompt": "blue"}]

    def t(red, blue):
        out = {}
        if red is not None:
            out["red_shape"] = {"match": True, "confidence": red, "evidence": "", "passed": True}
        if blue is not None:
            out["blue_shape"] = {"match": True, "confidence": blue, "evidence": "", "passed": blue >= 0.7}
        return out

    files = {f"{n}.png": solid(RED, (50, 50 + i)) for i, n in enumerate("abc")}
    make_run(tmp_path, "run1", files, [entry("a.png", 0.9, tags=t(0.9, 0.8)), entry("b.png", 0.7, tags=t(0.7, None)),
                                       entry("c.png", 0.6, tags=t(None, 0.6))], tags=tags, mode="any", format=2)
    with client(tmp_path, launcher) as c:
        assert c.post(ROUTE.format("run1")).json()["sent"] == 2  # c passed neither
    assert [Path(p).name for p in requests_in(launcher)[0]["paths"]] == ["a.png", "b.png"]


@pytest.mark.parametrize("status,word", [("cancelled", "cancelled"), ("failed", "failed"), ("running", "interrupted")])
def test_a_search_that_did_not_finish_is_sent_and_flagged_incomplete(tmp_path, launcher, status, word):
    three_pictures(tmp_path, status=status)
    with client(tmp_path, launcher) as c:
        r = c.post(ROUTE.format("run1"))
    assert r.status_code == 200 and r.json()["incomplete"] is True and r.json()["status"] == status
    assert len(requests_in(launcher)) == 1


def test_a_search_that_is_still_going_is_refused_with_409(tmp_path, launcher):
    three_pictures(tmp_path)
    with client(tmp_path, launcher) as c:
        runs = c.app.state.manager.runs
        runs["a"] = SimpleNamespace(finished=False, storage=SimpleNamespace(folder=tmp_path / "out" / "run1"))
        r = c.post(ROUTE.format("run1"))
        assert r.status_code == 409 and "still running" in r.json()["detail"]
        runs["a"].finished = True  # the same run, now over
        assert c.post(ROUTE.format("run1")).status_code == 200
        runs.clear()  # the stand-in has no cancel(), which shutdown calls
    assert len(requests_in(launcher)) == 1 and len(launcher.opened) == 1


def test_a_running_search_is_found_by_its_folder_not_by_how_its_name_is_spelled(tmp_path, launcher):
    """On Windows "run1." is the folder run1 (the trailing dot goes): it must not slip past the still-running check."""
    three_pictures(tmp_path)
    with client(tmp_path, launcher) as c:
        c.app.state.manager.runs["a"] = SimpleNamespace(
            finished=False, storage=SimpleNamespace(folder=tmp_path / "out" / "run1"))
        assert c.post(ROUTE.format("run1.")).status_code == (409 if os.name == "nt" else 404)
        assert c.post(ROUTE.format("RUN1")).status_code == (409 if os.name == "nt" else 404)  # and the case does not matter
        c.app.state.manager.runs.clear()
    assert requests_in(launcher) == []


def test_only_this_pc_may_ask(tmp_path, launcher):
    three_pictures(tmp_path)
    with client(tmp_path, launcher, host="203.0.113.5") as c:  # another computer
        assert c.post(ROUTE.format("run1")).status_code == 403
    with client(tmp_path, launcher) as c:
        for header in ("x-forwarded-for", "tailscale-user-login", "via", "forwarded"):
            assert c.post(ROUTE.format("run1"), headers={header: "x"}).status_code == 403, header
        assert c.post(ROUTE.format("run1"), headers={"origin": "http://evil.example"}).status_code == 403  # another site
        assert c.post(ROUTE.format("run1"), headers={"host": "evil.example"}).status_code == 403  # DNS rebinding
    assert requests_in(launcher) == [] and launcher.opened == []


def test_an_unknown_run_or_a_name_that_is_no_folder_is_404(tmp_path, launcher):
    three_pictures(tmp_path)
    with client(tmp_path, launcher) as c:
        for name in ("nope", "...", "a b", "x" * 300, ".run1", "a%00b"):
            assert c.post(f"/api/history/{name}/send-to-preparer").status_code == 404, name
    assert requests_in(launcher) == []


def test_no_kept_pictures_and_too_many_are_refused_with_422(tmp_path, launcher, monkeypatch):
    make_run(tmp_path, "empty", {"a.png": solid(RED)}, [entry("a.png", 0.9, replaced_by="b.png")])
    three_pictures(tmp_path)
    with client(tmp_path, launcher) as c:
        r = c.post(ROUTE.format("empty"))
        assert r.status_code == 422 and "nothing to send" in r.json()["detail"]
        monkeypatch.setattr(rulz_sendto, "MAX_PICTURES", 2)
        r = c.post(ROUTE.format("run1"))
        assert r.status_code == 422 and "At most 2" in r.json()["detail"]
    assert requests_in(launcher) == [] and launcher.opened == []


def test_a_picture_that_left_the_folder_or_is_gone_is_left_out_and_counted(tmp_path, launcher, monkeypatch):
    folder = three_pictures(tmp_path)
    real = RunStorage.file_path

    def file_path(self, name):  # a link to a file outside the run folder
        return None if name == "b.png" else real(self, name)

    monkeypatch.setattr(RunStorage, "file_path", file_path)
    with client(tmp_path, launcher) as c:
        assert c.get("/api/history/run1").status_code == 200  # the run is read (and kept) before the files go
        (folder / "c.png").unlink()  # deleted by hand after the run
        r = c.post(ROUTE.format("run1"))
        assert r.status_code == 200 and (r.json()["sent"], r.json()["skipped"]) == (1, 2)
        (folder / "a.png").unlink()
        r = c.post(ROUTE.format("run1"))
        assert r.status_code == 422 and "None of the kept pictures" in r.json()["detail"]
    assert [Path(p).name for p in requests_in(launcher)[0]["paths"]] == ["a.png"] and len(requests_in(launcher)) == 1


def test_a_file_the_path_rule_refuses_is_left_out_and_a_plain_422_when_none_is_left(tmp_path, launcher):
    """Whatever the path rule refuses (here a type the contract does not list) is left out, never sent and never a crash."""
    make_run(tmp_path, "run1", {"a.png": solid(RED), "b.tga": solid(RED, (60, 60))}, [entry("a.png"), entry("b.tga")])
    make_run(tmp_path, "run2", {"b.tga": solid(RED, (60, 60))}, [entry("b.tga")])
    with client(tmp_path, launcher) as c:
        r = c.post(ROUTE.format("run1"))
        assert r.status_code == 200 and (r.json()["sent"], r.json()["skipped"]) == (1, 1)
        r = c.post(ROUTE.format("run2"))
        assert r.status_code == 422 and "not a picture file" in r.json()["detail"] and "Traceback" not in r.text
    assert len(requests_in(launcher)) == 1


def test_no_launcher_and_a_launcher_that_will_not_open_are_plain_409s(tmp_path, launcher):
    three_pictures(tmp_path)
    with client(tmp_path, launcher, fail=OSError(5, "denied")) as c:
        r = c.post(ROUTE.format("run1"))
        assert r.status_code == 409 and "launcher" in r.json()["detail"] and "denied" not in r.text
    assert requests_in(launcher) == []  # the request was taken back
    (launcher.root / "launcher.lnk").unlink()
    with client(tmp_path, launcher) as c:
        r = c.post(ROUTE.format("run1"))
        assert r.status_code == 409 and "launcher" in r.json()["detail"]
    assert requests_in(launcher) == [] and launcher.opened == []


def test_a_running_server_with_no_send_folder_never_looks_for_one(tmp_path, monkeypatch):
    three_pictures(tmp_path)
    monkeypatch.setenv("RULZ_SEND_DIR", "")
    with client(tmp_path) as c:
        assert c.post(ROUTE.format("run1")).status_code == 409
    assert not (tmp_path / "send").exists()


# ---- what the page is told ----------------------------------------------------------------------------------------


def test_health_tells_the_page_when_it_may_offer_send_to(tmp_path, launcher):
    with client(tmp_path, launcher) as c:
        body = c.get("/api/health").json()
        assert body["send_to_preparer"] is True and body["server"] == "up"
        (launcher.root / "launcher.lnk").unlink()  # looked at again on every call
        assert c.get("/api/health").json()["send_to_preparer"] is False
    with client(tmp_path, launcher, host="203.0.113.5") as c:  # a page on another computer
        (launcher.root / "launcher.lnk").write_bytes(b"shortcut")
        assert c.get("/api/health").json()["send_to_preparer"] is False
    with client(tmp_path, launcher) as c:
        assert c.get("/api/health", headers={"x-forwarded-for": "1.2.3.4"}).json()["send_to_preparer"] is False


def test_health_still_answers_when_the_model_is_down(tmp_path, launcher):
    svc = PicFake()
    svc.down = True
    with client(tmp_path, launcher, svc=svc) as c:
        body = c.get("/api/health").json()
    assert body["server"] == "down" and body["send_to_preparer"] is True


def test_the_page_has_one_secondary_button_beside_the_export_button():
    page = (Path(rulz_sendto.__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
    assert '<button id="sendBtn" type="button" class="hidden"' in page and ">Send to Image Preparer</button>" in page
    export = page.index('id="exportBtnOpen"')
    assert 0 < page.index('id="sendBtn"') - export < 200
    assert "/send-to-preparer" in page and "send_to_preparer" in page
    assert 'id="sendBtn" type="button" class="hidden btn' not in page and "primary" not in page[page.index('id="sendBtn"'):][:300]


# ---- the page, in a real browser ---------------------------------------------------------------------------------


@pytest.fixture
def live_app(tmp_path, launcher):
    """The app on a real port of this PC (the model is a stand-in, the browser of the app is none)."""
    import uvicorn

    opened = launcher.opened
    app = create_app(settings(tmp_path), service=PicFake(), browser=object(), send_start=lambda link: opened.append(link))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    end = time.monotonic() + 20
    while not server.started:
        assert time.monotonic() < end, "the server did not start"
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}/"
    server.should_exit = True
    thread.join(20)


def _open_run(page, base):
    page.goto(base)
    page.get_by_role("button", name="View", exact=True).first.click()
    page.wait_for_selector("#resultsTabs:not(.hidden)")


def test_the_button_shows_for_a_finished_search_and_asks_the_launcher(tmp_path, launcher, live_app):
    from playwright.sync_api import sync_playwright

    three_pictures(tmp_path, status="cancelled")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            _open_run(page, live_app)
            page.wait_for_selector("#sendBtn:not(.hidden)", timeout=15000)
            assert page.inner_text("#sendBtn") == "Send to Image Preparer"
            assert "primary" not in (page.get_attribute("#sendBtn", "class") or "")
            page.click("#sendBtn")
            page.wait_for_function("document.getElementById('sendNote').textContent.includes('Asked the launcher')")
            note = page.inner_text("#sendNote")
            assert "3 pictures in RulZ Image Preparer" in note and "cancelled" in note and "incomplete" in note
            assert len(requests_in(launcher)) == 1 and len(launcher.opened) == 1
            (launcher.root / "launcher.lnk").unlink()  # the next poll hides the button again
            page.wait_for_selector("#sendBtn.hidden", state="attached", timeout=15000)
        finally:
            browser.close()


def _unlink_when_free(path):
    """Windows refuses to delete a picture while the server still sends it to the page."""
    end = time.monotonic() + 10
    while True:
        try:
            return path.unlink()
        except PermissionError:
            if time.monotonic() > end:
                raise
            time.sleep(0.05)


def test_the_page_shows_a_refusal_in_plain_words(tmp_path, launcher, live_app):
    from playwright.sync_api import sync_playwright

    folder = three_pictures(tmp_path)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            _open_run(page, live_app)
            page.wait_for_selector("#sendBtn:not(.hidden)", timeout=15000)
            for n in "abc":
                _unlink_when_free(folder / f"{n}.png")
            page.click("#sendBtn")
            page.wait_for_function("document.getElementById('sendNote').textContent.startsWith(\"Couldn't send\")")
            assert "None of the kept pictures" in page.inner_text("#sendNote")
            assert requests_in(launcher) == [] and launcher.opened == []
        finally:
            browser.close()


def test_the_button_stays_hidden_without_a_launcher(tmp_path, monkeypatch, live_app):
    from playwright.sync_api import sync_playwright

    monkeypatch.setenv("RULZ_SEND_DIR", "")
    three_pictures(tmp_path)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            _open_run(page, live_app)
            time.sleep(1.0)  # the page has asked /api/health by now
            assert page.is_hidden("#sendBtn")
        finally:
            browser.close()
