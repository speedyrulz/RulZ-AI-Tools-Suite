"""1.20.0 feature 3 on the page, in a real browser: ticking finished searches under Past searches, and the export window
for several of them."""

from __future__ import annotations

import json
import shutil
import threading
import time

import pytest
import uvicorn
from review_support import settings, tree_bytes, wait_until
from test_audit_2026_12b_server import WEB, Api, _past, _title_is, _view, web  # noqa: F401
from test_combined_export import BIG, FLAT, SMALL, THREE, TWO, record, search
from test_dataset_export import ExportFake

from crawler_app.server import create_app

TITLE_ONE = "Export as training dataset"
TITLE_SEVERAL = "Export selected searches as one dataset"


@pytest.fixture
def app(tmp_path):
    """The app on a real port of this PC, with a stand-in model that writes captions: its address."""
    st = settings(tmp_path, export_settings_path=tmp_path / "export_settings.json")
    server = uvicorn.Server(uvicorn.Config(create_app(st, service=ExportFake(), browser=object()),
                                           host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    end = time.monotonic() + 20
    while not server.started:
        assert time.monotonic() < end, "the server did not start"
        time.sleep(0.02)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/"
    server.should_exit = True
    thread.join(20)


def button(page, name):
    return page.get_by_role("button", name=name, exact=True)


def ticks(page):
    return page.get_by_role("checkbox", name="Select for one dataset:")


def says(page, element, text):
    page.wait_for_function("([i, t]) => document.getElementById(i).textContent.includes(t)", arg=[element, text])


def three_searches(tmp_path):
    """"one" and "two" share a picture (one smaller), and THREE, which was removed from "one"; "zed" is another."""
    return [
        search(tmp_path, "one", {"a.jpg": BIG, "flat.png": FLAT, "three.jpg": THREE}, removed=["three.jpg"], dhash=False,
               started="2026-12-03T10:00:00"),
        search(tmp_path, "two", {"a2.jpg": SMALL, "b.jpg": TWO, "three.jpg": THREE}, dhash=False,
               started="2026-12-02T10:00:00"),
        search(tmp_path, "zed", {"flat.png": FLAT}, started="2026-12-01T10:00:00"),
    ]


def test_tick_searches_and_export_them_as_one_dataset(tmp_path, app, web):  # noqa: F811
    one, two, zed = three_searches(tmp_path)
    web.goto(app)
    wait_until(lambda: ticks(web).count() == 3, what="the searches listed")
    export = button(web, "Export selected as one dataset")
    assert export.is_disabled() and "two or more" in web.inner_text("#pickedNote")
    ticks(web).nth(0).focus()
    web.keyboard.press("Space")
    assert export.is_disabled() and web.inner_text("#pickedNote") == "1 selected: tick one more."
    ticks(web).nth(1).check()
    ticks(web).nth(2).check()
    assert export.is_enabled() and web.inner_text("#pickedNote") == "3 selected"

    # the list drawn again keeps the ticks and the keyboard's place, and forgets a search that is gone
    ticks(web).nth(1).focus()
    shutil.rmtree(zed)
    web.evaluate("document.getElementById('historyRefresh').click()")
    wait_until(lambda: ticks(web).count() == 2, what="one search fewer")
    assert web.inner_text("#pickedNote") == "2 selected"
    assert ticks(web).nth(0).is_checked() and ticks(web).nth(1).is_checked()
    assert web.evaluate("document.activeElement.dataset.pick") == "two"

    before = {**tree_bytes(one), **{f"two/{k}": v for k, v in tree_bytes(two).items()}}
    export.focus()
    web.keyboard.press("Enter")
    web.wait_for_selector("#exportDialog[open]")
    assert web.inner_text("#exportTitle") == TITLE_SEVERAL
    says(web, "exEstimate", "still to be compared")
    says(web, "exRemovedText", "1 picture you removed in one of these searches is still kept in another.")
    record_box = web.get_by_role("checkbox", name="Save a source record file")
    assert not record_box.is_checked() and "web addresses" in web.inner_text("#exRecordHint")
    leave = web.get_by_role("checkbox", name="Leave such pictures out")
    assert not leave.is_checked()

    target = tmp_path / "set"
    web.fill("#exTarget", str(target))
    record_box.check()
    button(web, "Start export").click()
    says(web, "exSummary", "Finished: 4 pictures written")
    assert web.inner_text("#exportTitle") == TITLE_SEVERAL
    message = web.inner_text("#exMessage")
    assert "1 repeat left out." in message and "still kept in another" in message
    assert len(record(target)["pictures"]) == 4

    assert web.inner_text("#exLeftSummary") == "Pictures left out: 1"
    web.focus("#exLeftSummary")
    web.keyboard.press("Enter")
    web.wait_for_selector("#exLeftList li")
    rows = web.locator("#exLeftList li")
    assert rows.count() == 1 and "a repeat of one/a.jpg, saved as " in rows.inner_text()
    link = rows.filter(has_text="two/a2.jpg").get_by_role("link", name="one/a.jpg")
    assert web.request.get(app.rstrip("/") + link.get_attribute("href")).body() == BIG
    after = {**tree_bytes(one), **{f"two/{k}": v for k, v in tree_bytes(two).items()}}
    assert after == before

    # again, leaving the removed picture out; the box of the record is remembered, the other choice is not
    button(web, "Close").click()
    export.click()
    says(web, "exEstimate", "4 pictures")
    assert web.is_checked("#exRecord") and not leave.is_checked() and web.is_hidden("#exProgress")
    assert "still to be compared" not in web.inner_text("#exEstimate")
    leave.check()
    says(web, "exEstimate", "3 pictures")
    web.fill("#exTarget", str(tmp_path / "set2"))
    button(web, "Start export").click()
    says(web, "exSummary", "Finished: 3 pictures written")
    assert "1 picture you removed from one of these searches was left out." in web.inner_text("#exMessage")
    button(web, "Close").click()

    # one search alone is exported as before, with the record box
    web.locator(".hrow", has=web.locator('input[data-pick="two"]')).get_by_role("button", name="View").click()
    web.wait_for_selector("#exportBtnOpen", state="visible")
    web.click("#exportBtnOpen")
    says(web, "exEstimate", "3 pictures, about")
    assert web.inner_text("#exportTitle") == TITLE_ONE
    assert web.is_hidden("#exRemovedBox") and web.is_checked("#exRecord")
    web.fill("#exTarget", str(tmp_path / "single"))
    button(web, "Start export").click()
    says(web, "exSummary", "Finished: 3 pictures written")
    assert web.inner_text("#exportTitle") == TITLE_ONE and web.is_hidden("#exLeftBox")


def job(**extra) -> dict:
    return {"id": "j1", "run": "", "runs": ["one", "two"], "target": "D:\\set", "status": "preparing", "done": 0,
            "total": 0, "written": 0, "skipped": {"small": 0, "refused": 0, "failed": 0}, "message": "Looking for repeats",
            "estimate_s": 6, "prepared": 0, "to_prepare": 0, "duplicates": 0, "removed_elsewhere": 0, "left_out": 0,
            **extra}


ESTIMATE = {"total": 2, "duplicates": 0, "removed_elsewhere": 0, "unchecked": 0, "estimate_s": 6}


def window(web, **answers):  # noqa: F811
    """The export window for two searches of a made-up server."""
    api = Api(web)
    _past(api, "one", "two")
    api.answers["GET /api/export-settings"] = {"default_caption_prompt": "p"}
    api.answers["POST /api/export-settings"] = {}
    api.answers["POST /api/export-datasets/estimate"] = ESTIMATE
    api.answers.update(answers)
    web.goto("http://crawler.test/")
    wait_until(lambda: ticks(web).count() == 2, what="the searches listed")
    for i in range(2):
        ticks(web).nth(i).check()
    button(web, "Export selected as one dataset").click()
    web.wait_for_selector("#exportDialog[open]")
    return api


def test_preparing_shows_progress_and_can_be_cancelled(web):  # noqa: F811
    api = window(web)
    api.answers["POST /api/export-datasets"] = job()
    api.answers["GET /api/export/j1"] = job(prepared=3, to_prepare=120,
                                            message="Looking for repeats: 3 of 120 older pictures")
    api.answers["POST /api/export/j1/cancel"] = job(prepared=3, to_prepare=120,
                                                   message="Cancelling: nothing is written.")
    says(web, "exEstimate", "2 pictures")
    assert web.is_hidden("#exRemovedBox")
    web.fill("#exTarget", "D:\\set")
    button(web, "Start export").click()
    says(web, "exMessage", "3 of 120 older pictures")
    assert web.inner_text("#exStatus") == "Preparing…"
    assert web.evaluate("[document.getElementById('exBar').value, document.getElementById('exBar').max]") == [3, 120]
    sent = dict(api.sent)["/api/export-datasets"]
    assert sent["runs"] == ["one", "two"] and sent["leave_out_removed"] is False and sent["record_sources"] is False
    assert "min_confidence" not in sent and "tag" not in sent
    assert web.evaluate("document.activeElement.id") == "exCancel"

    api.answers["GET /api/export/j1"] = job(prepared=3, to_prepare=120, message="Cancelling: nothing is written.")
    web.keyboard.press("Enter")
    says(web, "exMessage", "Cancelling")
    assert web.is_disabled("#exCancel")
    api.answers["GET /api/export/j1"] = job(status="cancelled", message="Cancelled. Nothing was written.")
    says(web, "exSummary", "Cancelled.")
    assert web.inner_text("#exSummary") == "Cancelled." and web.is_hidden("#exCancel") and web.is_hidden("#exLeftBox")
    assert web.evaluate("document.activeElement.id") == "exDone"


def test_an_export_started_earlier_is_followed_while_it_prepares(web):  # noqa: F811
    api = window(web)
    api.answers["POST /api/export-datasets"] = (409, {"detail": "An export is already running."})
    api.answers["GET /api/export-running"] = {"export": job()}
    api.answers["GET /api/export/j1"] = job()
    web.fill("#exTarget", "D:\\set")
    button(web, "Start export").click()
    says(web, "exMessage", "started earlier")
    assert web.is_visible("#exCancel") and web.is_enabled("#exCancel") and web.inner_text("#exportTitle") == TITLE_SEVERAL
    web.keyboard.press("Escape")
    button(web, "Export selected as one dataset").click()  # still followed: shown again, still preparing
    assert web.is_visible("#exProgress") and web.is_visible("#exCancel")


def test_the_left_out_list_shows_names_as_text_and_every_reason(web):  # noqa: F811
    api = window(web)
    api.answers["POST /api/export-datasets"] = job()
    api.answers["GET /api/export/j1"] = job(status="done", total=1, done=1, written=1, left_out=1500,
                                            message="1 written. <b>bold</b>")
    bad = "<img src=x onerror=window.bad=1>.jpg"
    reasons = ["removed", "small", "refused", "failed", "not_reached"]
    api.answers["GET /api/export/j1/left-out"] = {"total": 1500, "pictures": [
        {"search": "two", "source_file": bad, "reason": "duplicate", "link": None,
         "kept_as": {"search": "one", "source_file": "k.jpg", "file": None, "link": "/api/history/one/files/k.jpg"}},
        *({"search": "one", "source_file": f"{r}.jpg", "reason": r, "link": None, "kept_as": None} for r in reasons)]}
    web.fill("#exTarget", "D:\\set")
    button(web, "Start export").click()
    says(web, "exLeftSummary", "1500")
    assert web.inner_text("#exMessage") == "1 written. <b>bold</b>"
    web.click("#exLeftSummary")
    web.wait_for_selector("#exLeftList li")
    texts = web.locator("#exLeftList li").all_inner_texts()
    assert texts[0] == f"two/{bad} · a repeat of one/k.jpg, which was not written either"
    assert [t.split(" · ")[1] for t in texts[1:]] == [
        "you removed it in another of these searches", "smaller than your minimum size", "no caption",
        "it could not be read or saved", "the export ended before it"]
    assert web.locator("#exLeftList img").count() == 0 and web.evaluate("window.bad") is None
    assert web.inner_text("#exLeftNote") == "The first 6 of 1500 are listed."


def test_a_late_estimate_of_a_closed_window_is_dropped_and_a_refusal_is_said(web):  # noqa: F811
    api = window(web, **{"POST /api/export-datasets/estimate": ["hold"]})
    held = api.held("POST /api/export-datasets/estimate")
    button(web, "Close").click()
    api.answers["POST /api/export-datasets/estimate"] = (409, {"detail": "two is still running."})
    api.answers["POST /api/export/estimate"] = {"total": 1, "estimate_s": 3}
    _view(web, 0)
    _title_is(web, "One")
    web.click("#exportBtnOpen")
    says(web, "exEstimate", "1 picture, about")
    api.reply(held, ESTIMATE | {"total": 99, "removed_elsewhere": 4})
    web.wait_for_timeout(300)
    assert "99" not in web.inner_text("#exEstimate") and web.is_hidden("#exRemovedBox")
    assert web.inner_text("#exportTitle") == TITLE_ONE
    button(web, "Close").click()
    button(web, "Export selected as one dataset").click()
    says(web, "exEstimate", "Could not estimate: two is still running.")
    assert web.is_hidden("#exRemovedBox")


def test_an_export_that_ends_while_the_window_is_closed_is_shown_once(web):  # noqa: F811
    api = window(web)
    api.answers["POST /api/export-datasets"] = api.answers["GET /api/export/j1"] = job()
    web.fill("#exTarget", "D:\\set")
    button(web, "Start export").click()
    says(web, "exMessage", "Looking for repeats")
    web.keyboard.press("Escape")
    api.answers["GET /api/export/j1"] = job(status="done", total=1, done=1, written=1, left_out=2, message="1 written.")
    says(web, "exSummary", "Finished: 1 picture written")
    export = button(web, "Export selected as one dataset")
    export.click()
    assert web.is_visible("#exProgress") and web.inner_text("#exLeftSummary") == "Pictures left out: 2"
    assert web.evaluate("document.activeElement.id") == "exDone"
    button(web, "Close").click()
    export.click()  # seen: the form again
    web.wait_for_selector("#exTarget", state="visible")
    assert web.is_hidden("#exProgress")
