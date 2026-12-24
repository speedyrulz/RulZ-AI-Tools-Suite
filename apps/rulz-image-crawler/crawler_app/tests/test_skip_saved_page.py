"""1.20.0 feature 7 on the page, in a real browser: "Skip pictures already saved by past searches", the counter and its
list of the saved copies, for the current search and past ones."""

from __future__ import annotations

import json

from review_support import GREEN, RED, photos, tree_bytes, wait_until
from test_audit_2026_12b_server import WEB, Api, _live, _past, _ready_form, _title_is, _view, web  # noqa: F401
from test_removed_page import app  # noqa: F401  (the app on a real port, with a stand-in model)

BOX = "Skip pictures already saved by past searches"
SUMMARY = "#skippedSummary"


def scan(page, src, skip):
    """A folder scan started from the form, to its end."""
    page.check('input[name="source"][value="folder"]')
    page.fill("#folderPath", str(src))
    page.evaluate("""() => {
      document.getElementById('rubricBox').classList.remove('hidden');
      document.querySelector('.r-rubric').value = 'REQUIRE: red.';
      document.querySelector('.r-tag').value = 'red_shape';
    }""")
    page.get_by_role("checkbox", name=BOX).set_checked(skip)
    page.click("#startBtn")
    page.wait_for_selector("#newBtn", state="visible")


def summary_is(page, n):
    page.wait_for_function("t => document.getElementById('skippedSummary').textContent === t",
                           arg=f"Already saved earlier, skipped: {n}")


def rows(page):
    return page.locator("#skippedList li")


def test_a_second_search_skips_and_links_to_the_saved_copy(tmp_path, app, web):  # noqa: F811
    base, svc = app
    svc.release.set()
    src = photos(tmp_path, a=RED, d=GREEN)
    web.goto(base)
    web.evaluate("document.getElementById('rubricBox').classList.remove('hidden')")  # step 2 comes with a checklist
    box = web.get_by_role("checkbox", name=BOX)
    assert not box.is_checked()
    assert "Whatever the earlier search was for" in web.inner_text("#skipSavedHint")
    scan(web, src, False)
    assert web.is_hidden("#skippedBox")
    first = tree_bytes(tmp_path / "out")

    web.click("#newBtn")
    web.evaluate("document.getElementById('rubricBox').classList.remove('hidden')")
    box.focus()
    web.keyboard.press("Space")
    assert box.is_checked()
    scan(web, src, True)
    summary_is(web, 1)
    stat = web.locator(".stat", has_text="already saved earlier, skipped").locator("b")
    assert stat.inner_text() == "1"
    web.focus(SUMMARY)
    web.keyboard.press("Enter")
    web.wait_for_selector("#skippedList li")
    assert rows(web).count() == 1
    text = rows(web).inner_text()
    assert "a.png" in text and "200×150, the same file" in text
    link = rows(web).get_by_role("link")
    assert link.inner_text().startswith("Saved copy: ")
    assert web.request.get(base.rstrip("/") + link.get_attribute("href")).body() == (src / "a.png").read_bytes()
    for name, data in first.items():
        assert (tmp_path / "out" / name).read_bytes() == data, name

    web.goto(base)  # a past search now, read from disk
    wait_until(lambda: web.locator(".hrow").count() == 2, what="both searches listed")
    _view(web, 1)  # the older one skipped nothing
    _title_is(web, "Past search")
    assert web.is_hidden("#skippedBox")
    _view(web, 0)
    summary_is(web, 1)
    assert rows(web).count() == 0  # not read before it is opened
    web.click(SUMMARY)
    web.wait_for_selector("#skippedList li")
    assert rows(web).get_by_role("link").count() == 1


def test_the_list_shows_text_as_text_says_what_is_gone_and_how_much_is_left_out(web):  # noqa: F811
    api = Api(web)
    _past(api, "one")
    api.answers["GET /api/history/one"]["stats"] = {"already_saved": 1500}
    api.answers["GET /api/history/one/already-saved"] = {"total": 1500, "problem": "", "pictures": [
        {"url": "<img src=x onerror=window.bad=1>", "page": "javascript:window.bad=2", "width": None, "height": None,
         "same": False, "run": "<b>r</b>", "file": "<i>f</i>.png", "link": None},
        {"url": "https://e.com/p.jpg", "page": "https://e.com/page", "width": 30, "height": 20, "same": True,
         "run": "old", "file": "p.jpg", "link": "/api/history/old/files/p.jpg"}]}
    web.goto("http://crawler.test/")
    _view(web, 0)
    summary_is(web, 1500)
    web.click(SUMMARY)
    web.wait_for_selector("#skippedList li")
    first, second = rows(web).nth(0), rows(web).nth(1)
    assert first.inner_text() == ("<img src=x onerror=window.bad=1> (a resized or re-compressed copy) · "
                                  "The saved copy is gone")
    assert first.locator("a").count() == 0 and web.locator("#skippedList img, #skippedList b").count() == 0
    assert second.get_by_role("link", name="Saved copy: old/p.jpg").get_attribute("href") == "/api/history/old/files/p.jpg"
    assert second.get_by_role("link", name="Source page").get_attribute("href") == "https://e.com/page"
    assert web.inner_text("#skippedNote") == "The first 2 of 1500 are listed."
    assert web.evaluate("window.bad") is None


def test_an_unreadable_list_is_said_and_an_old_search_has_no_counter(web):  # noqa: F811
    api = Api(web)
    _past(api, "one", "old")
    api.answers["GET /api/history/one"]["stats"] = {"already_saved": 2}
    api.answers["GET /api/history/one/already-saved"] = {
        "total": 0, "pictures": [], "problem": "The list of skipped pictures could not be read."}
    web.goto("http://crawler.test/")
    _view(web, 0)
    web.click(SUMMARY)
    web.wait_for_function("document.getElementById('skippedNote').textContent.includes('could not be read')")
    _view(web, 1)  # made before 1.20.0: no such count at all
    _title_is(web, "Old")
    assert web.is_hidden("#skippedBox") and rows(web).count() == 0 and web.inner_text("#skippedNote") == ""


def test_a_late_list_of_another_search_is_dropped(web):  # noqa: F811
    api = Api(web)
    _past(api, "one", "two")
    for n in ("one", "two"):
        api.answers[f"GET /api/history/{n}"]["stats"] = {"already_saved": 1}
    api.answers["GET /api/history/one/already-saved"] = ["hold"]
    api.answers["GET /api/history/two/already-saved"] = {"total": 1, "problem": "", "pictures": [
        {"url": "two.png", "page": "", "width": 1, "height": 1, "same": True, "run": "r", "file": "two.png", "link": None}]}
    web.goto("http://crawler.test/")
    _view(web, 0)
    _title_is(web, "One")
    web.click(SUMMARY)
    held = api.held("GET /api/history/one/already-saved")
    _view(web, 1)
    _title_is(web, "Two")
    web.click(SUMMARY)
    web.wait_for_selector("#skippedList li")
    api.reply(held, {"total": 1, "problem": "", "pictures": [
        {"url": "one.png", "page": "", "width": 1, "height": 1, "same": True, "run": "r", "file": "one.png", "link": None}]})
    web.wait_for_timeout(300)
    assert rows(web).count() == 1 and "two.png" in rows(web).inner_text()


def test_the_list_of_a_running_search_grows_and_keeps_the_keyboard_place(web):  # noqa: F811
    api = Api(web)
    run = _live(api)
    one = {"url": "1.png", "page": "", "width": 1, "height": 1, "same": True, "run": "r", "file": "1.png",
           "link": "/api/history/r/files/1.png"}
    two = dict(one, url="2.png", file="2.png", link="/api/history/r/files/2.png")

    def stream(count):  # reconnects at once, so the next answer is read soon
        data = json.dumps({"run": dict(run, stats={"already_saved": count})})
        api.answers["GET /api/runs/r1/events"] = f"retry: 100\nevent: snapshot\ndata: {data}\n\n"

    stream(1)
    api.answers["GET /api/runs"] = [{"id": "r1", "status": "running"}]
    api.answers["GET /api/history/live/already-saved"] = {"total": 1, "problem": "", "pictures": [one]}
    web.goto("http://crawler.test/")
    summary_is(web, 1)
    assert web.locator(".stat", has_text="already saved earlier, skipped").count() == 1
    web.click(SUMMARY)
    web.wait_for_selector("#skippedList li")
    web.focus("#skippedList a")
    api.answers["GET /api/history/live/already-saved"] = {"total": 2, "problem": "", "pictures": [one, two]}
    stream(2)
    summary_is(web, 2)
    wait_until(lambda: rows(web).count() == 2, what="the new row")
    assert web.evaluate("document.activeElement.getAttribute('href')") == one["link"]
    assert web.evaluate("document.getElementById('skippedBox').open")


def test_the_form_sends_the_box_and_a_search_shown_again_restores_it(web):  # noqa: F811
    api = Api(web)
    api.answers["POST /api/queue"] = {}
    web.goto("http://crawler.test/")
    _ready_form(web, url="https://example.com/")
    web.evaluate("document.querySelector('.r-tag').value = 'red'")
    for expected in (False, True):
        web.get_by_role("checkbox", name=BOX).set_checked(expected)
        web.click("#queueBtn")
        for _ in range(100):
            if len(api.sent) == 1 + expected:
                break
            web.wait_for_timeout(50)  # lets the made-up server answer
        assert api.sent[-1][1]["skip_saved"] is expected

    for options, expected in ((dict(WEB, skip_saved=True), True), (WEB, False)):
        _live(api, options=options)
        api.answers["GET /api/runs"] = [{"id": "r1", "status": "running"}]
        web.goto("http://crawler.test/")
        web.wait_for_function("document.getElementById('url').disabled")
        assert web.is_checked("#skipSaved") is expected


def test_the_folder_made_after_the_page_connected_gives_the_list_and_its_place(web):  # noqa: F811
    """Looking through past searches comes before the run folder: the first snapshot names none."""
    api = Api(web)
    run = _live(api, status="starting")
    run["folder"] = None

    def event(kind, **data):
        return f"event: {kind}\ndata: {json.dumps(data)}\n\n"

    first = "retry: 60000\n" + event("snapshot", run=run)
    api.answers["GET /api/runs/r1/events"] = (
        first + event("folder", folder="/out/live") + event("stats", stats={"already_saved": 1}, current_page=None))
    api.answers["GET /api/runs"] = [{"id": "r1", "status": "running"}]
    api.answers["GET /api/history/live/already-saved"] = {"total": 1, "problem": "", "pictures": [
        {"url": "1.png", "page": "", "width": 1, "height": 1, "same": True, "run": "r", "file": "1.png", "link": None}]}
    web.goto("http://crawler.test/")
    summary_is(web, 1)
    assert web.inner_text("#folder") == "Saved to: /out/live"
    web.click(SUMMARY)
    web.wait_for_selector("#skippedList li")
