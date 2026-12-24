"""1.22.0 feature 10 on the page, in a real browser: the "Press Load more and collect while scrolling" box, off with a
saved sign-in, what is sent, what a reload puts back, and the counter of the presses."""

from __future__ import annotations

import json

from review_support import wait_until
from test_audit_2026_12b_server import WEB, Api, _live, _ready_form, web  # noqa: F401
from test_removed_page import app  # noqa: F401  (the app on a real port, with a stand-in model)

BOX = "Press Load more and collect while scrolling"
SITE = "https://example.com/"
SIGNED_IN = {"site": "example.com", "saved": True}


def box(page):
    return page.get_by_role("checkbox", name=BOX)


def ready(page, api):
    page.goto("http://crawler.test/")
    _ready_form(page, url="")
    page.evaluate("""() => {
      document.querySelector('.r-tag').value = 'red';
      document.querySelector('#ruleBlocks > *').classList.remove('hidden');  // else step 2 hides again after a test
    }""")


def address(page, api, saved):
    """The address typed, and the answer about its saved sign-in on the page."""
    api.answers["GET /api/signins/check"] = SIGNED_IN if saved else {"site": "example.com", "saved": False}
    page.fill("#url", "")
    page.wait_for_selector("#signinUse", state="hidden")
    page.fill("#url", SITE)
    if saved:
        page.wait_for_selector("#signinUse", state="visible")


def queued(page, api):
    """The request "Add to queue" sends."""
    before = len(api.sent)
    page.click("#queueBtn")
    wait_until(lambda: page.wait_for_timeout(50) or len(api.sent) > before, what="the request")  # lets the answer come
    path, body = api.sent[-1]
    assert path == "/api/queue"
    return body


def started(api, run_id, status="running", stats=None, **options):
    """A search as the page finds it running; `status`: what its events then say."""
    run = _live(api, run_id, options={**WEB, **options})
    run["stats"] = stats or {}
    api.answers[f"GET /api/runs/{run_id}/events"] = (
        "retry: 60000\nevent: snapshot\ndata: " + json.dumps({"run": dict(run, status=status)}) + "\n\n")
    return run


def reload_on(page, api, run_id="r1"):
    api.answers["GET /api/runs"] = [{"id": run_id, "status": "running"}]
    page.goto("http://crawler.test/")
    page.wait_for_function("document.getElementById('url').disabled")


def test_the_box_is_off_named_for_the_keyboard_and_only_for_websites(tmp_path, app, web):  # noqa: F811
    base, _ = app
    web.goto(base)
    web.evaluate("document.getElementById('rubricBox').classList.remove('hidden')")  # step 2 comes with a checklist
    assert box(web).is_enabled() and not box(web).is_checked()
    assert web.get_attribute("#loadMore", "aria-describedby") == "loadMoreHint"
    hint = web.inner_text("#loadMoreHint")
    assert "Not used with a saved sign-in" in hint and "English labels only" in hint
    box(web).focus()
    web.keyboard.press("Space")
    assert box(web).is_checked()
    web.check('input[name="source"][value="folder"]')
    assert web.is_hidden("#loadMore") and web.is_hidden("#loadMoreHint")
    web.check('input[name="source"][value="web"]')
    assert box(web).is_checked()


def test_what_is_sent_and_a_saved_sign_in_turns_it_off_and_gives_the_tick_back(web):  # noqa: F811
    api = Api(web)
    api.answers["POST /api/queue"] = {}
    ready(web, api)
    address(web, api, False)
    assert queued(web, api)["load_more"] is False
    box(web).check()
    assert queued(web, api)["load_more"] is True

    address(web, api, True)  # ticked by default when it appears
    assert web.is_checked("#useSignin")
    assert box(web).is_disabled() and not box(web).is_checked()
    assert "Off while \u201cUse my saved sign-in\u201d is ticked" in web.inner_text("#loadMoreHint")
    body = queued(web, api)
    assert body["use_signin"] is True and body["load_more"] is False

    web.uncheck("#useSignin")
    assert box(web).is_enabled() and box(web).is_checked()
    assert "Off while" not in web.inner_text("#loadMoreHint")
    body = queued(web, api)
    assert body["use_signin"] is False and body["load_more"] is True
    web.check("#useSignin")
    assert box(web).is_disabled() and not box(web).is_checked()

    address(web, api, False)  # a site without a saved sign-in: the tick comes back
    assert box(web).is_enabled() and box(web).is_checked()

    box(web).uncheck()
    address(web, api, True)
    web.uncheck("#useSignin")
    assert not box(web).is_checked()  # never ticked by itself

    web.check('input[name="source"][value="folder"]')
    web.fill("#folderPath", "pictures")
    assert not queued(web, api).get("load_more", False)


def test_the_first_press_of_start_shows_a_new_sign_in_and_nothing_is_sent_as_pressing(web):  # noqa: F811
    api = Api(web)
    api.answers["POST /api/runs"] = {"run_id": "r2"}
    ready(web, api)
    box(web).check()
    api.answers["GET /api/signins/check"] = SIGNED_IN
    web.fill("#url", SITE)
    web.click("#startBtn")  # before the delayed check has run
    web.wait_for_selector("#signinUse", state="visible")
    web.wait_for_function("!document.getElementById('startBtn').disabled")
    assert not api.sent and box(web).is_disabled() and not box(web).is_checked()
    started(api, "r2", use_signin=True)
    web.click("#startBtn")
    web.wait_for_function("document.getElementById('url').disabled")
    assert api.sent[-1][1]["use_signin"] is True and api.sent[-1][1]["load_more"] is False


def test_a_reload_puts_the_box_back(web):  # noqa: F811
    api = Api(web)
    for options, expected in ((dict(load_more=True), True), (dict(load_more=False), False), ({}, False)):
        started(api, "r1", **options)  # {}: a search from before 1.22.0
        reload_on(web, api)
        assert web.is_checked("#loadMore") is expected
        assert web.is_disabled("#loadMore")  # a search is running


def test_a_signed_in_search_shown_again_has_it_off(web):  # noqa: F811
    api = Api(web)
    api.answers["GET /api/signins/check"] = SIGNED_IN
    started(api, "r1", use_signin=True, load_more=False)
    reload_on(web, api)
    web.wait_for_selector("#signinUse", state="visible")
    assert web.is_checked("#useSignin")
    assert box(web).is_disabled() and not box(web).is_checked()


def test_a_sign_in_check_that_answers_during_a_search_leaves_it_off_limits(web):  # noqa: F811
    api = Api(web)
    api.answers["GET /api/signins/check"] = ["hold"]
    started(api, "r1", load_more=True)
    reload_on(web, api)
    held = api.held("GET /api/signins/check")
    with web.expect_response("**/api/signins/check*"):
        api.reply(held, {"site": "example.com", "saved": False})
    web.wait_for_timeout(100)  # the page reads it
    assert box(web).is_disabled() and box(web).is_checked()


def test_new_search_gives_the_box_back_or_keeps_it_off_for_a_sign_in(web):  # noqa: F811
    api = Api(web)
    started(api, "r1", status="done", load_more=True)
    api.answers["GET /api/runs"] = [{"id": "r1", "status": "running"}]  # it ends as the page connects
    web.goto("http://crawler.test/")
    web.wait_for_selector("#newBtn", state="visible")
    assert box(web).is_disabled()
    web.click("#newBtn")
    assert box(web).is_enabled() and box(web).is_checked()

    api.answers["GET /api/signins/check"] = SIGNED_IN
    started(api, "r1", status="done", use_signin=True)
    web.goto("http://crawler.test/")
    web.wait_for_selector("#newBtn", state="visible")
    web.wait_for_selector("#signinUse", state="visible")
    web.click("#newBtn")
    assert web.is_enabled("#url")
    assert box(web).is_disabled() and not box(web).is_checked()


def test_after_a_test_of_20_pictures_the_box_is_as_the_sign_in_says(web):  # noqa: F811
    api = Api(web)
    api.answers["POST /api/test"] = {"run_id": "r2"}
    ready(web, api)
    for saved in (False, True):
        address(web, api, False)
        box(web).check()
        address(web, api, saved)
        started(api, "r2", status="done", sample=True, load_more=not saved, use_signin=saved)
        web.wait_for_function("!document.getElementById('testBtn').disabled")
        with web.expect_response("**/api/runs/r2/events"):
            web.click("#testBtn")
        web.wait_for_selector("#testPanel", state="visible")
        web.wait_for_function("!document.getElementById('url').disabled")
        assert api.sent[-1][0] == "/api/test" and api.sent[-1][1]["load_more"] is (not saved)
        assert box(web).is_enabled() is (not saved)
        assert box(web).is_checked() is (not saved)
    web.uncheck("#useSignin")
    assert box(web).is_enabled() and box(web).is_checked()


def test_the_presses_are_counted_live_and_only_when_there_are_some(web):  # noqa: F811
    api = Api(web)
    stat = web.locator(".stat", has_text="Load more presses")
    run = started(api, "r1", stats={"load_more_clicks": 0}, load_more=True)
    reload_on(web, api)
    web.wait_for_selector(".stat")
    assert stat.count() == 0

    data = json.dumps({"run": run})
    more = json.dumps({"stats": {"load_more_clicks": 7}, "current_page": None})
    api.answers["GET /api/runs/r1/events"] = (
        f"retry: 60000\nevent: snapshot\ndata: {data}\n\nevent: stats\ndata: {more}\n\n")
    reload_on(web, api)
    stat.wait_for()
    assert stat.locator("b").inner_text() == "7"
