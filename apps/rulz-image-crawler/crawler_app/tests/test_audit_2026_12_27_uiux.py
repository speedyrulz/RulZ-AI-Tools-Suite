"""UI/UX audit of 2026-12-27, the page in a real browser against a made-up API: where the keyboard goes when the focused
button is turned off or hidden, Esc in the inline questions, and what the page says when the app itself is gone."""

from __future__ import annotations

import pytest
from test_audit_2026_12b_server import WEB, Api, _live, _past, _ready_form, _review_of, _view, web  # noqa: F401

HOME = "http://crawler.test/"
EVENTS = "() => { window.EventSource = class { constructor() { window.es = this; this.on = {}; this.readyState = 1; }" \
         " addEventListener(t, f) { this.on[t] = f; } close() {}" \
         " say(t, d) { this.on[t]({ data: JSON.stringify(d) }); } }; }"


def focus_is(page, element_id):
    page.wait_for_function("id => document.activeElement.id === id", arg=element_id)


def press(page, selector, key="Enter"):
    page.focus(selector)
    page.keyboard.press(key)


def say(page, status, options=WEB, run_id="r1"):
    """The running search's stream says so: as its first answer, or as a change of status."""
    page.evaluate("([t, d]) => window.es.say(t, d)", ["snapshot", {"run": {
        "id": run_id, "status": status, "message": "", "options": options, "matches": [], "stats": {}, "errors": [],
        "current_page": None, "folder": "/out/live"}}])


def start_page(page):
    page.add_init_script(f"({EVENTS})()")
    api = Api(page)
    page.goto(HOME)
    ready(page)
    return api


def ready(page):
    """Steps 1 and 2 as if a checklist had been generated."""
    _ready_form(page, url="https://example.com/")
    page.evaluate("""() => { document.querySelector('.rule-block').classList.remove('hidden');
      document.querySelector('.d-prompt').value = 'red'; document.querySelector('.r-tag').value = 'red'; }""")


def test_a_mark_keeps_the_keyboard_on_its_button(web):  # noqa: F811
    api = Api(web)
    _past(api, "one")
    web.goto(HOME)
    _review_of(web, 0, "One")
    for expected in ("false", "true"):  # the made-up review starts with this picture marked Wrong
        api.answers["POST /api/history/one/labels"] = ["hold"]
        press(web, ".mark-wrong") if expected == "false" else web.keyboard.press("Enter")
        route = api.held("POST /api/history/one/labels")
        web.wait_for_timeout(150)  # the browser has dropped the focus of the button that was turned off
        api.reply(route, {"stats": None})
        web.wait_for_function("() => document.activeElement.classList.contains('mark-wrong')")
        assert web.get_attribute(".mark-wrong", "aria-pressed") == expected


def test_a_mark_does_not_take_the_keyboard_back_from_somewhere_else(web):  # noqa: F811
    api = Api(web)
    _past(api, "one")
    api.answers["POST /api/history/one/labels"] = ["hold"]
    web.goto(HOME)
    _review_of(web, 0, "One")
    press(web, ".mark-wrong")
    route = api.held("POST /api/history/one/labels")
    web.focus("#tabMatches")
    api.reply(route, {"stats": None})
    web.wait_for_function("() => !document.querySelector('.mark-wrong').disabled")
    assert web.evaluate("document.activeElement.id") == "tabMatches"


def test_start_pause_resume_and_the_end_hand_the_keyboard_on(web):  # noqa: F811
    api = start_page(web)
    for run_id in ("r1", "r2"):  # the second start: Pause is still hidden from the end of the first
        api.answers["POST /api/runs"] = {"run_id": run_id}
        _live(api, run_id)
        press(web, "#startBtn")
        web.wait_for_function("() => window.es && document.getElementById('url').disabled")
        web.wait_for_timeout(100)
        say(web, "running", run_id=run_id)
        focus_is(web, "pauseBtn")
        api.answers[f"POST /api/runs/{run_id}/pause"] = {"status": "paused"}
        api.answers[f"POST /api/runs/{run_id}/resume"] = {"status": "running"}
        web.keyboard.press("Enter")
        focus_is(web, "resumeBtn")
        web.keyboard.press("Enter")
        focus_is(web, "pauseBtn")
        say(web, "done", run_id=run_id)
        focus_is(web, "newBtn")
        web.keyboard.press("Enter")
        web.evaluate("window.es = null")


def test_a_test_run_gives_the_keyboard_back_to_its_button(web):  # noqa: F811
    api = start_page(web)
    api.answers["POST /api/test"] = {"run_id": "t1"}
    sample = {**WEB, "sample": True}
    _live(api, "t1", sample)
    press(web, "#testBtn")
    web.wait_for_function("() => !!window.es")
    say(web, "running", sample, "t1")
    focus_is(web, "pauseBtn")
    say(web, "done", sample, "t1")
    focus_is(web, "testBtn")


def test_the_end_of_a_search_does_not_move_the_page(web):  # noqa: F811
    api = start_page(web)
    api.answers["POST /api/test"] = {"run_id": "t1"}
    sample = {**WEB, "sample": True}
    _live(api, "t1", sample)
    press(web, "#testBtn")
    web.wait_for_function("() => !!window.es")
    say(web, "running", sample, "t1")
    focus_is(web, "pauseBtn")
    web.wait_for_timeout(1000)  # the page's own smooth scroll to the progress is over
    web.evaluate("document.body.style.paddingBottom = '3000px'; scrollTo(0, 2500)")
    before = web.evaluate("scrollY")
    say(web, "done", sample, "t1")
    focus_is(web, "testBtn")
    web.wait_for_timeout(300)
    assert before > 1000 and web.evaluate("scrollY") == before


def test_a_refused_start_and_a_status_while_you_are_elsewhere(web):  # noqa: F811
    api = start_page(web)
    api.answers["POST /api/runs"] = (400, {"detail": "no such site"})
    press(web, "#startBtn")
    web.wait_for_selector("#startError:not(.hidden)")
    focus_is(web, "startBtn")
    api.answers["POST /api/runs"] = {"run_id": "r1"}
    _live(api)
    web.keyboard.press("Enter")
    web.wait_for_function("() => !!window.es")
    say(web, "running")
    focus_is(web, "pauseBtn")
    web.focus("#themeBtn")
    say(web, "paused")
    say(web, "done")
    assert web.evaluate("document.activeElement.id") == "themeBtn"


@pytest.mark.parametrize("opener, form, cancel", [("#deleteSavedBtn", "#deleteForm", "#deleteCancelBtn"),
                                                  ("#renameSavedBtn", "#renameForm", "#renameCancelBtn")])
def test_esc_and_cancel_close_a_saved_checklist_question_and_go_back(web, opener, form, cancel):  # noqa: F811
    api = Api(web)
    api.answers["GET /api/checklists"] = {"checklists": [{"name": "hands", "prompt": "hands", "tag_id": "hands", "rubric": "r"}]}
    web.goto(HOME)
    web.wait_for_selector(opener, state="visible")
    for leave in (lambda: web.keyboard.press("Escape"), lambda: press(web, cancel)):
        press(web, opener)
        web.wait_for_selector(form, state="visible")
        leave()
        assert web.is_hidden(form)
        focus_is(web, opener[1:])
    assert api.sent == []


def test_esc_and_cancel_close_the_replace_question_and_go_back(web):  # noqa: F811
    api = start_page(web)
    api.answers["POST /api/checklists"] = (409, {"detail": "A checklist named 'hands' already exists."})
    web.evaluate("document.querySelector('.r-save-name').value = 'hands'")
    for key in ("Escape", "Enter"):  # Enter: the question opens on its Cancel
        press(web, ".r-save")
        web.wait_for_selector(".r-replace-form", state="visible")
        web.keyboard.press(key)
        assert web.is_hidden(".r-replace-form")
        web.wait_for_function("() => document.activeElement.classList.contains('r-save')")
    assert [body["overwrite"] for _, body in api.sent] == [False, False]


def test_when_the_app_is_gone_the_model_command_is_not_offered(web):  # noqa: F811
    api = Api(web)
    api.answers["GET /api/health"] = {"server": "down"}
    web.goto(HOME)
    web.wait_for_selector("#engineBanner", state="visible")
    assert "start_llama_server.ps1" in web.inner_text("#engineBanner")
    web.route("**/api/health", lambda route: route.abort())
    web.wait_for_function("() => document.getElementById('engineBanner').innerText.includes('reach the app')")
    text = web.inner_text("#engineBanner")
    assert "Start Image Crawler.bat" in text and "start_llama_server.ps1" not in text


def test_one_primary_button_plain_labels_and_a_theme_button_named_by_its_text(web):  # noqa: F811
    api = Api(web)
    _past(api, "one")
    web.goto(HOME)
    ready(web)
    _view(web, 0)
    web.wait_for_selector("#zipBtn", state="visible")
    primaries = "() => [...document.querySelectorAll('.primary')].filter(e => e.offsetParent).map(e => e.textContent)"
    assert web.evaluate(primaries) == ["Crawl and download"]
    web.check('input[name="source"][value="folder"]')
    assert web.evaluate(primaries) == ["Scan and copy matches"]
    for name in ("Light mode", "Dark mode"):
        button = web.get_by_role("button", name=name, exact=True)
        assert button.inner_text().strip() == name and button.locator("svg:visible").count() == 1
        button.click()
