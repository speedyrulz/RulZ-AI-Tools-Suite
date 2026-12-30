"""Second UI/UX audit (2026-12-30), the page in a real browser against a made-up API: contrast of the status words,
where the keyboard goes after a button was off for its request, what locks the form, narrow windows, and typed work
that must not be lost."""

from __future__ import annotations

import pytest
from test_audit_2026_12_27_uiux import HOME, focus_is, press, say, start_page
from test_audit_2026_12b_server import Api, _live, _past, _review_of, _view, web  # noqa: F401

ROW = {"name": "hands", "prompt": "hands", "tag_id": "hands", "rubric": "r"}


def has_focus(page, selector):
    page.wait_for_function("s => document.activeElement.matches(s)", arg=selector)


def history(api, *statuses):
    api.answers["GET /api/history"] = [
        {"id": s, "started": "2026-01-01T00:00:00", "start_url": "https://e.com/", "source": "web", "tags": ["red"],
         "prompts": ["a rather long description of the pictures to keep"], "mode": "any", "status": s, "matches": 1,
         "has_seen": True} for s in statuses]


def open_past(web, **answers):  # noqa: F811
    api = Api(web)
    _past(api, "one")
    api.answers.update(answers)
    web.goto(HOME)
    _view(web, 0)
    web.wait_for_selector("#grid .card")
    return api


def held(web, api, key, selector, answer):  # noqa: F811
    """Enter on `selector`; its request is answered only after the browser has dropped the focus of the button."""
    api.answers[key] = ["hold"]
    press(web, selector)
    route = api.held(key)
    web.wait_for_timeout(150)
    api.reply(route, answer)


# ---- contrast and icons ----------------------------------------------------------------------------------------

CONTRAST = """selector => {
  const lum = c => { const [r, g, b] = c.match(/[\\d.]+/g).slice(0, 3).map(v => { v /= 255;
    return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
  return [...document.querySelectorAll(selector)].map(e => {
    const a = lum(getComputedStyle(e).color), b = lum(getComputedStyle(e).backgroundColor);
    return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05); });
}"""


def test_status_words_reach_4_5_to_1_in_the_light_theme(web):  # noqa: F811
    api = Api(web)
    history(api, "done", "interrupted", "paused")
    web.goto(HOME)
    web.wait_for_selector(".hrow .pill")
    web.evaluate("document.documentElement.dataset.theme = 'light'")
    ratios = web.evaluate(CONTRAST, ".hrow .pill")
    assert len(ratios) == 3 and min(ratios) >= 4.5, ratios


def test_every_status_badge_has_an_icon_and_a_word(web):  # noqa: F811
    api = start_page(web)
    history(api, "done", "failed")
    web.click("#historyRefresh")
    web.wait_for_selector(".hrow .pill")
    api.answers["POST /api/runs"] = {"run_id": "r1"}
    _live(api)
    press(web, "#startBtn")
    web.wait_for_function("() => !!window.es")
    for status, word in (("running", "Running"), ("paused", "Paused"), ("done", "Done")):
        say(web, status)
        assert web.inner_text("#statusPill").strip() == word
        assert web.locator("#statusPill svg").count() == 1, status
    assert web.locator(".hrow .pill svg").count() == 2


# ---- the keyboard after a request ------------------------------------------------------------------------------

def test_suggest_and_a_failed_recheck_give_the_keyboard_back(web):  # noqa: F811
    api = Api(web)
    _past(api, "one")
    web.goto(HOME)
    _review_of(web, 0, "One")
    held(web, api, "POST /api/history/one/suggest", "#suggestBtn",
         {"rubric": "new", "examples": 1, "false_positives": 1, "missed": 0})
    focus_is(web, "suggestBtn")
    held(web, api, "POST /api/history/one/recheck", "#recheckBtn", (400, {"detail": "no"}))
    focus_is(web, "recheckBtn")


def test_a_recheck_hands_the_keyboard_to_pause(web):  # noqa: F811
    api = Api(web)
    _past(api, "one")
    web.add_init_script("""window.EventSource = class { constructor() { window.es = this; this.on = {}; }
      addEventListener(t, f) { this.on[t] = f; } close() {} say(t, d) { this.on[t]({ data: JSON.stringify(d) }); } };""")
    web.goto(HOME)
    _review_of(web, 0, "One")
    _live(api, "r2")
    held(web, api, "POST /api/history/one/recheck", "#recheckBtn", {"run_id": "r2"})
    web.wait_for_function("() => !!window.es")
    say(web, "running", run_id="r2")
    focus_is(web, "pauseBtn")


@pytest.mark.parametrize("answer", [(400, {"detail": "no"}), {}])
def test_add_to_queue_gives_the_keyboard_back(web, answer):  # noqa: F811
    api = start_page(web)
    held(web, api, "POST /api/queue", "#queueBtn", answer)
    focus_is(web, "queueBtn")


def test_a_refused_run_again_gives_the_keyboard_back(web):  # noqa: F811
    api = Api(web)
    _past(api, "one")
    web.goto(HOME)
    again = '.hrow .hbtns button:has-text("Run again")'
    web.wait_for_selector(again)
    held(web, api, "POST /api/history/one/rerun-new", again, (400, {"detail": "no"}))
    web.wait_for_function("() => document.activeElement.textContent.startsWith('Run again')")


def test_a_refused_export_keeps_the_keyboard_in_the_dialog(web):  # noqa: F811
    api = open_past(web)
    web.click("#exportBtnOpen")
    web.wait_for_selector("#exportDialog[open]")
    web.fill("#exTarget", "D:\\full")
    held(web, api, "POST /api/history/one/export-dataset", "#exStart", (400, {"detail": "Pick an empty folder."}))
    focus_is(web, "exStart")


def test_saved_checklist_actions_keep_the_keyboard(web):  # noqa: F811
    api = start_page(web)
    api.answers["GET /api/checklists"] = {"checklists": [ROW]}
    api.answers["POST /api/checklists"] = (409, {"detail": "A checklist named 'hands' already exists."})
    web.evaluate("document.querySelector('.r-save-name').value = 'hands'")
    press(web, ".r-save")
    web.wait_for_selector(".r-replace-form", state="visible")
    held(web, api, "POST /api/checklists", ".r-replace-ok", {"name": "hands"})
    has_focus(web, ".r-save")
    web.wait_for_selector("#renameSavedBtn", state="visible")
    press(web, "#renameSavedBtn")
    held(web, api, "POST /api/checklists/rename", "#renameOkBtn", {"name": "hands"})
    focus_is(web, "renameSavedBtn")
    press(web, "#deleteSavedBtn")
    held(web, api, "POST /api/checklists/delete", "#deleteOkBtn", {})
    focus_is(web, "deleteSavedBtn")


def test_send_and_browse_give_the_keyboard_back(web):  # noqa: F811
    api = open_past(web, **{"GET /api/health": {"server": "up", "send_to_preparer": True}})
    web.wait_for_selector("#sendBtn", state="visible")
    held(web, api, "POST /api/history/one/send-to-preparer", "#sendBtn", {"sent": 1})
    focus_is(web, "sendBtn")
    web.check('input[name="source"][value="folder"]')
    held(web, api, "POST /api/pick-folder", "#browseBtn", {"folder": ""})
    focus_is(web, "browseBtn")


# ---- the locked form, New search, the tabs ---------------------------------------------------------------------

def test_the_locked_form_says_why_and_offers_the_way_out(web):  # noqa: F811
    api = start_page(web)
    assert web.is_hidden("#lockedNote")
    api.answers["POST /api/runs"] = {"run_id": "r1"}
    _live(api)
    press(web, "#startBtn")
    web.wait_for_function("() => !!window.es")
    say(web, "running")
    assert "while this search runs" in web.inner_text("#lockedNote") and web.is_hidden("#unlockBtn")
    say(web, "done")
    assert "Press New search" in web.inner_text("#lockedNote")
    press(web, "#unlockBtn")
    assert web.is_hidden("#lockedNote") and web.is_enabled("#url")
    has_focus(web, ".d-prompt")


def test_new_search_moves_the_keyboard_to_the_description(web):  # noqa: F811
    api = start_page(web)
    api.answers["POST /api/runs"] = {"run_id": "r1"}
    _live(api)
    press(web, "#startBtn")
    web.wait_for_function("() => !!window.es")
    say(web, "done")
    press(web, "#newBtn")
    has_focus(web, ".d-prompt")


def test_arrow_keys_move_between_the_results_tabs(web):  # noqa: F811
    open_past(web)
    web.focus("#tabMatches")
    for key, tab in (("ArrowRight", "tabReview"), ("ArrowRight", "tabMatches"), ("ArrowLeft", "tabReview"),
                     ("Home", "tabMatches"), ("End", "tabReview")):
        web.keyboard.press(key)
        focus_is(web, tab)
        assert web.get_attribute(f"#{tab}", "aria-selected") == "true", key


# ---- layout ----------------------------------------------------------------------------------------------------

def test_past_searches_stay_readable_in_a_narrow_window(web):  # noqa: F811
    api = Api(web)
    history(api, "done")
    web.set_viewport_size({"width": 390, "height": 800})
    web.goto(HOME)
    web.wait_for_selector(".hrow")
    assert web.evaluate("document.querySelector('.hinfo').getBoundingClientRect().width") >= 180
    assert web.evaluate("document.querySelector('.hrow').getBoundingClientRect().height") < 300


# ---- words -----------------------------------------------------------------------------------------------------

def test_a_confidence_is_written_the_way_the_boxes_ask_for_it(web):  # noqa: F811
    open_past(web)
    assert web.inner_text("#grid .card .conf") == "Confidence 0.90"
    web.click("#tabReview")
    web.wait_for_selector("#rvMatches .card")
    assert web.inner_text("#rvMatches .card .conf") == "Confidence 0.90"


def test_the_model_command_says_where_to_run_it(web):  # noqa: F811
    api = Api(web)
    api.answers["GET /api/health"] = {"server": "down"}
    web.goto(HOME)
    web.wait_for_selector("#engineBanner", state="visible")
    assert "in the Image Crawler folder" in web.inner_text("#engineBanner")
    web.route("**/api/health", lambda route: route.abort())
    web.wait_for_function("() => document.getElementById('engineBanner').innerText.includes('reach the app')")
    assert "in the Image Crawler folder" not in web.inner_text("#engineBanner")


@pytest.mark.parametrize("box, value, says", [
    (".r-tag", "Red Shape!", "The tag name of the description must be lowercase"),
    (".r-threshold", "5", "The confidence of the description must be between 0 and 1."),
])
def test_a_wrong_box_is_named_in_a_whole_sentence(web, box, value, says):  # noqa: F811
    start_page(web)
    web.fill(box, value)
    web.click("#startBtn")
    web.wait_for_selector("#startError:not(.hidden)")
    assert web.inner_text("#startError").startswith(says)


def test_an_export_of_one_search_lists_what_it_left_out(web):  # noqa: F811
    api = open_past(web)
    done = {"id": "j1", "run": "one", "runs": ["one"], "target": "D:\\set", "status": "done", "done": 2, "total": 2,
            "written": 1, "skipped": {"small": 0, "refused": 0, "failed": 1}, "message": "", "left_out": 1}
    api.answers["POST /api/history/one/export-dataset"] = {"id": "j1", "total": 2}
    api.answers["GET /api/export/j1"] = done
    api.answers["GET /api/export/j1/left-out"] = {"total": 1, "pictures": [
        {"search": "one", "source_file": "a.png", "reason": "failed", "link": None, "kept_as": None}]}
    web.click("#exportBtnOpen")
    web.fill("#exTarget", "D:\\set")
    web.click("#exStart")
    web.wait_for_selector("#exLeftBox", state="visible")
    web.click("#exLeftSummary")
    web.wait_for_selector("#exLeftList li")
    assert web.inner_text("#exLeftList li") == "one/a.png · it could not be read or saved"


# ---- typed work ------------------------------------------------------------------------------------------------

def test_the_export_window_keeps_what_was_typed(web):  # noqa: F811
    open_past(web, **{"GET /api/export-settings": {"default_caption_prompt": "default", "target": "D:\\saved"}})
    web.click("#exportBtnOpen")
    web.wait_for_function("() => document.getElementById('exPrompt').value === 'default'")
    web.fill("#exPrompt", "my own prompt")
    web.fill("#exTarget", "D:\\typed")
    web.keyboard.press("Escape")
    web.click("#exportBtnOpen")
    web.wait_for_selector("#exportDialog[open]")
    web.wait_for_timeout(300)
    assert web.input_value("#exPrompt") == "my own prompt" and web.input_value("#exTarget") == "D:\\typed"


def generated(web, text):  # noqa: F811
    """A page with one row whose checklist the model just wrote, and a second row."""
    api = Api(web)
    api.answers["POST /api/rubric"] = {"rubric": text, "id": "hands", "suggested_threshold": 0.7}
    web.goto(HOME)
    web.fill(".d-prompt", "hands")
    web.click(".d-gen")
    web.wait_for_selector(".r-rubric", state="visible")
    web.click("#addRowBtn")
    return api


def test_removing_an_edited_checklist_asks_first(web):  # noqa: F811
    generated(web, "as written")
    web.locator(".r-rubric").first.fill("edited by hand")
    press(web, ".desc-row:first-child .d-remove")
    ask = web.locator(".desc-row .d-ask").first
    ask.wait_for(state="visible")
    assert "checklist" in ask.inner_text() and web.locator(".desc-row").count() == 2
    has_focus(web, ".d-ask-no")
    web.keyboard.press("Escape")
    assert ask.is_hidden() and web.locator(".r-rubric").first.input_value() == "edited by hand"
    has_focus(web, ".d-remove")
    press(web, ".desc-row:first-child .d-remove")
    press(web, ".desc-row:first-child .d-ask-ok")
    assert web.locator(".desc-row").count() == 1


def test_removing_an_unedited_checklist_does_not_ask(web):  # noqa: F811
    generated(web, "as written")
    web.locator(".d-remove").first.click()
    assert web.locator(".desc-row").count() == 1


def test_generating_over_an_edited_checklist_asks_first(web):  # noqa: F811
    api = generated(web, "as written")
    box = web.locator(".r-rubric").first
    box.fill("edited by hand")
    api.answers["POST /api/rubric"] = {"rubric": "second", "id": "hands", "suggested_threshold": 0.7}
    before = len(api.sent)
    web.locator(".d-prompt").first.focus()
    web.keyboard.press("Enter")
    has_focus(web, ".d-ask-no")
    web.wait_for_timeout(200)
    assert len(api.sent) == before and box.input_value() == "edited by hand"
    press(web, ".desc-row:first-child .d-ask-ok")
    web.wait_for_function("() => document.querySelector('.r-rubric').value === 'second'")
    web.locator(".d-gen").first.click()  # unedited: no question
    web.wait_for_timeout(200)
    assert web.locator(".d-ask").first.is_hidden() and len(api.sent) == before + 2


# ---- the same fault in sibling places --------------------------------------------------------------------------

def test_nothing_can_be_typed_in_a_checklist_that_is_being_replaced(web):  # noqa: F811
    api = generated(web, "first")
    api.answers["POST /api/rubric"] = ["hold"]
    press(web, ".desc-row:first-child .d-gen")
    route = api.held("POST /api/rubric")
    assert not web.locator(".r-rubric").first.is_editable()
    api.reply(route, (400, {"detail": "no"}))
    web.wait_for_function("() => !document.querySelector('.r-rubric').readOnly")
    assert web.locator(".r-rubric").first.is_editable()


def test_a_confirmed_generate_that_fails_gives_the_keyboard_back(web):  # noqa: F811
    api = generated(web, "as written")
    web.locator(".r-rubric").first.fill("edited by hand")
    press(web, ".desc-row:first-child .d-gen")
    held(web, api, "POST /api/rubric", ".desc-row:first-child .d-ask-ok", (400, {"detail": "no"}))
    has_focus(web, ".d-gen")
    assert web.locator(".r-rubric").first.input_value() == "edited by hand"


def signin(site):
    return {"site": site, "saved": "2026-01-01T00:00:00", "cookies": 1, "expires": None}


def test_forgetting_a_sign_in_moves_the_keyboard_to_the_next_one(web):  # noqa: F811
    api = Api(web)
    api.answers["GET /api/signins"] = {"signins": [signin("a.example"), signin("b.example")]}
    web.on("dialog", lambda d: d.accept())
    web.goto(HOME)
    web.click("#signinPanel summary")
    for left, then in ((["b.example"], "Forget the sign-in for b.example"), ([], None)):
        api.answers["POST /api/signins/forget"] = ["hold"]
        press(web, "#signinList button >> nth=0")
        route = api.held("POST /api/signins/forget")
        web.wait_for_timeout(150)
        api.answers["GET /api/signins"] = {"signins": [signin(s) for s in left]}
        api.reply(route, {})
        if then:
            web.wait_for_function("n => document.activeElement.getAttribute('aria-label') === n", arg=then)
        else:
            focus_is(web, "signinUrl")


def test_saving_a_sign_in_leaves_the_keyboard_in_the_panel(web):  # noqa: F811
    api = Api(web)
    api.answers["GET /api/signin/state"] = {"active": True, "site": "a.example", "closed": False, "note": "", "cookies": 1}
    web.goto(HOME)
    web.wait_for_selector("#signinSaveBtn", state="visible")
    api.answers["POST /api/signin/save"] = ["hold"]
    press(web, "#signinSaveBtn")
    route = api.held("POST /api/signin/save")
    web.wait_for_timeout(150)
    api.answers["GET /api/signin/state"] = {"active": False}
    api.reply(route, {})
    focus_is(web, "signinUrl")


def test_clearing_the_queue_keeps_the_keyboard_in_it(web):  # noqa: F811
    api = Api(web)
    api.answers["GET /api/queue"] = {"items": [{"id": "q1", "label": "one", "state": "done"}], "paused": False,
                                     "readonly": False, "note": ""}
    web.goto(HOME)
    web.evaluate("document.getElementById('queuePanel').open = true")
    web.wait_for_selector("#queueList .qrow")
    api.answers["POST /api/queue/clear"] = {"items": [], "paused": False, "readonly": False, "note": ""}
    press(web, "#queueClearBtn")
    focus_is(web, "queuePauseBtn")


def test_the_red_button_gets_darker_on_hover_in_the_dark_theme(web):  # noqa: F811
    start_page(web)
    web.hover("#startBtn")
    web.wait_for_function("() => getComputedStyle(document.getElementById('startBtn')).backgroundColor === 'rgb(205, 1, 12)'")


def test_a_long_target_folder_is_not_cut_off_in_a_narrow_window(web):  # noqa: F811
    api = open_past(web)
    api.answers["POST /api/history/one/export-dataset"] = {"id": "j1", "total": 1}
    api.answers["GET /api/export/j1"] = {
        "id": "j1", "run": "one", "runs": ["one"], "target": "D:\\" + "a-long-folder-name\\" * 8, "status": "done",
        "done": 1, "total": 1, "written": 1, "skipped": {}, "message": "", "left_out": 0}
    web.set_viewport_size({"width": 390, "height": 800})
    web.click("#exportBtnOpen")
    web.fill("#exTarget", "D:\\set")
    web.click("#exStart")
    web.wait_for_selector("#exDone", state="visible")
    web.wait_for_function("() => document.getElementById('exSummary').textContent.startsWith('Finished')")
    assert web.evaluate("(e => e.scrollWidth <= e.clientWidth)(document.getElementById('exportDialog'))")
