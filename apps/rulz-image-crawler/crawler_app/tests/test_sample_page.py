"""1.21.0 feature 6 on the page, in a real browser: "Test on 20 pictures" and its own panel of answers."""

from __future__ import annotations

from review_support import BLUE, BROKEN, GREEN, RED, YELLOW, photos, wait_until
from test_audit_2026_12b_server import Api, _live, _past, _title_is, _view, web  # noqa: F401
from test_removed_page import app  # noqa: F401  (the app on a real port, with a stand-in model that holds blue)

BUTTON = "Test on 20 pictures"


def fill(page, src, descriptions=(("red_shape", "red shapes", "0.7"),)):
    """Steps 1 and 2 for a folder, as if a checklist had been generated for each description."""
    page.check('input[name="source"][value="folder"]')
    page.fill("#folderPath", str(src))
    for i in range(1, len(descriptions)):
        page.click("#addRowBtn")
    page.evaluate("""d => {
      document.getElementById('rubricBox').classList.remove('hidden');
      document.querySelectorAll('.rule-block').forEach(b => b.classList.remove('hidden'));
      d.forEach(([id, prompt, at], i) => {
        document.querySelectorAll('.d-prompt')[i].value = prompt;
        document.querySelectorAll('.r-rubric')[i].value = 'REQUIRE: ' + prompt + '.';
        document.querySelectorAll('.r-tag')[i].value = id;
        document.querySelectorAll('.r-threshold')[i].value = at;
      });
    }""", [list(d) for d in descriptions])


def press(page):
    page.get_by_role("button", name=BUTTON).focus()
    page.keyboard.press("Enter")


def summary_is(page, text):
    page.wait_for_function("t => document.getElementById('testSummary').textContent === t", arg=text)


def cards(page):
    return page.locator("#testGrid .card")


def verdicts(page):
    return [cards(page).nth(i).locator(".pill").text_content() for i in range(cards(page).count())]


def over(page):
    page.wait_for_function("!document.getElementById('testBtn').disabled")


def test_every_answer_is_shown_and_a_confidence_repaints_with_no_request(tmp_path, app, web):  # noqa: F811
    base, svc = app
    svc.release.set()
    src = photos(tmp_path, a=RED, b=GREEN, c=YELLOW, d=BROKEN)
    web.goto(base)
    fill(web, src, (("red_shape", "red shapes", "0.7"), ("round", "round things", "0.99")))
    press(web)
    summary_is(web, "1 of 4 would be kept")
    over(web)
    assert cards(web).count() == 4
    assert verdicts(web) == ["Would be kept", "Not kept", "Not kept", "Not checked"]
    assert web.get_by_role("group", name="Picture 1", exact=True).count() == 1
    first = cards(web).nth(0).text_content()
    assert "Red shapes: Yes, confidence 0.95, passes" in first and "red thing" in first and "200×150" in first
    assert "Round things: Yes, confidence 0.95, below 0.99" in first
    assert "Red shapes: No, confidence 0.80" in cards(web).nth(1).text_content()
    assert "model said nonsense" in cards(web).nth(3).text_content()
    web.wait_for_function(
        "[...document.querySelectorAll('#testGrid img')].every(i => i.complete && i.naturalWidth === 200)")
    assert web.locator("#testGrid img").count() == 4 and web.get_by_role("img", name="Picture 1").count() == 1
    assert "first 20" not in web.inner_text("#testNote") and "Only 4 pictures" in web.inner_text("#testNote")
    assert "1 could not be checked" in web.inner_text("#testNote")

    # the form is back without New search, nothing was saved and there are no results to show
    assert web.is_hidden("#newBtn") and web.is_hidden("#results") and web.is_hidden("#backToRun")
    for box in ("#folderPath", "#startBtn", "#queueBtn", ".r-threshold", "#addRowBtn"):
        assert web.locator(box).first.is_enabled(), box
    assert not (tmp_path / "out").exists()
    assert web.title().startswith("Done · ")

    asked = []
    web.on("request", lambda r: asked.append(r.url) if "/samples/" in r.url or "/api/test" in r.url
           or "/api/runs/" in r.url else None)
    mode_all = web.get_by_role("radio", name="all descriptions match")
    mode_all.check()
    summary_is(web, "0 of 4 would be kept")
    web.locator(".r-threshold").nth(1).fill("0.9")
    summary_is(web, "1 of 4 would be kept")
    web.locator(".r-threshold").nth(0).fill("0.5")  # yellow passes the first, but not the second
    assert web.inner_text("#testSummary") == "1 of 4 would be kept"
    web.get_by_role("radio", name="any description matches").check()
    summary_is(web, "2 of 4 would be kept")
    assert verdicts(web) == ["Would be kept", "Not kept", "Would be kept", "Not checked"]
    web.locator(".r-threshold").nth(0).fill("")  # an empty box: the confidence the test was made with
    summary_is(web, "1 of 4 would be kept")
    assert web.is_hidden("#testStale")
    web.wait_for_timeout(300)
    assert asked == []

    prompt = web.locator(".d-prompt").nth(0)
    prompt.fill("red squares")
    web.wait_for_selector("#testStale:not(.hidden)")
    assert "Changed since this test: Red shapes." in web.inner_text("#testStale")
    prompt.fill("red shapes")
    web.wait_for_selector("#testStale", state="hidden")
    web.locator(".r-rubric").nth(1).fill("REQUIRE: something else.")
    web.wait_for_selector("#testStale:not(.hidden)")
    assert "Round things" in web.inner_text("#testStale")
    web.locator(".d-remove").nth(1).click()  # not typed: the page takes the row away itself
    web.locator(".d-ask-ok").nth(1).click()  # its checklist was typed, so the page asks first
    assert web.locator(".desc-row").count() == 1
    assert "Round things" in web.inner_text("#testStale")


def test_a_reload_during_a_test_shows_it_again_and_it_ends_as_one(tmp_path, app, web):  # noqa: F811
    base, svc = app
    src = photos(tmp_path, a=RED, b=BLUE)
    web.goto(base)
    fill(web, src)
    web.check("#skipSaved")  # a test takes no notice of it, but the search after it does
    press(web)
    summary_is(web, "1 of 1 would be kept")
    assert web.is_disabled("#testBtn") and web.is_disabled("#url")
    assert web.get_attribute("#testSummary", "aria-live") == "off"  # not read out at every picture
    web.reload()
    summary_is(web, "1 of 1 would be kept")
    assert web.is_visible("#testPanel") and web.is_hidden("#results") and web.is_disabled("#testBtn")
    assert web.input_value("#folderPath") == str(src) and web.is_hidden("#testStale")
    svc.release.set()
    summary_is(web, "1 of 2 would be kept")
    over(web)
    assert web.is_hidden("#newBtn") and web.is_enabled("#startBtn") and web.is_checked("#skipSaved")
    assert web.get_attribute("#testSummary", "aria-live") == "polite"
    assert not (tmp_path / "out").exists()

    # the next search is a search: the test's panel goes, its results show
    web.click("#startBtn")
    web.wait_for_selector("#newBtn", state="visible")
    assert web.is_hidden("#testPanel") and web.is_visible("#results") and cards(web).count() == 0
    wait_until(lambda: (tmp_path / "out").exists(), what="the search's folder")


def test_a_past_search_on_screen_stays_while_a_test_runs(web):  # noqa: F811
    api = Api(web)
    _past(api, "one")
    web.goto("http://crawler.test/")
    _view(web, 0)
    _title_is(web, "One")
    options = {"url": "https://e.com/", "sample": True, "tags": [{"id": "red", "rubric": "r", "threshold": 0.7,
                                                                  "prompt": "one"}]}
    _live(api, "t1", options=options)
    api.answers["POST /api/test"] = {"run_id": "t1"}
    web.evaluate("""() => {
      document.getElementById('rubricBox').classList.remove('hidden');
      document.getElementById('url').value = 'https://e.com/';
      document.querySelector('.r-rubric').value = 'r';
      document.querySelector('.r-tag').value = 'red';
    }""")
    web.click("#testBtn")
    web.wait_for_selector("#testPanel:not(.hidden)")
    assert api.sent == [("/api/test", api.sent[0][1])] and "sample" not in api.sent[0][1]
    assert web.is_visible("#results") and web.locator("#grid .card").count() == 1 and web.is_hidden("#backToRun")


def test_what_the_model_and_the_site_say_is_shown_as_text(web):  # noqa: F811
    api = Api(web)
    options = {"url": "https://e.com/", "sample": True, "tags": [{"id": "red", "rubric": "r", "threshold": 0.7,
                                                                  "prompt": "<b>red</b>"}]}
    run = _live(api, "t1", options=options)
    bad = "<img src=x onerror=window.bad=1>"
    run["samples"] = [
        {"n": 2, "sha256": "bb", "url": "https://e.com/p.jpg", "page": "https://e.com/page", "width": None,
         "height": None, "error": bad, "tags": {}, "thumb": False},
        {"n": 1, "sha256": "aa", "url": "javascript:window.bad=2", "page": "javascript:window.bad=3", "width": 3,
         "height": 2, "error": "", "thumb": False,
         "tags": {"red": {"match": True, "confidence": 0.9, "evidence": bad, "passed": True}}}]
    api.answers["GET /api/runs/t1/events"] = (
        "retry: 60000\nevent: snapshot\ndata: " + __import__("json").dumps({"run": run}) + "\n\n")
    api.answers["GET /api/runs"] = [{"id": "t1", "status": "running", "sample": True}]
    web.goto("http://crawler.test/")
    summary_is(web, "1 of 2 would be kept")
    one, two = cards(web).nth(0), cards(web).nth(1)
    assert one.get_attribute("aria-label") == "Picture 1" and two.get_attribute("aria-label") == "Picture 2"
    assert bad in one.text_content() and bad in two.text_content() and "<b>red</b>" in one.text_content()
    assert "No preview" in one.text_content()
    assert web.locator("#testGrid img, #testGrid b").count() == 0
    assert one.locator("a").count() == 0 and "From javascript:window.bad=2" in one.text_content()
    assert two.get_by_role("link", name="Open picture, Picture 2").get_attribute("href") == "https://e.com/p.jpg"
    assert two.get_by_role("link", name="Source page, Picture 2").get_attribute("href") == "https://e.com/page"
    assert web.evaluate("window.bad") is None
