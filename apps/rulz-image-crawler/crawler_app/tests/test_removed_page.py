"""1.19.0 features 2 and 5 on the page, in a real browser: Remove and Restore on a finished search's cards, the notice when
removed.json cannot be used, removed pictures in Review, and the figures box with "Use this confidence"."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time

import pytest
import uvicorn
from review_support import BLUE, GREEN, RED, PicFake, photos, settings, tree_bytes, wait_until, write_pic
from test_audit_2026_12b_server import WEB, Api, _past, _review_of, _title_is, _view, web  # noqa: F401
from test_dataset_export import entry, make_run, solid

from conftest import _dominant
from crawler_app.server import create_app


class Held(PicFake):
    """Holds the blue pictures until `release` is set, so that a search can be looked at while it runs."""

    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    async def classify(self, images, tags, threshold=None):
        while any(_dominant(i.data)[0] == BLUE for i in images) and not self.release.is_set():
            await asyncio.sleep(0.02)
        return await super().classify(images, tags, threshold)


@pytest.fixture
def app(tmp_path):
    """The app on a real port of this PC (the model is a stand-in, the browser of the app is none): (address, model)."""
    svc = Held()
    server = uvicorn.Server(uvicorn.Config(create_app(settings(tmp_path), service=svc, browser=object()),
                                           host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    end = time.monotonic() + 20
    while not server.started:
        assert time.monotonic() < end, "the server did not start"
        time.sleep(0.02)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/", svc
    svc.release.set()
    server.should_exit = True
    thread.join(20)


def past_run(tmp_path, confidences):
    """A finished search, "run1", with one match per confidence: a.png, b.png, ..."""
    names = [f"{chr(ord('a') + i)}.png" for i in range(len(confidences))]
    files = {n: solid(RED, (200, 150 + i)) for i, n in enumerate(names)}
    return make_run(tmp_path, "run1", files, [entry(n, c) for n, c in zip(names, confidences)])


def counted(page, text):
    page.wait_for_function("t => document.getElementById('shownCount').textContent === t", arg=text)


def history_says(page, text):
    page.wait_for_function("t => document.querySelector('.hrow .hinfo').textContent.includes(t)", arg=text)


def button(page, name):
    return page.get_by_role("button", name=name, exact=True)


def open_past(page, base):
    page.goto(base)
    _view(page, 0)
    page.wait_for_selector("#grid .card", state="attached")  # every one may be removed, so hidden


def test_remove_restore_and_review_on_a_past_search(tmp_path, app, web):  # noqa: F811
    folder = past_run(tmp_path, [0.95, 0.75, 0.99])
    before = tree_bytes(folder)
    open_past(web, app[0])
    counted(web, "3 of 3 shown")
    assert web.is_hidden("#removedBox") and web.is_hidden("#removedNote")
    assert "all its descriptions" in button(web, "Remove a.png").get_attribute("title")

    button(web, "Remove a.png").focus()
    web.keyboard.press("Enter")
    counted(web, "2 of 2 shown")
    history_says(web, "2 matches")
    assert web.locator("#grid .card:visible").count() == 2
    assert web.inner_text("#showRemovedBtn") == "Show removed (1)"
    assert web.evaluate("document.activeElement.getAttribute('aria-label')") == "Remove b.png"  # on to the next card

    web.click("#showRemovedBtn")
    assert web.get_attribute("#showRemovedBtn", "aria-pressed") == "true"
    assert web.locator("#grid .card:visible").count() == 3 and web.locator("#grid .card.removed:visible").count() == 1
    assert web.eval_on_selector("#grid .card.removed .thumb", "e => getComputedStyle(e).opacity") == "0.45"
    counted(web, "2 of 2 shown")  # shown on request, but still not counted

    web.click("#tabReview")  # still there, labelled and markable
    web.wait_for_selector("#rvMatches .card")
    gone = web.locator("#rvMatches .card.removed")
    assert gone.count() == 1
    # Waited for: a card near the screen is drawn a frame after it is added (content-visibility), and has no inner text before.
    web.wait_for_function("document.querySelector('#rvMatches .card.removed .pill').innerText === 'Removed'")
    gone.locator(".mark-right").click()
    web.wait_for_selector('#rvMatches .card.removed .mark-right[aria-pressed="true"]')
    assert web.locator("#rvMatches .card").count() == 3
    web.click("#tabMatches")

    button(web, "Restore a.png").click()
    counted(web, "3 of 3 shown")
    history_says(web, "3 matches")
    assert web.is_hidden("#removedBox") and web.locator("#grid .card.removed").count() == 0
    web.click("#tabReview")  # the card drawn before is drawn again without the label
    web.wait_for_selector("#rvMatches .card")
    assert web.locator("#rvMatches .card.removed").count() == 0
    web.click("#tabMatches")
    for name, data in before.items():
        assert (folder / name).read_bytes() == data, name


def test_every_picture_removed_and_a_reload_remembers_it(tmp_path, app, web):  # noqa: F811
    past_run(tmp_path, [0.95, 0.75])
    open_past(web, app[0])
    button(web, "Remove a.png").click()
    counted(web, "1 of 1 shown")
    button(web, "Remove b.png").click()
    counted(web, "0 of 0 shown")
    assert web.is_hidden("#zipBtn") and web.is_hidden("#exportBtnOpen") and web.is_hidden("#sendBtn")
    assert web.inner_text("#showRemovedBtn") == "Show removed (2)"
    assert "Every match of this search is removed" in web.inner_text("#emptyMsg")
    open_past(web, app[0])
    counted(web, "0 of 0 shown")
    web.click("#showRemovedBtn")
    assert web.locator("#grid .card:visible").count() == 2 and web.is_hidden("#emptyMsg")


def test_a_damaged_list_is_said_shows_everything_and_a_remove_starts_a_new_one(tmp_path, app, web):  # noqa: F811
    folder = past_run(tmp_path, [0.95, 0.75])
    (folder / "removed.json").write_text("nonsense", encoding="utf-8")
    open_past(web, app[0])
    counted(web, "2 of 2 shown")
    assert "is damaged" in web.inner_text("#removedNote")
    assert web.is_hidden("#zipBtn")  # a plain link: it would only open the refusal
    button(web, "Remove a.png").click()
    counted(web, "1 of 1 shown")
    assert web.is_hidden("#removedNote") and web.is_visible("#zipBtn") and web.is_hidden("#removeError")
    assert [p.read_text(encoding="utf-8") for p in folder.glob("removed.json.bad-*")] == ["nonsense"]


def test_a_list_from_a_newer_version_is_left_alone(tmp_path, app, web):  # noqa: F811
    folder = past_run(tmp_path, [0.95, 0.75])
    newer = '{"version": 9, "removed": {}}'
    (folder / "removed.json").write_text(newer, encoding="utf-8")
    open_past(web, app[0])
    assert "newer version" in web.inner_text("#removedNote")
    button(web, "Remove a.png").click()
    web.wait_for_selector("#removeError:not(.hidden)")
    assert "newer version" in web.inner_text("#removeError")
    counted(web, "2 of 2 shown")
    assert button(web, "Remove a.png").is_enabled() and (folder / "removed.json").read_text(encoding="utf-8") == newer


def test_the_current_search_offers_remove_once_it_has_finished(tmp_path, app, web):  # noqa: F811
    base, svc = app
    src = photos(tmp_path, a=RED, c=BLUE, d=GREEN)
    write_pic(src, "b", RED, (200, 151))  # a second match
    web.goto(base)
    web.check('input[name="source"][value="folder"]')
    web.fill("#folderPath", str(src))
    web.evaluate("""() => {
      document.getElementById('rubricBox').classList.remove('hidden');
      document.querySelector('.r-rubric').value = 'REQUIRE: red.';
      document.querySelector('.r-tag').value = 'red_shape';
      document.getElementById('nearDups').value = 'off';
    }""")
    web.click("#startBtn")
    web.wait_for_function("document.querySelectorAll('#grid .card').length === 2")
    assert web.locator("#grid .remove-btn:visible").count() == 0  # still running
    svc.release.set()
    web.wait_for_selector("#grid .remove-btn >> nth=0", state="visible")
    web.get_by_role("button", name=re.compile(r"^Remove .+\.png$")).first.click()  # named by the saved file
    counted(web, "1 of 1 shown")
    stat = web.locator(".stat", has_text="matches saved").locator("b")
    assert stat.inner_text() == "1"
    history_says(web, "1 match")

    _view(web, 0)  # its own row under Past searches, then away and back
    _title_is(web, "4. Matches")
    counted(web, "1 of 1 shown")
    assert web.locator("#grid .card.removed").count() == 1
    past_run(tmp_path, [0.9])
    web.click("#historyRefresh")
    wait_until(lambda: web.locator(".hrow").count() == 2, what="the other search listed")
    web.locator(".hrow", has_text=" in x").locator("button", has_text="View").click()
    _title_is(web, "Past search")
    counted(web, "1 of 1 shown")
    web.click("#backToRun")
    _title_is(web, "4. Matches")
    counted(web, "1 of 1 shown")
    assert web.inner_text("#showRemovedBtn") == "Show removed (1)"


def mark(page, name, verdict):
    card = page.locator("#rvMatches .card", has=page.locator(f'a.thumb[href$="/files/{name}"]'))
    card.locator(f".mark-{verdict}").click()
    card.locator(f'.mark-{verdict}[aria-pressed="true"]').wait_for()


def test_the_figures_box_and_use_this_confidence(tmp_path, app, web):  # noqa: F811
    folder = past_run(tmp_path, [0.95, 0.9, 0.85, 0.8, 0.75, 0.72])
    open_past(web, app[0])
    web.click("#tabReview")
    web.wait_for_selector("#rvMatches .card")
    assert "Mark at least 3 Right and 3 Wrong" in web.inner_text("#measureNeed") and web.is_hidden("#useConfBtn")
    for name in ("a.png", "b.png", "c.png"):
        mark(web, name, "right")
    for name in ("d.png", "e.png"):
        mark(web, name, "wrong")
    assert web.is_hidden("#measureFigures")
    mark(web, "f.png", "wrong")
    web.wait_for_selector("#useConfBtn", state="visible")
    assert web.is_hidden("#measureNeed")
    now, best = web.inner_text("#measureCurrent"), web.inner_text("#measureSuggested")
    assert "This search used: 0.70" in now and "3 of 6 are right (50%)" in now and "it keeps 3 of 3 (100%)" in now
    assert "Suggested: 0.85" in best and "3 of 3 are right (100%)" in best and "it keeps 3 of 3 (100%)" in best
    assert "only the pictures you marked" in web.inner_text("#measureNote")
    assert web.is_hidden("#chosenBox")

    web.click("#useConfBtn")
    assert web.input_value("#minConf") == "0.85" and web.text_content("#minConfVal") == "0.85"
    counted(web, "3 of 6 shown")
    assert "confidence 0.85 instead of 0.70" in web.inner_text("#chosenNote")
    web.click("#chosenClear")
    assert web.is_hidden("#chosenBox") and web.inner_text("#measureUse") == ""
    web.click("#useConfBtn")

    web.click("#tabMatches")  # a removed picture keeps counting, and the box says so
    web.fill("#minConf", "0.7")
    button(web, "Remove d.png").click()
    counted(web, "5 of 5 shown")
    web.click("#tabReview")
    web.wait_for_selector("#rvMatches .card.removed")
    note = web.inner_text("#measureNote")
    assert "1 of the marked pictures is removed" in note and "re-check leaves removed pictures out" in note
    assert "3 of 6 are right" in web.inner_text("#measureCurrent")

    with web.expect_request("**/api/history/run1/recheck") as asked:
        web.click("#recheckBtn")
    assert [t["threshold"] for t in json.loads(asked.value.post_data)["tags"]] == [0.85]
    assert json.loads((folder / "labels.json").read_text(encoding="utf-8"))["labels"]["red_shape"]["a.png"] is True


def figure(threshold, kept_right, kept_wrong, recall):
    kept = kept_right + kept_wrong
    return {"threshold": threshold, "kept_right": kept_right, "kept_wrong": kept_wrong,
            "precision": kept_right / kept if kept else None, "recall": recall}


def measure(current=None, suggested=None, right=4, wrong=4, ready=True):
    return {"right": right, "wrong": wrong, "removed": 0, "ready": ready, "current": current, "suggested": suggested}


def made_up(web, stats, tags=WEB["tags"]):  # noqa: F811
    """One past search whose review comes with `stats`; its Review tab, opened."""
    api = Api(web)
    _past(api, "one")
    doc = api.answers["GET /api/history/one"]
    doc["tags"] = tags
    result = doc["matches"][0]["tags"]["red"]
    doc["matches"][0]["tags"] = {t["id"]: result for t in tags}
    api.answers["GET /api/history/one/review"].update(labels={}, stats=stats)
    web.goto("http://crawler.test/")
    _review_of(web, 0, "One")
    return api


def test_a_suggestion_below_the_search_is_for_the_recheck_only(web):  # noqa: F811
    api = made_up(web, {"red": measure(figure(0.7, 0, 0, 0.0), figure(0.55, 3, 1, 0.75))})
    assert "Precision: \u2013 (it would keep none" in web.inner_text("#measureCurrent")
    assert web.inner_text("#useConfBtn") == "Use this confidence (on re-check)"
    web.click("#useConfBtn")
    assert web.input_value("#minConf") == "0.7"
    assert "takes effect when you press Re-check" in web.inner_text("#measureUse")
    api.answers["POST /api/history/one/recheck"] = (500, {"detail": "stop here"})
    web.click("#recheckBtn")
    web.wait_for_selector("#reviewError:not(.hidden)")
    assert [t["threshold"] for t in api.sent[-1][1]["tags"]] == [0.55]


def test_no_suggestion_and_no_recorded_confidence_are_said(web):  # noqa: F811
    made_up(web, {"red": measure()})
    assert "recorded no confidence" in web.inner_text("#measureCurrent")
    assert "No suggestion" in web.inner_text("#measureSuggested") and web.is_hidden("#useConfBtn")


def test_with_several_descriptions_the_suggestion_goes_to_its_own_chip(web):  # noqa: F811
    tags = [dict(WEB["tags"][0], id=t, prompt=t) for t in ("red", "blue")]
    made_up(web, {"red": measure(ready=False, right=1, wrong=0),
                  "blue": measure(figure(0.7, 4, 4, 1.0), figure(0.88, 3, 1, 0.75))}, tags)
    assert "1 Right, 0 Wrong" in web.inner_text("#measureNeed")
    web.locator("#reviewChips button", has_text="Blue").click()
    assert web.inner_text("#measureTitle").endswith(": Blue")
    web.click("#useConfBtn")
    assert web.input_value("#minConf") == "0.88"
    assert web.text_content('#chips button[aria-pressed="true"]') == "Blue"
    assert "0.88 for Blue instead of 0.70" in web.inner_text("#chosenNote")


def test_the_figures_of_an_older_mark_never_replace_a_newer_ones(web):  # noqa: F811
    api = made_up(web, {"red": measure(ready=False, right=0, wrong=0)})
    api.answers["POST /api/history/one/labels"] = ["hold"]
    web.click("#rvMatches .mark-right")
    first = api.held("POST /api/history/one/labels")
    web.click("#tabMatches")
    web.click("#tabReview")
    web.evaluate("document.querySelectorAll('#rvMatches .mark-row button').forEach(b => b.disabled = false)")
    web.click("#rvMatches .mark-wrong")
    wait_until(lambda: web.wait_for_timeout(50) or len(api.answers["POST /api/history/one/labels"]) == 3, what="asked")
    second = api.answers["POST /api/history/one/labels"][2]
    api.reply(second, {"marks": {}, "stats": measure(ready=False, right=0, wrong=1)})
    web.wait_for_function("document.getElementById('measureNeed').textContent.includes('0 Right, 1 Wrong')")
    api.reply(first, {"marks": {}, "stats": measure(ready=False, right=1, wrong=0)})
    web.wait_for_timeout(300)
    assert "0 Right, 1 Wrong" in web.inner_text("#measureNeed")
    api.answers["POST /api/history/one/labels"] = (500, {"detail": "disk"})  # a mark not saved keeps the old figures
    web.click("#rvMatches .mark-right")
    web.wait_for_selector("#reviewError:not(.hidden)")
    assert "0 Right, 1 Wrong" in web.inner_text("#measureNeed")


HOLD_ANSWERS = """() => {
  const real = window.fetch;
  window.held = [];
  window.fetch = async (url, init) => {
    const answer = await real(url, init);
    if (String(url).endsWith("/removed")) await new Promise(go => window.held.push(go));
    return answer;
  };
}"""


def test_answers_of_two_removes_that_arrive_the_other_way_round(tmp_path, app, web):  # noqa: F811
    past_run(tmp_path, [0.95, 0.9, 0.85, 0.8])
    open_past(web, app[0])
    web.evaluate(HOLD_ANSWERS)
    for n, name in enumerate(["a.png", "b.png"], 1):
        button(web, f"Remove {name}").click()
        web.wait_for_function("n => window.held.length === n", arg=n)
    web.evaluate("window.held[1]()")
    counted(web, "3 of 3 shown")
    web.evaluate("window.held[0]()")  # the older list, without b.png
    counted(web, "2 of 2 shown")
    assert web.inner_text("#showRemovedBtn") == "Show removed (2)"


def test_an_answer_that_comes_while_review_is_open_shows_there(tmp_path, app, web):  # noqa: F811
    past_run(tmp_path, [0.95, 0.9])
    open_past(web, app[0])
    web.evaluate(HOLD_ANSWERS)
    button(web, "Remove a.png").click()
    web.wait_for_function("() => window.held.length === 1")
    web.click("#tabReview")
    web.wait_for_selector("#rvMatches .card")
    assert web.locator("#rvMatches .card.removed").count() == 0
    web.evaluate("window.held[0]()")
    web.wait_for_selector("#rvMatches .card.removed")
