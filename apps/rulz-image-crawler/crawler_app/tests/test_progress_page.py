"""1.21.0 feature 9 on the page, in a real browser: the progress bar, the time left, the tab's title and "Notify me"."""

from __future__ import annotations

import json

import pytest
from review_support import BLUE, RED, photos
from test_audit_2026_12b_server import WEB, Api, _live, web  # noqa: F401
from test_removed_page import app  # noqa: F401  (the app on a real port, with a stand-in model that holds blue)
from test_sample_page import fill, over, press

TITLE = "RulZ Image Crawler"
BOX = "Notify me when a search ends or pauses by itself"

# A stand-in for the browser's notifications: what would have been shown is kept in `shown`. The page is "behind
# another window" (no focus) until `front` is set. The 3-second check runs when the test calls tick(), and `listed`
# counts the answers of /api/runs that the page is done with (one for the running search at load, one for the check).
STUB = """(permission) => {
  window.shown = []; window.shut = []; window.asked = 0; window.front = false; window.ticks = 0;
  window.Notification = class {
    static permission = localStorage.getItem('stubPermission') || permission;
    static async requestPermission() {
      window.asked++; this.permission = 'granted'; localStorage.setItem('stubPermission', 'granted'); return 'granted';
    }
    constructor(title, options) { this.title = title; window.shown.push([title, options.body]); }
    close() { window.shut.push(this.title); }
  };
  Object.defineProperty(window, 'isSecureContext', { value: true });
  document.hasFocus = () => window.front;
  window.listed = 0;
  const fetched = window.fetch.bind(window);
  window.fetch = async (url, options) => {
    const answer = await fetched(url, options);
    if (url === '/api/runs') {
      const read = answer.json.bind(answer);
      answer.json = async () => { const list = await read(); setTimeout(() => window.listed++); return list; };
    }
    return answer;
  };
  const real = window.setInterval.bind(window);
  window.setInterval = (fn, ms, ...rest) => {
    if (ms !== 3000) return real(fn, ms, ...rest);
    window.ticks++; window.tick = () => { fn(); }; return 0;
  };
}"""


def stub(page, permission="default"):
    page.add_init_script(f"({STUB})({json.dumps(permission)})")


def row(run_id, status, **kw):
    return {"id": run_id, "status": status, "message": "", "paused_by": "", "sample": False,
            "url": f"https://{run_id}.example/", "matches": 0, **kw}


def listed(page, n):
    page.wait_for_function("n => window.listed >= n", arg=n)


def tick(page, api, *rows):
    """The queue's 3-second check, with /api/runs answering `rows`."""
    listed(page, 2)
    before = page.evaluate("window.listed")
    api.answers["GET /api/runs"] = list(rows)
    page.evaluate("tick()")
    listed(page, before + 1)


def shown(page):
    return page.evaluate("window.shown")


def stream(api, run, *events):
    """The watched run's events; the browser asks again at once, so a new list is soon read."""
    text = "retry: 100\nevent: snapshot\ndata: " + json.dumps({"run": run}) + "\n\n"
    for kind, data in events:
        text += f"event: {kind}\ndata: {json.dumps(data)}\n\n"
    api.answers["GET /api/runs/r1/events"] = text


# The watched run's events, sent one by one by the test (a made-up stream would be read again and again).
EVENTS = """
  window.EventSource = class {
    static CLOSED = 2;
    constructor() { window.es = this; this.on = {}; this.readyState = 1; }
    addEventListener(type, fn) { this.on[type] = fn; }
    close() {}
  };
"""


def send(page, kind, **data):
    page.evaluate("([kind, data]) => window.es.on[kind]({ data: JSON.stringify(data) })", [kind, data])


def watched(page, api):
    """A page with notifications ticked, watching the running search "r1"."""
    run = _live(api)
    stub(page, "granted")
    page.add_init_script(EVENTS)
    page.add_init_script("localStorage.setItem('notify', '1')")
    api.answers["GET /api/runs"] = [row("r1", "running")]
    page.goto("http://crawler.test/")
    page.wait_for_function("!!(window.es && window.es.on.status)")  # a function would be called
    listed(page, 2)
    send(page, "snapshot", run=run)
    return run


def progress(done, total, eta=None, waiting=0, pages=0, max_pages=0):
    return {"done": done, "waiting": waiting, "total": total, "pages": pages, "max_pages": max_pages, "eta_s": eta}


def text_is(page, text):
    page.wait_for_function("t => document.getElementById('progressText').textContent === t", arg=text)


def bar(page):
    return page.evaluate("[document.getElementById('runBar').getAttribute('value'), "
                         "document.getElementById('runBar').max]")


def test_counts_while_a_website_is_read_then_a_bar_and_the_time_left(web):  # noqa: F811
    api = Api(web)
    run = _live(api)
    run["progress"] = progress(37, None, waiting=12, pages=4, max_pages=10)
    api.answers["GET /api/runs"] = [{"id": "r1", "status": "running"}]
    stream(api, run)
    web.goto("http://crawler.test/")
    text_is(web, "4 of up to 10 pages read, 37 pictures checked, 12 waiting")
    assert web.get_by_role("progressbar", name="Search progress").is_visible()
    assert bar(web)[0] is None and web.title() == TITLE and "%" not in web.inner_text("#progress")
    assert web.get_attribute("#runBar", "aria-describedby") == "progressText"
    assert web.evaluate("document.getElementById('progressText').closest('[aria-live], [role=status]')") is None

    stream(api, dict(run, progress=progress(49, 129, eta=130, pages=10, max_pages=10)))
    text_is(web, "49 of 129 pictures, about 2 min left")
    assert bar(web) == ["49", 129] and web.title() == f"37% · {TITLE}"
    stream(api, dict(run, progress=progress(120, 129, eta=20)))
    text_is(web, "120 of 129 pictures, less than a minute left")
    stream(api, dict(run, progress=progress(120, 129, eta=7300)))
    text_is(web, "120 of 129 pictures, about 2 h 2 min left")

    paused = dict(run, status="paused", progress=progress(120, 129, eta=20))  # a late time is not shown while paused
    stream(api, paused)
    text_is(web, "120 of 129 pictures, paused")
    assert web.title() == f"Paused · {TITLE}"
    stream(api, dict(run, status="paused", progress=progress(3, None, pages=1, max_pages=10)))
    text_is(web, "1 of up to 10 pages read, 3 pictures checked, 0 waiting, paused")
    assert web.is_hidden("#runBar")  # nothing moves while paused

    stream(api, dict(run, progress=progress(0, 0)))
    text_is(web, "No pictures to check.")
    assert web.is_hidden("#runBar") and web.title() == TITLE

    done = dict(run, status="done", progress=progress(129, 129))
    api.answers["GET /api/runs/r1"] = done
    stream(api, done)
    text_is(web, "129 of 129 pictures")
    assert bar(web) == ["129", 129] and web.title() == f"Done · {TITLE}"
    web.click("#newBtn")
    assert web.is_hidden("#runBar") and web.is_hidden("#progressText") and web.title() == TITLE


@pytest.mark.parametrize("status", ["cancelled", "failed"])
def test_a_search_that_did_not_finish_shows_no_bar_and_an_answer_without_progress_none_either(web, status):  # noqa: F811
    api = Api(web)
    run = _live(api)
    api.answers["GET /api/runs"] = [{"id": "r1", "status": "running"}]
    stream(api, run)
    web.goto("http://crawler.test/")  # no "progress" in the answers at all
    web.wait_for_selector("#progress:not(.hidden)")
    assert web.is_hidden("#runBar") and web.is_hidden("#progressText") and web.title() == TITLE
    over_ = dict(run, status=status, progress=progress(3, 9))
    api.answers["GET /api/runs/r1"] = over_
    stream(api, run, ("status", {"status": status, "message": ""}))
    web.wait_for_selector("#newBtn", state="visible")
    web.wait_for_timeout(200)
    assert web.is_hidden("#runBar") and web.is_hidden("#progressText")
    assert web.title() == (f"Failed · {TITLE}" if status == "failed" else TITLE)


def test_a_folder_scan_of_the_app_reaches_the_end_of_the_bar(tmp_path, app, web):  # noqa: F811
    base, svc = app
    src = photos(tmp_path, a=RED, b=BLUE)
    web.goto(base)
    fill(web, src)
    web.click("#startBtn")
    text_is(web, "1 of 2 pictures")
    assert bar(web) == ["1", 2] and web.title() == f"50% · {TITLE}"
    svc.release.set()
    text_is(web, "2 of 2 pictures")
    web.wait_for_selector("#newBtn", state="visible")
    assert bar(web) == ["2", 2] and web.title() == f"Done · {TITLE}"


def test_off_by_default_asks_for_permission_and_is_remembered(web):  # noqa: F811
    stub(web)
    api = Api(web)
    web.goto("http://crawler.test/")
    box = web.get_by_role("checkbox", name=BOX)
    assert box.is_enabled() and not box.is_checked() and web.evaluate("window.asked") == 0
    assert "tab is open" in web.inner_text("#notifyHint") and "Focus Assist" in web.inner_text("#notifyHint")
    assert web.evaluate("window.ticks") == 1  # the queue's check, and no second timer
    tick(web, api)
    tick(web, api, row("one", "done"))
    assert shown(web) == []  # off
    box.focus()
    web.keyboard.press("Space")
    web.wait_for_function("window.asked === 1")
    assert box.is_checked()
    web.reload()
    assert box.is_checked() and web.evaluate("window.asked") == 0
    box.uncheck()
    web.reload()
    assert not box.is_checked()


def on(page, api, *rows):
    """A page with notifications ticked, whose first check listed `rows`."""
    stub(page, "granted")
    api.answers["GET /api/runs"] = list(rows)
    page.add_init_script("localStorage.setItem('notify', '1')")
    page.goto("http://crawler.test/")
    listed(page, 2)


def test_searches_nobody_is_watching_are_told_once_per_event(web):  # noqa: F811
    api = Api(web)
    old = [row("old", "done"), row("broke", "failed"), row("waits", "paused", paused_by="app", message="Model.")]
    on(web, api, *old)
    tick(web, api, *old)
    assert shown(web) == []  # so before the page was opened

    tick(web, api, *old, row("q1", "running"))
    assert shown(web) == []
    tick(web, api, *old, row("q1", "paused", paused_by="user", message="Paused."))
    assert shown(web) == []  # the user's own Pause
    tick(web, api, *old, row("q1", "running"))
    down = row("q1", "paused", paused_by="app", message="The model server is not responding.")
    tick(web, api, *old, down)
    tick(web, api, *old, down)
    assert shown(web) == [["Search paused", "https://q1.example/\nThe model server is not responding."]]
    tick(web, api, *old, row("q1", "running"))
    tick(web, api, *old, down)  # paused again: another event
    assert len(shown(web)) == 2
    tick(web, api, *old, row("q1", "done", message="Nothing could be crawled."))
    tick(web, api, *old, row("q1", "done", message="Nothing could be crawled."))
    assert shown(web)[2:] == [["Search finished", "https://q1.example/\nNothing could be crawled."]]

    web.evaluate("window.shown.length = 0")
    tick(web, api, row("quick", "done"), row("bad", "failed", message="OSError: no"))  # began and ended in between
    assert [t for t, _ in shown(web)] == ["Search finished", "Search failed"]
    web.evaluate("window.shown.length = 0")
    tick(web, api, row("t1", "running", sample=True), row("c1", "running"))
    tick(web, api, row("t1", "done", sample=True), row("c1", "cancelled", message="Cancelled."),
         row("t2", "paused", sample=True, paused_by="app"))
    assert shown(web) == []  # never a test, never a Cancel
    web.evaluate("window.front = true")
    tick(web, api, row("seen", "done"))
    web.evaluate("window.front = false")
    tick(web, api, row("seen", "done"))
    assert shown(web) == []  # it ended in front of the user


def test_the_watched_search_is_told_at_once_and_not_again_by_the_check(web):  # noqa: F811
    api = Api(web)
    run = watched(web, api)
    assert web.is_enabled("#notifyChk") and web.is_disabled("#url")  # can be ticked while a search runs
    send(web, "status", status="paused", message="Paused.", paused_by="user")
    assert web.is_visible("#resumeBtn") and shown(web) == []
    send(web, "status", status="running", message="", paused_by="")
    send(web, "status", status="paused", message="The disk is full.", paused_by="app")
    assert shown(web) == [["Search paused", "https://example.com/\nThe disk is full."]]
    send(web, "snapshot", run=dict(run, status="paused", message="The disk is full.", paused_by="app"))  # reconnected
    tick(web, api, row("r1", "paused", paused_by="app", message="The disk is full."))
    api.answers["GET /api/runs/r1"] = dict(run, status="done")
    send(web, "status", status="done", message="", paused_by="")
    tick(web, api, row("r1", "done"))
    assert shown(web)[1:] == [["Search finished", "https://example.com/"]]


def test_a_second_pause_for_the_same_reason_alerts_again(web):  # noqa: F811
    watched(web, Api(web))
    down = {"status": "paused", "message": "The disk is full.", "paused_by": "app"}
    send(web, "status", **down)
    assert len(shown(web)) == 1 and web.evaluate("window.shut") == []
    send(web, "status", status="running", message="", paused_by="")  # one left in the list would mute the next one
    assert web.evaluate("window.shut") == ["Search paused"]
    send(web, "status", **down)
    assert [title for title, _ in shown(web)] == ["Search paused", "Search paused"]


def test_an_only_new_folder_scan_says_up_to(web):  # noqa: F811
    api = Api(web)
    run = _live(api)
    api.answers["GET /api/runs"] = [{"id": "r1", "status": "running"}]
    stream(api, dict(run, progress=progress(50, 500, eta=50) | {"up_to": True}))
    web.goto("http://crawler.test/")
    text_is(web, "50 of up to 500 pictures, less than a minute left")


def test_an_answer_that_is_older_than_the_events_is_dropped(web):  # noqa: F811
    api = Api(web)
    watched(web, api)
    api.answers["GET /api/runs"] = ["hold"]
    web.evaluate("tick()")
    late = api.held("GET /api/runs")  # asked now, answered after the events below
    send(web, "status", status="paused", message="Disk.", paused_by="app")
    assert len(shown(web)) == 1
    before = web.evaluate("window.listed")
    api.reply(late, [row("r1", "running")])
    listed(web, before + 1)
    tick(web, api, row("r1", "paused", paused_by="app", message="Disk."))
    assert len(shown(web)) == 1


@pytest.mark.parametrize("script, why", [
    ("", "blocked"),
    ("delete window.Notification;", "cannot show notifications"),
    ("Object.defineProperty(window, 'isSecureContext', { get: () => false, configurable: true });", "its own PC"),
])
def test_the_box_is_off_and_says_why_where_it_cannot_work_also_after_new_search(web, script, why):  # noqa: F811
    api = Api(web)
    run = _live(api, status="running")
    api.answers["GET /api/runs"] = [{"id": "r1", "status": "running"}]
    if "isSecureContext" not in script:
        stub(web, "denied")
        web.add_init_script(script)
    else:
        web.add_init_script(script)
    web.add_init_script("localStorage.setItem('notify', '1')")
    stream(api, run)
    web.goto("http://crawler.test/")
    box = web.get_by_role("checkbox", name=BOX)
    web.wait_for_selector("#progress:not(.hidden)")
    assert box.is_disabled() and not box.is_checked() and why in web.inner_text("#notifyHint")
    api.answers["GET /api/runs/r1"] = dict(run, status="done")
    stream(api, dict(run, status="done"))
    web.click("#newBtn")
    assert web.is_enabled("#url") and box.is_disabled() and not box.is_checked()
    assert web.title() == TITLE


def test_no_notification_for_a_test_of_the_app(tmp_path, app, web):  # noqa: F811
    base, svc = app
    svc.release.set()
    stub(web, "granted")
    web.add_init_script("localStorage.setItem('notify', '1')")
    web.goto(base)
    fill(web, photos(tmp_path, a=RED))
    press(web)
    over(web)
    web.evaluate("tick()")
    web.wait_for_timeout(300)
    assert shown(web) == []
    web.click("#startBtn")  # a search of the same folder is told
    web.wait_for_function("window.shown.length === 1")
    assert shown(web)[0][0] == "Search finished"
