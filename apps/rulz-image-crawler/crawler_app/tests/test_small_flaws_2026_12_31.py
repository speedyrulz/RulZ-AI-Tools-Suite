"""Two small page flaws (2026-12-31), the page in a real browser against a made-up API: a path broke in the middle of a
name, and the website options had an empty band above two of their checkboxes."""

from __future__ import annotations

import json

import pytest
from test_audit_2026_12_27_uiux import HOME
from test_audit_2026_12b_server import Api, _live, _past, _ready_form, _view, web  # noqa: F401

FILE = "R:\\Pictures\\Wallpapers\\Mountain Light 20.jpg"
# A name wider than any card, two spaces in a row, a forward slash, and text that would be markup if read as HTML.
CHECKED = "R:\\Pictures\\Wallpapers\\landscapes-with-mountains-and-a-lake\\Mountain Light 20.jpg"
DEEP = "R:\\Pictures\\Wallpapers\\Mountains\\Snowfields\\Evenings\\Reflections\\Waterfalls\\Mountain Light 20.jpg"
ODD = "\\\\nas\\share/<img src=x>  two/" + "averylongnamewithoutanyspace" * 4 + ".jpg"
FOLDER = "R:\\Image Crawler\\output\\2026-12-31_1412_Pictures-Wallpapers_landscapes-with-mountains-and-a-lake\\Mountain Light"

# Every place a line ends inside `selector` that is not after a slash or a space, as (the name broken, whether that
# name alone would fit on one line of the element).
BROKEN_NAMES = """selector => {
  const out = [];
  for (const e of document.querySelectorAll(selector)) {
    const walk = document.createTreeWalker(e, NodeFilter.SHOW_TEXT), chars = [];
    for (let n; (n = walk.nextNode());) for (let i = 0; i < n.length; i++) {
      const range = document.createRange(); range.setStart(n, i); range.setEnd(n, i + 1);
      const box = range.getClientRects()[0];
      if (box && box.width) chars.push({ c: n.data[i], top: box.top, width: box.width });
    }
    const room = e.getBoundingClientRect().width;
    for (let i = 1; i < chars.length; i++) {
      if (chars[i].top - chars[i - 1].top <= 4 || /[\\\\/ ]/.test(chars[i - 1].c)) continue;
      let a = i, b = i;
      while (a > 0 && !/[\\\\/ ]/.test(chars[a - 1].c)) a--;
      while (b < chars.length && !/[\\\\/ ]/.test(chars[b].c)) b++;
      const name = chars.slice(a, b + 1);
      out.push({ name: name.map(c => c.c).join(""), fits: name.reduce((w, c) => w + c.width, 0) <= room - 2 });
    }
  }
  return out; }"""
SELECTED = """selector => { const range = document.createRange();
  range.selectNodeContents(document.querySelector(selector));
  getSelection().removeAllRanges(); getSelection().addRange(range); return getSelection().toString(); }"""


def open_past(web, url=FILE, folder=FOLDER, start=None):  # noqa: F811
    api = Api(web)
    _past(api, "one")
    run = api.answers["GET /api/history/one"]
    run["folder"] = folder
    run["matches"][0]["url"] = url
    if start:
        api.answers["GET /api/history"][0].update(source="folder", start_url=start)
    web.goto(HOME)
    _view(web, 0)
    web.wait_for_selector("#grid .card .path")
    return api


def split_names_that_fit(web, selector):  # noqa: F811
    return [b["name"] for b in web.evaluate(BROKEN_NAMES, selector) if b["fits"]]


@pytest.mark.parametrize("width", [390, 1280])
def test_the_current_file_keeps_names_whole(web, width):  # noqa: F811
    web.set_viewport_size({"width": width, "height": 900})
    api = Api(web)
    api.answers["GET /api/runs"] = [{"id": "r1", "status": "running"}]
    run = _live(api)
    run["current_page"] = CHECKED
    api.answers["GET /api/runs/r1/events"] = (
        "retry: 60000\nevent: snapshot\ndata: " + json.dumps({"type": "snapshot", "run": run}) + "\n\n")
    web.goto(HOME)
    web.wait_for_function("() => document.getElementById('currentPage').textContent")
    assert web.text_content("#currentPage").endswith(f": {CHECKED}")
    assert split_names_that_fit(web, "#currentPage") == []


@pytest.mark.parametrize("width", [390, 720, 800, 1280, 1440, 1920])
def test_a_path_breaks_after_a_slash_or_at_a_space_only(web, width):  # noqa: F811
    web.set_viewport_size({"width": width, "height": 900})
    open_past(web, start=FOLDER)
    web.locator("#grid .card").first.scroll_into_view_if_needed()
    for selector in ("#grid .card .path", "#folder", "#resultsTitle", ".hinfo .hint:first-of-type"):
        assert split_names_that_fit(web, selector) == [], selector


@pytest.mark.parametrize("url", [FILE, ODD])
def test_the_copied_and_read_text_is_exactly_the_path(web, url):  # noqa: F811
    open_past(web, url=url)
    web.locator("#grid .card").first.scroll_into_view_if_needed()
    assert web.text_content("#grid .path") == f"From {url}"
    assert web.evaluate(SELECTED, "#grid .path") == f"From {url}"
    assert web.locator("#grid .path img").count() == 0
    assert web.text_content("#folder") == f"Saved to: {FOLDER}"
    assert web.evaluate(SELECTED, "#folder") == f"Saved to: {FOLDER}"
    cdp = web.context.new_cdp_session(web)
    nodes = {n["nodeId"]: n for n in cdp.send("Accessibility.getFullAXTree")["nodes"]}
    read, todo = [], [n for n in nodes.values() if "parentId" not in n]
    while todo:  # in document order
        n = todo.pop(0)
        if not n.get("ignored") and n.get("role", {}).get("value") == "StaticText":
            read.append(n["name"]["value"])
        else:
            todo[:0] = [nodes[i] for i in n.get("childIds", []) if i in nodes]
    read = "".join(read)
    assert f"Saved to: {FOLDER}" in read and f"From {url}" in read
    title = web.locator("#resultsTitle")
    assert title.get_attribute("aria-label") == title.text_content()


def test_a_name_wider_than_the_card_still_breaks_inside(web):  # noqa: F811
    web.set_viewport_size({"width": 1280, "height": 900})
    open_past(web, url=ODD)
    web.locator("#grid .card").first.scroll_into_view_if_needed()
    broken = web.evaluate(BROKEN_NAMES, "#grid .path")
    assert broken and all(b["name"].startswith("averylong") and not b["fits"] for b in broken)
    assert web.evaluate("""() => { const p = document.querySelector('#grid .path'), edge = p.getBoundingClientRect().right;
      return [...p.querySelectorAll('*')].every(e => e.getBoundingClientRect().right <= edge + 1); }""")


def test_a_skipped_row_keeps_names_whole(web):  # noqa: F811
    web.set_viewport_size({"width": 390, "height": 900})
    api = Api(web)
    _past(api, "one")
    api.answers["GET /api/history/one"]["stats"] = {"already_saved": 1}
    api.answers["GET /api/history/one/already-saved"] = {"total": 1, "problem": "", "pictures": [
        {"url": DEEP, "page": "", "width": 30, "height": 20, "same": True, "run": "old", "file": "p.jpg",
         "link": None}]}
    web.goto(HOME)
    _view(web, 0)
    web.click("#skippedSummary")
    web.wait_for_selector("#skippedList li")
    assert split_names_that_fit(web, "#skippedList li > span:first-child") == []
    assert web.evaluate(SELECTED, "#skippedList li > span") == f"{DEEP} (30\u00d720, the same file) \u00b7 "
    assert web.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_the_export_summary_keeps_names_whole(web):  # noqa: F811
    web.set_viewport_size({"width": 390, "height": 900})
    api = open_past(web)
    api.answers["POST /api/history/one/export-dataset"] = {"id": "x", "total": 1}
    api.answers["GET /api/export/x"] = {
        "id": "x", "run": "one", "runs": ["one"], "target": FOLDER, "status": "done", "done": 1, "total": 1,
        "written": 1, "skipped": {}, "message": "", "left_out": 0}
    web.click("#exportBtnOpen")
    web.fill("#exTarget", "D:\\set")
    web.click("#exStart")
    web.wait_for_function("() => document.getElementById('exSummary').textContent.startsWith('Finished')")
    assert web.text_content("#exSummary") == f"Finished: 1 picture written to {FOLDER}"
    assert split_names_that_fit(web, "#exSummary") == []


# Each option of step 2: whether its row has a labelled field, its checkbox or input, and the row's lowest control.
OPTIONS = """() => [...document.querySelectorAll('.row4 > .field')].filter(f => f.offsetParent).map(f => {
  const control = f.querySelector('input, select'), box = (f.querySelector('.check') || control).getBoundingClientRect();
  const c = control.getBoundingClientRect();
  return { id: control.id, check: control.type === 'checkbox', row: Math.round(f.getBoundingClientRect().top),
           left: Math.round(f.getBoundingClientRect().left), top: box.top, bottom: box.bottom,
           middle: (c.top + c.bottom) / 2 }; })"""


@pytest.mark.parametrize("width", [390, 720, 800, 1280, 1440, 1920])
def test_the_website_options_have_no_empty_band(web, width):  # noqa: F811
    web.set_viewport_size({"width": width, "height": 900})
    Api(web)
    web.goto(HOME)
    _ready_form(web)
    options = web.evaluate(OPTIONS)
    rows = [[o for o in options if o["row"] == top] for top in sorted({o["row"] for o in options})]
    assert [o["id"] for o in options if o["check"]] == ["originals", "stayInPath", "followNext", "robots"]
    for above, row in zip(rows, rows[1:]):
        if all(o["check"] for o in row):
            gap = min(o["top"] for o in row) - max(o["bottom"] for o in above)
            assert 8 <= gap <= 25, (width, [o["id"] for o in row], gap)
    for row in rows:
        fields = [o for o in row if not o["check"]]
        checks = [o for o in row if o["check"]]
        if fields and checks:  # level with the inputs beside them
            assert all(abs(o["middle"] - fields[0]["middle"]) <= 8 for o in checks), (width, row)
        if checks:  # and level with each other
            assert max(o["top"] for o in checks) - min(o["top"] for o in checks) < 1, (width, row)


def test_the_folder_options_stay_in_one_line(web):  # noqa: F811
    web.set_viewport_size({"width": 1280, "height": 900})
    Api(web)
    web.goto(HOME)
    _ready_form(web)
    web.check('input[name="source"][value="folder"]')
    options = web.evaluate(OPTIONS)
    assert [o["id"] for o in options] == ["nearDups", "maxImages", "minMp"]
    assert len({o["row"] for o in options}) == 1
