"""1.22.0 feature 10: Press Load more and collect while scrolling."""

from __future__ import annotations

import asyncio
import contextlib
import http.server
import json
import random
import re
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from playwright.async_api import async_playwright
from pydantic import ValidationError
from review_support import LOCAL, TAG, PicFake, make_client, png, settings, wait_final, wait_until
from test_signin import HERE, _save_signin, _settings

import crawler_app
import crawler_app.crawler as crawler_mod
import crawler_app.runs as runs_mod
from crawler_app.crawler import Collected, LoadMore, PageError, PageResult, extract_candidates, load_page
from crawler_app.runs import Run, RunOptions
from crawler_app.server import RunIn, create_app, run_in_from_meta, run_options

HTML = {"Content-Type": "text/html; charset=utf-8"}
SPACER = "data:image/gif;base64,R0lGODlhAQABAAAAACw="


class Site:
    """A website on 127.0.0.1. `pages`: {path: a body, or (status, headers, content), or a function of the whole path
    that gives one of them}; /i<n>.png is a picture of its own for every n, /s<n>.png one of 20 by 20."""

    def __init__(self, pages, hold=()):
        self.hits: list[str] = []
        self.release = threading.Event()  # what is in `hold` is answered only after this
        site = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                site.hits.append(self.path)
                path = self.path.split("?")[0]
                if path in hold:
                    site.release.wait(30)
                got = pages.get(path)
                if callable(got):
                    got = got(self.path)
                if got is None and (m := re.fullmatch(r"/(?:\w+/)?([is])(\d+)\.png", path)):
                    n = int(m[2])
                    size = (200 + n, 150) if m[1] == "i" else (20, 20)
                    got = 200, {"Content-Type": "image/png"}, png((255, 0, 0), size)
                if isinstance(got, str):
                    got = 200, HTML, f"<!doctype html><html><body>{got}</body></html>".encode()
                status, headers, body = got or (404, {}, b"not found")
                with contextlib.suppress(OSError):  # the page is already closed
                    self.send_response(status)
                    for k, v in {**headers, "Content-Length": str(len(body))}.items():
                        self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(body)

            do_POST = do_GET  # noqa: N815 - a beacon

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.root = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()  # soon closed

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()

    def asked(self, start):
        return [h for h in self.hits if h.startswith(start)]


def growing(batches, label="Load more", each=2, more="", id="more"):
    """A list with its first batch and a button that adds the others, then goes away. Presses show as /pressed-<id>."""
    return f"""<div id="g"></div><button id="{id}">{label}</button><script>
(() => {{
  let n = 0;
  const b = document.getElementById("{id}");
  const add = () => {{
    for (let i = 0; i < {each}; i++) {{ const m = new Image(); m.src = '/i' + n++ + '.png'; g.append(m); }}
    if (n >= {batches * each}) b.remove();
  }};
  add();
  b.onclick = () => {{ fetch('/pressed-{id}'); add(); {more} }};
}})();</script>"""


def pictures(n, start=0):
    return [f"/i{i}.png" for i in range(start, n)]


def held(context):
    """What load_page left behind in a browser context: open pages and request handlers."""
    return len(context.pages), len(context._impl_obj._routes)


SHARED = {}  # load()'s browser and the loop it runs in: starting one takes longer than most of these pages


@pytest.fixture(scope="module", autouse=True)
def _one_browser():
    with asyncio.Runner() as runner:
        SHARED["runner"] = runner
        try:
            yield
        finally:
            async def close():
                await SHARED["browser"].close()
                await SHARED["pw"].stop()

            if "browser" in SHARED:
                runner.run(close())
            SHARED.clear()


async def windows(browser, most=5.0):
    """The windows open in the whole browser, also those Playwright was never told of. Closing takes a moment."""
    session = await browser.new_browser_cdp_session()
    end = time.monotonic() + most
    while True:
        targets = (await session.send("Target.getTargets"))["targetInfos"]
        left = [t["url"] for t in targets if t["type"] == "page"]
        if not left or time.monotonic() > end:
            await session.detach()
            return left
        await asyncio.sleep(0.05)


async def shared_browser():
    if "browser" not in SHARED:
        SHARED["pw"] = await async_playwright().start()
        SHARED["browser"] = await SHARED["pw"].chromium.launch()
    return SHARED["browser"]


def load(site, path="/", steps=0, more=LoadMore(), timeout=20, **kw) -> PageResult:
    """load_page in a new browser context. No scrolling (it takes the time) unless a test needs it. Always: the page is
    closed, and no handler and no window is left."""

    async def go():
        browser = await shared_browser()
        context = await browser.new_context(service_workers="block" if more else "allow")
        try:
            return await load_page(context, site.root + path, timeout, steps, load_more=more, **kw)
        finally:
            left = held(context), await windows(browser)
            await context.close()
            assert left == ((0, 0), [])

    return SHARED["runner"].run(go())


def names(site, page):
    return [c.url.replace(site.root, "") for c in page.images]


@pytest.fixture(autouse=True)
def _soon_done(monkeypatch):
    """Most pages here end with the button gone for good: that is not waited out in full."""
    monkeypatch.setattr(crawler_mod, "LOAD_MORE_BACK_S", 0.1)
    monkeypatch.setattr(crawler_mod, "LOAD_MORE_START_S", 0.05)


@pytest.fixture
def quick(monkeypatch):
    """The same for pages where presses are of no use."""
    monkeypatch.setattr(crawler_mod, "LOAD_MORE_WAIT_S", 1.0)


@pytest.fixture
def at_once(monkeypatch):
    """For pages that add what they add in the press itself: nothing that comes later is waited for."""
    short = crawler_mod.STEP_JS.replace("t < 6", "t < 1")
    assert short != crawler_mod.STEP_JS
    monkeypatch.setattr(crawler_mod, "STEP_JS", short)
    monkeypatch.setattr(crawler_mod, "LOAD_MORE_WAIT_S", 0.3)


# ---- putting several looks at a page together ----------------------------------------------------------------------


def _img(src=None, **kw):
    return {"src": src, "current": None, "srcset": None, "dsrc": [], "dsrcset": None, "nw": 0, "nh": 0, "pic": [],
            "wider": [], "lazypic": False, "link": None, "full": [], **kw}


def _raw(*imgs, base="https://s.com/", **kw):
    return {"base": base, "imgs": list(imgs), "bgs": [], "tiles": [], "og": [], "links": [], "nexts": [], **kw}


def look(*imgs, base="https://s.com/", bgs=(), links=(), **kw):
    """What SNAPSHOT_JS gives, one below the other and all in view. A picture, background or link can say which element
    it is (`el`), in which row (`y`), whether it is in view (`seen`) and what else its data attributes hold (`says`)."""
    def placed(items):
        return [{"base": base, "says": [], **{k: v for k, v in i.items() if k not in ("el", "y", "seen")},
                 "spot": {"el": i.get("el", n), "at": [0, 200 * i.get("y", n), 300, 150], "seen": i.get("seen", True)}}
                for n, i in enumerate(items)]
    return _raw(*placed(imgs), base=base, bgs=placed(bgs), links=placed(links), **kw)


def together(*looks):
    found = Collected()
    for r in looks:
        found.add(r)
    return found


def urls(found):
    return [c.url for c in extract_candidates(found.raw(), "https://s.com/")[0]]


def off(*imgs):
    """What a search without Load more finds in the same markup."""
    return [c.url for c in extract_candidates(_raw(*imgs), "https://s.com/")[0]]


def test_the_same_picture_seen_twice_is_one_and_the_order_is_kept():
    b, a, c = _img("b.jpg", el=1, y=0), _img("a.jpg", el=2, y=1), _img("c.jpg", el=3, y=2)
    found = together(look(b, a), look({**a, "nw": 640, "nh": 480}, c))
    raw = found.raw()
    assert [i["src"] for i in raw["imgs"]] == ["b.jpg", "a.jpg", "c.jpg"]
    assert (raw["imgs"][1]["nw"], raw["imgs"][1]["nh"]) == (640, 480)  # the size it has once it is loaded
    found.add(look(a, c))  # unloaded again by the page: the size stays
    assert found.raw()["imgs"][1]["nw"] == 640
    found.add(look({**a, "el": 9, "y": 5}))  # another element, somewhere else
    assert len(found.raw()["imgs"]) == 3
    assert not found.add(look({**a, "el": 9, "y": 5}))  # nothing has changed


@pytest.mark.parametrize("before, after", [
    (_img(SPACER, dsrc=["/a.jpg"], nw=1, nh=1), _img("/a.jpg", current="https://s.com/a.jpg", nw=640, nh=480)),
    (_img(SPACER, dsrc=["/a.jpg"], nw=1, nh=1), _img("/a.jpg", dsrc=["/a.jpg"], nw=640, nh=480)),
    (_img(SPACER, dsrcset="/a.jpg 1x"),
     _img(SPACER, current="https://s.com/a.jpg", srcset="/a.jpg 1x", nw=640, nh=480)),
    (_img("/a.jpg", srcset="/a.jpg 1x, /b.jpg 2x"),
     _img("/a.jpg", srcset="/a.jpg 1x, /b.jpg 2x", current="https://s.com/a.jpg", nw=640, nh=480)),
])
@pytest.mark.parametrize("moved", [0, 7])  # pictures above it can have pushed it down
def test_a_lazy_picture_is_the_same_before_and_after_it_loads(before, after, moved):
    found = together(look(before), look({**after, "y": moved}))
    assert len(found.raw()["imgs"]) == 1 and urls(found) == off(after)
    assert found.count(extract_candidates(found.raw(), "https://s.com/")[0]) == 1


def test_pictures_that_share_an_address_keep_their_own_links_and_an_empty_placeholder_is_not_remembered():
    icons = [_img("/icon.png", link=f"https://s.com/{n}.jpg") for n in "ab"]
    found = together(look(*icons, _img(SPACER, nw=1, nh=1), _img()), look(*icons), look())
    assert [i["link"] for i in found.raw()["imgs"]] == ["https://s.com/a.jpg", "https://s.com/b.jpg"]
    assert len(together(look(_img(SPACER, link="https://s.com/a.jpg")), look()).raw()["imgs"]) == 1


def test_the_other_lists_are_joined_and_the_next_links_are_the_last_ones():
    tile = {"el": 1, "y": 1, "bg": 'url("https://s.com/t.jpg")', "link": "https://s.com/full.jpg", "full": []}
    b1, b2 = {"el": 2, "y": 2, "bg": "b1"}, {"el": 3, "y": 3, "bg": "b2"}
    links = [{"el": n, "y": n, "href": f"l{n}"} for n in range(4)]
    found = together(look(bgs=[tile, b1], og=["o"], links=links[1:3], nexts=[{"href": "p2"}]),
                     look(bgs=[dict(tile), b2], links=links[2:], nexts=[{"href": "p3"}]))
    raw = found.raw()
    assert (raw["bgs"], raw["og"], raw["links"]) == ([tile["bg"], "b1", "b2"], ["o"], ["l1", "l2", "l3"])
    assert [t["link"] for t in raw["tiles"]] == [tile["link"]] and raw["nexts"] == [{"href": "p3"}]


def test_a_relative_address_has_the_base_it_came_with():
    """The page has changed its own address, which means nothing for what was there before (SNAPSHOT_JS tells)."""
    there = [_img("a.jpg", current="https://s.com/g/a.jpg", nw=9, nh=9), _img(SPACER, srcset="c.jpg 2x")]
    there = [{**i, "base": "https://s.com/g/"} for i in there]
    found = together(look(*there), look(*there, _img("b.jpg"), base="https://s.com/g/page/2/"))
    assert urls(found) == [f"https://s.com/g/{n}.jpg" for n in ("a", "c", "page/2/b")]


SAME_WORD = [
    # a word, or one placeholder file, in a lazy-load attribute of every picture; the real address elsewhere
    [_img(f"/s{n}.jpg", srcset=f"/s{n}.jpg 1x, /b{n}.jpg 2x", dsrc=["progressive"]) for n in range(5)],
    [_img(f"/s{n}.jpg", srcset=f"/s{n}.jpg 1x, /b{n}.jpg 2x", dsrc=["/blank.gif"]) for n in range(5)],
    [_img(SPACER, srcset=f"/s{n}.jpg 300w, /b{n}.jpg 900w", dsrc=["/blank.gif"]) for n in range(5)],
    [_img(f"/s{n}.jpg", pic=[f"/p{n}.webp"], dsrc=["progressive"]) for n in range(5)],
    [_img(f"/s{n}.jpg", dsrc=["/blank.gif"], full=[f"/f{n}.jpg"]) for n in range(5)],
    [_img(f"/s{n}.jpg", dsrcset="lazyload", dsrc=["true"], srcset=f"/b{n}.jpg") for n in range(5)],
]


@pytest.mark.parametrize("imgs", SAME_WORD)
@pytest.mark.parametrize("loaded", [{}, {"nw": 640, "nh": 480}])
@pytest.mark.parametrize("reused", [False, True])
def test_pictures_that_share_a_lazy_load_attribute_are_all_kept(imgs, loaded, reused):
    """All at once, or one after the other in the same element, further down each time."""
    imgs = [{**i, **loaded, "current": loaded and i["src"][:1] == "/" and "https://s.com" + i["src"] or None,
             "says": i["dsrc"]} for i in imgs]
    if reused:
        found = together(*[look({**i, "el": 1, "y": n}) for n, i in enumerate(imgs) for _ in range(2)])
    else:
        found = together(*[look(*imgs)] * 2)
    assert urls(found) == off(*imgs) and len(urls(found)) >= 5


def test_two_pictures_that_only_differ_once_loaded_are_both_kept():
    one = _img("/d.jpg", srcset="/b.jpg 1x, /b.jpg 2x", pic=["/c.jpg 700w"])
    two = _img("/d.jpg", dsrcset="/b.jpg 900w")
    loaded = [{**one, "current": "https://s.com/c.jpg", "nw": 500, "nh": 500},
              {**two, "current": "https://s.com/d.jpg", "nw": 500, "nh": 500}]
    assert off(*loaded) == ["https://s.com/c.jpg", "https://s.com/b.jpg"]
    assert urls(together(look(one, two), look(*loaded))) == off(*loaded)


LARGE = "https://s.com/large.jpg"


@pytest.mark.parametrize("now", [{"link": LARGE}, {"full": ["/large.jpg"]}, {"link": LARGE, "full": ["/huge.jpg"]}])
def test_a_link_or_full_size_address_that_comes_later_belongs_to_the_same_picture(now):
    first, seen = _img("/t.jpg", el=1, y=1), _img("/t.jpg", el=1, y=1, nw=300, nh=200)
    a, z = _img("/a.jpg", el=0, y=0), _img("/z.jpg", el=2, y=2)
    found = together(look(a, first, z), look({**seen, **now}))
    assert urls(found) == ["https://s.com/a.jpg", LARGE, "https://s.com/z.jpg"]  # in its old place
    assert found.raw()["imgs"][1]["nw"] == 300
    found.add(look({**first, **now, "el": 9}, first))  # made anew; and, for a moment, as it was at first
    assert urls(found) == ["https://s.com/a.jpg", LARGE, "https://s.com/z.jpg"]
    assert urls(together(look(seen), look({**first, **now, "y": 8}))) == [LARGE]  # unloaded, and pushed down
    out = {**first, "seen": False}
    assert urls(together(look({**seen, **now}), look(out))) == [LARGE]  # and gone again, out of view


def test_a_link_that_comes_later_takes_no_other_picture_away():
    plain, thumb = _img("/t.jpg", el=1, y=1), _img("/t.jpg", el=2, y=2)
    both = [LARGE, "https://s.com/t.jpg"]
    for looks in (
        [look(plain, {**thumb, "link": LARGE})] * 2,  # there from the start
        [look(plain, thumb), look(plain, {**thumb, "link": LARGE})],  # around one of the two
        [look(plain), look({**thumb, "link": LARGE})],  # another element: the first may have been dropped by a list
    ):
        assert sorted(urls(together(*looks))) == both
    links = [f"https://s.com/{n}.jpg" for n in "ab"]
    assert urls(together(*[look({**plain, "y": n, "link": x}) for n, x in enumerate(links)])) == links
    wrapped = [{**i, "link": x} for i, x in zip((plain, thumb), links)]
    assert sorted(urls(together(look(plain, thumb), look(*wrapped)))) == links


def test_a_background_tile_whose_link_comes_later_is_one():
    tile = {"el": 1, "y": 0, "bg": 'url("https://s.com/t.jpg")', "link": None, "full": ["/f.jpg"]}
    found = together(look(bgs=[tile]), look(bgs=[{**tile, "link": LARGE}]))
    assert urls(found) == [LARGE]
    found.add(look(bgs=[{**tile, "link": "https://s.com/other.jpg", "y": 3}]))
    assert urls(found) == [LARGE, "https://s.com/other.jpg"]


REAL = _img("/real.jpg", nw=640, nh=480)
BLURRED = _img("/blurred.jpg", nw=40, nh=30)
FAR = {"seen": False}


@pytest.mark.parametrize("shown, kept", [
    ([{**BLURRED, **FAR}, REAL], ["real"]),
    ([BLURRED, REAL], ["real"]),  # slow: the placeholder was in view
    ([BLURRED, {**REAL, **FAR}], ["real"]),  # slower still
    ([REAL, {**BLURRED, **FAR}], ["real"]),  # put back
    ([{**BLURRED, **FAR}, {**REAL, "nw": 40, "nh": 30}, {**BLURRED, **FAR}], ["real"]),  # the sizes don't tell
    ([REAL, {**BLURRED, "nw": 900, "nh": 900, "says": ["/real.jpg"], **FAR}], ["real"]),
    ([REAL, _img(SPACER, nw=1, nh=1, **FAR)], ["real"]),
    ([{**BLURRED, "says": ["/real.jpg"]}, {**REAL, "y": 9}], ["real"]),  # pushed down while it loaded
    ([{**BLURRED, **FAR}, {**REAL, "y": 9}], ["real"]),
    ([{**REAL, "y": 0}, {**BLURRED, "y": 9}], ["real", "blurred"]),  # a list has used it for another one
    ([REAL, _img("/other.jpg", nw=640, nh=480)], ["other"]),
    ([{**REAL, "says": ["/real.jpg"]}, _img("/other.jpg", says=["/other.jpg"], nw=640, nh=480)], ["real", "other"]),
    ([{**BLURRED, **FAR}], ["blurred"]),
])
@pytest.mark.parametrize("anew", [False, True])
def test_what_an_element_shows_later_in_the_same_place_and_in_another(shown, kept, anew):
    """`anew`: the page replaces the element each time."""
    looks = [look({**i, "el": n if anew else 0}) for n, i in enumerate(shown)]
    assert urls(together(*looks)) == [f"https://s.com/{n}.jpg" for n in kept]


def test_a_list_that_a_press_replaces_is_not_taken_for_better_copies():
    old, new = ([_img(f"/{x}{n}.jpg", nw=640, nh=480) for n in range(3)] for x in "ab")
    new[2]["seen"] = False
    for elements in 0, 10:
        found = together(look(*old))
        found.clicks += 1
        found.add(look(*old, _img("/loading.gif", nw=300, nh=300, el=99)))  # not yet
        found.add(look(*[{**i, "el": elements + n} for n, i in enumerate(new)]))
        assert sorted(urls(found)) == [
            *(f"https://s.com/{x}{n}.jpg" for x in "ab" for n in range(3)), "https://s.com/loading.gif"]


def test_what_was_never_in_view_is_forgotten_and_a_placeholder_is_counted_once():
    blurred = [_img(f"/lq{n}.jpg", nw=40, nh=30, seen=False) for n in range(3)]
    found = together(look(REAL, *[{**i, "el": 1 + n} for n, i in enumerate(blurred)]), look(REAL))
    assert urls(found) == ["https://s.com/real.jpg"]
    shared = [_img("/ph.jpg", nw=640, nh=480, el=n, y=n, seen=False) for n in range(4)]
    real = [_img(f"/{n}.jpg", nw=640, nh=480, el=n, y=n) for n in range(4)]
    found = together(look(*real[:2], *shared[2:]), look(*shared[:2], *real[2:]))
    assert urls(found) == [f"https://s.com/{n}.jpg" for n in range(4)]


# ---- pages of every kind -------------------------------------------------------------------------------------------

KINDS_JS = r"""
const spacer = 'data:image/gif;base64,R0lGODlhAQABAAAAACw=', shared = '/ph/i0.png';
const real = i => `/i${i}.png`, blurred = i => `/s${i}.png`, thumb = i => `/t/i${i}.png`;
const img = (box, attrs) => {
  const m = box.querySelector('img') || box.appendChild(new Image());
  for (const [k, v] of Object.entries(attrs)) if (v === null) m.removeAttribute(k); else m.setAttribute(k, v);
};
const bg = (box, url, data) => {
  const d = box.querySelector('i') || box.appendChild(document.createElement('i'));
  d.style.backgroundImage = `url(${url})`;
  if (data) d.dataset.bg = data;
};
const link = (box, href) => {
  let a = box.querySelector('a');
  if (!a) { a = document.createElement('a'); a.append(...box.childNodes); box.append(a); }
  a.setAttribute('href', href);
};
const anew = (box, src) => { box.innerHTML = ''; img(box, {src}); };
// How a picture is written: [out of view, in view].
const STYLES = {
  plain: [(b, i) => img(b, {src: real(i)}), () => {}],
  dataSrc: [(b, i) => img(b, {src: spacer, 'data-src': real(i)}), (b, i) => img(b, {src: real(i)})],
  dataSrcTaken: [(b, i) => img(b, {src: shared, 'data-src': real(i)}),
    (b, i) => img(b, {src: real(i), 'data-src': null})],
  dataEcho: [(b, i) => img(b, {src: shared, 'data-echo': real(i)}), (b, i) => img(b, {src: real(i)})],
  dataHq: [(b, i) => img(b, {src: blurred(i), 'data-hq': real(i)}), (b, i) => img(b, {src: real(i)})],
  blurred: [(b, i) => img(b, {src: blurred(i)}), (b, i) => img(b, {src: real(i)})],
  shared: [b => img(b, {src: shared}), (b, i) => img(b, {src: real(i)})],
  empty: [b => img(b, {src: null}), (b, i) => img(b, {src: real(i)})],
  srcset: [(b, i) => img(b, {src: thumb(i), srcset: null}), (b, i) => img(b, {srcset: real(i) + ' 2x'})],
  dataSrcset: [(b, i) => img(b, {src: spacer, srcset: null, 'data-srcset': `${thumb(i)} 200w, ${real(i)} 800w`}),
    (b, i) => img(b, {srcset: `${thumb(i)} 200w, ${real(i)} 800w`})],
  word: [(b, i) => img(b, {src: thumb(i), srcset: `${thumb(i)} 1x, ${real(i)} 2x`, 'data-lazy': 'progressive'}),
    () => {}],
  replaced: [(b, i) => anew(b, blurred(i)), (b, i) => anew(b, real(i))],
  background: [b => bg(b, shared), (b, i) => bg(b, real(i))],
  backgroundData: [(b, i) => bg(b, blurred(i), real(i)), (b, i) => bg(b, real(i))],
  tile: [(b, i) => { bg(b, shared); link(b, real(i)); }, (b, i) => bg(b, thumb(i))],
  linkRewritten: [(b, i) => { img(b, {src: thumb(i)}); link(b, '/view/' + i); }, (b, i) => link(b, real(i))],
  linkLate: [(b, i) => anew(b, thumb(i)), (b, i) => link(b, real(i))],
  dataFull: [(b, i) => img(b, {src: thumb(i), 'data-full': null}), (b, i) => img(b, {'data-full': real(i)})],
};
const [hide, show] = STYLES[C.style], g = document.getElementById('g'), boxes = new Map();
const box = () => document.createElement('p');
// Shows picture i in a box; `out`: whether one that has left the view goes back to its placeholder.
const fill = (b, i, near, out) => {
  const was = boxes.get(b);
  if (!was || was.i !== i || (was.near && !near && out)) hide(b, i);
  else if (was.near || !near) return;
  if (near) show(b, i);
  boxes.set(b, {i, near});
};
let n = C.button ? C.n / 2 : C.n;
const first = {keep: () => {
  const near = b => {
    const r = b.getBoundingClientRect();
    return r.bottom > -C.margin && r.top < innerHeight + C.margin;
  };
  for (let i = boxes.size; i < n; i++) {
    const b = box();
    (C.columns ? g.children[i % 2] : g).append(b);
    fill(b, i, false);
  }
  for (const [b, {i}] of [...boxes]) fill(b, i, near(b), C.out);
}, list: () => {
  // Only the rows near the view are there; the others are dropped, or their elements used again.
  const row = 260, per = 2, slots = (Math.ceil(innerHeight / row) + 1 + 2 * C.over) * per;
  const from = Math.max(0, Math.min(Math.ceil(n / per) * per - slots,
    (Math.floor((scrollY - g.offsetTop) / row) - C.over) * per));
  const now = [...Array(slots).keys()].map(k => from + k).filter(i => i < n), top = i => Math.floor(i / per) * row;
  const near = now.map(i => { const y = g.offsetTop + top(i) - scrollY; return y > -row && y < innerHeight; });
  const old = [...g.children];
  const here = now.map((i, k) => C.list === 'anew' ? box()
    : C.list === 'dropped' ? old.find(b => boxes.get(b).i === i) || box()
    : old[C.list === 'inTurn' ? i % slots : k] || box());  // or 'shifted'
  if (C.list !== 'inTurn') g.replaceChildren(...here); else here.forEach(b => b.isConnected || g.append(b));
  g.style.cssText = `display:block;position:relative;height:${Math.ceil(n / per) * row}px`;
  here.forEach((b, k) => {
    b.style.cssText = `position:absolute;top:${top(now[k])}px;left:${now[k] % per * 320}px`;
    fill(b, now[k], near[k], true);
  });
}}[C.list === 'keep' ? 'keep' : 'list'];
if (C.columns) g.append(document.createElement('div'), document.createElement('div'));
first();
let at = scrollY;
addEventListener('scroll', () => { if (scrollY !== at) { at = scrollY; first(); } });
const more = document.getElementById('more');
if (C.button) more.onclick = () => { more.remove(); n = C.n; first(); }; else more.remove();
"""


def page_of(kind):
    size = "p{width:300px;height:250px;margin:0 0 10px} img,i{display:block;width:300px;height:240px}"
    if kind.get("unsized"):
        size = "p{margin:0 0 10px} img{display:block} i{display:block;width:300px;height:240px}"
    columns = "#g{display:flex} #g div{width:320px}" if kind.get("columns") else ""
    return (f"<style>body{{margin:0}} {size} {columns}</style><h1>x</h1><div id=g></div><button id=more>Load more"
            f"</button><script>const C = {json.dumps(kind)};{KINDS_JS}</script>")


STYLES = re.findall(r"^  (\w+): \[", KINDS_JS, re.MULTILINE)


def load_all(kinds, *ways):
    """Every kind of page, loaded in each way: [(kind, the addresses of the site's root taken off, one per way)]."""
    with Site({f"/{n}": page_of(kind) for n, kind in enumerate(kinds)}) as site:
        async def one(n, turn):
            async with turn:
                context = await (await shared_browser()).new_context(viewport={"width": 1280, "height": 900})
                try:
                    return [await load_page(context, f"{site.root}/{n}", 60, 30, load_more=way) for way in ways]
                finally:
                    await context.close()

        async def go():
            await shared_browser()
            turn = asyncio.Semaphore(6)
            return await asyncio.gather(*[one(n, turn) for n in range(len(kinds))])

        return [(kind, [[tuple(u.replace(site.root, "") for u in c.urls) for c in page.images] for page in pages])
                for kind, pages in zip(kinds, SHARED["runner"].run(go()))]


def test_a_page_that_keeps_its_pictures_gives_what_it_gives_without_load_more():
    """The same pictures, in the same order, with the same addresses to fall back on, however the page loads them."""
    assert len(STYLES) == 18
    rnd = random.Random(22)
    kinds = [{"style": style, "list": "keep", "n": rnd.choice([10, 14]), "margin": rnd.choice([0, 200, 900]),
              **rnd.choice([{}, {"columns": True}, {"unsized": True}])} for style in STYLES]
    for kind, (without, page) in load_all(kinds, None, LoadMore()):
        assert page == without and len(page) >= kind["n"], kind


def test_a_list_that_drops_or_reuses_its_elements_gives_every_picture_once_and_no_placeholder():
    """Also one that puts placeholders back in what has left the view, and with a button."""
    rnd = random.Random(1)
    kinds = [{"style": style, "list": how, "n": rnd.choice([12, 20]), "over": rnd.choice([0, 1, 3]), "margin": 0,
              "button": rnd.random() < 0.5, "out": True}
             for style in STYLES for how in rnd.sample(["anew", "dropped", "inTurn", "shifted", "keep"], 2)]
    for kind, (page,) in load_all(kinds, LoadMore()):
        assert sorted(c[0] for c in page) == sorted(pictures(kind["n"])), kind


# ---- pressing ------------------------------------------------------------------------------------------------------


def test_every_batch_is_loaded_with_it_and_only_the_first_without(at_once):
    with Site({"/": growing(4)}) as site:
        page = load(site, steps=3)
        assert names(site, page) == pictures(8) and page.clicks == 3
        assert page.url == site.root + "/" and page.next is None and not page.next_loaded
        site.hits.clear()
        page = load(site, more=None)
        assert names(site, page) == pictures(2) and page.clicks == 0 and site.asked("/pressed") == []


def test_with_it_off_the_browser_is_asked_for_what_it_always_was(monkeypatch):
    """The scripts run in the page, in order; no route, no other handler, no session."""
    asked = []

    class Page:
        url = "https://s.com/"

        async def goto(self, url, **kw):
            asked.append(("goto", url, kw))

        async def evaluate(self, js, *args):
            asked.append((js, *args))
            return _raw(_img("/a.png"))

        async def close(self):
            asked.append("close")

    class Context:
        async def new_page(self):
            return Page()

    page = asyncio.run(load_page(Context(), "https://s.com/", 5, 7))
    assert [c.url for c in page.images] == ["https://s.com/a.png"]
    assert asked == [("goto", "https://s.com/", {"wait_until": "domcontentloaded", "timeout": 5000}),
                     (crawler_mod.SCROLL_JS, 7), (crawler_mod.IMAGES_DONE_JS, crawler_mod.IMAGES_WAIT_MS),
                     (crawler_mod.EXTRACT_JS,), "close"]


PRESSED = [
    "<button id=b>Load more</button>", "<button id=b>  LOAD\n more \u2026 </button>",
    "<button id=b>Show more photos</button>",
    "<button id=b>View more images \u2193</button>", "<button id=b>See more</button>", "<a id=b>Load more</a>",
    '<a id=b href="#">Show more</a>', '<a id=b href="javascript:void(0)">Load more results</a>',
    "<div id=b role=button>Load more</div>", '<input id=b type=button value="Load more">',
    '<button id=b aria-label="Load more"><svg width=20 height=20></svg></button>',
    '<button id=b aria-label="Show more pictures">Show more</button>',
    "<button id=b>+ Load more (24)</button>", "<button id=b>Show more [1,234] \u25be</button>",
    "<button id=b>\u2b07\ufe0f Load more | 12 \u00bb</button>", "<button id=b>\ue5cf View more photos \u22ef</button>",
]


def test_buttons_that_are_pressed():
    """Each adds a picture of its own and goes."""
    body = "".join("<p>" + b.replace("id=b", f"id=b{n} class=b") + "</p>" for n, b in enumerate(PRESSED))
    script = """<script>document.querySelectorAll('.b').forEach(b => { b.onclick = () => {
  b.insertAdjacentHTML('beforebegin', `<img src=/i${b.id.slice(1)}.png>`); b.remove(); }; });</script>"""
    with Site({"/": body + script}) as site:
        page = load(site)
    assert sorted(names(site, page)) == sorted(pictures(len(PRESSED))) and page.clicks == len(PRESSED)


NEVER = [
    "<button>Delete more</button>", "<button>Show more comments</button>", "<button>More</button>",
    '<button aria-label="Show more comments">Show more</button>', "<button disabled>Load more</button>",
    '<button aria-disabled="true">Load more</button>', '<button style="display:none">Load more</button>',
    '<button style="visibility:hidden">Load more</button>', '<button style="opacity:0">Load more</button>',
    '<button style="position:absolute;left:-9999px">Load more</button>',
    "<form action=/sent><button>Load more</button></form>",
    "<form action=/sent><button type=button>Load more</button></form>",
    "<form id=f action=/sent></form><button form=f>Load more</button>",
    '<a href="/other">Load more</a>', '<a href="?page=2">Load more</a>', '<a href="">Load more</a>',
    '<a href="/other"><button>Load more</button></a>', '<div role=button><a href="/other">Load more</a></div>',
    '<a role=button href="/other">Load more</a>', "<div inert><button>Load more</button></div>", "<p>Load more</p>",
    # it sells something
    "<button>Load more $4.99</button>", "<button>$9.99 Load more</button>", "<button>Load more (\u20ac5)</button>",
    "<button>Load more 4,99 \u20ac</button>", "<button>Load more 4.99</button>", "<button>4.99 Load more</button>",
    "<button>Load more - 5 USD</button>", "<button>Load more \U0001f4b0 5</button>",
    '<button aria-label="Load more $5">Load more</button>',
    # nobody can see it
    '<button style="position:absolute;top:-9999px">Load more</button>',
    '<div style="position:absolute;top:-9999px"><button>Load more</button></div>',
    '<button style="position:fixed;bottom:-400px">Load more</button>',
    '<button style="clip-path:inset(100%)">Load more</button>',
    '<div style="clip-path:inset(50%)"><button>Load more</button></div>',
    '<button style="clip-path:circle(0)">Load more</button>',
    '<button style="clip-path:polygon(0 0, 0 0, 0 0)">Load more</button>',
    '<button style="position:absolute;clip:rect(0,0,0,0)">Load more</button>',
    '<div style="height:0;overflow:hidden"><button>Load more</button></div>',
    '<div style="max-height:0;overflow:hidden"><p><button>Load more</button></p></div>',
    '<div style="width:0;overflow:clip"><button>Load more</button></div>',
    '<div style="position:relative;height:0;overflow:hidden"><p style="position:absolute"><button>Load more</button></p>'
    '</div>',
    '<div style="height:50px;overflow:hidden"><p style="height:900px"></p><button>Load more</button></div>',
    '<div style="height:50px;overflow:auto;position:relative"><p style="height:900px"></p>'
    '<button style="position:absolute;top:-9999px">Load more</button></div>',
]


SEEN = [
    # behind a cookie banner that covers everything, also one that keeps the page from being scrolled
    '%s<div style="position:fixed;inset:0;background:#fff;z-index:9">Cookies?</div>',
    '<style>html,body{height:100%%;margin:0;overflow:hidden}</style><p style="height:3000px"></p>%s'
    '<div style="position:fixed;inset:0;background:#fff">Cookies?</div>',
    '%s<dialog id=d>Cookies?</dialog><script>d.showModal()</script>',
    '<div style="pointer-events:none">%s</div>',
    '<p style="height:9000px"></p>%s<div style="position:fixed;bottom:0;width:100%%;height:200px">bar</div>',
    '<div style="height:200px;overflow:auto"><p style="height:3000px"></p>%s</div>',
    '<div style="width:300px;overflow-x:scroll"><div style="width:5000px;text-align:right">%s</div></div>',
    # scrolled past
    '<div id=box style="height:200px;overflow:auto">%s<p style="height:3000px"></p></div>'
    '<script>box.scrollTop = 2000</script>',
    '<style>html{overflow:hidden}body{height:300px;margin:0;overflow:auto}</style>%s<p style="height:3000px"></p>'
    '<script>document.body.scrollTop = 2000</script>',
    '%s<p style="height:9000px"></p><script>scrollTo(0, 5000)</script>',
    # not cut off by the box around it
    '<div style="height:0;overflow:hidden"><div style="position:absolute">%s</div></div>',
    '<div style="height:0">%s</div>', '<div style="display:contents;overflow:hidden">%s</div>',
    '<span style="overflow:hidden">%s</span>', '<div style="position:relative;overflow:hidden">%s</div>',
    '<div style="clip-path:inset(0 round 9px)">%s</div>',
    '<div style="clip-path:polygon(0 0, 100%% 0, 100%% 100%%, 0 100%%)">%s</div>',
]


@pytest.mark.parametrize("around", SEEN)
def test_a_button_that_a_person_can_get_to_is_pressed(around):
    with Site({"/": around % growing(2)}) as site:
        page = load(site)
    assert page.clicks == 1 and names(site, page) == pictures(4)


def test_what_is_never_pressed(at_once):
    # any click at all, wherever it lands, would show, with what was pressed
    script = "<script>addEventListener('click', e => fetch('/pressed?' + e.target.outerHTML), true)</script>"
    with Site({"/": "".join(f"<div>{b}</div>" for b in NEVER) + script}) as site:
        page = load(site)
        time.sleep(0.2)
    assert page.clicks == 0 and site.hits == ["/"]


SIDEBAR = """<nav><button id=side>Show more</button><p id=more-filters></p></nav>
<script>side.onclick = () => { fetch('/pressed-side'); document.getElementById('more-filters').innerHTML +=
  '<p>one more filter</p>'.repeat(30); }</script>"""


@pytest.mark.parametrize("label", ["Load more", "Show more"])
def test_a_sidebar_button_before_the_real_one_does_not_keep_it_from_being_pressed(label, at_once):
    with Site({"/": SIDEBAR + growing(4, label)}) as site:
        page = load(site, steps=3)
    assert names(site, page) == pictures(8)
    assert len(site.asked("/pressed-more")) == 3
    assert len(site.asked("/pressed-side")) == 1 and page.clicks == 4  # tried last, once, although the page grew


def test_a_clear_label_goes_before_a_bare_one_further_down(at_once):
    with Site({"/": growing(2) + SIDEBAR}) as site:
        page = load(site)
    assert names(site, page) == pictures(4) and site.asked("/pressed") == ["/pressed-more", "/pressed-side"]


def test_a_button_that_only_unfolds_text_is_pressed_once(at_once):
    text = """<img src=/i0.png><p id=t>Some</p><button id=b>See more</button><script>
b.onclick = () => { fetch('/pressed'); t.innerHTML += '<p>text</p>'.repeat(200); }</script>"""
    with Site({"/": text}) as site:
        page = load(site)
    assert names(site, page) == ["/i0.png"] and page.clicks == 1 and len(site.asked("/pressed")) == 1


def test_a_loading_wheel_is_no_new_picture(quick):
    wheel = """<img src=/i0.png><button id=b>Load more</button><script>
b.onclick = () => { fetch('/pressed'); b.insertAdjacentHTML('beforebegin', '<img src="/s' + Date.now() + '.png">'); }
</script>"""
    with Site({"/": wheel}) as site:
        assert load(site).clicks == 1


def test_a_useless_button_is_never_pressed_again_even_when_the_page_makes_it_anew(at_once):
    anew = """<img src=/i0.png><div id=box><button onclick="again()">Load more</button></div><script>
function again() { fetch('/pressed'); box.innerHTML = box.innerHTML; }</script>"""
    with Site({"/": anew}) as site:
        assert load(site).clicks == 1 and len(site.asked("/pressed")) == 1


def test_three_useless_presses_are_the_most(at_once):
    many = "<img src=/i0.png>" + "".join(f"<p><button onclick=\"fetch('/pressed?{i}')\">Show more</button></p>"
                                         for i in range(6))
    with Site({"/": many}) as site:
        page = load(site)
    assert page.clicks == 3 and names(site, page) == ["/i0.png"]
    assert site.asked("/pressed") == ["/pressed?5", "/pressed?4", "/pressed?3"]  # the lowest first


def test_twenty_presses_are_the_most(at_once):
    with Site({"/": growing(1000, each=1)}) as site:
        page = load(site)
    assert crawler_mod.LOAD_MORE_MAX_CLICKS == 20 and page.clicks == 20 and names(site, page) == pictures(21)


def test_a_button_that_is_away_while_it_loads_is_waited_for(monkeypatch):
    monkeypatch.setattr(crawler_mod, "LOAD_MORE_BACK_S", 3.0)
    slow = growing(3, more="""b.disabled = true; b.textContent = 'Loading...';
      setTimeout(() => { b.disabled = false; b.textContent = 'Load more'; }, 900);""")
    with Site({"/": slow}) as site:
        assert names(site, load(site)) == pictures(6)


def test_the_time_limit_gives_what_there_is(monkeypatch):
    assert crawler_mod.LOAD_MORE_BUDGET_S == 90
    monkeypatch.setattr(crawler_mod, "LOAD_MORE_BUDGET_S", 0.5)
    monkeypatch.setattr(crawler_mod, "IMAGES_WAIT_MS", 100)
    monkeypatch.setattr(crawler_mod, "LOAD_MORE_MAX_CLICKS", 10**6)
    with Site({"/": growing(10**6, each=1)}) as site:
        began = time.monotonic()
        page = load(site, timeout=4)  # 4 + 0.1 + 0.5 s
        assert time.monotonic() - began < 40
    assert page.clicks >= 1 and len(page.images) >= 2


@pytest.mark.parametrize("hangs", ["first", "press"])
def test_a_page_whose_script_never_ends(monkeypatch, hangs):
    """With something to show for it: that. With nothing yet: the page failed, after the usual time, not 90 s more."""
    if hangs == "press":
        monkeypatch.setattr(crawler_mod, "LOAD_MORE_BUDGET_S", 0.5)
        body = "<img src=/i0.png><button onclick='for (;;);'>Load more</button>"
    else:
        body = "<img src=/i0.png><script>setTimeout(() => { for (;;); }, 0)</script>"
    monkeypatch.setattr(crawler_mod, "IMAGES_WAIT_MS", 100)
    monkeypatch.setattr(crawler_mod, "PAGE_CLOSE_TIMEOUT_S", 0.5)

    async def go(site):
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            try:
                return await load_page(await browser.new_context(), site.root + "/", 4, 0, load_more=LoadMore())
            finally:
                await browser.close()

    with Site({"/": body}) as site:
        began = time.monotonic()
        if hangs == "press":
            page = asyncio.run(go(site))
            assert names(site, page) == ["/i0.png"] and page.clicks == 1
        else:
            with pytest.raises(PageError, match="did not finish|load failed"):
                asyncio.run(go(site))
        assert time.monotonic() - began < 45


def test_addresses_nobody_can_read_cost_nothing():
    odd = """<a href="http://[bad">x</a><a href="http://[bad/b.jpg"><img src="http://[bad/a.png" data-full="http://[c.jpg">
</a><img src="http://h:port/a.png" srcset="http://[ 2x"><img data-src="//["><i style="background:url('http://[d.png')"></i>"""
    with Site({"/": odd + growing(2)}) as site:
        page = load(site)
        assert [u for u in names(site, page) if u.startswith("/i")] == pictures(4) and page.clicks == 1
        assert sorted(names(site, load(site, more=None)) + pictures(4, 2)) == sorted(names(site, page))


def test_a_look_that_cannot_be_read_costs_the_page_only(monkeypatch):
    monkeypatch.setattr(Collected, "add", lambda self, raw: raw["no such thing"])
    with Site({"/": growing(2)}) as site, pytest.raises(PageError, match=r"could not read .* \(KeyError\)"):
        load(site)


def test_a_list_that_drops_the_pictures_out_of_view_loses_none():
    # six elements for 40 pictures, used again and again, and a button for the other 40
    recycled = """<style>body{margin:0} #g{position:relative} #g img{position:absolute;width:200px;height:150px}</style>
<div id=g></div><button id=b>Load more</button><script>
let total = 40; const row = 200, slots = 6;
const imgs = [...Array(slots)].map(() => g.appendChild(new Image()));
function draw() {
  g.style.height = total * row + 'px';
  const first = Math.max(0, Math.min(total - slots, Math.floor(scrollY / row)));
  imgs.forEach((m, k) => { m.src = '/i' + (first + k) + '.png'; m.style.top = (first + k) * row + 'px'; });
}
addEventListener('scroll', draw); draw();
b.onclick = () => { total += 40; b.remove(); draw(); };
</script>"""
    with Site({"/": recycled}) as site:
        assert sorted(names(site, load(site, steps=40))) == sorted(pictures(80))
        assert len(names(site, load(site, steps=40, more=None))) == 6  # as it was


def test_it_finds_what_is_found_without_it():
    """Pictures with a word or one placeholder file in a lazy-load attribute, some before their lazy loader has run."""
    rows = "".join(f"""<img src=/i{n}.png srcset="/i{n}.png 1x, /i{n + 20}.png 2x" data-lazy=progressive>
<img src=/i{n + 40}.png srcset="/i{n + 40}.png" data-src=/blank.gif>
<a href=/i{n + 60}.png><img src=/i99.png data-lazy=progressive></a>
<img class=z src="{SPACER}" data-src=/i{n + 80}.png>""" for n in range(5))
    loader = """<script>setTimeout(() => document.querySelectorAll('.z').forEach(i => {
  i.src = i.dataset.src; i.removeAttribute('data-src'); }), 400)</script>"""
    with Site({"/": rows + loader}) as site:
        without, page = load(site, more=None), load(site, steps=1)
    assert len(without.images) == 20 and names(site, page) == names(site, without)


@pytest.mark.parametrize("late", [
    # around each picture, or on it, a while after it was there
    "const a = document.createElement('a'); a.href = full; i.replaceWith(a); a.append(i);", "i.dataset.full = full;",
])
def test_a_picture_whose_full_size_address_comes_late_is_not_taken_twice(late):
    page = growing(2, more="""document.querySelectorAll('img').forEach(i => {
      const full = i.src.replace('/i', '/large/i'); %s });""" % late)
    with Site({"/": page}) as site:
        got = load(site)
        assert got.clicks == 1 and names(site, got) == [f"/large/i{n}.png" for n in range(4)]


MOVES = """<div id=g>%s</div><button id=b>Load more</button><script>
b.onclick = () => {
  fetch('/pressed');
  %s
  history.pushState(null, '', '/g/page/2/');
  %s
};</script>"""
RELATIVE = """<img src=i0.png><img src="%s" data-src=i1.png><img src="%s" srcset="i2.png 1x, i3.png 2x">
<img loading=lazy style="display:block;margin-top:9000px" src=i4.png><a href=i5.png><img src=i6.png></a>
<img src=i7.png data-full=i8.png><a href=i9.png>file</a><picture><source srcset="i10.png 900w"><img></picture>
<a href=i11.png style="display:block;height:9px;background:url(i12.png)"></a>
<i data-full=i13.png style="display:block;height:9px;background:url(i14.png)"></i>
<a href=two>a page</a><a rel=next href=three>Next</a>""" % (SPACER, SPACER)


def test_what_a_page_writes_in_its_address_does_not_give_its_pictures_other_ones(at_once, monkeypatch):
    monkeypatch.setattr(crawler_mod, "IMAGES_WAIT_MS", 300)  # one picture is too far down to ever load
    monkeypatch.setattr(crawler_mod, "LOAD_MORE_STEP_MS", 100)
    with Site({"/g/": MOVES % (RELATIVE, "", "")}) as site:
        without, page = load(site, "/g/", more=None), load(site, "/g/")
        assert len(without.images) == 10 and names(site, page) == names(site, without)
        assert page.links == without.links and page.next == site.root + "/g/three"
        assert page.clicks == 1  # it added nothing


def test_pictures_added_around_a_change_of_address_have_the_one_they_were_added_under(at_once):
    add = "g.insertAdjacentHTML('beforeend', `%s`);"
    more = [add % f"<img src='{SPACER}' data-src=i{n}.png><a href=i{n + 1}.png>x</a>" for n in (20, 30)]
    reuse = " z.dataset.src = 'i40.png'; y.href = 'i41.png';"
    first = f"<img id=z src='{SPACER}' data-src=i1.png><a id=y href=i2.png>x</a>"
    with Site({"/g/": MOVES % (first, more[0], more[1] + reuse + " b.remove();")}) as site:
        page = load(site, "/g/")
    assert page.clicks == 1 and sorted(names(site, page)) == sorted(
        [f"/g/i{n}.png" for n in (1, 2, 20, 21)] + [f"/g/page/2/i{n}.png" for n in (30, 31, 40, 41)])


# ---- pages that move ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("move", [
    '<meta http-equiv="refresh" content="0;url=/real">',
    "<script>setTimeout(() => { location.href = '/real'; }, 250)</script>",
])
def test_a_splash_page_gives_the_pictures_of_the_page_it_leads_to(move):
    with Site({"/": move + "<img src=/i900.png><a href=/splash-link>x</a>", "/real": growing(3)}) as site:
        page = load(site, steps=3)
    assert page.url == site.root + "/real" and names(site, page) == pictures(6) and page.links == []


def test_a_page_that_moves_on_between_two_looks_is_read_from_the_start():
    """Then no script is cut off and there is no error: only the document is another one."""
    now = {"at": "splash"}

    class Page:
        url = "https://s.com/"

        async def goto(self, url, **kw):
            pass

        async def wait_for_load_state(self, state):
            pass

        async def evaluate(self, js, *args):
            here = {"born": now["at"], "href": f"https://s.com/{now['at']}"}
            if js == "location.href":
                return here["href"]
            if js == crawler_mod.WHERE_JS:
                return here
            if js == crawler_mod.SNAPSHOT_JS:
                now["at"] = "real"  # right after the first look
                return {**here, "raw": look(_img(f"/{here['born']}.png"))}
            return "none"

        async def evaluate_handle(self, js):
            return None

        async def close(self):
            pass

    class Context:
        async def new_page(self):
            return Page()

    page = asyncio.run(load_page(Context(), "https://s.com/", 5, 0, load_more=LoadMore()))
    assert page.url == "https://s.com/real" and [c.url for c in page.images] == ["https://s.com/real.png"]


@pytest.mark.parametrize("moment", ["before the button is looked for", "before it is pressed"])
def test_a_page_that_moves_on_just_before_the_first_press_is_read_from_the_start(moment, monkeypatch):
    pages, start = [], crawler_mod.PressGuard.start

    async def on_page(page):
        pages.append(page)

    async def move(*args):
        if pages:
            await pages.pop().goto(site.root + "/real")
        return False

    async def move_and_start(guard):
        await move()
        await start(guard)

    if moment == "before it is pressed":
        monkeypatch.setattr(crawler_mod.PressGuard, "start", move_and_start)
    with Site({"/": growing(3), "/real": growing(2, more="fetch('/real-pressed');")}) as site:
        page = load(site, on_page=on_page, more=LoadMore(move if moment == "before the button is looked for" else None))
    assert page.url == site.root + "/real" and names(site, page) == pictures(4) and page.clicks == 1
    assert site.asked("/pressed") == ["/pressed-more"] == site.asked("/pressed-more")


def test_the_page_a_splash_page_leads_to_must_belong_to_the_crawl():
    with Site({"/": "<script>setTimeout(() => { location.href = '/out'; }, 250)</script><img src=/i0.png>",
               "/out": growing(3)}) as site:
        page = load(site, steps=3, keep=lambda u: not u.endswith("/out"))
    assert page == PageResult(site.root + "/out", [], []) and site.asked("/pressed") == []


@pytest.mark.parametrize("leave", [
    "location.href = '/away'", "location.reload()",
    "document.body.appendChild(document.createElement('form')).submit()",
    "Object.assign(document.createElement('a'), {href: '/away'}).click()",
])
def test_a_press_cannot_leave_the_page(leave):
    with Site({"/": growing(3, more=leave), "/away": "<img src=/i900.png>"}) as site:
        page = load(site)
    assert page.url == site.root + "/" and names(site, page) == pictures(6) and page.clicks == 2
    assert site.asked("/away") == [] and site.hits.count("/") == 1


def test_a_page_that_empties_itself_after_a_press_gives_what_it_had():
    with Site({"/": growing(5, more="if (n > 5) location.href = 'about:blank'")}) as site:
        page = load(site)
    assert names(site, page)[:4] == pictures(4) and page.url == site.root + "/" and page.clicks == 2


def test_an_address_written_by_the_page_does_not_change_which_page_it_is():
    with Site({"/": growing(3, more="history.pushState(null, '', '?page=' + n)")}) as site:
        page = load(site)
    assert page.url == site.root + "/" and names(site, page) == pictures(6)


POPUPS = """window.open('/popup?window');
      Object.assign(document.createElement('a'), {href: '/popup?link', target: '_blank', rel: 'noopener'}).click();
      const f = document.createElement('form'); f.target = '_blank'; f.action = '/popup';
      document.body.append(f); f.submit();"""


def test_windows_a_press_opens_are_closed_at_once_and_ask_for_nothing():
    """load: none is left open when the page is done, not even one Playwright was never told of."""
    seen, left = [], []

    async def on_page(page):
        page.context.on("page", lambda p: seen.append(p))

    async def enough(images):
        if seen:
            left.append(len(await windows(SHARED["browser"], 0.5)))
        return False

    with Site({"/": growing(4, more=POPUPS), "/popup": "<img src=/i900.png>"}) as site:
        page = load(site, on_page=on_page, more=LoadMore(enough))
    assert names(site, page) == pictures(8) and len(seen) == 9 and all(p.is_closed() for p in seen)
    assert left == [1, 1, 1]  # after each press only the page itself
    assert site.asked("/popup") == [] and site.asked("/i900") == []


# ---- the "next page" link ------------------------------------------------------------------------------------------


def test_a_next_link_that_presses_already_loaded_is_told_apart():
    link = '<a href="/?page=%d" id=nx>Next</a>'
    with Site({"/": link % 2 + growing(3)}) as site:
        page = load(site)
        assert page.next == site.root + "/?page=2" and page.next_loaded
        assert not load(site, more=None).next_loaded
    with Site({"/": link % 2 + growing(3, more="nx.href = '/?page=' + (n / 2 + 1)")}) as site:
        page = load(site)  # the page moves its own link on: that one is new
        assert page.next == site.root + "/?page=4" and not page.next_loaded
    with Site({"/": link % 2 + "<img src=/i0.png>"}) as site:
        assert not load(site).next_loaded  # nothing was pressed


# ---- Respect robots.txt --------------------------------------------------------------------------------------------


def fetching(path, **kw):
    """A list whose button gets the next batch's address from `path`; then the button goes."""
    return f"""<img src=/i0.png><button id=b>Load more</button><script>
fetch('/private/before');
b.onclick = async () => {{
  b.remove();
  try {{ document.body.insertAdjacentHTML('beforeend', await (await fetch('{path}')).text()); }} catch (e) {{}}
}};</script>"""


async def not_private(url):
    return "/private/" not in url


@pytest.mark.parametrize("path, reached", [
    ("/open/more", True), ("/private/more", False), ("/hop", False), ("/fine-hop", True),
])
def test_robots_is_asked_about_what_a_press_fetches(path, reached, quick):
    batch = (200, {"Content-Type": "text/html"}, b"<img src=/i1.png>")
    routes = {"/": fetching(path), "/open/more": batch, "/private/more": batch, "/private/before": batch,
              "/hop": (302, {"Location": "/private/more"}, b""), "/fine-hop": (302, {"Location": "/open/more"}, b"")}
    refused = []
    with Site(routes) as site:
        page = load(site, more=LoadMore(allowed=not_private, refused=refused.append))
        assert names(site, page) == (["/i0.png", "/i1.png"] if reached else ["/i0.png"])
        assert site.asked("/private/more") == [] and refused == ([] if reached else [site.root + "/private/more"])
        assert site.asked("/private/before") == ["/private/before"]  # the page's own, before any press: as ever
        site.hits.clear()
        page = load(site)  # robots.txt off
        assert names(site, page) == ["/i0.png", "/i1.png"]


BEACON = "navigator.sendBeacon('/private/beacon', 'x');"
WORKER = "try { new SharedWorker('/shared.js').port.postMessage(1); } catch (e) {}"


@pytest.mark.parametrize("sends, private", [(BEACON, "/private/beacon"), (WORKER, "/private/shared")])
def test_robots_is_asked_about_a_beacon_and_a_shared_worker_asks_for_nothing(sends, private):
    worker = (200, {"Content-Type": "text/javascript"},
              b"onconnect = e => { e.ports[0].onmessage = () => fetch('/private/shared'); };")

    def until_heard(most):
        """Holds the page after the first press until the request arrives, or for `most` seconds."""
        async def enough(images):
            end = time.monotonic() + most
            while site.asked("/pressed") and not site.asked("/private/") and time.monotonic() < end:
                await asyncio.sleep(0.05)
            return bool(site.asked("/pressed"))
        return enough

    with Site({"/": growing(3, more=sends), "/shared.js": worker}) as site:
        assert load(site, more=LoadMore(until_heard(1), allowed=not_private)).clicks == 1
        assert site.asked("/private/") == []
        site.hits.clear()
        load(site, more=LoadMore(until_heard(20)))  # robots.txt off
        assert site.asked("/private/") == [private]


def test_a_check_that_fails_lets_nothing_out(quick):
    async def broken(url):
        if "/open/" in url:
            raise RuntimeError("no answer")
        return True

    with Site({"/": fetching("/open/more"), "/open/more": "<img src=/i1.png>"}) as site:
        assert names(site, load(site, more=LoadMore(allowed=broken))) == ["/i0.png"]
    assert site.asked("/open/") == []


def test_nothing_is_pressed_on_a_page_robots_rules_out():
    # reached by a redirect: the crawl leaves it out afterwards
    with Site({"/": (302, {"Location": "/private/list"}, b""), "/private/list": growing(3)}) as site:
        page = load(site, more=LoadMore(allowed=not_private))
    assert page.clicks == 0 and page.url.endswith("/private/list") and site.asked("/pressed") == []


# ---- a whole search ------------------------------------------------------------------------------------------------


def search(tmp_path, site, path="/", during=None, status="done", steps=0, signin=False, **kw) -> Run:
    """A search of `site`, run to its end. Always: its browser context holds no page and no request handler when the
    crawl is over, and every picture found is finished with."""
    opts = RunOptions(**{"url": site.root + path, "tags": [dict(TAG, threshold=0.7)], "page_delay_s": 0.0,
                         "load_more": True, "max_depth": 0, **kw})
    s = _settings(tmp_path) if signin else settings(tmp_path, max_scroll_steps=steps)

    async def go():
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            try:
                run = Run("m1", opts, s, PicFake(), browser)
                run.kept, real, run.context_options = [], run._crawl, {}
                new_context = browser.new_context

                async def spy_context(**options):
                    run.context_options = options
                    return await new_context(**options)

                async def crawl(fetch_q):
                    before = held(run._context)[1]  # signed in, the guard's own
                    try:
                        await real(fetch_q)
                    finally:
                        run.kept.append((held(run._context)[0], held(run._context)[1] - before))

                browser.new_context, run._crawl = spy_context, crawl
                run.start()
                if during is not None:
                    await asyncio.wait_for(during(run), 40)
                await asyncio.wait_for(run.wait(), 60)
                return run
            finally:
                await browser.close()

    run = asyncio.run(go())
    assert run.status == status, (run.message, list(run.errors))
    assert run.kept == [(0, 0)]
    if status == "done":
        assert run.stats["images_done"] == run.stats["images_found"]
    return run


async def until(pred):
    while not pred():
        await asyncio.sleep(0.02)


def test_a_search_presses_counts_and_remembers_it(tmp_path):
    with Site({"/": growing(4)}) as site:
        run = search(tmp_path, site)
        assert run.stats["load_more_clicks"] == 3 and run.stats["images_found"] == run.stats["matches"] == 8
        assert run.context_options["service_workers"] == "block" and not run.errors
        doc = json.loads((run.storage.folder / "matches.json").read_text(encoding="utf-8"))
        assert doc["options"]["load_more"] is True and doc["stats"]["load_more_clicks"] == 3
        site.hits.clear()
        off = search(tmp_path / "off", site, load_more=False)
    assert off.stats["images_found"] == 2 and off.stats["load_more_clicks"] == 0 and site.asked("/pressed") == []
    assert off.context_options["service_workers"] == "allow"


def test_max_images_stops_the_presses(tmp_path):
    with Site({"/": growing(30)}) as site:
        run = search(tmp_path, site, max_images=5)
    assert run.stats["images_found"] == 5 and run.stats["load_more_clicks"] == 2  # 2, 4, 6 pictures


def test_only_new_images_goes_past_the_old_ones(tmp_path):
    first = "".join(f"<img src=/i{i}.png>" for i in range(4))
    pages = {"/": first}
    with Site(pages) as site:
        old = search(tmp_path, site)
        assert old.stats["images_found"] == 4
        pages["/"] = growing(6)  # its first two batches are those
        run = search(tmp_path, site, skip_seen_from=old.storage.folder.name, max_images=4)
    assert run.stats["seen_before"] == 4 and run.stats["images_found"] == 4 and run.stats["load_more_clicks"] == 3
    assert sorted(m["url"] for m in run.matches) == [site.root + p for p in pictures(8, 4)]


def test_pictures_of_an_earlier_page_and_small_ones_do_not_stop_the_presses(tmp_path):
    start = "<a href=/two>two</a>" + "".join(f"<img src=/i{i}.png>" for i in range(4))
    small = "".join(f"<img src=/s{i}.png>" for i in range(6))
    with Site({"/": start, "/two": small + growing(6)}) as site:
        run = search(tmp_path, site, max_depth=1, max_images=6)
    assert run.stats["images_found"] == 6 and run.stats["load_more_clicks"] == 2  # i0-3 are known, i4 and i5 come last


def test_a_test_on_a_few_pictures_does_not_load_the_whole_list(tmp_path):
    assert runs_mod.SAMPLE_PAGE_PICTURES == 60
    with Site({"/": growing(100, each=20)}) as site:
        run = search(tmp_path, site, sample=True, max_images=1000)
    assert len(site.asked("/pressed")) == 2 and len(run.samples) == 20  # 20, 40, 60 pictures


def test_robots_txt_is_respected_and_the_refusal_told_once(tmp_path, quick, monkeypatch):
    robots = (200, {"Content-Type": "text/plain"}, b"User-agent: *\nDisallow: /private/\n")
    twice = """<img src=/i0.png><p><button onclick="fetch('/private/a')">Show more</button></p>
<p><button onclick="fetch('/private/b')">Show more</button></p>""" + growing(3)
    with Site({"/": twice, "/robots.txt": robots}) as site:
        run = search(tmp_path, site, respect_robots=True)
        assert site.asked("/private/") == [] and len(site.asked("/pressed-more")) == 2
        assert [e for e in run.errors if "Load more" in e] == [
            "robots.txt rules out some of what a page asks for once Load more is pressed; not loaded "
            f"(first: {site.root}/private/b)"]
        monkeypatch.setattr(crawler_mod, "LOAD_MORE_WAIT_S", 0.3)
        run = search(tmp_path / "off", site)
        assert sorted(site.asked("/private/")) == ["/private/a", "/private/b"] and not run.errors


def test_pictures_robots_rules_out_do_not_count_as_enough(tmp_path):
    robots = (200, {"Content-Type": "text/plain"}, b"User-agent: *\nDisallow: /private/\n")
    closed = "".join(f"<img src=/private/i{i}.png>" for i in range(50, 60))
    with Site({"/": closed + growing(4), "/robots.txt": robots}) as site:
        run = search(tmp_path, site, respect_robots=True, max_images=6)
    assert run.stats["images_found"] == 6 and run.stats["images_blocked"] == 10


def test_a_service_worker_cannot_answer_for_the_page(tmp_path):
    worker = (200, {"Content-Type": "text/javascript"}, b"""
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(clients.claim()));
self.addEventListener('fetch', e => {
  if (e.request.url.endsWith('/more')) e.respondWith(fetch('/private/more')); });""")
    page = """<img src=/i0.png><button id=b>Load more</button><script>
navigator.serviceWorker.register('/sw.js').catch(() => {});
b.onclick = () => { b.remove(); fetch('/more').then(r => r.text())
  .then(t => document.body.insertAdjacentHTML('beforeend', t)); };</script>"""
    robots = (200, {"Content-Type": "text/plain"}, b"User-agent: *\nDisallow: /private/\n")
    batch = (200, {"Content-Type": "text/html"}, b"<img src=/i1.png>")
    with Site({"/": page, "/sw.js": worker, "/robots.txt": robots, "/more": batch, "/private/more": batch}) as site:
        run = search(tmp_path, site, respect_robots=True)
    assert run.stats["images_found"] == 2 and site.asked("/more") == ["/more"] and site.asked("/private/") == []


@pytest.mark.parametrize("moment", ["waiting", "between"])
def test_cancel_while_a_page_is_loading_more(tmp_path, moment):
    body = growing(10**6, each=1) if moment == "between" else (
        "<img src=/i0.png><button onclick=\"fetch('/pressed'); fetch('/slow')\">Load more</button>")

    async def during(run):
        await until(lambda: site.asked("/pressed"))
        await asyncio.sleep(0.3)
        began = time.monotonic()
        run.cancel()
        await run.wait()
        assert time.monotonic() - began < 15

    with Site({"/": body}, hold={"/slow"}) as site:
        run = search(tmp_path, site, during=during, status="cancelled")
    assert run.message == "Cancelled." and (run.storage.folder / "matches.json").is_file()


def test_pause_while_a_page_is_loading_more_holds_after_that_page(tmp_path):
    async def during(run):
        await until(lambda: site.asked("/pressed"))
        run.pause()
        await until(lambda: run.stats["images_found"] == 8)
        await asyncio.sleep(0.5)
        assert run.status == "paused" and run.stats["classified"] == 0 and site.asked("/two") == []
        run.resume()

    with Site({"/": growing(4) + "<a href=/two>two</a>", "/two": "<img src=/i50.png>"}) as site:
        run = search(tmp_path, site, during=during, max_depth=1)
    assert run.stats["matches"] == 9 and run.stats["pages_crawled"] == 2


def test_a_page_that_fails_leaves_nothing_behind(tmp_path):
    with Site({"/": growing(2) + "<a href=/gone>x</a><a href=/i5.png?page>y</a>",
               "/gone": (500, {}, b"")}) as site:
        run = search(tmp_path, site, max_depth=1)
    assert run.stats["pages_failed"] >= 1 and run.stats["matches"] >= 4


def test_a_link_that_leads_back_to_a_page_already_read_is_not_loaded_again(tmp_path):
    with Site({"/": growing(3) + "<a href=/back>x</a>", "/back": (302, {"Location": "/"}, b"")}) as site:
        run = search(tmp_path, site, max_depth=1)
    assert len(site.asked("/pressed")) == 2 and run.stats["pages_crawled"] == 1 and run.stats["load_more_clicks"] == 2


# ---- with Follow Next page links -----------------------------------------------------------------------------------


def test_load_more_links_with_an_address_are_next_pages(tmp_path):
    pages = {f"/p{i}": f"<img src=/i{i}.png>" + (f'<a class=load-more href="/p{i + 1}">Load more</a>' if i < 4 else "")
             for i in range(1, 5)}
    with Site(pages) as site:
        run = search(tmp_path, site, "/p1", follow_next=True)
    assert run.stats["images_found"] == 4 and run.stats["next_pages"] == 3 and run.stats["load_more_clicks"] == 0


@pytest.mark.parametrize("link", ['<a href="/two">Next</a>', '<link rel=next href="/two">'])
def test_a_page_two_already_loaded_waits_among_the_ordinary_links(tmp_path, at_once, link):
    first = growing(3) + '<a href="/photo">a photo</a>' + link
    with Site({"/": first, "/two": "<img src=/i2.png>", "/photo": "<img src=/i70.png>"}) as site:
        run = search(tmp_path, site, follow_next=True, max_depth=1, max_pages=2)
        assert run.stats["next_pages"] == 0 and site.asked("/photo") and not site.asked("/two")
        run = search(tmp_path / "more", site, follow_next=True, max_depth=1)
        assert run.stats["pages_crawled"] == 3 and site.asked("/two")  # still read, as any link
        site.hits.clear()
        run = search(tmp_path / "off", site, follow_next=True, max_depth=1, max_pages=2, load_more=False)
        assert run.stats["next_pages"] == 1 and site.asked("/two") and not site.asked("/photo")


def test_at_the_depth_limit_a_page_two_already_loaded_stays_the_next_page(tmp_path, at_once):
    """No link is followed there, so among the ordinary links it would never be read."""
    with Site({"/": growing(3) + '<a href="/two">Next</a>', "/two": "<img src=/i70.png>"}) as site:
        run = search(tmp_path, site, follow_next=True, max_depth=0)
    assert run.stats["load_more_clicks"] == 2 and run.stats["next_pages"] == 1 and run.stats["pages_crawled"] == 2


# ---- never with a saved sign-in ------------------------------------------------------------------------------------


@pytest.fixture
def spied(monkeypatch):
    """What each load_page was given for load_more."""
    given, real = [], runs_mod.load_page

    async def load_page(*a, **kw):
        given.append(kw.get("load_more"))
        return await real(*a, **kw)

    monkeypatch.setattr(runs_mod, "load_page", load_page)
    return given


@pytest.mark.parametrize("saved", [True, False])
def test_nothing_is_pressed_with_a_sign_in(tmp_path, spied, saved):
    with Site({"/": growing(3)}) as site:
        if saved:
            _save_signin(tmp_path / "sessions", site.root + "/")
        assert RunOptions(url=site.root, tags=[dict(TAG)], use_signin=True, load_more=True).load_more is False

        async def during(run):
            run.opts.load_more = True  # as if every check before it had been forgotten

        run = search(tmp_path, site, use_signin=True, signin=True, during=during)
    assert spied == [None] and site.asked("/pressed") == [] and run.stats["load_more_clicks"] == 0
    assert run.stats["images_found"] == 2 and run._signed_in is saved


def test_nothing_is_pressed_once_a_session_is_loaded(tmp_path, spied):
    """Not even when neither option says so."""
    with Site({"/": growing(3)}) as site:
        run = Run("x", RunOptions(url=site.root, tags=[dict(TAG)], load_more=True), settings(tmp_path), PicFake(), None)
        run._signed_in = True

        async def go():
            async with async_playwright() as pw:
                browser = await pw.chromium.launch()
                run._context = await browser.new_context()
                await run._install_guard()
                await run._crawl(asyncio.Queue())
                await browser.close()

        asyncio.run(go())
    assert spied == [None] and site.asked("/pressed") == []


def test_the_api_the_queue_and_run_again_store_it_as_off_with_a_sign_in(tmp_path):
    s = _settings(tmp_path)
    app = create_app(s, service=PicFake(), browser=object(), allowed_hosts=["*"])
    body = {"url": "http://localhost:1/", "tags": [TAG], "load_more": True}
    with TestClient(app, base_url=LOCAL, client=HERE) as c:
        c.post("/api/queue/pause")
        assert c.post("/api/queue", json={**body, "use_signin": True}).status_code == 200
        assert c.post("/api/queue", json=body).status_code == 200
        started = [c.post(where, json={**body, "use_signin": True}).json()["run_id"]
                   for where in ("/api/runs", "/api/test")]
        assert [c.get(f"/api/runs/{i}").json()["options"]["load_more"] for i in started] == [False, False]
    items = json.loads(s.queue_path.read_text(encoding="utf-8"))["items"]
    assert [(i["request"]["use_signin"], i["request"]["load_more"]) for i in items] == [(True, False), (False, True)]
    meta = {"source": "web", "start_url": "https://e.com/", "options": {"url": "https://e.com/", "load_more": True,
                                                                          "use_signin": True},
            "tags": [{"id": "red_shape", "rubric": "red", "threshold": 0.7}]}
    assert run_in_from_meta(meta).load_more is False
    meta["options"]["use_signin"] = False
    assert run_in_from_meta(meta).load_more is True
    del meta["options"]["load_more"]  # a search from before 1.22.0
    assert run_in_from_meta(meta).load_more is False


# ---- settings ------------------------------------------------------------------------------------------------------


def test_off_unless_asked_for_and_never_for_a_folder(tmp_path):
    assert RunOptions(url="https://e.com/").load_more is False
    web = RunIn(url="https://e.com/", tag=TAG)
    assert web.load_more is False and run_options(web, None).load_more is False
    assert run_options(RunIn(url="https://e.com/", tag=TAG, load_more=True), None).load_more is True
    folder = RunIn(folder=str(tmp_path), tag=TAG, load_more=True)
    assert folder.load_more is False and run_options(folder, str(tmp_path)).load_more is False
    assert RunOptions(url="", folder=str(tmp_path), load_more=True).load_more is False
    assert RunOptions(url="", recheck_from="x", load_more=True).load_more is False
    # workflow searches (jobs.py) build their own RunOptions and do not set it
    assert "load_more" not in (Path(crawler_app.__file__).parent / "jobs.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("value", ["true", 1, None, [], "yes"])
def test_only_true_and_false_are_taken(tmp_path, value):
    with pytest.raises(ValidationError):
        RunIn(url="https://e.com/", tag=TAG, load_more=value)
    with make_client(tmp_path, PicFake()) as c:
        for where in ("/api/runs", "/api/test", "/api/queue"):
            assert c.post(where, json={"url": "https://e.com/", "tag": TAG, "load_more": value}).status_code == 422


def test_run_again_and_the_queue_press_too(tmp_path, at_once):
    with Site({"/": growing(3)}) as site, TestClient(
        create_app(settings(tmp_path, max_scroll_steps=1), service=PicFake()), base_url=LOCAL
    ) as c:
        body = {"url": site.root + "/", "tag": TAG, "page_delay_s": 0, "load_more": True, "max_depth": 0}
        first = wait_final(c, c.post("/api/runs", json=body).json()["run_id"], 60)
        assert first["stats"]["load_more_clicks"] == 2 and first["options"]["load_more"] is True, first["message"]
        name = Path(first["folder"]).name
        again = c.post(f"/api/history/{name}/rerun-new")
        assert again.status_code == 200, again.text
        again = wait_final(c, again.json()["run_id"], 60)
        assert again["options"]["load_more"] is True and again["stats"]["load_more_clicks"] == 2
        assert again["stats"]["seen_before"] == 6
        assert c.post("/api/queue", json=body).status_code == 200
        wait_until(lambda: len(c.get("/api/history").json()) == 3, 60)
        wait_until(lambda: all(h["status"] == "done" for h in c.get("/api/history").json()), 60)
        assert len(site.asked("/pressed")) == 6
