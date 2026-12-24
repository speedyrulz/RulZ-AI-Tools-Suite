"""1.18.0 feature 1: full-size pictures the crawler used to miss: plain links to picture files, background tiles that
are links, and the addresses galleries keep in data-full, data-zoom-image and the like."""

from __future__ import annotations

import asyncio
import json

from conftest import _dominant
from playwright.async_api import async_playwright
from test_robustness import _crawl_run, _html, _jpeg, _serve

from crawler_app.crawler import ImageCandidate, extract_candidates, load_page
from crawler_app.runs import RunOptions, _linked_alone, _without_risky

PAGE = "https://e.com/g/page.html"


def _img(src, link=None, full=(), **kw):
    return {"src": src, "current": "https://e.com" + src if src.startswith("/") else src, "srcset": None, "dsrc": [],
            "dsrcset": None, "nw": 100, "nh": 100, "pic": [], "link": link, "full": list(full), **kw}


def _raw(imgs=(), links=(), tiles=(), bgs=()):
    return {"base": PAGE, "imgs": list(imgs), "links": list(links), "tiles": list(tiles), "bgs": list(bgs), "og": []}


def _cands(raw, **kw):
    return extract_candidates(raw, PAGE, **kw)[0]


def _urls(raw):
    return [c.urls for c in _cands(raw)]


# ---- plain links ---------------------------------------------------------------------------------------------------


def test_a_plain_link_to_a_picture_file_is_a_candidate_with_its_query_kept():
    (c,) = _cands(_raw(links=["https://e.com/a.jpg?token=1&utm_source=x"]))
    assert c.url == "https://e.com/a.jpg?token=1&utm_source=x" and c.link_alone and c.guesses == 0


def test_links_that_are_not_pictures_to_fetch_are_left_out():
    links = ["/a.svg", "/b.tif", "/c.TIFF", "/d.pdf", "/e.html", "/wiki/File:Cat.jpg", "/wiki/Image%3ACat.jpg",
             "/wiki/file%3aCat.jpg", "mailto:a@e.com"]
    assert _cands(_raw(links=[("https://e.com" + x) if x.startswith("/") else x for x in links])) == []


def test_nothing_changes_without_originals():
    raw = _raw([_img("/t.jpg", "https://e.com/big.jpg", ["/full.jpg"])], ["https://e.com/plain.jpg"],
               [{"bg": 'url("https://e.com/bg.jpg")', "link": "https://e.com/tile.jpg", "full": ["/z.jpg"]}],
               ['url("https://e.com/other.jpg")', 'url("https://e.com/bg.jpg")'])
    old = {k: v for k, v in raw.items() if k != "tiles"}
    old["links"], old["imgs"] = [], [{k: v for k, v in raw["imgs"][0].items() if k != "full"}]
    assert _cands(raw, prefer_originals=False) == _cands(old, prefer_originals=False)
    assert [c.url for c in _cands(raw, prefer_originals=False)] == [
        "https://e.com/t.jpg", "https://e.com/other.jpg", "https://e.com/bg.jpg"]


def test_a_link_a_thumbnail_already_has_or_guesses_is_one_candidate():
    raw = _raw([_img("/t.jpg", "https://e.com/big.jpg"), _img("/p-300x200.jpg")],
               ["https://e.com/big.jpg", "https://e.com/p.jpg", "https://e.com/t.jpg", "https://e.com/p-1024x768.jpg"])
    assert _urls(raw) == [("https://e.com/big.jpg", "https://e.com/t.jpg"),
                          ("https://e.com/p.jpg", "https://e.com/p-300x200.jpg")]


def test_a_resized_link_tries_the_original_first_and_only_the_largest_size_is_taken():
    raw = _raw(links=["https://e.com/w-800x600.jpg", "https://e.com/w-1920x1080.jpg", "https://e.com/w-300x200.jpg",
                      "https://e.com/s_800x600.jpg", "https://e.com/s_1600x1200.jpg", "https://e.com/s_640x480.jpg"])
    first, second = _cands(raw)
    assert first.urls == ("https://e.com/w.jpg", "https://e.com/w-1920x1080.jpg") and first.guesses == 1
    assert second.urls == ("https://e.com/s_1600x1200.jpg",) and second.link_alone
    # the file without a size is the largest of its name
    assert [c.urls for c in _cands(_raw(links=["https://e.com/a-800x600.jpg", "https://e.com/a.jpg"]))] == [
        ("https://e.com/a.jpg",)]


def test_plain_links_come_after_the_pages_own_pictures():
    raw = _raw([_img("/t.jpg")], ["https://e.com/plain.jpg"], bgs=['url("https://e.com/bg.jpg")'])
    assert [c.url for c in _cands(raw)] == ["https://e.com/t.jpg", "https://e.com/bg.jpg", "https://e.com/plain.jpg"]


def test_the_links_to_follow_are_the_same_as_before():
    assert extract_candidates(_raw(links=["https://e.com/a.jpg", "https://e.com/p"]), PAGE)[1] == [
        "https://e.com/a.jpg", "https://e.com/p"]


# ---- background tiles ----------------------------------------------------------------------------------------------


def _tile(bg, link=None, full=()):
    return {"bg": f'url("https://e.com{bg}")', "link": link, "full": list(full)}


def test_a_tile_that_is_a_link_gets_the_linked_file_with_the_background_as_fallback():
    raw = _raw(tiles=[_tile("/small.jpg", "https://e.com/big.jpg")], bgs=['url("https://e.com/small.jpg")'])
    (c,) = _cands(raw)
    assert c.urls == ("https://e.com/big.jpg", "https://e.com/small.jpg") and c.guesses == 1
    assert c.linked == "https://e.com/big.jpg"


def test_tiles_sharing_one_icon_give_every_linked_file():
    raw = _raw(tiles=[_tile("/icon.png", f"https://e.com/{n}.jpg") for n in (1, 2)],
               bgs=['url("https://e.com/icon.png")'])
    assert _urls(raw) == [("https://e.com/1.jpg", "https://e.com/icon.png"), ("https://e.com/2.jpg",)]


def test_a_tile_that_leads_to_no_picture_keeps_its_place_among_the_backgrounds():
    raw = _raw(tiles=[_tile("/b.jpg", "https://e.com/page.html"),
                      {"bg": 'url("https://e.com/x.jpg"), url("https://e.com/y.jpg")', "link": "https://e.com/z.jpg",
                       "full": []}],
               bgs=['url("https://e.com/a.jpg")', 'url("https://e.com/b.jpg")'])
    assert _urls(raw) == [("https://e.com/a.jpg",), ("https://e.com/b.jpg",)]


# ---- full-size attributes ------------------------------------------------------------------------------------------


def test_full_size_attributes_are_tried_in_order_after_the_link():
    raw = _raw([_img("/t.jpg", "https://e.com/linked.jpg", ["/one.jpg", "/two.jpg", "/one.jpg", "/linked.jpg"])])
    assert _urls(raw) == [("https://e.com/linked.jpg", "https://e.com/one.jpg", "https://e.com/two.jpg",
                           "https://e.com/t.jpg")]


def test_flags_and_values_that_are_not_picture_files_are_ignored():
    raw = _raw([_img("/t.jpg", full=["true", "2.5", "gallery", "/x.svg", "/page.html", "data:image/png;base64,AA"])])
    assert _urls(raw) == [("https://e.com/t.jpg",)]


def test_linked_is_the_pages_link_else_the_first_zoom_address():
    (with_link,) = _cands(_raw([_img("/t.jpg", "https://e.com/l.jpg", ["/z.jpg"])]))
    (zoom_only,) = _cands(_raw([_img("/t.jpg", "https://e.com/page.html", ["/z.jpg", "/z2.jpg"])]))
    assert with_link.linked == "https://e.com/l.jpg" and zoom_only.linked == "https://e.com/z.jpg"


def test_a_shared_lazy_spacer_with_different_data_full_gives_every_full_file():
    raw = _raw([_img("/spacer.gif", full=[f"/{n}.jpg"]) for n in (1, 2, 3)])
    assert [c.url for c in _cands(raw)] == [f"https://e.com/{n}.jpg" for n in (1, 2, 3)]


def test_a_full_file_is_new_to_a_run_again_that_saw_only_the_thumbnail():
    (c,) = _cands(_raw([_img("/t.jpg", full=["/full.jpg"])]))
    alone = _linked_alone(c, {"https://e.com/t.jpg"})
    assert alone is not None and alone.urls == ("https://e.com/full.jpg",)
    assert _linked_alone(c, {"https://e.com/t.jpg", "https://e.com/full.jpg"}) is None


def test_a_signed_in_search_drops_a_plain_link_that_could_change_the_account():
    (c,) = _cands(_raw(links=["https://e.com/delete/5.jpg"]))
    assert _without_risky(c) is None


# ---- a real browser ------------------------------------------------------------------------------------------------


def _load(url):
    async def go():
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            try:
                return await load_page(await browser.new_context(), url, 20, 2)
            finally:
                await browser.close()

    return asyncio.run(go())


def test_the_browser_finds_all_three_shapes():
    routes = {
        "/index.html": _html(
            '<a href="/plain.jpg">download</a>'
            '<a href="/big.jpg"><div style="width:50px;height:50px;background-image:url(/tile.jpg)"></div></a>'
            '<div data-zoom-image="/zoomed.jpg" style="width:50px;height:50px;background-image:url(/div.jpg)"></div>'
            '<a href="/x.html" data-hires="/from-a.jpg"><img src="/t.jpg" data-full="/from-img.jpg"></a>'
        ),
    }
    server, port = _serve(routes)
    try:
        page = _load(f"http://127.0.0.1:{port}/index.html")
    finally:
        server.shutdown()
    base = f"http://127.0.0.1:{port}/"
    assert [[u.removeprefix(base) for u in c.urls] for c in page.images] == [
        ["from-img.jpg", "from-a.jpg", "t.jpg"],
        ["big.jpg", "tile.jpg"],
        ["zoomed.jpg", "div.jpg"],
        ["plain.jpg"],
    ]


# ---- real crawls ---------------------------------------------------------------------------------------------------


def _jpg(color):
    return 200, {"Content-Type": "image/jpeg"}, _jpeg(color)


def _run(tmp_path, fake_service, port, **kw):
    opts = RunOptions(url=f"http://127.0.0.1:{port}/index.html", tag_id="red_shape", rubric="red", threshold=0.8,
                      page_delay_s=0.0, **kw)
    return asyncio.run(_crawl_run(tmp_path, fake_service, opts))


def test_pages_sharing_one_lazy_spacer_each_give_their_full_picture(tmp_path, fake_service):
    img = '<img src="/spacer.jpg" data-full="/{}.jpg">'
    routes = {
        "/index.html": _html(img.format("one") + '<a href="/page2.html">2</a>'),
        "/page2.html": _html(img.format("two")),
        "/spacer.jpg": _jpg((0, 0, 255)), "/one.jpg": _jpg((255, 0, 0)), "/two.jpg": _jpg((225, 0, 0)),
    }
    seen: list = []
    server, port = _serve(routes, seen)
    try:
        run = _run(tmp_path, fake_service, port)
    finally:
        server.shutdown()
    assert run.status == "done" and run.stats["matches"] == 2
    assert {"/one.jpg", "/two.jpg"} <= {path for _, path in seen}


def test_run_again_new_pictures_only_fetches_a_full_file_behind_a_seen_thumbnail(tmp_path, fake_service):
    routes = {
        "/index.html": _html('<img src="/thumb.jpg">'),
        "/thumb.jpg": _jpg((0, 0, 255)), "/full.jpg": _jpg((255, 0, 0)),
    }
    server, port = _serve(routes)
    try:
        first = _run(tmp_path, fake_service, port)
        routes["/index.html"] = _html('<img src="/thumb.jpg" data-full="/full.jpg">')
        second = _run(tmp_path, fake_service, port, skip_seen_from=first.storage.folder.name)
    finally:
        server.shutdown()
    assert second.status == "done", second.message
    assert second.stats["images_fetched"] == 1 and second.stats["matches"] == 1
    saved = json.loads((second.storage.folder / "matches.json").read_text(encoding="utf-8"))["matches"][0]
    assert saved["url"].endswith("/full.jpg")
    assert _dominant((second.storage.folder / saved["file"]).read_bytes())[0][0] > 150


# ---- never worse than before -----------------------------------------------------------------------------------------


def test_two_pictures_that_share_a_full_size_attribute_are_both_kept():
    raw = _raw([_img("/a.jpg", "https://e.com/product", ["/big.jpg"]),
                _img("/a-hover.jpg", "https://e.com/product", ["/big.jpg"])])
    assert _urls(raw) == [("https://e.com/big.jpg", "https://e.com/a.jpg"), ("https://e.com/a-hover.jpg",)]


def test_numbers_too_small_for_a_picture_size_are_part_of_the_name():
    links = [f"https://e.com/{n}.jpg" for n in ("episode-10x12", "episode-10x13", "bolt-10x20", "bolt-12x30")]
    assert _urls(_raw(links=links)) == [(x,) for x in links]
