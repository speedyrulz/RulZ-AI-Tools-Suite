"""Audit of 2026-12 (second round), the crawl itself: reading pages, choosing picture addresses, downloads."""

from __future__ import annotations

import asyncio
import base64
import io
import time

import pytest
from PIL import Image
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright
from test_fetching import _Context, _jpeg_bytes, _Resp
from test_robustness import _html, _jpeg, _serve

from crawler_app import fetcher
from crawler_app.crawler import ImageCandidate, PageError, extract_candidates, load_page
from crawler_app.urls import best_from_srcsets, original_candidates

JPG = {"Content-Type": "image/jpeg"}
GIF = "data:image/gif;base64,R0lGODlhAQABAAAAACw="


def _load(routes, path="/", steps=3, wrap=None, **kw):
    """load_page of `path` on a site serving `routes`; addresses in the result are cut down to their path."""
    server, port = _serve(routes)
    root = f"http://127.0.0.1:{port}"

    async def go():
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            try:
                context = await browser.new_context()
                return await load_page(wrap(context) if wrap else context, root + path, 15, steps, **kw)
            finally:
                await browser.close()

    try:
        page = asyncio.run(go())
    finally:
        server.shutdown()
    cut = lambda u: u.replace(root, "")  # noqa: E731
    return cut(page.url), [cut(c.url) for c in page.images], [cut(u) for u in page.links], page


def _cands(*imgs, **kw):
    raw = {"base": "https://s.com/", "imgs": list(imgs)}
    return extract_candidates(raw, "https://s.com/", **kw)[0]


def _urls(*imgs, **kw):
    return [c.url.replace("https://s.com", "") for c in _cands(*imgs, **kw)]


# ---- reading a page (real Chromium) -------------------------------------------------------------------


def test_f1_svg_links_are_read_like_other_links():
    body = (
        '<svg width="50" height="50"><a href="/p2"><rect width="9" height="9"/></a>'
        '<a href="/full.jpg"><foreignObject width="50" height="50"><img src="/a.jpg"></foreignObject></a></svg>'
    )
    _, images, links, page = _load({"/": _html(body), "/a.jpg": (200, JPG, _jpeg("red"))})
    assert "/p2" in links
    assert images == ["/full.jpg"] and page.images[0].linked.endswith("/full.jpg")


@pytest.mark.parametrize("move", [
    '<meta http-equiv="refresh" content="0;url=/en/">',
    "<script>setTimeout(() => { location.href = '/en/'; }, 300)</script>",
])
def test_f2_a_page_that_moves_on_by_itself_is_followed(move):
    routes = {"/": _html(move + '<a href="/old">x</a>'), "/en/": _html('<img src="/a.jpg">'),
              "/a.jpg": (200, JPG, _jpeg("red"))}
    url, images, links, _ = _load(routes)
    assert (url, images, links) == ("/en/", ["/a.jpg"], [])


def test_f2_the_page_moved_to_must_belong_to_the_crawl():
    routes = {"/": _html("<script>setTimeout(() => { location.href = '/out/'; }, 300)</script>"),
              "/out/": _html('<img src="/a.jpg">')}
    url, images, _, _ = _load(routes, keep=lambda u: "/out/" not in u)
    assert (url, images) == ("/out/", [])


def test_f2_a_page_that_reloads_forever_still_fails():
    routes = {"/": _html("<script>setTimeout(() => location.reload(), 200)</script>")}
    with pytest.raises(PageError, match="page script failed"):
        _load(routes)


def test_f5_the_large_desktop_picture_is_taken_from_a_picture_element():
    small, large = _jpeg("blue"), _jpeg("red")
    body = (
        '<picture><source media="(max-width:600px)" srcset="/small.jpg"><source media="(min-width:601px)" '
        'srcset="/large.jpg"><img src="/large.jpg"></picture>'
        # a source for wider screens than the crawler's is the larger one, and still wins
        '<picture><source media="(min-width: 5000px)" srcset="/xl.jpg"><source media="(max-width:600px)" '
        'srcset="/s2.jpg"><img src="/l2.jpg"></picture>'
        # a lazy <source> next to a loaded placeholder keeps winning
        '<picture><source data-srcset="/real.jpg"><img src="/loading.jpg"></picture>'
    )
    routes = {"/": _html(body), "/small.jpg": (200, JPG, small)}
    routes |= {p: (200, JPG, large) for p in ("/large.jpg", "/l2.jpg", "/loading.jpg")}
    assert _load(routes)[1] == ["/large.jpg", "/xl.jpg", "/real.jpg"]


def test_f6_smooth_scrolling_pages_are_scrolled_to_the_end():
    boxes = "".join(f'<div style="height:700px"><img data-n="{i}"></div>' for i in range(12))
    script = (
        "<style>html{scroll-behavior:smooth}</style><script>const o = new IntersectionObserver(es => es.forEach(e => {"
        "if (e.isIntersecting) e.target.src = '/i' + e.target.dataset.n + '.jpg'; }));"
        "document.querySelectorAll('img').forEach(i => o.observe(i));</script>"
    )
    _, images, _, _ = _load({"/": _html(boxes + script)}, steps=12)
    assert images == [f"/i{i}.jpg" for i in range(12)]


def test_f8_f11_lazy_attributes_as_the_browser_script_reports_them():
    body = f'<img data-original="1" data-lazy="/a.jpg" src="{GIF}"><img data-lazy-src="/b.jpg" srcset="{GIF}">'
    assert _load({"/": _html(body)})[1] == ["/a.jpg", "/b.jpg"]


def test_f12_content_type_of_a_page_in_capitals():
    status, _, body = _html('<img src="/a.jpg">')
    assert _load({"/": (status, {"Content-Type": "Text/HTML; charset=utf-8"}, body)})[1] == ["/a.jpg"]


@pytest.mark.parametrize("trap", ['<img name="images" src="/a.jpg">', '<form name="images"></form><img src="/a.jpg">'])
def test_f14_an_element_named_images_hides_nothing(trap):
    assert _load({"/": _html(trap)})[1] == ["/a.jpg"]


def test_f15_a_tab_closed_right_after_loading_fails_only_that_page():
    class Resp:
        status = 200

        async def all_headers(self):
            raise PlaywrightError("Response.all_headers: Target page, context or browser has been closed")

    class Page:
        url = "https://s.com/"

        async def goto(self, url, **kw):
            return Resp()

        async def close(self):
            pass

    class Context:
        async def new_page(self):
            return Page()

    with pytest.raises(PageError, match="load failed"):
        asyncio.run(load_page(Context(), "https://s.com/", 5, 1))


# ---- which address (no browser) ------------------------------------------------------------------------


def test_f3_parameters_that_name_the_picture_are_kept():
    for u in ("/images?q=tbn:ANd9GcQ1", "/thumb.php?h=9f1c1", "/render?size=L1x9", "/i?size=1234567", "/i?q=1984",
              "/i?crop=summer-party", "/i?thumbnail=cat.jpg", "/i?w=abc", "/i?h=123456"):
        assert original_candidates("https://s.com" + u) == [], u
    assert original_candidates("https://s.com/th?q=red+cat&w=42") == ["https://s.com/th?q=red+cat"]
    assert original_candidates("https://cdn.shopify.com/a.jpg?q=abc&width=40") == ["https://cdn.shopify.com/a.jpg?q=abc"]
    pics = [{"src": f"/thumb.php?h=9f{n}c1", "nw": 300, "nh": 200} for n in range(4)]
    assert len(_cands(*pics)) == 4


def test_f3_sizes_and_modes_are_still_removed():
    for q in ("w=1080px", "w=50%25", "dpr=1.5", "q=auto", "q=auto:good", "quality=high", "q=80", "fit=300,200", "w=",
              "crop=entropy", "crop=center", "crop=smart", "crop=faces,edges", "crop=0.5xw:1.00xh;0,0", "h=300",
              "resize=300%2C200", "size=300x200", "size=large", "fit=cover", "fit=bounds", "fit=inside", "size=300x",
              "size=x300", "resize=fill:300:200", "fit=scale-down", "scale=both", "size=XL", "imwidth=640",
              "resize=640:*", "resize=*:300", "dpr=2x", "size=w400", "size=400w", "quality=85p"):
        assert original_candidates(f"https://s.com/a.jpg?{q}&v=2") == ["https://s.com/a.jpg?v=2"], q


def test_f3_a_long_value_is_read_quickly():
    start = time.monotonic()
    original_candidates("https://s.com/a.jpg?size=" + "xxl" * 2000 + "?&crop=" + "1x" * 2000 + "?")
    assert time.monotonic() - start < 1


def test_f5_density_sets_are_compared_within_the_shown_one():
    shown = {"src": "/d.jpg", "current": "https://s.com/d.jpg", "nw": 1200, "nh": 900}
    mobile = "/m.jpg 1x, /m2.jpg 2x"
    assert _urls({**shown, "pic": [mobile, "/d.jpg 1x, /d2.jpg 2x"]}) == ["/d2.jpg"]
    assert _urls({**shown, "pic": [mobile]}) == ["/d.jpg"]
    assert _urls({**shown, "pic": [mobile], "srcset": "/d2.jpg 2x"}) == ["/d2.jpg"]
    assert _urls({**shown, "pic": ["/m.jpg 800w"]}) == ["/d.jpg"]
    assert _urls({**shown, "pic": ["/w.jpg 2000w"]}) == ["/w.jpg"]
    assert _urls({**shown, "pic": ["/m.jpg", "/d.jpg 800w, /e.jpg 900w"]}) == ["/e.jpg"]
    cand = _cands({**shown, "pic": [mobile]})[0]
    assert cand.fallbacks == ("https://s.com/m2.jpg",) and cand.guesses == 0  # what was picked stays the backup
    # not loaded, or lazy: the listed copies win as before
    assert _urls({**shown, "pic": ["/m.jpg"], "nw": 0, "nh": 0}) == ["/m.jpg"]
    assert _urls({**shown, "pic": ["/m.jpg"], "dsrc": "/lazy.jpg"}) == ["/m.jpg"]


@pytest.mark.parametrize("flag", ["true", "1", "lazy", "1200", " "])
def test_f8_a_lazy_attribute_that_is_only_a_flag_is_no_address(flag):
    pics = [{"src": f"/{n}.jpg", "nw": 300, "nh": 200, "dsrc": [flag]} for n in "abc"]
    assert _urls(*pics) == ["/a.jpg", "/b.jpg", "/c.jpg"]
    assert _urls({"src": "/s.gif", "nw": 1, "nh": 1, "dsrc": [flag, "photo123"]}) == ["/photo123"]


def test_f9_thumbnails_sharing_an_icon_keep_their_links():
    def icon(link):
        return {"src": "/icon.gif", "nw": 60, "nh": 60, "link": f"https://s.com{link}"}

    pics = [icon("/a.jpg"), icon("/b.jpg"), icon("/b.jpg"), icon("/a.jpg"), icon("/page.html"), icon("/x.svg")]
    assert _urls(*pics) == ["/a.jpg", "/b.jpg"]
    first, second = _cands(*pics)
    assert first.linked == "https://s.com/a.jpg" and first.guesses == 1
    assert second == ImageCandidate("https://s.com/b.jpg", "https://s.com/", linked="https://s.com/b.jpg")
    assert second.link_alone and not first.link_alone
    assert _urls(*pics, prefer_originals=False) == ["/icon.gif"]


def test_f9_a_thumbnail_below_the_icon_with_the_same_link_keeps_its_own_copy():
    # the links look like picture files but may be web pages (a wiki's File: pages): the thumbnail is what is left then
    pics = [p for n in "abc" for p in (
        {"src": "/icon.gif", "nw": 60, "nh": 60, "link": f"https://s.com/File:{n}.jpg"},
        {"src": f"/t/{n}.jpg", "nw": 300, "nh": 200, "link": f"https://s.com/File:{n}.jpg"})]
    urls = [u for c in _cands(*pics) for u in c.urls]
    assert {"https://s.com/t/b.jpg", "https://s.com/t/c.jpg"} <= set(urls)  # (the first icon itself stands for a)
    assert len(urls) == len(set(urls))


def test_linked_is_set_only_when_the_link_is_a_guess():
    a, b = _cands({"src": "/t-300x200.jpg", "link": "https://s.com/t.jpg"}, {"src": "/u.jpg", "link": "https://s.com/u.html"})
    assert a.linked == a.url == "https://s.com/t.jpg" and b.linked is None


def test_f11_a_placeholder_in_srcset_gives_way_to_a_real_address():
    assert best_from_srcsets([f"{GIF}", "/p2.jpg 640w"]) == "/p2.jpg"
    assert best_from_srcsets([f"{GIF} 1x"]) == GIF
    pic = {"src": "/a.jpg", "current": GIF, "nw": 1, "nh": 1, "srcset": GIF}
    assert _urls({**pic, "dsrc": "/lazy.jpg"}) == ["/lazy.jpg"]
    assert _urls({**pic, "dsrcset": "/p2.jpg 640w"}) == ["/p2.jpg"]
    assert _urls(pic) == [GIF]


# ---- downloads -----------------------------------------------------------------------------------------


def _png(w, h) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "gray").save(buf, "PNG")
    return buf.getvalue()


def _fetch(answer, cand, **kw):
    ctx = _Context(answer)
    return asyncio.run(fetcher.fetch_image(ctx, cand, 5, 10**7, **kw)), [u for u, _ in ctx.calls]


def _guess(n, own=True):
    return ImageCandidate(f"https://s.com/{n}.jpg", "https://s.com/", None, (f"https://s.com/{n}.jpg?w=640",) if own else (), 1)


def test_f4_a_placeholder_sent_for_several_guesses_gives_way_to_the_page_copy():
    jpeg, placeholder = _jpeg_bytes(), _png(600, 400)
    first: dict[str, str] = {}

    def repeated(sha, url):
        return first.setdefault(sha, url) != url

    def answer(url):
        return _Resp(200, jpeg if "w=640" in url else placeholder)

    a, _ = _fetch(answer, _guess("a"), repeated=repeated)
    assert a.is_original  # nothing to compare it with yet
    b, calls = _fetch(answer, _guess("b"), repeated=repeated)
    assert b.url == "https://s.com/b.jpg?w=640" and not b.is_original and len(calls) == 2
    # the page's copy fails: the picture that was put aside after all
    c, _ = _fetch(lambda u: _Resp(404) if "w=640" in u else answer(u), _guess("c"), repeated=repeated)
    assert c.url == "https://s.com/c.jpg" and c.is_original
    again, calls = _fetch(answer, _guess("a"), repeated=repeated)  # the same address again is no repeat
    assert again.is_original and len(calls) == 1


def _photo(size, quality=90) -> bytes:
    im = Image.linear_gradient("L").rotate(30).resize((900, 600))
    im.paste(Image.radial_gradient("L").resize((400, 400)), (420, 90))
    buf = io.BytesIO()
    im.convert("RGB").resize(size).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def test_f4_a_real_original_at_two_addresses_is_not_taken_for_a_placeholder():
    full, small = _photo((900, 600)), _photo((640, 427), 70)
    img, calls = _fetch(lambda u: _Resp(200, small if "w=640" in u else full), _guess("b"), repeated=lambda *_: True)
    assert img.data == full and img.is_original and len(calls) == 2


def _error(answers, cand, **kw):
    with pytest.raises(fetcher.FetchError) as e:
        _fetch(lambda u: answers[u.rsplit("/", 1)[1]], cand, **kw)
    return e.value


def test_an_address_that_failed_for_now_makes_the_whole_failure_temporary():
    busy, gone, other = _Resp(503), _Resp(404), _Resp(200, _png(600, 400))
    assert _error({"a.jpg": busy, "a.jpg?w=640": gone}, _guess("a")).temporary
    assert not _error({"a.jpg": gone, "a.jpg?w=640": gone}, _guess("a")).temporary
    # a placeholder is no result while the page's own copy may still come
    assert _error({"a.jpg": other, "a.jpg?w=640": busy}, _guess("a"), repeated=lambda *_: True).temporary
    gate = fetcher.HostGate()
    gate.limited("s.com", 60)  # the guess is left out while the site cools down
    assert _error({"a.jpg?w=640": gone}, _guess("a"), gate=gate).temporary
    assert _error({}, _guess("a", own=False), gate=gate).temporary


def test_f4_a_tiny_guess_gives_way_to_the_page_copy():
    def answer(url):
        return _Resp(200, _jpeg_bytes() if "w=640" in url else _png(1, 1))

    assert _fetch(answer, _guess("a"))[0].url.endswith("?w=640")
    assert _fetch(answer, _guess("a", own=False))[0].url == "https://s.com/a.jpg"
    assert _fetch(lambda u: _Resp(404) if "w=640" in u else answer(u), _guess("a"))[0].width == 1


def test_f10_inline_pictures_as_the_browser_reads_them():
    data = _jpeg_bytes() + b"\0" * ((1 - len(_jpeg_bytes())) % 3)  # its base64 ends with ==
    b64 = base64.b64encode(data).decode()
    assert b64.endswith("==")
    quoted = b64.replace("/", "%2F").replace("+", "%2B").replace("=", "%3D")
    for payload in (b64, quoted, b64.rstrip("="), b64[:40] + "\n " + b64[40:]):
        assert fetcher.check_data_url("data:image/jpeg;base64," + payload, "", 10**7).data == data
    with pytest.raises(fetcher.FetchError, match="invalid inline image"):
        fetcher.check_data_url("data:image/jpeg;base64,AAAAA", "", 10**7)


def test_f13_a_picture_sent_as_html_is_told_by_its_bytes():
    cand = ImageCandidate("https://s.com/pic.php", "https://s.com/")
    kind = {"content-type": "text/html; charset=UTF-8"}
    assert _fetch(lambda u: _Resp(200, _jpeg_bytes(), kind), cand)[0].ext == ".jpg"
    with pytest.raises(fetcher.FetchError, match=r"^unsupported image type \(text/html\)$"):
        _fetch(lambda u: _Resp(200, b"<html>no</html>", kind), cand)


def test_fetch_errors_say_whether_they_are_temporary(monkeypatch):
    monkeypatch.setattr(fetcher, "_retry_after", lambda value: 0.01)
    cand = ImageCandidate("https://s.com/a.jpg", "https://s.com/")

    def temporary(answer, **kw) -> bool:
        with pytest.raises(fetcher.FetchError) as e:
            _fetch(answer, cand, **kw)
        return e.value.temporary

    def raises(message):
        def answer(url):
            raise PlaywrightError(message)
        return answer

    for status in (408, 425, 429, 500, 503):
        assert temporary(lambda u: _Resp(status)), status
    for status in (401, 403, 404, 410):
        assert not temporary(lambda u: _Resp(status)), status
    assert temporary(raises("APIRequestContext.get: Timeout 5000ms exceeded."))
    assert temporary(raises("APIRequestContext.get: connect ECONNREFUSED 127.0.0.1:1"))
    assert not temporary(lambda u: _Resp(200, b"not a picture"))

    async def allowed(url):
        return "blocked" not in url

    assert not temporary(lambda u: _Resp(302, headers={"location": "/blocked.jpg"}), allowed=allowed)
    assert not temporary(lambda u: _Resp(302, headers={"location": "ftp://s.com/a.jpg"}), allowed=allowed)
