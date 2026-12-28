"""The page with a big search, in a real browser: opening Review took seconds for a search with 2,000 pictures. Counts of
what the page does for each card, never times, and the same cards as before."""

from __future__ import annotations

import pytest
from test_audit_2026_12b_server import _view, web  # noqa: F401
from test_removed_page import app, past_run  # noqa: F401

COUNT = """
window.parsed = []; window.pictures = [];
const inner = Object.getOwnPropertyDescriptor(Element.prototype, 'innerHTML');
Object.defineProperty(Element.prototype, 'innerHTML', { ...inner, set(v) { window.parsed.push(v); inner.set.call(this, v); } });
const set = Element.prototype.setAttribute;
Element.prototype.setAttribute = function (k, v) {
  if (this.tagName === 'IMG' && k === 'src' && /thumb=1/.test(v)) window.pictures.push(this.getAttribute('loading'));
  set.call(this, k, v);
};
"""


@pytest.fixture
def review(tmp_path, app, web):  # noqa: F811
    """A search with 8 matches, its Review open."""
    past_run(tmp_path, [0.9] * 8)
    web.add_init_script(COUNT)
    web.goto(app[0])
    _view(web, 0)
    web.wait_for_selector("#grid .card")
    web.click("#tabReview")
    web.wait_for_selector("#rvMatches .card:nth-child(8)")
    return web


def test_each_icon_is_read_from_its_markup_once(review):
    icons = [p for p in review.evaluate("window.parsed") if p.startswith("<svg")]
    assert len(icons) == len(set(icons))  # 16 before: Right and Wrong on every picture


def test_a_card_says_that_its_picture_can_wait_before_it_names_it(review):
    """The other way round, the browser loads one it has shown before at once, however far down the page."""
    assert review.evaluate("window.pictures") == ["lazy"] * 16  # 8 in Matches, 8 in Review


def test_the_cards_are_the_same(review):
    row = "#rvMatches .card:nth-child({}) .mark-row"
    drawn = [review.inner_html(row.format(n)) for n in range(1, 9)]
    assert len(set(drawn)) == 1
    assert drawn[0].count('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
                          'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" '
                          'focusable="false"><path d="') == 2
    assert review.evaluate("""() => [...document.querySelectorAll('#rvMatches svg')].every(s =>
        s instanceof SVGSVGElement && s.ownerDocument === document && s.getBoundingClientRect().width > 0
        && s.firstElementChild instanceof SVGPathElement)""")
    up, down = (review.locator(row.format(n) + f" .mark-{w} path").first.get_attribute("d")
                for n, w in ((1, "right"), (8, "wrong")))
    assert up != down
    review.click(row.format(3) + " .mark-right")  # each has its own copy: only the third is marked
    review.wait_for_function("document.querySelectorAll('#rvMatches [aria-pressed=true]').length === 1")
    review.wait_for_function("document.querySelector('#rvMatches img').naturalWidth > 0")
    assert review.locator("#rvMatches img").first.get_attribute("alt") == review.locator("#grid img").first.get_attribute("alt")
