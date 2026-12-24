"""1.19.0 feature 8, "Sort by", in a real browser: it changes the order of the cards and nothing else."""

from __future__ import annotations

import json

import pytest
from test_audit_2026_12b_server import WEB, Api, _live, _past, _title_is, _view, web  # noqa: F401


def match(name, confidence, width=None, height=None, page="", **tags):
    """A match named `name`; `tags`: other descriptions' confidences (red is the match's own)."""
    results = {t: {"match": True, "confidence": c, "passed": True, "evidence": t}
               for t, c in {"red": confidence, **tags}.items()}
    m = {"file": f"{name}.png", "sha256": name, "confidence": confidence, "page": page, "url": "", "tags": results}
    return m if width is None else {**m, "width": width, "height": height}


# in the order found
MATCHES = [
    match("a", 0.8, 100, 100, "https://e.com/page10"),
    match("b", 0.95, 300, 300, "https://e.com/page2"),
    match("c", 0.7),  # no size, no page
    match("d", 0.95, 200, 200, "https://e.com/page2"),
    match("e", 0.85, 400, 100, "https://e.com/page1"),
]
ORDERS = {
    "found": "abcde",
    "conf-high": "bdeac",
    "conf-low": "caebd",
    "large": "bdeac",  # d and e are the same size: the order found
    "small": "adebc",
    "page": "ebdac",
}


def order(page):
    return "".join(page.eval_on_selector_all("#grid .card", "els => els.map(e => e._match.file[0])"))


def past(web, matches, tags=WEB["tags"], names=("one",)):  # noqa: F811
    api = Api(web)
    _past(api, *names)
    for n in names:
        api.answers[f"GET /api/history/{n}"].update(matches=matches, tags=tags)
    web.goto("http://crawler.test/")
    _view(web, 0)
    _title_is(web, names[0].title())
    return api


def test_each_choice_orders_the_cards_and_leaves_the_zip_alone(web):  # noqa: F811
    past(web, MATCHES)
    assert web.input_value("#matchSort") == "found" and order(web) == "abcde"
    zipped = web.get_attribute("#zipBtn", "href")
    web.evaluate("document.querySelector('#grid img').dataset.mine = '1'")
    for value, expected in ORDERS.items():
        web.select_option("#matchSort", value)
        assert order(web) == expected, value
        assert web.get_attribute("#zipBtn", "href") == zipped
    assert web.locator('#grid img[data-mine="1"]').count() == 1  # the cards were moved, not made again
    web.select_option("#matchSort", "found")
    assert order(web) == "abcde"
    assert web.get_by_label("Sort by").count() == 1


def test_the_choice_is_kept_and_applies_to_every_search_and_to_review(web):  # noqa: F811
    past(web, MATCHES, names=("one", "two"))
    web.select_option("#matchSort", "conf-high")
    web.reload()
    _view(web, 1)
    _title_is(web, "Two")
    assert web.input_value("#matchSort") == "conf-high" and order(web) == "bdeac"
    web.click("#tabReview")
    web.wait_for_selector("#rvMatches .card")
    hrefs = web.eval_on_selector_all("#rvMatches a.thumb", "els => els.map(e => e.getAttribute('href'))")
    assert [h.rsplit("/", 1)[1][0] for h in hrefs] == list("bdeac")
    # hidden cards are sorted too: they come back in their place
    web.click("#tabMatches")
    web.fill("#minConf", "0.9")
    web.select_option("#matchSort", "conf-low")
    web.fill("#minConf", "0.7")
    assert order(web) == "caebd"


def test_an_unknown_kept_choice_is_order_found(web):  # noqa: F811
    web.add_init_script("localStorage.setItem('matchSort', 'toString')")
    past(web, MATCHES)
    assert web.input_value("#matchSort") == "found" and order(web) == "abcde"


@pytest.mark.parametrize("chip, expected", [("All", "xyz"), ("Red", "xyz"), ("Blue", "zyx")])
def test_a_chip_sorts_by_its_own_confidence(web, chip, expected):  # noqa: F811
    tags = [dict(WEB["tags"][0], id=t, prompt=t) for t in ("red", "blue")]
    past(web, [match("x", 0.9, blue=0.75), match("y", 0.85, blue=0.8), match("z", 0.8, blue=0.99)], tags)
    web.select_option("#matchSort", "conf-high")
    web.locator("#chips button", has_text="Blue").click()
    web.locator("#chips button", has_text=chip).click()
    assert order(web) == expected


def test_a_running_search_puts_new_matches_in_their_place(web):  # noqa: F811
    web.add_init_script("localStorage.setItem('matchSort', 'conf-high')")
    api = Api(web)
    run = _live(api)
    run["matches"] = [match("m", 0.8), match("n", 0.9)]
    later = [match("top", 0.99), match("u", 0.7), match("v", 0.85), match("w", 0.8)]
    events = [("snapshot", {"run": run})] + [("match", {"match": m}) for m in later] + [("replaced", {"sha256": "n"})]
    api.answers["GET /api/runs/r1/events"] = "retry: 60000\n" + "".join(
        f"event: {kind}\ndata: {json.dumps(data)}\n\n" for kind, data in events)
    api.answers["GET /api/runs"] = [{"id": "r1", "status": "running"}]
    web.goto("http://crawler.test/")
    web.wait_for_function("document.querySelectorAll('#grid .card').length === 5")
    assert order(web) == "tvmwu"  # m was found before w: equal confidences stay in that order
    assert web.is_enabled("#matchSort")
    web.select_option("#matchSort", "found")
    assert order(web) == "mtuvw"
