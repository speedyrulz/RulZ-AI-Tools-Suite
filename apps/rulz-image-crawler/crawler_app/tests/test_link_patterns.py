"""Link include/exclude patterns: the matcher (urls.link_allowed), the request limits and a real crawl."""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import ValidationError
from test_pipeline import _opts, _with_run

from conftest import _shape
from crawler_app.config import AppSettings
from crawler_app.runs import Run, RunOptions
from crawler_app.server import RunIn
from crawler_app.urls import link_allowed

NOTE = "No links on the start page matched your link patterns, so only the start page was read."


def test_substring_star_and_case():
    url = "https://Example.com/Gallery/Cats/page2.html?id=5"
    assert link_allowed(url, ["gallery"])  # anywhere in the address
    assert link_allowed(url, ["GALLERY/cats"])  # any case, in both
    assert link_allowed(url, ["example.com/gallery/*/page2"])
    assert link_allowed(url, ["*"])
    assert link_allowed(url, ["gallery*html"])
    assert link_allowed(url, ["page2.html?id=5"])  # "?" and "." are plain characters
    assert not link_allowed(url, ["page3"])
    assert not link_allowed(url, ["html*gallery"])  # the pieces must come in order
    assert not link_allowed("https://a.com/ab", ["a*b*b"])  # each piece is used up once
    assert link_allowed("https://a.com/abb", ["a*b*b"])
    assert link_allowed("https://a.com/x", ["a.com/x"]) and not link_allowed("https://a.com/x", ["a.com/xy"])


def test_include_exclude_and_empty():
    cats, dogs = "https://s.com/cats/1", "https://s.com/dogs/1"
    assert link_allowed(cats) and link_allowed(cats, [], [])  # no patterns: everything
    assert link_allowed(cats, ["cats"]) and not link_allowed(dogs, ["cats"])
    assert link_allowed(cats, ["dogs", "cats"])  # any one include is enough
    assert not link_allowed(cats, [], ["cats"]) and link_allowed(dogs, [], ["cats"])
    assert not link_allowed("https://s.com/cats/login", ["cats"], ["login"])  # exclude wins
    assert not link_allowed(cats, ["cats"], ["*"])
    assert link_allowed(cats, [""], [""])  # blank patterns are ignored, not "match everything"


def test_no_regular_expressions_or_fnmatch():
    for pattern in (r"s\.com", "[a-z]+", "(a|b)", "cats?", "c[a]ts", "\\d"):
        assert not link_allowed("https://s.com/cats/1", [pattern]), pattern
    assert link_allowed("https://s.com/a(b|c)", ["(b|c)"])  # taken literally
    assert link_allowed("https://s.com/c[a]ts", ["c[a]ts"])


def test_pattern_matching_stays_fast_on_nasty_input():
    url = "https://s.com/" + "a" * 2000
    assert not link_allowed(url, ["*a" * 19 + "*b"])  # no catastrophic backtracking, it simply finds no "b"


def test_request_limits_and_cleaning():
    base = {"url": "https://example.com/", "tag": {"id": "red_shape", "rubric": "red"}}
    r = RunIn(**base)
    assert r.follow_include == [] and r.follow_exclude == []
    r = RunIn(**base, follow_include=["  /gallery  ", "", "   ", "cats"], follow_exclude=["login\t"])
    assert r.follow_include == ["/gallery", "cats"] and r.follow_exclude == ["login"]
    RunIn(**base, follow_include=[f"p{i}" for i in range(20)], follow_exclude=["x" * 200])
    for bad in (
        {"follow_include": [f"p{i}" for i in range(21)]},
        {"follow_exclude": [f"p{i}" for i in range(21)]},
        {"follow_include": ["x" * 201]},
        {"follow_exclude": ["x" * 201]},
    ):
        with pytest.raises(ValidationError):
            RunIn(**base, **bad)
    assert len(RunIn(**base, follow_include=[""] * 30 + ["a"]).follow_include) == 1  # blanks do not count


def test_api_rejects_too_many_patterns(tmp_path, fake_service):
    from fastapi.testclient import TestClient

    from crawler_app.server import create_app

    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=fake_service, browser=object())
    body = {"url": "https://example.com/", "tag": {"id": "red_shape", "rubric": "red"}}
    with TestClient(app, base_url="http://127.0.0.1:8000") as c:
        r = c.post("/api/runs", json={**body, "follow_include": [f"p{i}" for i in range(21)]})
        assert r.status_code == 422 and "at most 20" in json.dumps(r.json())
        r = c.post("/api/runs", json={**body, "follow_exclude": ["x" * 201]})
        assert r.status_code == 422 and "200 characters" in json.dumps(r.json())


# ---- real crawls of the generated test site: index -> page2 -> page3 (and the PDF / other-site links) ----


def _crawl(tmp_path, site_url, fake_service, **kw) -> Run:
    return asyncio.run(_with_run(tmp_path, fake_service, _opts(site_url, **kw)))


def test_an_excluded_link_is_not_loaded_and_is_counted(tmp_path, site_url, fake_service):
    run = _crawl(tmp_path, site_url, fake_service, follow_exclude=["PAGE3"])
    assert run.status == "done", run.message
    assert run.stats["pages_crawled"] == 2 and run.stats["links_filtered"] == 1  # page2 read, page3 skipped
    assert not any("page3" in (m["page"] or "") for m in run.matches)
    assert NOTE not in run.errors  # more than the start page was read
    # the lists are kept with the run, so a past search shows them
    manifest = json.loads((run.storage.folder / "matches.json").read_text(encoding="utf-8"))
    assert manifest["options"]["follow_exclude"] == ["PAGE3"] and manifest["options"]["follow_include"] == []
    assert manifest["stats"]["links_filtered"] == 1


def test_without_patterns_nothing_is_filtered(tmp_path, site_url, fake_service):
    run = _crawl(tmp_path, site_url, fake_service)
    assert run.stats["pages_crawled"] == 3 and run.stats["links_filtered"] == 0
    assert NOTE not in run.errors


def test_include_limits_the_crawl_and_each_link_is_counted_once(tmp_path, site_url, fake_service):
    run = _crawl(tmp_path, site_url, fake_service, follow_include=["page2"], max_depth=5)
    assert run.status == "done", run.message
    assert run.stats["pages_crawled"] == 2  # index and page2; page3 matches no include pattern
    # page3 is linked from page2 only: once. The start page and the PDF/other site are never counted.
    assert run.stats["links_filtered"] == 1
    assert any(m["file"].startswith("page2-red-circle_") for m in run.matches)


def test_exclude_wins_over_include(tmp_path, site_url, fake_service):
    run = _crawl(tmp_path, site_url, fake_service, follow_include=["page"], follow_exclude=["page2"])
    assert run.stats["pages_crawled"] == 1 and run.stats["links_filtered"] == 1
    assert NOTE in run.errors


def test_only_the_start_page_note(tmp_path, site_url, fake_service):
    run = _crawl(tmp_path, site_url, fake_service, follow_include=["no-such-section"])
    assert run.status == "done"
    assert run.stats["pages_crawled"] == 1 and run.stats["links_filtered"] == 1
    assert run.errors.count(NOTE) == 1
    assert run.stats["matches"] > 0  # the start page itself was read and its pictures judged


def test_the_start_address_is_never_filtered(tmp_path, site_url, fake_service):
    run = _crawl(tmp_path, site_url, fake_service, follow_exclude=["127.0.0.1"], follow_include=["nothing-matches"])
    assert run.stats["pages_crawled"] == 1 and run.stats["matches"] > 0


def test_max_depth_zero_has_no_links_to_filter(tmp_path, site_url, fake_service):
    run = _crawl(tmp_path, site_url, fake_service, follow_include=["x"], max_depth=0)
    assert run.stats["pages_crawled"] == 1 and run.stats["links_filtered"] == 0
    assert NOTE not in run.errors  # nothing was filtered: the depth limit is why only one page was read


def test_folder_scans_ignore_the_patterns(tmp_path, fake_service):
    src = tmp_path / "photos"
    src.mkdir()
    _shape(src / "red.jpg", "circle", "red")
    opts = RunOptions(url="", tag_id="red_shape", rubric="red", threshold=0.8, folder=str(src),
                      follow_include=["nothing"], follow_exclude=["red"])
    run = Run("f1", opts, AppSettings(output_dir=tmp_path / "out"), fake_service, browser=None)

    async def go():
        run.start()
        await asyncio.wait_for(run.wait(), 30)

    asyncio.run(go())
    assert run.status == "done" and run.stats["matches"] == 1 and run.stats["links_filtered"] == 0


def test_a_filtered_link_does_not_hide_a_later_variant_of_the_same_page(tmp_path, fake_service, monkeypatch):
    """http://www.example.test/a is the same page as https://example.test/a (urls.page_key). When the
    first is left out by the patterns, the second, which passes, must still be followed."""
    from crawler_app import runs as runs_mod
    from crawler_app.crawler import PageResult

    start = "https://example.test/"
    links = {start: ["http://www.example.test/a", "http://www.example.test/a", "https://example.test/a"]}
    loaded = []

    async def fake_load_page(ctx, url, *args, **kwargs):
        loaded.append(url)
        return PageResult(url, [], links.get(url, []))

    monkeypatch.setattr(runs_mod, "load_page", fake_load_page)
    opts = RunOptions(url=start, tag_id="red_shape", rubric="red", page_delay_s=0.0, follow_exclude=["http://"])
    run = Run("v1", opts, AppSettings(output_dir=tmp_path / "out"), fake_service, browser=None)

    async def go():
        await run._crawl(asyncio.Queue())

    asyncio.run(go())
    assert loaded == [start, "https://example.test/a"]
    assert run.stats["pages_crawled"] == 2
    assert run.stats["links_filtered"] == 1  # the repeated excluded link is one link
    assert NOTE not in run.errors


def test_folder_scans_of_one_folder_are_the_same_search_whatever_the_patterns(tmp_path, fake_service):
    import time

    from fastapi.testclient import TestClient
    from test_open_items_2026_12 import _body, _finish, _photos, _slow_service

    from crawler_app.server import create_app

    src = _photos(tmp_path, 1)
    state = _slow_service(fake_service)
    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=fake_service, browser=object())
    with TestClient(app, base_url="http://127.0.0.1:8000") as c:
        first = c.post("/api/runs", json={**_body(src), "follow_include": ["a"]})
        assert first.status_code == 200
        second = c.post("/api/runs", json={**_body(src), "follow_exclude": ["b"]})
        assert second.status_code == 409 and second.json()["detail"] == "This search is already running."
        _finish(app, state, [first.json()["run_id"]])
