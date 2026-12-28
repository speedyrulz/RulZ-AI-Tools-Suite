"""Audit of 2026-12-28, work that was done twice: the thumbnails of the Matches cards for Review and after a reload, the
buttons at each step of the confidence slider; and the one place that writes a small file whole or not at all."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from review_support import LOCAL, RED, make_client, settings, wait_final, wait_until
from test_audit_2026_12b_server import web  # noqa: F401
from test_dataset_export import make_run, solid
from test_removed_page import app, button, counted, open_past, past_run  # noqa: F401
from test_thumbs import SHA, _past_run

from crawler_app import storage, thumbs
from crawler_app.review import LABELS_FILE, LabelStore
from crawler_app.server import create_app

LARGE = (2000, 1500)  # large enough for a small copy


async def every_picture_matches(images, tags, threshold=None):
    result = {"match": True, "confidence": 0.95, "evidence": "red"}
    return {i.id: {"status": "ok", "cached": False, "tags": {t.id: result for t in tags}} for i in images}


@pytest.fixture
def made(monkeypatch):
    """The pictures a small copy was made of, by name, one entry for each time."""
    names, real = [], thumbs.make_thumb

    def make(path):
        names.append(path.name)
        return real(path)

    monkeypatch.setattr(thumbs, "make_thumb", make)
    return names


def shown(page, grid, n):
    """Waits until each of the grid's `n` cards shows its small copy (they load as they come into view)."""
    cards = page.locator(f"{grid} .card")
    wait_until(lambda: cards.count() == n, what=f"{n} cards in {grid}")
    for i in range(n):
        cards.nth(i).scroll_into_view_if_needed()
        img = cards.nth(i).locator("img").element_handle()
        page.wait_for_function("i => i.complete && i.naturalWidth === 800", arg=img)


def scan_three(tmp_path, page, base, svc):
    """A folder scan of three large JPEGs, started on the page and seen to its end: the current search."""
    svc.classify = every_picture_matches
    src = tmp_path / "photos"
    src.mkdir()
    for i in range(3):
        (src / f"p{i}.jpg").write_bytes(solid((200, 40 * i, 0), LARGE, "JPEG"))
    page.goto(base)
    page.check('input[name="source"][value="folder"]')
    page.fill("#folderPath", str(src))
    page.evaluate("""() => {
      document.getElementById('rubricBox').classList.remove('hidden');
      document.querySelector('.r-rubric').value = 'REQUIRE: red.';
      document.querySelector('.r-tag').value = 'red_shape';
      document.getElementById('nearDups').value = 'off';
    }""")
    page.click("#startBtn")
    page.wait_for_selector("#tabReview", state="visible")  # offered once the search has ended


# ---- thumbnails ------------------------------------------------------------------------------------------------------


def test_review_of_the_current_search_shows_the_thumbnails_the_matches_have(tmp_path, app, web, made):  # noqa: F811
    scan_three(tmp_path, web, *app)
    shown(web, "#grid", 3)
    web.click("#tabReview")
    shown(web, "#rvMatches", 3)
    assert len(made) == 3 and len(set(made)) == 3
    # the link still goes to the search's folder, which outlives the app's memory of the search
    assert web.get_attribute("#rvMatches a.thumb >> nth=0", "href").startswith("/api/history/")


def test_review_shows_the_pictures_after_the_app_has_forgotten_the_search(tmp_path, app, web):  # noqa: F811
    """As after a restart of the app: only the search's folder still gives them."""
    web.route("**/api/runs/*/files/*", lambda route: route.fulfill(status=404, json={"detail": "no such run"}))
    scan_three(tmp_path, web, *app)
    web.click("#tabReview")
    shown(web, "#rvMatches", 3)


def test_a_reload_makes_no_thumbnail_again(tmp_path, app, web, made):  # noqa: F811
    make_run(tmp_path, "run1", {f"p{i}.jpg": solid(RED, (2000, 1500 + i), "JPEG") for i in range(3)})
    open_past(web, app[0])
    shown(web, "#grid", 3)
    open_past(web, app[0])
    shown(web, "#grid", 3)
    assert sorted(made) == ["p0.jpg", "p1.jpg", "p2.jpg"]


def test_a_thumbnail_is_made_again_only_when_it_would_be_another_one(tmp_path, fake_service, made, monkeypatch):
    out = tmp_path / "out"
    folder = _past_run(out, ("big.jpg", LARGE), ("small.jpg", (640, 480)))
    with TestClient(create_app(settings(tmp_path), service=fake_service, browser=object()), base_url=LOCAL) as c:
        for url, file in (("/api/history/run1/files/big.jpg?thumb=1", folder / "big.jpg"),
                          (f"/api/history/run1/near-miss/{SHA}?thumb=1", folder / "_review" / "near.jpg")):
            made.clear()
            first = c.get(url)
            assert first.status_code == 200 and first.headers["cache-control"] == "private, no-cache"
            ask = {"If-None-Match": first.headers["etag"]}
            for known in (ask, {"If-None-Match": f'"other", W/{first.headers["etag"]}'}):
                same = c.get(url, headers=known)
                assert same.status_code == 304 and same.content == b"" and same.headers["etag"] == first.headers["etag"]
                assert same.headers["cache-control"] == "private, no-cache"
            assert len(made) == 1
            assert c.get(url, headers={"If-None-Match": '"other"'}).content == first.content and len(made) == 2

            with monkeypatch.context() as m:  # an app that makes them another way
                m.setattr(thumbs, "EDGE", 400)
                other = c.get(url, headers=ask)
                assert other.status_code == 200 and other.headers["etag"] != first.headers["etag"]
            at = file.stat().st_mtime_ns
            file.write_bytes(solid((0, 0, 255), LARGE, "JPEG"))  # another picture under the same name
            os.utime(file, ns=(at + 10**10, at + 10**10))
            new = c.get(url, headers=ask)
            assert new.status_code == 200 and new.content != first.content
            file.unlink()
            assert c.get(url, headers={"If-None-Match": new.headers["etag"]}).status_code == 404
        # served as it is: with the file's own ETag, as before
        whole = c.get("/api/history/run1/files/small.jpg?thumb=1")
        assert whole.content == (folder / "small.jpg").read_bytes()
        assert whole.headers["etag"] == c.get("/api/history/run1/files/small.jpg").headers["etag"]


def test_the_thumbnails_of_a_search_in_memory_are_asked_about_too(tmp_path, fake_service, made):
    fake_service.classify = every_picture_matches
    src = tmp_path / "photos"
    src.mkdir()
    (src / "p.jpg").write_bytes(solid(RED, LARGE, "JPEG"))
    with make_client(tmp_path, fake_service) as c:
        body = {"folder": str(src), "tags": [{"id": "red", "rubric": "REQUIRE: red."}]}
        run = wait_final(c, c.post("/api/runs", json=body).json()["run_id"])
        url = f"/api/runs/{run['id']}/files/{run['matches'][0]['file']}?thumb=1"
        first = c.get(url)
        assert first.status_code == 200
        assert c.get(url, headers={"If-None-Match": first.headers["etag"]}).status_code == 304 and len(made) == 1


# ---- the confidence slider -------------------------------------------------------------------------------------------


def test_a_step_of_the_slider_leaves_the_buttons_alone(tmp_path, app, web):  # noqa: F811
    past_run(tmp_path, [0.95, 0.75, 0.99])
    open_past(web, app[0])
    counted(web, "3 of 3 shown")
    web.evaluate("""() => {
      window.painted = 0;
      new MutationObserver(all => { window.painted += all.filter(m => m.target.closest('.remove-btn')).length; })
        .observe(document.getElementById('grid'), { subtree: true, childList: true, attributes: true, characterData: true });
    }""")
    for value, text in (("0.8", "2 of 3 shown"), ("0.96", "1 of 3 shown"), ("0.7", "3 of 3 shown")):
        web.fill("#minConf", value)
        counted(web, text)
    assert web.evaluate("window.painted") == 0
    # a removed one is painted, and again when it is back
    button(web, "Remove a.png").click()
    counted(web, "2 of 2 shown")
    web.click("#showRemovedBtn")
    # (text_content: inner_text is empty for the one frame until the browser draws a card that comes back into view)
    assert web.locator("#grid .card.removed .remove-btn").text_content() == "Restore"
    button(web, "Restore a.png").click()
    counted(web, "3 of 3 shown")
    assert web.locator("#grid .card.removed").count() == 0 and button(web, "Remove a.png").is_visible()
    assert "all its descriptions" in button(web, "Remove a.png").get_attribute("title")


# ---- a small file, whole or not at all -------------------------------------------------------------------------------


@pytest.mark.parametrize("error", [OSError(28, "No space left on device"), MemoryError(), KeyboardInterrupt()])
@pytest.mark.parametrize("step", ["write", "replace"])
def test_write_atomic_keeps_the_old_file_and_leaves_nothing_behind(tmp_path, monkeypatch, step, error):
    path = tmp_path / "x.json"
    storage.write_atomic(path, b"old")
    assert path.read_bytes() == b"old" and [p.name for p in tmp_path.iterdir()] == ["x.json"]
    real = Path.write_bytes

    def fail(*args):
        if step == "write":
            real(args[0], args[1][:1])  # half of it is there already
        raise error

    with monkeypatch.context() as m:
        m.setattr(Path, "write_bytes", fail) if step == "write" else m.setattr(storage, "replace_retrying", fail)
        with pytest.raises(type(error)):
            storage.write_atomic(path, b"new")
    assert path.read_bytes() == b"old" and [p.name for p in tmp_path.iterdir()] == ["x.json"]


def test_a_mark_that_cannot_be_written_leaves_no_half_file_whatever_went_wrong(tmp_path, monkeypatch):
    """Of the eight places that wrote such a file, this one cleaned up only after an OSError."""
    store = LabelStore()
    store.set(tmp_path, "red", "a.png", True)
    real = Path.write_bytes

    def half(self, data):
        real(self, data[:3])
        raise MemoryError

    monkeypatch.setattr(Path, "write_bytes", half)
    with pytest.raises(MemoryError):
        store.set(tmp_path, "red", "b.png", True)
    assert [p.name for p in tmp_path.iterdir()] == [LABELS_FILE] and store.read(tmp_path) == {"red": {"a.png": True}}
