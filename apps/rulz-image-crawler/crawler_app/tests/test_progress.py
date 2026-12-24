"""1.21.0 feature 9, the app's part: how many of a run's pictures are done, of how many, the time left, and what the
page needs to say why a run stopped."""

from __future__ import annotations

import asyncio
import errno
import json

import pytest
from review_support import (
    BLUE, BROKEN, GREEN, RED, TAG, YELLOW, PicFake, make_client, photos, png, settings, sha_of, wait_final,
    wait_until, write_pic,
)
from test_audit_2026_12 import BAD_NAME
from test_audit_2026_12b_runs import SITE, Flaky, Web, _cand, _pages, _until
from test_neardup import encode, photo
from test_review import _source_run, _tamper

import crawler_app.runs as runs_mod
from crawler_app.fetcher import FetchBlocked
from crawler_app.runs import (
    DISK_FULL_MESSAGE, ENGINE_DOWN_MESSAGE, SAMPLE_SIZE, ByteBudget, Run, RunManager, RunOptions, estimate_seconds,
)

DESC = {"id": "red_shape", "rubric": TAG["rubric"], "prompt": "red shapes"}


def make(tmp_path, src=None, web=None, svc=None, app=None, **kw) -> Run:
    where = {"url": SITE, "page_delay_s": 0.0} if src is None else {"url": "", "folder": str(src)}
    return Run("p1", RunOptions(**{**where, "tags": [dict(TAG, threshold=0.7)], **kw}),
               settings(tmp_path, **(app or {})), svc or PicFake(), web)


def check(run, seen) -> None:
    """What must hold of every progress a page could have been sent, `seen`, in this order."""
    web = not run.opts.folder and run.opts.recheck_from is None
    before, known = 0, False
    for status, reading_done, p in seen:
        assert set(p) == {"done", "waiting", "total", "up_to", "pages", "max_pages", "eta_s"}
        assert p["done"] >= before and p["waiting"] >= 0, p  # never goes down
        before = p["done"]
        if p["total"] is None:
            assert not known and not reading_done and p["eta_s"] is None, p
        else:
            assert p["done"] + p["waiting"] <= p["total"], p
            assert not web or reading_done or status in runs_mod.FINAL_STATUSES, p  # not while the website is read
            known = True
        assert p["eta_s"] is None or status == "running", p


def go(tmp_path, *a, during=None, status="done", budget=None, **kw) -> Run:
    """One run, to its end; its progress is looked at after every single change. A run that ends by itself is done with
    everything it found."""
    run = make(tmp_path, *a, **kw)
    if budget:
        run._budget = ByteBudget(budget)
    seen, events = [], []
    bump, set_status = run._bump, run._set_status

    def look():
        seen.append((run.status, run.stats["reading_done"], run.progress()))

    def bumped(*args):
        bump(*args)
        if args != ("images_found", -1):  # one step with the line after it (_accept)
            look()

    def changed(*args):
        set_status(*args)
        look()

    run._bump, run._set_status = bumped, changed

    async def main():
        q = run.subscribe()
        run.start()
        if during is not None:
            await asyncio.wait_for(during(run), 20)
        await asyncio.wait_for(run.wait(), 30)
        while not q.empty():
            events.append(q.get_nowait())

    asyncio.run(main())
    assert run.status == status, run.message
    check(run, seen)
    run.events = events
    assert [e for e in events if e["type"] == "stats"][-1]["progress"] == run.progress() == run.snapshot()["progress"]
    assert run._budget.free == run._budget.total
    p, s = run.progress(), run.stats
    if status == "done":
        assert s["images_done"] == s["images_found"] and s["reading_done"] == 1
        assert p["done"] == p["total"] and p["waiting"] == 0  # the bar is full
        assert run.opts.sample or p["done"] == s["images_found"]
    assert p["eta_s"] is None
    return run


# ---- the time left ---------------------------------------------------------------------------------------------


def test_no_time_is_given_with_too_little_to_go_by():
    assert estimate_seconds([], 10) is None and estimate_seconds([(0.0, 0)], 10) is None
    assert estimate_seconds([(0.0, 0), (9.9, 50)], 10) is None  # too short
    assert estimate_seconds([(0.0, 0), (30.0, 4)], 10) is None  # too few
    assert estimate_seconds([(5.0, 7), (900.0, 7)], 10) is None  # nothing was done at all


def test_the_time_at_a_steady_pace():
    assert estimate_seconds([(100.0, 20), (105.0, 25), (110.0, 40)], 100) == 50
    assert estimate_seconds([(0.0, 0), (10.0, 5)], 1) == 2
    assert estimate_seconds([(0.0, 0), (10.0, 1000)], 1) == 1  # never 0 while there is one left
    assert estimate_seconds([(0.0, 0), (10.0, 5)], 0) == 0
    assert type(estimate_seconds([(0.0, 0), (10.0, 5)], 3)) is int


def paced(tmp_path, listed=1000, **kw) -> Run:
    """A folder scan that is not started: its counters and its clock are set by the test."""
    run = make(tmp_path, tmp_path, max_images=1000, **kw)
    run.status = "running"
    run.stats["files_listed"] = listed
    return run


def at(run, now, done):
    run.stats["images_found"], run.stats["images_done"] = done + 1, done
    run._note_pace(now)
    return run.progress(now)["eta_s"]


def test_the_pace_is_that_of_the_last_minute(tmp_path):
    run = paced(tmp_path)
    assert at(run, 0.0, 0) is None and at(run, 5.0, 10) is None
    assert at(run, 10.0, 20) == 490  # 980 left, two a second
    for t in range(11, 200):  # ten times as slow from here on
        eta = at(run, float(t), 20 + (t - 10) // 5)
    assert eta == pytest.approx((1000 - 57) * 5, rel=0.1)
    assert len(run._pace) < 70  # what is older is dropped


def test_a_slow_search_gets_a_time_too(tmp_path):
    run = paced(tmp_path)  # one picture in 30 s: never five of them in a minute
    etas = [at(run, 30.0 * n, n) for n in range(12)]
    assert etas[:5] == [None] * 5 and etas[5:] == [30 * (1000 - n) for n in range(5, 12)]
    assert run.progress(11 * 30.0 + 600)["eta_s"] > etas[-1]  # nothing comes any more: longer, not frozen


def test_time_spent_paused_is_not_counted_and_none_is_given_while_paused_or_after(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(runs_mod.time, "monotonic", lambda: clock[0])
    run = paced(tmp_path)

    def tick(now, done):
        clock[0] = now
        run.stats["images_found"], run.stats["images_done"] = done + 1, done
        run._note_pace()
        return run._stats_event()["progress"]["eta_s"]

    for t in range(21):
        eta = tick(float(t), t)
    assert eta == 980
    run.pause()
    assert run.progress()["eta_s"] is None
    assert tick(30.0, 23) is None  # the pictures that were with the model come in
    clock[0] = 5000.0
    run.resume()
    assert run.progress()["eta_s"] is None  # begins anew
    etas = [tick(5000.0 + t, 23 + t) for t in range(1, 15)]
    assert etas[0] is None and etas[-1] == 1000 - 37  # one a second, as before the pause
    run._set_status("done")
    assert run.progress()["eta_s"] is None and run.snapshot()["progress"]["eta_s"] is None


def test_no_time_while_a_website_is_being_read_and_one_after(tmp_path):
    run = make(tmp_path)
    run.status = "running"
    run.stats.update(pages_crawled=3)
    for t in range(30):
        assert at(run, float(t), t) is None
    assert run.progress(29.0) == {"done": 29, "waiting": 1, "total": None, "up_to": False, "pages": 3, "max_pages": 10, "eta_s": None}
    run.stats.update(images_found=129, reading_done=1)
    assert run.progress(29.0) == {"done": 29, "waiting": 100, "total": 129, "up_to": False, "pages": 3, "max_pages": 10, "eta_s": 100}


def test_a_running_search_sends_the_time_left(tmp_path, monkeypatch):
    """The ticker really feeds the estimate."""
    monkeypatch.setattr(runs_mod, "PACE_MIN_S", 0.3)
    monkeypatch.setattr(runs_mod, "TICK_S", 0.05)
    src = tmp_path / "pics"
    for i in range(40):
        write_pic(src, f"{i:02}", BLUE, (200 + i, 150))

    class Slow(PicFake):
        async def classify(self, *a, **kw):
            await asyncio.sleep(0.1)
            return await super().classify(*a, **kw)

    run = go(tmp_path, src, svc=Slow(), app={"classify_in_flight": 2})
    etas = [e["progress"]["eta_s"] for e in run.events if e["type"] == "stats"]
    given = [e for e in etas if e is not None]
    assert etas[0] is None and etas[-1] is None and given and 1 <= max(given) <= 20


# ---- done of how many: websites ----------------------------------------------------------------------------------


@pytest.mark.parametrize("near", ["off", "strict"])
def test_a_website_with_every_way_out(tmp_path, monkeypatch, near):
    big = photo(1)
    files = {
        "red.png": png(RED), "blue.png": png(BLUE), "same.png": png(RED), "gone.png": 404, "busy.png": 503,
        "page.png": b"<html>", "small.png": png(RED, (40, 40)), "few.png": png(BLUE, (120, 110)),
        "bad.png": png(BROKEN), "big.jpg": encode(big), "half.jpg": encode(big.resize((600, 450))),
        "yellow.png": png(YELLOW), "out.png": 1,
    }
    names = list(files)
    _pages(monkeypatch, [_cand(n) for n in names[:6]], [_cand(n) for n in names[6:]], [])
    real = runs_mod.fetch_image

    async def fetch_image(context, cand, *a, **kw):
        if cand.url.endswith("out.png"):
            raise FetchBlocked("blocked by robots.txt")
        return await real(context, cand, *a, **kw)

    monkeypatch.setattr(runs_mod, "fetch_image", fetch_image)
    run = go(tmp_path, web=Web({SITE + n: d for n, d in files.items()}), near_duplicates=near, min_megapixels=0.02,
             app={"fetch_concurrency": 1})  # in the order of the page: the large copy before the smaller one
    s = run.stats
    assert s["images_done"] == len(files) and s["files_listed"] == 0
    assert (s["fetch_errors"], s["duplicates"], s["images_blocked"], s["errors"], s["skipped"] + s["too_small_mp"],
            s["near_duplicates"]) == (3, 1, 1, 1, 2, int(near == "strict"))
    assert run.progress()["pages"] == 3 and run.progress()["max_pages"] == 10


def test_while_pages_are_read_there_are_only_counts(tmp_path, monkeypatch):
    _pages(monkeypatch, [_cand(f"{i}.png") for i in range(5)], [_cand("5.png")])
    svc = PicFake()
    real, second = runs_mod.load_page, asyncio.Event()

    async def load_page(context, url, *a, **kw):
        if url != SITE:
            await second.wait()
        return await real(context, url, *a, **kw)

    monkeypatch.setattr(runs_mod, "load_page", load_page)

    async def during(run):
        await _until(lambda: run.stats["images_done"] == 5)
        assert run.progress() == {"done": 5, "waiting": 0, "total": None, "up_to": False, "pages": 1, "max_pages": 7, "eta_s": None}
        svc.gate = asyncio.Event()
        second.set()
        await _until(lambda: run.stats["images_found"] == 6 and run.stats["reading_done"])
        assert run.progress() == {"done": 5, "waiting": 1, "total": 6, "up_to": False, "pages": 2, "max_pages": 7, "eta_s": None}
        svc.gate.set()

    go(tmp_path, web=Web({SITE + f"{i}.png": png(BLUE, (200 + i, 150)) for i in range(6)}), svc=svc, during=during,
       max_pages=7)


@pytest.mark.parametrize("near", ["off", "strict"])
@pytest.mark.parametrize("fails", [1, 99])
def test_a_copy_tried_in_place_of_one_that_failed_counts_once(tmp_path, monkeypatch, near, fails):
    names = [f"{i}.png" for i in range(6)]
    _pages(monkeypatch, [_cand(n) for n in names])
    svc = Flaky(fails)

    async def during(run):
        svc.gate = asyncio.Event()
        await _until(lambda: run.stats["duplicates"] == 5)
        assert run.stats["images_done"] == 5 and run.progress()["waiting"] == 1
        svc.gate.set()

    run = go(tmp_path, web=Web({SITE + n: png(RED) for n in names}), svc=svc, during=during, near_duplicates=near)
    assert svc.red_calls == 2 and run.stats["duplicates"] == 4 and run.stats["images_done"] == 6


def test_max_images_no_pictures_and_no_pages(tmp_path, monkeypatch):
    names = [f"{i}.png" for i in range(9)]
    _pages(monkeypatch, [_cand(n) for n in names])
    web = Web({SITE + n: png(BLUE, (200 + i, 150)) for i, n in enumerate(names)})
    assert go(tmp_path, web=web, max_images=4).progress()["total"] == 4
    _pages(monkeypatch, [])
    assert go(tmp_path, web=web).progress()["total"] == 0

    async def broken(*a, **kw):
        raise runs_mod.PageError("no such site")

    monkeypatch.setattr(runs_mod, "load_page", broken)
    assert "no such site" in go(tmp_path, web=web).message


def test_only_new_and_already_saved_pictures_of_a_website(tmp_path, monkeypatch):
    names = ["a.png", "b.png", "c.png"]
    _pages(monkeypatch, [_cand(n) for n in names])
    web = Web({SITE + "a.png": png(RED), SITE + "b.png": png(BLUE), SITE + "c.png": 503})
    first = go(tmp_path, web=web)
    web.files[SITE + "c.png"] = png(RED)  # new address, a picture the first search saw
    again = go(tmp_path, web=web, skip_seen_from=first.storage.folder.name)
    assert again.stats["seen_before"] == 3 and again.stats["images_done"] == 1
    saved = go(tmp_path, web=web, skip_saved=True)
    assert saved.stats["already_saved"] == 1 and saved.stats["duplicates"] == 1 and saved.stats["images_done"] == 3


def test_a_cancel_counts_only_what_was_finished(tmp_path, monkeypatch):
    names = [f"{i}.png" for i in range(30)]
    _pages(monkeypatch, [_cand(n) for n in names], [])
    svc = PicFake()

    async def during(run):
        await _until(lambda: run.stats["images_done"] >= 3)
        svc.gate = asyncio.Event()
        await _until(lambda: run.stats["images_found"] == 30)
        await asyncio.sleep(0.05)
        run.cancel()

    async def slow(*a, **kw):
        await asyncio.sleep(0.02)
        return await PicFake.classify(svc, *a, **kw)

    svc.classify = slow
    run = go(tmp_path, web=Web({SITE + n: png(BLUE, (200 + i, 150)) for i, n in enumerate(names)}), svc=svc,
             during=during, status="cancelled")
    assert run.stats["images_done"] == run.stats["classified"] < 30 and run.progress()["total"] == 30


# ---- folders and re-checks ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("near", ["off", "strict"])
def test_a_folder_scan_with_files_that_cannot_be_read(tmp_path, near):
    src = photos(tmp_path, a=RED, b=BLUE, c=RED, d=BROKEN, e=GREEN)
    (src / "b-damaged.png").write_bytes(b"not a picture")
    (src / "b-empty.jpg").write_bytes(b"")
    write_pic(src, "tiny", RED, (30, 30))
    (src / "x1.jpg").write_bytes(encode(photo(1)))
    (src / "x2.jpg").write_bytes(encode(photo(1).resize((600, 450))))
    svc = PicFake()

    async def during(run):
        svc.gate = asyncio.Event()
        await _until(lambda: run.stats["images_found"])
        p = run.progress()
        assert p["total"] == run.stats["files_listed"] == 10 and p["max_pages"] == p["pages"] == 0
        svc.gate.set()

    run = go(tmp_path, src, svc=svc, during=during, near_duplicates=near)
    s = run.stats
    assert s["images_done"] == 10 and (s["fetch_errors"], s["duplicates"], s["errors"], s["skipped"]) == (2, 1, 1, 1)
    doc = json.loads((run.storage.folder / "matches.json").read_text("utf-8"))
    assert doc["stats"]["images_done"] == doc["stats"]["files_listed"] == 10 and doc["stats"]["reading_done"] == 1
    assert "progress" not in doc and "paused_by" not in doc


def test_a_match_that_cannot_be_saved_is_done_with_too(tmp_path, monkeypatch):
    def save(self, *a, **kw):
        raise OSError(errno.EINVAL, "a name that cannot be written")

    monkeypatch.setattr(runs_mod.RunStorage, "save_match", save)
    assert go(tmp_path, photos(tmp_path, a=RED, b=BLUE)).stats["errors"] == 1


def test_an_only_new_folder_scan_counts_the_new_ones(tmp_path):
    src = tmp_path / "photos"
    for i in range(9):
        write_pic(src, f"{i}", (0, i, 255))
    write_pic(src, "0-copy", (0, 0, 255))
    name, got = None, []
    for _ in range(4):
        run = go(tmp_path, src, max_images=4, skip_seen_from=name)
        name = run.storage.folder.name
        got.append((run.stats["files_listed"], run.progress()["total"]))
    assert got == [(4, 4), (10, 4), (10, 2), (10, 0)]
    # the old ones leave the total as they are come across; the bar is not short of its end by them
    for i in range(20):  # more than are read while the model has the first
        write_pic(src, f"z{i:02}", RED, (200 + i, 150))
    svc = PicFake()

    async def during(run):
        svc.gate = asyncio.Event()
        await _until(lambda: run.stats["seen_before"] == 9 and run.stats["images_found"])
        assert not run.stats["reading_done"] and run.progress()["total"] == 20 and run.progress()["done"] == 0
        svc.gate.set()

    run = go(tmp_path, src, svc=svc, during=during, skip_seen_from=name, app={"classify_in_flight": 1})
    assert run.progress()["total"] == 20 and run.stats["files_listed"] == 30
    assert not run.progress()["up_to"]


def test_the_time_of_an_only_new_folder_scan_does_not_take_every_unread_file_for_a_new_one(tmp_path):
    # 1000 files, every 10th one new, a picture a second: half-way there are about 50 more, not 450
    run = paced(tmp_path, listed=1000)
    run.opts.max_images = 500
    run._prior_sha = {"seen"}
    run._old_files = 450
    for second in range(51):
        at(run, float(second), second)
    p = run.progress(50.0)
    assert (p["done"], p["total"], p["up_to"], p["eta_s"]) == (50, 500, True, 52)  # the one waiting and a tenth of the 499 unread
    run.stats["reading_done"] = 1  # every file was looked at: the total is exact again
    p = run.progress(50.0)
    assert (p["total"], p["up_to"], p["eta_s"]) == (51, False, 1)


@pytest.mark.parametrize("near", ["off", "strict"])
def test_a_folder_scan_that_leaves_out_what_is_saved(tmp_path, near):
    big = photo(1)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (a / "one.jpg").write_bytes(encode(big))
    write_pic(a, "red", RED)

    class Yes(PicFake):
        async def classify(self, images, tags, threshold=None):
            out = await super().classify(images, tags, threshold)
            for r in out.values():
                r["tags"]["red_shape"].update(match=True, confidence=0.95)
            return out

    assert go(tmp_path, a, svc=Yes()).stats["matches"] == 2
    (b / "same.jpg").write_bytes(encode(big))
    (b / "small.jpg").write_bytes(encode(big.resize((600, 450))))
    (b / "new.jpg").write_bytes(encode(photo(3)))
    write_pic(b, "red", RED)
    write_pic(b, "red-again", RED)
    run = go(tmp_path, b, svc=Yes(), near_duplicates=near, skip_saved=True)
    s = run.stats
    assert (s["already_saved"], s["duplicates"], s["classified"], s["images_done"]) == (3, 1, 1, 5)
    # when all of them are
    (b / "new.jpg").unlink()
    assert go(tmp_path, b, svc=Yes(), skip_saved=True).message.startswith("Nothing new")


@pytest.mark.parametrize("limit", [1_000_000, 1])
def test_a_recheck_with_an_entry_outside_the_search_and_one_that_is_gone(tmp_path, limit):
    folder, _, _ = _source_run(tmp_path)
    _tamper(folder, "green", write_pic(tmp_path / "elsewhere", "secret", BLUE))
    if limit == 1:  # no re-check has a limit that low; entries outside the search are counted past it
        _tamper(folder, "gone", tmp_path / "elsewhere" / "secret.png")
    svc = PicFake()
    run = go(tmp_path, svc=svc, url="", recheck_from=folder.name, max_images=limit)
    s = run.stats
    assert s["files_listed"] == 5 and sha_of(BLUE) not in svc.seen
    assert (s["images_done"], s["fetch_errors"]) == ((5, 2) if limit > 1 else (2, 2))
    assert any("not inside this search" in e for e in run.errors) and run.progress()["max_pages"] == 0


def test_a_scan_answered_from_the_cache(tmp_path):
    class Cached(PicFake):
        async def classify(self, *a, **kw):
            return {k: {**r, "cached": True} for k, r in (await super().classify(*a, **kw)).items()}

    src = tmp_path / "pics"
    for i in range(60):
        write_pic(src, f"{i:02}", BLUE, (200 + i, 150))
    assert go(tmp_path, src, svc=Cached()).stats["cached"] == 60


def test_the_total_of_an_empty_folder_and_of_one_not_listed_yet(tmp_path, monkeypatch):
    import threading

    listing = threading.Event()
    real = runs_mod.list_image_files
    monkeypatch.setattr(runs_mod, "list_image_files", lambda *a: (listing.wait(10), real(*a))[1])
    (tmp_path / "none").mkdir()

    async def during(run):
        await _until(lambda: run.status == "running")
        assert run.progress()["total"] is None
        listing.set()

    assert go(tmp_path, tmp_path / "none", during=during).progress()["total"] == 0


def test_a_cancelled_folder_scan_still_says_of_how_many(tmp_path):
    src = tmp_path / "pics"
    for i in range(30):
        write_pic(src, f"{i:02}", BLUE, (200 + i, 150))
    svc = PicFake()

    async def during(run):
        svc.gate = asyncio.Event()
        await _until(lambda: run.stats["images_fetched"] >= 5)
        run.cancel()

    p = go(tmp_path, src, svc=svc, during=during, status="cancelled").progress()
    assert p["done"] == 0 and p["total"] == 30


# ---- a test on 20 pictures ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, 3, SAMPLE_SIZE, SAMPLE_SIZE + 15])
def test_a_folder_test_counts_its_cards(tmp_path, n):
    src = tmp_path / "pics"
    src.mkdir()
    for i in range(n):
        write_pic(src, f"p{i:02}", BLUE, (200 + i, 150))
    for i in range(3):  # no card: too small, and a file that is no picture
        write_pic(src, f"a{i}", RED, (40, 40 + i))
        (src / f"b{i}.jpg").write_bytes(b"x")
    run = go(tmp_path, src, sample=True)
    assert run.progress()["done"] == run.progress()["total"] == len(run.samples) == min(n, 20)
    assert run.stats["images_done"] == run.stats["images_found"] == min(n, 20) + 6


@pytest.mark.parametrize("budget", [None, 1])
@pytest.mark.parametrize("near", ["off", "strict"])
def test_a_full_website_test_is_done_with_the_rest_too(tmp_path, monkeypatch, near, budget):
    names = [f"{i}.png" for i in range(60)]
    _pages(monkeypatch, *([_cand(n) for n in names[i:i + 30]] for i in (0, 30)), [])
    svc = PicFake()

    async def during(run):
        if budget:  # one picture at a time: they could not all wait for the model
            return
        svc.gate = asyncio.Event()
        await _until(lambda: run.stats["reading_done"])
        assert run.progress() == {"done": len(run.samples), "waiting": 20 - len(run.samples), "total": 20, "up_to": False,
                                  "pages": run.stats["pages_crawled"], "max_pages": 10, "eta_s": None}
        svc.gate.set()

    run = go(tmp_path, web=Web({SITE + n: png(BLUE, (200 + i, 150)) for i, n in enumerate(names)}), svc=svc,
             sample=True, near_duplicates=near, budget=budget, during=during,
             app={"fetch_concurrency": 12, "classify_in_flight": 30}, page_delay_s=30.0)
    assert run.progress()["done"] == 20 and run.stats["images_found"] > 20


def test_a_website_test_that_runs_out_first(tmp_path, monkeypatch):
    _pages(monkeypatch, [_cand("a.png"), _cand("gone.png")], [_cand("b.png"), _cand("a2.png"), _cand("bad.png")])
    run = go(tmp_path, web=Web({SITE + "a.png": png(RED), SITE + "b.png": png(BLUE), SITE + "a2.png": png(RED),
                                SITE + "bad.png": png(BROKEN)}), sample=True)
    assert run.progress()["total"] == 3 and run.stats["images_done"] == 5


# ---- why it stopped -----------------------------------------------------------------------------------------------


def test_who_paused_a_run(tmp_path):
    run = paced(tmp_path)
    q = run.subscribe()

    def told():
        events = [q.get_nowait() for _ in range(q.qsize())]
        assert run.snapshot()["paused_by"] == run.paused_by
        return [(e["status"], e["message"], e["paused_by"]) for e in events if e["type"] == "status"]

    run.pause()
    run.pause(DISK_FULL_MESSAGE)  # already paused: still the user's
    assert told() == [("paused", "Paused.", "user")]
    run.resume()
    assert told() == [("running", "", "")]
    run.pause(DISK_FULL_MESSAGE)
    run.pause()
    assert told() == [("paused", DISK_FULL_MESSAGE, "app")]
    run._set_status("cancelled", "Cancelled.")
    assert told() == [("cancelled", "Cancelled.", "")]


def test_the_list_of_runs_says_why_each_stopped(tmp_path):
    svc = PicFake()
    src = photos(tmp_path, red=RED, blue=BLUE)
    with make_client(tmp_path, svc) as c:
        def row(rid):
            return next(r for r in c.get("/api/runs").json() if r["id"] == rid)

        def start(**kw):
            return c.post("/api/runs", json={"folder": str(src), "tag": DESC, "threshold": 0.7, **kw}).json()["run_id"]

        svc.gate = asyncio.Event()
        rid = start()
        assert c.post(f"/api/runs/{rid}/pause").json() == {"status": "paused"}
        assert row(rid) == {"id": rid, "status": "paused", "message": "Paused.", "paused_by": "user", "sample": False,
                            "url": str(src), "tag": "red_shape", "tags": ["red_shape"], "matches": 0}
        svc.down = True
        wait_until(lambda: c.get(f"/api/runs/{rid}").json()["progress"]["total"] == 2, what="the files are listed")
        assert c.post(f"/api/runs/{rid}/resume").status_code == 503
        assert row(rid)["paused_by"] == "user"
        c.post(f"/api/runs/{rid}/cancel")
        assert (row(rid)["status"], row(rid)["message"], row(rid)["paused_by"]) == ("cancelled", "Cancelled.", "")

        svc.down, svc.gate = False, None
        health = svc.health

        async def up():
            return {**await health(), "server": "up"}

        svc.health, svc.down = up, True  # it goes down between the start and the first picture
        rid = start()
        wait_until(lambda: row(rid)["status"] == "paused", what="the pause")
        assert (row(rid)["message"], row(rid)["paused_by"]) == (ENGINE_DOWN_MESSAGE, "app")
        live = c.get(f"/api/runs/{rid}").json()
        assert live["paused_by"] == "app" and live["progress"]["eta_s"] is None
        svc.down = False
        c.post(f"/api/runs/{rid}/resume")
        run = wait_final(c, rid)
        assert run["progress"] == {"done": 2, "waiting": 0, "total": 2, "up_to": False, "pages": 0, "max_pages": 0, "eta_s": None}
        assert (row(rid)["status"], row(rid)["message"], row(rid)["paused_by"]) == ("done", "", "")
        text = c.get(f"/api/runs/{rid}/events").text
        assert '"progress"' in text and '"paused_by"' in text


def test_a_failed_run_is_not_a_cancelled_one(tmp_path, monkeypatch):
    async def broken(self, *a):
        raise RuntimeError("something nobody thought of")

    monkeypatch.setattr(Run, "_scan_folder", broken)
    run = go(tmp_path, photos(tmp_path, red=RED), status="failed")
    assert run.message == "RuntimeError: something nobody thought of" and run.paused_by == ""


def test_the_list_of_runs_survives_a_message_with_half_an_emoji(tmp_path):
    with make_client(tmp_path, PicFake()) as c:
        rid = c.post("/api/runs", json={"folder": str(photos(tmp_path, red=RED)), "tag": DESC}).json()["run_id"]
        wait_final(c, rid)
        c.app.state.manager.get(rid).message = f"file {BAD_NAME}: cannot be read"
        r = c.get("/api/runs")
        assert r.status_code == 200 and BAD_NAME in r.json()[0]["message"]


def test_a_search_from_before_these_counts_still_opens(tmp_path):
    folder, _, _ = _source_run(tmp_path)
    doc = json.loads((folder / "matches.json").read_text("utf-8"))
    doc.update(status="done", stats={"images_found": 3, "matches": 1})
    (folder / "matches.json").write_text(json.dumps(doc), "utf-8")
    with make_client(tmp_path, PicFake()) as c:
        assert [r["id"] for r in c.get("/api/history").json()] == [folder.name]
        assert c.get(f"/api/history/{folder.name}").json()["stats"] == {"images_found": 3, "matches": 1}
        assert c.get(f"/api/history/{folder.name}/zip").status_code == 200


def test_the_wire_shape_of_the_events(tmp_path):
    async def main():
        run = RunManager(settings(tmp_path), PicFake(), None).create(
            RunOptions(url="", folder=str(photos(tmp_path, red=RED)), tags=[dict(TAG, threshold=0.7)]))
        q = run.subscribe()
        await asyncio.wait_for(run.wait(), 20)
        return [q.get_nowait() for _ in range(q.qsize())]

    events = asyncio.run(main())
    assert {frozenset(e) for e in events if e["type"] == "stats"} == {
        frozenset({"type", "stats", "current_page", "progress"})}
    assert {frozenset(e) for e in events if e["type"] == "status"} == {
        frozenset({"type", "status", "message", "paused_by"})}
    assert events[-1]["type"] == "stats" and events[-2]["type"] == "status"  # the page closes the stream on the status


def test_a_foreign_host_does_not_get_the_messages(tmp_path):
    with make_client(tmp_path, PicFake()) as c:
        assert c.get("/api/runs", headers={"host": "evil.example"}).status_code == 403
