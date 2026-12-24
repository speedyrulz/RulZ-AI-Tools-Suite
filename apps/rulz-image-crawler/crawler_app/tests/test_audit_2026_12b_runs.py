"""Audit of December 2026, second part: what a run records as seen, copies of a picture that failed, folder re-runs,
the end message, the export's dates, linked originals and placeholder originals. No browser, GPU or network."""

from __future__ import annotations

import asyncio
import errno
import io
import os
import types
import zipfile

import pytest
from PIL import Image
from review_support import BLUE, RED, TAG, TEAL, PicFake, photos, png, run_folder, settings, sha_of, write_pic

import crawler_app.runs as runs_mod
from crawler_app.crawler import ImageCandidate, PageResult
from crawler_app.review import iter_export_zip
from crawler_app.runs import DISK_FULL_MESSAGE, SIGNED_OUT_MESSAGE, Run, RunOptions
from crawler_app.seen import load_seen

SITE = "https://s.example/"


class Resp:
    def __init__(self, status, data=b"", ctype="image/png"):
        self.status, self.data, self.headers = status, data, {"content-type": ctype}

    async def body(self):
        return self.data

    async def dispose(self):
        pass


class Web:
    """A browser whose pictures come from `files` (address -> bytes, or a status); it counts what is asked for."""

    def __init__(self, files):
        self.files, self.asked = files, []
        self.hold: asyncio.Event | None = None
        self.request = self

    async def new_context(self, **kw):
        return self

    async def add_init_script(self, script):
        pass

    def on(self, event, handler):
        pass

    async def close(self):
        pass

    async def get(self, url, **kw):
        self.asked.append(url)
        if self.hold is not None:
            await self.hold.wait()
        got = self.files.get(url, 404)
        return Resp(got) if isinstance(got, int) else Resp(200, got)


def _pages(monkeypatch, *pages):
    """The site: a list of candidates per page, each page linking to the next."""
    async def load_page(context, url, *a, **kw):
        n = 0 if url == SITE else int(url.rsplit("p", 1)[1])
        return PageResult(url, list(pages[n]), [f"{SITE}p{n + 1}"] if n + 1 < len(pages) else [])

    monkeypatch.setattr(runs_mod, "load_page", load_page)


def _opts(**kw):
    return RunOptions(**{"url": SITE, "tags": [dict(TAG, threshold=0.7)], "page_delay_s": 0.0, **kw})


def _run(tmp_path, web, svc=None, during=None, app=None, **kw):
    run = Run("w1", _opts(**kw), settings(tmp_path, **(app or {})), svc or PicFake(), web)

    async def go():
        run.start()
        if during is not None:
            await asyncio.wait_for(during(run), 20)
        await asyncio.wait_for(run.wait(), 20)

    asyncio.run(go())
    return run


async def _until(pred):
    while not pred():
        await asyncio.sleep(0.01)


def _cand(name):
    return ImageCandidate(SITE + name, SITE)


def _again(tmp_path, web, first, **kw):
    return _run(tmp_path, web, skip_seen_from=first.storage.folder.name, **kw)


# ---- F7, F16: only what was finished with is seen -----------------------------------------------------------------


def test_failed_downloads_are_retried_by_new_images_only_and_definite_ones_are_not(tmp_path, monkeypatch):
    _pages(monkeypatch, [_cand("busy.png"), _cand("gone.png"), _cand("page.png"), _cand("ok.png")])
    web = Web({SITE + "busy.png": 503, SITE + "page.png": b"<html>", SITE + "ok.png": png(BLUE)})
    first = _run(tmp_path, web)
    assert first.stats["fetch_errors"] == 3
    assert load_seen(first.storage.folder) == ({SITE + n for n in ("gone.png", "page.png", "ok.png")}, {sha_of(BLUE)})
    web.files[SITE + "busy.png"] = png(RED)
    web.asked.clear()
    second = _again(tmp_path, web, first)
    assert web.asked == [SITE + "busy.png"] and len(second.matches) == 1 and second.stats["seen_before"] == 3
    third = _again(tmp_path, web, second)
    assert third.stats["seen_before"] == 4 and third.stats["images_found"] == 0


def test_pictures_queued_or_downloading_at_a_cancel_are_not_seen(tmp_path, monkeypatch):
    names = [f"{i}.png" for i in range(30)]
    _pages(monkeypatch, [_cand(n) for n in names])
    web = Web({SITE + n: png(RED, (200 + i, 150)) for i, n in enumerate(names)})

    async def during(run):
        web.hold = asyncio.Event()
        await _until(lambda: web.asked and run.stats["images_found"] == 30)
        run.cancel()

    first = _run(tmp_path, web, during=during)
    assert first.status == "cancelled" and load_seen(first.storage.folder) == (set(), set())
    web.hold = None
    assert len(_again(tmp_path, web, first).matches) == 30


def test_pictures_with_the_model_at_a_cancel_or_failed_by_it_are_not_seen(tmp_path, monkeypatch):
    _pages(monkeypatch, [_cand("a.png"), _cand("b.png")])
    web = Web({SITE + "a.png": png(RED), SITE + "b.png": png(BLUE)})
    svc = PicFake()

    async def during(run):
        svc.gate = asyncio.Event()
        await _until(lambda: run.stats["images_fetched"] == 2)
        run.cancel()

    assert load_seen(_run(tmp_path, web, svc, during).storage.folder) == (set(), set())
    web.files[SITE + "a.png"] = png((1, 2, 3))  # the model errors on it
    failed = _run(tmp_path, web)
    assert failed.stats["errors"] == 1
    assert load_seen(failed.storage.folder) == ({SITE + "b.png"}, {sha_of(BLUE)})


def test_a_save_that_ends_after_the_cancel_is_seen(tmp_path, monkeypatch):
    import threading

    _pages(monkeypatch, [_cand("a.png")])
    started, go_on = threading.Event(), threading.Event()
    real = runs_mod.RunStorage.save_match

    def slow(self, *a, **kw):
        started.set()
        go_on.wait(10)
        return real(self, *a, **kw)

    monkeypatch.setattr(runs_mod.RunStorage, "save_match", slow)

    async def during(run):
        await _until(started.is_set)
        run.cancel()
        await asyncio.sleep(0.05)
        go_on.set()

    run = _run(tmp_path, Web({SITE + "a.png": png(RED)}), during=during)
    assert run.status == "cancelled" and len(run.matches) == 1
    assert load_seen(run.storage.folder) == ({SITE + "a.png"}, {sha_of(RED)})


@pytest.mark.parametrize("near", ["off", "strict"])
def test_an_identical_copy_shares_the_outcome_of_the_one_with_the_model(tmp_path, monkeypatch, near):
    _pages(monkeypatch, [_cand("a.png"), _cand("b.png")])
    web = Web({SITE + "a.png": png(RED), SITE + "b.png": png(RED)})

    def run_it(cancel):
        svc = PicFake()

        async def during(run):
            svc.gate = asyncio.Event()
            await _until(lambda: run.stats["duplicates"] == 1)
            run.cancel() if cancel else svc.gate.set()

        return load_seen(_run(tmp_path, web, svc, during, near_duplicates=near).storage.folder)

    assert run_it(cancel=True) == (set(), set())
    assert run_it(cancel=False) == ({SITE + "a.png", SITE + "b.png"}, {sha_of(RED)})


# ---- F20: copies of a picture that failed --------------------------------------------------------------------------


class Flaky(PicFake):
    """The model fails its first `fails` calls for a red picture."""

    def __init__(self, fails):
        super().__init__()
        self.fails, self.red_calls = fails, 0

    async def classify(self, images, tags, threshold=None):
        out = await super().classify(images, tags, threshold)
        for img in images:
            if img.id in (sha_of(RED), PHOTO_SHA):
                self.red_calls += 1
                if self.red_calls <= self.fails:
                    out[img.id] = {"status": "error", "message": "a passing problem"}
        return out


def _photo(size):
    """A red picture with enough detail for a fingerprint."""
    im = Image.new("RGB", (16, 8))
    im.putdata([(255 if (x * 7 + y * 5) % 3 else 160, 0, 0) for y in range(8) for x in range(16)])
    buf = io.BytesIO()
    im.resize(size, Image.Resampling.NEAREST).save(buf, "PNG")
    return buf.getvalue()


PHOTO = _photo((640, 320))
PHOTO_SHA = __import__("hashlib").sha256(PHOTO).hexdigest()


def test_a_copy_found_after_the_failure_is_checked(tmp_path):
    src = tmp_path / "photos"
    write_pic(src, "a", RED)
    for i in range(30):
        write_pic(src, f"b{i:02d}", (0, i, 255))
    write_pic(src, "z", RED)
    svc = Flaky(1)
    run = run_folder(tmp_path, svc, src)
    assert run.stats["errors"] == 1 and svc.red_calls == 2 and len(run.matches) == 1
    assert run.stats["duplicates"] == 0 and sha_of(RED) in load_seen(run.storage.folder)[1]


@pytest.mark.parametrize("near", ["off", "strict"])
@pytest.mark.parametrize("fails", [1, 99])
def test_a_copy_found_while_the_first_is_pending_is_tried_once_more(tmp_path, monkeypatch, near, fails):
    names = [f"{i}.png" for i in range(6)]
    _pages(monkeypatch, [_cand(n) for n in names])
    svc = Flaky(fails)

    async def during(run):
        svc.gate = asyncio.Event()
        await _until(lambda: run.stats["duplicates"] == 5)
        svc.gate.set()

    # a byte budget smaller than the picture, and one model slot: the second try must not wait for either
    web = Web({SITE + n: PHOTO for n in names})
    run = _run(tmp_path, web, svc, during, near_duplicates=near, app={"max_inflight_mb": 0, "classify_in_flight": 1})
    assert run.status == "done" and svc.red_calls == 2
    urls, shas = load_seen(run.storage.folder)
    if fails == 1:
        assert len(run.matches) == 1 and run.stats["errors"] == 1 and shas == {PHOTO_SHA} and len(urls) == 6
        assert run.stats["duplicates"] == 4 and run.stats["images_fetched"] == 2
    else:  # the same bytes always fail: tried twice, not six times, and left for the next run
        assert run.matches == [] and run.stats["errors"] == 2 and (urls, shas) == (set(), set())
    assert run._budget.free == run._budget.total and not run._budget._waiters


def test_bytes_that_always_fail_are_tried_twice_when_the_copies_come_later(tmp_path):
    src = tmp_path / "photos"
    for i in range(5):
        write_pic(src, f"{i}0-red", RED)
        for k in range(20):
            write_pic(src, f"{i}1-{k:02d}", (0, 20 * i + k, 255))
    svc = Flaky(99)
    run = run_folder(tmp_path, svc, src)
    assert svc.red_calls == 2 and run.stats["duplicates"] == 3
    assert sha_of(RED) not in load_seen(run.storage.folder)[1]


def test_a_smaller_copy_keeps_waiting_while_the_identical_one_is_tried(tmp_path, monkeypatch):
    """Near-duplicates on: the resized copy waits for the large one's second try too, and is then skipped."""
    _pages(monkeypatch, [_cand("a.png"), _cand("same.png"), _cand("small.png")])
    svc = Flaky(1)

    async def during(run):
        svc.gate = asyncio.Event()
        await _until(lambda: run.stats["images_fetched"] == 2 and run.stats["duplicates"] == 1)
        await asyncio.sleep(0.2)
        svc.gate.set()

    web = Web({SITE + "a.png": PHOTO, SITE + "same.png": PHOTO, SITE + "small.png": _photo((320, 160))})
    run = _run(tmp_path, web, svc, during, near_duplicates="strict", app={"fetch_concurrency": 1})
    assert run.stats["near_duplicates"] == 1 and svc.red_calls == 2
    assert [m["sha256"] for m in run.matches] == [PHOTO_SHA]
    assert len(load_seen(run.storage.folder)[0]) == 3


def test_a_copy_is_saved_when_saving_the_first_failed(tmp_path, monkeypatch):
    src = tmp_path / "photos"
    write_pic(src, "a", RED)
    write_pic(src, "b", RED)
    real = runs_mod.RunStorage.save_match

    def save(self, img, *a, **kw):
        if img.url.endswith("a.png"):
            raise OSError(errno.EINVAL, "a name that cannot be written")
        return real(self, img, *a, **kw)

    monkeypatch.setattr(runs_mod.RunStorage, "save_match", save)
    run = run_folder(tmp_path, PicFake(), src)
    assert [m["url"] for m in run.matches] == [str(src / "b.png")] and run.stats["errors"] == 1
    assert (run.storage.folder / run.matches[0]["file"]).read_bytes() == png(RED)


# ---- F17: folder re-runs ------------------------------------------------------------------------------------------


def test_a_folder_re_run_gets_past_the_first_max_images_files(tmp_path):
    src = tmp_path / "photos"
    for i in range(9):
        write_pic(src, f"{i}", (0, i, 255))
    write_pic(src, "0-copy", (0, 0, 255))  # a second copy of a seen one takes no place either
    svc, name, got = PicFake(), None, []
    for _ in range(4):
        run = run_folder(tmp_path, svc, src, max_images=4, skip_seen_from=name)
        name = run.storage.folder.name
        got.append((run.stats["images_found"], run.stats["classified"], run.stats["seen_before"], run.message))
    assert got == [(4, 3, 0, ""), (4, 4, 3, ""), (2, 2, 7, ""), (0, 0, 9, "")]
    assert len(set(svc.seen)) == 9


# ---- F18: the end message -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("message", ["Paused.", DISK_FULL_MESSAGE])
def test_a_run_that_ends_while_paused_does_not_end_with_the_pause_text(tmp_path, message):
    src = photos(tmp_path, blue=BLUE)
    svc = PicFake()

    async def during(run):
        svc.gate = asyncio.Event()
        await _until(lambda: run.stats["images_fetched"] == 1)
        await asyncio.sleep(0.05)  # the call is with the model
        run.pause(message)
        svc.gate.set()

    run = _run(tmp_path, None, svc, during, url="", folder=str(src))
    assert (run.status, run.message, run.storage.meta["message"]) == ("done", "", "")


def test_the_signed_out_message_outlives_a_pause(tmp_path, monkeypatch):
    svc, loads = PicFake(), []

    async def load_page(context, url, *a, **kw):
        loads.append(url)
        if url == SITE:
            return PageResult(url, [_cand("a.png")], [f"{SITE}p{i}" for i in range(1, 6)])
        return PageResult(SITE + "login", [], [])

    monkeypatch.setattr(runs_mod, "load_page", load_page)

    async def signed_in(self):
        return {"cookies": [], "origins": []}

    async def nothing(self):
        pass

    monkeypatch.setattr(Run, "_signin_state", signed_in)
    monkeypatch.setattr(Run, "_install_guard", nothing)

    async def fetch_image(context, cand, *a, **kw):
        return runs_mod.check_image_bytes(cand.url, cand.page, png(BLUE), 10**7)

    monkeypatch.setattr(runs_mod, "fetch_image", fetch_image)

    async def during(run):
        svc.gate = asyncio.Event()
        await _until(lambda: len(loads) == 4 and run.current_page is None and run.stats["images_fetched"] == 1)
        run.pause()
        run.resume()
        svc.gate.set()

    run = _run(tmp_path, Web({}), svc, during, use_signin=True)
    assert (run.status, run.message) == ("done", SIGNED_OUT_MESSAGE)


# ---- F19: the export ----------------------------------------------------------------------------------------------


def test_the_export_takes_a_picture_dated_before_1980(tmp_path):
    old = write_pic(tmp_path, "old", RED)
    os.utime(old, (86400, 86400))  # 2 January 1970
    data = b"".join(iter_export_zip({"images": {}}, [("nm_old.png", old)]))
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        assert zf.testzip() is None and zf.read("nm_old.png") == png(RED)


# ---- F9: linked originals behind one shared picture ---------------------------------------------------------------


def _linked(shown, full):
    return ImageCandidate(SITE + full, SITE, None, (SITE + shown,), 1, SITE + full)


def test_links_behind_one_shared_picture_are_followed_on_every_page(tmp_path, monkeypatch):
    pages = [[_linked("spacer.gif", "a.png")], [_linked("spacer.gif", "b.png"), _linked("spacer.gif", "a.png")]]
    web = Web({SITE + "a.png": png(RED), SITE + "b.png": png(RED, (201, 150)), SITE + "c.png": png(RED, (202, 150))})
    _pages(monkeypatch, *pages)
    first = _run(tmp_path, web)
    assert sorted(web.asked) == [SITE + "a.png", SITE + "b.png"] and len(first.matches) == 2
    # "New images only": the spacer is known, c.png behind it is not
    pages[1].append(_linked("spacer.gif", "c.png"))
    _pages(monkeypatch, *pages)
    web.asked.clear()
    second = _again(tmp_path, web, first)
    assert web.asked == [SITE + "c.png"] and len(second.matches) == 1
    web.asked.clear()
    third = _again(tmp_path, web, second)
    assert web.asked == [] and third.stats["images_found"] == 0


def test_a_link_followed_alone_does_not_hide_a_thumbnail_on_a_later_page(tmp_path, monkeypatch):
    def alone(name):
        return ImageCandidate(SITE + name, SITE, linked=SITE + name)

    web = Web({SITE + "File:b.png": b"<html>", SITE + "t/b.png": png(RED)})
    _pages(monkeypatch, [alone("File:b.png")], [alone("File:b.png"), _linked("t/b.png", "File:b.png")])
    run = _run(tmp_path, web)
    assert [m["url"] for m in run.matches] == [SITE + "t/b.png"] and run.stats["images_found"] == 2


# ---- F4: one "not available" picture for every guessed original ----------------------------------------------------


def test_the_same_bytes_from_another_guessed_address_make_way_for_the_pages_own_copy(tmp_path, monkeypatch):
    widths = {"a": 200, "b": 201, "c": 202}
    _pages(monkeypatch, [ImageCandidate(f"{SITE}{n}.png", SITE, None, (f"{SITE}{n}.png?w=640",), 1) for n in widths])
    web = Web({f"{SITE}{n}.png?w=640": png(RED, (w, 150)) for n, w in widths.items()} | {f"{SITE}{n}.png": png(TEAL) for n in widths})
    run = _run(tmp_path, web)
    assert len(run.matches) == 2 and run.stats["duplicates"] == 0  # the first one's own copy is not known to be needed
    assert all(m["url"].endswith("?w=640") for m in run.matches)


def test_a_placeholder_an_earlier_search_met_makes_way_too(tmp_path, monkeypatch):
    def resized(n):
        return ImageCandidate(f"{SITE}{n}.png", SITE, None, (f"{SITE}{n}.png?w=640",), 1)

    web = Web({SITE + "a.png": png(TEAL), SITE + "b.png": png(TEAL), SITE + "b.png?w=640": png(RED)})
    _pages(monkeypatch, [resized("a")])
    first = _run(tmp_path, web)
    _pages(monkeypatch, [resized("a"), resized("b")])
    second = _again(tmp_path, web, first)
    assert [m["url"] for m in second.matches] == [SITE + "b.png?w=640"]


def test_the_repeat_check_is_per_content_and_address(tmp_path):
    run = Run("r1", _opts(), settings(tmp_path), PicFake(), types.SimpleNamespace())
    assert [run._repeated("x", "1"), run._repeated("x", "1"), run._repeated("x", "2"), run._repeated("y", "2")] == [
        False, False, True, False]
