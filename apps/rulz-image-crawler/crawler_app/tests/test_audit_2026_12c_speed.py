"""Speed audit of 2026-12, second round: pictures fingerprinted or waited for one after another, and lists
looked at item by item. Each test counts the work (never the time) and checks the result."""

from __future__ import annotations

import asyncio
import io
import json
import random
import re
import threading
import zipfile
from pathlib import Path

from review_support import GREEN, RED, TAG, YELLOW, PicFake, make_client, photos, run_folder, settings

from crawler_app import neardup, runs, seen
from crawler_app.crawler import ImageCandidate, PageResult, Robots
from crawler_app.fetcher import FetchLine, HostGate
from crawler_app.neardup import Fingerprint, NearDupIndex, near
from crawler_app.storage import RunStorage, joined
from crawler_app.urls import parse_srcset

# ---- folder scans ----------------------------------------------------------------------------------------------------


def _many(tmp_path, count=8):
    rnd = random.Random(3)
    return photos(tmp_path, **{f"p{n:02d}": tuple(rnd.randrange(256) for _ in range(3)) for n in range(count)})


def test_a_folder_scan_fingerprints_several_pictures_at_once(tmp_path, monkeypatch):
    real, together = runs.fingerprint, threading.Barrier(runs.READ_AHEAD)

    def fingerprint(data):
        together.wait(20)  # passes only when READ_AHEAD of them are being made at the same time
        return real(data)

    monkeypatch.setattr(runs, "fingerprint", fingerprint)
    run = run_folder(tmp_path, PicFake(), _many(tmp_path, 2 * runs.READ_AHEAD), near_duplicates="strict")
    assert run.status == "done" and not together.broken
    assert run.stats["images_fetched"] == 2 * runs.READ_AHEAD


def _counted(monkeypatch):
    made, real = [], runs.fingerprint
    monkeypatch.setattr(runs, "fingerprint", lambda data: (made.append(1), real(data))[1])
    return made


def test_big_pictures_are_fingerprinted_one_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "AHEAD_MAX_MP", 0.0)
    now, most, real, lock = [0], [0], runs.fingerprint, threading.Lock()

    def fingerprint(data):
        with lock:
            now[0] += 1
            most[0] = max(most[0], now[0])
        try:
            return real(data)
        finally:
            with lock:
                now[0] -= 1

    monkeypatch.setattr(runs, "fingerprint", fingerprint)
    run = run_folder(tmp_path, PicFake(), _many(tmp_path), near_duplicates="strict")
    assert run.stats["images_fetched"] == 8 and most[0] == 1


def test_a_scan_with_a_tiny_byte_budget_still_ends_and_gives_every_share_back(tmp_path, monkeypatch):
    """A picture ahead of its turn never waits for a share that the picture before it needs."""
    made, held, real_init = _counted(monkeypatch), [], runs.Run.__init__

    def init(self, *a, **kw):
        real_init(self, *a, **kw)
        self._budget = runs.ByteBudget(1)  # one picture at a time, whatever its size
        held.append(self._budget)

    monkeypatch.setattr(runs.Run, "__init__", init)
    run = run_folder(tmp_path, PicFake(), _many(tmp_path), near_duplicates="strict")
    assert run.stats["images_fetched"] == 8 and len(made) == 8
    assert held[0].free == held[0].total == 1


def test_only_pictures_that_need_a_fingerprint_get_one(tmp_path, monkeypatch):
    made = _counted(monkeypatch)
    src = photos(tmp_path, a=RED, b=GREEN, c=YELLOW)
    assert run_folder(tmp_path, PicFake(), src, near_duplicates="off").stats["images_fetched"] == 3 and not made
    run = run_folder(tmp_path, PicFake(), src, near_duplicates="strict", min_megapixels=50.0)
    assert run.stats["too_small_mp"] == 3 and not made
    run_folder(tmp_path, PicFake(), src, near_duplicates="strict")
    assert len(made) == 3  # once each: not again when the picture's turn comes


# ---- lookups -----------------------------------------------------------------------------------------------------------


def test_near_copies_are_compared_in_full_only_when_their_hashes_are_close(monkeypatch):
    rnd = random.Random(5)
    index, compared = NearDupIndex("strict"), []
    monkeypatch.setattr(neardup, "near", lambda *a: (compared.append(1), near(*a))[1])
    prints = [Fingerprint(rnd.getrandbits(64), 400, 300) for _ in range(300)]
    for n, fp in enumerate(prints):
        index.check(f"{n}", fp)
    assert len(compared) < 5  # was 44,850
    index.failed("7")
    assert index.check("7 again", prints[7])[0] == "new"
    assert set(index._hashes) == set(index._items) and all(index._items[k].fp.hash == h for k, h in index._hashes.items())


def _old_srcset_urls(s):
    """The addresses of a srcset as the loop over its characters found them."""
    out, i, n = [], 0, len(s)
    while i < n:
        while i < n and (s[i].isspace() or s[i] == ","):
            i += 1
        start = i
        while i < n and not s[i].isspace():
            i += 1
        url = s[start:i]
        if url.endswith(","):
            url = url.rstrip(",")
        else:
            end = s.find(",", i)
            i = (n if end == -1 else end) + 1
        if url:
            out.append(url)
    return out


def test_srcset_addresses_are_split_where_they_were():
    rnd = random.Random(11)
    parts = ["a.jpg", "b,c.jpg", ",", ", ", " ", "\n", "\t", "\xa0", "\u2003", "\x1c", "\x85", "2x", "300w", "(", ")", "data:image/png;base64,AA=="]
    for _ in range(4000):
        s = "".join(rnd.choice(parts) for _ in range(rnd.randrange(12)))
        assert [u for u, _ in parse_srcset(s)] == _old_srcset_urls(s), repr(s)
    assert all(bool(re.match(r"\s", chr(c))) == chr(c).isspace() for c in range(0x110000))


def test_reading_a_search_back_lists_its_folder_once(tmp_path, monkeypatch):
    names = [f"{n:03d}.jpg" for n in range(50)]
    for name in names[:-1]:
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / names[0]).unlink()
    (tmp_path / names[0]).mkdir()  # a folder is not a picture
    entries = [{"file": n, "sha256": n, "confidence": 0.9} for n in names]
    (tmp_path / "matches.json").write_text(json.dumps({"tags": [], "matches": entries}), "utf-8")
    looked, real = [], Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda self, *a, **k: (looked.append(self.name), real(self, *a, **k))[1])
    st = RunStorage.load(tmp_path)
    assert [e["file"] for e in st.entries] == names[1:-1]
    assert not set(looked) & set(names[1:-1])  # only what the listing does not hold is looked for by itself


def test_the_seen_list_is_measured_as_a_whole_and_cut_where_it_was(monkeypatch):
    urls, shas = [f"https://e.com/{n}/\u00e9\ud83d.jpg" for n in range(40)], ["ab" * 32, "cd" * 32]
    size = lambda items: sum(len(seen.json_bytes(i)) + 2 for i in items)  # noqa: E731
    for few in (shas, []):
        for keep in (0, 1, 39, 40):
            for spare in (0, 1):
                monkeypatch.setattr(seen, "WRITE_BUDGET_BYTES", 64 + size(few) + size(urls[:keep]) + spare)
                assert seen._fit(urls, few) == urls[:keep]
    measured, real = [], seen.json_bytes
    monkeypatch.setattr(seen, "json_bytes", lambda d: (measured.append(1), real(d))[1])
    monkeypatch.setattr(seen, "WRITE_BUDGET_BYTES", 10**6)
    assert seen._fit(urls, shas) == urls and len(measured) == 2


# ---- downloads ---------------------------------------------------------------------------------------------------------


def _cand(host, n, *more, guesses=0):
    urls = [f"https://{host}/{n}.jpg", *more]
    return ImageCandidate(urls[0], "https://page.test/", fallbacks=tuple(urls[1:]), guesses=guesses)


def test_a_slow_picture_host_does_not_keep_every_download_worker(tmp_path, monkeypatch):
    """Ten pictures of a host that does not answer, mixed with twenty of one that does."""
    fetched, now, most, dead = [], {}, {}, asyncio.Event()

    async def fetch(context, cand, *a, **kw):
        host = cand.url.split("/")[2]
        now[host] = now.get(host, 0) + 1
        most[host] = max(most.get(host, 0), now[host])
        if host == "dead.test":
            await dead.wait()
        await asyncio.sleep(0)
        now[host] -= 1
        fetched.append(cand.url)
        if len([u for u in fetched if "ok.test" in u]) == 20:
            dead.set()  # only now: with every worker stuck this is never reached
        raise runs.FetchError("no picture")

    monkeypatch.setattr(runs, "fetch_image", fetch)

    async def go():
        run = runs.Run("t1", runs.RunOptions(url="https://page.test/", tags=[TAG]), settings(tmp_path), None, None)
        line, out = runs.FetchLine(200, run._gate), asyncio.Queue()
        cands = [c for n in range(10) for c in (_cand("dead.test", n), _cand("ok.test", 2 * n), _cand("ok.test", 2 * n + 1))]
        for c in [*cands, None]:
            await line.put(c)
        await asyncio.wait_for(run._fetch_stage(line, out), 20)
        assert out.get_nowait() is None and out.empty()
        return cands

    cands = asyncio.run(go())
    assert sorted(fetched) == sorted(c.url for c in cands)  # each once, none lost
    assert most == {"dead.test": 2, "ok.test": 2}


def test_the_download_line_holds_back_a_host_and_nothing_else():
    async def go():
        gate = HostGate()
        line = FetchLine(3, gate)
        gate.limited("held.test", 0.3, hold=True)
        for c in (_cand("held.test", 1), _cand("a.test", 1), _cand("a.test", 2)):
            await line.put(c)
        full = asyncio.ensure_future(line.put(_cand("a.test", 3)))
        await asyncio.sleep(0)
        assert not full.done()  # three are waiting already
        assert [(await line.get())[1].url[-14:] for _ in range(2)] == ["//a.test/1.jpg", "//a.test/2.jpg"]
        await full
        # a.test has its two, held.test waits: whichever comes first
        third = asyncio.ensure_future(line.get())
        await asyncio.sleep(0.02)
        assert not third.done()
        line.done("a.test")
        assert (await asyncio.wait_for(third, 5))[1].url.endswith("a.test/3.jpg")
        await line.put(None)
        assert (await asyncio.wait_for(line.get(), 5))[0] == "held.test"  # its hold ended: no one had to say so
        assert await line.get() is None and await line.get() is None

    asyncio.run(go())


def test_a_guess_that_is_left_out_does_not_make_its_picture_wait():
    """A host that asked to slow down on guesses: the picture starts with the page's copy, on another host."""
    async def go():
        gate = HostGate()
        line = FetchLine(9, gate)
        cand = _cand("big.test", 1, "https://cdn.test/1.jpg", guesses=1)
        await line.put(cand)
        gate.limited("big.test", 60)
        assert await line.get() == ("cdn.test", cand)
        await line.put(ImageCandidate("https://[bad/x.jpg", "https://page.test/"))
        assert (await line.get())[0] == ""

    asyncio.run(go())


def test_the_robots_txt_of_several_picture_hosts_are_asked_for_together():
    class Answer:
        ok, status = True, 200

        async def body(self):
            return b"User-agent: *\nDisallow: /no"

        async def dispose(self):
            pass

    class Request:
        asked: list = []
        all_asked = asyncio.Event()

        async def get(self, url, **kw):
            self.asked.append(url)
            if len(self.asked) == 5:
                self.all_asked.set()
            await asyncio.wait_for(self.all_asked.wait(), 5)  # answered only once all five are asked
            return Answer()

    class Context:
        request = Request()

    async def go():
        robots = Robots(Context(), 5)
        await robots.ask_ahead([f"https://h{n % 5}.test/{n}.jpg" for n in range(20)] + ["https://[bad/x"])
        assert sorted(Request.asked) == [f"https://h{n}.test/robots.txt" for n in range(5)]
        assert await robots.allowed("https://h1.test/yes") and not await robots.allowed("https://h1.test/no")
        assert len(Request.asked) == 5

    asyncio.run(go())


def test_a_host_that_does_not_give_its_robots_txt_holds_up_only_its_own_pictures(tmp_path, monkeypatch):
    asked, dead = [], asyncio.Event()

    async def load(self, origin):
        if origin not in self._parsers:
            asked.append(origin)
            if "dead" in origin:
                await dead.wait()
            self._parsers[origin] = None
        return self._parsers[origin]

    async def load_page(context, url, *a, **kw):
        cands = [_cand("ok.test", n) for n in range(5)] + [_cand("dead.test", 1), _cand("never.test", 1)]
        return PageResult("https://page.test/", cands, [])

    monkeypatch.setattr(Robots, "_load", load)
    monkeypatch.setattr(runs, "load_page", load_page)

    async def go():
        opts = runs.RunOptions(url="https://page.test/", tags=[TAG], respect_robots=True, max_pages=1, max_images=6)
        run = runs.Run("t1", opts, settings(tmp_path), None, None)
        line = FetchLine(200, run._gate)
        crawl = asyncio.ensure_future(run._crawl(line))
        first = [(await asyncio.wait_for(line.get(), 5))[1].url for _ in range(2)]
        assert first == ["https://ok.test/0.jpg", "https://ok.test/1.jpg"] and not dead.is_set()
        dead.set()
        await asyncio.wait_for(crawl, 5)
        assert run.stats["images_found"] == 6
        assert "https://never.test" not in asked  # past Max images: none of this search's business

    asyncio.run(go())


def test_a_cancel_always_ends_who_waits_in_the_download_line():
    """At whatever moment it comes, also as a wait ends (Python 3.11's wait_for would swallow it there)."""
    async def go(steps):
        gate = HostGate()
        line = FetchLine(9, gate)
        gate.limited("held.test", 60, hold=True)
        await line.put(_cand("held.test", 1))
        waiting = [asyncio.ensure_future(line.get()) for _ in range(3)]
        await asyncio.sleep(0.01)
        await line.put(_cand("held.test", 2))
        for _ in range(steps):
            await asyncio.sleep(0)
        for w in waiting:
            w.cancel()
        done, still = await asyncio.wait(waiting, timeout=2)
        for w in still:
            w.cancel()
        assert not still and all(w.cancelled() for w in done)

    for steps in range(8):
        asyncio.run(go(steps))


# ---- zip downloads -----------------------------------------------------------------------------------------------------


def test_a_zip_is_sent_in_large_pieces_that_hold_the_same_bytes():
    rnd = random.Random(2)
    for sizes in ([], [5], [5, 5], [rnd.randrange(300) for _ in range(500)], [5, 5000, 1, 1]):
        chunks = [rnd.randbytes(n) for n in sizes]
        sent = list(joined(iter(chunks), 1000))
        assert b"".join(sent) == b"".join(chunks)
        assert sent[:1] == chunks[:1]  # the download starts at once
        assert all(len(c) >= 1000 for c in sent[1:-1])
        assert len(sent) <= 2 + sum(sizes) // 1000


def test_the_downloaded_zip_is_whole(tmp_path):
    fake = PicFake()
    run = run_folder(tmp_path, fake, photos(tmp_path, a=RED, b=RED, c=GREEN), near_duplicates="off")
    with make_client(tmp_path, fake) as c:
        got = c.get(f"/api/history/{run.storage.folder.name}/zip")
    assert got.status_code == 200
    with zipfile.ZipFile(io.BytesIO(got.content)) as zf:
        assert zf.testzip() is None
        assert set(zf.namelist()) == {e["file"] for e in run.storage.entries} | {"matches.json"}
