"""1.11.0 feature 3: the near-duplicate filter (dHash + aspect ratio), its run index, and how saved copies
of one picture stand in for each other."""

from __future__ import annotations

import asyncio
import io
import json
import random
import zipfile

from fastapi.testclient import TestClient
from image_detection import Tag
from PIL import Image, ImageDraw

from crawler_app.config import AppSettings
from crawler_app.fetcher import check_image_bytes
from crawler_app.neardup import MAX_DISTANCE, NearDupIndex, distance, fingerprint
from crawler_app.runs import Run, RunOptions
from crawler_app.server import create_app
from crawler_app.storage import RunStorage

LOCAL = "http://127.0.0.1:8000"


def photo(seed: int, size=(1200, 900)) -> Image.Image:
    """A busy, photo-like picture: a gradient with random shapes; the same seed is the same picture."""
    rnd = random.Random(seed)
    w, h = 400, 300
    im = Image.linear_gradient("L").resize((w, h)).convert("RGB")
    d = ImageDraw.Draw(im)
    for _ in range(40):
        x, y = rnd.randrange(w), rnd.randrange(h)
        r = rnd.randrange(10, 70)
        d.ellipse((x - r, y - r, x + r, y + r), fill=tuple(rnd.randrange(256) for _ in range(3)))
    return im.resize(size, Image.Resampling.LANCZOS)


def encode(im: Image.Image, fmt="JPEG", **kw) -> bytes:
    buf = io.BytesIO()
    im.save(buf, fmt, **kw)
    return buf.getvalue()


# ---- the fingerprint ---------------------------------------------------------------------------


def test_a_resized_or_recompressed_copy_is_a_near_duplicate():
    big = photo(1)
    a = fingerprint(encode(big, quality=95))
    for copy in (encode(big.resize((600, 450)), quality=60), encode(big.resize((300, 225)), "WEBP", quality=50),
                 encode(big.resize((800, 600)), "PNG")):
        b = fingerprint(copy)
        assert a is not None and b is not None
        assert distance(a.hash, b.hash) <= 4, distance(a.hash, b.hash)
    assert (a.width, a.height) == (1200, 900)


def test_two_different_photos_are_not_near_duplicates():
    for s1, s2 in ((1, 2), (3, 4), (5, 6)):
        a, b = fingerprint(encode(photo(s1))), fingerprint(encode(photo(s2)))
        assert distance(a.hash, b.hash) > 8


def test_flat_pictures_never_group():
    for im in (Image.new("RGB", (800, 600), "white"), Image.new("RGB", (800, 600), (30, 90, 200)),
               Image.linear_gradient("L").rotate(90).resize((800, 600))):  # left-to-right: every bit the same
        assert fingerprint(encode(im)) is None
    idx = NearDupIndex("loose")
    assert idx.check("a", None) == ("new", None, None) and idx.check("b", None) == ("new", None, None) and len(idx) == 0


def test_not_an_image_is_unique_not_an_error():
    assert fingerprint(b"not an image") is None


def test_exif_rotation_is_applied_before_hashing():
    im = photo(7, (900, 1200))  # portrait
    rotated = im.rotate(90, expand=True)  # stored turned 90 degrees anticlockwise (landscape)...
    exif = Image.Exif()
    exif[0x0112] = 6  # ...shown turned 90 degrees clockwise: portrait again
    a, b = fingerprint(encode(im)), fingerprint(encode(rotated, exif=exif.tobytes()))
    assert (b.width, b.height) == (900, 1200) and distance(a.hash, b.hash) <= 4


# ---- the index --------------------------------------------------------------------------------


def test_aspect_ratio_guard():
    big = photo(1)
    idx = NearDupIndex("loose")
    a = fingerprint(encode(big))
    stretched = fingerprint(encode(big.resize((1000, 900))))  # 1.11 vs 1.33
    assert distance(a.hash, stretched.hash) <= 8  # the hash alone would call it a copy
    assert idx.check("a", a)[0] == "new"
    assert idx.check("s", stretched) == ("new", 2, None)  # its own group


def test_a_smaller_later_copy_is_skipped_and_a_larger_one_judged_in_the_same_group():
    big, idx = photo(1), NearDupIndex("strict")
    mid = fingerprint(encode(big.resize((600, 450))))
    small = fingerprint(encode(big.resize((300, 225))))
    large = fingerprint(encode(big))
    assert idx.check("mid", mid) == ("new", 1, None)
    action, _, wait_for = idx.check("small", small)
    assert action == "wait" and not wait_for.is_set()  # smaller, and the mid one is still being judged
    idx.judged("mid")
    assert wait_for.is_set()
    assert idx.check("small", small) == ("skip", None, None)  # the mid one counts now: skipped
    assert idx.check("same", mid) == ("skip", None, None)  # the same size: skipped too
    assert idx.check("large", large) == ("new", 1, None)  # larger: judged, same group
    assert idx.check("other", fingerprint(encode(photo(2)))) == ("new", 2, None)
    assert NearDupIndex("off").check("x", large) == ("new", None, None)


def test_a_failed_copy_leaves_the_index_so_a_later_copy_is_judged():
    big, idx = photo(1), NearDupIndex("strict")
    idx.check("large", fingerprint(encode(big)))
    small = fingerprint(encode(big.resize((300, 225))))
    action, _, wait_for = idx.check("small", small)
    assert action == "wait"
    idx.failed("large")
    assert wait_for.is_set()  # whoever waited is woken...
    assert idx.check("small", small)[0] == "new"  # ...and judged
    idx.settle("small")  # judging ended without a verdict (a cancel): it leaves the index too
    assert len(idx) == 0


def test_grouping_is_not_transitive_in_the_index():
    """A near B and B near C: C joins B's group only because it is near B itself."""
    idx = NearDupIndex("loose")
    base = fingerprint(encode(photo(1)))
    from crawler_app.neardup import Fingerprint
    a = Fingerprint(base.hash, 300, 225)
    b = Fingerprint(base.hash ^ 0b11111, 600, 450)  # 5 bits from a
    c = Fingerprint(base.hash ^ 0b1111111111, 1200, 900)  # 5 bits from b, 10 from a
    assert idx.check("a", a)[:2] == ("new", 1)
    assert idx.check("b", b)[:2] == ("new", 1)
    # c is near b (5 bits), not a (10): the group only says "related"; storage hides pairwise (see below)
    assert idx.check("c", c)[:2] == ("new", 1)


# ---- saving ------------------------------------------------------------------------------------


def _img(name: str, data: bytes):
    return check_image_bytes(f"http://x/{name}.jpg", "http://x/", data, 10**8)


def _res(passed):
    return {"match": passed, "confidence": 0.9 if passed else 0.2, "evidence": "", "passed": passed}


def _save(st, name, data, tags, group, mode="strict"):
    """save_match as a run calls it: with the image's fingerprint and the mode's distance."""
    return st.save_match(_img(name, data), 0.9, "", tags, group, fingerprint(data), MAX_DISTANCE[mode])


def test_a_larger_copy_hides_the_smaller_only_if_it_passed_every_description_the_smaller_did(tmp_path):
    big = photo(1)
    st = RunStorage(tmp_path, {"format": 2})
    small = _save(st, "small", encode(big.resize((300, 225))), {"a": _res(True), "b": _res(False)}, 1)[0]
    # Larger, but it missed "a", which the small one passed: both stay.
    large1, hidden = _save(st, "large1", encode(big.resize((600, 450))), {"a": _res(False), "b": _res(True)}, 1)
    assert hidden == [] and "replaced_by" not in small and "replaced_by" not in large1
    # Larger still and passed everything: both smaller ones are hidden behind it.
    large2, hidden = _save(st, "large2", encode(big), {"a": _res(True), "b": _res(True)}, 1)
    assert sorted(h["file"] for h in hidden) == sorted([small["file"], large1["file"]])
    assert all(h["replaced_by"] == large2["file"] for h in hidden)
    by = {e["file"]: e for e in st.entries_copy()}
    assert by[small["file"]]["replaced_by"] == large2["file"] and by[large1["file"]]["replaced_by"] == large2["file"]
    assert "replaced_by" not in small  # the copies handed out are never changed afterwards
    assert st.visible_count() == 1 == st.visible
    # Another picture is never touched.
    other = _save(st, "other", encode(photo(2, (300, 225))), {"a": _res(True), "b": _res(True)}, 2)[0]
    assert "replaced_by" not in other and st.visible_count() == 2
    # Hidden files stay on disk.
    assert all((tmp_path / e["file"]).is_file() for e in st.entries)


def test_a_smaller_copy_finishing_after_the_larger_is_saved_hidden(tmp_path):
    big = photo(1)
    st = RunStorage(tmp_path, {"format": 2})
    large = _save(st, "large", encode(big), {"a": _res(True)}, 1)[0]
    small, hidden = _save(st, "small", encode(big.resize((300, 225))), {"a": _res(True)}, 1)
    assert hidden == [] and small["replaced_by"] == large["file"] and "replaced_by" not in large
    assert st.visible_count() == 1 and st.is_hidden(small["sha256"])


def test_hiding_needs_the_two_copies_near_each_other_not_just_one_group(tmp_path):
    """Review item 2: A near B and B near C put C in A's group, but C must not hide A when C and A are
    not near-duplicates of each other. Here: a large copy near two small ones in different groups."""
    from crawler_app.neardup import Fingerprint

    st = RunStorage(tmp_path, {"format": 2})
    base = fingerprint(encode(photo(1))).hash

    def save(name, h, size, group):
        data = encode(photo(1, size))
        fp = Fingerprint(h, *size)
        return st.save_match(_img(name, data), 0.9, "", {"a": _res(True)}, group, fp, MAX_DISTANCE["loose"])

    a = save("a", base, (300, 225), 1)[0]  # group 1
    other = save("other", base ^ (0xFFF << 40), (300, 225), 2)[0]  # 12 bits from a: its own group
    # Large and near both "a" (5 bits) and "other" (7 bits), joined to group 1: it hides both, pairwise.
    big, hidden = save("big", base ^ (0b11111 << 40), (1200, 900), 1)
    assert sorted(h["file"] for h in hidden) == sorted([a["file"], other["file"]])
    # A larger copy that is in the group but 10 bits from "big" (beyond loose 8): hides nothing.
    far, hidden = save("far", base ^ 0b1111111111, (2400, 1800), 1)
    assert hidden == [] and "replaced_by" not in far
    assert st.visible_count() == 2


# ---- runs --------------------------------------------------------------------------------------


class Fake:
    """Every textured picture matches; one chosen sha256 errors."""

    def __init__(self, fail: str | None = None):
        self.fail = fail
        self.judged: list[str] = []

    async def health(self):
        return {"model": "fake", "server": "up", "slots_free": 2, "stats": {}}

    async def classify(self, images, tags, threshold=None):
        out = {}
        for img in images:
            self.judged.append(img.id)
            if img.id == self.fail:
                out[img.id] = {"status": "error", "cached": False, "message": "model error"}
            else:
                out[img.id] = {"status": "ok", "cached": False,
                               "tags": {t.id: {"match": True, "confidence": 0.9, "evidence": "yes"} for t in tags}}
        return out


def _scan(tmp_path, files: dict[str, bytes], svc, near="strict") -> Run:
    src = tmp_path / "photos"
    src.mkdir()
    for name, data in files.items():
        (src / name).write_bytes(data)
    opts = RunOptions(url="", folder=str(src), tag_id="pic", rubric="any", threshold=0.5, near_duplicates=near)
    # One image at a time, so the order of the files is the order they are judged in.
    run = Run("n1", opts, AppSettings(output_dir=tmp_path / "out", classify_in_flight=1), svc, browser=None)

    async def go():
        run.start()
        await asyncio.wait_for(run.wait(), 30)

    asyncio.run(go())
    assert run.status == "done", run.message
    return run


def test_folder_scan_skips_a_smaller_later_copy(tmp_path):
    big = photo(1)
    run = _scan(tmp_path, {"a-large.jpg": encode(big), "b-small.jpg": encode(big.resize((400, 300)), quality=70),
                           "c-other.jpg": encode(photo(2))}, Fake())
    assert sorted(m["file"].split("_")[0] for m in run.matches) == ["a-large", "c-other"]
    assert run.stats["near_duplicates"] == 1 and run.stats["classified"] == 2 and run.stats["matches"] == 2


def test_folder_scan_judges_a_larger_later_copy_and_hides_the_smaller(tmp_path):
    big = photo(1)
    run = _scan(tmp_path, {"a-small.jpg": encode(big.resize((400, 300)), quality=70), "b-large.jpg": encode(big),
                           "c-other.jpg": encode(photo(2))}, Fake())
    by = {m["file"].split("_")[0]: m for m in run.matches}
    assert sorted(by) == ["a-small", "b-large", "c-other"]
    assert by["a-small"]["replaced_by"] == by["b-large"]["file"] and by["a-small"]["group"] == by["b-large"]["group"]
    assert run.stats["near_duplicates"] == 0 and run.stats["classified"] == 3 and run.stats["matches"] == 2
    doc = json.loads((run.storage.folder / "matches.json").read_text(encoding="utf-8"))
    assert doc["stats"]["matches"] == 2 and len(doc["matches"]) == 3
    assert (run.storage.folder / by["a-small"]["file"]).is_file()  # hidden, not deleted

    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=Fake(), browser=object())
    with TestClient(app, base_url=LOCAL) as c:
        [item] = c.get("/api/history").json()
        assert item["matches"] == 2
        with zipfile.ZipFile(io.BytesIO(c.get(f"/api/history/{item['id']}/zip").content)) as zf:
            assert sorted(n.split("_")[0] for n in zf.namelist()) == ["b-large", "c-other", "matches.json"]


def test_off_judges_every_copy(tmp_path):
    big = photo(1)
    run = _scan(tmp_path, {"a-large.jpg": encode(big), "b-small.jpg": encode(big.resize((400, 300)))}, Fake(), "off")
    assert len(run.matches) == 2 and run.stats["near_duplicates"] == 0
    assert all("group" not in m and "replaced_by" not in m for m in run.matches)


def test_a_copy_whose_model_call_failed_leaves_the_index(tmp_path):
    big = photo(1)
    large = encode(big)
    small = encode(big.resize((400, 300)))
    fake = Fake(fail=check_image_bytes("x", "x", large, 10**8).sha256)
    opts = RunOptions(url="", folder=str(tmp_path), tag_id="pic", rubric="any", near_duplicates="strict")
    run = Run("n2", opts, AppSettings(output_dir=tmp_path / "out"), fake, browser=None)
    tags = [Tag("pic", "any")]

    async def go():
        q: asyncio.Queue = asyncio.Queue()
        a, b = _img("large", large), _img("small", small)
        await run._accept(a, q)
        assert q.qsize() == 1
        await run._classify_one(a, tags)  # fails: a model error
        assert run.stats["errors"] == 1
        await run._accept(b, q)  # so the smaller copy is judged after all
        assert q.qsize() == 2 and run.stats["near_duplicates"] == 0

    asyncio.run(go())


def test_events_hide_a_replaced_card_and_announce_no_hidden_match(tmp_path):
    big = photo(1)
    src = tmp_path / "photos"
    src.mkdir()
    (src / "a-small.jpg").write_bytes(encode(big.resize((400, 300)), quality=70))
    (src / "b-large.jpg").write_bytes(encode(big))
    opts = RunOptions(url="", folder=str(src), tag_id="pic", rubric="any", threshold=0.5, near_duplicates="strict")
    run = Run("n3", opts, AppSettings(output_dir=tmp_path / "out", classify_in_flight=1), Fake(), browser=None)

    async def go():
        q = run.subscribe()
        run.start()
        await asyncio.wait_for(run.wait(), 30)
        events = []
        while not q.empty():
            events.append(q.get_nowait())
        return events

    events = asyncio.run(go())
    matches = [e["match"]["file"].split("_")[0] for e in events if e["type"] == "match"]
    replaced = [e for e in events if e["type"] == "replaced"]
    assert matches == ["a-small", "b-large"]
    assert len(replaced) == 1 and replaced[0]["file"].startswith("a-small") and replaced[0]["replaced_by"].startswith("b-large")
    assert run.stats["matches"] == 1 and run.snapshot()["stats"]["matches"] == 1

    # A smaller copy saved after its larger one is born hidden: no match event for it.
    st = RunStorage(tmp_path / "x", {"format": 2})
    (tmp_path / "x").mkdir()
    _save(st, "large", encode(big), {"pic": _res(True)}, 1)
    entry, hidden = _save(st, "small", encode(big.resize((300, 225))), {"pic": _res(True)}, 1)
    assert entry.get("replaced_by") and hidden == []


# ---- review fixes (1.11.0) ---------------------------------------------------------------------


def _direct_run(tmp_path, svc, rid, near="strict") -> Run:
    opts = RunOptions(url="", folder=str(tmp_path), tag_id="pic", rubric="any", near_duplicates=near)
    run = Run(rid, opts, AppSettings(output_dir=tmp_path / "out"), svc, browser=None)
    (tmp_path / rid).mkdir()
    run.storage = RunStorage(tmp_path / rid, {"format": 2})
    return run


def test_a_smaller_copy_waits_for_a_pending_larger_one_and_is_judged_if_that_fails(tmp_path):
    """Review item 1: a copy is only skipped against one that was judged; while the larger one is still
    being judged the smaller waits, and if the larger fails the smaller is judged after all."""
    big = photo(1)
    large, small = encode(big), encode(big.resize((400, 300)))
    tags = [Tag("pic", "any")]

    async def go(fail: bool):
        fake = Fake(fail=check_image_bytes("x", "x", large, 10**8).sha256 if fail else None)
        run = _direct_run(tmp_path, fake, f"w{int(fail)}")
        q: asyncio.Queue = asyncio.Queue()
        a, b = _img("large", large), _img("small", small)
        await run._accept(a, q)
        waiting = asyncio.ensure_future(run._accept(b, q))
        await asyncio.sleep(0.2)
        assert not waiting.done() and q.qsize() == 1  # the larger one is pending: the smaller waits
        await run._classify_one(a, tags)
        await asyncio.wait_for(waiting, 5)
        return run, q

    run, q = asyncio.run(go(fail=True))
    assert q.qsize() == 2 and run.stats["near_duplicates"] == 0  # judged after all
    run, q = asyncio.run(go(fail=False))
    assert q.qsize() == 1 and run.stats["near_duplicates"] == 1  # skipped against a real verdict
    assert run._budget.free == run._budget.total - run._budget.cost(len(encode(big)))  # its share was given back


def test_a_cancelled_waiter_gives_its_budget_back_and_a_cancelled_judging_leaves_the_index(tmp_path):
    big = photo(1)
    large, small = encode(big), encode(big.resize((400, 300)))

    async def go():
        run = _direct_run(tmp_path, Fake(), "c1")
        q: asyncio.Queue = asyncio.Queue()
        a, b = _img("large", large), _img("small", small)
        await run._accept(a, q)
        waiting = asyncio.ensure_future(run._accept(b, q))
        await asyncio.sleep(0.2)
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        assert run._budget.free == run._budget.total - run._budget.cost(len(large))  # only the large one's share
        # The large one's judging is cancelled before a verdict: it leaves the index, so nothing waits forever.
        gate = asyncio.Event()
        orig = run.svc.classify

        async def slow(*args, **kw):
            await gate.wait()
            return await orig(*args, **kw)

        run.svc.classify = slow
        judging = asyncio.ensure_future(run._classify_one(a, [Tag("pic", "any")]))
        await asyncio.sleep(0.05)
        judging.cancel()
        await asyncio.gather(judging, return_exceptions=True)
        assert len(run._neardup) == 0
        again = _img("small2", encode(big.resize((400, 300)), quality=70))  # (b itself now counts as seen)
        await asyncio.wait_for(run._accept(again, q), 5)
        assert q.qsize() == 2

    asyncio.run(go())


def test_fingerprinting_happens_inside_the_byte_budget(tmp_path, monkeypatch):
    """Review item 4: the decode for the fingerprint counts against the in-flight byte budget, for folder
    scans too."""
    import crawler_app.runs as runs_mod

    seen: list[tuple[int, int]] = []
    holder: dict = {}
    real = runs_mod.fingerprint

    def spy(data):
        b = holder["run"]._budget
        seen.append((b.total - b.free, b.cost(len(data))))
        return real(data)

    monkeypatch.setattr(runs_mod, "fingerprint", spy)
    orig_init = Run.__init__

    def init(self, *a, **kw):
        orig_init(self, *a, **kw)
        holder["run"] = self

    monkeypatch.setattr(Run, "__init__", init)
    big = photo(1)
    _scan(tmp_path, {"a.jpg": encode(big), "b.png": encode(photo(2, (600, 450)), "PNG")}, Fake())
    assert len(seen) == 2 and all(used >= cost > 0 for used, cost in seen), seen


def _page(snapshot_matches, events):
    """The page's cards after a snapshot and then these events (as index.html handles them): a snapshot
    or "match" adds a visible entry's card, "replaced" drops a card (a no-op without one)."""
    cards = {m["sha256"] for m in snapshot_matches if not m.get("replaced_by")}
    for e in events:
        if e["type"] == "match" and not e["match"].get("replaced_by"):
            cards.add(e["match"]["sha256"])
        elif e["type"] == "replaced":
            cards.discard(e["sha256"])
    return cards


def test_events_never_leave_a_hidden_card_whatever_order_saves_finish_in(tmp_path):
    """Review items 5 and Codex follow-up 1: two saves finish in threads in any order. Here the smaller
    copy's save is done first but its task resumes last, after the larger copy hid it. A page that
    connected (snapshot) in between has the small card from the snapshot; one that was connected all
    along never got it. Both end with only the large card: "replaced" is sent for every entry a save
    hides, and no late "match" goes out for a hidden entry."""
    import threading

    big = photo(1)
    small, large = encode(big.resize((400, 300))), encode(big)
    tags = [Tag("pic", "any")]

    async def go():
        run = _direct_run(tmp_path, Fake(), "e1")
        events = run.subscribe()
        q: asyncio.Queue = asyncio.Queue()
        a, b = _img("small", small), _img("large", large)
        await run._accept(a, q)
        await run._accept(b, q)  # larger: judged too, same group
        small_saved, go_on = threading.Event(), threading.Event()
        real = run.storage.save_match

        def save_match(img, *args):
            out = real(img, *args)
            if img.sha256 == a.sha256:
                small_saved.set()
                go_on.wait(5)  # the thread is done saving, but its task resumes late
            return out

        run.storage.save_match = save_match
        first = asyncio.ensure_future(run._classify_one(a, tags))
        await asyncio.to_thread(small_saved.wait, 5)
        reconnect = run.snapshot()  # a page connecting now: the small match is in its snapshot
        late = run.subscribe()
        await run._classify_one(b, tags)
        go_on.set()
        await first

        def drain(qq):
            out = []
            while not qq.empty():
                out.append(qq.get_nowait())
            return [e for e in out if e["type"] in ("match", "replaced")]

        return run, a, b, drain(events), reconnect, drain(late)

    run, a, b, got, reconnect, late = asyncio.run(go())
    kinds = [(e["type"], (e.get("match") or e)["file"].split("_")[0]) for e in got]
    assert kinds == [("match", "large"), ("replaced", "small")]  # no "match" for the hidden small copy
    assert a.sha256 in {m["sha256"] for m in reconnect["matches"]}
    assert _page([], got) == {b.sha256}  # connected all along
    assert _page(reconnect["matches"], late) == {b.sha256}  # reconnected in between: the card goes
    assert run.stats["matches"] == 1 and run.snapshot()["stats"]["matches"] == 1
    snap = run.snapshot()["matches"]
    assert sum(1 for m in snap if not m.get("replaced_by")) == 1


def test_snapshot_count_comes_from_the_same_read_as_its_entries(tmp_path):
    """Codex follow-up 3: the live stats are updated a moment after a save; a snapshot's count must fit
    the entries it returns."""
    big = photo(1)
    run = _direct_run(tmp_path, Fake(), "s1")
    _save(run.storage, "small", encode(big.resize((300, 225))), {"pic": _res(True)}, 1)
    _save(run.storage, "large", encode(big), {"pic": _res(True)}, 1)
    run.stats["matches"] = 2  # not yet updated by the task that saved "large"
    snap = run.snapshot()
    assert snap["stats"]["matches"] == sum(1 for m in snap["matches"] if not m.get("replaced_by")) == 1
    assert run.stats["matches"] == 2  # the snapshot did not change the live stats


def test_reading_entries_never_waits_for_the_disk(tmp_path, monkeypatch):
    """Codex follow-up 2: a slow image write or matches.json write must not block the event loop's
    reads (snapshot, the history view, zip snapshot)."""
    import threading
    import time as _time

    big = photo(1)
    run = _direct_run(tmp_path, Fake(), "d1")
    st = run.storage
    _save(st, "first", encode(photo(2)), {"pic": _res(True)}, 1)
    in_write, release = threading.Event(), threading.Event()
    real_write = RunStorage._write_file

    def slow_write(self, img):
        in_write.set()
        release.wait(5)
        return real_write(self, img)

    monkeypatch.setattr(RunStorage, "_write_file", slow_write)
    saver = threading.Thread(target=_save, args=(st, "second", encode(big), {"pic": _res(True)}, 1))
    saver.start()
    assert in_write.wait(5)
    holder = threading.Thread(target=lambda: (st._write_lock.acquire(), release.wait(5), st._write_lock.release()))
    holder.start()  # a matches.json write stuck on the disk
    began = _time.monotonic()
    snap = run.snapshot()
    view = st.view()
    took = _time.monotonic() - began
    release.set()
    saver.join(5)
    holder.join(5)
    assert took < 0.5 and len(snap["matches"]) == 1 and len(view["matches"]) == 1
    assert len(st.entries_copy()) == 2 and st.dirty
    assert st.flush() and not st.dirty


def test_a_paused_run_makes_no_new_model_call_from_a_queued_one(tmp_path):
    """Review item 3: a call waiting for a model slot re-checks Pause once it gets the slot."""
    from image_detection import DetectionService
    from image_detection.cache import TagResult
    from image_detection.config import Settings

    calls_made: list[str] = []

    class Llama:
        url = "fake"
        _model_id = "m"

        async def model_id(self):
            return "m"

        async def aclose(self):
            pass

        async def classify(self, prepared, pairs):
            calls_made.append(prepared.sha256)
            return {t: TagResult(False, 0.9, "") for t, _ in pairs}, set()

    async def go():
        svc = DetectionService(Settings(llama_parallel=1, cache_path=tmp_path / "c.sqlite3"), llamas=[Llama()])
        run = _direct_run(tmp_path, svc, "p1", near="off")
        run.status = "running"
        slot = await svc.pool._acquire(set(), None)  # every slot busy
        task = asyncio.ensure_future(run._classify_one(_img("x", encode(photo(3))), [Tag("pic", "any"), Tag("b", "b")]))
        async with asyncio.timeout(5):
            while len(svc.pool._waiting) < 2:
                await asyncio.sleep(0.01)
        run.pause("Paused.")  # paused while the calls wait for their slot
        svc.pool._release(slot, None)
        await asyncio.sleep(0.1)
        assert calls_made == [] and not task.done()
        assert svc.pool.busy == [0] and not svc.pool._waiting  # the slot went back for others
        run.resume()
        await asyncio.wait_for(task, 5)
        assert len(calls_made) == 2 and run.stats["classified"] == 1
        await svc.aclose()

    asyncio.run(go())


def test_a_model_down_cascade_pauses_once(tmp_path):
    """Review item 3: several calls failing together with ModelServerDown pause the run once, so the
    control count (which a pending Resume checks) is bumped once."""
    from image_detection import ImageInput, ModelServerDown

    class Down(Fake):
        async def classify(self, images, tags, threshold=None):
            raise ModelServerDown("gone")

    async def go():
        run = _direct_run(tmp_path, Down(), "p2", near="off")
        run.status = "running"
        inps = [_img(f"i{k}", encode(photo(10 + k))) for k in range(3)]
        tasks = [asyncio.ensure_future(run._classify_tag(ImageInput(i.sha256, mime=i.mime, data=i.data), Tag("pic", "any")))
                 for i in inps]
        await asyncio.sleep(0.2)
        assert run.status == "paused" and run.control_count == 1
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(go())
