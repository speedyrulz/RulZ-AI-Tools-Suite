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
from crawler_app.neardup import NearDupIndex, distance, fingerprint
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
    assert idx.check("a", None) == (False, None) and idx.check("b", None) == (False, None) and len(idx) == 0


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
    assert idx.check("a", a)[0] is False
    assert idx.check("s", stretched) == (False, 2)  # its own group


def test_a_smaller_later_copy_is_skipped_and_a_larger_one_judged_in_the_same_group():
    big, idx = photo(1), NearDupIndex("strict")
    mid = fingerprint(encode(big.resize((600, 450))))
    small = fingerprint(encode(big.resize((300, 225))))
    large = fingerprint(encode(big))
    skip, group = idx.check("mid", mid)
    assert skip is False and group == 1
    assert idx.check("small", small) == (True, None)  # smaller: skipped (the mid one is pending)
    assert idx.check("same", mid) == (True, None)  # the same size: skipped too
    assert idx.check("large", large) == (False, 1)  # larger: judged, same group
    assert idx.check("other", fingerprint(encode(photo(2)))) == (False, 2)
    assert NearDupIndex("off").check("x", large) == (False, None)


def test_a_failed_copy_leaves_the_index_so_a_later_copy_is_judged():
    big, idx = photo(1), NearDupIndex("strict")
    idx.check("large", fingerprint(encode(big)))
    small = fingerprint(encode(big.resize((300, 225))))
    assert idx.check("small", small)[0] is True
    idx.failed("large")
    assert idx.check("small", small)[0] is False


# ---- saving ------------------------------------------------------------------------------------


def _img(name: str, data: bytes):
    return check_image_bytes(f"http://x/{name}.jpg", "http://x/", data, 10**8)


def _res(passed):
    return {"match": passed, "confidence": 0.9 if passed else 0.2, "evidence": "", "passed": passed}


def test_a_larger_copy_hides_the_smaller_only_if_it_passed_every_description_the_smaller_did(tmp_path):
    big = photo(1)
    st = RunStorage(tmp_path, {"format": 2})
    small = st.save_match(_img("small", encode(big.resize((300, 225)))), 0.9, "", {"a": _res(True), "b": _res(False)}, 1)[0]
    # Larger, but it missed "a", which the small one passed: both stay.
    large1, hidden = st.save_match(_img("large1", encode(big.resize((600, 450)))), 0.9, "", {"a": _res(False), "b": _res(True)}, 1)
    assert hidden == [] and "replaced_by" not in small and "replaced_by" not in large1
    # Larger still and passed everything: both smaller ones are hidden behind it.
    large2, hidden = st.save_match(_img("large2", encode(big)), 0.9, "", {"a": _res(True), "b": _res(True)}, 1)
    assert sorted(h["file"] for h in hidden) == sorted([small["file"], large1["file"]])
    assert small["replaced_by"] == large2["file"] and large1["replaced_by"] == large2["file"]
    assert st.visible_count() == 1
    # Another group is never touched.
    other = st.save_match(_img("other", encode(photo(2, (300, 225)))), 0.9, "", {"a": _res(True), "b": _res(True)}, 2)[0]
    assert "replaced_by" not in other and st.visible_count() == 2
    # Hidden files stay on disk.
    assert all((tmp_path / e["file"]).is_file() for e in st.entries)


def test_a_smaller_copy_finishing_after_the_larger_is_saved_hidden(tmp_path):
    big = photo(1)
    st = RunStorage(tmp_path, {"format": 2})
    large = st.save_match(_img("large", encode(big)), 0.9, "", {"a": _res(True)}, 1)[0]
    small, hidden = st.save_match(_img("small", encode(big.resize((300, 225)))), 0.95, "", {"a": _res(True)}, 1)
    assert hidden == [] and small["replaced_by"] == large["file"] and "replaced_by" not in large
    assert st.visible_count() == 1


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
        await run._classify_one(a, tags, asyncio.Semaphore(1))  # fails: a model error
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
    st.save_match(_img("large", encode(big)), 0.9, "", {"pic": _res(True)}, 1)
    entry, hidden = st.save_match(_img("small", encode(big.resize((300, 225)))), 0.9, "", {"pic": _res(True)}, 1)
    assert entry.get("replaced_by") and hidden == []
