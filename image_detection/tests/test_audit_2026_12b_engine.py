"""Audit 2026-12b, the picture engine: damaged EXIF, long comments, a cache that fails, and the two scripts."""

from __future__ import annotations

import base64
import importlib.util
import io
import logging
import sqlite3
import struct
import sys
import threading
import zlib
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin
from test_service import TAGS, FakeLlama, classify, client, fake, png_b64  # noqa: F401 (client and fake are fixtures)

from image_detection import cache as cache_module
from image_detection.cache import ResultCache, TagResult
from image_detection.preprocess import prepare_image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


# ---- F31, F41: damaged EXIF ----------------------------------------------------------------


def _tiff(*entries: tuple[int, int, int, bytes]) -> bytes:
    """A little-endian EXIF block of (tag, type, count, 4 value bytes)."""
    return (b"II*\0" + struct.pack("<IH", 8, len(entries))
            + b"".join(struct.pack("<HHI", *e[:3]) + e[3] for e in entries) + bytes(4))


TURNED = (0x0112, 3, 1, struct.pack("<HH", 6, 0))  # Orientation 6: shown turned by 90 degrees


@pytest.mark.parametrize("bad", [(0x011A, 2, 2, b"x\0\0\0"), (0x0100, 2, 2, b"x\0\0\0")], ids=["XResolution", "ImageWidth"])
def test_a_jpeg_with_a_damaged_exif_field_is_prepared_and_turned(bad):
    buf = io.BytesIO()
    exif = _tiff(*sorted([TURNED, bad]))
    Image.new("RGB", (200, 150), "red").save(buf, "JPEG", exif=b"Exif\0\0" + exif)
    p = prepare_image(buf.getvalue(), 1024, 96)
    assert (p.width, p.height) == (150, 200)


@pytest.mark.parametrize("exif", [b"not a tiff block", b"II*\0"], ids=["no-tiff", "cut-off"])
def test_a_png_with_a_damaged_exif_block_is_prepared(exif):
    raw = base64.b64decode(png_b64((200, 150)))
    chunk = struct.pack(">I", len(exif)) + b"eXIf" + exif + struct.pack(">I", zlib.crc32(b"eXIf" + exif))
    p = prepare_image(raw[:33] + chunk + raw[33:], 1024, 96)  # after the signature and IHDR
    assert (p.width, p.height) == (200, 150)


# ---- F47: a comment longer than a JPEG can hold --------------------------------------------


def _gif(comment: bytes) -> bytes:
    buf = io.BytesIO()
    Image.new("P", (200, 150), 1).save(buf, "GIF", comment=comment)
    return buf.getvalue()


def test_a_gif_with_a_long_comment_is_prepared_and_a_short_one_stays():
    assert prepare_image(_gif(b"c" * 70_000), 1024, 96).mime == "image/jpeg"
    kept = prepare_image(_gif(b"c" * 65_533), 1024, 96)  # the prepared bytes of these stay what they were
    assert Image.open(io.BytesIO(kept.data)).info["comment"] == b"c" * 65_533


def test_a_png_comment_is_measured_in_bytes():
    info = PngImagePlugin.PngInfo()
    info.add_itxt("comment", "\u00e9" * 40_000)  # 80,000 bytes: Pillow's JPEG writer can go on for ever
    buf = io.BytesIO()
    Image.new("RGB", (200, 150), "red").save(buf, "PNG", pnginfo=info)
    done = []
    t = threading.Thread(target=lambda: done.append(prepare_image(buf.getvalue(), 1024, 96)), daemon=True)
    t.start()
    t.join(30)
    assert done and done[0].mime == "image/jpeg"


# ---- F40: a cache that fails is only a miss -------------------------------------------------


ANSWER = {"r": TagResult(True, 0.9, "saw it")}


@pytest.fixture
def cache(tmp_path):
    c = ResultCache(tmp_path / "c.sqlite3")
    c._db.execute("PRAGMA busy_timeout=50")
    yield c
    c.close()


def test_a_locked_cache_costs_one_wait_and_works_again_later(cache, tmp_path, caplog, monkeypatch):
    other = sqlite3.connect(tmp_path / "c.sqlite3", isolation_level=None)
    try:
        other.execute("BEGIN IMMEDIATE")
        with caplog.at_level(logging.WARNING, logger="image_detection.cache"):
            cache.put_many("img", "m", ANSWER)
            assert not cache._db.in_transaction
            cache._db.execute("PRAGMA busy_timeout=60000")  # the next writes must not wait at all
            cache.put_prepared("raw", "k", "p")
            cache.put_expansion("t", "m", "id", "rubric")
        assert len(caplog.records) == 1
        assert cache.get_many("img", ["r"], "m") == {} and cache.get_prepared("raw", "k") is None
        other.execute("COMMIT")
    finally:
        other.close()
    now = cache_module.time.monotonic()
    monkeypatch.setattr(cache_module.time, "monotonic", lambda: now + cache_module.LOCKED_REST_S + 1)
    cache.put_many("img", "m", ANSWER)
    assert cache.get_many("img", ["r"], "m") == ANSWER


def test_a_full_disk_is_logged_once_and_what_is_cached_is_still_read(cache, caplog):
    cache.put_many("old", "m", ANSWER)
    pages = cache._db.execute("PRAGMA page_count").fetchone()[0]
    cache._db.execute(f"PRAGMA max_page_count={pages}")
    long = {"r": TagResult(True, 0.9, "x" * 100_000)}
    with caplog.at_level(logging.WARNING, logger="image_detection.cache"):
        for n in range(5):
            cache.put_many(f"new{n}", "m", long)
    assert len(caplog.records) == 1 and "full" in caplog.text
    assert cache.get_many("old", ["r"], "m") == ANSWER and cache.get_many("new0", ["r"], "m") == {}


def test_the_models_answer_is_returned_when_the_cache_is_damaged(client, fake):  # noqa: F811
    db = client.app.state.service.cache._db
    for table in ("results", "prepared", "expansions"):
        db.execute(f"DROP TABLE {table}")
    db.commit()
    r = classify(client, [{"id": "a", "data_b64": png_b64()}], TAGS).json()["results"]["a"]
    assert r["status"] == "ok" and r["tags"]["red_disc"]["match"] is True
    fake.queue = ['{"id": "red_disc", "rubric": "SUBJECT: a red disc. REQUIRE: red. EXCLUDE: orange. FALSE IF: not visible."}']
    made = client.post("/expand_tag", json={"text": "a red disc"})
    assert made.status_code == 200 and made.json()["rubric"]


# ---- F38, F39: the scripts ------------------------------------------------------------------


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_eval_labeled_reads_jfif_and_heif(tmp_path):
    for name in ("a.jfif", "b.HEIF", "c.jpg", "d.txt"):
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in _script("eval_labeled")._folder_images(tmp_path)] == ["a.jfif", "b.HEIF", "c.jpg"]


@pytest.mark.parametrize("calls", ["2", "6"])
def test_acceptance_passes_on_a_healthy_service(monkeypatch, capsys, calls):
    acceptance = _script("acceptance")

    class Answer:
        def __init__(self, doc):
            self.json = lambda: doc

    class Service:
        """A healthy service: one model call for each picture with a new tag, everything else from its cache."""

        def __init__(self, **kwargs):
            self.known, self.calls = set(), 0

        def get(self, url):
            return Answer({"server": "up", "stats": {"retries": 0, "model_calls": self.calls}})

        def post(self, url, json):
            out = {}
            for img in json["images"]:
                if min(Image.open(io.BytesIO(base64.b64decode(img["data_b64"]))).size) < 96:
                    out[img["id"]] = {"status": "skipped", "cached": False}
                    continue
                keys = {(img["data_b64"], t["rubric"]) for t in json["tags"]}
                cached = keys <= self.known
                self.calls += not cached
                self.known |= keys
                out[img["id"]] = {"status": "ok", "cached": cached, "tags": {t["id"]: {"match": True} for t in json["tags"]}}
            return Answer({"results": out})

    monkeypatch.setattr(acceptance.httpx, "Client", Service)
    monkeypatch.setattr(acceptance, "vram", lambda: "")
    monkeypatch.setattr(sys, "argv", ["acceptance.py", "--calls", calls])
    assert acceptance.main() == 0, capsys.readouterr().out
