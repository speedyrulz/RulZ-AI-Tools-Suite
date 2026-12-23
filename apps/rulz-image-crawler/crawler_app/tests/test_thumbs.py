"""?thumb=1: the page's cards get a small copy of a large JPEG; every other request gets the file as it is."""

from __future__ import annotations

import io
import json
import socket
import threading
import time

import pytest
import uvicorn
from fastapi.testclient import TestClient
from PIL import Image, ImageCms, ImageOps
from playwright.sync_api import sync_playwright

from crawler_app.config import AppSettings
from crawler_app.server import create_app
from crawler_app.thumbs import make_thumb

LOCAL = "http://127.0.0.1:8000"
ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
SHA = "a" * 64


def _jpeg(path, size=(2400, 1800), mode="RGB", **kw):
    Image.new(mode, size, 128 if mode == "L" else "red").save(path, "JPEG", **kw)
    return path


def _open(data):
    return Image.open(io.BytesIO(data))


@pytest.mark.parametrize("size,want", [((2400, 1800), (800, 600)), ((1601, 900), (800, 449)), ((900, 4000), (180, 800))])
def test_a_large_jpeg_is_shrunk(tmp_path, size, want):
    got = _open(make_thumb(_jpeg(tmp_path / "a.jpg", size)))
    assert got.format == "JPEG" and got.size == want


def test_turned_upright_profile_kept_and_nothing_else(tmp_path):
    im = Image.new("RGB", (2400, 1600), "blue")
    im.paste("red", (0, 0, 1200, 1600))  # stored left half
    exif = Image.Exif()
    exif[0x0112] = 6  # shown turned a quarter to the right: the stored left half is the top
    exif[0x010F] = "Camera"
    im.save(tmp_path / "a.jpg", "JPEG", exif=exif, icc_profile=ICC, comment=b"private")
    got = _open(make_thumb(tmp_path / "a.jpg"))
    assert got.size == (533, 800) and got.info["icc_profile"] == ICC
    assert not got.getexif() and "comment" not in got.info
    top, bottom = got.getpixel((266, 100)), got.getpixel((266, 700))
    assert top[0] > 200 and top[2] < 60 and bottom[2] > 200 and bottom[0] < 60


@pytest.mark.parametrize("orientation", range(1, 9))
def test_every_exif_orientation_is_turned_as_pillow_does(tmp_path, orientation):
    im = Image.new("RGB", (2400, 1600), "white")
    im.paste("red", (0, 0, 1200, 800))
    im.paste("blue", (1200, 0, 2400, 800))
    exif = Image.Exif()
    exif[0x0112] = orientation
    im.save(tmp_path / "p.jpg", exif=exif)
    got = _open(make_thumb(tmp_path / "p.jpg"))
    want = ImageOps.exif_transpose(Image.open(tmp_path / "p.jpg")).resize(got.size)
    assert (got.width > got.height) == (orientation < 5)
    for x in (got.width // 4, got.width * 3 // 4):
        for y in (got.height // 4, got.height * 3 // 4):
            assert all(abs(a - b) < 12 for a, b in zip(got.getpixel((x, y)), want.getpixel((x, y))))


def test_an_orientation_only_in_the_xmp_is_ignored_as_browsers_do(tmp_path):
    xmp = (b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           b'<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="6"/></rdf:RDF></x:xmpmeta>')
    Image.new("RGB", (2400, 1600)).save(tmp_path / "x.jpg", xmp=xmp)
    assert _open(make_thumb(tmp_path / "x.jpg")).size == (800, 533)


def test_grey_and_mpo_are_shrunk(tmp_path):
    assert _open(make_thumb(_jpeg(tmp_path / "g.jpg", mode="L"))).mode == "L"
    a, b = Image.new("RGB", (2000, 1500), "red"), Image.new("RGB", (2000, 1500), "blue")
    a.save(tmp_path / "m.jpg", "MPO", save_all=True, append_images=[b])
    assert _open(make_thumb(tmp_path / "m.jpg")).size == (800, 600)


def test_everything_else_is_served_as_it_is(tmp_path, monkeypatch):
    assert make_thumb(_jpeg(tmp_path / "small.jpg", (1599, 1200))) is None
    assert make_thumb(_jpeg(tmp_path / "cmyk.jpg", mode="CMYK")) is None
    Image.new("RGB", (2400, 1800)).save(tmp_path / "png.jpg", "PNG")  # the content counts, not the name
    assert make_thumb(tmp_path / "png.jpg") is None
    Image.new("RGB", (2400, 1800)).save(tmp_path / "a.webp", "WEBP")
    assert make_thumb(tmp_path / "a.webp") is None
    whole = _jpeg(tmp_path / "whole.jpg").read_bytes()
    (tmp_path / "cut.jpg").write_bytes(whole[: len(whole) // 2])
    assert make_thumb(tmp_path / "cut.jpg") is None
    (tmp_path / "junk.jpg").write_bytes(b"not a picture")
    assert make_thumb(tmp_path / "junk.jpg") is None
    assert make_thumb(tmp_path / "gone.jpg") is None
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1_000_000)  # over twice that: Pillow's "bomb"
    assert make_thumb(tmp_path / "whole.jpg") is None


def _past_run(out, *names_and_sizes):
    """A finished folder scan with large pictures, one of them also a near-miss."""
    folder = out / "run1"
    (folder / "_review").mkdir(parents=True)
    matches = []
    for name, size in names_and_sizes:
        _jpeg(folder / name, size)
        matches.append({"file": name, "url": "x", "page": "", "confidence": 0.9, "evidence": name, "sha256": "b" * 64})
    (folder / "matches.json").write_text(json.dumps(
        {"status": "done", "tag": {"id": "red_shape"}, "threshold": 0.7, "matches": matches}), encoding="utf-8")
    _jpeg(folder / "_review" / "near.jpg")
    _jpeg(folder / "unlisted.jpg")
    (folder / "_review" / "near_misses.json").write_text(json.dumps({"version": 1, "near_misses": [
        {"sha256": SHA, "file": "near.jpg", "tags": {"red_shape": {"match": False, "confidence": 0.6}}}]}),
        encoding="utf-8")
    return folder


def test_routes(tmp_path, fake_service):
    out = tmp_path / "out"
    folder = _past_run(out, ("big.jpg", (2400, 1800)), ("small.jpg", (640, 480)))
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    with TestClient(create_app(AppSettings(output_dir=out), service=fake_service), base_url=LOCAL) as c:
        for url, file in (("/api/history/run1/files/big.jpg", folder / "big.jpg"),
                          (f"/api/history/run1/near-miss/{SHA}", folder / "_review" / "near.jpg")):
            plain = c.get(url)
            assert plain.content == file.read_bytes() and plain.headers["etag"]
            small = c.get(url + "?thumb=1")
            assert small.status_code == 200 and small.headers["content-type"] == "image/jpeg"
            assert small.headers["content-disposition"] == f'inline; filename="preview-{file.stem}.jpg"'
            assert max(_open(small.content).size) == 800
            assert c.get(url + "?thumb=0").content == plain.content
        same = c.get("/api/history/run1/files/small.jpg?thumb=1")
        plain = c.get("/api/history/run1/files/small.jpg")
        assert same.content == plain.content and same.headers["etag"] == plain.headers["etag"]
        for url in ("files/unlisted.jpg", "files/gone.jpg", "near-miss/" + "c" * 64):
            assert c.get(f"/api/history/run1/{url}?thumb=1").status_code == 404
        (folder / "small.jpg").rename(folder / "moved")
        assert c.get("/api/history/run1/files/small.jpg?thumb=1").status_code == 404
        (folder / "moved").rename(folder / "small.jpg")
    assert {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == before  # nothing written


@pytest.fixture
def served(tmp_path, fake_service):
    out = tmp_path / "out"
    _past_run(out, ("big.jpg", (2400, 1800)))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(create_app(AppSettings(output_dir=out), service=fake_service),
                                           log_level="error"))
    thread = threading.Thread(target=server.run, args=([sock],), daemon=True)
    thread.start()
    end = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < end
        time.sleep(0.02)
    yield f"http://127.0.0.1:{sock.getsockname()[1]}/"
    server.should_exit = True
    thread.join(10)


def test_the_cards_show_thumbnails_and_link_the_originals(served):
    loaded = "i => i.complete && i.naturalWidth"
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            page = browser.new_page()
            page.set_default_timeout(15000)
            page.goto(served)
            page.locator(".hrow button", has_text="View").first.click()
            for tab, grid in ((None, "#grid"), ("#tabReview", "#rvMatches"), (None, "#rvNear")):
                if tab:
                    page.click(tab)
                card = page.locator(f"{grid} .card").first
                card.scroll_into_view_if_needed()
                img, link = card.locator("img"), card.locator("a.thumb")
                assert img.get_attribute("src") == link.get_attribute("href") + "?thumb=1"
                assert "thumb" not in link.get_attribute("href")
                page.wait_for_function(loaded, arg=img.element_handle())
                assert img.evaluate("i => i.naturalWidth") == 800
            assert page.locator("#grid .card a[download]").first.get_attribute("href").endswith("/files/big.jpg")
        finally:
            browser.close()
