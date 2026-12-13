"""Regression tests for the fourth engine audit (A1-A7)."""

from __future__ import annotations

import asyncio
import hashlib
import http.server
import importlib.util
import io
import logging
import sqlite3
import threading
from email.message import Message
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageOps, ImageStat
from test_service import FakeLlama

import image_detection.cache as cache_mod
from image_detection import preprocess
from image_detection.cache import ResultCache
from image_detection.config import Settings, _env_float, _env_int
from image_detection.llm import LlamaClient, ModelError
from image_detection.preprocess import PreparedImage, prepare_image


# ---- A1: exif_transpose in place -------------------------------------------------------


def _gradient(mode: str, size=(300, 200)) -> Image.Image:
    # Pillow only: numpy is not a dependency of the app, and CI does not install it.
    w, h = size
    xs = [i / (w - 1) for i in range(w)]
    ys = [j / (h - 1) for j in range(h)]

    def plane(f) -> Image.Image:
        im = Image.new("L", size)
        im.putdata([int(f(x, y)) for y in ys for x in xs])
        return im

    if mode == "I;16":
        im = Image.new("I;16", size)
        im.putdata([int(x * 40000 + y * 20000) for y in ys for x in xs])
        return im
    base = Image.merge(
        "RGB",
        (plane(lambda x, y: x * 255), plane(lambda x, y: y * 255), plane(lambda x, y: x * y * 255)),
    )
    if mode == "RGB":
        return base
    if mode == "RGBA":
        base.putalpha(plane(lambda x, y: x * 255))
        return base
    if mode == "L":
        return base.convert("L")
    if mode == "LA":
        im = base.convert("L")
        im.putalpha(plane(lambda x, y: y * 255))
        return im
    if mode == "P":
        return base.quantize(64)
    raise AssertionError(mode)


def _png(im: Image.Image, orientation: int) -> bytes:
    exif = Image.Exif()
    exif[0x0112] = orientation
    buf = io.BytesIO()
    im.save(buf, "PNG", exif=exif)
    return buf.getvalue()


def _old_prepare(raw: bytes, max_edge: int, quality: int = 90):
    """The pipeline before the audit: the copy-making exif_transpose, same steps after it."""
    img = Image.open(io.BytesIO(raw))
    img.seek(0)
    img.load()
    img = ImageOps.exif_transpose(img)
    img = preprocess._to_8bit(img)
    w, h = img.size
    scale = max_edge / max(w, h)
    if scale < 1:
        img = img.resize(
            (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS, reducing_gap=3.0
        )
    buf = io.BytesIO()
    if preprocess._has_transparency(img):
        img = img.convert("RGBA")
        img.save(buf, format="PNG", optimize=False)
    else:
        img = img.convert("RGB")
        img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue(), img.size


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "LA", "I;16", "P"])
@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_a1_prepared_bytes_are_unchanged_by_the_in_place_transpose(mode, orientation):
    raw = _png(_gradient(mode), orientation)
    # no resize for every mode; a resize too, except "P" (A2 changes how those are resized on purpose)
    edges = [1024] + ([] if mode == "P" else [100])
    for edge in edges:
        new = prepare_image(raw, edge, 16)
        old_bytes, old_size = _old_prepare(raw, edge)
        assert new.data == old_bytes
        assert (new.width, new.height) == old_size


def test_a1_exif_transpose_is_asked_to_work_in_place(monkeypatch):
    calls = []
    real = ImageOps.exif_transpose

    def spy(image, *, in_place=False):
        calls.append(in_place)
        return real(image, in_place=in_place)

    monkeypatch.setattr(preprocess.ImageOps, "exif_transpose", spy)
    prepare_image(_png(_gradient("RGB"), 6), 1024, 16)
    assert calls == [True]  # the old call (copy) recorded False


# ---- A2: palette and 1-bit images are resized with LANCZOS -----------------------------


def _stripes(mode: str, n=2000) -> Image.Image:
    row = bytes(255 if i % 3 == 0 else 0 for i in range(n))  # 1 px lines every 3 px
    im = Image.frombytes("L", (n, n), row * n)
    if mode == "P":
        return im.convert("RGB").quantize(2)
    if mode == "1":
        return im.convert("1")
    return im.convert(mode)


def _std_of(prepared) -> float:
    return float(ImageStat.Stat(Image.open(io.BytesIO(prepared.data)).convert("L")).stddev[0])


@pytest.mark.parametrize("mode", ["P", "1"])
def test_a2_fine_lines_are_averaged_not_aliased(mode):
    def png(im):
        buf = io.BytesIO()
        im.save(buf, "PNG")
        return buf.getvalue()

    ref = _std_of(prepare_image(png(_stripes("RGB" if mode == "P" else "L")), 500, 16))
    got = _std_of(prepare_image(png(_stripes(mode)), 500, 16))
    assert ref < 20  # the averaged stripes are nearly flat
    assert abs(got - ref) < 10  # nearest-neighbour sampling kept the full black/white contrast (std ~120)


def test_a2_palette_transparency_still_decides_the_png_output():
    im = Image.new("P", (400, 400), 0)
    im.putpalette([255, 0, 0, 0, 255, 0] + [0] * 762)
    im.info["transparency"] = 0
    buf = io.BytesIO()
    im.save(buf, "PNG", transparency=0)
    out = prepare_image(buf.getvalue(), 100, 16)
    assert out.mime == "image/png"
    opaque = Image.new("P", (400, 400), 1)
    opaque.putpalette([255, 0, 0, 0, 255, 0] + [0] * 762)
    buf = io.BytesIO()
    opaque.save(buf, "PNG")
    assert prepare_image(buf.getvalue(), 100, 16).mime == "image/jpeg"


# ---- A3: no proxy for the llama-server ---------------------------------------------------


class _Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *a):
        pass


def test_a3_llama_calls_ignore_proxy_environment(monkeypatch, tmp_path):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Health)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        for k in ("NO_PROXY", "no_proxy"):
            monkeypatch.delenv(k, raising=False)
        for k in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.setenv(k, "http://127.0.0.1:9")  # a dead port
        s = Settings(cache_path=tmp_path / "c.sqlite3", llama_url=f"http://127.0.0.1:{srv.server_address[1]}")

        async def go():
            c = LlamaClient(s)
            try:
                return await c.is_up()
            finally:
                await c.aclose()

        assert asyncio.run(go()) is True
    finally:
        srv.shutdown()
        srv.server_close()


# ---- A4: an answer with every tag missing is not an answer -------------------------------


def _image() -> PreparedImage:
    buf = io.BytesIO()
    Image.new("RGB", (200, 200), "red").save(buf, "PNG")
    return prepare_image(buf.getvalue(), 1024, 16)


def _classify(fake: FakeLlama, tags):
    s = Settings(llama_url="http://llama")
    llama = LlamaClient(s, httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)))
    return asyncio.run(llama.classify(_image(), tags)), llama


def test_a4_all_tags_missing_twice_is_a_model_error():
    fake = FakeLlama()
    fake.queue = ['{"results":{}}', '{"results":{}}']
    with pytest.raises(ModelError):
        _classify(fake, [("a", "rubric a")])
    assert len(fake.requests) == 2


def test_a4_all_tags_missing_then_good_retries_once():
    fake = FakeLlama()
    fake.queue = ['{"results":{}}']  # then the default responder answers
    (results, missing), llama = _classify(fake, [("a", "rubric a")])
    assert len(fake.requests) == 2 and not missing and results["a"].match
    assert llama.stats.retries == 1


def test_a4_some_tags_missing_is_still_accepted():
    fake = FakeLlama()
    fake.queue = ['{"results":{"a":{"match":true,"confidence":0.8,"evidence":"x"}}}']
    (results, missing), _ = _classify(fake, [("a", "ra"), ("b", "rb")])
    assert len(fake.requests) == 1 and missing == {"b"} and results["a"].match


# ---- A5: a damaged cache file is set aside -----------------------------------------------


def test_a5_garbage_cache_file_is_moved_aside_and_a_fresh_one_opened(tmp_path):
    path = tmp_path / "cache.sqlite3"
    path.write_bytes(b"this is not a sqlite database" * 100)
    Path(str(path) + "-wal").write_bytes(b"stale wal")
    Path(str(path) + "-shm").write_bytes(b"stale shm")
    cache = ResultCache(path)
    try:
        cache.put_prepared("raw", "k", "prep")
        assert cache.get_prepared("raw", "k") == "prep"
    finally:
        cache.close()
    kept = list(tmp_path.glob("cache.sqlite3.corrupt-*"))
    assert len(kept) == 1 and kept[0].read_bytes().startswith(b"this is not")
    assert not any(p.name.endswith(("-wal", "-shm")) and "corrupt" in p.name for p in tmp_path.iterdir())


def test_a5_corruption_found_while_creating_tables_is_handled_too(tmp_path, monkeypatch):
    real = ResultCache._create_tables
    seen = []

    def flaky(db):
        if not seen:
            seen.append(1)
            raise sqlite3.DatabaseError("database disk image is malformed")
        real(db)

    monkeypatch.setattr(ResultCache, "_create_tables", staticmethod(flaky))
    path = tmp_path / "cache.sqlite3"
    sqlite3.connect(path).execute("CREATE TABLE x (a)").connection.close()
    ResultCache(path).close()
    assert len(list(tmp_path.glob("cache.sqlite3.corrupt-*"))) == 1


def test_a5_a_locked_database_is_not_moved(tmp_path, monkeypatch):
    path = tmp_path / "cache.sqlite3"
    ResultCache(path).close()

    def locked(p):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(ResultCache, "_open", staticmethod(locked))
    with pytest.raises(sqlite3.OperationalError):
        ResultCache(path)
    assert path.exists() and not list(tmp_path.glob("*.corrupt-*"))


# ---- A6: settings from the environment ---------------------------------------------------


def test_a6_a_bad_int_uses_the_default_with_a_warning(monkeypatch, caplog):
    monkeypatch.setenv("MAX_EDGE", "1024px")
    with caplog.at_level(logging.WARNING, logger="image_detection.config"):
        assert Settings().max_edge == 1024
    assert "MAX_EDGE" in caplog.text


def test_a6_a_bad_float_uses_the_default(monkeypatch):
    monkeypatch.setenv("LLAMA_TIMEOUT_S", "fast")
    assert Settings().request_timeout_s == 60.0
    monkeypatch.setenv("LLAMA_TIMEOUT_S", "-3")
    assert Settings().request_timeout_s == 60.0


def test_a6_zero_concurrency_is_raised_to_one(monkeypatch):
    monkeypatch.setenv("FETCH_CONCURRENCY", "0")
    monkeypatch.setenv("LLAMA_PARALLEL", "0")
    monkeypatch.setenv("MAX_EDGE", "0")
    s = Settings()
    assert (s.fetch_concurrency, s.llama_parallel, s.max_edge) == (1, 1, 1)


def test_a6_helpers_keep_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("SOME_KNOB", raising=False)
    assert _env_int("SOME_KNOB", 7) == 7 and _env_float("SOME_KNOB", 2.5) == 2.5
    monkeypatch.setenv("IMAGE_CACHE_MAX_ROWS", "0")
    assert Settings().cache_max_rows == 0  # 0 = no limit stays valid


# ---- A7: the model download is hash-checked ----------------------------------------------


def _load_script():
    p = Path(__file__).resolve().parents[1] / "scripts" / "download_model.py"
    spec = importlib.util.spec_from_file_location("download_model_under_test", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _headers(**kv) -> Message:
    m = Message()
    for k, v in kv.items():
        m[k.replace("_", "-")] = v
    return m


SHA = hashlib.sha256(b"model bytes").hexdigest()


def test_a7_expected_hash_comes_from_the_linked_etag_then_a_plain_etag():
    dl = _load_script()
    assert dl.expected_sha256(_headers(x_linked_etag=f'"{SHA}"', etag='"abc"')) == SHA
    assert dl.expected_sha256(_headers(etag=f'W/"{SHA.upper()}"')) == SHA
    assert dl.expected_sha256(_headers(etag='"0123abcd"')) is None
    assert dl.expected_sha256(_headers()) is None
    # The CDN's final response: only X-Linked-Etag counts there (a Xet ETag is 64 hex but not the sha256).
    assert dl.expected_sha256(_headers(etag=f'"{SHA}"'), ("X-Linked-Etag",)) is None


def test_a7_verify_hash_accepts_a_match_and_sets_a_mismatch_aside(tmp_path, capsys):
    dl = _load_script()
    f = tmp_path / "m.gguf"
    f.write_bytes(b"model bytes")
    dl.verify_hash(f, SHA, "m.gguf")
    assert f.exists()
    assert "sha256 ok" in capsys.readouterr().out
    f.write_bytes(b"damaged bytes")
    with pytest.raises(SystemExit) as e:
        dl.verify_hash(f, SHA, "m.gguf")
    assert "again" in str(e.value)
    assert not f.exists() and (tmp_path / "m.gguf.bad").exists()


def test_a7_an_already_downloaded_damaged_file_is_caught_on_rerun(tmp_path, monkeypatch):
    dl = _load_script()
    monkeypatch.setattr(dl, "DEST", tmp_path)
    (tmp_path / "x.gguf").write_bytes(b"damaged bytes")
    monkeypatch.setattr(dl, "remote_info", lambda url: (len(b"damaged bytes"), SHA))
    monkeypatch.setattr(dl, "REPO", "r/r")
    with pytest.raises(SystemExit):
        dl.download("x.gguf")
    assert not (tmp_path / "x.gguf").exists()


def test_a7_without_a_hash_the_size_check_stands(tmp_path, monkeypatch, capsys):
    dl = _load_script()
    monkeypatch.setattr(dl, "DEST", tmp_path)
    (tmp_path / "x.gguf").write_bytes(b"abc")
    monkeypatch.setattr(dl, "remote_info", lambda url: (3, None))
    dl.download("x.gguf")
    assert "no sha256" in capsys.readouterr().out
