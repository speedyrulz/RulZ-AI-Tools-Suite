"""Open items 2026-12: host/origin protection and size caps on the standalone server (O1), a row cap on the
result cache (O2)."""

from __future__ import annotations

import base64
import sqlite3

import httpx
from fastapi.testclient import TestClient
from test_service import RUBRIC_A, FakeLlama, png_b64

from image_detection.cache import ResultCache, TagResult
from image_detection.config import Settings
from image_detection.llm import LlamaClient
from image_detection.server import create_app
from image_detection.service import DetectionService

TAGS = [{"id": "red_disc", "rubric": RUBRIC_A}]
LOCAL = "http://127.0.0.1:8090"


def _app(tmp_path, fake=None, **settings):
    fake = fake or FakeLlama()
    s = Settings(cache_path=tmp_path / "cache.sqlite3", llama_url="http://llama", **settings)
    llama = LlamaClient(s, httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)))
    return s, DetectionService(s, llama=llama), fake


def _post(c, images, **kw):
    return c.post("/classify", json={"images": images, "tags": TAGS}, **kw)


# ---- O1a: Host and Origin ---------------------------------------------------------------------------


def test_a_foreign_host_is_refused(tmp_path):
    s, svc, _ = _app(tmp_path)
    with TestClient(create_app(s, svc), base_url="http://evil.example:8090") as c:
        r = c.get("/health")
        assert r.status_code == 403
        assert _post(c, [{"id": "a", "data_b64": png_b64()}]).status_code == 403


def test_loopback_hosts_are_served(tmp_path):
    s, svc, _ = _app(tmp_path)
    for base in (LOCAL, "http://localhost:8090", "http://[::1]:8090"):
        with TestClient(create_app(s, svc), base_url=base) as c:
            assert c.get("/health").status_code == 200


def test_a_cross_site_post_is_refused_but_a_same_site_one_is_not(tmp_path):
    s, svc, _ = _app(tmp_path)
    with TestClient(create_app(s, svc), base_url=LOCAL) as c:
        img = [{"id": "a", "data_b64": png_b64()}]
        r = _post(c, img, headers={"Origin": "http://evil.example"})
        assert r.status_code == 403
        r = _post(c, img, headers={"Origin": LOCAL})
        assert r.status_code == 200 and r.json()["results"]["a"]["status"] == "ok"


def test_an_allowed_host_and_star_are_served(tmp_path):
    s, svc, _ = _app(tmp_path)
    with TestClient(create_app(s, svc, allowed_hosts=["pc.lan"]), base_url="http://pc.lan:8090") as c:
        assert c.get("/health").status_code == 200
    with TestClient(create_app(s, svc, allowed_hosts=["pc.lan"]), base_url="http://other.lan:8090") as c:
        assert c.get("/health").status_code == 403
    with TestClient(create_app(s, svc, allowed_hosts=["*"]), base_url="http://anything:8090") as c:
        assert c.get("/health").status_code == 200


def test_allowed_hosts_come_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("IMAGE_DETECTION_ALLOWED_HOSTS", "a.lan, pc.lan")
    s, svc, _ = _app(tmp_path)
    with TestClient(create_app(s, svc), base_url="http://pc.lan:8090") as c:
        assert c.get("/health").status_code == 200


# ---- O1b/c: size caps -------------------------------------------------------------------------------


def test_an_oversize_base64_image_fails_only_itself(tmp_path):
    s, svc, fake = _app(tmp_path, max_image_bytes=10_000)
    big = "A" * 20_000  # base64 of ~15 kB: over the 10 kB cap, and never decoded
    with TestClient(create_app(s, svc), base_url=LOCAL) as c:
        r = _post(c, [{"id": "big", "data_b64": big}, {"id": "ok", "data_b64": png_b64((400, 300))}])
        assert r.status_code == 200
        res = r.json()["results"]
        assert res["big"] == {"status": "error", "cached": False, "message": "image too large"}
        assert res["ok"]["status"] == "ok"
        assert len(fake.requests) == 1


def test_a_data_url_just_under_the_cap_is_accepted(tmp_path):
    b64 = png_b64((400, 300))
    s, svc, _ = _app(tmp_path, max_image_bytes=len(b64) * 3 // 4 + 2)
    with TestClient(create_app(s, svc), base_url=LOCAL) as c:
        r = _post(c, [{"id": "a", "data_b64": "data:image/png;base64," + b64}])
        assert r.json()["results"]["a"]["status"] == "ok"


def test_an_oversize_content_length_gets_413_before_the_body_is_read(tmp_path):
    s, svc, _ = _app(tmp_path, max_image_bytes=1000, max_images_per_call=2)
    limit = 2 * (1000 // 3 * 4 + 4) + 1024 * 1024
    with TestClient(create_app(s, svc), base_url=LOCAL) as c:
        r = c.post("/classify", content=b"{}", headers={"Content-Length": str(limit + 1000), "Content-Type": "application/json"})
        assert r.status_code == 413
        small = _post(c, [{"id": "a", "data_b64": png_b64()}])
        assert small.status_code != 413


# ---- O2: the cache row cap --------------------------------------------------------------------------


def _fill(path, n, t0=1000.0):
    """A cache file with n rows per table, row i created at t0 + i."""
    db = sqlite3.connect(str(path))
    c = ResultCache(path)  # creates the tables
    c.close()
    for i in range(n):
        db.execute("INSERT INTO results VALUES (?,?,?,?,?,?,?)", (f"img{i}", "r", "m", 1, 0.9, "e", t0 + i))
        db.execute("INSERT INTO prepared VALUES (?,?,?,?)", (f"raw{i}", "k", f"p{i}", t0 + i))
        db.execute("INSERT INTO expansions VALUES (?,?,?,?,?)", (f"t{i}", "m", "id", "rub", t0 + i))
    db.commit()
    db.close()


def _count(path, table):
    db = sqlite3.connect(str(path))
    try:
        return db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    finally:
        db.close()


def test_rows_over_the_cap_are_dropped_oldest_first(tmp_path):
    path = tmp_path / "c.sqlite3"
    _fill(path, 50)
    cache = ResultCache(path, max_rows=20)
    try:
        for table in ("results", "prepared", "expansions"):
            assert _count(path, table) == 20
        assert cache.get_many("img49", ["r"], "m")  # the newest are kept
        assert not cache.get_many("img29", ["r"], "m")  # the oldest are gone
        assert cache.get_many("img30", ["r"], "m")
        assert cache.get_prepared("raw49", "k") == "p49" and cache.get_prepared("raw0", "k") is None
        assert cache.get_expansion("t49", "m") and cache.get_expansion("t0", "m") is None
    finally:
        cache.close()


def test_a_cache_under_the_cap_is_left_alone(tmp_path):
    path = tmp_path / "c.sqlite3"
    _fill(path, 10)
    ResultCache(path, max_rows=10).close()
    ResultCache(path, max_rows=500).close()
    for table in ("results", "prepared", "expansions"):
        assert _count(path, table) == 10


def test_zero_means_no_limit(tmp_path):
    path = tmp_path / "c.sqlite3"
    _fill(path, 30)
    ResultCache(path, max_rows=0).close()
    ResultCache(path).close()
    assert _count(path, "results") == 30


def test_the_service_passes_the_setting_and_it_comes_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("IMAGE_CACHE_MAX_ROWS", "7")
    assert Settings().cache_max_rows == 7
    monkeypatch.delenv("IMAGE_CACHE_MAX_ROWS")
    assert Settings().cache_max_rows == 300000
    path = tmp_path / "c.sqlite3"
    _fill(path, 30)
    DetectionService(Settings(cache_path=path, cache_max_rows=12)).cache.close()
    assert _count(path, "results") == 12


def test_a_database_from_1_6_0_without_the_indexes_opens_and_gets_them(tmp_path):
    path = tmp_path / "old.sqlite3"
    db = sqlite3.connect(str(path))
    db.executescript(
        """
        CREATE TABLE results (image_hash TEXT NOT NULL, rubric_hash TEXT NOT NULL, model_id TEXT NOT NULL,
            match INTEGER NOT NULL, confidence REAL NOT NULL, evidence TEXT NOT NULL, created_at REAL NOT NULL,
            PRIMARY KEY (image_hash, rubric_hash, model_id));
        CREATE TABLE expansions (tag_text TEXT NOT NULL, model_id TEXT NOT NULL, tag_id TEXT NOT NULL,
            rubric TEXT NOT NULL, created_at REAL NOT NULL, PRIMARY KEY (tag_text, model_id));
        CREATE TABLE prepared (raw_hash TEXT NOT NULL, prep_key TEXT NOT NULL, prepared_hash TEXT NOT NULL,
            created_at REAL NOT NULL, PRIMARY KEY (raw_hash, prep_key));
        """
    )
    for i in range(5):
        db.execute("INSERT INTO results VALUES (?,?,?,?,?,?,?)", (f"i{i}", "r", "m", 1, 0.8, "old", float(i)))
    db.commit()
    db.close()
    cache = ResultCache(path, max_rows=3)
    try:
        assert not cache.get_many("i0", ["r"], "m") and cache.get_many("i4", ["r"], "m")["r"].evidence == "old"
        cache.put_many("new", "m", {"r": TagResult(True, 0.5, "e")})
    finally:
        cache.close()
    db = sqlite3.connect(str(path))
    names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    db.close()
    assert {"results_created", "prepared_created"} <= names


def test_a_prune_that_fails_never_stops_the_cache_opening(tmp_path):
    path = tmp_path / "c.sqlite3"
    _fill(path, 10)

    class Failing:
        def __init__(self, db):
            self._db = db

        def execute(self, *a, **k):
            raise sqlite3.OperationalError("database is locked")

    cache = ResultCache(path)
    real = cache._db
    cache._db = Failing(real)
    cache._prune(3)  # logs warnings, raises nothing
    cache._db = real
    cache.close()
    assert _count(path, "results") == 10


# ---- review round: origin with "*", chunked bodies, the decoded-size check, wrapped base64 -----------


def test_star_allows_any_host_but_still_refuses_a_cross_site_post(tmp_path):
    s, svc, _ = _app(tmp_path)
    with TestClient(create_app(s, svc, allowed_hosts=["*"]), base_url="http://pc.lan:8090") as c:
        img = [{"id": "a", "data_b64": png_b64()}]
        assert _post(c, img, headers={"Origin": "http://evil.example"}).status_code == 403
        assert _post(c, img).status_code == 200


def test_a_post_without_content_length_is_refused(tmp_path):
    s, svc, _ = _app(tmp_path)
    with TestClient(create_app(s, svc), base_url=LOCAL) as c:

        def chunks():
            yield b'{"images": [], '
            yield b'"tags": []}'

        r = c.post("/classify", content=chunks(), headers={"Content-Type": "application/json"})
        assert r.status_code == 411


def test_an_image_just_over_the_cap_fails_after_decoding(tmp_path):
    b64 = png_b64((400, 300))
    n = len(base64.b64decode(b64))
    s, svc, fake = _app(tmp_path, max_image_bytes=n - 1)  # its base64 is inside the slack, its bytes are not
    with TestClient(create_app(s, svc), base_url=LOCAL) as c:
        r = _post(c, [{"id": "a", "data_b64": b64}])
        assert r.json()["results"]["a"] == {"status": "error", "cached": False, "message": "image too large"}
        assert fake.requests == []


def test_base64_wrapped_with_crlf_at_the_cap_is_accepted(tmp_path):
    # Noise, so the file is big (~360 kB) and its line breaks (~11 kB) dwarf the fixed 128-character slack.
    import io
    import random

    from PIL import Image

    rnd = random.Random(0)
    im = Image.frombytes("RGB", (400, 300), bytes(rnd.getrandbits(8) for _ in range(400 * 300 * 3)))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode()
    wrapped = "\r\n".join(b64[i : i + 64] for i in range(0, len(b64), 64))
    s, svc, _ = _app(tmp_path, max_image_bytes=len(raw), max_images_per_call=1)
    with TestClient(create_app(s, svc), base_url=LOCAL) as c:
        r = _post(c, [{"id": "a", "data_b64": wrapped}])
        assert r.status_code == 200
        assert r.json()["results"]["a"]["status"] == "ok"
