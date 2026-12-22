"""1.12.0 feature 6: every run writes seen.json.gz, and "Run again, new images only" skips what an earlier run saw."""

from __future__ import annotations

import asyncio
import gzip
import json
import threading

from review_support import BLUE, GREEN, PURPLE, RED, YELLOW, PicFake, make_client, photos, run_folder, settings, sha_of, wait_final, wait_until, write_pic

from crawler_app.runs import Run, RunOptions
from crawler_app.seen import SeenSet, load_seen
from review_support import TAG


def _seen(folder):
    return json.loads(gzip.decompress((folder / "seen.json.gz").read_bytes()).decode("utf-8"))


def test_a_finished_run_writes_seen_json_gz_with_every_hash_it_read(tmp_path):
    src = photos(tmp_path, red=RED, green=GREEN, blue=BLUE)
    run = run_folder(tmp_path, PicFake(), src)
    doc = _seen(run.storage.folder)
    assert doc["version"] == 1 and doc["urls"] == []  # a folder scan keeps no addresses
    assert sorted(doc["sha256"]) == sorted(sha_of(c) for c in (RED, GREEN, BLUE))
    assert not list(run.storage.folder.glob("*.part"))
    assert load_seen(run.storage.folder) == (set(), set(doc["sha256"]))


def test_a_cancelled_run_has_a_seen_file_too(tmp_path):
    src = photos(tmp_path, red=RED, green=GREEN)
    write_pic(src, "tiny", BLUE, size=(20, 20))  # skipped: finished with
    svc = PicFake()
    run = Run("t1", RunOptions(url="", folder=str(src), tags=[dict(TAG, threshold=0.7)]), settings(tmp_path), svc, browser=None)

    async def go():
        svc.gate = asyncio.Event()  # the model never answers
        run.start()
        while run.stats["images_fetched"] < 3:
            await asyncio.sleep(0.02)
        run.cancel()
        await asyncio.wait_for(run.wait(), 30)

    asyncio.run(go())
    assert run.status == "cancelled"
    # the two the model never answered for are not in it: "Run again, new images only" checks them
    assert _seen(run.storage.folder)["sha256"] == [sha_of(BLUE, (20, 20))]


def test_seen_set_is_bounded_and_keeps_only_web_addresses(tmp_path):
    s = SeenSet()
    s.add_urls(["https://a/x.png", "data:image/png;base64,AAAA", "ftp://x", "https://a/" + "x" * 3000, "https://a/x.png"])
    assert s.urls == {"https://a/x.png"} and s.dirty
    s.write(tmp_path)
    assert not s.dirty and load_seen(tmp_path) == ({"https://a/x.png"}, set())
    assert load_seen(tmp_path / "nowhere") is None  # a run from before 1.12.0
    (tmp_path / "seen.json.gz").write_bytes(b"not gzip")
    assert load_seen(tmp_path) is None


def test_run_again_skips_pictures_seen_by_hash_and_chains(tmp_path):
    src = photos(tmp_path, red=RED, green=GREEN, blue=BLUE)
    svc = PicFake()
    first = run_folder(tmp_path, svc, src)
    name = first.storage.folder.name
    assert len(svc.seen) == 3
    write_pic(src, "yellow", YELLOW)  # one new picture
    with make_client(tmp_path, svc) as c:
        item = next(i for i in c.get("/api/history").json() if i["id"] == name)
        assert item["has_seen"] is True
        r = c.post(f"/api/history/{name}/rerun-new")
        assert r.status_code == 200, r.text
        second = wait_final(c, r.json()["run_id"])
        assert second["status"] == "done"
        assert second["stats"]["seen_before"] == 3 and second["stats"]["classified"] == 1
        assert second["options"]["skip_seen_from"] == name and second["options"]["folder"] == str(src.resolve())
        assert len(svc.seen) == 4 and svc.seen[-1] == sha_of(YELLOW)  # only the new one was judged
        assert second["folder"] != first.storage.folder.name
        # its own list includes what it skipped, so the chain goes on
        name2 = second["folder"].replace("\\", "/").rsplit("/", 1)[1]
        assert sorted(_seen(first.storage.folder.parent / name2)["sha256"]) == sorted(sha_of(x) for x in (RED, GREEN, BLUE, YELLOW))
        third = wait_final(c, c.post(f"/api/history/{name2}/rerun-new").json()["run_id"])
        assert third["stats"]["seen_before"] == 4 and third["stats"]["classified"] == 0
    assert len(svc.seen) == 4
    # the old run is as it was
    assert sorted(_seen(first.storage.folder)["sha256"]) == sorted(sha_of(x) for x in (RED, GREEN, BLUE))


def test_a_run_from_before_1_12_downloads_everything_again(tmp_path):
    src = photos(tmp_path, red=RED, green=GREEN)
    svc = PicFake()
    first = run_folder(tmp_path, svc, src)
    (first.storage.folder / "seen.json.gz").unlink()  # as a 1.11.0 run is
    with make_client(tmp_path, svc) as c:
        item = next(i for i in c.get("/api/history").json() if i["id"] == first.storage.folder.name)
        assert item["has_seen"] is False
        r = c.post(f"/api/history/{item['id']}/rerun-new")
        assert r.status_code == 200
        second = wait_final(c, r.json()["run_id"])
    assert second["status"] == "done" and second["stats"]["seen_before"] == 0 and second["stats"]["classified"] == 2


def test_run_again_keeps_the_duplicate_guard_and_refuses_a_recheck(tmp_path):
    src = photos(tmp_path, red=RED)
    svc = PicFake()
    first = run_folder(tmp_path, svc, src)
    name = first.storage.folder.name
    with make_client(tmp_path, svc) as c:
        svc.gate = asyncio.Event()
        write_pic(src, "new", BLUE)  # one for the model to hold, or the first re-run may end before the second is asked for
        a = c.post(f"/api/history/{name}/rerun-new")
        assert a.status_code == 200
        b = c.post(f"/api/history/{name}/rerun-new")
        assert b.status_code == 409 and "already running" in b.json()["detail"]
        c.post(f"/api/runs/{a.json()['run_id']}/cancel")
        svc.gate = None
        # a re-check has no source of its own
        folder = first.storage.folder.parent / "2026-12-13_1000_recheck_red-shape"
        folder.mkdir()
        (folder / "matches.json").write_text(json.dumps({"source": "recheck", "start_url": name, "tags": [], "matches": [],
                                                       "tag": {"id": "red_shape", "rubric": "x"}, "started": "2026-12-13T10:00:00"}),
                                             encoding="utf-8")
        r = c.post(f"/api/history/{folder.name}/rerun-new")
        assert r.status_code == 422 and "re-check" in r.json()["detail"]


def test_run_again_on_a_website_skips_addresses_before_downloading(tmp_path, site_url, fake_service):
    """Real Chromium: with Max images 3, the first run takes the first three pictures; the re-run skips those by
    address (not downloaded, not counted toward its limit) and takes the next three."""
    from crawler_app.server import create_app
    from fastapi.testclient import TestClient
    from review_support import LOCAL

    app = create_app(settings(tmp_path, fetch_concurrency=3, max_scroll_steps=15), service=fake_service)
    body = {"url": site_url, "tag": {"id": "red_shape", "rubric": "red"}, "threshold": 0.7, "max_pages": 1,
            "page_delay_s": 0.0, "max_images": 3, "near_duplicates": "off"}
    with TestClient(app, base_url=LOCAL) as c:
        first = wait_final(c, c.post("/api/runs", json=body).json()["run_id"], 90)
        assert first["status"] == "done" and first["stats"]["images_found"] == 3
        before = list(fake_service.seen_ids)
        name = first["folder"].replace("\\", "/").rsplit("/", 1)[1]
        doc = _seen(first_folder := __import__("pathlib").Path(first["folder"]))
        assert len(doc["urls"]) >= 3 and all(u.startswith("http") for u in doc["urls"])
        second = wait_final(c, c.post(f"/api/history/{name}/rerun-new").json()["run_id"], 90)
        assert second["status"] == "done", second["message"]
        assert second["stats"]["seen_before"] >= 3  # skipped by address, before any download
        assert second["stats"]["images_found"] == 3  # the next three, not the same three
        new_ids = fake_service.seen_ids[len(before):]
        assert new_ids and not set(new_ids) & set(before)
        assert second["stats"]["images_fetched"] == second["stats"]["images_found"] - second["stats"]["duplicates"]
        # a pre-1.12 run: no list, so the same three pictures come again
        (first_folder / "seen.json.gz").unlink()
        third = wait_final(c, c.post(f"/api/history/{name}/rerun-new").json()["run_id"], 90)
        assert third["stats"]["seen_before"] == 0 and third["stats"]["images_found"] == 3
        assert set(fake_service.seen_ids[len(before) + len(new_ids):]) == set(before)


# ---- review fixes 3 to 5 -----------------------------------------------------------------------------


def test_a_new_only_run_keeps_what_the_run_before_it_saw_so_a_chain_never_forgets(tmp_path):
    src = photos(tmp_path, red=RED, green=GREEN)
    svc = PicFake()
    a = run_folder(tmp_path, svc, src)
    (src / "green.png").rename(tmp_path / "green-away.png")  # B no longer comes across green
    with make_client(tmp_path, svc) as c:
        b = wait_final(c, c.post(f"/api/history/{a.storage.folder.name}/rerun-new").json()["run_id"])
        name_b = b["folder"].replace("\\", "/").rsplit("/", 1)[1]
        assert sorted(_seen(a.storage.folder.parent / name_b)["sha256"]) == sorted([sha_of(RED), sha_of(GREEN)])
        (tmp_path / "green-away.png").rename(src / "green.png")
        before = len(svc.seen)
        cc = wait_final(c, c.post(f"/api/history/{name_b}/rerun-new").json()["run_id"])
    assert len(svc.seen) == before  # C does not judge green again: A saw it
    assert cc["stats"]["seen_before"] == 2 and cc["stats"]["classified"] == 0


def test_the_ticker_and_the_final_write_of_the_seen_file_cannot_overlap(tmp_path):
    s = SeenSet()
    errors = []

    def writer(n):
        try:
            for i in range(25):
                s.add_sha(f"{n:02d}{i:062d}")
                s.write(tmp_path)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == []
    s.write(tmp_path)
    assert load_seen(tmp_path) == (set(), s.sha256) and len(s.sha256) == 200
    assert not list(tmp_path.glob("*.part"))


def test_a_seen_file_that_unpacks_to_too_much_is_read_as_no_list(tmp_path, monkeypatch, caplog):
    import crawler_app.seen as seen_mod

    monkeypatch.setattr(seen_mod, "MAX_DECOMPRESSED_BYTES", 200_000)
    body = b'{"version":1,"urls":[],"sha256":["' + b"a" * 5_000_000 + b'"]}'  # tiny when compressed, big unpacked
    (tmp_path / "seen.json.gz").write_bytes(gzip.compress(body))
    assert (tmp_path / "seen.json.gz").stat().st_size < 20_000
    with caplog.at_level("WARNING"):
        assert load_seen(tmp_path) is None
    assert "unpacks to more than" in caplog.text
    ok = gzip.compress(b'{"version":1,"urls":[],"sha256":["' + b"a" * 64 + b'"]}')
    (tmp_path / "seen.json.gz").write_bytes(ok)
    assert load_seen(tmp_path) == (set(), {"a" * 64})  # a small one is still read
    (tmp_path / "seen.json.gz").write_bytes(ok[:-12])  # cut short
    assert load_seen(tmp_path) is None


def test_a_seen_file_with_too_many_entries_is_read_as_no_list(tmp_path, monkeypatch):
    import crawler_app.seen as seen_mod

    monkeypatch.setattr(seen_mod, "MAX_ENTRIES", 3)
    (tmp_path / "seen.json.gz").write_bytes(gzip.compress(json.dumps({"version": 1, "urls": [], "sha256": list("abcd")}).encode()))
    assert load_seen(tmp_path) is None


# ---- second round -------------------------------------------------------------------------------------------


def test_the_write_budget_is_under_the_read_limit_and_the_largest_file_written_is_read_back(tmp_path, monkeypatch):
    import crawler_app.seen as seen_mod

    # as shipped: every hash the writer may hold, plus the whole budget of addresses, unpacks under the read limit
    hashes_max = seen_mod.MAX_ENTRIES * (seen_mod.MAX_SHA_LEN + 4)
    assert hashes_max < seen_mod.WRITE_BUDGET_BYTES < seen_mod.MAX_DECOMPRESSED_BYTES
    # the same proportions at a small scale, with the biggest content the writer accepts
    monkeypatch.setattr(seen_mod, "MAX_ENTRIES", 400)
    monkeypatch.setattr(seen_mod, "MAX_URL_LEN", 2000)
    monkeypatch.setattr(seen_mod, "WRITE_BUDGET_BYTES", 600_000)
    monkeypatch.setattr(seen_mod, "MAX_DECOMPRESSED_BYTES", 700_000)
    s = SeenSet()
    s.add_urls([f"https://example.com/{i:05d}/" + "x" * 1960 for i in range(400)])  # 800 KB of addresses: over budget
    for i in range(400):
        s.add_sha(f"{i:064x}")
    s.write(tmp_path)
    got = load_seen(tmp_path)
    assert got is not None  # not dropped on reading
    urls, shas = got
    assert shas == s.sha256 and 0 < len(urls) < 400 and urls <= s.urls  # all hashes, as many addresses as fit
    raw = gzip.decompress((tmp_path / "seen.json.gz").read_bytes())
    assert len(raw) <= seen_mod.WRITE_BUDGET_BYTES < seen_mod.MAX_DECOMPRESSED_BYTES


def test_a_second_gzip_member_or_trailing_bytes_make_the_list_unreadable(tmp_path):
    one = gzip.compress(b'{"version":1,"urls":[],"sha256":["' + b"a" * 64 + b'"]}')
    extra = gzip.compress(b"x" * 1000)
    for blob in (one + extra, one + b"trailing garbage", one + b"\0" * 8):
        (tmp_path / "seen.json.gz").write_bytes(blob)
        assert load_seen(tmp_path) is None
    (tmp_path / "seen.json.gz").write_bytes(one)
    assert load_seen(tmp_path) == (set(), {"a" * 64})


def test_a_hash_that_is_not_hash_sized_is_not_kept():
    s = SeenSet()
    s.add_sha("a" * 65)
    s.add_sha("b" * 64)
    assert s.sha256 == {"b" * 64}
