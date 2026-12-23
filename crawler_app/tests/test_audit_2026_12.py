"""Audit 2026-12 regressions: lone surrogates in file names, matches.json flush spacing, settings that do
not parse, cleanup that never returns, the final match count, the history list and the folder scan's
read-ahead. Folder runs only, so no browser is needed."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import zipfile
import io

import httpx
import pytest
from conftest import _shape
from fastapi.testclient import TestClient
from test_runs import _folder_run

from crawler_app import runs as runs_mod
from crawler_app import server as server_mod
from crawler_app.config import AppSettings
from crawler_app.runs import Run, RunManager, RunOptions
from crawler_app.server import create_app
from crawler_app.storage import RunStorage

LOCAL = "http://127.0.0.1:8000"
# A file name cut in the middle of an emoji (NTFS allows it): Python gives a str with a lone surrogate.
BAD_NAME = "red-" + chr(0xD83D) + ".jpg"


def _photos_with_bad_name(tmp_path):
    src = tmp_path / "photos"
    src.mkdir()
    _shape(src / "red-a.jpg", "circle", "red")
    try:
        _shape(src / BAD_NAME, "circle", (210, 0, 0))
    except (OSError, UnicodeError):
        pytest.skip("this file system cannot hold a lone surrogate in a file name")
    return src


async def _run_to_end(run, timeout=20):
    run.start()
    await asyncio.wait_for(run.wait(), timeout)
    return run


# ---- F1: a lone surrogate must never leave a run "running" ------------------------------------------


def test_a_lone_surrogate_in_a_file_name_does_not_leave_the_run_running(tmp_path, fake_service):
    src = _photos_with_bad_name(tmp_path)
    run = asyncio.run(_run_to_end(_folder_run(tmp_path, fake_service, src)))
    assert run.status == "done", run.message
    folder = run.storage.folder
    doc = json.loads((folder / "matches.json").read_text(encoding="utf-8"))
    assert doc["status"] == "done" and len(doc["matches"]) == 2
    assert any(BAD_NAME in m["url"] for m in doc["matches"])  # the escape reads back as the same text
    assert not list(folder.glob("*.part"))


def test_matches_json_and_zip_survive_a_lone_surrogate(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    st = RunStorage(folder, {"status": "done", "start_url": "x" + chr(0xD83D)})
    st.write_manifest()
    assert json.loads((folder / "matches.json").read_text(encoding="utf-8"))["start_url"] == "x" + chr(0xD83D)
    st.entries.append({"file": "a.jpg", "url": BAD_NAME, "confidence": 0.9})
    (folder / "a.jpg").write_bytes(b"x")
    with zipfile.ZipFile(io.BytesIO(b"".join(st.iter_zip(0.0)))) as zf:
        assert json.loads(zf.read("matches.json"))["matches"][0]["url"] == BAD_NAME


def test_routes_and_events_survive_a_lone_surrogate_in_a_match_url(tmp_path, fake_service):
    src = _photos_with_bad_name(tmp_path)
    out = tmp_path / "out"
    app = create_app(AppSettings(output_dir=out), service=fake_service, browser=object())
    with TestClient(app, base_url=LOCAL) as c:
        body = {"folder": str(src), "tag": {"id": "red_shape", "rubric": "red"}, "threshold": 0.8,
                "near_duplicates": "off"}  # its pictures are the same red circle
        run_id = c.post("/api/runs", json=body).json()["run_id"]
        run = app.state.manager.get(run_id)
        for _ in range(300):
            if run.finished:
                break
            time.sleep(0.05)
        assert run.status == "done", run.status
        snap = c.get(f"/api/runs/{run_id}")
        assert snap.status_code == 200 and any(BAD_NAME in m["url"] for m in snap.json()["matches"])
        events = c.get(f"/api/runs/{run_id}/events")
        assert events.status_code == 200 and "event: snapshot" in events.text
        listed = c.get("/api/history")
        assert listed.status_code == 200 and listed.json()[0]["matches"] == 2
        name = listed.json()[0]["id"]
        assert c.get(f"/api/history/{name}").status_code == 200
        assert c.get(f"/api/runs/{run_id}/zip").status_code == 200


def test_a_failure_that_is_not_an_os_error_still_ends_the_run(tmp_path, fake_service, monkeypatch):
    src = tmp_path / "photos"
    src.mkdir()
    _shape(src / "red.jpg", "circle", "red")
    real = RunStorage.write_manifest

    def write_manifest(self):
        if self.meta.get("status") != "running":  # the final write
            raise ValueError("not a disk problem")
        return real(self)

    monkeypatch.setattr(RunStorage, "write_manifest", write_manifest)
    run = asyncio.run(_run_to_end(_folder_run(tmp_path, fake_service, src)))
    assert run.status == "done" and "could not be written" in run.message


# ---- F2: flushes are spaced out when they are slow ----------------------------------------------------


def test_slow_manifest_flushes_are_spaced_out(monkeypatch):
    monkeypatch.setattr(runs_mod, "TICK_S", 0.02)

    class SlowStorage:
        dirty = True
        calls = 0

        def flush(self):
            self.calls += 1
            time.sleep(0.03)  # 10 x 0.03 s = at least 0.3 s before the next one

    async def go():
        run = Run("r", RunOptions(url="", tag_id="t", rubric="r"), AppSettings(), None, None)
        run.storage = SlowStorage()
        ticker = asyncio.create_task(run._ticker())
        await asyncio.sleep(1.0)
        ticker.cancel()
        return run.storage.calls

    calls = asyncio.run(go())
    assert 1 <= calls <= 5  # every tick would be about 20


def test_a_failed_flush_is_retried_on_the_next_tick(monkeypatch):
    monkeypatch.setattr(runs_mod, "TICK_S", 0.02)

    class FailingStorage:
        dirty = True
        calls = 0

        def flush(self):
            self.calls += 1
            time.sleep(0.03)
            raise OSError(5, "I/O error")

    async def go():
        run = Run("r", RunOptions(url="", tag_id="t", rubric="r"), AppSettings(), None, None)
        run.storage = FailingStorage()
        ticker = asyncio.create_task(run._ticker())
        await asyncio.sleep(0.6)
        ticker.cancel()
        return run.storage.calls

    assert asyncio.run(go()) >= 5  # spaced out like a successful flush it would be about 2


# ---- F3: settings that are wrong or do not parse -------------------------------------------------------


def test_settings_are_clamped_and_unparsable_values_fall_back(monkeypatch, caplog):
    monkeypatch.setenv("CRAWLER_FETCH_CONCURRENCY", "0")
    monkeypatch.setenv("CLASSIFY_IN_FLIGHT", "abc")
    monkeypatch.setenv("CRAWLER_FETCH_TIMEOUT_S", "-5")
    monkeypatch.setenv("PAGE_TIMEOUT_S", "soon")
    monkeypatch.setenv("CRAWLER_MAX_IMAGE_BYTES", "0")
    monkeypatch.setenv("MAX_SCROLL_STEPS", "-3")
    with caplog.at_level("WARNING"):
        s = AppSettings()
    assert s.fetch_concurrency == 1  # zero workers would block the run for ever
    assert s.classify_in_flight == 0  # "abc": the default (0 = automatic)
    assert s.fetch_timeout_s == 20.0 and s.page_timeout_s == 30.0
    assert s.max_image_bytes >= 1 and s.max_scroll_steps >= 0
    assert "CLASSIFY_IN_FLIGHT" in caplog.text


# ---- F4: cleanup that never returns --------------------------------------------------------------------


class _HungContext:
    async def close(self):
        await asyncio.Event().wait()


def test_a_context_that_never_closes_does_not_hang_the_run_or_shutdown(tmp_path, fake_service, monkeypatch):
    monkeypatch.setattr(runs_mod, "CLEANUP_TIMEOUT_S", 0.3)
    src = tmp_path / "photos"
    src.mkdir()
    _shape(src / "red.jpg", "circle", "red")

    async def go():
        run = _folder_run(tmp_path, fake_service, src)
        run._context = _HungContext()
        mgr = RunManager(run.s, fake_service, None)
        mgr.runs[run.id] = run
        run.start()
        await asyncio.wait_for(run.wait(), 5)  # the old code waited here for ever
        assert run.status == "done"
        await asyncio.wait_for(mgr.shutdown(), 5)

    asyncio.run(go())


def test_shutdown_waits_for_a_save_in_progress_so_the_manifest_lists_it(tmp_path, fake_service, monkeypatch):
    monkeypatch.setattr(runs_mod, "CLEANUP_TIMEOUT_S", 0.2)  # shorter than the save: shutdown must not give up on it
    src = tmp_path / "photos"
    src.mkdir()
    _shape(src / "red.jpg", "circle", "red")
    real = RunStorage._write_file
    started = threading.Event()

    def slow_save(self, img):  # the file write: the slow part of a save
        started.set()
        time.sleep(0.8)
        return real(self, img)

    monkeypatch.setattr(RunStorage, "_write_file", slow_save)

    async def go():
        run = _folder_run(tmp_path, fake_service, src)
        run._context = _HungContext()
        mgr = RunManager(run.s, fake_service, None)
        mgr.runs[run.id] = run
        run.start()
        while not started.is_set():
            await asyncio.sleep(0.01)
        await asyncio.wait_for(mgr.shutdown(), 10)
        return run

    run = asyncio.run(go())
    assert run.finished
    doc = json.loads((run.storage.folder / "matches.json").read_text(encoding="utf-8"))
    assert doc["status"] == "cancelled" and len(doc["matches"]) == 1


def test_the_cancel_request_returns_while_cleanup_hangs_and_the_run_still_ends(tmp_path, fake_service, monkeypatch):
    monkeypatch.setattr(runs_mod, "CLEANUP_TIMEOUT_S", 0.3)
    src = tmp_path / "photos"
    src.mkdir()
    _shape(src / "red.jpg", "circle", "red")
    real_init, real_save = Run.__init__, RunStorage._write_file
    started = threading.Event()

    def init(self, *a, **k):
        real_init(self, *a, **k)
        self._context = _HungContext()  # closing it never returns

    def slow_save(self, img):  # the file write: the slow part of a save
        started.set()
        time.sleep(1.2)  # the run is still waiting for this (cleanup) when the Cancel request gives up
        return real_save(self, img)

    monkeypatch.setattr(Run, "__init__", init)
    monkeypatch.setattr(RunStorage, "_write_file", slow_save)

    async def go():
        app = create_app(AppSettings(output_dir=tmp_path / "out"), service=fake_service, browser=object())
        mgr = app.state.manager = RunManager(AppSettings(output_dir=tmp_path / "out"), fake_service, object())
        run = mgr.create(RunOptions(url="", tag_id="red_shape", rubric="red", threshold=0.8, folder=str(src)))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=LOCAL) as client:
            while not started.is_set():  # the run is active, saving
                await asyncio.sleep(0.01)
            assert not run.finished
            began = time.monotonic()
            r = await asyncio.wait_for(client.post(f"/api/runs/{run.id}/cancel"), 5)
            took = time.monotonic() - began
            assert r.status_code == 200 and took < 1.0  # returned at the bound, not when the cleanup ended
            assert not run.finished  # still saving: the request gave up, the run was not cancelled again
            await asyncio.wait_for(run.wait(), 10)
        return run

    run = asyncio.run(go())
    assert run.status == "cancelled"
    assert json.loads((run.storage.folder / "matches.json").read_text(encoding="utf-8"))["status"] == "cancelled"


def test_a_cancel_that_times_out_waiting_still_lets_the_run_finish(tmp_path, fake_service, monkeypatch):
    monkeypatch.setattr(runs_mod, "CLEANUP_TIMEOUT_S", 0.1)
    src = tmp_path / "photos"
    src.mkdir()
    _shape(src / "red.jpg", "circle", "red")
    real = RunStorage._write_file
    started = threading.Event()

    def slow_save(self, img):  # the file write: the slow part of a save
        started.set()
        time.sleep(0.6)  # the run is still waiting for this when the Cancel request gives up waiting
        return real(self, img)

    monkeypatch.setattr(RunStorage, "_write_file", slow_save)

    async def go():
        run = _folder_run(tmp_path, fake_service, src)
        run.start()
        while not started.is_set():
            await asyncio.sleep(0.01)
        run.cancel()
        assert await run.wait_bounded() is False  # gave up waiting; the run itself was left alone
        await asyncio.wait_for(run.wait(), 10)
        return run

    run = asyncio.run(go())
    assert run.status == "cancelled"
    assert json.loads((run.storage.folder / "matches.json").read_text(encoding="utf-8"))["status"] == "cancelled"


def test_close_quietly_gives_up_on_a_close_that_never_returns(monkeypatch):
    monkeypatch.setattr(runs_mod, "CLEANUP_TIMEOUT_S", 0.1)

    async def go():
        await asyncio.wait_for(runs_mod.close_quietly("browser", _HungContext().close), 3)

        async def broken():
            raise RuntimeError("already gone")

        await runs_mod.close_quietly("browser", broken)  # logged, never raised

    asyncio.run(go())


# ---- F6: the final match count -------------------------------------------------------------------------


def test_final_match_count_includes_saves_that_finished_after_a_cancel(tmp_path, fake_service, monkeypatch):
    src = tmp_path / "photos"
    src.mkdir()
    _shape(src / "red.jpg", "circle", "red")
    real = RunStorage._write_file
    started = threading.Event()

    def slow_save(self, img):  # the file write: the slow part of a save
        started.set()
        time.sleep(0.4)
        return real(self, img)

    monkeypatch.setattr(RunStorage, "_write_file", slow_save)

    async def go():
        run = _folder_run(tmp_path, fake_service, src)
        run.start()
        while not started.is_set():
            await asyncio.sleep(0.01)
        run.cancel()
        await asyncio.wait_for(run.wait(), 10)
        return run

    run = asyncio.run(go())
    assert run.status == "cancelled" and len(run.matches) == 1
    assert run.stats["matches"] == 1
    doc = json.loads((run.storage.folder / "matches.json").read_text(encoding="utf-8"))
    assert doc["stats"]["matches"] == len(doc["matches"]) == 1


# ---- F7: the history list -------------------------------------------------------------------------------


def _manifest(out, name, doc):
    folder = out / name
    folder.mkdir(parents=True)
    (folder / "matches.json").write_text(json.dumps(doc), encoding="utf-8")


def test_one_odd_matches_json_does_not_empty_the_history_list(tmp_path, fake_service):
    out = tmp_path / "out"
    _manifest(out, "2026-11-01_1200_a_good", {"status": "done", "started": "2026-11-01T12:00:00", "matches": []})
    _manifest(out, "2026-11-02_1200_b_tag", {"status": "done", "started": "2026-11-02T12:00:00", "tag": "x"})
    _manifest(out, "2026-11-03_1200_c_count", {"status": "done", "started": "2026-11-03T12:00:00", "matches": 5})
    with TestClient(create_app(AppSettings(output_dir=out), service=fake_service, browser=object()), base_url=LOCAL) as c:
        r = c.get("/api/history")
        assert r.status_code == 200
        assert [h["id"] for h in r.json()] == ["2026-11-01_1200_a_good"]


def test_non_text_timestamps_do_not_break_the_history_sort(tmp_path, fake_service):
    out = tmp_path / "out"
    _manifest(out, "2026-11-01_1200_a_good", {"status": "done", "started": "2026-11-01T12:00:00", "matches": []})
    _manifest(out, "2026-11-02_1200_b_num", {"status": "done", "started": 5, "finished": ["x"], "matches": []})
    with TestClient(create_app(AppSettings(output_dir=out), service=fake_service, browser=object()), base_url=LOCAL) as c:
        r = c.get("/api/history")
        assert r.status_code == 200 and sorted(h["id"] for h in r.json()) == ["2026-11-01_1200_a_good", "2026-11-02_1200_b_num"]


def test_a_history_name_with_a_trailing_newline_is_not_a_run_folder(tmp_path, fake_service):
    out = tmp_path / "out"
    _manifest(out, "plain", {"status": "done", "matches": []})
    with TestClient(create_app(AppSettings(output_dir=out), service=fake_service, browser=object()), base_url=LOCAL) as c:
        assert c.get("/api/history/plain").status_code == 200
        assert c.get("/api/history/plain%0A").status_code == 404
    assert server_mod._FOLDER_RE.fullmatch("plain\n") is None


# ---- P1: the folder scan reads a few files ahead --------------------------------------------------------


def _numbered_photos(tmp_path, n, bad_at=None):
    src = tmp_path / "photos"
    src.mkdir()
    for i in range(n):
        if i == bad_at:
            (src / f"red-{i:02d}.jpg").write_bytes(b"this is not an image")
        else:
            _shape(src / f"red-{i:02d}.jpg", "circle", (160 + 9 * i, 0, 0), (640 + 16 * i, 480))  # all different, none a duplicate
    return src


def test_read_ahead_keeps_file_order_and_counts(tmp_path, fake_service, monkeypatch):
    src = _numbered_photos(tmp_path, 8, bad_at=3)
    accepted: list[str] = []
    real_accept = Run._accept

    async def accept(self, img, q, **kwargs):
        accepted.append(img.url.rsplit("\\", 1)[-1].rsplit("/", 1)[-1])
        await real_accept(self, img, q, **kwargs)

    monkeypatch.setattr(Run, "_accept", accept)
    run = asyncio.run(_run_to_end(_folder_run(tmp_path, fake_service, src)))
    assert run.status == "done", run.message
    assert accepted == [f"red-{i:02d}.jpg" for i in range(8) if i != 3]
    assert run.stats["images_found"] == 8 and run.stats["fetch_errors"] == 1 and run.stats["images_fetched"] == 7
    assert run.stats["classified"] == 7 and run.stats["matches"] == len(run.matches)
    assert any("red-03" in e for e in run.errors)


def test_read_ahead_is_four_files_and_pause_stops_new_reads(tmp_path, fake_service, monkeypatch):
    src = _numbered_photos(tmp_path, 10)
    gate = threading.Event()
    started: list[str] = []
    real_read = runs_mod._read_local_image

    def read(path, root, max_bytes):
        started.append(path.name)
        gate.wait(10)
        return real_read(path, root, max_bytes)

    monkeypatch.setattr(runs_mod, "_read_local_image", read)

    async def go():
        run = _folder_run(tmp_path, fake_service, src)
        run.start()
        await asyncio.sleep(0.5)
        assert len(started) == 4  # a window of four, not the whole folder at once
        run.pause()
        gate.set()  # the reads already started finish
        await asyncio.sleep(0.5)
        assert run.status == "paused" and len(started) == 4 and run.stats["images_found"] <= 1
        run.resume()
        await asyncio.wait_for(run.wait(), 20)
        return run

    run = asyncio.run(go())
    assert run.status == "done" and len(started) == 10 and run.stats["images_found"] == 10


def test_cancel_leaves_no_read_tasks_behind(tmp_path, fake_service, monkeypatch):
    src = _numbered_photos(tmp_path, 10)
    gate = threading.Event()
    real_read = runs_mod._read_local_image

    def read(path, root, max_bytes):
        gate.wait(10)
        return real_read(path, root, max_bytes)

    monkeypatch.setattr(runs_mod, "_read_local_image", read)

    async def go():
        run = _folder_run(tmp_path, fake_service, src)
        run.start()
        await asyncio.sleep(0.3)
        run.cancel()
        gate.set()
        await asyncio.wait_for(run.wait(), 10)
        await asyncio.sleep(0.1)
        return run, [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]

    run, left = asyncio.run(go())
    assert run.status == "cancelled" and left == []
