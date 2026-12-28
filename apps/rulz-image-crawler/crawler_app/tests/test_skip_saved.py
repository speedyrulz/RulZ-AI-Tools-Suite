"""1.20.0 feature 7: "Skip pictures already saved by past searches", through whole searches and the app's routes."""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path

import pytest
from review_support import (
    BLUE, GREEN, RED, TAG, YELLOW, PicFake, make_client, photos, png, settings, sha_of, tree_bytes, wait_final,
    wait_until, write_pic,
)
from test_audit_2026_12b_runs import SITE, Web, _cand, _pages
from test_library import old_run, sha
from test_neardup import encode, photo

import crawler_app.runs as runs_mod
from crawler_app import library, storage
from crawler_app.review import recheck_items
from crawler_app.runs import ByteBudget, Run, RunOptions
from crawler_app.seen import load_seen
from crawler_app.server import RecheckIn, RunIn, run_in_from_meta
from crawler_app.storage import set_removed


class Yes(PicFake):
    """Says yes to every picture but the solid ones PicFake knows."""

    async def classify(self, images, tags, threshold=None):
        out = await super().classify(images, tags, threshold)
        for r in out.values():
            for t in r.get("tags", {}).values():
                if t["evidence"] == "other":
                    t.update(match=True, confidence=0.95)
        return out


def scan(tmp_path, src, svc=None, during=None, budget=None, status="done", **kw) -> Run:
    run = Run("t1", RunOptions(url="", folder=str(src), tags=[dict(TAG, threshold=0.7)], **kw), settings(tmp_path),
              svc or Yes(), browser=None)
    if budget:
        run._budget = ByteBudget(budget)

    async def go():
        run.start()
        if during is not None:
            await asyncio.wait_for(during(run), 20)
        await asyncio.wait_for(run.wait(), 30)

    asyncio.run(go())
    assert run.status == status, run.message
    return run


def crawl(tmp_path, web, svc=None, **kw) -> Run:
    run = Run("w1", RunOptions(**{"url": SITE, "tags": [dict(TAG, threshold=0.7)], "page_delay_s": 0.0, **kw}),
              settings(tmp_path), svc or Yes(), web)

    async def go():
        run.start()
        await asyncio.wait_for(run.wait(), 30)

    asyncio.run(go())
    assert run.status == "done", run.message
    return run


def folder_of(tmp_path, name, **files) -> Path:
    src = tmp_path / name
    src.mkdir(exist_ok=True)
    for file, data in files.items():
        (src / f"{file}.jpg").write_bytes(data)
    return src


def listed(run) -> dict:
    return json.loads((run.storage.folder / "already_saved.json").read_text(encoding="utf-8"))


def done(stats) -> int:
    """How many of the pictures a search found ended one way or another (with a model that never fails)."""
    return sum(stats[k] for k in ("duplicates", "fetch_errors", "already_saved", "near_duplicates", "skipped",
                                  "too_small_mp", "seen_before", "classified"))


# ---- what is skipped ------------------------------------------------------------------------------------


@pytest.mark.parametrize("near", ["off", "strict"])
def test_a_second_search_skips_what_the_first_saved(tmp_path, near):
    big = photo(1)
    src = folder_of(tmp_path, "a", one=encode(big.resize((800, 600))), two=encode(photo(2)))
    first = scan(tmp_path, src, near_duplicates=near)
    assert first.stats["matches"] == 2 and not (first.storage.folder / "already_saved.json").exists()
    before = tree_bytes(first.storage.folder)
    again = folder_of(tmp_path, "b", same=encode(big.resize((800, 600))), small=encode(big.resize((400, 300))),
                      recompressed=encode(big.resize((800, 600)), quality=40), large=encode(big), new=encode(photo(3)))
    svc = Yes()
    second = scan(tmp_path, again, svc, near_duplicates=near, skip_saved=True)
    s = second.stats
    assert s["already_saved"] == 3 and s["classified"] == 2 and s["matches"] == 2 and s["near_duplicates"] == 0
    assert sorted(svc.seen) == sorted([sha(encode(big)), sha(encode(photo(3)))])  # the larger copy, and the new one
    assert s["images_found"] == done(s) == 5
    doc = listed(second)
    assert doc["version"] == 1 and doc["total"] == 3
    rows = {Path(p["url"]).stem: p for p in doc["pictures"]}
    assert {k: p["same"] for k, p in rows.items()} == {"same": True, "small": False, "recompressed": False}
    [saved] = [m["file"] for m in first.matches if m["file"].startswith("one")]
    assert {(p["run"], p["file"]) for p in doc["pictures"]} == {(first.storage.folder.name, saved)}
    assert tree_bytes(first.storage.folder) == before
    assert all("dhash" in m for m in second.matches)  # kept also with near-duplicates off
    assert second.message == "" and not list(second.storage.folder.glob("*.part"))


def test_with_the_option_off_nothing_changes(tmp_path, monkeypatch):
    src = folder_of(tmp_path, "a", one=encode(photo(1)))
    scan(tmp_path, src)
    monkeypatch.setattr(runs_mod, "fill_prints", None)  # not even looked at
    monkeypatch.setattr(runs_mod, "past_runs", None)
    second = scan(tmp_path, src)
    assert second.stats["already_saved"] == 0 and second.stats["matches"] == 1
    assert "dhash" not in second.matches[0]
    assert sorted(p.name for p in second.storage.folder.iterdir() if p.name != "_review") == sorted(
        ["matches.json", "seen.json.gz", second.matches[0]["file"]])
    assert not (tmp_path / "fingerprints.json").exists()


def test_removed_pictures_and_hidden_copies_count_as_saved_and_near_misses_do_not(tmp_path):
    big = photo(1)
    src = photos(tmp_path, red=RED, yellow=YELLOW)  # yellow: a near-miss
    (src / "a small.jpg").write_bytes(encode(big.resize((400, 300))))
    (src / "b large.jpg").write_bytes(encode(big))
    first = scan(tmp_path, src, near_duplicates="strict")
    assert first.stats["near_misses"] == 1 and first.stats["matches"] == 2 and len(first.matches) == 3  # small is hidden
    red = next(m["file"] for m in first.matches if m["sha256"] == sha_of(RED))
    set_removed(first.storage.folder, red, True)
    svc = Yes()
    second = scan(tmp_path, src, svc, skip_saved=True)
    assert svc.seen == [sha_of(YELLOW)] and second.stats["already_saved"] == 3
    # hidden copies on their own (the larger one deleted by hand)
    (first.storage.folder / next(m["file"] for m in first.matches if m["sha256"] == sha(encode(big)))).unlink()
    svc = Yes()
    scan(tmp_path, folder_of(tmp_path, "c", s=encode(big.resize((400, 300)))), svc, skip_saved=True)
    assert svc.seen == []
    # a file deleted by hand does not count any more
    (first.storage.folder / red).unlink()
    svc = Yes()
    scan(tmp_path, src, svc, skip_saved=True)
    assert sha_of(RED) in svc.seen


def test_max_images_counts_the_skipped_ones(tmp_path):
    pics = {f"p{i}": encode(photo(i, (400, 300))) for i in range(4)}
    scan(tmp_path, folder_of(tmp_path, "a", p0=pics["p0"], p1=pics["p1"]))
    run = scan(tmp_path, folder_of(tmp_path, "b", **pics), max_images=3, skip_saved=True)
    assert run.stats["images_found"] == done(run.stats) == 3
    assert run.stats["already_saved"] == 2 and run.stats["classified"] == 1 and run.message == ""


def test_the_end_message_when_there_was_nothing_new(tmp_path):
    pics = {f"p{i}": encode(photo(i, (400, 300))) for i in range(2)}
    src = folder_of(tmp_path, "a", **pics)
    scan(tmp_path, src)
    all_saved = "Nothing new: every picture was already saved by past searches."
    assert scan(tmp_path, src, skip_saved=True).message == all_saved
    assert scan(tmp_path, src, skip_saved=True, max_images=1).message == (
        all_saved + " Max images (1) was reached; raise it to look further.")
    write_pic(src, "icon", BLUE, (20, 20))
    run = scan(tmp_path, src, skip_saved=True)
    assert run.message == "Nothing new to check: 2 pictures were already saved by past searches."
    assert run.stats["images_found"] == done(run.stats) == 3
    write_pic(src, "blue", BLUE)
    assert scan(tmp_path, src, skip_saved=True).message == ""


def test_a_scan_with_a_tiny_byte_budget_ends_and_gives_every_share_back(tmp_path):
    big = photo(1)
    old_run(tmp_path, "r1", {f"p{i}.jpg": encode(photo(i, (400, 300))) for i in range(6)} | {"big.jpg": encode(big)})
    src = folder_of(tmp_path, "a", small=encode(big.resize((300, 225))), same=encode(big), new=encode(photo(9)))
    run = scan(tmp_path, src, budget=1, near_duplicates="strict", skip_saved=True)
    assert run.stats["already_saved"] == 2 and run.stats["classified"] == 1
    assert run._budget.free == run._budget.total == 1 and not run._budget._waiters


# ---- not in the seen list ------------------------------------------------------------------------------


def test_new_images_only_judges_a_skipped_picture_once_the_older_search_is_gone(tmp_path, monkeypatch):
    big = photo(1)
    small = encode(big.resize((400, 300)))
    _pages(monkeypatch, [_cand("big.jpg")])
    a = crawl(tmp_path, Web({SITE + "big.jpg": encode(big)}))
    assert a.stats["matches"] == 1
    # the very same content at two addresses, a smaller copy, and one that is judged
    _pages(monkeypatch, [_cand("big.jpg"), _cand("mirror.jpg"), _cand("small.jpg"), _cand("blue.png")])
    web = Web({SITE + "big.jpg": encode(big), SITE + "mirror.jpg": encode(big), SITE + "small.jpg": small,
               SITE + "blue.png": png(BLUE)})
    b = crawl(tmp_path, web, skip_saved=True)
    assert b.stats["already_saved"] == 2 and b.stats["duplicates"] == 1 and b.stats["matches"] == 0
    assert b.stats["images_found"] == done(b.stats) == 4
    assert load_seen(b.storage.folder) == ({SITE + "blue.png"}, {sha_of(BLUE)})
    # while A is there they are skipped again, not forgotten
    c = crawl(tmp_path, web, skip_saved=True, skip_seen_from=b.storage.folder.name)
    assert c.stats["already_saved"] == 2 and c.stats["seen_before"] == 1
    assert load_seen(c.storage.folder) == ({SITE + "blue.png"}, {sha_of(BLUE)})
    shutil.rmtree(a.storage.folder)
    svc = Yes()
    d = crawl(tmp_path, web, svc, skip_saved=True, skip_seen_from=c.storage.folder.name)
    assert sorted(svc.seen) == sorted([sha(encode(big)), sha(small)]) and d.stats["already_saved"] == 0
    assert d.stats["matches"] == 2 and d.stats["seen_before"] == 1


def test_the_same_through_the_app_after_deleting_the_older_search(tmp_path):
    src = photos(tmp_path, red=RED, green=GREEN)
    svc = PicFake()
    body = {"folder": str(src), "tags": [TAG], "max_images": 50}
    with make_client(tmp_path, svc) as c:
        a = wait_final(c, c.post("/api/runs", json=body).json()["run_id"])
        b = wait_final(c, c.post("/api/runs", json={**body, "skip_saved": True}).json()["run_id"])
        assert b["options"]["skip_saved"] is True and b["stats"]["already_saved"] == 1 and b["stats"]["matches"] == 0
        shutil.rmtree(a["folder"])
        r = c.post(f"/api/history/{Path(b['folder']).name}/rerun-new")
        again = wait_final(c, r.json()["run_id"])
        assert again["options"]["skip_saved"] is True  # Run again keeps the option
        s = again["stats"]
        assert s["matches"] == 1 and s["seen_before"] == 1 and s["already_saved"] == 0


# ---- old searches without fingerprints -------------------------------------------------------------------------


def test_a_copy_of_an_old_searchs_picture_is_known_and_its_folder_is_not_touched(tmp_path, monkeypatch):
    big = photo(1)
    old = old_run(tmp_path, "2026-01-01_1000_old_x", {"big.jpg": encode(big), "flat.png": png(RED)})
    before = tree_bytes(old)
    decoded: list[int] = []
    real = runs_mod.fingerprint
    monkeypatch.setattr(runs_mod, "fingerprint", lambda data: (decoded.append(1), real(data))[1])
    src = folder_of(tmp_path, "a", small=encode(big.resize((400, 300))))
    run = scan(tmp_path, src, skip_saved=True)
    assert run.stats["already_saved"] == 1 and listed(run)["pictures"][0]["file"] == "big.jpg"
    assert len(decoded) == 3  # the two old ones and the new one
    # a new process has nothing but the file: a second search decodes only its own picture
    run = scan(tmp_path, src, skip_saved=True)
    assert run.stats["already_saved"] == 1 and len(decoded) == 4
    assert tree_bytes(old) == before


def test_damaged_newer_and_unwritable_fingerprints_never_stop_a_search(tmp_path, monkeypatch):
    big = photo(1)
    old_run(tmp_path, "r1", {"big.jpg": encode(big)})
    src = folder_of(tmp_path, "a", small=encode(big.resize((400, 300))))
    path = tmp_path / "fingerprints.json"
    path.write_text("not json", encoding="utf-8")
    run = scan(tmp_path, src, skip_saved=True)
    assert run.stats["already_saved"] == 1 and not run.errors
    assert [p.read_text(encoding="utf-8") for p in tmp_path.glob("fingerprints.json.bad-*")] == ["not json"]
    path.write_text('{"version": 9, "prints": {}}', encoding="utf-8")
    run = scan(tmp_path, src, skip_saved=True)
    assert run.stats["already_saved"] == 1 and "written by another version" in run.errors[0]
    assert path.read_text(encoding="utf-8") == '{"version": 9, "prints": {}}'
    path.unlink()

    real = storage.replace_retrying

    def refuse(tmp, target):
        if target == path:  # the search's own files are written the same way
            raise PermissionError(13, "Permission denied")
        real(tmp, target)

    monkeypatch.setattr(storage, "replace_retrying", refuse)
    run = scan(tmp_path, src, skip_saved=True)
    assert run.stats["already_saved"] == 1 and any("could not be kept" in e for e in run.errors)
    assert not path.exists() and not list(tmp_path.glob("*.part"))


def test_a_past_search_that_cannot_be_read_is_told_and_left_out(tmp_path):
    old_run(tmp_path, "r1", {"a.jpg": encode(photo(1))})
    old_run(tmp_path, "r2", {"b.jpg": encode(photo(2))})
    (tmp_path / "out" / "r2" / "matches.json").write_text("{", encoding="utf-8")
    src = folder_of(tmp_path, "a", a=encode(photo(1)), b=encode(photo(2)))
    run = scan(tmp_path, src, skip_saved=True)
    assert run.stats["already_saved"] == 1 and run.stats["classified"] == 1
    assert list(run.errors) == ["A past search could not be read, so what was saved there is not skipped: r2"]


# ---- pause and cancel while fingerprints are made --------------------------------------------------------------


def _slow(monkeypatch, delay=0.05):
    real = runs_mod.fingerprint
    monkeypatch.setattr(runs_mod, "fingerprint", lambda data: (time.sleep(delay), real(data))[1])


def _many_old(tmp_path, n=40):
    pic = [encode(photo(i, (200, 150))) for i in range(n)]
    old_run(tmp_path, "r1", {f"p{i}.jpg": data for i, data in enumerate(pic)})
    return folder_of(tmp_path, "a", x=pic[0])


def test_cancel_while_fingerprints_are_made_leaves_no_folder_and_keeps_the_work(tmp_path, monkeypatch):
    src = _many_old(tmp_path)
    _slow(monkeypatch)

    async def during(run):
        while not run.message.startswith("Looking at pictures saved earlier"):
            await asyncio.sleep(0.01)
        assert run.status == "starting"
        await asyncio.sleep(0.3)
        run.cancel()

    run = scan(tmp_path, src, during=during, status="cancelled", skip_saved=True)
    assert run.message == "Cancelled." and run.storage is None
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["r1"]
    kept = json.loads((tmp_path / "fingerprints.json").read_text(encoding="utf-8"))["prints"]
    assert 0 < len(kept) < 40 and run._budget.free == run._budget.total


def test_pause_while_fingerprints_are_made_holds_them_and_resume_goes_on(tmp_path, monkeypatch):
    src = _many_old(tmp_path)
    _slow(monkeypatch)
    said: list[tuple[str, str]] = []
    calls: list[int] = []
    real = runs_mod.fingerprint
    monkeypatch.setattr(runs_mod, "fingerprint", lambda data: (calls.append(1), real(data))[1])

    async def during(run):
        q = run.subscribe()
        while len(calls) < 4:
            await asyncio.sleep(0.01)
        run.pause()
        await asyncio.sleep(0.3)  # the ones in hand end
        held = len(calls)
        await asyncio.sleep(0.4)
        assert len(calls) == held < 40 and (run.status, run.message) == ("paused", "Paused.") and run.storage is None
        run.resume()
        await run.wait()
        while not q.empty():
            ev = q.get_nowait()
            if ev["type"] == "status":
                said.append((ev["status"], ev["message"]))

    run = scan(tmp_path, src, during=during, skip_saved=True)
    assert run.stats["already_saved"] == 1 and len(calls) == 40  # x.jpg has the same bytes as a saved one
    texts = [m for s, m in said if s == "running"]
    assert any(m.startswith("Looking at pictures saved earlier: ") and m.endswith(" of 40") for m in texts)
    assert texts[-1] == "" and said[-1][0] == "done"  # the line is cleared before the search itself


def test_the_status_line_says_how_far_it_is(tmp_path, monkeypatch):
    src = _many_old(tmp_path, 3)
    monkeypatch.setattr(runs_mod, "TICK_S", 0.0)
    said: list[tuple[str, str]] = []
    real = Run._set_status
    monkeypatch.setattr(Run, "_set_status", lambda self, s, m="": (said.append((s, m)), real(self, s, m))[1])
    scan(tmp_path, src, skip_saved=True)
    assert said[:-1] == [("starting", "Looking through past searches: 1 of 1"),
                         *(("starting", f"Looking at pictures saved earlier: {n} of 3") for n in range(4)),
                         ("starting", ""), ("running", "")]


# ---- the option ------------------------------------------------------------------------------------------


def test_the_option_survives_the_queue_a_restart_and_run_again(tmp_path):
    src = photos(tmp_path, red=RED)
    svc = PicFake()
    body = {"folder": str(src), "tags": [TAG]}
    with make_client(tmp_path, svc) as c:
        wait_final(c, c.post("/api/runs", json=body).json()["run_id"])
        c.post("/api/queue/pause")
        assert c.post("/api/queue", json={**body, "skip_saved": True}).status_code == 200
    with make_client(tmp_path, svc) as c:  # a restart
        assert c.get("/api/queue").json()["items"][0]["state"] == "waiting"
        c.post("/api/queue/resume")
        [item] = wait_until(lambda: [i for i in c.get("/api/queue").json()["items"] if i["state"] == "done"], 30)
        past = c.get(f"/api/history/{item['folder']}").json()
        assert past["options"]["skip_saved"] is True and past["stats"]["already_saved"] == 1
        assert run_in_from_meta(past).skip_saved is True
    assert len(svc.seen) == 1
    old = {"source": "folder", "start_url": "C:\\x", "tag": {"id": "t", "rubric": "r"}, "options": {"folder": "C:\\x"}}
    assert run_in_from_meta(old).skip_saved is False  # a search from before 1.20.0


@pytest.mark.parametrize("value", ["true", 1, None, "yes", []])
def test_only_true_or_false_is_taken(tmp_path, value):
    with make_client(tmp_path, PicFake()) as c:
        body = {"folder": str(photos(tmp_path, red=RED)), "tags": [TAG], "skip_saved": value}
        assert c.post("/api/runs", json=body).status_code == 422
        assert c.post("/api/queue", json=body).status_code == 422
    assert RunIn(url="x.example", tags=[TAG]).skip_saved is False


def test_a_recheck_ignores_it(tmp_path):
    first = scan(tmp_path, photos(tmp_path, red=RED), PicFake())
    name = first.storage.folder.name
    assert len(recheck_items(first.storage.folder)) == 1 and "skip_saved" not in RecheckIn.model_fields
    opts = RunOptions(url="", recheck_from=name, tags=[dict(TAG)], skip_saved=True)
    assert opts.skip_saved is False
    svc = PicFake()
    with make_client(tmp_path, svc) as c:
        r = c.post(f"/api/history/{name}/recheck", json={"tags": [TAG], "skip_saved": True})
        run = wait_final(c, r.json()["run_id"])
    assert run["options"]["skip_saved"] is False and run["stats"]["already_saved"] == 0 and svc.seen == [sha_of(RED)]


# ---- the list for the page ------------------------------------------------------------------------------------


def test_the_page_can_list_what_was_skipped_while_it_runs_and_later(tmp_path):
    svc = PicFake()
    src = photos(tmp_path, red=RED)
    body = {"folder": str(src), "tags": [TAG]}
    with make_client(tmp_path, svc) as c:
        a = wait_final(c, c.post("/api/runs", json=body).json()["run_id"])
        name_a = Path(a["folder"]).name
        assert c.get(f"/api/history/{name_a}/already-saved").json() == {"total": 0, "pictures": [], "problem": ""}
        write_pic(src, "zz blue", BLUE)
        svc.gate = asyncio.Event()  # the search stays at the blue one
        run_id = c.post("/api/runs", json={**body, "skip_saved": True}).json()["run_id"]
        live = wait_until(lambda: (r := c.get(f"/api/runs/{run_id}").json())["stats"]["already_saved"] and r)
        name = Path(live["folder"]).name
        got = c.get(f"/api/history/{name}/already-saved").json()
        [m] = a["matches"]
        assert got == {"total": 1, "problem": "", "pictures": [{
            "url": str(src / "red.png"), "page": str(src), "width": 200, "height": 150, "same": True, "run": name_a,
            "file": m["file"], "link": f"/api/history/{name_a}/files/{m['file']}"}]}
        r = c.get(got["pictures"][0]["link"])
        assert r.status_code == 200 and r.content == png(RED)
        c.portal.call(svc.gate.set)
        assert wait_final(c, run_id)["status"] == "done"
        assert c.get(f"/api/history/{name}/already-saved").json() == got  # from its file now
        assert c.get("/api/history/no-such-run/already-saved").status_code == 404
        assert c.get(f"/api/history/{name}/already-saved", headers={"host": "evil.example"}).status_code == 403
        shutil.rmtree(a["folder"])  # the saved copy is gone: still listed, without a link
        [p] = c.get(f"/api/history/{name}/already-saved").json()["pictures"]
        assert p["link"] is None and p["file"] == m["file"]
        (tmp_path / "out" / name / "already_saved.json").write_text("{", encoding="utf-8")
        assert c.get(f"/api/history/{name}/already-saved").json() == {
            "total": 0, "pictures": [], "problem": library.ALREADY_PROBLEM}


def test_a_cancelled_search_keeps_its_list(tmp_path):
    src = photos(tmp_path, a=RED, b=BLUE)
    scan(tmp_path, folder_of(tmp_path, "a", red=png(RED)), PicFake())
    svc = PicFake()

    async def during(run):
        svc.gate = asyncio.Event()
        while run.stats["images_fetched"] < 2:
            await asyncio.sleep(0.01)
        run.cancel()

    run = scan(tmp_path, src, svc, during=during, status="cancelled", skip_saved=True)
    assert listed(run)["total"] == run.stats["already_saved"] == 1
    assert load_seen(run.storage.folder) == (set(), set())


def test_a_search_the_app_never_ended_still_says_what_it_skipped(tmp_path):
    """Its counts are only written at the end; the list of skipped pictures was written on the way."""
    old_run(tmp_path, "r0", {"a.jpg": encode(photo(1))})
    folder = old_run(tmp_path, "r1", {"b.jpg": encode(photo(2))})
    with make_client(tmp_path, PicFake()) as c:
        assert "stats" not in c.get("/api/history/r1").json()
        before = (folder / "matches.json").read_bytes()
        (folder / library.ALREADY_FILE).write_text(json.dumps({"version": 1, "total": 3, "pictures": []}))
        assert c.get("/api/history/r1").json()["stats"] == {"already_saved": 3}
        assert "stats" not in c.get("/api/history/r0").json()
        assert (folder / "matches.json").read_bytes() == before
