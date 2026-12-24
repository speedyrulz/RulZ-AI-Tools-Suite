"""1.19.0 feature 2: wrong matches taken out of a finished search and put back. removed.json is the only file written: the
pictures and matches.json stay byte for byte, and everything that gives pictures out leaves the removed ones out."""

from __future__ import annotations

import io
import json
import os
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from review_support import (
    GREEN, LOCAL, RED, TAG, YELLOW, PicFake, make_client, photos, settings, sha_of, tree_bytes, wait_final, wait_until,
    write_pic,
)
from test_audit_2026_12b_start import LARGE, earlier_start, job_for, picture, plan_shas, sha
from test_dataset_export import ExportFake, entry, make_run, solid, wait_export
from test_multi_tags import _v1_run

from crawler_app import jobs, rulz_sendto, storage
from crawler_app.dataset_export import select_items, shown_matches
from crawler_app.review import recheck_items
from crawler_app.server import HistoryIndex, create_app
from crawler_app.storage import RemovedError, RunStorage, read_removed, removed_closure, set_removed

TAGS = [{"id": "red_shape", "rubric": "r", "threshold": 0.7, "prompt": "red"},
        {"id": "blue_shape", "rubric": "r", "threshold": 0.7, "prompt": "blue"}]


class Model(PicFake, ExportFake):
    """Answers a search and writes an export's captions."""

    def __init__(self) -> None:
        PicFake.__init__(self)
        ExportFake.__init__(self)

    health = PicFake.health


@pytest.fixture
def sent(monkeypatch):
    """What Send to Image Preparer hands over. (The contract's path rule takes Windows paths only, so it is left out.)"""
    out: list[list[str]] = []
    monkeypatch.setattr(rulz_sendto, "path_problem", lambda kind, path: "")
    monkeypatch.setattr(rulz_sendto, "send",
                        lambda a, b, kind, paths, start=None: out.append([Path(p).name for p in paths]))
    return out


def client(tmp_path, svc=None) -> TestClient:
    st = settings(tmp_path, export_settings_path=tmp_path / "export_settings.json")
    return TestClient(create_app(st, service=svc or Model(), browser=object()), base_url=LOCAL, client=("127.0.0.1", 50000))


def single(tmp_path, **meta) -> Path:
    """a, b and c are matches; small.png is a smaller copy of b."""
    files = {f: solid(RED, (50, 50 + i)) for i, f in enumerate(("a.png", "b.png", "c.png", "small.png"))}
    return make_run(tmp_path, "run1", files, [entry("a.png", 0.95), entry("b.png", 0.75), entry("c.png", 0.99),
                                              entry("small.png", 0.9, replaced_by="b.png")], **meta)


def several(tmp_path, mode="any") -> Path:
    """a and b passed both descriptions, c only the first; small.png is a smaller copy of b."""
    def t(*passed):
        return {i: {"match": True, "confidence": 0.9, "evidence": "", "passed": i in passed}
                for i in ("red_shape", "blue_shape")}

    files = {f: solid(RED, (50, 50 + i)) for i, f in enumerate(("a.png", "b.png", "c.png", "small.png"))}
    both = t("red_shape", "blue_shape")
    return make_run(tmp_path, "run1", files, [
        entry("a.png", tags=both), entry("b.png", tags=both), entry("c.png", tags=t("red_shape") if mode == "any" else both),
        entry("small.png", tags=both, replaced_by="b.png")], tags=TAGS, mode=mode, format=2)


def reds(tmp_path, *sizes) -> Path:
    """A folder of pictures the fake model says yes to, one per size (with near_duplicates "off" each is a match)."""
    for size in sizes:
        write_pic(tmp_path / "photos", f"p{size[0]}", RED, size)
    return tmp_path / "photos"


def remove(c, file, removed=True, run="run1"):
    return c.post(f"/api/history/{run}/removed", json={"file": file, "removed": removed})


def zipped(response) -> tuple[set[str], dict]:
    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        assert zf.testzip() is None
        names = {n.rsplit("/", 1)[-1] for n in zf.namelist() if n != "matches.json"}
        return names, json.loads(zf.read("matches.json"))


def everywhere(c, tmp_path, sent) -> dict[str, set[str] | int]:
    """The pictures (or their number) of run1 as every way out gives them."""
    folder = tmp_path / "out" / "run1"
    past = c.get("/api/history/run1").json()
    gone = set(past["removed"])
    sent.clear()
    assert c.post("/api/history/run1/send-to-preparer").status_code == 200
    target = tmp_path / f"set{time.monotonic_ns()}"
    r = c.post("/api/history/run1/export-dataset", json={"target": str(target)})
    assert r.status_code == 200, r.text
    assert wait_export(c, r.json()["id"])["status"] == "done"
    st = RunStorage.load(folder)
    return {
        "page": {m["file"] for m in past["matches"] if not m.get("replaced_by")} - gone,
        "zip": zipped(c.get("/api/history/run1/zip"))[0],
        "send": set(sent[0]),
        "export": {p.name for p in target.iterdir() if p.suffix != ".txt"},
        "shown": set(shown_matches(st, 0.0)),
        "items": {i.file for i in select_items(st, 0.0, None)},
        "recheck": {i["name"] for i in recheck_items(folder)} - {"small.png"},
        "estimate": c.post("/api/export/estimate", json={"run": "run1"}).json()["total"],
        "history": c.get("/api/history").json()[0]["matches"],
        "count": st.visible_count(),
    }


def same(found: dict, files: set[str]) -> None:
    assert found == {k: len(files) if isinstance(v, int) else files for k, v in found.items()}


# ---- remove and restore ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("make", [single, several, lambda p: several(p, "all")], ids=["one", "any", "all"])
def test_a_removed_picture_is_gone_from_every_way_out_and_comes_back(tmp_path, sent, make):
    folder = make(tmp_path)
    before = tree_bytes(folder)
    with client(tmp_path) as c:
        same(everywhere(c, tmp_path, sent), {"a.png", "b.png", "c.png"})
        assert remove(c, "b.png").json() == {"removed": ["b.png"], "kept": 2}
        same(everywhere(c, tmp_path, sent), {"a.png", "c.png"})
        after = tree_bytes(folder)
        doc = json.loads(after.pop("removed.json"))
        assert after == before  # nothing else is touched, matches.json least of all
        assert doc["version"] == 1 and list(doc["removed"]) == ["b.png"]
        time.strptime(doc["removed"]["b.png"]["at"], "%Y-%m-%dT%H:%M:%S")
        # its card can still be shown: listed, and the picture served
        assert c.get("/api/history/run1/files/b.png").content == before["b.png"]
        assert remove(c, "a.png").json() == {"removed": ["a.png", "b.png"], "kept": 1}
        assert remove(c, "b.png", False).json() == {"removed": ["a.png"], "kept": 2}
        assert remove(c, "a.png", False).json() == {"removed": [], "kept": 3}
        same(everywhere(c, tmp_path, sent), {"a.png", "b.png", "c.png"})
    after = tree_bytes(folder)
    assert json.loads(after.pop("removed.json")) == {"version": 1, "removed": {}} and after == before


def test_the_zips_own_matches_json_says_what_was_removed(tmp_path):
    folder = single(tmp_path)
    raw = json.loads((folder / "matches.json").read_bytes())
    with client(tmp_path) as c:
        assert zipped(c.get("/api/history/run1/zip"))[1] == raw
        remove(c, "a.png")
        doc = zipped(c.get("/api/history/run1/zip"))[1]
        assert [m.pop("removed", False) for m in doc["matches"]] == [True, False, False, False] and doc == raw


def test_a_chosen_description_and_a_confidence_leave_the_removed_ones_out_too(tmp_path):
    folder = several(tmp_path)
    with client(tmp_path) as c:
        remove(c, "a.png")
        for tag, files in (("red_shape", {"b.png", "c.png"}), ("blue_shape", {"b.png"}), (None, {"b.png", "c.png"})):
            q = {"min_confidence": 0.5, **({"tag": tag} if tag else {})}
            assert zipped(c.get("/api/history/run1/zip", params=q))[0] == files
            assert set(shown_matches(RunStorage.load(folder), 0.5, tag)) == files
            assert c.post("/api/export/estimate", json={"run": "run1", **q}).json()["total"] == len(files)


def test_everything_removed_leaves_an_empty_zip_and_nothing_to_send_or_export(tmp_path, sent):
    single(tmp_path)
    with client(tmp_path) as c:
        for f in ("a.png", "b.png", "c.png"):
            r = remove(c, f)
        assert r.json()["kept"] == 0 and c.get("/api/history").json()[0]["matches"] == 0
        assert zipped(c.get("/api/history/run1/zip"))[0] == set()
        assert c.post("/api/history/run1/send-to-preparer").status_code == 422
        assert c.post("/api/history/run1/export-dataset", json={"target": str(tmp_path / "set")}).status_code == 422
    assert not (tmp_path / "set").exists() and sent == []


def test_doing_it_twice_changes_nothing_and_what_is_not_understood_is_kept(tmp_path):
    folder = single(tmp_path)
    path = folder / "removed.json"
    path.write_text(json.dumps({"version": 1, "note": "x", "removed": {
        "a.png": {"at": "2026-01-01T00:00:00", "why": "blurred"}, "gone.png": {}, "small.png": {}, "c.png": None}}),
        encoding="utf-8")
    raw = path.read_bytes()
    with client(tmp_path) as c:
        past = c.get("/api/history/run1").json()
        # a.png and c.png wholly removed; a picture that is not there, and one that is hidden anyway, mean nothing
        assert (past["removed"], past["removed_problem"]) == (["a.png", "c.png"], "")
        assert remove(c, "a.png").json() == {"removed": ["a.png", "c.png"], "kept": 1}
        assert remove(c, "b.png", False).json()["kept"] == 1
        assert path.read_bytes() == raw  # already so: nothing written
        assert c.get("/api/history").json()[0]["matches"] == 1
        remove(c, "b.png")
        remove(c, "c.png", False)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["note"] == "x" and doc["removed"]["a.png"] == {"at": "2026-01-01T00:00:00", "why": "blurred"}
    assert set(doc["removed"]) == {"a.png", "gone.png", "small.png", "b.png"}


def test_only_a_shown_match_of_a_known_search_can_be_removed(tmp_path):
    folder = single(tmp_path)
    before = tree_bytes(tmp_path / "out")
    with client(tmp_path) as c:
        for bad in ("small.png", "nope.png", "../run1/a.png", "..\\a.png", "C:\\a.png", "matches.json", "a.png\n"):
            assert remove(c, bad).status_code == 422, bad
        for body in ({"file": "a.png"}, {"file": "a.png", "removed": "yes"}, {"file": "a.png", "removed": 1},
                     {"file": "", "removed": True}, {"file": "a" * 301, "removed": True}, {"removed": True}):
            assert c.post("/api/history/run1/removed", json=body).status_code == 422, body
        for name in ("nope", "...", "a%00b", ".run1"):
            assert remove(c, "a.png", run=name).status_code == 404, name
        for headers in ({"origin": "http://evil.example"}, {"host": "evil.example"}):
            r = c.post("/api/history/run1/removed", json={"file": "a.png", "removed": True}, headers=headers)
            assert r.status_code == 403
    assert tree_bytes(tmp_path / "out") == before and folder.is_dir()


def test_a_format_1_run_removes_and_restores(tmp_path):
    folder, raw = _v1_run(tmp_path / "out")
    files = [m["file"] for m in json.loads(raw)["matches"]]
    with client(tmp_path) as c:
        past = c.get(f"/api/history/{folder.name}").json()
        assert (past["removed"], past["removed_problem"]) == ([], "") and not (folder / "removed.json").exists()
        assert remove(c, files[0], run=folder.name).json() == {"removed": [files[0]], "kept": 2}
        assert zipped(c.get(f"/api/history/{folder.name}/zip"))[0] == set(files[1:])
        assert remove(c, files[0], False, run=folder.name).json()["kept"] == 3
        assert zipped(c.get(f"/api/history/{folder.name}/zip")) == (set(files), json.loads(raw))
    assert (folder / "matches.json").read_bytes() == raw


# ---- smaller copies --------------------------------------------------------------------------------------------------


def test_the_closure_takes_every_smaller_copy_along_and_ends_on_a_circle():
    def e(file, by=None):
        return {"file": file, "replaced_by": by} if by else {"file": file}

    entries = [e("s", "m"), e("m", "l"), e("l"), e("other", "o"), e("o"), e("x", "y"), e("y", "x"), "junk",
               {"replaced_by": "l"}]
    assert removed_closure(entries, frozenset({"l"})) == {"s", "m", "l"}
    assert removed_closure(entries, frozenset({"m"})) == {"s", "m"}
    assert removed_closure(entries, frozenset({"x"})) == {"x", "y"}
    assert removed_closure(entries, frozenset()) == set()


def test_a_recheck_reads_neither_a_removed_picture_nor_its_smaller_copy(tmp_path):
    shades = {"a.png": (255, 0, 0), "b.png": (250, 0, 0), "c.png": (245, 0, 0), "small.png": (240, 0, 0)}
    make_run(tmp_path, "run1", {f: solid(rgb) for f, rgb in shades.items()}, [
        entry("a.png"), entry("b.png"), entry("c.png"), entry("small.png", replaced_by="b.png")])
    svc = Model()
    tags = {"tags": [{"id": "red_shape", "rubric": "r", "threshold": 0.7}]}
    with client(tmp_path, svc) as c:
        remove(c, "b.png")
        run = wait_final(c, c.post("/api/history/run1/recheck", json=tags).json()["run_id"])
        assert run["status"] == "done" and run["stats"]["images_found"] == 2
        assert set(svc.seen) == {sha_of(shades[f]) for f in ("a.png", "c.png")}


# ---- a removed.json that cannot be used ------------------------------------------------------------------------------


def _locked(monkeypatch):
    """Another program holds removed.json until `.held` is False; `.tries` counts the attempts to read it."""
    real, lock = Path.read_bytes, SimpleNamespace(held=True, tries=0)

    def read_bytes(self):
        if self.name == "removed.json" and lock.held:
            lock.tries += 1
            raise PermissionError(13, "in use")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr(storage.time, "sleep", lambda s: None)
    return lock


BAD = {
    "locked": json.dumps({"version": 1, "removed": {"a.png": {}}}).encode(),
    "garbage": b'{"version": 1, "removed": {"a.png"',
    "empty": b"",
    "not text": b"\xff\xfe\x00",
    "too deep": b"[" * 200_000,
    "a list": b'{"version": 1, "removed": ["a.png"]}',
    "no version": b'{"removed": {"a.png": {}}}',
    "newer": b'{"version": 2, "removed": ["a.png"], "more": 1}',
}


@pytest.mark.parametrize("kind", list(BAD))
def test_a_list_that_cannot_be_used_lets_no_picture_out_and_nothing_is_written(tmp_path, sent, monkeypatch, kind):
    folder = single(tmp_path)
    (folder / "removed.json").write_bytes(BAD[kind])
    before = tree_bytes(tmp_path / "out")
    if kind == "locked":
        lock = _locked(monkeypatch)
    words = {"locked": "another program", "newer": "newer version"}.get(kind, "damaged")
    with client(tmp_path) as c:
        past = c.get("/api/history/run1").json()  # the search opens, shows every picture and says why
        assert past["removed"] == [] and words in past["removed_problem"] and len(past["matches"]) == 4
        assert c.get("/api/history").json()[0]["matches"] == 3
        assert c.get("/api/history/run1/files/a.png").status_code == 200
        tag = {"tags": [{"id": "red_shape", "rubric": "r", "threshold": 0.7}]}
        for r in (
            c.get("/api/history/run1/zip"),
            c.post("/api/export/estimate", json={"run": "run1"}),
            c.post("/api/history/run1/export-dataset", json={"target": str(tmp_path / "set")}),
            c.post("/api/history/run1/send-to-preparer"),
            c.post("/api/history/run1/recheck", json=tag),
        ):
            assert (r.status_code, r.json()["detail"]) == (409, past["removed_problem"]), r.url
        assert remove(c, "a.png", False).status_code == (500 if kind == "locked" else 409)  # Restore never repairs
        if kind in ("locked", "newer"):
            r = remove(c, "b.png")
            assert r.status_code == (500 if kind == "locked" else 409) and words in r.json()["detail"]
        assert c.app.state.manager.runs == {} and sent == [] and not (tmp_path / "set").exists()
        if kind == "locked":
            assert lock.tries >= storage.REMOVED_READ_TRIES
            lock.held = False  # let go of again: read at the next look, though the file never changed
            assert c.get("/api/history/run1").json()["removed"] == ["a.png"]
            assert c.get("/api/history").json()[0]["matches"] == 2
            assert zipped(c.get("/api/history/run1/zip"))[0] == {"b.png", "c.png"}
    assert tree_bytes(tmp_path / "out") == before


def test_every_direct_caller_is_refused_before_a_byte_is_made(tmp_path):
    folder = single(tmp_path)
    (folder / "removed.json").write_bytes(b"{")
    st = RunStorage.load(folder)
    for call in (lambda: st.iter_zip(0.0), lambda: shown_matches(st, 0.0), lambda: select_items(st, 0.0, None),
                 lambda: recheck_items(folder)):
        with pytest.raises(RemovedError) as e:
            call()
        assert e.value.status == 409


def test_a_damaged_list_is_moved_aside_by_the_next_remove(tmp_path):
    folder = single(tmp_path)
    (folder / "removed.json").write_bytes(b"garbage")
    with client(tmp_path) as c:
        assert remove(c, "b.png").json() == {"removed": ["b.png"], "kept": 2}
        assert c.get("/api/history/run1").json()["removed_problem"] == ""
        assert zipped(c.get("/api/history/run1/zip"))[0] == {"a.png", "c.png"}
    [aside] = folder.glob("removed.json.bad-*")
    assert aside.read_bytes() == b"garbage" and not list(folder.glob("*.part"))


def test_a_write_that_fails_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    folder = single(tmp_path)
    real = storage.replace_retrying

    def full(tmp, target):
        if target.name == "removed.json":
            raise OSError(28, "no space")
        real(tmp, target)

    monkeypatch.setattr(storage, "replace_retrying", full)
    for raw in (None, b'{"version": 1, "removed": {"a.png": {}}}', b"garbage"):
        if raw is not None:
            (folder / "removed.json").write_bytes(raw)
        before = tree_bytes(folder)
        with client(tmp_path) as c:
            r = remove(c, "b.png")
            assert r.status_code == 500 and "Could not save" in r.json()["detail"]
            assert "b.png" not in c.get("/api/history/run1").json()["removed"]
        assert tree_bytes(folder) == before  # a damaged one is back in its place, no .part is left


def test_a_hand_edit_is_noticed(tmp_path):
    folder = single(tmp_path)
    path = folder / "removed.json"
    with client(tmp_path) as c:
        remove(c, "a.png")
        assert c.get("/api/history").json()[0]["matches"] == 2
        path.write_text('\ufeff{"version": 1, "removed": {"b.png": {}, "c.png": {}}}', encoding="utf-8")  # as Notepad may
        assert c.get("/api/history").json()[0]["matches"] == 1
        assert c.get("/api/history/run1").json()["removed"] == ["b.png", "c.png"]
        assert zipped(c.get("/api/history/run1/zip"))[0] == {"a.png"}
        path.unlink()
        assert c.get("/api/history/run1").json()["removed"] == [] and c.get("/api/history").json()[0]["matches"] == 3


# ---- the search in memory --------------------------------------------------------------------------------------------


def test_nothing_is_removed_while_the_search_runs_and_then_both_copies_agree(tmp_path):
    svc = Model()
    src = reds(tmp_path, (200, 150), (210, 150), (220, 150))
    with client(tmp_path, svc) as c:
        first = c.post("/api/runs", json={"folder": str(src), "tags": [dict(TAG, threshold=0.7)], "near_duplicates": "off"})
        run = first.json()["run_id"]
        name = Path(wait_final(c, run)["folder"]).name
        live = c.app.state.manager.runs[run]
        file, other, _ = sorted(m["file"] for m in c.get(f"/api/runs/{run}").json()["matches"] if not m.get("replaced_by"))
        status = live.status
        for going in ("running", "paused", "starting"):
            live.status = going
            for removed in (True, False):
                r = remove(c, file, removed, run=name)
                assert r.status_code == 409 and "still running" in r.json()["detail"]
        live.status = status
        assert not (tmp_path / "out" / name / "removed.json").exists()

        def agree(gone: list[str]):
            now, past = c.get(f"/api/runs/{run}").json(), c.get(f"/api/history/{name}").json()
            kept = 3 - len(gone)
            assert now["removed"] == past["removed"] == gone and now["removed_problem"] == past["removed_problem"] == ""
            assert now["stats"]["matches"] == kept and len(now["matches"]) == 3
            assert c.get("/api/runs").json()[0]["matches"] == c.get("/api/history").json()[0]["matches"] == kept
            a, b = (zipped(c.get(f"/api/{base}/zip")) for base in (f"runs/{run}", f"history/{name}"))
            assert a == b and len(a[0]) == kept and not a[0] & set(gone)
            with c.stream("GET", f"/api/runs/{run}/events") as events:
                line = next(x for x in events.iter_lines() if x.startswith("data: "))
            assert json.loads(line[6:])["run"]["removed"] == gone

        agree([])
        assert remove(c, file, run=name).json() == {"removed": [file], "kept": 2}
        assert live.storage.removed.names == {file}  # in memory at once, not only when it is next asked for
        agree([file])
        (tmp_path / "out" / name / "removed.json").write_text(
            json.dumps({"version": 1, "removed": {other: {}, file: {}}}), encoding="utf-8")
        agree(sorted([file, other]))
        (tmp_path / "out" / name / "removed.json").write_bytes(b"garbage")
        assert "damaged" in c.get(f"/api/runs/{run}").json()["removed_problem"]
        assert c.get(f"/api/runs/{run}/zip").status_code == 409


def test_a_run_going_on_reads_no_removed_json(tmp_path, monkeypatch):
    svc = Model()
    src = photos(tmp_path, a=RED)
    with client(tmp_path, svc) as c:
        run = c.post("/api/runs", json={"folder": str(src), "tags": [dict(TAG, threshold=0.7)]}).json()["run_id"]
        live = c.app.state.manager.runs[run]
        wait_final(c, run)
        live.status = "running"
        monkeypatch.setattr(RunStorage, "refresh_removed", lambda self: pytest.fail("read"))
        assert c.get(f"/api/runs/{run}").json()["removed"] == []
        assert c.get("/api/runs").status_code == c.get(f"/api/runs/{run}/zip").status_code == 200
        live.status = "done"


def test_a_search_cut_off_by_closing_the_app_can_be_changed(tmp_path):
    single(tmp_path, status="running")
    with client(tmp_path) as c:
        c.app.state.manager.runs["a"] = SimpleNamespace(  # another search is going on
            finished=False, storage=SimpleNamespace(folder=tmp_path / "out" / "run2"))
        assert remove(c, "a.png").json()["kept"] == 2
        c.app.state.manager.runs.clear()


def test_a_running_search_is_found_by_its_folder_not_by_how_its_name_is_spelled(tmp_path):
    folder = single(tmp_path)
    with client(tmp_path) as c:
        c.app.state.manager.runs["a"] = SimpleNamespace(finished=False, storage=SimpleNamespace(folder=folder))
        assert remove(c, "a.png").status_code == 409
        assert remove(c, "a.png", run="RUN1").status_code == (409 if os.name == "nt" else 404)
        c.app.state.manager.runs.clear()
    assert not (folder / "removed.json").exists()


def test_two_removes_at_once_keep_both(tmp_path, monkeypatch):
    folder = single(tmp_path)
    copies = [RunStorage.load(folder), RunStorage.load(folder)]
    real, inside = storage._write_removed, []

    def slow(*args):
        inside.append(1)
        assert len(inside) == 1  # one at a time
        time.sleep(0.05)
        inside.pop()
        return real(*args)

    monkeypatch.setattr(storage, "_write_removed", slow)
    threads = [threading.Thread(target=set_removed, args=(folder, f, True, copies)) for f in ("a.png", "b.png", "c.png")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert read_removed(folder).names == {"a.png", "b.png", "c.png"}
    for st in copies:  # neither was left with an older list by a slower change
        assert st.removed.names == {"a.png", "b.png", "c.png"} and st.visible_count() == 0


def test_the_answers_are_made_from_memory(tmp_path, monkeypatch):
    """state, visible_count, view and an event loop's snapshot never wait for the disk."""
    folder = single(tmp_path)
    set_removed(folder, "a.png", True)
    st = RunStorage.load(folder)
    monkeypatch.setattr(storage, "_load_removed", lambda *a: pytest.fail("read"))
    monkeypatch.setattr(storage, "removed_stamp", lambda *a: pytest.fail("looked"))
    entries, kept, gone = st.state()
    assert (len(entries), kept, gone.names) == (4, 2, {"a.png"}) and st.visible_count() == 2
    assert st.view()["removed"] == ["a.png"]


def test_the_history_list_reads_a_search_again_only_when_something_changed(tmp_path, monkeypatch):
    folder = single(tmp_path)
    history = HistoryIndex(tmp_path / "out")
    reads, real = [], Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **kw: (reads.append(self.name), real(self, *a, **kw))[1])

    def count():
        reads.clear()
        return history.summaries()[0]["matches"], reads.count("matches.json")

    assert [count(), count()] == [(3, 1), (3, 0)]
    set_removed(folder, "a.png", True)
    assert [count(), count()] == [(2, 1), (2, 0)]


# ---- other readers of a run folder -----------------------------------------------------------------------------------


def test_new_images_only_still_treats_a_removed_picture_as_seen(tmp_path):
    src = reds(tmp_path, (200, 150), (210, 150))
    svc = PicFake()
    with make_client(tmp_path, svc) as c:
        body = {"folder": str(src), "tags": [dict(TAG, threshold=0.7)], "near_duplicates": "off"}
        first = wait_final(c, c.post("/api/runs", json=body).json()["run_id"])
        name = Path(first["folder"]).name
        assert remove(c, first["matches"][0]["file"], run=name).status_code == 200
        reds(tmp_path, (220, 150))
        second = wait_final(c, c.post(f"/api/history/{name}/rerun-new").json()["run_id"])
        assert second["stats"]["seen_before"] == 2 and [m["sha256"] for m in second["matches"]] == [sha_of(RED, (220, 150))]
        assert second["removed"] == []


def test_marks_and_the_labels_export_keep_a_removed_picture(tmp_path):
    src = photos(tmp_path, a=RED, c=GREEN, d=YELLOW)
    with make_client(tmp_path, PicFake()) as c:
        run = wait_final(c, c.post("/api/runs", json={
            "folder": str(src), "tags": [dict(TAG, threshold=0.7)], "near_duplicates": "off"}).json()["run_id"])
        name, file = Path(run["folder"]).name, run["matches"][0]["file"]
        remove(c, file, run=name)
        assert not (tmp_path / "out" / name / "labels.json").exists()  # removing a picture marks nothing
        r = c.post(f"/api/history/{name}/labels", json={"tag_id": TAG["id"], "key": file, "value": False})
        assert r.status_code == 200 and r.json()["stats"]["removed"] == 1
        z = c.get(f"/api/history/{name}/labels-export", params={"tag": TAG["id"]})
        with zipfile.ZipFile(io.BytesIO(z.content)) as zf:
            assert file in zf.namelist()


def test_a_workflow_job_leaves_a_removed_picture_out_and_does_not_look_for_it_again(tmp_path, monkeypatch):
    job = job_for(tmp_path, monkeypatch, {"folder": str(tmp_path)})
    pictures = [picture(n, LARGE) for n in range(3)]
    earlier_start(job, "a", [(p, ".png") for p in pictures])
    search = job.work / "search"
    folder = search / "a"
    file = next(e["file"] for e in RunStorage.load(folder).entries if e["sha256"] == sha(pictures[1]))
    set_removed(folder, file, True)
    attempts = jobs._attempts(search)
    crawl = jobs.Crawl()
    assert plan_shas(crawl._plan(attempts, 300)) == [sha(pictures[0]), sha(pictures[2])]
    judged = job.work / "judged.jsonl"
    judged.write_text("")
    assert crawl._seed(search, attempts, judged) is True
    from crawler_app.seen import load_seen

    assert sha(pictures[1]) in load_seen(search / jobs.SEED)[1]


def test_the_run_ends_with_the_reason_when_the_list_goes_bad_before_a_recheck_reads_it(tmp_path, monkeypatch):
    folder = single(tmp_path)
    svc = Model()
    svc.health_delay = 0.3  # the start is slow enough for the file to change in between
    tags = {"tags": [{"id": "red_shape", "rubric": "r", "threshold": 0.7}]}
    with client(tmp_path, svc) as c:
        got = []
        t = threading.Thread(target=lambda: got.append(c.post("/api/history/run1/recheck", json=tags)))
        t.start()
        wait_until(lambda: svc.health_calls, what="the health check")
        (folder / "removed.json").write_bytes(b"garbage")
        t.join(10)
        run = wait_final(c, got[0].json()["run_id"])
    assert run["status"] == "failed" and "damaged" in run["message"] and svc.seen == []
