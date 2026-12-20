"""Saved checklists: the store (checklists.py) and its routes."""

from __future__ import annotations

import json
import os
import threading

import pytest
from fastapi.testclient import TestClient

from crawler_app.checklists import MAX_CHECKLISTS, ChecklistError, ChecklistStore
from crawler_app.config import AppSettings
from crawler_app.server import create_app

LOCAL = "http://127.0.0.1:8000"
RUBRIC = "SUBJECT: a shape. REQUIRE: it is red. EXCLUDE: blue. FALSE IF: not visible."


def _save(store, name="Red shapes", **kw):
    args = dict(prompt="red shapes", tag_id="red_shape", rubric=RUBRIC)
    return store.save(name, **{**args, **kw})


def test_save_list_rename_delete(tmp_path):
    store = ChecklistStore(tmp_path / "checklists.json")
    assert store.list_all() == []  # no file yet

    e = _save(store, "  red shapes  ")
    assert e["name"] == "red shapes" and e["tag_id"] == "red_shape" and e["rubric"] == RUBRIC
    assert len(e["saved_at"]) == 19 and e["saved_at"][10] == "T"
    _save(store, "Blue things", prompt="blue things", tag_id="blue_thing")
    _save(store, "apple")
    assert [c["name"] for c in store.list_all()] == ["apple", "Blue things", "red shapes"]  # by name, ignoring case

    doc = json.loads((tmp_path / "checklists.json").read_text(encoding="utf-8"))
    assert doc["version"] == 1 and len(doc["checklists"]) == 3
    assert set(doc["checklists"][0]) == {"name", "prompt", "tag_id", "rubric", "saved_at"}

    assert store.rename("RED SHAPES", "Red things")["name"] == "Red things"
    assert store.rename("red things", "RED THINGS")["name"] == "RED THINGS"  # only the capitals change
    store.delete("blue things")
    assert [c["name"] for c in store.list_all()] == ["apple", "RED THINGS"]

    # a second store on the same file sees the same list (nothing is kept in memory)
    assert [c["name"] for c in ChecklistStore(tmp_path / "checklists.json").list_all()] == ["apple", "RED THINGS"]


def test_unknown_taken_and_overwrite(tmp_path):
    store = ChecklistStore(tmp_path / "c.json")
    _save(store, "One")
    _save(store, "Two")
    with pytest.raises(ChecklistError) as e:
        _save(store, "ONE")
    assert e.value.status == 409 and "One" in e.value.message
    replaced = _save(store, "one", prompt="new text", overwrite=True)
    assert replaced["name"] == "one" and replaced["prompt"] == "new text"
    assert [c["name"] for c in store.list_all()] == ["one", "Two"]

    for call in (lambda: store.rename("nope", "x"), lambda: store.delete("nope")):
        with pytest.raises(ChecklistError) as e:
            call()
        assert e.value.status == 404
    with pytest.raises(ChecklistError) as e:
        store.rename("one", "TWO")
    assert e.value.status == 409
    assert [c["name"] for c in store.list_all()] == ["one", "Two"]


def test_limits(tmp_path):
    store = ChecklistStore(tmp_path / "c.json")
    bad = [
        dict(name="   "), dict(name="x" * 81), dict(prompt=""), dict(prompt="p" * 301),
        dict(rubric=""), dict(rubric="r" * 2001), dict(tag_id="Bad Id"), dict(tag_id=""), dict(tag_id="a" * 65),
    ]
    for kw in bad:
        with pytest.raises(ChecklistError) as e:
            _save(store, **{"name": "ok", **kw})
        assert e.value.status == 422, kw
    assert store.list_all() == []
    _save(store, "n" * 80, prompt="p" * 300, rubric="r" * 2000, tag_id="a" * 64)  # the longest allowed
    with pytest.raises(ChecklistError) as e:
        store.rename("n" * 80, "m" * 81)
    assert e.value.status == 422


def test_at_most_200(tmp_path):
    store = ChecklistStore(tmp_path / "c.json")
    for i in range(MAX_CHECKLISTS):
        _save(store, f"list {i}")
    with pytest.raises(ChecklistError) as e:
        _save(store, "one too many")
    assert e.value.status == 409 and "200" in e.value.message
    _save(store, "LIST 3", overwrite=True)  # replacing one is still fine
    assert len(store.list_all()) == MAX_CHECKLISTS


@pytest.mark.parametrize(
    "content",
    [b"{not json", b"[]", b'{"version": 1, "checklists": "x"}', b'{"checklists": [{"name": "a"}]}', b"\xff\xfe\x00"],
)
def test_corrupt_file_is_moved_aside_never_overwritten(tmp_path, content):
    path = tmp_path / "checklists.json"
    path.write_bytes(content)
    store = ChecklistStore(path)
    assert store.list_all() == []
    assert not path.exists()
    bad = list(tmp_path.glob("checklists.json.bad-*"))
    assert len(bad) == 1 and bad[0].read_bytes() == content  # kept as it was
    _save(store, "fresh")
    assert [c["name"] for c in store.list_all()] == ["fresh"]
    assert bad[0].read_bytes() == content


def test_two_corrupt_files_in_a_row_keep_both(tmp_path):
    path = tmp_path / "checklists.json"
    store = ChecklistStore(path)
    for text in (b"one", b"two"):
        path.write_bytes(text)
        assert store.list_all() == []
    assert sorted(p.read_bytes() for p in tmp_path.glob("checklists.json.bad-*")) == [b"one", b"two"]


def test_write_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "sub" / "checklists.json"  # the folder is made when missing
    store = ChecklistStore(path)
    _save(store, "keep me")
    before = path.read_bytes()

    real_replace = os.replace
    seen = {}

    def replace(src, dst):
        seen["src"], seen["during"] = str(src), path.read_bytes()
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    _save(store, "second")
    assert seen["src"].endswith(".part") and os.path.dirname(seen["src"]) == str(path.parent)  # beside the file
    assert seen["during"] == before  # the old file was whole until the swap
    assert not list(path.parent.glob("*.part"))

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(ChecklistError) as e:
        _save(store, "third")
    assert e.value.status == 500
    monkeypatch.setattr(os, "replace", real_replace)
    assert not list(path.parent.glob("*.part"))  # no half-written file left
    assert [c["name"] for c in store.list_all()] == ["keep me", "second"]


def test_replace_is_retried_while_a_reader_holds_the_file(tmp_path, monkeypatch):
    store = ChecklistStore(tmp_path / "c.json")
    real_replace = os.replace
    fails = {"n": 3}

    def replace(src, dst):
        if fails["n"] > 0:
            fails["n"] -= 1
            raise PermissionError("in use")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr("crawler_app.checklists.time.sleep", lambda s: None)
    _save(store, "x")
    assert fails["n"] == 0 and [c["name"] for c in store.list_all()] == ["x"]


def test_parallel_saves_are_all_kept(tmp_path):
    store = ChecklistStore(tmp_path / "c.json")
    threads = [threading.Thread(target=_save, args=(store, f"list {i}")) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(store.list_all()) == 20


def test_routes(tmp_path, fake_service):
    app = create_app(AppSettings(output_dir=tmp_path / "out", checklists_path=tmp_path / "cl.json"),
                     service=fake_service, browser=object())
    body = {"name": "Red shapes", "prompt": "red shapes", "tag_id": "red_shape", "rubric": RUBRIC}
    with TestClient(app, base_url=LOCAL) as c:
        assert c.get("/api/checklists").json() == {"checklists": []}
        saved = c.post("/api/checklists", json=body)
        assert saved.status_code == 200 and saved.json()["name"] == "Red shapes"
        dup = c.post("/api/checklists", json={**body, "name": "red SHAPES"})
        assert dup.status_code == 409 and "already exists" in dup.json()["detail"]
        over = c.post("/api/checklists", json={**body, "name": "red SHAPES", "prompt": "changed", "overwrite": True})
        assert over.status_code == 200
        c.post("/api/checklists", json={**body, "name": "Another"})
        listed = c.get("/api/checklists").json()["checklists"]
        assert [x["name"] for x in listed] == ["Another", "red SHAPES"] and listed[1]["prompt"] == "changed"

        assert c.post("/api/checklists", json={**body, "tag_id": "Bad Id"}).status_code == 422
        assert c.post("/api/checklists", json={**body, "name": ""}).status_code == 422
        assert c.post("/api/checklists", json={"name": "x"}).status_code == 422

        assert c.post("/api/checklists/rename", json={"name": "nope", "new_name": "y"}).status_code == 404
        assert c.post("/api/checklists/rename", json={"name": "Another", "new_name": "RED shapes"}).status_code == 409
        ok = c.post("/api/checklists/rename", json={"name": "another", "new_name": "Other"})
        assert ok.status_code == 200 and ok.json()["name"] == "Other"

        assert c.post("/api/checklists/delete", json={"name": "nope"}).status_code == 404
        assert c.post("/api/checklists/delete", json={"name": "other"}).status_code == 200
        assert [x["name"] for x in c.get("/api/checklists").json()["checklists"]] == ["red SHAPES"]

        # the same host and origin rules as every other route
        evil = c.post("/api/checklists", json=body, headers={"Origin": "https://evil.example"})
        assert evil.status_code == 403
    with TestClient(app, base_url="http://evil.example:8000") as c:
        assert c.get("/api/checklists").status_code == 403


def test_settings_default_path_and_env(monkeypatch):
    from crawler_app.config import REPO_ROOT

    monkeypatch.delenv("CRAWLER_CHECKLISTS", raising=False)
    assert AppSettings().checklists_path == REPO_ROOT / "checklists.json"
    monkeypatch.setenv("CRAWLER_CHECKLISTS", "somewhere/else.json")
    assert str(AppSettings().checklists_path).replace("\\", "/") == "somewhere/else.json"


GOOD = {"name": "Kept", "prompt": "red shapes", "tag_id": "red_shape", "rubric": RUBRIC, "saved_at": "2026-12-13T10:00:00"}


def _write_file(path, version, entries):
    path.write_text(json.dumps({"version": version, "checklists": entries}), encoding="utf-8")


def test_a_newer_version_file_is_read_but_never_changed(tmp_path):
    path = tmp_path / "checklists.json"
    _write_file(path, 2, [GOOD, {**GOOD, "name": "Odd", "tag_id": "Not Valid"}])
    before = path.read_bytes()
    store = ChecklistStore(path)
    assert [c["name"] for c in store.list_all()] == ["Kept"]  # the entry that looks valid
    for call in (lambda: _save(store, "New"), lambda: store.rename("Kept", "Other"), lambda: store.delete("Kept")):
        with pytest.raises(ChecklistError) as e:
            call()
        assert e.value.status == 409 and "newer version" in e.value.message
    assert path.read_bytes() == before and not list(tmp_path.glob("*.bad-*"))  # not moved aside, not rewritten


def test_version_1_with_an_invalid_entry_is_corrupt(tmp_path):
    bad_entries = [
        {**GOOD, "name": " "}, {**GOOD, "prompt": ""}, {**GOOD, "rubric": ""}, {**GOOD, "tag_id": "Bad Id"},
        {**GOOD, "name": "x" * 81}, {"name": "only"},
    ]
    for i, bad in enumerate(bad_entries):
        path = tmp_path / f"c{i}.json"
        _write_file(path, 1, [GOOD, bad])
        assert ChecklistStore(path).list_all() == []
        assert not path.exists() and len(list(tmp_path.glob(f"c{i}.json.bad-*"))) == 1


def test_a_version_1_file_of_valid_entries_is_read(tmp_path):
    path = tmp_path / "checklists.json"
    _write_file(path, 1, [GOOD])
    store = ChecklistStore(path)
    assert [c["name"] for c in store.list_all()] == ["Kept"]
    _save(store, "More")
    assert len(store.list_all()) == 2


def test_newer_version_route_answers_409(tmp_path, fake_service):
    path = tmp_path / "cl.json"
    _write_file(path, 3, [GOOD])
    app = create_app(AppSettings(output_dir=tmp_path / "out", checklists_path=path), service=fake_service, browser=object())
    with TestClient(app, base_url=LOCAL) as c:
        assert [x["name"] for x in c.get("/api/checklists").json()["checklists"]] == ["Kept"]
        body = {"name": "n", "prompt": "p", "tag_id": "t", "rubric": "r"}
        assert c.post("/api/checklists", json=body).status_code == 409
        assert c.post("/api/checklists/delete", json={"name": "Kept"}).status_code == 409
