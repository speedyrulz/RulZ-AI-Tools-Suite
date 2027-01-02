"""Phase 5, slice 1: the Datasets routes of the new UI (docs/new-ui-contract.md, "Phase 5: Datasets") on a fresh
FastAPI app whose files all live in the test's temporary folder: the datasets folder (webui.ds_api bound to it), the
draft, the Hugging Face zip list and its password file. Nothing touches the real datasets, the Recycle Bin (a fake
dispose), the network (hfzip.OPENER raises; the zip download is a fake fetch) or a GPU."""
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402
from rulztrainer import hfzip  # noqa: E402
from rulztrainer.app import api, datasets, security  # noqa: E402
from rulztrainer.app.jobs import JobState  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
PROXIED = {"x-forwarded-for": "100.64.0.9"}
SENTINEL = "Zq9ZipPassw0rdSentinel_XYZ"
LINK = "https://huggingface.co/datasets/me/pics/resolve/main/kiwi.zip"
BACKSLASH = chr(92)


def img(path: Path, caption: str | None = None, color=(200, 80, 40)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), color).save(path)
    if caption is not None:
        path.with_suffix(".txt").write_text(caption, encoding="utf-8", newline="")
    return path


class FakeQueue:
    def snapshot(self, strict=False):
        return {"waiting": [], "paused": False, "recent": []}


class World:
    def __init__(self, tmp: Path, monkeypatch):
        self.tmp = tmp
        self.root = tmp / "datasets"
        self.root.mkdir()
        self.disposed: list[Path] = []
        self.gate = None  # a threading.Event the fake dispose waits on (the lock-order test)
        self.fetches: list = []

        def dispose(folder):
            self.disposed.append(Path(folder))
            if self.gate is not None:
                self.gate.wait(10)
            import shutil

            shutil.rmtree(folder)
            return True

        def fetch(name, root, progress, cancel, overwrite):
            self.fetches.append((name, overwrite))
            entry = hfzip._get(name, root)
            folder = Path(root) / name
            if not overwrite and hfzip._changed_here(folder, entry):
                raise hfzip.ChangedHere(f"{name} has files changed on this PC since it was unzipped; downloading "
                                        "again replaces them.")
            if progress:
                progress("Unpacking...", 0.5)
            folder.mkdir(parents=True, exist_ok=True)
            img(folder / "z1.png", "zip caption")
            (folder / hfzip.UPLOAD_MARK).write_text("hfzip:x", encoding="utf-8")
            hfzip._update(Path(root), name, sha256="x", unzipped={"sha256": "x", "digest": hfzip.folder_digest(folder)})
            return folder

        def no_network(*a, **k):
            raise AssertionError("the network was reached")

        monkeypatch.setattr(webui, "QUEUE", FakeQueue())
        monkeypatch.setattr(webui, "hf_run_uses", lambda path: False)
        monkeypatch.setattr(webui, "dataset_fleet_users", lambda path: [])
        monkeypatch.setattr(webui, "_running_run_paths", lambda: None)
        monkeypatch.setattr(hfzip, "PASSWORDS", tmp / "home" / "zip_passwords.json")
        monkeypatch.setattr(hfzip, "DATASETS_ROOT", self.root)
        monkeypatch.setattr(hfzip, "OPENER", no_network)
        self.ds = webui.ds_api(root=self.root, dispose=dispose, fetch=fetch, hf_check=False)
        self.hooks = api.Hooks(version="t", job=JobState(job_file=tmp / "job.json"),
                               history_root=lambda: tmp / "history", form_factory=webui.headless_form,
                               draft_file=tmp / ".webui_draft.json", gpus=lambda: ["cpu"], datasets=self.ds)
        self.app = FastAPI()
        self.ui = api.mount(self.app, self.hooks, dist_dir=tmp / "dist", names={"mypc"})
        self.client = TestClient(self.app, base_url=BASE, client=HERE)
        self.token = {security.TOKEN_HEADER: self.ui.tokens.issue()}

    def call(self, method: str, route: str, body=None, ok=(200,), headers=None, **kw):
        h = {**self.token, **(headers or {})}
        if body is not None:
            kw["json"] = body
        r = self.client.request(method, "/api/v1" + route, headers=h, **kw)
        if ok is not None:
            assert r.status_code in ok, (method, route, r.status_code, r.text)
        return r

    def ident(self, path) -> str:
        return datasets.dataset_id(str(path), webui.ROOT)

    def change(self, changes: dict) -> dict:
        d = self.ui.draft()
        d.get()
        r = self.client.patch("/api/v1/draft", json={"id": d.id, "rev": d.rev, "set": changes}, headers=self.token)
        assert r.status_code == 200, r.text
        return r.json()

    def rows(self) -> list:
        return [r["path"] for r in self.ui.draft().whole_state()["form"].get("datasets") or []]

    def svc(self):
        return self.ui.datasets()

    def wait(self, job_id: str) -> dict:
        view = self.svc().jobs.wait(job_id, 10)
        assert view["state"] != "running", view
        return view


@pytest.fixture
def w(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return World(tmp_path, monkeypatch)


def anna(w, name="anna") -> Path:
    ds = w.root / name
    img(ds / "a.png", "a red car")
    img(ds / "b.png")
    img(ds / "sub" / "c.png", "the car, red")
    return ds


# ---------------------------------------------------------------- list, create, add, ids


def test_list_create_and_add_with_ids_that_hold_no_path(w, tmp_path):
    r = w.call("POST", "/datasets", {"name": "anna"})
    made = w.root / "anna"
    assert made.is_dir() and r.json()["id"] == w.ident(made)
    img(made / "a.png", "cap")
    (made / "clip.mp4").write_bytes(b"x")
    (made / "voice.wav").write_bytes(b"x")  # a sound recording counts beside the clips, not as a clip or a picture
    outside = tmp_path / "elsewhere" / "photos"
    img(outside / "p.png")
    r = w.call("POST", "/datasets/add", {"path": str(outside)})
    assert r.json()["id"] == w.ident(outside)
    w.change({"datasets": [{"path": str(made)}]})
    body = w.call("GET", "/datasets").json()
    by = {d["name"]: d for d in body["datasets"]}
    a, p = by["anna"], by["photos"]
    assert a["source"] == "folder" and a["owned"] and a["deletable"] and a["exists"] and not a["network"]
    assert (a["images"], a["captions"], a["videos"], a["thumbs"], a["training"]) == (1, 1, 1, ["a.png"], True)
    assert a["recordings"] == 1
    assert p["source"] == "registry" and p["owned"] and not p["deletable"] and p["training"] is False
    for d in body["datasets"]:
        assert datasets.ID_RE.match(d["id"]) and d["id"] not in d["path"]
    # the same id whatever the case of the path on Windows
    assert w.ident(str(made).upper() if os.name == "nt" else str(made)) == a["id"]
    assert w.call("POST", "/datasets", {"name": "anna"}, ok=(400,)).json()["error"] == "name"
    assert w.call("POST", "/datasets", {"name": "CON"}, ok=(400,)).json()["error"] == "name"
    assert w.call("POST", "/datasets", {"name": "x"}, headers={security.TOKEN_HEADER: "no"}, ok=(401,))
    assert w.call("POST", "/datasets/add", {"path": str(tmp_path / "gone")}, ok=(400,)).json()["error"] == "dataset"


def test_unknown_and_malformed_ids(w):
    for ident in ("zz", "0123456789abcdef", "0123456789ABCDEF", "0123456789abcdef0"):
        r = w.call("GET", f"/datasets/{ident}/pictures", ok=(404,))
        assert r.json()["error"] == "dataset"
    assert w.call("GET", "/datasets/jobs/nope", ok=(404,)).json()["error"] == "job"
    assert w.call("POST", "/datasets/jobs/nope/cancel", ok=(404,)).json()["error"] == "job"


def test_draft_only_rows_are_read_only_until_added(w, tmp_path):
    loose = tmp_path / "from_a_config"
    img(loose / "q.png", "cap")
    w.change({"datasets": [{"path": str(loose)}]})
    row = next(d for d in w.call("GET", "/datasets").json()["datasets"] if d["source"] == "draft")
    assert row["owned"] is False and row["thumbs"] == [] and row["training"] is True and row["exists"] is True
    ident = row["id"]
    stamp = datasets.stamp_of(b"cap")
    for method, route, body in (("GET", f"/datasets/{ident}/pictures", None),
                                ("GET", f"/datasets/{ident}/thumb/q.png", None),
                                ("GET", f"/datasets/{ident}/image/q.png", None),
                                ("PUT", f"/datasets/{ident}/caption/q.png", {"text": "x", "stamp": stamp,
                                                                             "file": "q.txt"}),
                                ("POST", f"/datasets/{ident}/captions/bulk", {"find": "cap", "replace": "x"}),
                                ("GET", f"/datasets/{ident}/captions/undo", None),
                                ("POST", f"/datasets/{ident}/delete", {"apply": False}),
                                ("POST", f"/datasets/{ident}/copy-from", {"path": str(tmp_path)}),
                                ("POST", f"/datasets/{ident}/unlist", None)):
        r = w.call(method, route, body, ok=(409,))
        assert r.json() == {"error": "not_added", "message": datasets.NOT_ADDED}, route
    r = w.call("PUT", f"/datasets/{ident}/upload?name=n.png&offset=0&total=1", ok=(409,), content=b"x")
    assert r.json()["error"] == "not_added" and not (loose / "n.png").exists()
    assert (loose / "q.txt").read_text(encoding="utf-8") == "cap"
    w.call("POST", "/datasets/add", {"path": str(loose)})
    row = next(d for d in w.call("GET", "/datasets").json()["datasets"] if d["id"] == ident)
    assert row["source"] == "registry" and row["owned"]
    assert w.call("GET", f"/datasets/{ident}/pictures").json()["total"] == 1


def test_a_network_draft_row_is_never_looked_at(w, monkeypatch):
    unc = BACKSLASH * 2 + "nas-box" + BACKSLASH + "share" + BACKSLASH + "pics"
    w.change({"datasets": [{"path": unc}]})
    monkeypatch.setattr(datasets, "IS_WINDOWS", True)
    looked: list = []

    def recorder(name, real):
        def fn(path, *a, **k):
            if "nas-box" in str(path).lower():
                looked.append((name, str(path)))
                raise OSError("a network path was touched")
            return real(path, *a, **k)
        return fn

    for mod, name in ((os, "stat"), (os, "lstat"), (os, "scandir"), (os, "listdir"), (os.path, "realpath"),
                      (os.path, "isdir"), (os.path, "exists"), (os.path, "isfile")):
        monkeypatch.setattr(mod, name, recorder(f"{mod.__name__}.{name}", getattr(mod, name)))
    if os.name == "nt":
        import nt

        monkeypatch.setattr(nt, "_getfinalpathname", recorder("nt._getfinalpathname", nt._getfinalpathname))
    body = w.call("GET", "/datasets").json()
    row = next(d for d in body["datasets"] if d["source"] == "draft")
    assert row["network"] is True and row["note"] == datasets.NETWORK_NOTE and row["exists"] is False
    assert row["images"] is None and row["thumbs"] == [] and row["deletable"] is False
    assert w.call("GET", f"/datasets/{row['id']}/pictures", ok=(409,)).json()["error"] == "not_added"
    assert looked == []


# ---------------------------------------------------------------- pictures, thumbnails, names


def test_pictures_page_and_captions(w):
    ds = anna(w)
    (ds / "excluded_by_look").mkdir()
    img(ds / "excluded_by_look" / "x.png", "gone")
    (ds / "clip.mp4").write_bytes(b"v")
    (ds / "line.mp3").write_bytes(b"s")
    ident = w.ident(ds)
    w.change({"face_refs": str(ds / "a.png")})
    body = w.call("GET", f"/datasets/{ident}/pictures?offset=0&limit=2").json()
    assert body["total"] == 3 and body["videos"] == 1 and body["recordings"] == 1 and body["json_captions"] is False and body["pairs"] is None
    a, b = body["pictures"]
    assert a["name"] == "a.png" and a["caption"] == {"file": "a.txt", "kind": "txt", "text": "a red car",
                                                     "stamp": datasets.stamp_of(b"a red car")}
    assert a["refs"] == {"face": True, "body": False} and a["look"] is None and a["bytes"] > 0
    assert b["caption"] == {"file": "b.txt", "kind": "txt", "text": "", "stamp": "none"}
    assert w.call("GET", f"/datasets/{ident}/pictures?offset=2&limit=24").json()["pictures"][0]["name"] == "sub/c.png"
    assert w.call("GET", f"/datasets/{ident}/pictures?limit=97", ok=(400,)).json()["error"] == "bad_request"
    assert w.call("GET", f"/datasets/{ident}/pictures?offset=x", ok=(400,))
    r = w.call("GET", f"/datasets/{ident}/thumb/sub/c.png")
    assert r.headers["content-type"] == "image/jpeg" and (ds / ".rulz_cache" / "thumbs").is_dir()
    assert w.call("GET", f"/datasets/{ident}/image/a.png").headers["content-type"] == "image/png"


def test_a_control_folder_that_is_not_set_is_warned_about(w):
    ds = anna(w)
    ident = w.ident(ds)
    plain = w.call("GET", f"/datasets/{ident}/pictures?offset=0&limit=24").json()
    assert plain["pairs"] is None and "control_hint" not in plain
    img(ds / "control" / "a.png")
    img(ds / "control" / "b.png")
    body = w.call("GET", f"/datasets/{ident}/pictures?offset=0&limit=24").json()
    assert body["pairs"] is None
    assert body["control_hint"] == webui.unset_control_hint(ds)
    assert "pictures train as ordinary pictures" in body["control_hint"] and "classic" not in body["control_hint"].lower()
    # set as the control folder on the dataset's row: pairs are shown and the hint goes
    w.change({"datasets": [{"path": str(ds), "control_dir": "control"}]})
    body = w.call("GET", f"/datasets/{ident}/pictures?offset=0&limit=24").json()
    assert body["pairs"] is not None and "control_hint" not in body
    # another folder is the control folder: pairs exist, but `control/` still trains as ordinary pictures
    img(ds / "references" / "a.png")
    w.change({"datasets": [{"path": str(ds), "control_dir": "references"}]})
    body = w.call("GET", f"/datasets/{ident}/pictures?offset=0&limit=24").json()
    assert body["pairs"] is not None and body["pairs"]["control_dir"] == "references"
    assert body["control_hint"] == webui.unset_control_hint(ds, "references") and "2 pictures" in body["control_hint"]


BAD_NAMES = ["../a.png", "sub/../a.png", ".rulz_cache/thumbs/x.jpg", "excluded_by_look/x.png", "CON.png",
             "lpt1.txt.png", "con .png", ".hidden.png", "/abs.png", "C:/x.png", "sub" + BACKSLASH + "c.png", "a.png/",
             "nul", "", "sub//c.png", "./a.png", "a.png ", "a" + chr(0) + ".png", 5, None]


@pytest.mark.parametrize("name", BAD_NAMES)
def test_names_inside_a_dataset_are_checked(w, name):
    ds = anna(w)
    img(ds / "excluded_by_look" / "x.png")
    img(ds / ".hidden.png")
    with pytest.raises(security.ApiError) as e:
        datasets.check_name(str(ds), name)
    assert (e.value.status, e.value.code) == (400, "name")
    assert datasets.check_name(str(ds), "excluded_by_look/x.png", allow_excluded=True).is_file()
    assert datasets.check_name(str(ds), "sub/c.png").is_file()


@pytest.mark.parametrize("name", ["CON.png", ".hidden.png", "excluded_by_look/x.png", ".rulz_cache/x.jpg",
                                  "%2e%2e/a.png", "sub%5Cc.png"])
def test_named_files_are_refused_over_http(w, name):
    ds = anna(w)
    img(ds / "excluded_by_look" / "x.png")
    img(ds / ".hidden.png")
    r = w.client.get(f"/api/v1/datasets/{w.ident(ds)}/image/{name}")
    assert r.status_code == 400 and r.json()["error"] == "name", (name, r.status_code, r.text)


def test_a_link_out_of_the_dataset_is_refused(w, tmp_path):
    ds = anna(w)
    outside = tmp_path / "secret"
    img(outside / "s.png")
    try:
        os.symlink(outside, ds / "link", target_is_directory=True)
    except (OSError, NotImplementedError):
        try:
            import _winapi

            _winapi.CreateJunction(str(outside), str(ds / "link"))  # (a junction needs no right on Windows)
        except (ImportError, AttributeError, OSError):
            pytest.skip("this system cannot make a link here")
    r = w.client.get(f"/api/v1/datasets/{w.ident(ds)}/image/link/s.png")
    assert r.status_code == 400 and r.json()["error"] == "name"


# ---------------------------------------------------------------- captions


def test_caption_saves_and_conflicts(w, monkeypatch):
    ds = anna(w)
    ident = w.ident(ds)
    route = f"/datasets/{ident}/caption/b.png"
    # no caption yet: "none" saves; a second save with "none" is a conflict
    r = w.call("PUT", route, {"text": "line one\nline two", "stamp": "none", "file": "b.txt"}).json()
    disk = (ds / "b.txt").read_bytes()
    assert r == {"stamp": datasets.stamp_of(disk)}
    # the stamp from the answer saves again (a two-line caption: the stamp is the bytes on disk, CRLF or not)
    r2 = w.call("PUT", route, {"text": "line one\nline two\nthree", "stamp": r["stamp"], "file": "b.txt"}).json()
    c = w.call("PUT", route, {"text": "mine", "stamp": "none", "file": "b.txt"}, ok=(409,)).json()
    assert c["error"] == "changed" and c["stamp"] == r2["stamp"] and c["theirs"].splitlines() == \
        ["line one", "line two", "three"]
    # changed elsewhere (another program): 409 with theirs; force writes over it
    (ds / "a.txt").write_text("edited by the captioner", encoding="utf-8")
    old = datasets.stamp_of(b"a red car")
    c = w.call("PUT", f"/datasets/{ident}/caption/a.png", {"text": "mine", "stamp": old, "file": "a.txt"},
               ok=(409,)).json()
    assert c["theirs"] == "edited by the captioner" and (ds / "a.txt").read_text(encoding="utf-8") != "mine"
    w.call("PUT", f"/datasets/{ident}/caption/a.png", {"text": "mine", "stamp": old, "file": "a.txt", "force": True})
    assert (ds / "a.txt").read_text(encoding="utf-8") == "mine"
    # the target changed: the page holds a.txt, today's target is a.json (an Ideogram 4 draft)
    (ds / "a.json").write_text('{"x": 1}', encoding="utf-8")
    real = datasets.draft_side
    monkeypatch.setattr(datasets, "draft_side", lambda ui: {**real(ui), "family": "ideogram4"})
    pics = w.call("GET", f"/datasets/{ident}/pictures").json()
    assert pics["json_captions"] is True and pics["pictures"][0]["caption"]["kind"] == "json"
    t = w.call("PUT", f"/datasets/{ident}/caption/a.png", {"text": "x", "stamp": "none", "file": "a.txt"},
               ok=(409,)).json()
    assert t == {"error": "target", "message": "The caption file for this picture changed. Reload the dataset."}
    bad = w.call("PUT", f"/datasets/{ident}/caption/a.png",
                 {"text": "{not json", "stamp": datasets.stamp_of(b'{"x": 1}'), "file": "a.json"}).json()
    assert "not valid JSON" in bad["warning"] and (ds / "a.json").read_text(encoding="utf-8") == "{not json"
    monkeypatch.setattr(datasets, "draft_side", real)
    for body in ({"text": 1, "stamp": "none", "file": "a.txt"}, {"text": "x"}, {"text": "x", "stamp": "none",
                                                                               "file": "a.txt", "more": 1}):
        assert w.call("PUT", route, body, ok=(400,)).json()["error"] == "bad_request"
    assert w.call("PUT", f"/datasets/{ident}/caption/nope.png", {"text": "x", "stamp": "none", "file": "nope.txt"},
                  ok=(404,))


# ---------------------------------------------------------------- bulk captions


def test_bulk_preview_apply_token_and_undo(w):
    ds = anna(w)
    img(ds / "d.png", "Car, (tag) here")
    img(ds / "e.png")
    (ds / "e.json").write_text("{}", encoding="utf-8")  # (not the target for this family: e has no caption)
    ident = w.ident(ds)
    w.change({"datasets": [{"path": str(ds), "trigger": "kiwi"}]})
    route = f"/datasets/{ident}/captions/bulk"
    assert w.call("POST", route, {"find": "", "trigger": " "}, ok=(400,)).json()["error"] == "empty"
    p = w.call("POST", route, {"find": "car", "replace": "bike", "whole_word": True, "trigger": "kiwi",
                               "where": "start"}).json()
    assert p["count"] == 3 and p["no_caption"] == 2 and p["json_skipped"] == 0
    assert p["note"] == "This dataset already adds 'kiwi' at training time."
    assert {c["name"]: c["after"] for c in p["changes"]} == {"a.png": "kiwi, a red bike",
                                                             "d.png": "kiwi, bike, (tag) here",
                                                             "sub/c.png": "kiwi, the bike, red"}
    # literal text, not a regex; a whole word with brackets; backslashes kept
    odd = BACKSLASH + "1" + BACKSLASH * 2 + "x"
    lit = w.call("POST", route, {"find": "(tag)", "replace": odd, "whole_word": True}).json()
    assert lit["changes"][0]["after"] == "Car, " + odd + " here"
    assert w.call("POST", route, {"find": "car", "replace": "bike", "apply": True, "token": "nope"},
                  ok=(409,)).json()["error"] == "changed"
    p2 = w.call("POST", route, {"find": "car", "replace": "bike", "match_case": True}).json()
    assert p2["count"] == 2  # ("Car" is left alone with match case)
    # a file changed after the preview: the token no longer matches
    (ds / "a.txt").write_text("a red car!", encoding="utf-8")
    assert w.call("POST", route, {"find": "car", "replace": "bike", "match_case": True, "apply": True,
                                  "token": p2["token"]}, ok=(409,)).json()["error"] == "changed"
    p2 = w.call("POST", route, {"find": "car", "replace": "bike", "match_case": True}).json()
    done = w.call("POST", route, {"find": "car", "replace": "bike", "match_case": True, "apply": True,
                                  "token": p2["token"]}).json()
    assert done["count"] == 2 and (ds / "a.txt").read_text(encoding="utf-8") == "a red bike!"
    assert w.call("GET", f"/datasets/{ident}/captions/undo").json()["count"] == 2
    # a trigger already there (whole word, any case) is not added again
    t = w.call("POST", route, {"trigger": "BIKE", "where": "end"}).json()
    assert t["count"] == 1 and t["changes"] == [{"name": "d.png", "before": "Car, (tag) here",
                                                 "after": "Car, (tag) here, BIKE"}]
    # undo: a file changed since the apply is left as it is (skipped)
    (ds / "sub" / "c.txt").write_text("changed again", encoding="utf-8")
    u = w.call("POST", f"/datasets/{ident}/captions/undo").json()
    assert u == {"restored": 1, "skipped": ["sub/c.txt"]}
    assert (ds / "a.txt").read_text(encoding="utf-8") == "a red car!"
    assert (ds / "sub" / "c.txt").read_text(encoding="utf-8") == "changed again"
    assert w.call("GET", f"/datasets/{ident}/captions/undo").json() == {"available": False, "count": 0, "time": None}
    assert w.call("POST", f"/datasets/{ident}/captions/undo", ok=(409,)).json()["error"] == "no_undo"


def test_bulk_skips_json_captions_for_a_json_family(w, monkeypatch):
    ds = anna(w)
    (ds / "a.json").write_text('{"caption": "car"}', encoding="utf-8")
    real = datasets.draft_side
    monkeypatch.setattr(datasets, "draft_side", lambda ui: {**real(ui), "family": "fibo2"})
    p = w.call("POST", f"/datasets/{w.ident(ds)}/captions/bulk", {"find": "car", "replace": "bike"}).json()
    assert p["json_skipped"] == 1 and p["count"] == 1 and p["no_caption"] == 1


# ---------------------------------------------------------------- upload


def test_upload_in_pieces_resume_replace_and_refusals(w):
    ds = anna(w)
    ident = w.ident(ds)
    url = f"/api/v1/datasets/{ident}/upload"
    data = os.urandom(300)

    def put(name, offset, total, chunk, uid="", headers=None):
        q = f"?name={name}&offset={offset}&total={total}" + (f"&uid={uid}" if uid else "")
        return w.client.put(url + q, content=chunk, headers={**w.token, **(headers or {})})

    r = put("new.png", 0, 300, data[:100])
    assert r.status_code == 200 and r.json() == {"done": False, "have": 100}
    r = put("new.png", 200, 300, data[200:])  # a piece that does not continue: how much is here
    assert r.status_code == 409 and r.json()["have"] == 100
    r = put("new.png", 100, 300, data[100:200])
    assert r.json() == {"done": False, "have": 200}
    r = put("new.png", 200, 300, data[200:])
    assert r.json() == {"done": True, "have": 300, "replaced": False}
    assert (ds / "new.png").read_bytes() == data and not list(ds.glob(".rzup-*"))
    # the same name again, other bytes of the same length: written (a new upload), replaced
    other = os.urandom(300)
    r = put("sub/new.png", 0, 300, other)  # (folders from the browser are stripped)
    assert r.json() == {"done": True, "have": 300, "replaced": True} and (ds / "new.png").read_bytes() == other
    # the page's own upload id works too
    assert put("u.txt", 0, 2, b"hi", uid="abc123XYZ").json()["done"] is True
    for name, code in (("con.png", "name"), ("LPT3.txt", "name"), (".x.png", "upload"), ("a.exe", "upload")):
        r = put(name, 0, 1, b"x")
        assert r.status_code == 400 and r.json()["error"] == code, (name, r.text)
    big = w.client.put(url + "?name=big.png&offset=0&total=99999999", content=b"x" * (16 * 1024 * 1024 + 1),
                       headers=w.token)
    assert big.status_code == 413
    assert put("n.png", 0, 1, b"x", headers={security.TOKEN_HEADER: "nope"}).status_code == 401
    bad = w.client.put(url + f"?name=n.png&offset={SENTINEL}&total=1", content=b"x", headers=w.token)
    assert bad.status_code == 422 and bad.json()["error"] == "bad_request" and SENTINEL not in bad.text


def test_an_upload_or_caption_during_a_delete_is_refused(w):
    """The lock order: the delete holds the classic big lock while it marks the folder, then moves it without the
    lock; a piece or a caption meanwhile is refused (409 busy), and nothing recreates the folder."""
    ds = anna(w)
    ident = w.ident(ds)
    plan = w.call("POST", f"/datasets/{ident}/delete", {"apply": False}).json()
    w.gate = threading.Event()
    result = {}

    def go():
        result["r"] = w.call("POST", f"/datasets/{ident}/delete", {"apply": True, "token": plan["token"]}, ok=None)

    t = threading.Thread(target=go)
    t.start()
    for _ in range(500):
        if w.disposed:
            break
        time.sleep(0.01)
    assert w.disposed
    r = w.client.put(f"/api/v1/datasets/{ident}/upload?name=late.png&offset=0&total=1", content=b"x", headers=w.token)
    assert r.status_code == 409 and r.json()["error"] == "busy", r.text
    r = w.call("PUT", f"/datasets/{ident}/caption/a.png", {"text": "x", "stamp": "none", "file": "a.txt"}, ok=(409,))
    assert r.json()["error"] == "busy"
    r = w.call("POST", f"/datasets/{ident}/captions/bulk", {"find": "car", "replace": "x", "apply": True,
                                                            "token": "t"}, ok=(409,))
    assert r.json()["error"] == "busy"
    w.gate.set()
    t.join(10)
    assert result["r"].status_code == 200, result["r"].text
    assert not ds.exists()


# ---------------------------------------------------------------- delete, unlist, copy


def test_delete_plan_token_apply_and_untick(w, tmp_path):
    ds = anna(w)
    keep = anna(w, "bob")
    ident = w.ident(ds)
    w.change({"datasets": [{"path": str(ds)}, {"path": str(keep)}]})
    rev = w.ui.draft().rev
    plan = w.call("POST", f"/datasets/{ident}/delete", {"apply": False}).json()
    assert (plan["images"], plan["captions"]) == (3, 2) and plan["bytes"] > 0 and plan["token"]
    assert plan["disposal"] in ("recycle", "permanent") and plan["why"]
    img(ds / "late.png")  # the folder changed after the plan
    assert w.call("POST", f"/datasets/{ident}/delete", {"apply": True, "token": plan["token"]},
                  ok=(409,)).json()["error"] == "changed"
    plan = w.call("POST", f"/datasets/{ident}/delete", {"apply": False}).json()
    out = w.call("POST", f"/datasets/{ident}/delete", {"apply": True, "token": plan["token"]}).json()
    assert out["deleted"] is True and out["draft_rev"] == rev + 1 and w.disposed == [ds.resolve()]
    assert w.rows() == [str(keep)] and not ds.exists()
    assert ident not in [d["id"] for d in out["datasets"]]
    assert w.call("POST", f"/datasets/{ident}/delete", {"apply": False}, ok=(404,)).json()["error"] == "dataset"
    outside = tmp_path / "ext"
    img(outside / "e.png")
    w.call("POST", "/datasets/add", {"path": str(outside)})
    assert w.call("POST", f"/datasets/{w.ident(outside)}/delete", {"apply": False},
                  ok=(409,)).json()["error"] == "refused" and outside.is_dir()


def test_unlist_registry_only_and_untick(w, tmp_path):
    ds = anna(w)
    outside = tmp_path / "ext"
    img(outside / "e.png")
    w.call("POST", "/datasets/add", {"path": str(outside)})
    w.change({"datasets": [{"path": str(outside)}, {"path": str(ds)}]})
    assert w.call("POST", f"/datasets/{w.ident(ds)}/unlist", ok=(409,)).json()["error"] == "not_registered"
    rev = w.ui.draft().rev
    out = w.call("POST", f"/datasets/{w.ident(outside)}/unlist").json()
    assert out["draft_rev"] == rev + 1 and w.rows() == [str(ds)] and outside.is_dir()
    assert w.ident(outside) not in [d["id"] for d in out["datasets"]]


def test_copy_from_a_folder_as_a_job_and_cancel(w, tmp_path, monkeypatch):
    ds = anna(w)
    ident = w.ident(ds)
    src = tmp_path / "src"
    img(src / "a.png")  # (the dataset has one: kept)
    img(src / "deep" / "n.png", "new")
    (src / "notes.doc").write_text("x", encoding="utf-8")
    job = w.call("POST", f"/datasets/{ident}/copy-from", {"path": str(src)}).json()["job"]
    assert job["kind"] == "copy" and job["dataset_id"] == ident
    done = w.wait(job["id"])
    assert done["state"] == "done" and done["result"] == {"copied": 2, "kept": 1, "skipped": 1}
    assert (ds / "deep" / "n.txt").read_text(encoding="utf-8") == "new"
    # the classic refusal comes back as the job's error
    bad = w.wait(w.call("POST", f"/datasets/{ident}/copy-from", {"path": str(ds / "sub")}).json()["job"]["id"])
    assert bad["state"] == "failed" and "not the dataset itself" in bad["error"]
    # a long copy: a second one is refused, Cancel stops it
    release = threading.Event()

    def slow(src_, dest, progress=None, cancel=None):
        for i in range(1000):
            if cancel():
                return {"copied": i, "kept": 0, "ignored": 0, "cancelled": True}
            progress(i, 1000)
            release.wait(0.01)
        return {"copied": 1000, "kept": 0, "ignored": 0}

    monkeypatch.setattr(w.ds, "copy", slow)
    job = w.call("POST", f"/datasets/{ident}/copy-from", {"path": str(src)}).json()["job"]
    assert w.call("POST", f"/datasets/{ident}/copy-from", {"path": str(src)}, ok=(409,)).json()["error"] == "busy"
    assert w.call("POST", f"/datasets/{ident}/delete", {"apply": False}, ok=(409,)).json()["error"] == "busy"
    listed = next(d for d in w.call("GET", "/datasets").json()["datasets"] if d["id"] == ident)
    assert listed["in_use"] == "A copy"
    assert w.call("POST", f"/datasets/jobs/{job['id']}/cancel").json()["job"]["text"] == "Stopping..."
    end = w.wait(job["id"])
    assert end["state"] == "cancelled" and end["result"]["cancelled"] is True
    assert w.call("GET", f"/datasets/jobs/{job['id']}").json()["job"]["state"] == "cancelled"


# ---------------------------------------------------------------- Hugging Face zips and the password


def test_hf_zips_add_download_password_forget(w):
    out = w.call("POST", "/datasets/hf", {"rows": [{"link": LINK, "name": "kiwi", "password": SENTINEL},
                                                   {"link": "not a link", "name": "bad", "password": SENTINEL}],
                                          "download": False}).json()
    assert [a["name"] for a in out["added"]] == ["kiwi"] and out["failed"][0]["row"] == 1
    kid = out["added"][0]["id"]
    assert kid == w.ident(w.root / "kiwi") and "remote_note" not in out
    row = next(d for d in out["datasets"] if d["id"] == kid)
    assert row["source"] == "hf" and row["exists"] is False and row["hf"]["has_password"] is True
    assert w.call("GET", f"/datasets/{kid}/pictures", ok=(404,)).json()["error"] == "missing"
    src = w.call("GET", "/datasets/hf").json()["sources"]
    assert src[0]["name"] == "kiwi" and src[0]["has_password"] is True and src[0]["downloaded"] is False
    remote = w.call("GET", "/datasets/hf", headers=PROXIED).json()
    assert remote["remote_note"] == webui.HF_REMOTE_PAGE_NOTE
    # download: plan, then the job (same id before and after)
    plan = w.call("POST", "/datasets/hf/kiwi/download", {"apply": False}).json()
    assert plan["changed"] is False and plan["id"] == kid
    job = w.call("POST", "/datasets/hf/kiwi/download", {"apply": True, "token": plan["token"]}).json()["job"]
    assert w.wait(job["id"])["state"] == "done" and (w.root / "kiwi" / "z1.png").is_file()
    assert w.call("GET", f"/datasets/{kid}/pictures").json()["total"] == 1
    # changed here: the plan says so; its token replaces them; a stale token is refused
    (w.root / "kiwi" / "z1.txt").write_text("my edit", encoding="utf-8")
    plan = w.call("POST", "/datasets/hf/kiwi/download", {"apply": False}).json()
    assert plan["changed"] is True
    assert w.call("POST", "/datasets/hf/kiwi/download", {"apply": True, "token": "old"},
                  ok=(409,)).json()["error"] == "changed"
    job = w.call("POST", "/datasets/hf/kiwi/download", {"apply": True, "token": plan["token"]}).json()["job"]
    assert w.wait(job["id"])["state"] == "done" and w.fetches[-1] == ("kiwi", True)
    # password: set, removed; unknown source 404
    assert w.call("PUT", "/datasets/hf/kiwi/password", {"password": ""}).json()["has_password"] is False
    assert w.call("PUT", "/datasets/hf/kiwi/password", {"password": SENTINEL}).json()["has_password"] is True
    assert w.call("PUT", "/datasets/hf/nope/password", {"password": "x"}, ok=(404,)).json()["error"] == "hf"
    # forget with the folder: plan, apply, untick
    w.change({"datasets": [{"path": str(w.root / "kiwi")}]})
    plan = w.call("POST", "/datasets/hf/kiwi/forget", {"delete_folder": True, "apply": False}).json()
    assert plan["can_delete_folder"] is True and plan["images"] == 1
    done = w.call("POST", "/datasets/hf/kiwi/forget", {"delete_folder": True, "apply": True,
                                                       "token": plan["token"]}).json()
    assert done["deleted_folder"] is True and not (w.root / "kiwi").exists() and w.rows() == []
    assert w.call("GET", "/datasets/hf").json()["sources"] == []


def test_a_zip_password_never_leaves_the_request(w, monkeypatch, caplog, capsys):
    """A sentinel password through every way the HF routes take one: in no answer (body or header), no job record, no
    log line, no 422; the saved sources file never holds it; a hook whose error quotes it is redacted."""
    caplog.set_level(logging.DEBUG)
    seen = []

    def send(method, route, **kw):
        r = w.client.request(method, "/api/v1" + route, headers={**w.token, **kw.pop("headers", {})}, **kw)
        seen.append(r)
        return r

    send("POST", "/datasets/hf", json={"rows": [{"link": LINK, "name": "kiwi", "password": SENTINEL}],
                                       "download": True})
    send("POST", "/datasets/hf", json={"rows": [{"link": "x", "name": "bad", "password": SENTINEL}]})
    send("POST", "/datasets/hf", json={"rows": [{"link": LINK, "name": "kiwi", "password": [SENTINEL]}]})
    send("POST", "/datasets/hf", json={"rows": [{"link": LINK, "name": "k2", SENTINEL: SENTINEL}]})
    send("POST", "/datasets/hf", content=b'{"rows": [{"password": "' + SENTINEL.encode() + b'"',
         headers={"content-type": "application/json"})
    send("PUT", "/datasets/hf/kiwi/password", json={"password": SENTINEL})
    send("PUT", "/datasets/hf/kiwi/password", json={"password": SENTINEL, "more": 1})
    send("PUT", "/datasets/hf/kiwi/password", json={"password": SENTINEL}, headers=PROXIED)
    send("PUT", f"/datasets/hf/{SENTINEL}/password", json={"password": SENTINEL})
    send("PUT", f"/datasets/{'0' * 16}/upload?name=x.png&offset={SENTINEL}&total=1", content=b"x")
    assert seen[-1].status_code == 422

    def quoting_add(link, name, password):  # (a hook whose own error quotes the password back)
        raise ValueError(f"wrong password {password}")

    monkeypatch.setattr(w.ds, "hf_add", quoting_add)
    r = send("POST", "/datasets/hf", json={"rows": [{"link": LINK, "name": "k3", "password": SENTINEL}]})
    assert "<password>" in r.json()["failed"][0]["message"]
    monkeypatch.setattr(w.ds, "hf_password", lambda name, text: f"refused {text}")
    r = send("PUT", "/datasets/hf/kiwi/password", json={"password": SENTINEL})
    assert r.status_code == 400 and "<password>" in r.json()["message"]
    for job in list(w.svc().jobs._jobs.values()):
        w.svc().jobs.wait(job["id"])
        assert SENTINEL not in json.dumps({k: v for k, v in job.items()})
    send("GET", "/datasets/hf")
    send("GET", "/datasets")
    for r in seen:
        assert SENTINEL not in r.text, (r.request.method, r.request.url, r.text)
        assert all(SENTINEL not in f"{k}: {v}" for k, v in r.headers.items())
    out = capsys.readouterr()
    assert SENTINEL not in out.out and SENTINEL not in out.err
    # (the test client's own log line names the URL it was given; the server's records never hold it)
    # The test client's own request lines ("httpx", or "httpx2" in newer starlette) carry the URLs this test sent
    # on purpose; every other logger (the app's) must never hold the password.
    assert all(SENTINEL not in rec.getMessage() for rec in caplog.records
               if rec.name.split(".")[0] not in ("httpx", "httpx2"))
    assert SENTINEL not in (w.root / hfzip.SOURCES_FILE).read_text(encoding="utf-8")
    assert hfzip.password_for("dataset", "me/pics", "kiwi.zip") == SENTINEL  # (kept only in the password file)


def test_unavailable_without_the_hook(tmp_path):
    hooks = api.Hooks(version="t", job=JobState(job_file=tmp_path / "job.json"), history_root=lambda: tmp_path)
    app = FastAPI()
    api.mount(app, hooks, dist_dir=tmp_path / "dist", names={"mypc"})
    r = TestClient(app, base_url=BASE, client=HERE).get("/api/v1/datasets")
    assert r.status_code == 503 and r.json()["error"] == "unavailable"


def test_validation_errors_elsewhere_keep_their_handler(w):
    """The 422 scrubber only answers under /api/v1: a route of the app outside it keeps FastAPI's own answer."""
    @w.app.get("/elsewhere")
    def elsewhere(n: int):  # noqa: ANN202
        return {"n": n}

    r = w.client.get("/elsewhere?n=abc")
    assert r.status_code == 422 and "detail" in r.json()


# ---------------------------------------------------------------- more refusals


def test_more_refusals(w, tmp_path, monkeypatch):
    ds = anna(w)
    ident = w.ident(ds)
    # the classic delete refusal on a folder dataset: the run going on this PC reads it
    monkeypatch.setattr(webui, "_running_run_paths", lambda: [str(ds)])
    r = w.call("POST", f"/datasets/{ident}/delete", {"apply": False}, ok=(409,)).json()
    assert r["error"] == "refused" and "stop it first" in r["message"] and ds.is_dir()
    monkeypatch.setattr(webui, "_running_run_paths", lambda: None)
    # a malformed upload id (the classic tag rule)
    url = f"/api/v1/datasets/{ident}/upload?name=n.png&offset=0&total=1&uid=bad!id"
    r = w.client.put(url, content=b"x", headers=w.token)
    assert r.status_code == 400 and r.json()["error"] == "upload" and not (ds / "n.png").exists()
    # an added folder that is gone: listed, its file routes answer 404 missing
    gone = tmp_path / "gone_later"
    img(gone / "g.png", "cap")
    w.call("POST", "/datasets/add", {"path": str(gone)})
    import shutil

    shutil.rmtree(gone)
    gid = w.ident(gone)
    assert next(d for d in w.call("GET", "/datasets").json()["datasets"] if d["id"] == gid)["exists"] is False
    for method, route, body in (("GET", f"/datasets/{gid}/pictures", None),
                                ("PUT", f"/datasets/{gid}/caption/g.png", {"text": "x", "stamp": "none",
                                                                           "file": "g.txt"})):
        assert w.call(method, route, body, ok=(404,)).json()["error"] == "missing", route
    r = w.client.put(f"/api/v1/datasets/{gid}/upload?name=n.png&offset=0&total=1", content=b"x", headers=w.token)
    assert r.status_code == 404 and r.json()["error"] == "missing" and not gone.exists()


def test_hf_refusals_and_cancel(w, monkeypatch):
    w.call("POST", "/datasets/hf", {"rows": [{"link": LINK, "name": "kiwi", "password": ""}]})
    # forget with the folder of a zip that was never unzipped here
    r = w.call("POST", "/datasets/hf/kiwi/forget", {"delete_folder": True, "apply": False}, ok=(400,)).json()
    assert r["error"] == "bad_request"
    # the run going on this PC trains on it: no download, no forget with its folder
    monkeypatch.setattr(webui, "hf_run_uses", lambda path: True)
    assert w.call("POST", "/datasets/hf/kiwi/download", {"apply": False}, ok=(409,)).json()["error"] == "busy"
    plan = w.call("POST", "/datasets/hf/kiwi/download", {"apply": False}, ok=(409,))
    assert "trained on" in plan.json()["message"]
    monkeypatch.setattr(webui, "hf_run_uses", lambda path: False)
    job = w.call("POST", "/datasets/hf/kiwi/download", {"apply": True, "token": w.call(
        "POST", "/datasets/hf/kiwi/download", {"apply": False}).json()["token"]}).json()["job"]
    assert w.wait(job["id"])["state"] == "done"
    monkeypatch.setattr(webui, "hf_run_uses", lambda path: True)
    plan = w.call("POST", "/datasets/hf/kiwi/forget", {"delete_folder": True, "apply": False}).json()
    r = w.call("POST", "/datasets/hf/kiwi/forget", {"delete_folder": True, "apply": True, "token": plan["token"]},
               ok=(409,)).json()
    assert r["error"] == "busy" and (w.root / "kiwi").is_dir()
    monkeypatch.setattr(webui, "hf_run_uses", lambda path: False)
    # Cancel stops a download: the job ends cancelled
    started = threading.Event()

    def slow(name, progress=None, cancel=None, overwrite_changes=False):
        started.set()
        for _ in range(1000):
            if cancel():
                raise RuntimeError("stopped")
            time.sleep(0.01)
        raise AssertionError("never cancelled")

    monkeypatch.setattr(w.ds, "hf_fetch", slow)
    plan = w.call("POST", "/datasets/hf/kiwi/download", {"apply": False}).json()
    job = w.call("POST", "/datasets/hf/kiwi/download", {"apply": True, "token": plan["token"]}).json()["job"]
    assert started.wait(5)
    kid = w.ident(w.root / "kiwi")
    assert next(d for d in w.call("GET", "/datasets").json()["datasets"] if d["id"] == kid)["in_use"] == \
        "A Hugging Face download"
    r = w.client.put(f"/api/v1/datasets/{kid}/upload?name=n.png&offset=0&total=1", content=b"x", headers=w.token)
    assert r.status_code == 409 and r.json()["error"] == "busy"
    w.call("POST", f"/datasets/jobs/{job['id']}/cancel")
    end = w.wait(job["id"])
    assert end["state"] == "cancelled" and "nothing was changed" in end["text"] + str(end.get("error"))


def test_bulk_skips_a_caption_written_during_the_pass(w, monkeypatch):
    """The write guard is taken per caption: a caption another program changed after the plan is left alone and named
    in `skipped` (not counted, not in the undo snapshot)."""
    ds = anna(w)
    ident = w.ident(ds)
    route = f"/datasets/{ident}/captions/bulk"
    plan = w.call("POST", route, {"find": "car", "replace": "bike"}).json()
    svc = w.svc()
    real_plan = svc._bulk_plan

    def plan_then_edit(*a, **k):
        out = real_plan(*a, **k)
        (ds / "sub" / "c.txt").write_text("someone else", encoding="utf-8")
        return out

    monkeypatch.setattr(svc, "_bulk_plan", plan_then_edit)
    done = w.call("POST", route, {"find": "car", "replace": "bike", "apply": True, "token": plan["token"]}).json()
    assert done["count"] == 1 and done["skipped"] == ["sub/c.txt"]
    assert (ds / "sub" / "c.txt").read_text(encoding="utf-8") == "someone else"
    assert w.call("GET", f"/datasets/{ident}/captions/undo").json()["count"] == 1
