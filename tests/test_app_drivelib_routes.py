"""The files kept in Google Drive in the new UI (docs/drive-to-rentals-contract.md, sections 5, 9 and 14):
rulztrainer/app/drivelibroutes.py. The Fleet is the fake of test_app_drive_routes.py with a real library; its Drive is a
real one against the Google of test_drive_google.py. No connection leaves this PC."""
# ruff: noqa: F811 - the fixtures are test_app_drive_routes.py's
import json
import struct
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))
sys.path.insert(0, str(ROOT / "tests"))

import rulz_drive as rd  # noqa: E402
from test_app_drive_routes import (PROXIED, env, get, google, make_ready, no_secret, send)  # noqa: E402,F401
from test_drive_google import only_this_pc, sha  # noqa: E402,F401

from rulztrainer import drivelib, drivezip, hfzip  # noqa: E402
from rulztrainer.app import drivelibroutes as dlr  # noqa: E402
from rulztrainer.app import security  # noqa: E402

LIB = "/drive/library"


def lora(path: Path, fill=b"a", meta=None) -> Path:
    """A small .safetensors file, with metadata of its own."""
    head = json.dumps({"__metadata__": meta or {}, "x.lora_A": {"dtype": "U8", "shape": [64],
                                                                "data_offsets": [0, 64]}}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(head)) + head + fill * 64)
    return path


@pytest.fixture
def world(env, monkeypatch, tmp_path):
    """env with a library, and nothing that uses a file: no dataset, no settings, no send."""
    monkeypatch.setattr(hfzip, "DATASETS_ROOT", tmp_path / "datasets")
    (tmp_path / "datasets").mkdir()
    env.fleet.library = drivelib.Library(tmp_path / "home" / "drive_library.json")
    env.fleet.pulls_missing = lambda: None
    env.fleet.jobs = []
    env.fleet.submit = lambda iid, lane, mark, fn: env.fleet.jobs.append(fn) or True
    env.fleet._drive = env.drive
    env.lib = env.fleet.library
    env.sending = set()
    env.hooks.send = SimpleNamespace(manager=lambda: SimpleNamespace(drive_in_use=lambda uid: uid in env.sending))
    env.form = {}
    env.hooks.classic = lambda name: {"load_form_state": lambda: {"form": env.form}}.get(name)
    make_ready(env)
    env.google.add("rootfolderid1", "RulZ AI Trainer", "my_drive", rd.FOLDER)
    return env


def there(env, name="face.safetensors", kind="lora", data=b"face", state="ready", **more) -> str:
    """A file in Drive and its item in the library; its uid."""
    env.google.next += 1
    fid = f"keptfile_{env.google.next:06d}"
    uid = sha(data)[:16]
    env.google.add(fid, name, "rootfolderid1", "application/octet-stream", data, {"rulz": kind, "uid": uid})
    env.lib.add(kind, {"id": fid, "name": name, "parent": "rootfolderid1", "size": len(data), "sha256": sha(data)},
                state, at=1000 + env.google.next, **more)
    return uid


def clean(env, r):
    """An answer without a secret, a file id or an address of Google."""
    no_secret(env, r)
    for bad in (*env.google.files, "rootfolderid1", "googleapis", "usercontent", str(env.google.base)):
        assert bad not in r.text, bad
    return r


def library(env, **kw):
    r = clean(env, get(env, LIB, **kw))
    assert r.status_code == 200, r.text
    assert r.headers["cache-control"] == "no-store"
    return r.json()


def finished(env, r, timeout=20):
    assert r.status_code == 200, r.text
    jid = r.json()["job"]["id"]
    assert env.ui.drive_jobs.wait(jid, timeout)["state"] != "running"
    job = clean(env, get(env, f"/drive/jobs/{jid}"))
    return job.json()["job"]


def refused(env, r, status, code):
    clean(env, r)
    assert (r.status_code, r.json()["error"]) == (status, code), r.text
    return r.json()


def remove(env, uid, body=None, **kw):
    return send(env, "DELETE", f"{LIB}/{uid}", {"confirm": True} if body is None else body, **kw)


# ---------------------------------------------------------------- the list


def test_the_list_has_every_kind_and_no_id(world):
    env = world
    zipped, pack = there(env, "anna.zip", "dataset", b"zip", dataset="anna"), there(env, "anna.rulzcache.zip", "cache",
                                                                                    b"pack", dataset="anna")
    mine = there(env, data=b"mine", job="old", config={"seed": 1})
    half = there(env, "half.safetensors", data=b"half", state="uploading")
    runs = {"id": "runsfile00001", "name": "krea_best.safetensors", "parent": "rootfolderid1", "size": 4,
            "sha256": sha(b"runs"), "at": 5000, "kinds": ["best"]}
    pair = {**runs, "id": "runsfile00002", "name": "krea_high_noise.safetensors", "sha256": sha(b"pair"), "at": 4999}
    env.fleet.records["1-r1"]["drive_files"] = {"krea/a": runs, "krea/b": pair}
    out = library(env)
    assert set(out) == {"state", "connected", "local", "line", "problem", "items", "checked_at", "lent", "lent_error",
                        "jobs"}
    assert (out["state"], out["connected"], out["local"], out["problem"], out["lent"]) == ("ready", True, True, None, [])
    rows = {r["uid"]: r for r in out["items"]}
    assert [r["at"] for r in out["items"]] == sorted((r["at"] for r in out["items"]), reverse=True) and len(rows) == 6
    assert all(set(r) == {"uid", "name", "kind", "size", "at", "from", "state", "problem", "used_by", "removable",
                          "reason", "dataset", "value", "pair"} for r in rows.values())
    assert (rows[zipped]["kind"], rows[zipped]["dataset"], rows[zipped]["value"]) == ("dataset", "anna", None)
    assert rows[pack]["kind"] == "cache" and rows[pack]["removable"] is True
    assert (rows[mine]["from"], rows[mine]["value"]) == ("old", f"drive-lora:{mine}/face.safetensors")
    assert (rows[half]["state"], rows[half]["removable"], rows[half]["value"]) == ("uploading", False, None)
    of_run = rows[sha(b"runs")[:16]]
    assert (of_run["from"], of_run["removable"], of_run["value"] is None) == ("krea", False, False)
    assert "belongs to a run" in of_run["reason"]
    assert rows[sha(b"pair")[:16]]["pair"] is True and rows[sha(b"pair")[:16]]["value"] is None
    remote = library(env, headers=PROXIED)
    assert remote["local"] is False and len(remote["items"]) == 6


def test_the_list_says_what_is_lent_and_asks_google_once(world):
    env = world
    env.google.add("lentfile000001", "anna.zip", "my_drive", "application/octet-stream", b"x", {
        "rulz": "lent", "until": str(int(time.time()) + 600), "pc": "f" * 16, "pid": "1", "began": "1"})
    row = library(env)["lent"][0]
    assert (row["name"], row["here"]) == ("anna.zip", False) and set(row) == {"name", "since", "until", "here"}
    asked = len(env.google.requests)
    library(env)
    assert len(env.google.requests) == asked


def test_the_list_is_there_while_google_is_not(world):
    env = world
    uid = there(env)
    env.google.token_error = (500, "down")
    out = library(env)
    assert out["lent"] is None and out["lent_error"] and [r["uid"] for r in out["items"]] == [uid]
    env.drive.path.unlink()
    off = library(env)
    assert (off["state"], off["connected"], off["lent"]) == ("off", False, []) and "not connected" in off["line"]
    assert [r["uid"] for r in off["items"]] == [uid]


def test_what_cannot_be_known_is_never_called_unused(world, tmp_path):
    env = world
    uid = there(env, "anna.zip", "dataset", b"zip")
    (tmp_path / "datasets" / drivezip.SOURCES_FILE).write_text("{broken", encoding="utf-8")
    row = library(env)["items"][0]
    assert row["removable"] is False and "not known" in row["reason"] and str(tmp_path) not in row["reason"]
    said = refused(env, remove(env, uid), 409, "in_use")
    assert "not known" in said["message"] and env.lib.get(uid) and "keptfile_000001" in env.google.files
    (tmp_path / "datasets" / drivezip.SOURCES_FILE).unlink()
    env.hooks.classic = lambda name: (lambda: 1 / 0)
    assert library(env)["items"][0]["removable"] is False
    refused(env, remove(env, uid), 409, "in_use")
    assert env.lib.get(uid)


# ---------------------------------------------------------------- check and rebuild


def test_check_says_what_google_no_longer_has(world):
    env = world
    good, gone, moved = there(env), there(env, data=b"gone"), there(env, data=b"moved")
    del env.google.files[env.lib.get(gone)["id"]]
    env.google.files[env.lib.get(moved)["id"]]["name"] = "other.safetensors"
    assert library(env)["checked_at"] is None
    r = clean(env, send(env, "POST", f"{LIB}/check", {}))
    rows = {row["uid"]: row["problem"] for row in r.json()["items"]}
    assert rows == {good: None, gone: "Google Drive no longer has it", moved: "it was renamed or moved in Google Drive"}
    assert r.json()["checked_at"] and {r["uid"]: r["problem"] for r in library(env)["items"]} == rows


def test_check_settles_what_ended_uploads_left(world):
    env = world
    whole = there(env, data=b"whole", state="uploading")
    lost = there(env, data=b"lost", state="uploading")
    stopped = there(env, data=b"stopped", state="uploading", cancelled=True)
    kept = env.lib.get(stopped)["id"]
    del env.google.files[env.lib.get(lost)["id"]]
    r = clean(env, send(env, "POST", f"{LIB}/check", {}))
    assert {row["uid"]: row["state"] for row in r.json()["items"]} == {whole: "ready"}
    assert kept not in env.google.files


def test_check_leaves_an_upload_of_another_program_alone(world):
    env = world
    uid = there(env, state="uploading")
    del env.google.files[env.lib.get(uid)["id"]]
    with dlr._alone(env.lib) as mine:
        assert mine and send(env, "POST", f"{LIB}/check", {}).status_code == 200
        assert env.lib.get(uid)["state"] == "uploading"


def test_a_damaged_list_is_said_and_rebuilt(world):
    env = world
    uid = there(env, "anna.zip", "dataset", b"zip")
    env.lib.path.write_text("{broken", encoding="utf-8")
    out = library(env)
    assert out["items"] == [] and "damaged" in out["problem"]
    refused(env, remove(env, uid), 409, "library")
    r = clean(env, send(env, "POST", f"{LIB}/rebuild", {}))
    assert r.status_code == 200 and r.json()["added"] == 1 and r.json()["problem"] is None
    assert [row["uid"] for row in r.json()["items"]] == [uid]
    assert list(env.lib.path.parent.glob("drive_library.damaged-*"))


# ---------------------------------------------------------------- Remove


def test_remove_deletes_the_file_and_forgets_it(world):
    env = world
    uid = there(env)
    for body in ({}, {"confirm": False}, {"confirm": 1}, {"confirm": True, "x": 1}, []):
        assert remove(env, uid, body).status_code == 400, body
    r = clean(env, remove(env, uid))
    assert r.status_code == 200 and r.json()["items"] == [], r.text
    assert "face.safetensors is deleted" in r.json()["message"]
    assert "keptfile_000001" not in env.google.files and env.lib.get(uid) is None
    refused(env, remove(env, uid), 404, "not_found")
    refused(env, remove(env, "nonsense"), 404, "not_found")


@pytest.mark.parametrize("how, kind", [("dataset", "dataset"), ("cache", "dataset"), ("draft", "settings"),
                                       ("classic", "settings"), ("send", "send"), ("lent", "lent")])
def test_a_file_that_is_used_is_not_removed(world, tmp_path, how, kind):
    env = world
    uid = there(env, "anna.zip" if how in ("dataset", "cache") else "face.safetensors",
                how if how in ("dataset", "cache") else "lora", b"zip")
    item = env.lib.get(uid)
    if how in ("dataset", "cache"):
        entry = {"store": "drive", "uid": uid, "path": "anna.zip", "size": 3, "sha256": item["sha256"]}
        if how == "cache":
            entry = {**entry, "uid": "f" * 16, "sha256": "f" * 64, "cache": {"uid": uid, "sha256": item["sha256"],
                                                                             "size": 3}}
        (tmp_path / "datasets" / drivezip.SOURCES_FILE).write_text(
            json.dumps({"version": 1, "sources": {"anna": entry}}), encoding="utf-8")
    elif how == "draft":
        env.hooks.form_factory = object()
        env.ui.draft = lambda: SimpleNamespace(
            whole_state=lambda: {"form": {"resume_from": drivelib.lora_value(uid, item["name"])}})
    elif how == "classic":
        env.form["resume_from"] = drivelib.lora_value(uid, item["name"])
    elif how == "send":
        env.sending.add(uid)
    if how == "lent":
        with env.drive.lend(drivelib._bare(item), 60) as address:
            address()
            said = refused(env, remove(env, uid), 409, "in_use")
    else:
        row = library(env)["items"][0]
        assert row["removable"] is False and [u["kind"] for u in row["used_by"]] == [kind]
        said = refused(env, remove(env, uid), 409, "in_use")
    assert [u["kind"] for u in said["uses"]] == [kind] and said["message"]
    assert item["id"] in env.google.files and env.lib.get(uid)


def test_a_runs_own_file_is_not_removed(world):
    env = world
    uid = there(env)
    item = env.lib.get(uid)
    env.fleet.records["1-r1"]["drive_files"] = {"k": {**drivelib._bare(item), "kinds": ["loras"]}}
    refused(env, remove(env, uid), 409, "run")  # (the library and the run's record name the same file)
    env.lib.drop(uid)
    refused(env, remove(env, uid), 409, "run")
    assert item["id"] in env.google.files


def test_a_file_that_goes_up_is_not_removed(world):
    env = world
    refused(env, remove(env, there(env, state="uploading")), 409, "busy")
    zipped = there(env, "anna.zip", "dataset", b"zip")
    with drivezip._alone(env.lib):  # (a dataset is being saved: it may take this very zip)
        refused(env, remove(env, zipped), 409, "busy")
    mine = there(env, data=b"mine")
    with dlr._alone(env.lib):
        refused(env, remove(env, mine), 409, "busy")
    assert env.lib.get(zipped) and env.lib.get(mine)


def test_remove_after_a_crash_between_the_two_steps_and_of_a_moved_file(world, monkeypatch):
    env = world
    uid = there(env)
    fid = env.lib.get(uid)["id"]
    with monkeypatch.context() as m:
        def broken(uid):
            raise drivelib.LibraryError(drivelib.UNWRITABLE)
        m.setattr(env.lib, "drop", broken)
        refused(env, remove(env, uid), 409, "library")
    assert fid not in env.google.files and env.lib.get(uid)
    assert remove(env, uid).status_code == 200 and env.lib.get(uid) is None
    moved = there(env, data=b"moved")
    fid = env.lib.get(moved)["id"]
    env.google.files[fid]["name"] = "mine now.safetensors"
    r = remove(env, moved)
    assert r.status_code == 200 and "stays there" in r.json()["message"]
    assert fid in env.google.files and env.lib.get(moved) is None


def test_a_file_that_this_account_does_not_have_is_not_called_deleted(world, monkeypatch):
    env = world
    uid = there(env)
    row = env.google.files.pop(env.lib.get(uid)["id"])  # (as after a sign-in with another Google account)
    r = clean(env, remove(env, uid))
    said = r.json()["message"]
    assert r.status_code == 200 and env.lib.get(uid) is None and row["data"] == b"face"
    assert "face.safetensors" in said and "deleted from" not in said
    assert "nothing was deleted" in said and "off this list" in said


def test_a_file_stays_listed_while_google_refuses(world):
    env = world
    uid = there(env)
    env.google.fault("DELETE", "/drive/v3/files/", 99, 403, "forbidden")
    refused(env, remove(env, uid), 409, "drive")
    assert env.lib.get(uid)
    env.drive.path.unlink()
    refused(env, remove(env, uid), 409, "not_connected")


# ---------------------------------------------------------------- a LoRA of this PC to Drive


def upload(env, path, **kw):
    return send(env, "POST", "/drive/loras", {"path": str(path)}, **kw)


def test_a_lora_goes_up_with_its_settings(world, tmp_path):
    env = world
    meta = {"rulztrainer_config": json.dumps({"seed": 7, "zip_password": "SENTINELPW"}), "ss_base_model": "x/y"}
    file = lora(tmp_path / "out" / "my face.safetensors", meta=meta)
    before = file.read_bytes()
    r = upload(env, file)
    assert r.json()["job"]["kind"] == "upload" and r.json()["job"]["name"] == "my face.safetensors"
    assert "dataset_id" not in r.json()["job"]
    job = finished(env, r)
    uid = sha(before)[:16]
    assert (job["state"], job["result"]) == ("done", {"uid": uid, "name": "my face.safetensors", "already": False})
    item = env.lib.get(uid)
    assert (item["state"], item["config"], item["base_model"], item["merged"]) == ("ready", {"seed": 7}, "x/y", False)
    row = env.google.files[item["id"]]
    assert row["data"] == before == file.read_bytes() and row["props"] == {"rulz": "lora", "uid": uid}
    assert env.google.path_of(item["id"]) == "RulZ AI Trainer/LoRAs/my face.safetensors"
    assert "SENTINELPW" not in env.lib.path.read_text(encoding="utf-8")
    again = finished(env, upload(env, file))
    assert again["result"]["already"] is True
    assert sum(f["props"].get("rulz") == "lora" for f in env.google.files.values()) == 1
    assert library(env)["jobs"][0]["id"] == again["id"]


def test_a_lora_that_a_run_has_there_is_not_uploaded_twice(world, tmp_path):
    env = world
    file = lora(tmp_path / "krea.safetensors")
    data = file.read_bytes()
    env.google.add("runsfile00001", "krea.safetensors", "rootfolderid1", "application/octet-stream", data)
    entry = {"id": "runsfile00001", "name": "krea.safetensors", "parent": "rootfolderid1", "size": len(data),
             "sha256": sha(data), "kinds": ["loras"]}
    env.fleet.records["1-r1"]["drive_files"] = {"k": entry}
    assert finished(env, upload(env, file))["result"]["already"] is True and env.lib.items() == {}
    del env.google.files["runsfile00001"]
    assert finished(env, upload(env, file))["result"]["already"] is False
    assert env.lib.get(sha(data)[:16])["state"] == "ready"


@pytest.mark.parametrize("what", ["missing", "folder", "text", "short", "ending"])
def test_a_file_that_is_no_lora_is_refused_at_once(world, tmp_path, what):
    env = world
    path = tmp_path / ("a.safetensors" if what != "ending" else "a.ckpt")
    if what == "folder":
        path.mkdir()
    elif what != "missing":
        path.write_bytes({"text": b"not a model at all", "short": b"1", "ending": b"x"}[what])
    said = refused(env, upload(env, path), 400, "file")
    assert str(tmp_path) not in said["message"] and env.ui.drive_jobs.all() == []


def test_bad_bodies_and_a_drive_that_is_off(world, tmp_path):
    env = world
    for body in ({}, {"path": 5}, {"path": " "}, {"path": "x" * 5000}, {"path": "a", "b": 1}, []):
        assert send(env, "POST", "/drive/loras", body).status_code == 400, body
    file = lora(tmp_path / "a.safetensors")
    env.drive.path.unlink()
    refused(env, upload(env, file), 409, "not_connected")
    refused(env, send(env, "POST", f"{LIB}/check", {}), 409, "not_connected")
    refused(env, send(env, "POST", f"{LIB}/rebuild", {}), 409, "not_connected")
    assert get(env, "/drive/jobs/none").status_code == 404
    assert send(env, "POST", "/drive/jobs/none/cancel", {}).status_code == 404


def test_a_cancelled_upload_leaves_nothing(world, tmp_path, monkeypatch):
    env = world
    file = lora(tmp_path / "a.safetensors")
    going, go = threading.Event(), threading.Event()
    real = rd.Drive._send

    def slow(self, address, source, tell, cancel):
        going.set()
        assert go.wait(10)
        real(self, address, source, tell, None)  # (Google has the last byte all the same)
        raise rd.DriveError("cancelled", "Cancelled.")

    monkeypatch.setattr(rd.Drive, "_send", slow)
    r = upload(env, file)
    jid = r.json()["job"]["id"]
    assert going.wait(10)
    assert upload(env, file).json()["job"]["id"] == jid  # (a second press: the same job)
    assert [x["state"] for x in env.lib.items().values()] == ["uploading"]
    c = clean(env, send(env, "POST", f"/drive/jobs/{jid}/cancel", {}))
    assert c.json()["job"]["text"] == "Stopping..."
    go.set()
    job = finished(env, r)
    assert job["state"] == "cancelled" and env.lib.items() == {}
    assert not [f for f in env.google.files.values() if f["props"].get("rulz") == "lora"]


def test_an_upload_that_a_crash_ended_is_taken_up(world, tmp_path, monkeypatch):
    env = world
    file = lora(tmp_path / "a.safetensors")
    with monkeypatch.context() as m:
        def dies(self, *a):
            raise KeyboardInterrupt
        m.setattr(rd.Drive, "_send", dies)
        with pytest.raises(KeyboardInterrupt):
            dlr.upload_lora(file, drive=env.drive, library=env.lib)
    assert [x["state"] for x in env.lib.items().values()] == ["uploading"]
    assert finished(env, upload(env, file))["state"] == "done"
    assert [x["state"] for x in env.lib.items().values()] == ["ready"]


def test_an_upload_that_fails_says_why_without_a_secret(world, tmp_path, capfd):
    env = world
    env.google.quota = {"limit": "10", "usage": "5"}
    job = finished(env, upload(env, lora(tmp_path / "a.safetensors")))
    assert job["state"] == "failed" and "too little room" in job["error"] and env.lib.items() == {}
    out = capfd.readouterr()
    assert "keptfile" not in out.out + out.err and "file_id" not in out.out + out.err


# ---------------------------------------------------------------- a LoRA of Drive to this PC


def download(env, uid, **kw):
    return send(env, "POST", f"/drive/loras/{uid}/download", {}, **kw)


def test_a_lora_comes_down_and_nothing_is_written_over(world):
    env = world
    one, two = there(env, data=b"one"), there(env, data=b"two")
    folder = env.fleet.pulls / dlr.HERE
    done = finished(env, download(env, one))
    assert done["result"] == {"uid": one, "name": "face.safetensors", "already": False,
                              "path": (folder / "face.safetensors").as_posix()}
    assert (folder / "face.safetensors").read_bytes() == b"one"
    other = finished(env, download(env, two))["result"]
    assert other["path"] == (folder / two / "face.safetensors").as_posix() and Path(other["path"]).read_bytes() == b"two"
    assert (folder / "face.safetensors").read_bytes() == b"one"
    assert finished(env, download(env, one))["result"]["already"] is True
    Path(other["path"]).write_bytes(b"the user's own")
    failed = finished(env, download(env, two))
    assert failed["state"] == "failed" and Path(other["path"]).read_bytes() == b"the user's own"
    refused(env, download(env, "0" * 16), 404, "not_found")
    assert send(env, "POST", f"/drive/loras/{one}/download", {"to": "C:/x"}).status_code == 400


@pytest.mark.parametrize("name", ["..\\..\\evil.safetensors", "CON.safetensors", "a:b.safetensors", "x.exe"])
def test_a_name_from_elsewhere_stays_in_the_folder(world, tmp_path, name):
    env = world
    uid = there(env, name)
    path = Path(dlr.download_lora(uid, tmp_path / "down", drive=env.drive, library=env.lib)["path"])
    assert path.parent == tmp_path / "down" and path.suffix == ".safetensors" and path.read_bytes() == b"face"


def test_a_download_that_is_spoiled_or_cannot_go_there(world):
    env = world
    uid = there(env)
    env.google.files[env.lib.get(uid)["id"]]["data"] = b"FACE"
    job = finished(env, download(env, uid))
    assert job["state"] == "failed" and not list(env.fleet.pulls.rglob("*.*"))
    env.fleet.pulls_missing = lambda: Path("Q:/gone")
    refused(env, download(env, uid), 409, "folder")


# ---------------------------------------------------------------- who may


PC_ONLY = [("POST", "/drive/loras", {"path": "C:/x.safetensors"}), ("POST", f"/drive/loras/{'a' * 16}/download", {})]
CHANGES = [*PC_ONLY, ("POST", f"{LIB}/check", {}), ("POST", f"{LIB}/rebuild", {}),
           ("DELETE", f"{LIB}/{'a' * 16}", {"confirm": True})]


@pytest.mark.parametrize("method, path, body", PC_ONLY)
def test_files_of_this_pc_are_only_for_a_browser_on_it(world, method, path, body):
    refused(world, send(world, method, path, body, headers=PROXIED), 403, "local_only")
    assert (method, "/api/v1" + path.replace("a" * 16, "{uid}")) in security.LOCAL_ONLY_ROUTES


def test_on_an_instance_nothing_is_read_or_changed(world):
    env = world
    env.hooks.instance = lambda: {"id": 5}
    env.hooks.fleet = lambda: pytest.fail("there is no Fleet on an instance")
    out = library(env)
    assert out["items"] == [] and "your own PC" in out["line"]
    for method, path, body in CHANGES:
        refused(env, send(env, method, path, body), 403, "instance")
        assert env.client.request(method, "/api/v1" + path, json=body).status_code == 401  # (the page's token)


def test_without_a_fleet_it_says_so(world):
    world.hooks.fleet = None
    assert get(world, LIB).status_code == 503


# ---------------------------------------------------------------- the clean-up of the Fleet's loop


def test_the_clean_up_deletes_a_replaced_zip_once_no_send_needs_it(world, tmp_path):
    env = world
    old, new = there(env, "anna.zip", "dataset", b"old"), None
    new = there(env, "anna.zip", "dataset", b"new", replaces=[old])
    file = env.lib.get(old)["id"]
    clock, last = [0.0], {}

    def tick(manager=lambda: env.hooks.send.manager()):
        clock[0] += dlr.SWEEP_EVERY
        did = dlr.sweep_when_due(env.fleet, manager, last, clock=lambda: clock[0])
        while env.fleet.jobs:
            env.fleet.jobs.pop()()
        return did

    env.sending.add(old)
    assert tick() is True and file in env.google.files
    assert dlr.sweep_when_due(env.fleet, None, last, clock=lambda: clock[0]) is False  # (not due)
    assert tick(lambda: None) is True and file in env.google.files  # (nobody can say what a send needs)
    env.sending.clear()
    assert tick() is True and file not in env.google.files and env.lib.get(old) is None and env.lib.get(new)
    asked = len(env.google.requests)
    assert tick() is False and len(env.google.requests) == asked  # (nothing left to do: Google is not asked)


def test_the_clean_up_runs_on_a_lane_of_the_real_fleet(world, tmp_path):
    import rulz_fleet

    env = world
    old = there(env, "anna.zip", "dataset", b"old")
    there(env, "anna.zip", "dataset", b"new", replaces=[old])
    fleet = rulz_fleet.Fleet(home=tmp_path / "fleet", drive=env.drive, library=env.lib)
    assert dlr.sweep_when_due(fleet, lambda: env.hooks.send.manager(), {}) is True
    end = time.monotonic() + 20
    while env.lib.get(old) is not None and time.monotonic() < end:
        time.sleep(0.02)
    assert env.lib.get(old) is None


def test_the_clean_up_never_raises_and_names_no_file(world, capfd, monkeypatch):
    env = world
    there(env, state="uploading")
    monkeypatch.setattr(env.drive, "confirm", lambda *a, **k: 1 / 0)
    assert dlr.sweep_when_due(env.fleet, lambda: None, {}) is True
    env.fleet.jobs.pop()()
    env.fleet.library = None
    assert dlr.sweep_when_due(env.fleet, lambda: None, {}) is False
    said = capfd.readouterr().out
    assert "ZeroDivisionError" in said and "keptfile" not in said and "face" not in said


def test_a_pc_that_never_set_drive_up_is_not_asked(world, monkeypatch, tmp_path):
    env = world
    there(env, state="uploading")
    env.fleet._drive = None
    monkeypatch.setattr(rd, "CONFIG", tmp_path / "none.json")
    assert dlr.sweep_when_due(env.fleet, lambda: None, {}) is False and env.fleet.jobs == []
