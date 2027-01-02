"""Datasets with a zip in Google Drive in the new UI (docs/drive-to-rentals-contract.md, sections 6, 9 and 14): the list,
Save and Save again, a zip of the user's own, save cache, password and Remove, and what the classic page and a run on
this PC make of them. Google is the one of test_drive_google.py on this PC; everything else is test_app_datasets.py's."""
# ruff: noqa: F811 - the fixtures are the other files'
import logging
import sys
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))
sys.path.insert(0, str(ROOT / "tests"))

from test_app_datasets import PROXIED, SENTINEL, World, anna, img  # noqa: E402
from test_drive_google import SECRETS, drive, google, only_this_pc, sha, upload  # noqa: E402,F401
from test_hfzip import aes_zip, needs_pyzipper  # noqa: E402

import webui  # noqa: E402
from rulztrainer import drivelib, drivezip, hfzip  # noqa: E402
from rulztrainer.app import security  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

needs_password = pytest.param(SENTINEL, marks=needs_pyzipper)


@pytest.fixture
def w(tmp_path, monkeypatch, drive, google):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(webui, "DATASETS_ROOT", tmp_path / "datasets")
    monkeypatch.setattr(webui, "ROOT", tmp_path)
    w = World(tmp_path, monkeypatch)
    w.google, w.drive, w.lib, w.sending = google, drive, drivelib.Library(), set()
    w.fleet = SimpleNamespace(drive=drive, library=w.lib, runs=lambda: [])
    w.hooks.fleet = lambda: w.fleet
    w.hooks.send = SimpleNamespace(manager=lambda: SimpleNamespace(drive_in_use=lambda uid: uid in w.sending))
    return w


def clean(w, r, *more):
    for bad in (*w.google.files, "googleapis", w.google.base, SENTINEL, *SECRETS, *more):
        assert bad not in r.text, bad
    return r


def call(w, method, route, body=None, ok=(200,), **kw):
    return clean(w, w.call(method, route, body, ok=ok, **kw)).json()


def page(w):
    return call(w, "GET", "/datasets")


def item(w, name="anna"):
    return next((d for d in page(w)["datasets"] if d["name"] == name), None)


def did(w, name="anna"):
    return item(w, name)["id"]


def save(w, name="anna", body=None, ok="done"):
    out = call(w, "POST", f"/datasets/{did(w, name)}/drive", body or {})
    w.wait(out["job"]["id"])
    job = call(w, "GET", f"/datasets/jobs/{out['job']['id']}")["job"]
    assert job["state"] == ok, job
    return job


def far(w, name="anna", password=None):
    """The dataset saved, and its folder gone from this PC."""
    import shutil

    anna(w, name)
    save(w, name, {} if password is None else {"password": password})
    shutil.rmtree(w.root / name)
    w.svc().invalidate()
    return did(w, name)


def marked(w, kind="dataset"):
    return [f for f, row in w.google.files.items() if row["props"].get("rulz") == kind]


def zip_file(path, password=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if password:
        aes_zip(path, [("a.png", b"1" * 50), ("a.txt", b"words")], password)
    else:
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("a.png", b"1" * 50)
            zf.writestr("a.txt", b"words")
    return path


# ---------------------------------------------------------------- Save and Save again


@pytest.mark.parametrize("password", ["", needs_password])
def test_a_dataset_goes_to_drive_and_says_when_it_changed(w, password):
    anna(w)
    first = item(w)
    assert (first["source"], first["drive"], first["drive_save"]) == ("folder", None, "save")
    assert page(w)["drive"] == {"available": True, "connected": True, "line": "", "jobs": []}
    job = save(w, body={"password": password})
    assert job["kind"] == "drive" and job["name"] == "anna"
    assert set(job["result"]) == {"name", "id", "size", "encrypted"} and job["result"]["encrypted"] is bool(password)
    d = item(w)
    assert (d["source"], d["deletable"], d["exists"], d["images"], d["drive_save"]) == ("folder", True, True, 3, "same")
    assert set(d["drive"]) == {"name", "uid", "size", "encrypted", "has_password", "missing_password", "packed",
                               "changed_here", "save_cache", "cache", "note"}
    assert (d["drive"]["encrypted"], d["drive"]["has_password"], d["drive"]["changed_here"]) == \
        (bool(password), bool(password), False)
    assert page(w)["drive"]["jobs"][0]["id"] == job["id"]
    (w.root / "anna" / "a.txt").write_text("a longer caption than before", encoding="utf-8")
    d = item(w)
    assert d["drive_save"] == "again" and d["drive"]["changed_here"] is True
    old = d["drive"]["uid"]
    again = save(w)  # (no password in the body: the last zip's stays)
    assert again["result"]["encrypted"] is bool(password)
    d = item(w)
    assert d["drive_save"] == "same" and d["drive"]["uid"] != old
    assert len(marked(w)) == 1 and w.lib.get(old) is None  # (nothing needed the old one)


def test_the_old_zip_stays_while_a_send_needs_it(w):
    anna(w)
    save(w)
    old = item(w)["drive"]["uid"]
    w.sending.add(old)
    (w.root / "anna" / "a.txt").write_text("a longer caption than before", encoding="utf-8")
    save(w)
    assert len(marked(w)) == 2 and w.lib.get(old)


def test_what_cannot_be_saved_is_refused_at_once(w, tmp_path):
    other = img(tmp_path / "elsewhere" / "a.png").parent
    call(w, "POST", "/datasets/add", {"path": str(other)})
    assert item(w, "elsewhere")["drive_save"] is None
    said = call(w, "POST", f"/datasets/{did(w, 'elsewhere')}/drive", {}, ok=(409,))
    assert said["error"] == "refused" and "datasets folder" in said["message"]
    hfzip.add_source("https://huggingface.co/datasets/me/p/resolve/main/kiwi.zip", "kiwi", "", w.root, check=False)
    w.svc().invalidate()
    img(w.root / "kiwi" / "a.png")
    assert item(w, "kiwi")["drive_save"] is None
    assert "Hugging Face" in call(w, "POST", f"/datasets/{did(w, 'kiwi')}/drive", {}, ok=(409,))["message"]
    anna(w)
    for body in ({"password": 5}, {"x": 1}, []):
        call(w, "POST", f"/datasets/{did(w)}/drive", body, ok=(400,))
    call(w, "POST", f"/datasets/{'0' * 16}/drive", {}, ok=(404,))
    w.drive.path.unlink()
    assert call(w, "POST", f"/datasets/{did(w)}/drive", {}, ok=(409,))["error"] == "not_connected"
    off = page(w)["drive"]
    assert off["available"] is True and off["connected"] is False and "not connected" in off["line"]
    w.hooks.fleet = None
    assert page(w)["drive"]["available"] is False
    assert call(w, "POST", f"/datasets/{did(w)}/drive", {}, ok=(503,))["error"] == "unavailable"


def test_a_save_can_be_cancelled_and_holds_the_dataset(w, monkeypatch):
    anna(w)
    going, go = threading.Event(), threading.Event()
    real = drivezip._make_zip

    def slow(*a, **k):
        going.set()
        assert go.wait(10)
        return real(*a, **k)

    monkeypatch.setattr(drivezip, "_make_zip", slow)
    ident = did(w)
    job = call(w, "POST", f"/datasets/{ident}/drive", {})["job"]
    assert going.wait(10)
    assert item(w)["in_use"] == "A save to Google Drive"
    assert call(w, "POST", f"/datasets/{ident}/drive", {}, ok=(409,))["error"] == "busy"
    assert call(w, "POST", f"/datasets/{ident}/delete", {}, ok=(409,))["error"] == "busy"
    assert call(w, "POST", f"/datasets/{ident}/copy-from", {"path": str(w.tmp)}, ok=(409,))["error"] == "busy"
    call(w, "POST", f"/datasets/jobs/{job['id']}/cancel")
    go.set()
    assert w.wait(job["id"])["state"] == "cancelled"
    assert marked(w) == [] and w.lib.items() == {} and item(w)["drive"] is None and item(w)["in_use"] is None
    assert (w.root / "anna" / "a.png").is_file()


def test_a_save_that_fails_says_why_and_changes_nothing(w, monkeypatch):
    anna(w)
    w.google.quota = {"limit": "10", "usage": "5"}
    job = save(w, ok="failed")
    assert "too little room" in job["error"] and job["error_kind"] == "quota" and item(w)["drive"] is None
    monkeypatch.setattr(drivezip, "_alone", lambda *a, **k: 1 / 0)
    job = save(w, ok="failed")
    assert job["error"] == "That did not work on this PC." and "error_kind" not in job


# ---------------------------------------------------------------- a zip of the user's own


def test_a_zip_of_this_pc_becomes_a_dataset_that_is_not_here(w, tmp_path):
    path = zip_file(tmp_path / "own" / "bert.zip")
    out = call(w, "POST", "/datasets/drive-zip", {"path": str(path), "name": "bert"})
    assert w.wait(out["job"]["id"])["state"] == "done"
    d = item(w, "bert")
    assert d["id"] == out["id"] == did(w, "bert")
    assert (d["source"], d["exists"], d["deletable"], d["images"], d["drive_save"], d["drive"]["packed"]) == \
        ("drive", False, False, None, None, False)
    assert path.is_file() and not (w.root / "bert").exists()
    call(w, "GET", f"/datasets/{d['id']}/pictures", ok=(404,))
    call(w, "POST", f"/datasets/{d['id']}/drive", {}, ok=(404,))
    assert call(w, "POST", f"/datasets/{d['id']}/delete", {}, ok=(409, 404))
    # its name is taken for everything else
    assert "Google Drive" in call(w, "POST", "/datasets", {"name": "Bert"}, ok=(400, 409))["message"]
    with pytest.raises(ValueError, match="Google Drive"):
        webui.create_dataset("bert", w.root)


@needs_pyzipper
def test_a_zip_with_a_password_asks_for_it(w, tmp_path):
    path = zip_file(tmp_path / "own" / "bert.zip", "right-" + SENTINEL)
    for body in ({}, {"password": "wrong"}):
        out = call(w, "POST", "/datasets/drive-zip", {"path": str(path), "name": "bert", **body})
        w.wait(out["job"]["id"])
        job = call(w, "GET", f"/datasets/jobs/{out['job']['id']}")["job"]
        assert (job["state"], job["error_kind"]) == ("failed", "password"), job
    out = call(w, "POST", "/datasets/drive-zip", {"path": str(path), "name": "bert", "password": "right-" + SENTINEL})
    assert w.wait(out["job"]["id"])["state"] == "done"
    assert item(w, "bert")["drive"]["has_password"] is True


def test_a_zip_that_cannot_be_used_is_refused_at_once(w, tmp_path):
    path = zip_file(tmp_path / "own" / "bert.zip")
    anna(w)
    for body, code in (({"name": "../x"}, "name"), ({"name": ""}, "name"), ({"path": str(tmp_path / "no.zip")}, "file"),
                       ({"path": str(tmp_path)}, "file"), ({"path": 5}, "bad_request"), ({"x": 1}, "bad_request")):
        said = call(w, "POST", "/datasets/drive-zip", {"path": str(path), "name": "bert", **body}, ok=(400,))
        assert said["error"] == code, body
    assert call(w, "POST", "/datasets/drive-zip", {"path": str(path), "name": "ANNA"}, ok=(409,))["error"] == "name"
    assert w.google.requests == []


# ---------------------------------------------------------------- save cache, password, Remove


def test_save_cache_and_password_of_a_zip_in_drive(w):
    ident = far(w)
    on = call(w, "PUT", f"/datasets/{ident}/drive/save_cache", {"on": True})
    assert on["save_cache"] is True and [d["drive"]["save_cache"] for d in on["datasets"]] == [True]
    drivezip.set_cache("anna", {"uid": "c" * 16, "sha256": "c" * 64, "size": 7, "saved": 5}, w.root)
    w.svc().invalidate()
    assert item(w)["drive"]["cache"] == {"size": 7, "saved": 5}
    said = call(w, "PUT", f"/datasets/{ident}/drive/password", {"password": SENTINEL}, ok=(409,))
    assert "has no password" in said["message"]
    for path, body in (("save_cache", {"on": 1}), ("save_cache", {}), ("password", {"password": None})):
        call(w, "PUT", f"/datasets/{ident}/drive/{path}", body, ok=(400,))
    anna(w, "plain")
    call(w, "PUT", f"/datasets/{did(w, 'plain')}/drive/save_cache", {"on": True}, ok=(404,))


@needs_pyzipper
def test_a_forgotten_password_is_said(w):
    ident = far(w, password=SENTINEL)
    assert call(w, "PUT", f"/datasets/{ident}/drive/password", {"password": ""})["has_password"] is False
    assert item(w)["drive"]["missing_password"] is True
    assert call(w, "PUT", f"/datasets/{ident}/drive/password", {"password": SENTINEL})["has_password"] is True
    assert drivezip.password_for("anna", w.root) == SENTINEL


def remove(w, ident, drop, ok=(200,)):
    plan = call(w, "POST", f"/datasets/{ident}/drive/remove", {"delete_file": drop})
    return plan, call(w, "POST", f"/datasets/{ident}/drive/remove",
                      {"delete_file": drop, "apply": True, "token": plan["token"]}, ok=ok)


def test_remove_forgets_the_zip_and_keeps_folder_and_file(w):
    anna(w)
    save(w)
    uid = item(w)["drive"]["uid"]
    plan, done = remove(w, did(w), False)
    assert plan["folder"] is True and "stays on this PC" in plan["message"]
    assert done["deleted_file"] is False and done["draft_rev"] is None and "stays in Google Drive" in done["message"]
    d = item(w)
    assert d["drive"] is None and d["drive_save"] == "save" and d["images"] == 3
    assert w.lib.get(uid) and len(marked(w)) == 1


def test_remove_with_the_file_never_touches_the_folder(w):
    anna(w)
    save(w)
    before = sorted(p.name for p in (w.root / "anna").rglob("*"))
    _, done = remove(w, did(w), True)
    assert done["deleted_file"] is True and marked(w) == [] and w.lib.items() == {}
    assert sorted(p.name for p in (w.root / "anna").rglob("*")) == before
    ident = far(w, "bert")
    w.change({"datasets": [{"path": item(w, "bert")["path"]}]})
    assert item(w, "bert")["training"] is True
    _, done = remove(w, ident, True)
    assert item(w, "bert") is None and w.rows() == [] and done["draft_rev"] is not None


def test_remove_is_refused_while_a_send_needs_it_or_after_a_change(w):
    ident = far(w)
    uid = item(w)["drive"]["uid"]
    w.sending.add(uid)
    call(w, "POST", f"/datasets/{ident}/drive/remove", {}, ok=(409,))
    w.sending.clear()
    plan = call(w, "POST", f"/datasets/{ident}/drive/remove", {})
    drivezip.set_cache("anna", {"uid": "c" * 16, "sha256": "c" * 64, "size": 7, "saved": 5}, w.root)
    said = call(w, "POST", f"/datasets/{ident}/drive/remove", {"apply": True, "token": plan["token"]}, ok=(409,))
    assert said["error"] == "changed" and item(w)["drive"]
    w.drive.path.unlink()
    plan = call(w, "POST", f"/datasets/{ident}/drive/remove", {"delete_file": True})
    said = call(w, "POST", f"/datasets/{ident}/drive/remove",
                {"delete_file": True, "apply": True, "token": plan["token"]}, ok=(409,))
    assert said["error"] == "not_connected" and item(w)["drive"]  # (nothing was forgotten)


@pytest.mark.parametrize("manager", [lambda: None, lambda: 1 / 0])
def test_sends_that_cannot_be_read_remove_nothing(w, manager):
    ident = far(w)
    uid = item(w)["drive"]["uid"]
    plan = call(w, "POST", f"/datasets/{ident}/drive/remove", {"delete_file": True})
    w.hooks.send = SimpleNamespace(manager=manager)
    said = call(w, "POST", f"/datasets/{ident}/drive/remove",
                {"delete_file": True, "apply": True, "token": plan["token"]}, ok=(409,))
    assert said["error"] == "in_use" and "not known" in said["message"] and item(w)["drive"]
    drivezip.remove_source("anna", w.root)
    r = w.client.request("DELETE", f"/api/v1/drive/library/{uid}", json={"confirm": True}, headers=w.token)
    assert r.status_code == 409 and r.json()["uses"][0]["kind"] == "unknown" and len(marked(w)) == 1


def test_a_file_that_google_keeps_is_said_and_stays_in_the_list(w):
    ident = far(w)
    w.google.fault("DELETE", "/drive/v3/files/", 99, 403, "forbidden")
    _, done = remove(w, ident, True)
    assert done["deleted_file"] is False and "could not be deleted" in done["message"]
    assert item(w) is None and len(w.lib.items()) == 1


@pytest.mark.parametrize("why, word", [("another account", "nothing was deleted"), ("renamed", "stays there"),
                                       ("not in the list", "library")])
def test_a_file_that_was_not_deleted_is_not_called_deleted(w, why, word):
    ident = far(w)
    uid = item(w)["drive"]["uid"]
    fid = w.lib.get(uid)["id"]
    if why == "another account":
        w.google.files.pop(fid)
    elif why == "renamed":
        w.google.files[fid]["name"] = "mine now.zip"
    else:
        w.lib.drop(uid)
    _, done = remove(w, ident, True)
    assert done["deleted_file"] is False and word in done["message"] and "deleted from Google" not in done["message"]
    assert item(w) is None and w.lib.items() == {}


def test_only_the_file_that_was_deleted_is_called_deleted(w):
    ident = far(w)
    pack = b"a pack"
    up = w.drive.begin("Datasets/anna/anna.rulzcache.zip", len(pack), sha(pack),
                       marks={"rulz": "cache", "uid": sha(pack)[:16]})
    upload(w.google, up, pack)
    uid = w.lib.add("cache", up.entry(), "ready")
    drivezip.set_cache("anna", {"uid": uid, "sha256": sha(pack), "size": len(pack)}, w.root)
    w.google.files.pop(w.lib.get(uid)["id"])
    _, done = remove(w, ident, True)
    assert done["deleted_file"] is False and "The zip of anna is deleted from Google Drive." in done["message"]
    assert "anna.rulzcache.zip" in done["message"] and marked(w) == [] and w.lib.items() == {}


def test_delete_of_a_folder_says_what_stays_in_drive(w):
    anna(w)
    plain = call(w, "POST", f"/datasets/{did(w)}/delete", {})
    assert "Google Drive" not in plain["why"]
    save(w)
    plan = call(w, "POST", f"/datasets/{did(w)}/delete", {})
    assert "zip stays in Google Drive" in plan["why"] and "only in the folder" not in plan["why"]
    (w.root / "anna" / "a.txt").write_text("a longer caption than before", encoding="utf-8")
    plan = call(w, "POST", f"/datasets/{did(w)}/delete", {})
    assert "only in the folder" in plan["why"]
    call(w, "POST", f"/datasets/{did(w)}/delete", {"apply": True, "token": plan["token"]})
    assert item(w)["source"] == "drive" and item(w)["exists"] is False and len(marked(w)) == 1


# ---------------------------------------------------------------- who may, and the password


def test_a_zip_of_this_pc_is_only_for_a_browser_on_it(w, tmp_path):
    body = {"path": str(zip_file(tmp_path / "bert.zip")), "name": "bert"}
    assert call(w, "POST", "/datasets/drive-zip", body, ok=(403,), headers=PROXIED)["error"] == "local_only"
    assert ("POST", "/api/v1/datasets/drive-zip") in security.LOCAL_ONLY_ROUTES
    anna(w)
    out = call(w, "POST", f"/datasets/{did(w)}/drive", {}, headers=PROXIED)
    assert out["remote_note"] and w.wait(out["job"]["id"])["state"] == "done"


def test_nothing_of_it_on_an_instance(w):
    anna(w)
    ident = did(w)
    w.hooks.instance = lambda: {"id": 5}  # (and a Fleet, which is not asked)
    assert page(w)["drive"]["available"] is False
    for method, path, body in (("POST", "drive-zip", {"path": "x.zip", "name": "b"}), ("POST", f"{ident}/drive", {}),
                               ("PUT", f"{ident}/drive/save_cache", {"on": True}), ("POST", f"{ident}/drive/remove", {}),
                               ("PUT", f"{ident}/drive/password", {"password": "x"})):
        assert call(w, method, f"/datasets/{path}", body, ok=(403,))["error"] == "instance", path


@needs_pyzipper
def test_a_zip_password_is_in_no_answer_log_or_record(w, monkeypatch, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    anna(w)
    save(w, body={"password": SENTINEL})

    def quoting(name, password, **k):
        raise ValueError(f"wrong {password}")

    monkeypatch.setattr(w.ds, "drive_save", quoting)
    assert "<password>" in save(w, body={"password": SENTINEL}, ok="failed")["error"]
    monkeypatch.setattr(w.ds, "drive_password", quoting)
    said = call(w, "PUT", f"/datasets/{did(w)}/drive/password", {"password": SENTINEL}, ok=(409,))
    assert "<password>" in said["message"]
    out = capfd.readouterr()
    texts = [out.out, out.err, *(r.getMessage() for r in caplog.records),
             w.lib.path.read_text(encoding="utf-8"), (w.root / drivezip.SOURCES_FILE).read_text(encoding="utf-8")]
    assert not any(SENTINEL in t for t in texts)
    assert not any(fid in t for t in texts[:-2] for fid in marked(w))


# ---------------------------------------------------------------- the classic page and a run on this PC


def test_the_classic_lists_show_it_and_a_run_here_is_refused(w):
    ident = far(w)
    anna(w, "here")
    assert ident == did(w)
    listed = webui.known_datasets()
    assert "datasets/anna" in listed and "datasets/here" in listed
    assert webui.hf_source_marks() == {webui.DatasetPicker.key("datasets/anna"): "in Google Drive, not on this PC"}
    card = next(c for c in webui.dataset_cards_counts(["datasets/anna"])[0])
    assert card["source"] is None and card["drive"]["name"] == "anna" and card["here"] is False
    row = next(r for r in webui.dataset_list() if r["name"] == "anna")
    assert row["mark"] == "in Google Drive, not on this PC"
    cfg = TrainConfig(datasets=[{"path": "datasets/anna"}])
    why = webui.hf_run_block(cfg)
    assert "in Google Drive" in why and "vast.ai" in why and "Hugging Face" not in why
    assert webui.hf_run_block(TrainConfig(datasets=[{"path": "datasets/here"}])) is None
    assert webui.hf_missing_message(["anna", "x"]).count("not on this PC") == 2


def test_a_changed_folder_is_marked_for_the_classic_page(w):
    anna(w)
    save(w)
    assert webui.hf_source_marks() == {}
    (w.root / "anna" / "a.txt").write_text("a longer caption than before", encoding="utf-8")
    assert webui.hf_source_marks() == {
        webui.DatasetPicker.key("datasets/anna"): "changed here since it was saved to Google Drive"}
    (w.root / drivezip.SOURCES_FILE).write_text("{broken", encoding="utf-8")
    assert webui.hf_source_marks() == {} and "datasets/anna" in webui.known_datasets()


def test_the_fleets_loop_hands_the_clean_up_over(w, monkeypatch):
    seen = []
    monkeypatch.setattr(webui, "fleet", lambda: w.fleet)
    monkeypatch.setattr("rulztrainer.app.drivelibroutes.sweep_when_due", lambda *a: seen.append(a[0]))
    webui.drive_clean_up()
    assert seen == [w.fleet]
    monkeypatch.setattr(webui, "fleet", lambda: 1 / 0)
    webui.drive_clean_up()  # (never an error in the loop)


def test_a_lora_of_google_drive_can_be_set_and_goes_into_a_sends_config(w):
    """What the Send dialog reads of the draft: the text as it is, without a warning that the file is not here."""
    value = drivelib.lora_value("0123456789abcdef", "face.safetensors")
    anna(w)
    w.change({"resume_from": value, "datasets": [{"path": item(w)["path"]}]})
    d = w.ui.draft()
    status, out = d.run_set_config_checked(d.id, d.rev)
    assert status == 200 and out[0].to_dict()["resume_from"] == value
    assert not [t for t in webui.start_warnings(out[0]) if "resume" in t.lower() or "face.safetensors" in t]
