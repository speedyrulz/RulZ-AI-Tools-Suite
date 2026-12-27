"""The Send dialog's answers about files of the user's Google Drive (docs/drive-to-rentals-contract.md, sections 8 and
14; rulztrainer/app/sendroutes.py): a dataset's zip and a LoRA to continue from that the instance downloads. The routes of
test_app_send_routes.py over the World of test_drive_send_from.py (the Google of test_drive_google.py)."""
# ruff: noqa: F811 - the fixtures are the other files'
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))
sys.path.insert(0, str(ROOT / "tests"))

from test_app_send_routes import App, preview, send_body  # noqa: E402
from test_drive_agent import at_once  # noqa: E402,F401
from test_drive_google import SECRETS, google, only_this_pc, sha  # noqa: E402,F401
from test_drive_send_from import LORA, PW, ZIP, dw  # noqa: E402,F401

from rulztrainer.app import sendroutes  # noqa: E402

@pytest.fixture
def app(tmp_path, monkeypatch, dw):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    a = App(tmp_path, monkeypatch, world=dw)
    a.draft.config = {"dataset_dir": "datasets/anna", "steps": 100, "output_dir": "C:/out"}
    return a


def nothing_secret(app, answer):
    text = json.dumps(answer)
    for bad in (*app.w.google.files, "googleapis", "drive.usercontent", PW, *SECRETS):
        assert bad not in text, bad


def test_a_zip_and_a_lora_of_google_drive_are_no_uploads(app):
    app.w.anna(encrypted=True, cache=b"packed " * 9)
    app.draft.config["resume_from"] = app.w.lora()
    p = preview(app, {"kind": "instance", "id": 1})
    assert p["blockers"] == [] and p["can_send"] is True and p["needs_confirm"] is False
    d, f = p["datasets"][0], p["files"][0]
    assert (d["name"], d["kind"], d["uploads"], d["path"]) == ("anna", "hf_zip", False, None)
    assert d["label"] == "Google Drive zip, downloaded by the instance"
    assert d["source"] == {"store": "drive", "uid": sha(ZIP)[:16], "size": len(ZIP), "name": "anna.zip",
                           "encrypted": True, "cache": True}
    assert (f["kind"], f["path"], f["name"], f["keys"], f["default"]) == \
        ("link", None, "face.safetensors", ["resume_from"], "link")
    assert f["options"] == [{"key": "link", "label": "The instance downloads it from Google Drive"}]
    assert f["source"] == {"store": "drive", "uid": sha(LORA)[:16], "size": len(LORA), "name": "face.safetensors"}
    assert (p["datasets_upload_bytes"], p["files_bytes"], p["link_bytes"]) == (0, 0, len(LORA))
    assert p["datasets_disk_bytes"] == 2 * len(ZIP) and p["upload_text"] == ""
    nothing_secret(app, p)


def test_the_disk_of_a_rental_counts_the_zip_its_files_and_the_lora(app):
    app.w.anna()
    app.draft.config["resume_from"] = app.w.lora()
    asked = []
    app.hooks.rent_warnings = lambda offer, disk, bid, need, models: asked.append(need) or []
    app.offer(100)
    preview(app, {"kind": "rent", "offer_id": 100})
    assert asked == [2 * len(ZIP) + len(LORA)]


def test_such_a_send_needs_no_uploads_confirm_and_asks_google_nothing_twice(app):
    app.w.anna(save_cache=False)
    app.draft.config["resume_from"] = value = app.w.lora()
    p = preview(app)
    app.w.google.requests.clear()
    r = app.client.post("/api/v1/sends", json=send_body(p, choices={}, confirm_uploads=False))
    assert r.status_code == 200, r.text
    asked = [q for m, path, q, *_ in app.w.google.requests if m == "GET" and path == "/drive/v3/files"]
    assert not [q for q in asked if "lent" not in str(q)]  # (the lending looks for old copies, nothing else is listed)
    nothing_secret(app, r.json())
    sid = r.json()["send"]["id"]
    assert value in app.w.mgr._raw(sid)["links"]
    assert app.w.mgr.drive_in_use(sha(LORA)[:16]) and app.w.mgr.drive_in_use(sha(ZIP)[:16])


def test_a_dataset_saved_again_after_the_preview_must_be_looked_at_again(app):
    app.w.anna(save_cache=False)
    p = preview(app)
    app.w.anna(b"another zip " * 30, save_cache=False)
    r = app.client.post("/api/v1/sends", json=send_body(p, choices={}))
    assert r.status_code == 409 and r.json()["error"] == "changed" and app.w.mgr.sends() == []


def test_a_lora_that_nobody_knows_is_a_blocker_in_words(app):
    app.w.anna()
    app.draft.config["resume_from"] = "drive-lora:0123456789abcdef/other.safetensors"
    p = preview(app)
    assert p["can_send"] is False
    assert [b["key"] for b in p["blockers"]] == ["resume_from"] and "Google Drive" in p["blockers"][0]["reason"]
    nothing_secret(app, p)


@pytest.mark.parametrize("case", ["trashed", "unlisted", "off"])
def test_a_zip_that_google_does_not_have_blocks_before_anything_is_rented(app, case):
    """The manager finds it only when the machine runs, and bills."""
    uid = app.w.anna()
    if case == "trashed":
        app.w.google.files[app.w.lib.get(uid)["id"]]["trashed"] = True
    elif case == "unlisted":
        app.w.lib.drop(uid)
    else:
        app.w.drive.path.unlink()
    p = preview(app)
    assert p["can_send"] is False and [(b["key"], b["path"]) for b in p["blockers"]] == [("datasets", "anna")]
    assert "Google Drive" in p["blockers"][0]["reason"]
    r = app.client.post("/api/v1/sends", json=send_body(p, choices={}))
    assert r.status_code == 409 and r.json()["error"] == "blocked" and app.w.mgr.sends() == []
    nothing_secret(app, p)


def test_a_google_that_does_not_answer_is_a_note(app):
    app.w.anna()
    app.w.google.fault("GET", "/drive/v3/files", 99, 500, "backendError")
    p = preview(app)
    assert p["blockers"] == [] and "could not be asked" in p["zip_notes"][0]


def test_a_hugging_face_zip_keeps_its_answer(app):
    d = {"path": "", "name": "e", "kind": "hf_zip", "files": 0, "bytes": 5,
         "source": {"repo_type": "dataset", "repo_id": "me/s", "path": "e.zip", "commit": "c", "size": 5}}
    view = sendroutes.dataset_view(d)
    assert "label" not in view and view["source"] == d["source"]
