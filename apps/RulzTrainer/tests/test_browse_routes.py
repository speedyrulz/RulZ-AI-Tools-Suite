"""Browse for a path on the new UI's Train page (parity release 4.105.0, slice J): rulztrainer/app/browseroutes.py, POST
/browse/pick (the native dialog, this PC only), /browse/list (the in-page browser of the server's files) and
/browse/choose. The routes are mounted on a bare FastAPI app here (api.py registers them in the real one).

Temporary folders only (webui.ROOT points at one), the classic functions are the real webui ones, and no native dialog is
ever opened: Hooks.tk_dialog is a fake and webui.tk_dialog itself raises if anything reaches it."""
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402

from rulztrainer.app import api as api_mod  # noqa: E402
from rulztrainer.app import browseroutes, security  # noqa: E402
from rulztrainer.app.security import ApiError  # noqa: E402
from rulztrainer.app.state import Hooks  # noqa: E402

HERE = ("127.0.0.1", 50000)
PROXIED = {"x-forwarded-for": "100.64.0.9"}


class World:
    def __init__(self, tmp: Path, monkeypatch, *, native=True, dialog=None, classic="real"):
        self.app_dir = tmp / "app"
        (self.app_dir / "models").mkdir(parents=True)
        monkeypatch.setattr(webui, "ROOT", self.app_dir)
        monkeypatch.setattr(webui, "tk_dialog", self.refuse)  # (the real dialog is never reached)
        self.dialog_calls: list[tuple] = []
        self.dialog_result = dialog
        self.loop_seen: list[bool] = []
        hooks = Hooks(classic=(lambda n: getattr(webui, n, None)) if classic == "real" else classic,
                      tk_dialog=self.fake_dialog, native_dialogs=native)
        app = FastAPI()
        app.add_exception_handler(ApiError, api_mod.api_error_handler)
        router = APIRouter(prefix="/api/v1")
        browseroutes.register(router, SimpleNamespace(hooks=hooks), json_body=api_mod.json_body,
                              no_store=api_mod.NO_STORE)
        app.include_router(router)
        self.client = TestClient(app, base_url="http://127.0.0.1:7870", client=HERE, raise_server_exceptions=False)

    @staticmethod
    def refuse(*a, **k):
        raise AssertionError("the real native dialog was reached")

    def fake_dialog(self, kind, initial=""):
        self.dialog_calls.append((kind, initial))
        try:
            asyncio.get_running_loop()
            self.loop_seen.append(True)  # (a running loop in this thread: the dialog would block the server)
        except RuntimeError:
            self.loop_seen.append(False)
        if isinstance(self.dialog_result, Exception):
            raise self.dialog_result
        return self.dialog_result

    def post(self, path, body, headers=None):
        return self.client.post(f"/api/v1/browse/{path}", json=body, headers=headers or {})


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch, dialog="")


def fill(w: World) -> Path:
    """models/: two LoRAs, a text file, a hidden folder and a sub folder."""
    m = w.app_dir / "models"
    (m / "a.safetensors").write_bytes(b"x" * 10)
    (m / "B.SAFETENSORS").write_bytes(b"y" * 20)
    (m / "notes.txt").write_text("hi", encoding="utf-8")
    (m / ".hidden").mkdir()
    (m / "sub").mkdir()
    (m / "sub" / "c.safetensors").write_bytes(b"z")
    return m


def names(items) -> list[str]:
    return [i["name"] for i in items]


# ---------------------------------------------------------------- the classic functions are there

def test_every_classic_name_is_in_the_real_hooks():
    hooks = webui.new_ui_hooks()
    for name in browseroutes.CLASSIC:
        assert hooks.classic(name) is not None, name


def test_the_native_route_is_registered_local_only(world):  # (register() records it)
    assert ("POST", "/api/v1/browse/pick") in security.LOCAL_ONLY_ROUTES
    assert ("POST", "/api/v1/browse/list") not in security.LOCAL_ONLY_ROUTES  # (the classic in-page browser: any device)


# ---------------------------------------------------------------- the in-page browser

def test_a_folder_lists_its_folders_and_the_safetensors_files_only(world):
    m = fill(world)
    r = world.post("list", {"kind": "file", "path": str(m)})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["path"] == str(m).replace("\\", "/") and d["error"] == ""
    assert names(d["folders"]) == ["sub"]  # (the hidden folder is left out, as the classic browser does)
    assert names(d["files"]) == ["a.safetensors", "B.SAFETENSORS"]  # (by name, upper case too; not the .txt)
    assert d["files"][0] == {"name": "a.safetensors", "path": str(m / "a.safetensors").replace("\\", "/"), "size": 10}
    assert d["types"] == [".safetensors"] and d["all"] is False and d["limited"] is False
    assert d["parent"] == str(m.parent).replace("\\", "/")
    shortcuts = {s["name"]: s["path"] for s in d["shortcuts"]}
    assert shortcuts["RulZ AI Trainer"] == str(world.app_dir).replace("\\", "/")  # (the classic shortcut list)
    assert all("\\" not in p for p in shortcuts.values())


def test_all_files_shows_every_file(world):
    m = fill(world)
    d = world.post("list", {"kind": "file", "path": str(m), "all": True}).json()
    assert names(d["files"]) == ["a.safetensors", "B.SAFETENSORS", "notes.txt"] and d["all"] is True
    assert d["types"] == [".safetensors"]  # (the filter the toggle lifts is still named)


def test_a_folder_pick_lists_folders_only_and_names_no_file_type(world):
    m = fill(world)
    d = world.post("list", {"kind": "dir", "path": str(m)}).json()
    assert names(d["folders"]) == ["sub"] and d["files"] == [] and d["types"] is None


def test_the_start_folder_follows_the_boxs_text_as_the_classic_dialog_does(world):
    m = fill(world)
    # a relative file path of the app folder: its folder
    assert world.post("list", {"kind": "file", "initial": "models/a.safetensors"}).json()["path"] == \
        str(m).replace("\\", "/")
    # a folder: itself
    assert world.post("list", {"kind": "file", "initial": "models/sub"}).json()["path"] == \
        str(m / "sub").replace("\\", "/")
    # a file not created yet: its folder when that exists
    assert world.post("list", {"kind": "file", "initial": "models/new.safetensors"}).json()["path"] == \
        str(m).replace("\\", "/")
    # nothing, or a folder that is not there: the app folder
    assert world.post("list", {"kind": "file"}).json()["path"] == str(world.app_dir).replace("\\", "/")
    assert world.post("list", {"kind": "dir", "initial": "nope/deeper/x"}).json()["path"] == \
        str(world.app_dir).replace("\\", "/")


def test_a_typed_relative_path_is_taken_from_the_app_folder(world):
    fill(world)
    assert world.post("list", {"kind": "dir", "path": "models/sub"}).json()["path"] == \
        str(world.app_dir / "models" / "sub").replace("\\", "/")


def test_the_way_up_ends_at_the_root_of_a_drive(world):
    top = Path(world.app_dir.anchor)
    d = world.post("list", {"kind": "dir", "path": str(top)}).json()
    assert d["parent"] is None


def test_a_path_that_is_not_a_folder_is_a_404(world):
    m = fill(world)
    r = world.post("list", {"kind": "file", "path": str(m / "a.safetensors")})
    assert r.status_code == 404 and r.json()["error"] == "not_found"
    assert world.post("list", {"kind": "file", "path": str(m / "missing")}).status_code == 404


def test_a_long_folder_is_cut_at_the_classic_limit(world, monkeypatch):
    m = fill(world)
    monkeypatch.setattr(webui, "BROWSE_LIMIT", 1)
    d = world.post("list", {"kind": "file", "path": str(m), "all": True}).json()
    assert d["limited"] is True and d["limit"] == 1 and len(d["files"]) == 1 and len(d["folders"]) == 1


@pytest.mark.parametrize("body", [
    {}, {"kind": "folder"}, {"kind": 3}, [], {"kind": "file", "path": 5}, {"kind": "file", "initial": ["x"]},
    {"kind": "file", "path": "a" * 2000}, {"kind": "file", "path": "a\x00b"}, {"kind": "file", "all": "yes"}])
def test_a_bad_body_is_a_400(world, body):
    r = world.post("list", body)
    assert r.status_code == 400 and r.json()["error"] == "bad_request"


def test_any_device_may_list_but_the_listing_needs_the_post(world):
    m = fill(world)
    r = world.post("list", {"kind": "file", "path": str(m)}, PROXIED)
    assert r.status_code == 200 and names(r.json()["files"])
    assert world.client.get("/api/v1/browse/list").status_code == 405


def test_without_the_classic_functions_it_is_unavailable(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, classic=lambda name: None)
    r = w.post("list", {"kind": "file"})
    assert r.status_code == 503 and r.json()["error"] == "unavailable"
    assert w.post("choose", {"kind": "file", "path": "x"}).status_code == 503


# ---------------------------------------------------------------- what a pick puts in the box

def test_choose_answers_the_value_relative_to_the_app_folder(world):
    m = fill(world)
    r = world.post("choose", {"kind": "file", "path": str(m / "a.safetensors")})
    assert r.status_code == 200 and r.json() == {"path": str(m / "a.safetensors").replace("\\", "/"),
                                                  "value": "models/a.safetensors"}
    assert world.post("choose", {"kind": "dir", "path": str(m / "sub")}).json()["value"] == "models/sub"
    assert world.post("choose", {"kind": "file", "path": "models/a.safetensors"}).json()["value"] == \
        "models/a.safetensors"  # (a relative path is taken from the app folder)


def test_choose_keeps_a_path_outside_the_app_folder_whole(world, tmp_path):
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "x.safetensors").write_bytes(b"1")
    v = world.post("choose", {"kind": "file", "path": str(other / "x.safetensors")}).json()["value"]
    assert v == str(other / "x.safetensors").replace("\\", "/")


def test_choose_refuses_what_is_not_there_or_of_the_other_kind(world):
    m = fill(world)
    for kind, path in (("file", m / "sub"), ("dir", m / "a.safetensors"), ("file", m / "gone.safetensors")):
        r = world.post("choose", {"kind": kind, "path": str(path)})
        assert r.status_code == 404 and r.json()["error"] == "not_found", (kind, path)
    assert world.post("choose", {"kind": "file", "path": "  "}).status_code == 400
    assert world.post("choose", {"kind": "file"}).status_code == 400


# ---------------------------------------------------------------- the native dialog

def test_the_native_dialog_answers_the_picked_path_as_the_classic_box_holds_it(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    inside = w.app_dir / "models" / "a.safetensors"
    inside.write_bytes(b"1")
    w.dialog_result = str(inside).replace("\\", "/")  # (tkinter gives forward slashes)
    r = w.post("pick", {"kind": "file", "initial": "models/old.safetensors"})
    assert r.status_code == 200
    assert r.json() == {"picked": True, "path": str(inside).replace("\\", "/"), "value": "models/a.safetensors"}
    assert w.dialog_calls == [("file", "models/old.safetensors")]
    w.dialog_result = str(tmp_path / "other" / "m.safetensors")
    away = w.post("pick", {"kind": "file"}).json()
    assert away["value"] == str(tmp_path / "other" / "m.safetensors").replace("\\", "/")  # (outside: as it is)
    assert w.dialog_calls[-1] == ("file", "")


def test_a_cancelled_dialog_answers_nothing_picked(world):
    r = world.post("pick", {"kind": "dir"})
    assert r.status_code == 200 and r.json() == {"picked": False, "path": "", "value": ""}
    assert world.dialog_calls == [("dir", "")]


def test_the_dialog_never_runs_on_the_event_loop(world):
    world.post("pick", {"kind": "dir"})
    assert world.loop_seen == [False]


def test_the_native_dialog_is_this_pc_only(world):
    r = world.post("pick", {"kind": "file"}, PROXIED)
    assert r.status_code == 403 and r.json()["error"] == "local_only"
    assert world.dialog_calls == []


def test_no_desktop_or_a_dialog_that_fails_is_a_503_the_page_answers_with_its_own_browser(tmp_path, monkeypatch):
    off = World(tmp_path / "a", monkeypatch, native=False)
    r = off.post("pick", {"kind": "file"})
    assert r.status_code == 503 and r.json()["error"] == "no_dialog" and off.dialog_calls == []
    broken = World(tmp_path / "b", monkeypatch, dialog=RuntimeError("no display"))
    r = broken.post("pick", {"kind": "file"})
    assert r.status_code == 503 and r.json()["error"] == "no_dialog"
    assert browseroutes._dialog.acquire(blocking=False)  # (the lock was let go after the failure)
    browseroutes._dialog.release()


def test_only_one_dialog_is_open_at_a_time(world):
    assert browseroutes._dialog.acquire(blocking=False)
    try:
        r = world.post("pick", {"kind": "file"})
        assert r.status_code == 409 and r.json()["error"] == "busy" and world.dialog_calls == []
    finally:
        browseroutes._dialog.release()


def test_a_bad_dialog_body_is_a_400(world):
    assert world.post("pick", {"kind": "x"}).status_code == 400
    assert world.post("pick", {"kind": "file", "initial": 7}).status_code == 400
    assert world.dialog_calls == []

