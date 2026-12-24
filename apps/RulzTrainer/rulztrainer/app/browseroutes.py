"""Browse for a file or folder path on the new UI's Train page (parity release 4.105.0, slice J): the classic page's
Browse button (webui.path_field) for the path boxes the new UI draws as plain text. api.mount calls register() before
its catch-all.

Two ways to pick, as the classic page has them:

- POST /browse/pick {"kind": "file" | "dir", "initial"}: the native dialog (webui.tk_dialog through Hooks.tk_dialog)
  on this PC's desktop. Only from a browser on this PC (403 `local_only` elsewhere: a dialog for a remote browser would
  open on the server's screen). 503 `no_dialog` where there is no desktop or the dialog did not open (the page then
  uses the in-page browser, as the classic page does); 409 `busy` while another dialog is open. Answers {"picked":
  false, "path": "", "value": ""} when it was cancelled, else {"picked": true, "path", "value"}.
- POST /browse/list {"kind", "path"?, "initial"?, "all"?}: the in-page browser of the server's files, from any device.
  Exactly what the classic page's in-page browser (webui.server_pick) lets a remote viewer see: any folder the server
  can read, hidden (dot) names left out, files filtered by suffix (the classic default for every Train path box:
  .safetensors; "all": true shows every file), at most BROWSE_LIMIT entries of each kind, folder shortcuts
  (webui.browse_shortcuts). Nothing here limits it further: the classic page does not. The start folder is
  webui.dialog_start_dir(initial) (the box's text; the app folder when it names nothing). POST, so the page's token is
  needed (a plain GET from another page cannot list folders).
- POST /browse/choose {"kind", "path"}: a path the in-page browser picked, checked (a file for "file", a folder for
  "dir": 404 `not_found` otherwise) and answered {"path", "value"}, where `value` is what goes in the box: relative to
  the app folder when inside it (webui._relative), else the path itself, with forward slashes.

The classic functions are reached through Hooks.classic with the names written below (never a name from a request);
a name that is not there answers 503 `unavailable`. Every route is a plain def (the worker pool, never the event loop).
Paths in answers use forward slashes."""
from __future__ import annotations

import threading
from pathlib import Path

from fastapi import Depends
from starlette.responses import Response

from .answers import JSONResponse
from .security import ApiError, local_only, register_local_only

KINDS = ("file", "dir")
MAX_TEXT = 1024
BODY = 'The body is {"kind": "file" or "dir", ...}: see the contract.'
# the classic page's names this module uses (webui.py, module level)
CLASSIC = ("list_folder", "file_suffixes", "browse_shortcuts", "dialog_start_dir", "_relative", "ROOT", "BROWSE_LIMIT")
_dialog = threading.Lock()  # one native dialog at a time (it blocks a worker thread until the person answers)


def slash(path) -> str:
    return str(path).replace("\\", "/")


def text_of(body: dict, key: str, required: bool = False) -> str:
    value = body.get(key, "")
    if value is None:
        value = ""
    if not isinstance(value, str) or len(value) > MAX_TEXT or "\x00" in value or (required and not value.strip()):
        raise ApiError(400, "bad_request", f"{key}: a path of at most {MAX_TEXT} characters.")
    return value


def kind_of(body) -> str:
    if not isinstance(body, dict) or body.get("kind") not in KINDS:
        raise ApiError(400, "bad_request", BODY)
    return body["kind"]


def register(api, ui, *, json_body, no_store: dict) -> None:
    hooks = ui.hooks

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def classic() -> dict:
        """The classic functions, or 503 when this server has none (a test without them, an old hook)."""
        look = hooks.classic
        found = {name: look(name) if look is not None else None for name in CLASSIC}
        if any(v is None for v in found.values()):
            raise ApiError(503, "unavailable", "The server's files cannot be listed here.")
        return found

    def value_of(c: dict, path) -> str:
        """What goes in the box for a picked path: the classic page's _relative, with forward slashes."""
        return slash(c["_relative"](str(path)))

    def is_there(folder: Path, want_dir: bool) -> bool:
        try:
            return folder.is_dir() if want_dir else folder.is_file()
        except OSError:
            return False

    def as_path(c: dict, text: str) -> Path:
        """A typed path: ~ read as the home folder, a relative one taken from the app folder."""
        try:
            p = Path(text.strip()).expanduser()
        except (RuntimeError, OSError, ValueError):
            raise ApiError(404, "not_found", f"Not a folder: {text.strip()}") from None
        return p if p.is_absolute() else Path(c["ROOT"]) / p

    register_local_only("POST", "/api/v1/browse/pick")

    @api.post("/browse/pick", dependencies=[Depends(local_only)])
    def api_browse_pick(body=Depends(json_body)) -> Response:
        """The native dialog (this PC only): {"picked", "path", "value"}."""
        kind = kind_of(body)
        initial = text_of(body, "initial")
        if not hooks.native_dialogs or hooks.tk_dialog is None:
            raise ApiError(503, "no_dialog", "This computer has no desktop to open a dialog on.")
        c = classic()
        if not _dialog.acquire(blocking=False):
            raise ApiError(409, "busy", "A dialog is already open on this PC.")
        try:
            picked = hooks.tk_dialog(kind, initial)
        except Exception as e:  # noqa: BLE001 - no tkinter, no display: the page uses the in-page browser
            raise ApiError(503, "no_dialog", f"The dialog did not open: {type(e).__name__}") from None
        finally:
            _dialog.release()
        picked = str(picked or "")
        if not picked:
            return reply({"picked": False, "path": "", "value": ""})
        return reply({"picked": True, "path": slash(picked), "value": value_of(c, picked)})

    @api.post("/browse/list")
    def api_browse_list(body=Depends(json_body)) -> Response:
        """A folder of the server: its folders, its files (kind "file": the suffix the Train path boxes take, or all),
        the way up and the shortcuts."""
        kind = kind_of(body)
        allf = body.get("all", False)
        if not isinstance(allf, bool):
            raise ApiError(400, "bad_request", "all: true or false.")
        c = classic()
        typed = text_of(body, "path")
        if typed.strip():
            folder = as_path(c, typed)
            if not is_there(folder, True):
                raise ApiError(404, "not_found", f"Not a folder: {slash(folder)}")
        else:
            folder = Path(c["dialog_start_dir"](text_of(body, "initial")))
        suffixes = c["file_suffixes"](None)  # (every Train path box takes the classic default: .safetensors)
        shown = None if allf else suffixes
        dirs, files, error = c["list_folder"](folder, shown, kind)
        limit = int(c["BROWSE_LIMIT"])
        parent = folder.parent
        shortcuts = [{"name": name, "path": slash(path)} for name, path in c["browse_shortcuts"]()]
        return reply({
            "path": slash(folder), "parent": slash(parent) if parent != folder else None,
            "folders": [{"name": d.name, "path": slash(d)} for d in dirs],
            "files": [{"name": p.name, "path": slash(p), "size": int(size)} for p, size in files],
            "error": error, "limit": limit, "limited": len(dirs) >= limit or len(files) >= limit,
            "types": sorted(suffixes) if kind == "file" and suffixes else None, "all": allf,
            "shortcuts": shortcuts})

    @api.post("/browse/choose")
    def api_browse_choose(body=Depends(json_body)) -> Response:
        """A path the in-page browser picked: {"path", "value"} (404 `not_found` when it is not there any more)."""
        kind = kind_of(body)
        typed = text_of(body, "path", required=True)
        c = classic()
        p = as_path(c, typed)
        if not is_there(p, kind == "dir"):
            raise ApiError(404, "not_found", f"Not a {'folder' if kind == 'dir' else 'file'}: {slash(p)}")
        return reply({"path": slash(p), "value": value_of(c, p)})
