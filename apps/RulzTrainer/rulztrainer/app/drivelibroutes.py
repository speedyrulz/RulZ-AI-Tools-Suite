"""The files this app keeps in the user's Google Drive, in the new UI (docs/drive-to-rentals-contract.md, sections 5, 9
and 14): the list, what is lent to a rental now, Remove, and the LoRAs that go to Drive from this PC and back. The
Google side is rulz_drive's and the list drivelib's, both reached only through the one Fleet (Hooks.fleet().drive and
.library). api.mount calls register() before its catch-all.

- GET /drive/library: the list, from any device; on a vast.ai instance an empty one that says why.
- POST /drive/library/check, DELETE /drive/library/{uid}, POST /drive/library/rebuild: never on an instance.
- POST /drive/loras (a file of this PC) and POST /drive/loras/{uid}/download (to this PC): only from a browser on this
  PC, never on an instance. Both are jobs: GET /drive/jobs/{id}, POST /drive/jobs/{id}/cancel.

No answer, error or log line holds a file id, a folder id or an address of Google: rows are built field by field, never
from an item as it is. Every route is a plain def (the worker pool): most of them ask Google.

An upload is recorded in the library before its first byte, and one LoRA is uploaded at a time on this PC, whichever
program does it (_alone). So whoever holds that lock knows that every LoRA still "uploading" in the library was left by
a program that ended, and settles it: Google has it whole, or it is forgotten."""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
import threading
import time
from pathlib import Path

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from .. import drivelib, drivezip, hfzip, loratest
from .answers import JSONResponse
from . import dsjobs, state
from .security import ApiError, is_local_viewer, local_only, register_local_only
from .testroutes import redact

FOLDER = "LoRAs"  # below the app's folder in Drive
HERE = "Google Drive"  # below the downloads folder of this PC: what comes back
LOCK = "drive_loras.lock"  # beside the library
LENT_TTL = 20.0  # seconds one answer of Google about the lent copies is reused
SWEEP_EVERY = 600.0
PATH_MAX = 4000

REFUSED = "Google Drive is set up in the RulZ AI Trainer on your own PC."
OFF = "Google Drive is not connected: connect it on the GPUs page first."
AGAIN = "Google no longer accepts the sign-in: connect Google Drive again."
SETTINGS = "The training settings continue from it."
UNKNOWN_USE = "It is not known what uses this file, so it is not removed"

_UID = re.compile(r"[0-9a-f]{16}")
_BAD_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_going_down: dict[str, Path] = {}  # uid -> the file a download of this program writes: two never choose the same one
_guard = threading.Lock()


def _rd():
    return drivelib._rulz_drive()


# ---------------------------------------------------------------- LoRAs to Drive and back (no routes)


@contextlib.contextmanager
def _alone(library, progress=None, cancel=None, wait: bool = True):
    """The one upload of a LoRA (or removal of one) on this PC at a time. Gives False when wait is not wanted and one
    runs."""
    rd = _rd()
    lock = rd._Lock(library.path.with_name(LOCK), 0.0)
    while True:
        rd._stopped(cancel)
        try:
            lock.__enter__()
            break
        except rd.DriveError as e:
            if e.kind != "rate":
                raise
        if not wait:
            yield False
            return
        if progress is not None:
            progress("Waiting for another LoRA that goes to Google Drive...", 0.0)
        time.sleep(0.2)
    try:
        yield True
    finally:
        lock.__exit__(None, None, None)


def settle_loras(drive, library) -> None:
    """Finish what an ended or cancelled upload of a LoRA left: a file that Google has whole is taken into the list, or
    deleted when it was cancelled; the record of any other is dropped. Within _alone. DriveError when Google cannot
    answer now."""
    rd = _rd()
    for uid, item in library.items("lora").items():
        if item["state"] != "uploading":
            continue
        found = rd.problem(item, drive.confirm([item["id"]])[item["id"]])
        if found == "unsure":
            continue  # (Google still works on it: at the next one)
        if not found and not item.get("cancelled"):
            library.update(uid, state="ready")
            continue
        if not found:
            drive.remove(item["id"], item["name"], item["parent"])
        library.drop(uid)


def _settings_of(path: Path) -> dict:
    """What a test of the LoRA needs to know once its run is gone (loratest.recorded_settings), without a password and
    without settings too large for the list."""
    found = dict(loratest.recorded_settings(path))
    config = found.get("config")
    if isinstance(config, dict):
        found["config"] = config = {k: v for k, v in config.items() if "password" not in str(k).lower()}
        if len(json.dumps(config)) > drivelib.CONFIG_MAX:
            return {}
    return {k: v for k, v in found.items() if "password" not in str(k).lower()}


def _check_lora_file(path: Path) -> int:
    """The size of a .safetensors file of this PC; ValueError with a text that may be shown for anything else."""
    if path.suffix != ".safetensors":
        raise ValueError("Choose a LoRA file: its name ends in .safetensors.")
    try:
        if not path.is_file():
            raise ValueError("That file is not on this PC.")
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = int.from_bytes(f.read(8), "little")
            ok = 2 <= head <= min(size - 8, loratest.HEADER_MAX) and isinstance(json.loads(f.read(head)), dict)
    except OSError as e:
        raise ValueError(f"The file cannot be read ({e.strerror or type(e).__name__}).") from None
    except (ValueError, RecursionError) as e:
        if type(e) is ValueError:
            raise
        ok = False
    if not ok:
        raise ValueError("That is not a .safetensors file that can be read.")
    return size


def _sha256(path: Path, tell, stopped) -> tuple[str, int]:
    digest, size = hashlib.sha256(), 0
    try:
        with open(path, "rb") as f:
            while block := f.read(8 * 1024 * 1024):
                stopped()
                digest.update(block)
                size += len(block)
                tell(size)
    except OSError as e:
        raise ValueError(f"The file cannot be read ({e.strerror or type(e).__name__}).") from None
    return digest.hexdigest(), size


def upload_lora(path, *, drive, library, runs=lambda: [], progress=None, cancel=None) -> dict:
    """Upload a LoRA file of this PC into LoRAs/ in Google Drive and list it: {"uid", "name", "already" (Google had it
    before)}. The file is only read. ValueError or DriveError with texts that may be shown; a cancel is DriveError
    "cancelled"."""
    rd, path = _rd(), Path(path)
    _check_lora_file(path)
    if library.problem():
        raise drivelib.LibraryError(library.problem())
    drive.token()  # (not connected: said at once)
    step = drivezip._steps(progress)
    with _alone(library, progress, cancel):
        settle_loras(drive, library)
        size = _check_lora_file(path)
        sha, size = _sha256(path, step(f"Reading {path.name}", size, 0.0, 0.1), lambda: rd._stopped(cancel))
        uid = drivelib.uid_of(sha)
        drivelib.lora_value(uid, path.name)  # (a name that no setting could hold)
        old = library.lora_entry(uid, runs())
        if old is not None and old["sha256"] == sha:
            why = library.check({uid: old}, drive)[uid]
            if not why:
                return {"uid": uid, "name": old["name"], "already": True}
            if library.entry(uid):
                library.drop(uid)  # (Google no longer has it so: it is uploaded again)
        about = _settings_of(path)
        item = library.get(uid)
        try:
            entry = drive.put(path, f"{FOLDER}/{path.name}", size=size, sha256=sha, marks={"rulz": "lora", "uid": uid},
                              began=item if item and item["state"] == "uploading" else None,
                              pending=lambda record: library.add("lora", record, "uploading", cancelled=False, **about),
                              progress=step(f"Uploading {path.name}", size, 0.1, 1.0), cancel=cancel)
            library.add("lora", entry, "ready", cancelled=False, **about)
        except rd.DriveError as e:
            if e.kind == "cancelled" and (library.get(uid) or {}).get("state") == "uploading":
                # its last bytes may have arrived all the same: said first, so that nobody takes what was cancelled
                with contextlib.suppress(ValueError, rd.DriveError):
                    library.update(uid, cancelled=True)
                    settle_loras(drive, library)
            raise
    return {"uid": uid, "name": path.name, "already": False}


def _same_file(path: Path, entry: dict, stopped) -> bool:
    return (path.is_file() and path.stat().st_size == entry["size"]
            and _sha256(path, lambda done: None, stopped)[0] == entry["sha256"])


def download_lora(uid: str, folder: Path, *, drive, library, runs=lambda: [], progress=None, cancel=None) -> dict:
    """Bring a LoRA of Google Drive to this PC: {"uid", "name", "path", "already" (it was there)}. It goes to
    folder/<name>; when another file has that name, to folder/<its uid>/<name>. No other file is written over."""
    entry = library.lora_entry(uid, runs())
    if entry is None:
        raise drivelib.LibraryError(library.problem() or drivelib.NOT_THERE)
    name = _BAD_NAME.sub("_", entry["name"]).strip(" .")  # (it may come from an instance)
    if not name.endswith(".safetensors") or name.split(".")[0].casefold() in hfzip._RESERVED:
        name = f"{uid}.safetensors"
    stopped = lambda: _rd()._stopped(cancel)  # noqa: E731
    for target in (folder / name, folder / uid / name):
        if _same_file(target, entry, stopped):
            return {"uid": uid, "name": name, "path": str(target), "already": True}
        with _guard:
            if target.exists() or target in _going_down.values():
                continue
            if uid in _going_down:
                raise ValueError(f"{name} is being downloaded already.")
            _going_down[uid] = target
        try:
            drive.get(entry, target, progress=drivezip._steps(progress)(f"Downloading {name}", entry["size"], 0.0, 1.0),
                      cancel=cancel, over=False)
        finally:
            with _guard:
                _going_down.pop(uid, None)
        return {"uid": uid, "name": name, "path": str(target), "already": False}
    raise ValueError(f"There are other files called {name} in the downloads folder: move them first.")


# ---------------------------------------------------------------- what is still used, and the sweep


def sweep_when_due(fleet, manager, last: dict, every: float = SWEEP_EVERY, clock=time.monotonic) -> bool:
    """For the Fleet's loop: at its start and every ten minutes hand the clean-up of the datasets and LoRAs in Google
    Drive to a lane of the Fleet (it asks Google); whether it did. It finishes what ended programs left, and deletes the
    zips that a newer save replaced, once no send may still fetch them (manager() -> the SendManager; None: nobody can
    say it, and none is deleted). Never raises. last: the caller's {} for this function's own use.

    A PC that never set Drive up is not asked about it, and Google is asked only when the list has something to do."""
    try:
        now = clock()
        if now - last.get("at", -every) < every:
            return False
        last["at"] = now
        if fleet._drive is None and not _rd().CONFIG.is_file():
            return False
        rows = [r for kind in ("dataset", "lora") for r in fleet.library.items(kind).values()]
        if not any(r["state"] == "uploading" or r.get("unrecorded") or r.get("replaces") for r in rows) \
                and not drivezip.left_passwords(fleet.library):
            return False
        fleet.submit("", "zips", ("sweep_zips",), lambda: _sweep(fleet, manager))
        return True
    except Exception as e:  # noqa: BLE001  (a clean-up that cannot be handed over holds up no look)
        print(f"[google drive] the clean-up could not start ({type(e).__name__})", flush=True)
        return False


def _sweep(fleet, manager) -> None:
    """One clean-up, while Drive is connected. A failure is logged by its type alone: its text may name a file."""
    try:
        if fleet.drive.status()["state"] != "ready":
            return
        sends = manager()
        drivezip.sweep(drive=fleet.drive, library=fleet.library, in_use=sends.drive_in_use if sends else None)
        with _alone(fleet.library, wait=False) as mine:
            if mine:
                settle_loras(fleet.drive, fleet.library)
    except Exception as e:  # noqa: BLE001
        print(f"[google drive] the clean-up will be tried again ({type(e).__name__})", flush=True)


# ---------------------------------------------------------------- the routes


class InUse(ApiError):
    """A file that something still needs: uses, as the list has them ("used_by")."""

    def __init__(self, uses: list[dict]):
        super().__init__(409, "in_use", " ".join(u["text"] for u in uses))
        self.uses = uses


def register(api, ui, *, json_body, no_store: dict) -> None:
    hooks = ui.hooks
    jobs = dsjobs.Jobs(scrub=lambda text: redact(text, 400), kinds=("upload", "download"))
    ui.drive_jobs = jobs  # (tests wait for them)
    changing = threading.Lock()  # one removal or rebuild at a time
    asking = threading.Lock()
    seen: dict = {"lent": None, "why": {}, "at": None}  # Google's last answers: lent copies, and the last check

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def on_instance() -> bool:
        return state.instance_view(hooks) is not None

    def not_on_instance() -> None:
        if on_instance():
            raise ApiError(403, "instance", REFUSED)

    def fleet_():
        found = hooks.fleet() if hooks.fleet is not None else None
        if found is None or getattr(found, "library", None) is None:
            raise ApiError(503, "unavailable", "The vast.ai fleet is not available here.")
        return found

    def do(what: str, fn):
        """A call of the Fleet, its Drive or its library: their own refusals are 409 `drive` or `library` with their
        texts; anything else gets a fixed text, and only its type is logged."""
        rd = _rd()
        try:
            return fn()
        except ApiError:
            raise
        except rd.DriveError as e:
            code, text = "drive", e.message
        except ValueError as e:  # (LibraryError, and drivezip's)
            code, text = "library", redact(str(e), 400)
        except Exception as e:  # noqa: BLE001
            print(f"[new ui] google drive: {what}: {type(e).__name__}", flush=True)
            code, text = "drive", f"Google Drive: {what} did not work on this PC."
        raise ApiError(409, code, text)

    def drive_state(fleet) -> str:
        return do("reading the settings", fleet.drive.status)["state"]

    def need_drive(fleet) -> None:
        now = drive_state(fleet)
        if now != "ready":
            raise ApiError(409, "not_connected", AGAIN if now == "again" else OFF)

    # ------------------------------------------------ what uses a file

    def settings_lora() -> set[str]:
        """The uids of the LoRAs that the settings on the Train page, or those the classic page kept, continue from."""
        values = []
        if hooks.form_factory is not None:
            values.append((ui.draft().whole_state().get("form") or {}).get("resume_from"))
        classic = hooks.classic("load_form_state") if hooks.classic is not None else None
        if callable(classic):
            values.append(((classic() or {}).get("form") or {}).get("resume_from"))
        return {found[0] for found in map(drivelib.parse_lora, values) if found}

    def sender():
        """The SendManager, None in an app without sends. Raises when there should be one: its sends are not known."""
        if hooks.send is None:
            return None
        sends = hooks.send.manager()
        if sends is None:
            raise ValueError("the sends to vast.ai cannot be read.")
        return sends

    def uses(uid: str, of_settings: set[str], sends) -> list[dict]:
        """What uses a file besides a rental that downloads it now: [{"kind": "dataset" | "settings" | "send", "name",
        "text"}]. Raises when any of them cannot be read: never "nothing" then."""
        out = [{"kind": "dataset", "name": name, "text": f"The dataset {name} uses it."} for name in drivezip.uses(uid)]
        if uid in of_settings:
            out.append({"kind": "settings", "name": "", "text": SETTINGS})
        if sends is not None and sends.drive_in_use(uid):
            out.append({"kind": "send", "name": "", "text": "A send to vast.ai may still need it."})
        return out

    # ------------------------------------------------ the list

    def lent_now(fleet) -> tuple[list | None, str | None]:
        """(the lent copies, None) or (None, why Google could not say it), one answer for LENT_TTL seconds."""
        with asking:
            kept = seen["lent"]
            if kept is None or time.monotonic() - kept[0] > LENT_TTL:
                try:
                    rows = [{"name": redact(str(r["name"]), 200), "since": r["since"], "until": r["until"],
                             "here": bool(r["here"])} for r in do("looking for shared copies", fleet.drive.lent)]
                    kept = (time.monotonic(), rows, None)
                except ApiError as e:
                    kept = (time.monotonic(), None, e.message)
                seen["lent"] = kept
            return kept[1], kept[2]

    def view(request: Request) -> dict:
        fleet = fleet_()
        library, now = fleet.library, drive_state(fleet)
        runs = fleet.runs()
        owned = {e["id"]: str(r.get("job") or "") for r in runs for e in drivelib._run_loras(r)}
        items, rows = library.items(), []
        try:
            settings, sends, unknown = settings_lora(), sender(), ""
        except Exception as e:  # noqa: BLE001  (the list is shown all the same; nothing can be removed)
            print(f"[new ui] google drive: reading what uses the files: {type(e).__name__}", flush=True)
            settings, sends, unknown = set(), None, UNKNOWN_USE + "."

        def row(uid, name, kind, size, at, origin, state_, run, about) -> dict:
            used, why = [], unknown
            if not why:
                try:
                    used = uses(uid, settings, sends)
                except Exception as e:  # noqa: BLE001
                    text = f": {redact(str(e), 300)}" if isinstance(e, ValueError) else "."
                    why = UNKNOWN_USE + text
            if run:
                why = "It belongs to a run: it goes when the run's files are removed."
            elif state_ == "uploading":
                why = "It is still being uploaded."
            elif used:
                why = " ".join(u["text"] for u in used)
            return {"uid": uid, "name": redact(name, 200), "kind": kind, "size": size, "at": at or None,
                    "from": redact(origin, 200), "state": state_, "problem": seen["why"].get(uid) or None,
                    "used_by": used, "removable": not why, "reason": why or None, **about}

        for uid, item in items.items():
            run = item["id"] in owned
            about = {"dataset": redact(str(item["dataset"]), 200) if item.get("dataset") else None,
                     "value": None, "pair": False}
            if item["kind"] == "lora":
                about.update(_lora_about(uid, item["name"], item["state"]))
            rows.append(row(uid, item["name"], item["kind"], item["size"], drivelib._when(item.get("at")),
                            owned.get(item["id"]) or str(item.get("job") or ""), item["state"], run, about))
        for found in library.loras(runs):
            if found["uid"] not in items:
                rows.append(row(found["uid"], found["name"], "lora", found["size"], found["at"], found["from"], "ready",
                                True, {"dataset": None, **_lora_about(found["uid"], found["name"], "ready")}))
        rows.sort(key=lambda r: r["at"] or 0, reverse=True)
        lent, trouble = lent_now(fleet) if now == "ready" else ([], None)
        return {"state": now, "connected": now == "ready", "local": is_local_viewer(request),
                "line": {"ready": "", "again": AGAIN}.get(now, OFF), "problem": library.problem() or None, "items": rows,
                "checked_at": seen["at"], "lent": lent, "lent_error": trouble,
                "jobs": [job_view(j) for j in jobs.all()]}

    def _lora_about(uid: str, name: str, state_: str) -> dict:
        """value: what the setting "continue from" takes; None for a file that cannot be picked there."""
        pair = drivelib.split_expert(name.removesuffix(".safetensors"))[1] is not None
        value = None
        if state_ == "ready" and not pair:
            with contextlib.suppress(drivelib.LibraryError):
                value = drivelib.lora_value(uid, name)
        return {"value": value, "pair": pair}

    def job_view(job: dict) -> dict:
        return {k: v for k, v in job.items() if k != "dataset_id"}

    @api.get("/drive/library")
    def api_library(request: Request) -> Response:
        """The files in Drive that this app knows: the module's list, then each run's own LoRAs."""
        if on_instance():
            return reply({"state": "off", "connected": False, "local": False, "line": REFUSED, "problem": None,
                          "items": [], "checked_at": None, "lent": [], "lent_error": None, "jobs": []})
        return reply(view(request))

    anywhere = [Depends(not_on_instance)]

    @api.post("/drive/library/check", dependencies=anywhere)
    def api_library_check(request: Request, body=Depends(json_body)) -> Response:
        """{}: ask Google whether it still has each file as recorded, and settle what ended uploads left. The answer is
        GET /drive/library, whose rows have `problem` until the next check."""
        if body != {}:
            raise ApiError(400, "bad_request", "The body is {}.")
        fleet = fleet_()
        need_drive(fleet)

        def ask() -> dict[str, str]:
            library = fleet.library
            drivezip.sweep(drive=fleet.drive, library=library)
            with _alone(library, wait=False) as mine:
                if mine:
                    settle_loras(fleet.drive, library)
            runs = fleet.runs()
            wanted = {uid: item for uid, item in library.items().items() if item["state"] == "ready"}
            for found in library.loras(runs):
                wanted.setdefault(found["uid"], library.lora_entry(found["uid"], runs))
            return library.check({uid: entry for uid, entry in wanted.items() if entry}, fleet.drive)

        found = do("checking the files", ask)
        seen.update(why=found, at=round(time.time()), lent=None)
        return reply(view(request))

    @api.post("/drive/library/rebuild", dependencies=anywhere)
    def api_library_rebuild(request: Request, body=Depends(json_body)) -> Response:
        """{}: take into the list what Drive has with this app's mark (Library.rebuild): GET's answer and "added". A
        damaged list is kept beside the new one."""
        if body != {}:
            raise ApiError(400, "bad_request", "The body is {}.")
        fleet = fleet_()
        need_drive(fleet)
        with changing:
            added = do("rebuilding the list", lambda: fleet.library.rebuild(fleet.drive))
        return reply({**view(request), "added": added})

    @api.delete("/drive/library/{uid}", dependencies=anywhere)
    def api_library_remove(uid: str, request: Request, body=Depends(json_body)) -> Response:
        """{"confirm": true}: delete the file in Drive for good, then forget it: GET's answer and "message". 409
        `in_use` with "uses" while a dataset, the settings, a send or a rental needs it; 409 `run` for a run's own file;
        409 `busy` while an upload goes on. A file that is not in Drive any more, or that the user renamed or moved
        there, is only taken off the list."""
        if not isinstance(body, dict) or body != {"confirm": True} or body["confirm"] is not True:
            raise ApiError(400, "bad_request", 'The body is {"confirm": true}.')
        try:
            message, _ = take_out(fleet_(), uid)
        except InUse as e:
            return reply({"error": e.code, "message": e.message, "uses": e.uses}, e.status)
        return reply({**view(request), "message": message})

    def take_out(fleet, uid: str) -> tuple[str, bool]:
        """Delete a file of the library in Drive, then forget it: what was done, in words, and whether the file was
        deleted. ApiError as at the route above, whose rules these are; InUse has the uses. Also for the datasets' own
        Remove (ui.drive_remove)."""
        library, drive = fleet.library, fleet.drive

        def look() -> dict:
            """The item, after every check that asks nothing of Google."""
            if library.problem():
                raise ApiError(409, "library", library.problem())
            runs = fleet.runs()
            item = library.get(uid) if _UID.fullmatch(uid) else None
            own = {e["id"]: e["sha256"][:16] for r in runs for e in drivelib._run_loras(r)}
            if (item and item["id"] in own) or (item is None and uid in own.values()):
                raise ApiError(409, "run", "This file belongs to a run: it goes when the run's files are removed.")
            if item is None:
                raise ApiError(404, "not_found", drivelib.NOT_THERE)
            if item["state"] != "ready" or item.get("unrecorded"):
                raise ApiError(409, "busy", "The file is still being uploaded.")
            return item

        def unused() -> None:
            try:
                found = uses(uid, settings_lora(), sender())
            except Exception as e:  # noqa: BLE001  (not known is not "nothing")
                text = f": {redact(str(e), 300)}" if isinstance(e, ValueError) else "."
                raise InUse([{"kind": "unknown", "name": "", "text": UNKNOWN_USE + text}]) from None
            if found:
                raise InUse(found)

        with changing:
            item = do("reading the list", look)
            unused()
            need_drive(fleet)
            alone = (drivezip._alone(library, wait=False) if item["kind"] == "dataset" else
                     _alone(library, wait=False) if item["kind"] == "lora" else contextlib.nullcontext(True))
            with contextlib.ExitStack() as held:
                if do("waiting for an upload", lambda: held.enter_context(alone)) in (None, False):
                    raise ApiError(409, "busy", "Another file goes to Google Drive now: try again when it is there.")
                item = do("reading the list", look)  # (a save that ended just now may use it)
                unused()
                if do("asking what is shared", lambda: drive.lent_of([item])):
                    raise InUse([{"kind": "lent", "name": "", "text": "A rental downloads it now."}])
                left = do("asking about the file",
                          lambda: library.check({uid: item}, drive))[uid] == drivelib.PROBLEMS["moved"]
                gone = not left and do("deleting the file",
                                       lambda: drive.remove(item["id"], item["name"], item["parent"]))
                do("changing the list", lambda: library.drop(uid))
        seen["why"].pop(uid, None)
        name = redact(item["name"], 200)
        if gone:
            return f"{name} is deleted from Google Drive.", True
        return (f"{name} was renamed or moved in Google Drive, so it stays there. It is off this list." if left else
                f"This Google account has no {name} (any more), so nothing was deleted. It is off this list."), False

    ui.drive_remove = take_out

    # ------------------------------------------------ LoRAs of this PC

    for path in ("/drive/loras", "/drive/loras/{uid}/download"):
        register_local_only("POST", f"/api/v1{path}")
    mine = [Depends(local_only), Depends(not_on_instance)]

    def started(key: str, kind: str, work, text: str, about: dict) -> Response:
        """The answer to a press: the job, also when the same one runs already."""
        rd = _rd()

        def run(ctx):
            try:
                return work(lambda said, part: ctx.progress(part, said), ctx.cancel)
            except rd.DriveError as e:
                if e.kind == "cancelled":
                    raise dsjobs.Cancelled("Cancelled.") from None
                raise ValueError(e.message) from None
            except ValueError:
                raise
            except Exception as e:  # noqa: BLE001
                print(f"[new ui] google drive: {kind}: {type(e).__name__}", flush=True)
                raise ValueError("That did not work on this PC.") from None

        try:
            job = jobs.start(key, kind, run, text, about=about)
        except dsjobs.Busy as e:
            job = e.job
        return reply({"job": job_view(job)})

    @api.post("/drive/loras", dependencies=mine)
    def api_lora_upload(body=Depends(json_body)) -> Response:
        """{"path": a .safetensors file of this PC}: {"job"}, whose result is {"uid", "name", "already"}."""
        typed = body.get("path") if isinstance(body, dict) and set(body) == {"path"} else None
        if not isinstance(typed, str) or not typed.strip() or len(typed) > PATH_MAX or "\x00" in typed:
            raise ApiError(400, "bad_request", 'The body is {"path": <a .safetensors file of this PC>}.')
        path = Path(typed.strip())
        path = path if path.is_absolute() else Path(hooks.app_root or ".") / path
        try:
            _check_lora_file(path)
        except ValueError as e:
            raise ApiError(400, "file", str(e)) from None
        fleet = fleet_()
        need_drive(fleet)
        if fleet.library.problem():
            raise ApiError(409, "library", fleet.library.problem())
        return started(str(path).casefold(), "upload", lambda progress, cancel: upload_lora(
            path, drive=fleet.drive, library=fleet.library, runs=fleet.runs, progress=progress, cancel=cancel),
            f"Reading {path.name}...", {"name": path.name, "uid": None})

    @api.post("/drive/loras/{uid}/download", dependencies=mine)
    def api_lora_download(uid: str, body=Depends(json_body)) -> Response:
        """{}: bring a LoRA of Drive into "Google Drive" below this PC's downloads folder: {"job"}, whose result is
        {"uid", "name", "path", "already"}."""
        if body != {}:
            raise ApiError(400, "bad_request", "The body is {}.")
        fleet = fleet_()
        entry = fleet.library.lora_entry(uid, fleet.runs()) if _UID.fullmatch(uid) else None
        if entry is None:
            raise ApiError(404, "not_found", fleet.library.problem() or drivelib.NOT_THERE)
        need_drive(fleet)
        gone = fleet.pulls_missing()
        if gone is not None:
            raise ApiError(409, "folder", "The downloads folder of this PC is not there now: look at Settings.")

        def work(progress, cancel) -> dict:
            out = download_lora(uid, Path(fleet.pulls) / HERE, drive=fleet.drive, library=fleet.library,
                                runs=fleet.runs, progress=progress, cancel=cancel)
            return {**out, "path": out["path"].replace("\\", "/")}

        name = redact(entry["name"], 200)
        return started(uid, "download", work, f"Downloading {name}...", {"name": name, "uid": uid})

    @api.get("/drive/jobs/{job_id}")
    def api_drive_job(job_id: str) -> Response:
        job = jobs.get(job_id)
        if job is None:
            raise ApiError(404, "job", "No such job (finished jobs are kept 10 minutes).")
        return reply({"job": job_view(job)})

    @api.post("/drive/jobs/{job_id}/cancel")
    def api_drive_job_cancel(job_id: str) -> Response:
        job = jobs.cancel(job_id)
        if job is None:
            raise ApiError(404, "job", "No such job (finished jobs are kept 10 minutes).")
        return reply({"job": job_view(job)})
