"""Google Drive for the Fleet's downloads in the new UI (docs/fleet-drive-contract.md, section 6): the connection shown on
GPUs > Automatic downloads. The Google side is rulz_drive's, reached only through the Fleet's one Drive (Hooks.fleet()
.drive): no route here builds one. api.mount calls register() before its catch-all.

- GET /fleet/drive, from any device: {"connected", "state": "off" | "waiting" | "ready" | "again", "client" (whether a
  client ID and secret are kept on this PC), "folder_url", "local", "line", "error" (why the last sign-in failed),
  "note" (what the user has to know about the last one that worked)}.
  Never the client ID, the secret or a token.
- PUT /fleet/drive/client, POST /fleet/drive/connect and DELETE /fleet/drive: only from a browser on this PC and never
  on a vast.ai instance (the key routes' rule: 403 `local_only` elsewhere, 403 `instance` there). A copy that is lent to
  a rental now and cannot be deleted stops PUT and DELETE with 409 `lent` and "names"; {"leave": true} goes on.

The client ID and secret travel only in the PUT body. No answer, error text or log line of this module holds one: a
body is never echoed (its errors are fixed texts), a text that quotes a typed value is replaced, and an exception is
answered with a fixed text with nothing chained to it. The address connect answers (Google's sign-in page, which names
the client ID and the sign-in's one-time state) goes to that press only. Every route is a plain def (the worker pool,
never the event loop)."""
from __future__ import annotations

import json
import threading

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from .answers import JSONResponse
from . import fleetroutes, state
from .security import ApiError, is_local_viewer, local_only, register_local_only
from .testroutes import redact

PATH = "/fleet/drive"
BODY = 'The body is {"client_id": <text>, "client_secret": <text>} or {"file": <the text of the JSON file Google gives>}.'
RESET_BODY = 'The body is empty, or {"reset": true}, {"leave": true} or both.'
NOT_THE_FILE = "That is not the client file Google gives for download (JSON)."
WEB_CLIENT = 'That client is of the type "Web application": create one of the type "Desktop app".'
REFUSED = "Google Drive is set up in the RulZ AI Trainer on your own PC."
FILE_MAX = 20_000  # characters of the client file (Google's is a few hundred)
VALUE_MAX = 500

LINES = {
    "off": "Not connected, so Fleet downloads go to this PC only.",
    "kept": "Not connected. Your client ID and secret are kept on this PC: press Connect.",
    "waiting": "Waiting for you to allow it on Google's page, for 5 minutes at most.",
    "ready": "Connected. What you save to Google Drive goes into the folder RulZ AI Trainer in My Drive.",
    "again": "Google no longer accepts the sign-in. Connect again: until then nothing is uploaded.",
}


class StillLent(ApiError):
    """Copies that are shared with a rental now and could not be deleted, by the names of their files ([]: Google could
    not be asked)."""

    def __init__(self, message: str, names):
        super().__init__(409, "lent", message)
        self.names = [redact(str(n), 200) for n in names]


def client_of(body) -> tuple[str, str]:
    """(client id, client secret) of a PUT body, typed or read from the client file; ApiError 400 with a fixed text."""
    if isinstance(body, dict) and set(body) == {"file"} and isinstance(body["file"], str):
        data = None
        if len(body["file"]) <= FILE_MAX:
            try:
                data = json.loads(body["file"].lstrip(chr(0xFEFF)))
            except (ValueError, RecursionError):
                data = None
        # (raised outside the except: no chain to the parse error, whose text may quote the file)
        if isinstance(data, dict) and "web" in data:
            raise ApiError(400, "invalid", WEB_CLIENT)
        row = data.get("installed") if isinstance(data, dict) else None
        if not isinstance(row, dict):
            raise ApiError(400, "invalid", NOT_THE_FILE)
        values = row.get("client_id"), row.get("client_secret")
        wrong = NOT_THE_FILE
    elif isinstance(body, dict) and set(body) == {"client_id", "client_secret"}:
        values = body["client_id"], body["client_secret"]
        wrong = BODY
    else:
        raise ApiError(400, "bad_request", BODY)
    if not all(isinstance(v, str) and v.strip() and len(v) <= VALUE_MAX for v in values):
        raise ApiError(400, "invalid", wrong)
    return values[0].strip(), values[1].strip()


def register(api, ui, *, json_body, no_store: dict) -> None:
    hooks = ui.hooks
    guard = threading.Lock()  # one change of the connection at a time
    signing: dict = {}  # "sign": the SignIn the last connect started (Drive.status forgets why one failed)

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def on_instance() -> bool:
        return state.instance_view(hooks) is not None

    def not_on_instance() -> None:
        """A dependency of PUT, POST and DELETE, after local_only: 403 `instance` on a vast.ai instance."""
        if on_instance():
            raise ApiError(403, "instance", REFUSED)

    def fleet_():
        found = hooks.fleet() if hooks.fleet is not None else None
        if found is None:
            raise ApiError(503, "unavailable", "The vast.ai fleet is not available here.")
        return found

    def do(what: str, fn, *secret_values: str):
        """A call of the Fleet or its Drive. Its own refusals (safe texts) are 409; anything else gets a fixed text,
        nothing chained and nothing of the exception logged (it might quote the file of the sign-in)."""
        mod = fleetroutes.rf()
        import rulz_drive  # (rf() put scripts/vast on the path)

        lent, names = False, []
        try:
            return fn()
        except rulz_drive.DriveError as e:
            text = e.message
            lent = e.kind == "lent"
            names = e.names
        except mod.Refused as e:
            text = redact(str(e), 300)
        except Exception as e:  # noqa: BLE001
            print(f"[new ui] google drive: {what}: {type(e).__name__}", flush=True)
            text = ""
        if not text or any(len(v) >= 4 and v in text for v in secret_values):
            text = f"Google Drive: {what} did not work on this PC."
        if lent:
            raise StillLent(text, names)
        raise ApiError(409, "drive", text)

    def kept() -> dict:
        """{"datasets", "caches"}: the names of the datasets that have their zip, or a saved cache, in Google Drive."""
        found = getattr(hooks.datasets, "drive_list", None)
        rows = found() if callable(found) else []
        return {"datasets": [redact(str(r["name"]), 200) for r in rows],
                "caches": [redact(str(r["name"]), 200) for r in rows if r.get("cache")]}

    def refusal(e: StillLent) -> Response:
        return reply({"error": e.code, "message": e.message, "names": e.names}, e.status)

    def view(drive, request: Request) -> dict:
        found = do("reading the settings", drive.status)
        now = found.get("state") if found.get("state") in ("off", "waiting", "ready", "again") else "off"
        client = bool(found.get("client"))
        sign = signing.get("sign")
        return {"connected": now == "ready", "state": now, "client": client,
                "folder_url": str(found.get("folder_url") or ""),
                "local": is_local_viewer(request),
                "line": LINES["kept" if now == "off" and client else now],
                "error": str(sign.error or "") if sign is not None and sign.state == "failed" else "",
                "note": str(getattr(sign, "note", "") or "") if sign is not None and now == "ready" else ""}

    async def client_body(request: Request):
        """json_body, its errors without anything of the body (a 400 with a fixed text; a 413 as it is)."""
        try:
            return await json_body(request)
        except ApiError as e:
            if e.status != 400:
                raise
        # (raised here, after the except: no chain to the parse error, whose text may quote the body)
        raise ApiError(400, "bad_request", BODY)

    async def reset_body(request: Request):
        """json_body, or {} for a DELETE without a body."""
        if not (request.headers.get("content-length") or "0").strip("0") and "transfer-encoding" not in request.headers:
            return {}
        return await json_body(request)

    @api.get(PATH)
    def api_drive(request: Request) -> Response:
        """The connection, as the module's docstring has it."""
        if on_instance():  # (no Fleet there, and its portal may connect from 127.0.0.1: nothing is read)
            return reply({"connected": False, "state": "off", "client": False, "folder_url": "", "local": False,
                          "line": REFUSED, "error": "", "note": ""})
        return reply(view(fleet_().drive, request))

    for method, path in (("PUT", "/client"), ("POST", "/connect"), ("DELETE", "")):
        register_local_only(method, f"/api/v1{PATH}{path}")
    mine = [Depends(local_only), Depends(not_on_instance)]

    @api.put(PATH + "/client", dependencies=mine)
    def api_drive_client(request: Request, body=Depends(client_body)) -> Response:
        """{"client_id", "client_secret"} or {"file"}, with "leave"?: true: Drive.set_client. The answer is GET
        /fleet/drive again. 409 `connected` while connected: disconnect first (which looks at the rules that name
        Drive); 409 `lent` with "names" as for DELETE."""
        leave = False
        if isinstance(body, dict) and "leave" in body:
            body = dict(body)
            leave = body.pop("leave")
            if not isinstance(leave, bool):
                raise ApiError(400, "bad_request", BODY)
        client_id, secret = client_of(body)
        drive = fleet_().drive
        with guard:
            if do("reading the settings", drive.status).get("state") == "ready":
                raise ApiError(409, "connected", "Disconnect Google Drive before you change the client.")
            try:
                do("saving the client", lambda: drive.set_client(client_id, secret, leave=leave), client_id, secret)
            except StillLent as e:
                return refusal(e)
            old = signing.pop("sign", None)
            if old is not None:
                do("ending the earlier sign-in", old.close)
            return reply(view(drive, request))

    @api.post(PATH + "/connect", dependencies=mine)
    def api_drive_connect(request: Request) -> Response:
        """Drive.sign_in: {"address": Google's page, to open in a browser on this PC, ...GET /fleet/drive}. Poll GET
        until `state` is no longer "waiting"; a sign-in that failed has its reason in `error`."""
        drive = fleet_().drive
        with guard:
            sign = do("starting the sign-in", drive.sign_in)
            signing["sign"] = sign
            return reply({**view(drive, request), "address": sign.address})

    @api.delete(PATH, dependencies=mine)
    def api_drive_disconnect(request: Request, body=Depends(reset_body)) -> Response:
        """{"reset"?: true, "leave"?: true}: Drive.disconnect. While a rule or a live run's own rule names Drive, or a
        dataset has its zip there: 409 `in_use` with "uses": [{"run" (null: the general rules), "job", "kinds"}] and
        "datasets", "caches": names, nothing changed. With reset the rules are set to This PC first (Fleet.drive_reset);
        the datasets stay listed and cannot be sent from Drive until it is connected again. 409 `lent` with "names": a
        copy that a rental downloads now could not be deleted, and it is still connected (the rules are reset by then);
        leave goes on without that. The answer is GET /fleet/drive and "message". No kept file in Drive is touched."""
        if not isinstance(body, dict) or set(body) - {"reset", "leave"} or \
                not all(isinstance(v, bool) for v in body.values()):
            raise ApiError(400, "bad_request", RESET_BODY)
        fleet = fleet_()
        drive = fleet.drive
        with guard:
            uses = do("reading the download rules", fleet.drive_uses)
            there = kept()
            if (uses or there["datasets"]) and not body.get("reset"):
                said = ["Download rules still save to Google Drive."] if uses else []
                if there["datasets"]:
                    said.append("Datasets have their zip in Google Drive: until you connect again, a rental cannot get "
                                "them from there.")
                return reply({"error": "in_use", "message": " ".join(said), **there,
                              "uses": [{"run": u.get("run"), "job": redact(u.get("job"), 200) if u.get("job") else "",
                                        "kinds": [str(k) for k in u.get("kinds") or []]} for u in uses]}, 409)
            signed = do("reading the settings", drive.status).get("state") != "off"
            if uses:
                do("changing the download rules", fleet.drive_reset)
            try:
                told = do("disconnecting", lambda: drive.disconnect(leave=body.get("leave", False)))
            except StillLent as e:
                return refusal(e)
            signing.pop("sign", None)
            message = "Google Drive is disconnected. Files already in Drive stay there."
            if signed and not told:
                message += " Google could not be told: you can remove the app's access in your Google Account."
            return reply({**view(drive, request), "message": message})
