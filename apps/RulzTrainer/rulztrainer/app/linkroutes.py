"""The stage 3d routes of the new UI (docs/new-ui-contract.md, "The model link and the Civitai token"): Check of the
draft's model link, and the Civitai token's status, save and removal. api.mount calls register() before its catch-all.
The classic logic comes through the hooks (webui.check_link_config, webui.save_civitai_token_action,
webui.clear_civitai_token_action, webui.civitai_token_line, modellink.civitai_token_status: what the classic Train
page's link box and token box call); this module never imports webui. Every route is a plain def (the worker pool,
never the event loop).

check-link reads the config with the draft's id and rev in one hold of the draft's lock, checks the link outside every
lock (the network calls have their own time limits: modellink passes timeout=30 to every request of a check), one
check at a time (409 `busy`, the flag released however the check ends), and writes the pinned link only while the
draft still has the same id, no whole-draft replacement (Load, upload, Reset, Undo, Run again, Bring from the classic
page) happened since it was read (Draft.generation), and its link box still holds the link that was checked
(Draft.set_if_holds: an ordinary change at the current rev); `applied` is true only when the draft serves the pinned
link afterwards. A status read that fails after a token save or removal that worked answers set and from as null.

The token's value never leaves the request that saves it: no answer, error text or log line holds it, a body is never
echoed (its errors name neither keys nor values), and an exception of the save is answered with a fixed text. PUT and
DELETE are local-only (the classic page saves nothing from a page opened on another machine)."""
from __future__ import annotations

import threading

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from .answers import JSONResponse
from . import trainroutes
from .security import ApiError, is_local_viewer, local_only, register_local_only

BUSY = "A link check is already running."
NO_LINK = "There is no link to check."
TOKEN_PATH = "/train/civitai-token"
TOKEN_BODY = 'The body is {"token": <your Civitai API key>}.'
SAVE_FAILED = "The token could not be saved on this PC."  # (webui.save_civitai_token_action's own text)
SAVED = "Civitai token saved on this PC."  # (its text on success)
CLEAR_FAILED ="The saved Civitai token could not be removed."
NOT_A_KEY = "That does not look like a Civitai API key."
SECRET_MIN = 8  # a value this long or longer is never quoted back, even inside a text the hook gave


def register(api, ui, *, json_body, no_store: dict) -> None:
    hooks = ui.hooks
    checking = threading.Lock()  # one link check at a time

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def need(hook, what: str):
        if hook is None:
            raise ApiError(503, "unavailable", f"{what} is not available here.")
        return hook

    # ---- the model link's Check
    @api.post("/draft/check-link")
    def api_draft_check_link(body=Depends(json_body)) -> Response:
        """{"id", "rev"}: the classic Check of the draft's transformer_link. {"ok", "text", "link", "applied",
        "draft"}; a refusal is ok false with its text (a 200: the check ran)."""
        i, rev = trainroutes.ident(body, set())
        check = need(hooks.check_link, "Checking a link")
        if not checking.acquire(blocking=False):
            raise ApiError(409, "busy", BUSY)
        try:
            draft = ui.draft()
            try:
                status, out = draft.config_value_checked(i, rev, "transformer_link")
            except Exception as e:  # noqa: BLE001 - what the classic Check refuses first: the form cannot be read
                text = str(e) if isinstance(e, (TypeError, ValueError)) else f"{type(e).__name__}: {e}"
                raise ApiError(400, "invalid", f"A setting is invalid: {text}") from e
            if status != 200:
                return reply(out, status)
            cfg, served, generation = out
            asked = str(getattr(cfg, "transformer_link", "") or "").strip()
            if not asked:
                raise ApiError(400, "bad_request", NO_LINK)
            try:
                ok, text, pinned = check(cfg)
            except Exception as e:  # noqa: BLE001 - (the classic function never raises; a hook that does is a refusal)
                ok, text, pinned = False, f"The link could not be checked ({type(e).__name__}).", ""
            pinned = str(pinned or "") if ok else ""
            applied = False
            if ok and pinned and pinned != asked:
                applied, now = draft.set_if_holds(i, generation, "transformer_link", served, pinned)
            else:
                now = draft.get()
            return reply({"ok": bool(ok), "text": str(text or ""), "link": pinned, "applied": applied, "draft": now})
        finally:
            checking.release()

    # ---- the Civitai token
    def status() -> dict:
        found = need(hooks.civitai_token_status, "The Civitai token")()
        line = hooks.civitai_token_line() if hooks.civitai_token_line is not None else ""
        return {"set": bool(found.get("set")), "from": found.get("from"), "line": line}

    def read_back() -> dict:
        """status() after a save or a removal that worked: a read that fails then cannot turn the done change into a
        500 (nor say anything of why): set and from unknown (null), no line."""
        try:
            return status()
        except Exception:  # noqa: BLE001
            return {"set": None, "from": None, "line": ""}

    async def token_body(request: Request):
        """json_body, its errors without anything of the body (a 400 with a fixed text; a 413 as it is)."""
        try:
            return await json_body(request)
        except ApiError as e:
            if e.status == 400:
                raise ApiError(400, "bad_request", TOKEN_BODY) from None
            raise

    @api.get(TOKEN_PATH)
    def api_token_get(request: Request) -> Response:
        """{"set", "from", "line", "local"}: whether a Civitai token is there and where it comes from (never its
        value); `line` the classic status line; `local` whether this browser may change it."""
        return reply({**status(), "local": is_local_viewer(request)})

    register_local_only("PUT", "/api/v1" + TOKEN_PATH)

    @api.put(TOKEN_PATH, dependencies=[Depends(local_only)])
    def api_token_put(body=Depends(token_body)) -> Response:
        """{"token"}: the classic save on this PC. 400 `civitai_token` for one that does not look like a key, 409
        `save` when it could not be saved; never the value in any answer."""
        if not isinstance(body, dict) or set(body) != {"token"} or not isinstance(body.get("token"), str):
            raise ApiError(400, "bad_request", TOKEN_BODY)
        value = body["token"]
        save = need(hooks.civitai_token_save, "Saving the Civitai token")
        try:
            ok, message = save(value, False)
        except Exception:  # noqa: BLE001 - its text could hold the value: a fixed one instead, and nothing logged
            raise ApiError(409, "save", SAVE_FAILED) from None
        message = str(message or "")
        secret = value.strip()
        if message != SAVE_FAILED and len(secret) >= SECRET_MIN and secret in message:
            message = SAVED if ok else NOT_A_KEY  # (the hook's text quoted the value back: never sent)
        if not ok:
            if message == SAVE_FAILED:
                raise ApiError(409, "save", SAVE_FAILED)
            raise ApiError(400, "civitai_token", message)
        return reply({"message": message, **read_back()})

    register_local_only("DELETE", "/api/v1" + TOKEN_PATH)

    @api.delete(TOKEN_PATH, dependencies=[Depends(local_only)])
    def api_token_delete() -> Response:
        """Forget the saved token (the environment's is not touched): {"message", "set", "from", "line"}."""
        clear = need(hooks.civitai_token_clear, "Removing the Civitai token")
        try:
            ok, message = clear(False)
        except Exception:  # noqa: BLE001 - (an OSError other than "not there": the file stays)
            raise ApiError(409, "save", CLEAR_FAILED) from None
        if not ok:
            raise ApiError(409, "save", CLEAR_FAILED)
        return reply({"message": str(message or ""), **read_back()})
