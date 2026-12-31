"""The keys on the new UI's Settings page (phase 7, docs/new-ui-contract.md "Phase 7"): the Hugging Face token, the
Civitai token and the vast.ai API key (and "salad", SaladCloud's, only where there is a store for it), each through its store (keystores.py; Hooks.key_stores, never built here).
api.mount calls register() before its catch-all.

- GET /settings/keys: {"keys": {"hf" | "civitai" | "vast": {"set", "from", "line", "local", "available"}}}, from any
  device (where a key comes from, never its value).
- PUT /settings/keys/{name} {"token"} and DELETE /settings/keys/{name}: only from a browser on this PC (the
  notification routes' rule: 403 `local_only` elsewhere), and never on a vast.ai instance (403 `instance`: its
  portal's proxy may connect from 127.0.0.1 without proxy headers; `local` is false there). A key that comes from the
  environment cannot be removed (409 `env`, with the reason).

A typed value travels only in the PUT body: it is trimmed, refused when empty, longer than MAX_VALUE, or holding a
line break or any character outside printable ASCII, and then handed to the store. No answer, error text, log line
or exception that leaves here holds it: a body is never echoed (its errors are fixed texts), a store's text that
quotes the value is replaced, and an exception of a store is answered with a fixed text and nothing chained to it.
Every route is a plain def (the worker pool, never the event loop)."""
from __future__ import annotations

import re

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from .answers import JSONResponse
from . import state
from .keystores import NAMES, TITLES, KeyRefused
from .security import ApiError, is_local_viewer, local_only, register_local_only

PATH = "/settings/keys"
BODY = 'The body is {"token": <the key>}.'
MAX_VALUE = 512
PRINTABLE = re.compile(r"^[\x21-\x7e]+$")  # printable ASCII without spaces: every one of these keys is
SECRET_MIN = 4  # a store's text holding the value (this long or longer) is never sent
# on a vast.ai instance the page comes through vast.ai's portal, whose proxy may connect from 127.0.0.1 without any
# proxy header: no key is changed there, whatever the connection looks like
INSTANCE_REFUSAL = ("Keys are not changed on a vast.ai instance's page (it is reached through vast.ai's portal): "
                    "change them in the RulZ AI Trainer on your own PC.")


def check_value(value) -> str:
    """The trimmed value; ApiError 400 (a fixed text, never the value) for one that cannot be a key."""
    if not isinstance(value, str):
        raise ApiError(400, "bad_request", BODY)
    value = value.strip()
    if not value:
        raise ApiError(400, "invalid", "The key is empty.")
    if len(value) > MAX_VALUE:
        raise ApiError(400, "invalid", f"That is longer than any of these keys ({MAX_VALUE} characters at most).")
    if "\n" in value or "\r" in value:
        raise ApiError(400, "invalid", "The key must be one line.")
    if not PRINTABLE.match(value):
        raise ApiError(400, "invalid", "The key may hold only letters, digits and punctuation (no spaces).")
    return value


def register(api, ui, *, json_body, no_store: dict) -> None:
    hooks = ui.hooks
    names = NAMES + (("salad",) if "salad" in (getattr(hooks, "key_stores", None) or {}) else ())

    def unknown_key() -> ApiError:
        return ApiError(404, "not_found", f"No such key (one of {', '.join(names)}).")

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def on_instance() -> bool:
        return state.instance_view(hooks) is not None

    def not_on_instance() -> None:
        """A dependency of PUT and DELETE, after local_only: 403 `instance` on a vast.ai instance."""
        if on_instance():
            raise ApiError(403, "instance", INSTANCE_REFUSAL)

    def store_of(name: str):
        if name not in names:
            raise unknown_key()
        stores = getattr(hooks, "key_stores", None) or {}
        store = stores.get(name)
        if store is None:
            raise ApiError(503, "unavailable", f"The {TITLES[name]} is not available here.")
        return store

    def status_of(name: str) -> dict:
        """The store's status, shaped; a store that is missing or fails reads as unknown (never its error text)."""
        stores = getattr(hooks, "key_stores", None) or {}
        store = stores.get(name)
        if store is None:
            return {"set": None, "from": None, "line": f"The {TITLES[name]} is not available here.",
                    "available": False}
        try:
            st = store.status() or {}
        except Exception as e:  # noqa: BLE001 - its text is not sent (nor logged: it might quote a file's content)
            print(f"[new ui] key status {name}: {type(e).__name__}", flush=True)
            return {"set": None, "from": None, "line": f"The {TITLES[name]} could not be read.", "available": True}
        source = st.get("from") if st.get("from") in ("env", "saved") else None
        return {"set": bool(st.get("set")), "from": source, "line": str(st.get("line") or ""), "available": True}

    async def key_body(request: Request):
        """json_body, its errors without anything of the body (a 400 with a fixed text; a 413 as it is)."""
        try:
            return await json_body(request)
        except ApiError as e:
            if e.status != 400:
                raise
        # (raised here, after the except: no chain to the parse error, whose text may quote the body)
        raise ApiError(400, "bad_request", BODY)

    def done(name: str, message: str, value: str | None = None) -> Response:
        message = str(message or "")
        if value is not None and len(value) >= SECRET_MIN and value in message:
            message = f"{TITLES[name]} saved on this PC."  # (the store's text quoted the value: never sent)
        return reply({"message": message, "key": name, **status_of(name)})

    @api.get(PATH)
    def api_keys(request: Request) -> Response:
        local = is_local_viewer(request) and not on_instance()
        return reply({"keys": {n: {**status_of(n), "local": local} for n in names}})

    for name in names:
        register_local_only("PUT", f"/api/v1{PATH}/{name}")
        register_local_only("DELETE", f"/api/v1{PATH}/{name}")

    @api.put(PATH + "/{name}", dependencies=[Depends(local_only), Depends(not_on_instance)])
    def api_key_put(name: str, body=Depends(key_body)) -> Response:
        """{"token"}: save the key on this PC. {"message", "key", "set", "from", "line", "available"}."""
        if name not in names:
            raise unknown_key()
        if not isinstance(body, dict) or set(body) != {"token"}:
            raise ApiError(400, "bad_request", BODY)
        value = check_value(body.get("token"))
        store = store_of(name)
        failure = None
        try:
            message = store.save(value)
        except KeyRefused as e:
            text = e.message if value not in (e.message or "") else f"The {TITLES[name]} was refused."
            failure = (e.status, e.code, text)
        except Exception:  # noqa: BLE001 - its text could hold the value: a fixed one, nothing logged
            failure = (409, "save", f"The {TITLES[name]} could not be saved on this PC.")
        if failure is not None:  # (raised after the except: nothing chained to the store's exception)
            raise ApiError(*failure)
        return done(name, message, value)

    @api.delete(PATH + "/{name}", dependencies=[Depends(local_only), Depends(not_on_instance)])
    def api_key_delete(name: str) -> Response:
        """Remove the key saved on this PC (409 `env` when it comes from the environment)."""
        store = store_of(name)
        failure = None
        try:
            message = store.clear()
        except KeyRefused as e:
            failure = (e.status, e.code, e.message)
        except Exception:  # noqa: BLE001
            failure = (409, "save", f"The saved {TITLES[name]} could not be removed.")
        if failure is not None:
            raise ApiError(*failure)
        return done(name, message)
