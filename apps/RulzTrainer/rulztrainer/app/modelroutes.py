"""The model cleanup routes of the new UI (rulztrainer/modelstore.py): the list of downloaded models on a vast.ai
rental, the dialog's checklist for a new pick, the deletion and the "ask when I change models" switch. api.mount calls
register() before its catch-all. Rental only: on a home PC every answer says on_rental false with no entries, and the
deletion refuses (modelstore refuses too). Ids only, never paths. Every route is a plain def (the worker pool, never
the event loop): modelstore imports archs lazily and walks tens of GB.

The models folder comes from Hooks.models_dir (webui's ROOT/"models"; None: modelstore's own default), the settings
file from Hooks.settings_file, the rental check from Hooks.instance. A body that carries the draft's {"id", "rev"}
adds that draft's config as the new pick whose files must be kept; when it cannot be built the route refuses (the new
model's files must never look free to delete)."""
from __future__ import annotations

from fastapi import Depends
from starlette.responses import Response

from rulztrainer import modelstore

from .answers import JSONResponse
from . import trainroutes
from .security import ApiError


def register(api, ui, *, json_body, no_store: dict) -> None:
    hooks = ui.hooks

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def models_dir():
        try:
            return hooks.models_dir() if hooks.models_dir is not None else None
        except Exception:  # noqa: BLE001
            return None

    def rental() -> bool:
        try:
            return hooks.instance() is not None
        except Exception:  # noqa: BLE001
            return False

    def vast():
        return {"id": 1} if rental() else None  # (modelstore only asks whether there is a rental)

    def settings_path():
        return hooks.settings_file

    def configs_of(body, allowed: set) -> list:
        """The draft's config as the new pick: [] when the body names no draft; ApiError when it cannot be read."""
        if "id" not in body and "rev" not in body:
            return []
        i, rev = trainroutes.ident(body, allowed)
        try:
            status, out = ui.draft().config_checked(i, rev)
        except Exception as e:  # noqa: BLE001
            text = str(e) if isinstance(e, (TypeError, ValueError)) else f"{type(e).__name__}: {e}"
            raise ApiError(400, "invalid", f"A setting is invalid: {text}") from e
        if status != 200:
            raise ApiError(409, "stale", "The settings changed; try again.")
        return [out]

    def server_config():
        """(the server's current draft as a TrainConfig, unreadable): whatever revision it is at, so a client that
        sends no draft, an old one, or none at all cannot delete the model the Train page is set to. (None, False)
        when there is no draft at all; (None, True) when it exists but its config cannot be built."""
        try:
            d = ui.draft()
        except Exception:  # noqa: BLE001 - no draft at all
            return None, False
        for _ in range(3):  # (a change between reading the rev and the config: read again)
            try:
                status, out = d.config_checked(d.id, d.rev)
            except Exception:  # noqa: BLE001
                return None, True
            if status == 200:
                return out, False
        return None, True

    def plain(configs: list) -> dict:
        ask = modelstore.load_settings(settings_path())["ask_on_model_change"]
        if not rental():
            return {"on_rental": False, "busy": [], "unresolved": [], "entries": [], "ticked_bytes": 0,
                    "ask_on_model_change": ask, "draft_unreadable": False}
        mine, unreadable = server_config()
        out = modelstore.checklist(configs or ([mine] if mine is not None else []), models_dir(), vast=vast)
        out["ask_on_model_change"] = ask
        out["draft_unreadable"] = unreadable
        if unreadable:  # (nothing can be ticked without knowing what the Train page needs)
            out["ticked_bytes"] = 0
            for e in out["entries"]:
                e["selectable"] = False
                e["ticked"] = False
                e["status"] = e["status"] or "your Train settings could not be read"
        return out

    @api.get("/models/downloaded")
    def api_models_downloaded() -> Response:
        """The list: modelstore.checklist with no new pick (queued runs are read by modelstore), plus
        ask_on_model_change."""
        return reply(plain([]))

    @api.post("/models/checklist")
    def api_models_checklist(body=Depends(json_body)) -> Response:
        """{"id", "rev"}: the checklist for the draft's model (the pick just made). 400 / 409 when the draft's
        config cannot be read: the dialog is then not shown."""
        if not isinstance(body, dict):
            raise ApiError(400, "bad_request", "The body must be a JSON object.")
        return reply(plain(configs_of(body, set())))

    @api.post("/models/delete")
    def api_models_delete(body=Depends(json_body)) -> Response:
        """{"ids": [...], "id", "rev"} (the draft the pick is on: its model is kept) or {"ids": [...], "manual": true} (the Settings
        list; it may also name the draft, whose model is then kept): delete the entries with these ids (rental only; modelstore checks everything
        again under its lock). {"freed_bytes", "deleted", "refused": [[id, reason]], "failed": [[id, error]],
        "error", "unresolved"}."""
        if not isinstance(body, dict):
            raise ApiError(400, "bad_request", "The body must be a JSON object.")
        ids = body.get("ids")
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i for i in ids) or len(ids) > 500:
            raise ApiError(400, "bad_request", "ids is a list of model ids (text).")
        if not rental():
            raise ApiError(409, "refused", "Models are only deleted on a vast.ai rental, never on this PC.")
        manual = body.get("manual")
        if manual is not None and manual is not True:
            raise ApiError(400, "bad_request", "manual is true, or left out.")
        has_draft = "id" in body or "rev" in body
        if not manual and not has_draft:
            raise ApiError(400, "bad_request", 'Name the draft ({"id", "rev"}) the new pick is on, or send "manual": true.')
        configs = configs_of({k: v for k, v in body.items() if k not in ("ids", "manual")}, set())
        mine, unreadable = server_config()
        if unreadable:
            raise ApiError(409, "refused", "Your Train settings could not be read, so nothing was deleted.")
        if mine is not None and not configs:  # (a client draft that matched is this same draft)
            configs = [mine]
        result = modelstore.delete(ids, models_dir(), None, configs, vast=vast)
        return reply(result.to_dict())

    @api.get("/models/settings")
    def api_models_settings() -> Response:
        return reply(modelstore.load_settings(settings_path()))

    @api.put("/models/settings")
    def api_models_settings_put(body=Depends(json_body)) -> Response:
        """{"ask_on_model_change": bool}."""
        if not isinstance(body, dict) or set(body) != {"ask_on_model_change"} \
                or not isinstance(body["ask_on_model_change"], bool):
            raise ApiError(400, "bad_request", 'The body is {"ask_on_model_change": true or false}.')
        try:
            modelstore.save_settings(body, settings_path())
        except OSError as e:
            raise ApiError(409, "save", f"The setting could not be saved: {e}") from e
        return reply(modelstore.load_settings(settings_path()))
