"""Send to in the new UI (docs/send-to-contract.md, docs/new-ui-contract.md "Send to"): the folders that other RulZ apps
handed over through the launcher. api.mount calls register() before its catch-all. The service (rulztrainer.sendto.SendTo,
Hooks.sendto) keeps the inbox and does the poll; this module only answers for it, and never imports it (nothing of Send to
is imported on a vast.ai instance or on a PC without it: Hooks.sendto is None there).

- GET /api/v1/sendto: {"local", "receiving", "inbox": [{id, sender, from, path, problem}], "version"}. Always 200. A page
  that is not on this PC (a Tailscale device, a proxy) gets an empty inbox: it sees no path and cannot act. A server
  without Send to answers receiving false.
- POST /api/v1/sendto/inbox/{id}/use: accept a folder as a dataset. Local only. The entry is taken out of the inbox first
  (so two tabs clicking at once add it once), the folder goes through the same add as POST /train/datasets, and a refusal
  or a failure puts the entry back: {"added": the folder as the list keeps it, "message"}; 400 `dataset` with the app's own
  refusal; 409 `gone` when another window answered first.
- POST /api/v1/sendto/inbox/{id}/dismiss: drop an entry. Local only. 200 also when it was gone ("already": true).

Nothing here changes the draft: the page ticks the dataset itself, after the add, as the Train page's own tick does.
Every route is a plain def (the worker pool, never the event loop)."""
from __future__ import annotations

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from .answers import JSONResponse
from . import configfiles
from .security import ApiError, is_local_viewer, local_only, register_local_only


def register(api, ui, *, no_store: dict) -> None:
    hooks = ui.hooks

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def service():
        return getattr(hooks, "sendto", None)

    @api.get("/sendto")
    def api_sendto(request: Request) -> Response:
        svc = service()
        local = is_local_viewer(request)
        if svc is None:
            return reply({"local": local, "receiving": False, "inbox": [], "version": 0})
        return reply({"local": local, "receiving": True, "inbox": svc.entries(local), "version": svc.version})

    register_local_only("POST", "/api/v1/sendto/inbox/{entry_id}/use")

    @api.post("/sendto/inbox/{entry_id}/use", dependencies=[Depends(local_only)])
    def api_sendto_use(entry_id: str) -> Response:
        svc = service()
        add_folder = hooks.add_dataset_folder
        if svc is None or add_folder is None:
            raise ApiError(503, "unavailable", "Send to is not available here.")

        def add(path: str):
            ok, _code, text = configfiles.path_gate("dataset", path)  # (the same gate as POST /train/datasets)
            if not ok:
                return False, text, ""
            return add_folder(path)

        used = svc.use_folder(entry_id, add)
        if used.status == "gone":
            raise ApiError(409, "gone", used.text)
        if used.status == "refused":
            raise ApiError(400, "dataset", used.text)
        return reply({"ok": True, "added": used.text, "message": svc.added_text(used.text)})

    register_local_only("POST", "/api/v1/sendto/inbox/{entry_id}/dismiss")

    @api.post("/sendto/inbox/{entry_id}/dismiss", dependencies=[Depends(local_only)])
    def api_sendto_dismiss(entry_id: str) -> Response:
        svc = service()
        if svc is None:
            raise ApiError(503, "unavailable", "Send to is not available here.")
        return reply({"ok": True, "already": not svc.dismiss(entry_id)})
