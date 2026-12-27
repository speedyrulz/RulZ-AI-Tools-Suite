"""The Datasets routes of the new UI, slice 1 (docs/new-ui-contract.md, "Phase 5: Datasets"): the list, create, add,
unlist, delete, copy from a folder, the pictures, thumbnails and full-size pictures, caption saves, the bulk caption
change and its undo, uploads in pieces, the Hugging Face zips and the jobs. api.mount calls register() before its
catch-all, with the helpers it owns; the work is datasets.Datasets over Hooks.datasets (webui.ds_api).

Every route is a plain def (the worker pool), except the upload's body reader. Every route that takes a dataset id
resolves it again on each request (datasets.Datasets.resolve); every file name inside a dataset is checked
(datasets.check_name). The literal routes (hf, drive-zip, jobs, add) are registered before the {dataset_id} ones."""
from __future__ import annotations

import threading

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from .. import ignoremask
from .answers import JSONResponse
from . import configfiles
from .datasets import NO_DRIVE, PAGE_MAX, Datasets
from .dsjobs import Jobs
from . import state
from .security import ApiError, is_local_viewer, local_only, register_local_only

IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
               ".bmp": "image/bmp", ".avif": "image/avif"}
FILE_HEADERS = {"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"}


def register(api, ui, *, json_body, send_file, no_store: dict) -> None:
    hooks = ui.hooks
    store = {"svc": None}
    made = threading.Lock()  # (one service, its locks and jobs, whichever requests come first)

    def svc() -> Datasets:
        if hooks.datasets is None:
            raise ApiError(503, "unavailable", "The datasets are not available here.")
        with made:
            if store["svc"] is None:
                scrub = getattr(hooks.datasets, "hf_scrub", None)
                store["svc"] = Datasets(ui, hooks.datasets, Jobs(scrub=scrub))
            return store["svc"]

    ui.datasets = svc  # (tests reach the service, its jobs and locks, through the mounted NewUI)
    ui.dataset_scans = lambda: scans()

    def reply(data, status: int = 200) -> Response:
        if isinstance(data, dict) and "_status" in data:
            status = data.pop("_status")
        return JSONResponse(data, status_code=status, headers=no_store)

    def hf_reply(data: dict, request: Request) -> Response:
        if not is_local_viewer(request):
            data["remote_note"] = svc().api.hf_remote_note
        return reply(data)

    def page_int(value: str, name: str, low: int, high: int | None, default: int) -> int:
        if value is None or value == "":
            return default
        try:
            n = int(value)
        except (TypeError, ValueError):
            raise ApiError(400, "bad_request", f"{name} is a whole number.") from None
        if n < low or (high is not None and n > high):
            raise ApiError(400, "bad_request", f"{name} is from {low}" + (f" to {high}." if high else " up."))
        return n

    def with_list(out: dict) -> dict:
        s = svc()
        out["datasets"] = s.listing()
        return out

    # ---- the list, create, add (literal routes first)
    @api.get("/datasets")
    def ds_list() -> Response:
        s = svc()
        return reply({"datasets": s.listing(), "root": str(s.api.root()).replace("\\", "/"), "drive": s.drive_view()})

    @api.post("/datasets")
    def ds_create(body=Depends(json_body)) -> Response:
        if not isinstance(body, dict) or set(body) != {"name"}:
            raise ApiError(400, "bad_request", 'The body is {"name": <the new dataset\'s name>}.')
        ident = svc().create(body["name"])
        return reply(with_list({"id": ident}))

    @api.post("/datasets/add")
    def ds_add(body=Depends(json_body)) -> Response:
        """{"path"}: the same work as POST /train/datasets (the classic "add a folder" once a folder is picked)."""
        s = svc()
        if not isinstance(body, dict) or set(body) != {"path"} or not isinstance(body.get("path"), str) \
                or not body["path"].strip():
            raise ApiError(400, "bad_request", 'The body is {"path": <a folder>}.')
        path = body["path"].strip()
        ok, code, text = configfiles.path_gate("dataset", path)
        if not ok:
            raise ApiError(400, code or "path", text)
        try:
            ok, why, rel = s.api.add(path)
        except (OSError, ValueError) as e:
            raise ApiError(400, "dataset", f"{path} is not a folder that can be added: {e}") from None
        finally:
            s.invalidate()
        if not ok:
            raise ApiError(400, "dataset", why)
        from .datasets import dataset_id

        return reply(with_list({"id": dataset_id(rel, s.base)}))

    # ---- Hugging Face zips
    @api.get("/datasets/hf")
    def ds_hf_list(request: Request) -> Response:
        return hf_reply({"sources": svc().hf_sources()}, request)

    @api.post("/datasets/hf")
    def ds_hf_add(request: Request, body=Depends(json_body)) -> Response:
        out = svc().hf_add(body)
        return hf_reply(with_list(out), request)

    @api.post("/datasets/hf/{name}/download")
    def ds_hf_download(name: str, request: Request, body=Depends(json_body)) -> Response:
        return hf_reply(svc().hf_download(name, body), request)

    @api.put("/datasets/hf/{name}/password")
    def ds_hf_password(name: str, request: Request, body=Depends(json_body)) -> Response:
        return hf_reply(svc().hf_password(name, body), request)

    @api.put("/datasets/hf/{name}/save_cache")
    def ds_hf_save_cache(name: str, request: Request, body=Depends(json_body)) -> Response:
        """{"on": true | false} -> {"name", "save_cache", "cache"} (section 13 of docs/vast-send-contract.md)."""
        return hf_reply(svc().hf_save_cache(name, body), request)

    @api.post("/datasets/hf/{name}/forget")
    def ds_hf_forget(name: str, request: Request, body=Depends(json_body)) -> Response:
        out = svc().hf_forget(name, body)
        if body.get("apply"):
            with_list(out)
        return hf_reply(out, request)

    # ---- zips in Google Drive (docs/drive-to-rentals-contract.md, section 14); never on a vast.ai instance
    def not_on_instance() -> None:
        if state.instance_view(hooks) is not None:
            raise ApiError(403, "instance", NO_DRIVE)

    drive_routes = [Depends(not_on_instance)]
    register_local_only("POST", "/api/v1/datasets/drive-zip")

    @api.post("/datasets/drive-zip", dependencies=[Depends(local_only), *drive_routes])
    def ds_drive_zip(request: Request, body=Depends(json_body)) -> Response:
        """{"path", "name", "password"?}: a .zip of this PC as a new dataset in Google Drive: {"id", "job"}."""
        return reply(svc().drive_add(body))

    @api.post("/datasets/{dataset_id}/drive", dependencies=drive_routes)
    def ds_drive_save(dataset_id: str, request: Request, body=Depends(json_body)) -> Response:
        """{"password"?}: save the dataset's folder to Google Drive, or save it again: {"job"}."""
        return hf_reply(svc().drive_save(dataset_id, body), request)

    @api.put("/datasets/{dataset_id}/drive/save_cache", dependencies=drive_routes)
    def ds_drive_save_cache(dataset_id: str, body=Depends(json_body)) -> Response:
        return reply(with_list(svc().drive_save_cache(dataset_id, body)))

    @api.put("/datasets/{dataset_id}/drive/password", dependencies=drive_routes)
    def ds_drive_password(dataset_id: str, request: Request, body=Depends(json_body)) -> Response:
        return hf_reply(with_list(svc().drive_password(dataset_id, body)), request)

    @api.post("/datasets/{dataset_id}/drive/remove", dependencies=drive_routes)
    def ds_drive_remove(dataset_id: str, body=Depends(json_body)) -> Response:
        out = svc().drive_remove(dataset_id, body)
        return reply(with_list(out) if body.get("apply") else out)

    # ---- jobs
    @api.get("/datasets/jobs/{job_id}")
    def ds_job(job_id: str) -> Response:
        job = svc().jobs.get(job_id)
        if job is None:
            raise ApiError(404, "job", "No such job (finished jobs are kept 10 minutes).")
        return reply({"job": job})

    @api.post("/datasets/jobs/{job_id}/cancel")
    def ds_job_cancel(job_id: str) -> Response:
        job = svc().jobs.cancel(job_id)
        if job is None:
            raise ApiError(404, "job", "No such job (finished jobs are kept 10 minutes).")
        return reply({"job": job})

    # ---- one dataset
    @api.post("/datasets/{dataset_id}/unlist")
    def ds_unlist(dataset_id: str) -> Response:
        rev = svc().unlist(dataset_id)
        return reply(with_list({"draft_rev": rev}))

    @api.post("/datasets/{dataset_id}/delete")
    def ds_delete(dataset_id: str, body=Depends(json_body)) -> Response:
        out = svc().delete(dataset_id, body)
        if out.get("deleted"):
            with_list(out)
        return reply(out)

    @api.post("/datasets/{dataset_id}/copy-from")
    def ds_copy(dataset_id: str, body=Depends(json_body)) -> Response:
        return reply({"job": svc().copy_from(dataset_id, body)})

    @api.get("/datasets/{dataset_id}/pictures")
    def ds_pictures(dataset_id: str, offset: str = "0", limit: str = "24", q: str = "",
                    show: str = "all") -> Response:
        o = page_int(offset, "offset", 0, None, 0)
        n = page_int(limit, "limit", 1, PAGE_MAX, 24)
        show = show or "all"
        if show not in ("all", "no_caption", "flagged", "moved"):
            raise ApiError(400, "bad_request", "show is all, no_caption, flagged or moved.")
        return reply(svc().pictures(dataset_id, o, n, q.strip(), show))

    @api.get("/datasets/{dataset_id}/thumb/{name:path}")
    def ds_thumb(dataset_id: str, name: str, request: Request, moved: str = "") -> Response:
        t = svc().thumb(dataset_id, name, allow_excluded=moved == "1")
        media = IMAGE_TYPES.get(t.suffix.lower(), "application/octet-stream")
        return send_file(t, request, media, FILE_HEADERS)

    @api.get("/datasets/{dataset_id}/image/{name:path}")
    def ds_image(dataset_id: str, name: str, request: Request, moved: str = "") -> Response:
        _, p = svc().picture(dataset_id, name, allow_excluded=moved == "1")
        return send_file(p, request, IMAGE_TYPES.get(p.suffix.lower(), "application/octet-stream"), FILE_HEADERS)

    @api.put("/datasets/{dataset_id}/caption/{name:path}")
    def ds_caption(dataset_id: str, name: str, body=Depends(json_body)) -> Response:
        return reply(svc().save_caption(dataset_id, name, body))

    @api.post("/datasets/{dataset_id}/captions/bulk")
    def ds_bulk(dataset_id: str, body=Depends(json_body)) -> Response:
        return reply(svc().bulk(dataset_id, body))

    @api.get("/datasets/{dataset_id}/captions/undo")
    def ds_undo_state(dataset_id: str) -> Response:
        return reply(svc().undo_state(dataset_id))

    @api.post("/datasets/{dataset_id}/captions/undo")
    def ds_undo(dataset_id: str) -> Response:
        return reply(svc().undo(dataset_id))

    # ---- slice 2: Check dataset, near-identical groups, the look filter (rulztrainer/app/dsscan.py)
    def scans():
        s = svc()
        with made:
            if store.get("scans") is None:
                from .dsscan import Scans

                store["scans"] = Scans(s)
            return store["scans"]

    async def opt_body(request: Request):
        """json_body, except that an empty body is {} (the page posts Run the check and Auto-suggest with none)."""
        import json

        from . import api as api_mod

        cap = api_mod.MAX_BODY
        too_large = ApiError(413, "too_large", f"The body is larger than {cap // 1024} KB.")
        length = request.headers.get("content-length") or ""
        if length.isascii() and length.isdigit() and (len(length) > 12 or int(length) > cap):
            raise too_large
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > cap:
                raise too_large
        if not bytes(data).strip():
            return {}
        try:  # (the same parse as json_body: no NaN, no Infinity, no number too large for a float)
            return json.loads(data.decode("utf-8"), parse_constant=api_mod._no_constant,
                              parse_float=api_mod._finite_float)
        except (ValueError, RecursionError) as e:
            raise ApiError(400, "bad_request", f"The body is not JSON: {e}") from e

    @api.get("/datasets/{dataset_id}/check")
    def ds_check(dataset_id: str) -> Response:
        return reply(scans().check_get(dataset_id))

    @api.post("/datasets/{dataset_id}/check")
    def ds_check_start(dataset_id: str, body=Depends(opt_body)) -> Response:
        if body != {}:
            raise ApiError(400, "bad_request", "The body is empty.")
        return reply({"job": scans().check_start(dataset_id)})

    @api.post("/datasets/{dataset_id}/near-dups/move")
    def ds_near_dups(dataset_id: str, body=Depends(json_body)) -> Response:
        out = scans().near_dups_move(dataset_id, body)
        if "moved" in out:
            with_list(out)
        return reply(out)

    @api.get("/datasets/{dataset_id}/look")
    def ds_look(dataset_id: str, mode: str = "") -> Response:
        return reply(scans().look_get(dataset_id, mode or None))

    @api.post("/datasets/{dataset_id}/look/scan")
    def ds_look_scan(dataset_id: str, body=Depends(json_body)) -> Response:
        return reply({"job": scans().look_scan(dataset_id, body)})

    @api.put("/datasets/{dataset_id}/look/marks")
    def ds_look_marks(dataset_id: str, body=Depends(json_body)) -> Response:
        return reply(scans().look_marks(dataset_id, body))

    @api.post("/datasets/{dataset_id}/look/suggest")
    def ds_look_suggest(dataset_id: str, body=Depends(opt_body)) -> Response:
        return reply(scans().look_suggest(dataset_id, body))

    @api.post("/datasets/{dataset_id}/look/move-out")
    def ds_look_out(dataset_id: str, body=Depends(json_body)) -> Response:
        out = scans().look_move_out(dataset_id, body)
        if "moved" in out:
            with_list(out)
        return reply(out)

    @api.post("/datasets/{dataset_id}/look/move-back")
    def ds_look_back(dataset_id: str, body=Depends(opt_body)) -> Response:
        return reply(with_list(scans().look_move_back(dataset_id, body)))

    # ---- set aside: single pictures out of the dataset and back
    @api.post("/datasets/{dataset_id}/pictures/move-out")
    def ds_set_aside(dataset_id: str, body=Depends(json_body)) -> Response:
        out = scans().pictures_move_out(dataset_id, body)
        if "moved" in out:
            with_list(out)
        return reply(out)

    @api.post("/datasets/{dataset_id}/pictures/move-back")
    def ds_restore(dataset_id: str, body=Depends(json_body)) -> Response:
        return reply(with_list(scans().pictures_move_back(dataset_id, body)))

    async def piece_body(request: Request) -> bytes:
        """The upload's raw body, read up to the classic piece cap (16 MiB; more: 413)."""
        if hooks.datasets is None:
            raise ApiError(503, "unavailable", "The datasets are not available here.")
        return await raw_body(request, int(hooks.datasets.piece_max), "The piece is larger than 16 MiB.",
                              "The piece did not arrive whole.")

    async def raw_body(request: Request, cap: int, too_much: str, partial: str) -> bytes:
        """A raw body of at most `cap` bytes (more: 413 with `too_much`, cut short: 408 with `partial`)."""
        too_large = ApiError(413, "too_large", too_much)
        declared = request.headers.get("content-length") or ""
        if declared.isascii() and declared.isdigit() and (len(declared) > 12 or int(declared) > cap):
            raise too_large
        data = bytearray()
        try:
            async for chunk in request.stream():
                data += chunk
                if len(data) > cap:
                    raise too_large
        except ApiError:
            raise
        except Exception:  # noqa: BLE001 - the page went away mid-piece: it sends the piece again
            raise ApiError(408, "partial", partial) from None
        return bytes(data)

    # ---- ignored areas: the parts of a photo painted over, which add nothing to the training loss
    async def mask_body(request: Request) -> bytes:
        return await raw_body(request, ignoremask.MAX_BYTES, "The mask is larger than 8 MB.",
                              "The mask did not arrive whole.")

    @api.get("/datasets/{dataset_id}/mask/{name:path}")
    def ds_mask(dataset_id: str, name: str) -> Response:
        return reply(svc().mask(dataset_id, name))

    @api.put("/datasets/{dataset_id}/mask/{name:path}")
    def ds_mask_save(dataset_id: str, name: str, stamp: str = "", photo: str = "",
                     data: bytes = Depends(mask_body)) -> Response:
        return reply(svc().save_mask(dataset_id, name, stamp, photo, data))

    @api.delete("/datasets/{dataset_id}/mask/{name:path}")
    def ds_mask_clear(dataset_id: str, name: str, stamp: str = "", photo: str = "") -> Response:
        return reply(svc().save_mask(dataset_id, name, stamp, photo, None))

    @api.put("/datasets/{dataset_id}/upload")
    def ds_upload(dataset_id: str, name: str, offset: int = 0, total: int = 0, uid: str = "",
                  data: bytes = Depends(piece_body)) -> Response:
        if offset < 0 or total < 0:
            raise ApiError(400, "upload", "offset and total are 0 or more.")
        return reply(svc().upload(dataset_id, name, offset, total, data, uid or None))
