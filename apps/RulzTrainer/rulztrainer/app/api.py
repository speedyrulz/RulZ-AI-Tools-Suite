"""The new UI's routes on NiceGUI's FastAPI app (docs/new-ui-contract.md).

mount(app, hooks) is called once from webui.py's __main__ block, never at import: importing webui registers nothing.
It adds
- GET / (since 5.0.0: a redirect to /app/, see mount's `classic`);
- GET /app (a redirect to /app/), /app/ and any other path under /app/ (web/dist/index.html with a fresh token, or a
  file of web/dist when the path names one), /app/assets/* (files of web/dist/assets only);
- GET /api/v1/state, /api/v1/schema, /api/v1/runs/{id}, /api/v1/runs/{id}/files/{path}, and a JSON 404 for any
  other /api/v1 path;
- GET and PATCH /api/v1/draft: the server-owned settings draft (draft.py; made on the first request, from
  hooks.form_factory, kept in hooks.draft_file); a PATCH body is read up to 256 KB;
- the /api/v1/live WebSocket (live.py).
A `fleet:` run id (a run on a vast.ai instance) is refused by every route that takes a run id in its path except the
ones in REMOTE_ROUTES (remote_gate); those answer from the relay (remoterun.py). On a vast.ai instance (VAST_INSTANCE)
there is no Fleet: no relay, the fleet routes are not added, and the fleet topics answer {"available": false}.
Every route here checks the Host header (security.HostPolicy), and every non-GET request under /api/v1 needs the page's
token (X-RulZ-Token). With `classic`, every other route of the app (the classic page's) gets the Host check too
(security.ClassicGuard), but no token. Handlers that read job state or files, or the draft, are plain def: FastAPI runs
them in its worker pool, off the event loop the classic page shares.
"""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import (FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse, Response)
from starlette.websockets import WebSocket

from .answers import JSONResponse
from . import (blind, cardroutes, colabroutes, compareroutes, drivelibroutes, driveroutes, fleetroutes, helproutes,
               keyroutes, linkroutes, live, modelroutes, remoterun, runactions, runroutes, runview, schema, scoreroutes,
               saladroutes, saladruns, security, sendroutes, state, testroutes, trainroutes, vastroutes)
from .draft import MAX_BODY, Draft
from .runlist import RunLister
from .runs import SALAD_KEY, Resolver, contained, split_id
from .security import ApiError, HostPolicy, TokenStore, is_local_viewer
from .state import Hooks
from . import datasetroutes  # phase 5: Datasets
from . import helperroutes, intruderroutes  # parity release: Train helpers, Intruder reduction
from . import browseroutes  # parity release: Browse for paths (slice J)
from . import extrasroutes  # parity release: readouts and shortcuts beside Train settings (slice K)
from . import raceextrasroutes  # parity release: Suggest prompts, race summary (slice L)
from . import sendtoroutes  # Send to: the folders other RulZ apps hand over (docs/send-to-contract.md)

__all__ = ["Hooks", "NewUI", "mount"]

DIST = Path(__file__).resolve().parents[2] / "web" / "dist"
TOKEN_PLACEHOLDER = "__RULZ_TOKEN__"
NO_STORE = {"Cache-Control": "no-store"}
ALL_METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
NOT_BUILT = "The new UI is not built here (web/dist/index.html is missing). The classic UI is at /classic."
# the front end's files, with explicit types: Windows' registry can map .js to text/plain, which browsers refuse for
# module scripts
ASSET_TYPES = {".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
               ".css": "text/css; charset=utf-8", ".html": "text/html; charset=utf-8", ".json": "application/json",
               ".map": "application/json", ".png": "image/png", ".svg": "image/svg+xml", ".ico": "image/x-icon",
               ".webp": "image/webp", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".woff2": "font/woff2",
               ".woff": "font/woff", ".txt": "text/plain; charset=utf-8"}
# a run's files the page may show as they are; any other is sent as a download: an .html or .svg file in a run folder
# (one written on a vast.ai instance, say) must never run as a page of this origin
RUN_INLINE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
                    ".gif": "image/gif", ".mp4": "video/mp4", ".webm": "video/webm", ".wav": "audio/wav",
                    ".mp3": "audio/mpeg", ".flac": "audio/flac", ".json": "application/json",
                    ".jsonl": "text/plain; charset=utf-8", ".log": "text/plain; charset=utf-8",
                    ".txt": "text/plain; charset=utf-8", ".yaml": "text/plain; charset=utf-8",
                    ".yml": "text/plain; charset=utf-8", ".csv": "text/plain; charset=utf-8"}
RUN_FILE_HEADERS = {**NO_STORE, "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "sandbox"}
# a run's or a test's pictures, clips and sounds: the browser keeps them, and asks each time whether its copy is still
# the file (the ETag), so coming back to a page does not download them all again
RUN_MEDIA_HEADERS = {**RUN_FILE_HEADERS, "Cache-Control": "private, no-cache"}
GRID_SIZES = (640,)  # ?w= of a picture: the copies a grid can ask for, by their long side in px (Hooks.grid_picture)
# phase 6: the routes that take a run id in their path and answer for a run on a vast.ai instance (a `fleet:` id),
# each through the relay explicitly (remoterun.py); every other such route refuses one (remote_gate), whichever
# module adds it, now or later (tests/test_app_remote_runs.py walks the route table)
REMOTE_KINDS = ("fleet",)
REMOTE_ROUTES = {("GET", "/api/v1/runs/{run_id}"), ("GET", "/api/v1/runs/{run_id}/status"),
                 ("GET", "/api/v1/runs/{run_id}/pictures"), ("GET", "/api/v1/runs/{run_id}/log"),
                 ("GET", "/api/v1/runs/{run_id}/saved"), ("GET", "/api/v1/runs/{run_id}/config"),
                 ("GET", "/api/v1/runs/{run_id}/files/{path:path}"), ("POST", "/api/v1/runs/{run_id}/to-draft"),
                 ("POST", "/api/v1/runs/{run_id}/fleet/stop"), ("POST", "/api/v1/runs/{run_id}/fleet/ask"),
                 ("POST", "/api/v1/runs/{run_id}/fleet/download")}


def error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": code, "message": message}, status_code=status, headers=NO_STORE)


async def api_error_handler(request: Request, exc: ApiError) -> Response:
    if exc.plain:
        return PlainTextResponse(exc.message, status_code=exc.status, headers=NO_STORE)
    return error(exc.status, exc.code, exc.message)


def _no_constant(name: str):
    raise ValueError(f"{name} is not a JSON number")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):  # (1e309: a number too large for a float reads as infinity)
        raise ValueError(f"{text} is too large for a number")
    return value


async def json_body(request: Request):
    """The request's JSON body, read up to draft.MAX_BODY (256 KB; more: 413). NaN and Infinity are refused (JSON has
    neither), and so is a number too large for a float (1e309). A dependency, so the route itself stays a plain def
    that runs in the worker pool. A Content-Length that is not a number is left to the read's own cap. Text with half
    of a surrogate pair (an emoji cut in two, which JSON's escapes can give) is refused: UTF-8 cannot hold it, so once
    stored (a run's label) every answer that lists it would fail."""
    body = await read_json(request, MAX_BODY)
    try:
        json.dumps(body, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError as e:
        raise ApiError(400, "bad_request", f"The body holds text that is not valid ({e.reason}).") from e
    except RecursionError as e:  # (read_json's own refusal, one level later)
        raise ApiError(400, "bad_request", f"The body is not JSON: {e}") from e
    return body


async def draft_body(request: Request):
    """json_body for PATCH /draft, whose text the draft checks per key (draft.typed_text: that key is skipped)."""
    return await read_json(request, MAX_BODY)


async def read_json(request: Request, cap: int):
    """json_body with its own cap in bytes (draft/load: an uploaded config's text rides in the body)."""
    length = request.headers.get("content-length") or ""
    too_large = ApiError(413, "too_large", f"The body is larger than {cap // 1024} KB.")
    # (a superscript two is a digit to isdigit; int() refuses more than 4,300 digits, which are too large anyway;
    # leading zeros are allowed in HTTP and do not make a length larger)
    digits = length.lstrip("0") or "0"
    if length.isascii() and length.isdigit() and (len(digits) > 12 or int(digits) > cap):
        raise too_large
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > cap:
            raise too_large
    try:
        return json.loads(data.decode("utf-8"), parse_constant=_no_constant, parse_float=_finite_float)
    except (ValueError, RecursionError) as e:  # (UnicodeDecodeError is a ValueError; RecursionError: nested too deep)
        raise ApiError(400, "bad_request", f"The body is not JSON: {e}") from e


def _etag_matches(if_none_match: str | None, etag: str) -> bool:
    if not if_none_match:
        return False
    if if_none_match.strip() == "*":
        return True
    bare = etag.removeprefix("W/")
    return any(t.strip().removeprefix("W/") == bare for t in if_none_match.split(","))


def send_file(path: Path, request: Request, media_type: str, headers: dict, download: bool = False,
              filename: str | None = None) -> Response:
    """A file, with its ETag; 304 when the browser's copy (If-None-Match) is current. filename: the name the browser
    is given (Content-Disposition, inline or attachment) instead of the file's own (a cache's opaque name)."""
    try:
        st = path.stat()
    except OSError:
        return PlainTextResponse("Not found.", status_code=404, headers=NO_STORE)
    resp = FileResponse(path, media_type=media_type, stat_result=st, headers=dict(headers),
                        filename=filename or (path.name if download else None),
                        content_disposition_type="attachment" if download else "inline")
    etag = resp.headers.get("etag")
    if etag and _etag_matches(request.headers.get("if-none-match"), etag):
        return Response(status_code=304, headers={"ETag": etag, **headers})
    return resp


def media_sender(hooks: Hooks):
    """send_media(path, request, media_type, folder, w): a file of a run or a test for the page. A picture, clip or sound
    is sent with RUN_MEDIA_HEADERS, any other file with RUN_FILE_HEADERS. With `w` one of GRID_SIZES a picture that has
    a small copy (Hooks.grid_picture, kept for `folder`) is sent as that copy; every other `w` means the file itself."""
    def send_media(path: Path, request: Request, media_type: str, folder: Path | None, w: int = 0) -> Response:
        headers = RUN_MEDIA_HEADERS if media_type.startswith(("image/", "video/", "audio/")) else RUN_FILE_HEADERS
        if w in GRID_SIZES and folder is not None and hooks.grid_picture is not None and media_type.startswith("image/"):
            small = hooks.grid_picture(path, folder, w)
            if small is not None:
                return send_file(small, request, "image/jpeg", headers)
        return send_file(path, request, media_type, headers)

    return send_media


class AppRoutes:
    """The part of FastAPI's APIRouter the route modules use, which adds each route to the app itself, once.
    app.include_router works every route out a second time, and newer FastAPI versions do so again after each change of
    the app's routes, which NiceGUI makes while it starts: with some 330 routes that held up the first page."""

    def __init__(self, app, prefix: str, dependencies: list):
        self.app, self.prefix, self.dependencies = app, prefix, dependencies

    def api_route(self, path: str, *, dependencies=(), **options):
        return self.app.api_route(self.prefix + path, dependencies=[*self.dependencies, *dependencies], **options)

    def get(self, path: str, **options):
        return self.api_route(path, methods=["GET"], **options)

    def post(self, path: str, **options):
        return self.api_route(path, methods=["POST"], **options)

    def put(self, path: str, **options):
        return self.api_route(path, methods=["PUT"], **options)

    def patch(self, path: str, **options):
        return self.api_route(path, methods=["PATCH"], **options)

    def delete(self, path: str, **options):
        return self.api_route(path, methods=["DELETE"], **options)


def _scrub_validation_errors(app) -> None:
    """FastAPI's 422 for a malformed query or path parameter echoes the value sent (`input`): under /api/v1 it is
    answered {"error": "bad_request", "message": "<where>: <what is wrong>"} without it (a typed password must never
    come back). Any other path keeps the handler the app had (the classic page's routes are left as they are)."""
    from fastapi.exception_handlers import request_validation_exception_handler
    from fastapi.exceptions import RequestValidationError

    before = app.exception_handlers.get(RequestValidationError, request_validation_exception_handler)

    async def handler(request: Request, exc: RequestValidationError) -> Response:
        if not request.url.path.startswith("/api/v1/"):
            return await before(request, exc)
        parts = []
        for e in exc.errors():
            where = ".".join(str(x) for x in e.get("loc") or () if x not in ("query", "path", "body"))
            parts.append(f"{where or 'request'}: {e.get('msg') or 'not valid'}")
        return error(422, "bad_request", "; ".join(parts)[:400] or "The request is not valid.")

    app.add_exception_handler(RequestValidationError, handler)


class NewUI:
    """What mount() made: the token store, the Host policy, the run resolver and the live topics (tests reach them
    through it)."""

    def __init__(self, hooks: Hooks, dist: Path, policy: HostPolicy, timing: live.Timing):
        self.hooks, self.dist, self.policy, self.timing = hooks, Path(dist), policy, timing
        self.tokens = TokenStore()
        history_root = hooks.history_root
        if history_root is None:
            from rulztrainer import history

            def history_root():  # (looked up at each call: the folder the user chose, read fresh like webui does)
                return history.history_dir()
        inst = state.instance_view(hooks)
        def queue_waiting():
            snap = hooks.queue().snapshot() if hooks.queue is not None else                 hooks.queue_snapshot() if hooks.queue_snapshot is not None else {}
            return (snap or {}).get("waiting") or []

        self.resolver = Resolver(job=hooks.job, history_root=history_root, history_job_dir=hooks.history_job_dir,
                                 fleet=hooks.fleet, where=f"vast.ai {inst['id']}" if inst else "this PC",
                                 runs_folders=hooks.runs_folders, queue_waiting=queue_waiting)
        # phase 6: the relay to the Fleet's instances (a PC only: an instance has no Fleet)
        self.relay = remoterun.Relay(hooks.fleet) if inst is None and hooks.fleet is not None else None
        self.resolver.relay = self.relay
        self.salad_relay = saladruns.SaladRelay(hooks.salad) if inst is None and hooks.salad is not None else None
        self.resolver.salad = self.salad_relay
        self.lister = RunLister(self.resolver, hooks, relay=self.relay, salad=self.salad_relay)
        self.cache = live.TopicCache(
            {"current": lambda: state.current_topic(hooks, self.resolver.local_id),
             "machine": lambda: state.machine_topic(hooks),
             "runs": lambda: {"rev": self.lister.build(local=True)["rev"]},
             "queue": lambda: self.lister.queue_view(local=True) or {},
             "gpus": lambda: state.gpus_topic(hooks),
             "draft": self.draft_topic,
             "fleet": lambda: remoterun.fleet_topic(self.relay, self.salad_relay),
             "vast.credit": lambda: state.credit_topic(hooks)},
            timing, compute_run={"run.status": self.run_status_topic, "run.log": self.run_log_topic,
                                 "run.images": self.run_images_topic})
        self._draft: Draft | None = None
        self._draft_lock = threading.Lock()

    # (the live run topics take no race configuration: resolve() gives None for one, so it is "missing" here; the
    # Compare page reads a configuration over HTTP)
    def run_status_topic(self, run_id: str) -> dict:
        run = self.resolver.resolve(run_id)
        return runview.status_answer(run, self.hooks) if run is not None else {"missing": True}

    def run_log_topic(self, run_id: str) -> dict:
        run = self.resolver.resolve(run_id)
        return runview.log_answer(run, self.hooks, runview.LOG_DEFAULT) if run is not None else {"missing": True,
                                                                                                "lines": []}

    def run_images_topic(self, run_id: str) -> dict:
        run = self.resolver.resolve(run_id)
        return {"rev": runview.images_rev(run, self.hooks)} if run is not None else {"missing": True}

    def draft(self) -> Draft:
        """The settings draft, made (or read back from its file) on the first request that needs it."""
        with self._draft_lock:
            if self._draft is None:
                if self.hooks.form_factory is None:
                    raise ApiError(503, "draft", "The settings draft is not available here.")
                # the Guide's inputs (release 3a): the GPU rows (Hooks.gpu_stats) and the dataset scan, which Hooks
                # has no field for yet (webui.datasets_summary): read when a Hooks of a later version gives one
                self._draft = Draft(self.hooks.form_factory, self.hooks.draft_file, gpus=self.hooks.gpus,
                                    link_clash=self.hooks.link_clash, gpu_stats=self.hooks.gpu_stats,
                                    scan=getattr(self.hooks, "datasets_summary", None),
                                    run_names=getattr(self.hooks, "run_set_names", None))
            return self._draft

    def draft_topic(self) -> dict:
        """The live topic `draft`: the draft's {"id", "rev"}, read from its own numbers (no disk read, never waiting on
        the draft's lock); both null until a request has made the draft."""
        made = self._draft
        if made is None:
            return {"id": None, "rev": None}
        ident, rev = made.ident
        return {"id": ident, "rev": rev}

    def index(self) -> Response:
        try:
            html = (self.dist / "index.html").read_text(encoding="utf-8")
        except OSError:
            return PlainTextResponse(NOT_BUILT, status_code=503, headers=NO_STORE)
        return HTMLResponse(html.replace(TOKEN_PLACEHOLDER, self.tokens.issue()),
                            headers={**NO_STORE, "X-Content-Type-Options": "nosniff"})

    def dist_file(self, path: Path, request: Request) -> Response:
        media = ASSET_TYPES.get(path.suffix.lower(), "application/octet-stream")
        return send_file(path, request, media, {"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"})


def mount(app, hooks: Hooks, dist_dir: Path | None = None, tailscale_url: str | None = None,
          timing: live.Timing | None = None, names: set[str] | None = None, classic: str | None = None) -> NewUI:
    """Add the new UI's routes to `app` (NiceGUI's FastAPI app). tailscale_url: the address `tailscale serve`
    published (webui.tailscale_serve), whose host joins the Host allow-list. names: this machine's names for the
    allow-list (default: from socket.gethostname()). classic: the classic page's path; given, GET / is added and opens
    the new UI, or the classic page where the new one is not built, and the app's other routes get the Host check
    (security.ClassicGuard). timing: the live connection's intervals (tests shorten them)."""
    if getattr(app.state, "rulz_new_ui", None) is not None:
        raise RuntimeError("the new UI is already mounted on this app")
    inst = state.instance_view(hooks)
    policy = HostPolicy(instance_mode=inst is not None, names=names, tailscale=security.tailscale_host(tailscale_url))
    ui = NewUI(hooks, DIST if dist_dir is None else dist_dir, policy, timing or live.Timing())
    app.add_exception_handler(ApiError, api_error_handler)
    _scrub_validation_errors(app)  # phase 5: a 422 under /api/v1 never echoes what was sent

    def page_host(request: Request) -> None:
        if not ui.policy.allowed(request.headers.get("host")):
            raise ApiError(403, "host", security.HOST_REFUSED, plain=True)

    def api_host(request: Request) -> None:
        if not ui.policy.allowed(request.headers.get("host")):
            raise ApiError(403, "host", security.HOST_REFUSED)

    def api_token(request: Request) -> None:
        if request.method not in security.SAFE_METHODS \
                and not ui.tokens.check(request.headers.get(security.TOKEN_HEADER)):
            raise ApiError(401, "token", "This page's token is missing or no longer valid: reload the page.")

    def remote_gate(request: Request) -> None:
        """A run id of a remote kind in the path is refused unless the matched route opts in (REMOTE_ROUTES)."""
        parts = split_id(request.path_params.get("run_id"))
        if parts is None or parts[0] not in REMOTE_KINDS:
            return
        route = getattr(request.scope.get("route"), "path", None)
        method = "GET" if request.method == "HEAD" else request.method
        if (method, route) not in REMOTE_ROUTES:
            raise ApiError(404, "run", saladruns.LATER if parts[1].startswith(SALAD_KEY) else remoterun.REMOTE_NOTE)

    if classic is not None:
        app.add_middleware(security.ClassicGuard, policy=ui.policy)

        @app.get("/", include_in_schema=False)
        def home() -> Response:
            shown = (ui.dist / "index.html").is_file()
            return RedirectResponse("/app/" if shown else classic, status_code=307, headers=NO_STORE)

    pages = AppRoutes(app, "", [Depends(page_host)])

    @pages.get("/app", include_in_schema=False)
    def app_root() -> Response:
        return RedirectResponse("/app/", status_code=307)

    @pages.get("/app/assets/{path:path}", include_in_schema=False)
    def app_asset(path: str, request: Request) -> Response:
        f = contained(ui.dist / "assets", path)
        if f is None:
            return PlainTextResponse("Not found.", status_code=404, headers=NO_STORE)
        return ui.dist_file(f, request)

    @pages.get("/app/{path:path}", include_in_schema=False)
    def app_page(path: str, request: Request) -> Response:
        """A place (/app/train, /app/runs ...) or any other path: the page. A file of web/dist when one is named
        (mark.png, say); index.html itself always gets its token."""
        if path not in ("", "index.html"):
            f = contained(ui.dist, path)
            if f is not None:
                return ui.dist_file(f, request)
        return ui.index()

    api = AppRoutes(app, "/api/v1", [Depends(api_host), Depends(api_token), Depends(remote_gate)])

    @api.get("/state")
    def api_state(request: Request) -> Response:
        return JSONResponse(state.full_state(hooks, ui.resolver.local_id, local=is_local_viewer(request)),
                            headers=NO_STORE)

    @api.get("/schema")
    def api_schema(request: Request) -> Response:
        """The settings list (schema.py): built once per process, revalidated with its ETag."""
        body, etag = schema.served()
        headers = {"ETag": etag, "Cache-Control": "no-cache"}
        if _etag_matches(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=headers)
        return Response(body, media_type="application/json", headers=headers)

    send_media = media_sender(hooks)

    @api.get("/runs/{run_id}/files/{path:path}")
    def api_run_file(run_id: str, path: str, request: Request, w: int = 0) -> Response:
        """A file of the run (?w=640: a picture's small copy for a grid, media_sender)."""
        run = ui.resolver.resolve_any(run_id)  # (a race configuration serves only its own files)
        if run is not None and run.kind == "fleet":  # (opted in: a kept copy, or fetched in the background)
            return remoterun.file_response(ui, run, path, request, send_file, error)
        f = run.open_file(path) if run is not None else None
        if f is None:
            return error(404, "run", "No such file in this run.")
        media = RUN_INLINE_TYPES.get(Path(f.name).suffix.lower())
        if media is None:
            return send_file(f.path, request, "application/octet-stream", RUN_FILE_HEADERS, download=True)
        return send_media(f.path, request, media, run.disk_folder(), w)

    @api.get("/draft")
    def api_draft() -> Response:
        """The settings draft (draft.py): its values, what each control offers, the config and its issues."""
        return JSONResponse(ui.draft().get(), headers=NO_STORE)

    @api.patch("/draft")
    def api_draft_patch(body=Depends(draft_body)) -> Response:
        """{"rev", "set"}: the changes, applied as a person's, in the classic order (draft.Draft.patch)."""
        status, out = ui.draft().patch(body)
        return JSONResponse(out, status_code=status, headers=NO_STORE)

    runroutes.register(api, ui, json_body=json_body, error=error, send_file=send_file, send_media=send_media,
                       inline_types=RUN_INLINE_TYPES, file_headers=RUN_FILE_HEADERS, no_store=NO_STORE)
    blind.register(api, ui, json_body=json_body, error=error, send_file=send_file, inline_types=RUN_INLINE_TYPES,
                   file_headers=RUN_FILE_HEADERS, no_store=NO_STORE)
    testroutes.register(api, ui, json_body=json_body, error=error, send_file=send_file, send_media=send_media,
                        inline_types=RUN_INLINE_TYPES, file_headers=RUN_FILE_HEADERS,
                        no_store=NO_STORE)  # after blind: it opens blind sessions
    trainroutes.register(api, ui, json_body=json_body, read_json=read_json, no_store=NO_STORE)
    runactions.register(api, ui, json_body=json_body, no_store=NO_STORE)
    linkroutes.register(api, ui, json_body=json_body, no_store=NO_STORE)
    modelroutes.register(api, ui, json_body=json_body, no_store=NO_STORE)
    compareroutes.register(api, ui, json_body=json_body, no_store=NO_STORE)  # release 4d: Compare extras
    cardroutes.register(api, ui, json_body=json_body, send_file=send_file, inline_types=RUN_INLINE_TYPES,
                        file_headers=RUN_FILE_HEADERS, no_store=NO_STORE)  # 4d slice 2: model card + upload
    scoreroutes.register(api, ui, json_body=json_body, send_file=send_file, no_store=NO_STORE)  # Score folders
    if inst is None:  # phase 6: Stop run and Download now of a run on a vast.ai instance (no Fleet on an instance)
        remoterun.register(api, ui, json_body=json_body, no_store=NO_STORE)
    # phase 6: the Fleet queue and automation, and vast.ai account / instances / rent (each mounts nothing on an instance)
    fleetroutes.register(api, ui, json_body=json_body, no_store=NO_STORE)
    vastroutes.register(api, ui, json_body=json_body, no_store=NO_STORE)
    sendroutes.register(api, ui, json_body=json_body, no_store=NO_STORE)  # (after vastroutes: its offer cache)
    saladroutes.register(api, ui, json_body=json_body, no_store=NO_STORE)  # SaladCloud, only where it is switched on
    colabroutes.register(api, ui, json_body=json_body, no_store=NO_STORE)  # a run packed for Google Colab
    datasetroutes.register(api, ui, json_body=json_body, send_file=send_file, no_store=NO_STORE)  # phase 5
    helproutes.register(api, ui, no_store=NO_STORE)  # phase 7: help topics, setting texts, the search index
    keyroutes.register(api, ui, json_body=json_body, no_store=NO_STORE)  # phase 7: the keys on Settings
    # Google Drive for the Fleet's downloads (on an instance too: its changes are refused there, as the keys' are)
    driveroutes.register(api, ui, json_body=json_body, no_store=NO_STORE)
    drivelibroutes.register(api, ui, json_body=json_body, no_store=NO_STORE)  # what is kept there (sections 5 and 14)
    intruderroutes.register(api, ui, json_body=json_body, send_file=send_file, no_store=NO_STORE)  # parity: slice A
    helperroutes.register(api, ui, json_body=json_body, send_file=send_file, no_store=NO_STORE)  # parity: E and F
    browseroutes.register(api, ui, json_body=json_body, no_store=NO_STORE)  # parity: slice J
    extrasroutes.register(api, ui, no_store=NO_STORE)  # parity: slice K
    raceextrasroutes.register(api, ui, json_body=json_body, no_store=NO_STORE)  # parity: slice L
    sendtoroutes.register(api, ui, no_store=NO_STORE)  # Send to: the inbox of handed-over folders

    @api.api_route("/{rest:path}", methods=ALL_METHODS, include_in_schema=False)
    def api_unknown(rest: str) -> Response:
        return error(404, "not_found", "No such API route.")

    async def api_live(websocket: WebSocket) -> None:
        await live.serve(websocket, policy=ui.policy, tokens=ui.tokens, cache=ui.cache, version=hooks.version,
                         timing=ui.timing)

    app.add_api_websocket_route("/api/v1/live", api_live)
    app.state.rulz_new_ui = ui
    return ui
