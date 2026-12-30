"""FastAPI app: one static page plus a small JSON API. Started by start-windows.bat (or run.sh) on 127.0.0.1:7865."""
from __future__ import annotations

import copy
import json
import re
import uuid
from pathlib import Path

from urllib.parse import urlparse

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from huggingface_hub.errors import LocalTokenNotFoundError
from pydantic import BaseModel

from . import __version__, bucket
from .config import IS_WINDOWS, comfy_dir, detect_folders
from .models import sha256_file
from .plan import analyze, build_plan, default_selection

STATIC = Path(__file__).resolve().parent.parent / "static"
ANALYSES: dict[str, dict] = {}   # analysis_id -> analysis (kept server side, includes the workflow bytes)
PLANS: dict[str, dict] = {}      # plan_id -> {"plan", "analysis_id", "token_user"}: Build runs exactly one of these
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,95}$")

app = FastAPI(title="RulZ Workflow to Bucket Helper", version=__version__)
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]"}


def _hostname(netloc: str) -> str:
    """'localhost:7865' -> 'localhost', '[::1]:7865' -> '[::1]'."""
    v = netloc.strip().lower()
    if v.startswith("["):
        return v[: v.find("]") + 1] if "]" in v else v
    return v.split(":", 1)[0]


@app.middleware("http")
async def own_page_only(request: Request, call_next):
    """Only this app's own page may use it. Other web pages must not: the API reads any folder it is given (on Windows
    a \\\\host\\share path makes Windows log in to that host) and builds buckets with your Hugging Face login.
    - Host must be localhost: a site that makes its own name point at 127.0.0.1 (DNS rebinding) is refused.
    - Origin, which browsers send with cross-site requests, must be this app itself.
    - Anything but GET must be JSON: another site cannot send JSON without asking the app first, and it never agrees."""
    host = request.headers.get("host", "")
    if _hostname(host) not in LOCAL_HOSTS:
        return JSONResponse({"detail": "open this app at http://localhost"}, status_code=403)
    origin = request.headers.get("origin")
    if origin is not None:
        u = urlparse(origin)
        if u.scheme != "http" or u.netloc.lower() != host.strip().lower():
            return JSONResponse({"detail": "only this app's own page may use it"}, status_code=403)
    if request.method not in ("GET", "HEAD"):
        ctype = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            return JSONResponse({"detail": "send JSON"}, status_code=415)
    return await call_next(request)


class AnalyzeReq(BaseModel):
    workflow_text: str | None = None   # the file exactly as uploaded (preferred; these bytes go into the bucket)
    workflow: dict | None = None
    filename: str = "workflow.json"
    comfy_dir: str | None = None
    offline: bool = False


class PlanReq(BaseModel):
    analysis_id: str
    bucket_name: str
    selection: dict | None = None
    pin: bool = True


class BuildReq(BaseModel):
    plan_id: str
    add_to_existing: bool = False


class VerifyReq(BaseModel):
    analysis_id: str
    model_id: str
    candidate: int


def _analysis(aid: str) -> dict:
    if aid not in ANALYSES:
        raise HTTPException(404, "The app was started again since you analyzed. Press Analyze workflow again.")
    return ANALYSES[aid]


def _login_error(lead: str, e: Exception, token: str | None) -> HTTPException:
    if isinstance(e, LocalTokenNotFoundError):  # its own text is long and names a command that is not on PATH here
        command = r".venv\Scripts\hf.exe auth login in the app folder" if IS_WINDOWS else "hf auth login"
        return HTTPException(401, "You are not logged in to Hugging Face. Paste a token in the HF token box, or run "
                                  f"{command}, then press Check login.")
    return HTTPException(401, f"{lead}: {bucket.redact(str(e)[:200], token)}")


def _user(token: str | None) -> str:
    try:
        return bucket.whoami(token)["name"]
    except Exception as e:
        raise _login_error("Hugging Face login failed", e, token)


def _name(name: str) -> str:
    if not NAME_RE.match(name):
        raise HTTPException(400, "Bucket name: use 2 to 96 letters, digits, dots, underscores or dashes, starting with a letter or digit.")
    return name


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/icon.png", include_in_schema=False)
def icon():
    return FileResponse(STATIC / "icon.png")


@app.get("/api/config")
def config():
    return {"comfy_dir": comfy_dir(), "version": __version__}


@app.post("/api/comfy-folders")
def comfy_folders():
    """The ComfyUI folders found on this computer (the Find button). Can take seconds: it may start a WSL distro, so it
    is a POST: a picture or link on another site cannot start it."""
    return {"folders": detect_folders()}


@app.get("/api/whoami")
def whoami(x_hf_token: str | None = Header(None)):
    try:
        return bucket.whoami(x_hf_token)
    except Exception as e:
        raise _login_error("Not logged in", e, x_hf_token)


@app.post("/api/analyze")
def analyze_ep(req: AnalyzeReq, x_hf_token: str | None = Header(None)):
    cd = comfy_dir(req.comfy_dir)
    if not Path(cd).is_dir():
        raise HTTPException(400, f"ComfyUI folder not found: {cd}")
    raw = req.workflow_text.encode("utf-8") if req.workflow_text is not None else None
    try:
        data = json.loads(req.workflow_text) if req.workflow_text is not None else req.workflow
        if not isinstance(data, dict):
            raise ValueError("workflow must be a JSON object")
        an = analyze(data, req.filename, cd, workflow_bytes=raw, api=bucket.make_api(x_hf_token), offline=req.offline)
    except ValueError as e:  # includes json errors
        raise HTTPException(400, str(e))
    aid = uuid.uuid4().hex[:12]
    ANALYSES[aid] = an
    out = {k: v for k, v in an.items() if k != "workflow_bytes"}
    return {"analysis_id": aid, "analysis": out, "selection": default_selection(an)}


@app.post("/api/plan")
def plan_ep(req: PlanReq, x_hf_token: str | None = Header(None)):
    an = _analysis(req.analysis_id)
    sel = req.selection or default_selection(an)
    plan = build_plan(an, sel, _name(req.bucket_name), _user(x_hf_token), req.pin)
    plan["plan_id"] = uuid.uuid4().hex[:12]
    PLANS[plan["plan_id"]] = {"plan": copy.deepcopy(plan), "analysis_id": req.analysis_id}
    return plan


@app.get("/api/bucket-status")
def bucket_status(name: str, x_hf_token: str | None = Header(None)):
    bid = f"{_user(x_hf_token)}/{_name(name)}"
    try:
        return {"bucket_id": bid, "exists": bucket.bucket_exists(bucket.make_api(x_hf_token), bid)}
    except Exception as e:
        raise HTTPException(502, bucket.redact(str(e)[:300], x_hf_token))


@app.post("/api/build")
def build_ep(req: BuildReq, x_hf_token: str | None = Header(None)):
    """Builds exactly the stored plan the user reviewed (by plan id); nothing else is accepted."""
    stored = PLANS.get(req.plan_id)
    if not stored:
        raise HTTPException(404, "The app was started again since this plan was made. Press Analyze workflow again.")
    plan, an = stored["plan"], _analysis(stored["analysis_id"])
    if plan["errors"]:
        raise HTTPException(400, "; ".join(plan["errors"]))
    if _user(x_hf_token) != plan["bucket_id"].split("/")[0]:
        raise HTTPException(409, "The Hugging Face account changed since the plan. Press Show plan again.")
    if bucket.bucket_exists(bucket.make_api(x_hf_token), plan["bucket_id"]) and not req.add_to_existing:
        raise HTTPException(409, f"Bucket {plan['bucket_id']} already exists. Press Build bucket again to add to it.")
    try:
        return {"job_id": bucket.start_job(x_hf_token, copy.deepcopy(plan), an)}
    except bucket.JobBusy as e:
        raise HTTPException(409, str(e))


@app.get("/api/job/{job_id}")
def job(job_id: str):
    j = bucket.snapshot(job_id)
    if not j:
        raise HTTPException(404, "unknown job")
    return j


@app.post("/api/verify")
def verify(req: VerifyReq):
    an = _analysis(req.analysis_id)
    m = next((m for m in an["models"] if m["id"] == req.model_id), None)
    if not m or not m["local_path"] or not (0 <= req.candidate < len(m["candidates"])):
        raise HTTPException(400, "need a local file and a valid candidate")
    remote = m["candidates"][req.candidate].get("sha256")
    local = sha256_file(m["local_path"])
    return {"local_sha256": local, "remote_sha256": remote,
            "match": None if remote is None else local == remote}
