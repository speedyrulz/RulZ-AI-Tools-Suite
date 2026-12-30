"""The only module that writes to Hugging Face. Never deletes anything in a bucket."""
from __future__ import annotations

import copy
import os
import re
import threading
import time
import uuid

from huggingface_hub import HfApi

from .plan import pack_files

JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()
_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{20,}")
SIZE_SKIP_KINDS = ("hf_copy", "hf_copy_reupload", "local_upload")   # generated files and the workflow always upload


class JobBusy(RuntimeError):
    pass


def redact(text, token: str | None = None) -> str:
    """Remove the token (and anything shaped like one) from text that is stored or returned."""
    text = str(text)
    if token:
        text = text.replace(token, "[token]")
    return _TOKEN_RE.sub("[token]", text)


def make_api(token: str | None) -> HfApi:
    """token=None -> huggingface_hub's normal resolution (HF_TOKEN env / `hf auth login` cache)."""
    return HfApi(token=token or None)


def whoami(token: str | None) -> dict:
    info = make_api(token).whoami()
    return {"name": info.get("name"), "orgs": [o.get("name") for o in info.get("orgs", []) if o.get("name")]}


def bucket_exists(api: HfApi, bucket_id: str) -> bool:
    from huggingface_hub.errors import HfHubHTTPError
    try:
        api.bucket_info(bucket_id)
        return True
    except HfHubHTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            return False
        raise


def existing_sizes(api: HfApi, bucket_id: str) -> dict[str, int]:
    return {f.path: f.size for f in api.list_bucket_tree(bucket_id, recursive=True) if hasattr(f, "size")}


def _log(job, msg):
    with _LOCK:
        job["log"].append(f"{time.strftime('%H:%M:%S')} {msg}")


def _set(job, item, status, msg=""):
    with _LOCK:
        item["status"], item["message"] = status, msg


def _upload_pack(api, bucket_id, item, existing):
    files, _skipped = pack_files(item["source"])
    if item.get("files") is not None and len(files) != item["files"]:
        raise RuntimeError(f"pack changed since the plan ({len(files)} files now, {item['files']} planned)")
    dest = item["dest"]
    # skip only when the bucket already has a file of exactly the same size
    todo = [(src, dest + rel) for src, rel in files if existing.get(dest + rel) != os.path.getsize(src)]
    if not todo:
        return "skipped", "already in bucket"
    failed = 0
    last = ""
    for i in range(0, len(todo), 200):
        try:
            api.batch_bucket_files(bucket_id, add=todo[i:i + 200])
        except Exception as e:  # keep going with the other batches
            failed += len(todo[i:i + 200])
            last = str(e)
    if failed:
        raise RuntimeError(f"{failed} of {len(todo)} file{'' if len(todo) == 1 else 's'} failed to upload: {last[:300]}")
    return "done", f"uploaded {len(todo)} of {len(files)} file{'' if len(files) == 1 else 's'}"


def _run_item(api: HfApi, bucket_id: str, item: dict, existing: dict, analysis: dict, plan: dict):
    dest, kind = item["dest"], item["kind"]
    if kind == "local_pack":
        return _upload_pack(api, bucket_id, item, existing)
    if kind in SIZE_SKIP_KINDS and item.get("size") is not None and existing.get(dest) == item["size"]:
        return "skipped", "same size already in bucket"
    if kind in ("hf_copy", "hf_copy_reupload"):
        # copy_files: server-side for Xet files, download + re-upload otherwise (done by huggingface_hub)
        api.copy_files(item["source"], f"hf://buckets/{bucket_id}/{dest}")
        got = {f.path: f.size for f in api.get_bucket_paths_info(bucket_id, [dest])}.get(dest)
        if item.get("size") is not None and got != item["size"]:
            raise RuntimeError(f"size mismatch after copy: expected {item['size']}, bucket has {got}")
        return "done", "copied"
    if kind == "local_upload":
        api.batch_bucket_files(bucket_id, add=[(item["source"], dest)])
        return "done", "uploaded"
    if kind == "workflow":  # the original bytes as uploaded, not re-serialised
        api.batch_bucket_files(bucket_id, add=[(analysis["workflow_bytes"], dest)])
        return "done", "uploaded"
    if kind == "generated":
        data = plan["script"] if dest.endswith(".sh") else plan["readme"]
        api.batch_bucket_files(bucket_id, add=[(data.encode(), dest)])
        return "done", "uploaded"
    raise ValueError(f"unknown item kind {kind}")


def _worker(job, token, plan, analysis):
    api = make_api(token)
    bucket_id = plan["bucket_id"]
    try:
        api.create_bucket(bucket_id, visibility="public", exist_ok=True)
        _log(job, f"bucket {bucket_id} ready (public)")
        existing = existing_sizes(api, bucket_id)
    except Exception as e:
        with _LOCK:
            job["error"] = redact(f"bucket setup failed: {e}", token)
            job["state"] = "error"
        return
    # small items first so the install script and workflow land even if a big copy fails later
    order = sorted(job["items"], key=lambda i: (i["kind"] in ("hf_copy", "hf_copy_reupload", "local_upload"), i["id"]))
    for item in order:
        _set(job, item, "running")
        try:
            status, msg = _run_item(api, bucket_id, item, existing, analysis, plan)
            _set(job, item, status, redact(msg, token))
        except Exception as e:  # one failing item must not abort the rest
            msg = redact(str(e)[:500], token)
            _set(job, item, "error", msg)
            _log(job, f"ERROR {item['dest']}: {msg[:300]}")
    with _LOCK:  # summary first, then the state the page waits for
        st = [i["status"] for i in job["items"]]
        job["summary"] = {"bucket_url": plan["bucket_url"], "uri": plan["bucket_uri"], "errors": st.count("error"),
                          "done": st.count("done"), "skipped": st.count("skipped")}
        job["state"] = "finished"


def snapshot(job_id: str) -> dict | None:
    """Consistent copy of a job for the status endpoint."""
    with _LOCK:
        j = JOBS.get(job_id)
        return copy.deepcopy(j) if j else None


def start_job(token: str | None, plan: dict, analysis: dict) -> str:
    """Start the background build; only one at a time. The token lives only in the worker thread's arguments."""
    if plan["errors"]:
        raise ValueError("plan has errors: " + "; ".join(plan["errors"]))
    jid = uuid.uuid4().hex[:12]
    job = {"id": jid, "state": "running", "error": None, "summary": None, "log": [],
           "bucket_id": plan["bucket_id"],
           "items": [{**i, "status": "pending", "message": ""} for i in plan["items"]]}
    with _LOCK:
        if any(j["state"] == "running" for j in JOBS.values()):
            raise JobBusy("A build is already running. Wait for it to finish.")
        JOBS[jid] = job
    threading.Thread(target=_worker, args=(job, token, plan, analysis), daemon=True).start()
    return jid
