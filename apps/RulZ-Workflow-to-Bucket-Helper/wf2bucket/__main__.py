"""CLI: python -m wf2bucket plan <workflow.json> | serve"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import bucket
from .config import comfy_dir
from .plan import analyze, build_plan, default_selection

CAND_KEYS = ("repo", "path", "size", "downloads", "gated", "source", "exact", "size_match")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf2bucket")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("plan", help="print the dry-run plan as JSON (writes nothing)")
    pp.add_argument("workflow")
    pp.add_argument("--bucket", default="my-comfy-bucket")
    pp.add_argument("--user", help="HF namespace (default: whoami, else <hf-user>)")
    pp.add_argument("--comfyui", help="ComfyUI folder (default: $COMFYUI_DIR, else C:\\ai\\ComfyUI or ~/ComfyUI)")
    pp.add_argument("--no-pin", action="store_true", help="do not pin custom node commits")
    pp.add_argument("--offline", action="store_true", help="no network lookups at all")
    pp.add_argument("--full", action="store_true", help="include all candidates, the script and the README")
    sp = sub.add_parser("serve", help="start the web app on 127.0.0.1 (port $WF2BUCKET_PORT, default 7865)")
    sp.add_argument("--port", type=int, default=int(os.environ.get("WF2BUCKET_PORT") or 7865))
    a = ap.parse_args(argv)

    if a.cmd == "serve":
        import uvicorn
        uvicorn.run("wf2bucket.app:app", host="127.0.0.1", port=a.port)
        return 0

    path = Path(a.workflow)
    data = json.loads(path.read_text(encoding="utf-8"))
    user = a.user
    if not user and not a.offline:
        try:
            user = bucket.whoami(None)["name"]
        except Exception:
            user = None
    api = None if a.offline else bucket.make_api(None)
    an = analyze(data, path.name, comfy_dir(a.comfyui), workflow_bytes=path.read_bytes(), api=api, offline=a.offline)
    plan = build_plan(an, default_selection(an), a.bucket, user or "<hf-user>", not a.no_pin)
    out = {"workflow": an["filename"], "bucket": plan["bucket_uri"], "warnings": plan["warnings"],
           "errors": plan["errors"], "items": plan["items"], "total_bytes": plan["total_bytes"],
           "server_copy_bytes": plan["server_copy_bytes"], "reupload_bytes": plan["reupload_bytes"],
           "local_upload_bytes": plan["local_upload_bytes"], "packs": plan["packs"],
           "models": [{"name": m["name"], "folder": m["folder"], "folder_source": m["folder_source"],
                       "local_size": m["local_size"], "auto": m["auto"],
                       "candidates": m["candidates"] if a.full else
                       [{k: c.get(k) for k in CAND_KEYS} for c in m["candidates"][:5]]}
                      for m in an["models"]]}
    if a.full:
        out["script"], out["readme"] = plan["script"], plan["readme"]
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
