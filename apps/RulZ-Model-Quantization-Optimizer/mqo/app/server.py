"""RulZ Model Quantization Optimizer: the local app. ``python -m mqo app``.

A small HTTP server on 127.0.0.1 serves the page in ``static/`` and an API that launches and tracks mqo jobs
(:mod:`mqo.app.jobs`) and looks at the vast.ai account (:mod:`mqo.app.vastacct`). The page opens in its own Edge
app window when Edge is installed, else in the default browser.

Only this PC can reach it, and only through its own page: every API call must carry the server's token, in a
header that another site's page cannot send without the server allowing it, which it never does. The token is never
served: it is in server.json in the user's own data folder and reaches the page only in the fragment of the address
the launcher opens (#t=...), so another account on the PC can load the page but cannot use the API. A request whose
Host header is not this server's address is refused (DNS rebinding).

On Windows, ``python -m mqo app`` starts the server as its own process with a hidden console, opens the window and
returns, so closing a terminal stops nothing. Jobs share that hidden console, which is how Stop reaches them
(CTRL_BREAK). A second ``python -m mqo app`` only opens another window on the running server, unless that server is
another version (the app was updated while it ran): then it quits that one and starts its own. The server quits
after 30 idle minutes with no job running, or from Quit in the app; running jobs carry on either way and are
tracked again when the app is opened.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .. import __version__
from . import jobs as jobs_mod
from .guide import Guide, instance_refusal
from .jobs import Conflict, JobManager, PROJECT, read_json, write_json

APP_NAME = "RulZ Model Quantization Optimizer"
STATIC = Path(__file__).resolve().parent / "static"
DASHBOARD = PROJECT / "dashboard" / "index.html"  # the job builder, mix and verify tools (also a claude.ai artifact)
READ_LIMITS = {".json": 64 << 20, ".png": 32 << 20}  # what /api/file serves, and its size limit
SAVE_LIMIT = 16 << 20  # the largest job.json or recipe.json /api/savefile writes
IDLE_EXIT_S = 30 * 60
QUIT_WAIT_S = 180  # how long a server that was told to quit may take: each vast.ai cleanup finishes its look first (30 s)
DEFAULT_PORT = 8765
GUIDE_LIMIT = 4 << 20  # the largest body of an /api/guide request
GUIDE_ROUTES = ("info", "open", "workflow", "model", "check", "save", "blocks")


def data_dir() -> Path:
    override = os.environ.get("MQO_APP_DATA")
    if override:
        return Path(override)
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / APP_NAME
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "rulz-mqo"


def disk_version(path: Path = PROJECT / "mqo" / "__init__.py") -> str:
    """The version of the program files as they are now. An update replaces them under a running server, which keeps
    the code it started with but serves the new page."""
    try:
        found = re.search(r'^__version__ = "([^"]+)"', path.read_text(encoding="utf-8"), re.M)
    except (OSError, ValueError):
        found = None
    return found[1] if found else __version__  # halfway through an update: say nothing yet


# --- requests the page makes -------------------------------------------------------------------------------------

def sha_cache_file(data: Path, model: str) -> Path:
    """Where the app keeps the checksum of a model it built from: one small file per model path."""
    return data / "checksums" / (hashlib.sha256(os.path.abspath(model).encode("utf-8")).hexdigest() + ".json")


def build_command(body: dict, data: Path | None = None) -> tuple[str, list[str], str | None]:
    """``(command, args, job_file)`` from the New job form. With ``data``, the app's data folder, a build keeps the
    model's checksum there, so the next one does not read the whole model for it."""
    kind = body.get("kind")
    job_file = (body.get("job_file") or "").strip() or None
    if kind in ("run", "dry-run", "verify", "calibrate", "measure", "depth", "depth-dry-run"):
        if not job_file:
            raise ValueError("choose a job file")
        if not Path(job_file).is_file():
            raise ValueError(f"no such job file: {job_file}")
        if kind == "verify":
            recipe = (body.get("recipe") or "").strip()
            if not recipe:
                raise ValueError("choose a recipe file")
            return "verify", [job_file, "--recipe", recipe], job_file
        if kind in ("calibrate", "measure", "depth"):
            return kind, [job_file], job_file
        if kind == "depth-dry-run":
            return "depth", [job_file, "--dry-run"], job_file
        args = [job_file]
        if kind == "dry-run":
            args.append("--dry-run")
        if body.get("force_local"):
            args.append("--force-local")
        return "run", args, job_file
    if kind == "build":
        recipe, model, out = (str(body.get(k) or "").strip() for k in ("recipe", "model", "out"))
        if not (recipe and model and out):
            raise ValueError("a build needs a recipe, a model and an output file")
        kept = ["--sha-cache", str(sha_cache_file(data, model))] if data else []
        return "build", [recipe, "--model", model, "--out", out, *kept], None
    if kind == "blocks-prune":
        model, drop, out = (str(body.get(k) or "").strip() for k in ("model", "drop", "out"))
        if not (model and drop and out):
            raise ValueError("removing blocks needs a model, the blocks to remove and an output file")
        # one field may name several stacks: "double_blocks:3 single_blocks:5-9"
        specs = [s.strip(" ;,") for s in re.split(r"[ ;,]+(?=[A-Za-z_]+:)", drop)]
        return "blocks", ["prune", model, *(f"--drop={s}" for s in specs), "--out", out], None
    if kind == "blocks-lora":
        lora, model, out = (str(body.get(k) or "").strip() for k in ("lora", "model", "out"))
        if not (lora and model and out):
            raise ValueError("fitting a LoRA needs the LoRA, the smaller model and an output file")
        return "blocks", ["lora", lora, "--model", model, "--out", out], None
    if kind == "custom":
        parts = shlex.split(str(body.get("args") or ""), posix=False)
        parts = [p[1:-1] if len(p) > 1 and p[0] == p[-1] == '"' else p for p in parts]
        if not parts:
            raise ValueError("type a command")
        if parts[0] == "mqo":
            parts = parts[1:]
        if not parts:
            raise ValueError("type a command")
        # mqo run/calibrate/measure/verify/depth <job.json>: track it as that job (its target, run folder and queue).
        job_file = None
        if (parts[0] in ("run", "calibrate", "measure", "verify", "depth") and len(parts) > 1
                and parts[1].lower().endswith(".json")):
            if not Path(parts[1]).is_file():
                raise ValueError(f"no such job file: {parts[1]}")
            job_file = parts[1]
        return parts[0], parts[1:], job_file
    raise ValueError(f"unknown kind of job: {kind}")


def find_job_files(manager: JobManager) -> list[dict]:
    """The examples' job files and the ones used before, newest first."""
    seen, out = set(), []
    with manager.lock:
        recs = sorted(manager.jobs.values(), key=lambda r: r["created"], reverse=True)
    for rec in recs:
        p = rec.get("job_file")
        if p and p not in seen and Path(p).is_file():
            seen.add(p)
            out.append({"path": p, "name": rec["name"], "from": "recent"})
    for p in sorted((PROJECT / "examples").glob("*/*job*.json")):
        s = str(p.resolve())
        if s not in seen:
            seen.add(s)
            job = read_json(p, {}) or {}
            out.append({"path": s, "name": str(job.get("name") or p.parent.name), "from": "example",
                        "target": job.get("target", "local")})
    return out


def _local_path(path: str) -> Path:
    """A full path on this PC's own drives. Network paths (\\\\server\\share, //server/share) and device paths
    (\\\\?\\, \\\\.\\) are refused: just looking at one makes Windows contact that server with the user's login."""
    if not isinstance(path, str) or not path or path[:2] in ("\\\\", "//", "\\/", "/\\"):
        raise ValueError("give the full path of a file on this PC (not a network path)")
    p = Path(path)
    if not p.is_absolute():
        raise ValueError("give the file's full path")
    return p


def read_user_file(path: str) -> tuple[bytes, str]:
    """A .json or .png file the tools page opens (a report, a verify.json and its images): (bytes, content type)."""
    p = _local_path(path)
    p = p.resolve()
    limit = READ_LIMITS.get(p.suffix.lower())
    if limit is None:
        raise ValueError("only .json and .png files can be opened here")
    if not p.is_file():
        raise ValueError(f"no such file: {p}")
    if p.stat().st_size > limit:
        raise ValueError(f"{p.name} is larger than {limit >> 20} MB")
    return p.read_bytes(), ("image/png" if p.suffix.lower() == ".png" else "application/json")


def save_json_file(path: str, text: str, overwrite: bool, keep_out: Path) -> dict:
    """Write a job.json or recipe.json from the tools page. Only .json, only valid JSON, into a folder that exists,
    never into ``keep_out`` (the app's own data folder); an existing file only with ``overwrite``."""
    p = _local_path(path)
    if p.suffix.lower() != ".json":
        raise ValueError("only .json files can be saved here")
    if any(c in p.name for c in ':<>"|?*') or p.name != p.name.strip(" ."):
        raise ValueError(f"{p.name!r} is not a usable file name")
    if not isinstance(text, str) or len(text.encode("utf-8")) > SAVE_LIMIT:
        raise ValueError("nothing to save, or too much")
    try:
        json.loads(text)
    except ValueError as e:
        raise ValueError(f"not valid JSON: {e}") from None
    folder = p.parent.resolve()
    if not folder.is_dir():
        raise ValueError(f"no such folder: {folder}")
    p = folder / p.name
    keep_out = keep_out.resolve()
    if p == keep_out or keep_out in p.parents:
        raise ValueError("the app's own data folder is not for job files")
    if p.is_dir():
        raise ValueError(f"{p} is a folder")
    if p.exists() and not overwrite:
        raise FileExistsError(str(p))
    tmp = p.with_name(f".{p.name}.{secrets.token_hex(4)}.tmp")
    data = (text if text.endswith("\n") else text + "\n").encode("utf-8")
    try:
        tmp.write_bytes(data)
        if overwrite:
            os.replace(tmp, p)
        else:
            # A new file only: a hard link fails when the name exists, so two saves at once (or another program)
            # cannot be replaced unasked, and the file appears whole. Folders without hard links (FAT, some network
            # drives) get an exclusive create instead.
            try:
                os.link(tmp, p)
            except FileExistsError:
                raise FileExistsError(str(p)) from None
            except OSError:
                with open(p, "xb") as f:
                    f.write(data)
    finally:
        tmp.unlink(missing_ok=True)
    return {"path": str(p), "bytes": len(data)}


def tools_page() -> bytes:
    """The dashboard as the app serves it: the app's look and the bridge to the app's dialogs and files, added
    without changing the file (which is also the standalone claude.ai artifact)."""
    html = DASHBOARD.read_text(encoding="utf-8")
    html = re.sub(r'<link rel="stylesheet" href="https://fonts\.googleapis\.com[^>]*>\n?', "", html)
    # It is written as an artifact (no doctype, html or head): the skin goes after its own style, the bridge before its
    # script, and a doctype in front so it renders in standards mode as it does on claude.ai.
    for mark, add in (("</style>\n", '<link rel="stylesheet" href="tools-skin.css">\n'),
                      ("<script>\n", None)):
        at = html.find(mark)
        if at < 0:
            raise ValueError("dashboard/index.html has changed: the app cannot add its look and bridge to it")
        if add:  # after the mark
            html = html[:at + len(mark)] + add + html[at + len(mark):]
        else:  # the bridge, just before the dashboard's script
            html = html[:at] + '<script src="tools-bridge.js"></script>\n' + html[at:]
    if not html.lstrip().lower().startswith("<!doctype"):
        html = "<!DOCTYPE html>\n" + html
    return html.encode("utf-8")


def browse(kind: str, title: str, initial: str | None) -> str | None:
    """A native Open or Save dialog (tkinter, in its own process so it never blocks the server)."""
    script = (
        "import sys, tkinter as tk\n"
        "from tkinter import filedialog\n"
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True)\n"
        "kind, title, init, name = sys.argv[1], sys.argv[2], sys.argv[3] or None, sys.argv[4] or None\n"
        "if kind == 'folder':\n"
        "    p = filedialog.askdirectory(title=title, initialdir=init)\n"
        "elif kind == 'save':\n"
        "    p = filedialog.asksaveasfilename(title=title, initialdir=init, defaultextension='.safetensors',\n"
        "        filetypes=[('safetensors', '*.safetensors'), ('All files', '*.*')])\n"
        "elif kind == 'save-json':\n"
        "    p = filedialog.asksaveasfilename(title=title, initialdir=init, initialfile=name,\n"
        "        defaultextension='.json', filetypes=[('JSON', '*.json'), ('All files', '*.*')])\n"
        "else:\n"
        "    ft = {'json': [('JSON', '*.json'), ('All files', '*.*')],\n"
        "          'model': [('safetensors', '*.safetensors'), ('All files', '*.*')],\n"
        "          'exe': [('Programs', '*.exe'), ('All files', '*.*')]}.get(kind, [('All files', '*.*')])\n"
        "    p = filedialog.askopenfilename(title=title, initialdir=init, filetypes=ft)\n"
        "sys.stdout.write(p or '')\n"
    )
    init, name = initial or "", ""
    if kind == "save-json" and init and not Path(init).is_absolute():  # just a name: the user's own folder
        init, name = str(Path.home() / "Documents"), Path(init).name
    elif kind == "save-json" and init and not Path(init).is_dir():  # a suggested file: its folder and its name
        init, name = str(Path(init).parent), Path(init).name
    init = init if init and Path(init).exists() else ""
    if init and Path(init).is_file():
        init = str(Path(init).parent)
    python = sys.executable
    if os.name == "nt" and python.lower().endswith("pythonw.exe"):
        python = python[:-5] + ".exe"  # pythonw has no stdout to read the answer from
    kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    # UTF-8 both ways: a pipe has the Windows code page otherwise, which has no letter for many folder names.
    r = subprocess.run([python, "-c", script, kind, title, init, name], capture_output=True, encoding="utf-8",
                       errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"), timeout=600, **kwargs)
    if r.returncode != 0:
        raise RuntimeError("the file dialog could not open: " + (r.stderr.strip().splitlines() or ["no tkinter"])[-1])
    return r.stdout.strip() or None


def open_path(path: str) -> None:
    p = Path(path)
    if not p.exists():
        raise ValueError(f"not found: {path}")
    if os.name == "nt":
        if p.is_file():
            subprocess.Popen(["explorer", "/select,", str(p)])
        else:
            os.startfile(str(p))  # noqa: S606 - a folder the user asked to open
    else:
        subprocess.Popen(["xdg-open", str(p if p.is_dir() else p.parent)])


def secrets_state() -> dict:
    """Where each key comes from ("environment", ".env" or "launcher"), or False: never a value."""
    from mqo.config import secret_sources

    return {k: (src if value else False) for k, (value, src) in secret_sources().items()}


# --- the HTTP server ---------------------------------------------------------------------------------------------

class App:
    def __init__(self, port: int, data: Path):
        self.data = data
        self.port = port
        self.token = secrets.token_urlsafe(24)
        self.manager = JobManager(data, entry=os.environ.get("MQO_APP_ENTRY") or "mqo.cli:main")  # tests swap in a fake
        self.guide = Guide(self.manager, data)
        self.last_request = time.monotonic()
        self.httpd: ThreadingHTTPServer | None = None

    def allowed_hosts(self) -> set[str]:
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    def vast_view(self) -> dict:
        from . import vastacct

        out: dict = {"instances": [], "balance": None, "error": None}
        try:
            out["instances"] = vastacct.instances()
        except vastacct.VastAccountError as e:
            out["error"] = str(e)
            self.guide.account_seen(None, out["error"])
        else:
            self.guide.account_seen(out["instances"], None)  # New job then checks against this look
            try:
                out["balance"] = vastacct.balance()
            except vastacct.VastAccountError as e:
                out["error"] = str(e)
        by_label, picked = {}, {}
        claimed = self.manager.claimed_instances()
        for rec in self.manager.list():  # newest first
            job = {"id": rec["id"], "name": rec["name"], "status": rec["status"]}
            label = rec["progress"].get("label")
            if label:
                by_label[label] = job
            own = rec.get("own_instance")  # the user's own instance, picked for this job
            if own and (own not in picked or rec["status"] in jobs_mod.ACTIVE):
                picked[own] = job
        for inst in out["instances"]:
            inst["job"] = by_label.get(inst.get("label"))
            inst["ours"] = str(inst.get("label") or "").startswith("mqo-")
            inst["picked"] = picked.get(inst.get("id"))
            inst["why_not"] = instance_refusal(inst, claimed)  # why New job cannot use it, or None
        return out


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "RulZ-MQO"

        def log_message(self, fmt, *args):  # quiet: the console is hidden anyway
            pass

        # helpers
        def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, status: int = 200) -> None:
            self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _error(self, status: int, message: str) -> None:
            self._json({"error": message}, status)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            limit = (SAVE_LIMIT * 2 if self.path.startswith("/api/savefile")
                     else GUIDE_LIMIT if self.path.startswith("/api/guide/") else 1_000_000)
            if n < 0 or n > limit:
                raise ValueError("request too large")
            raw = self.rfile.read(n) if n else b"{}"
            data = json.loads(raw or b"{}")
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")
            return data

        def _guard(self, api: bool) -> bool:
            if self.headers.get("Host") not in app.allowed_hosts():
                self._error(HTTPStatus.FORBIDDEN, "wrong host")
                return False
            if api:
                given = (self.headers.get("X-RulZ-Token") or "").encode("utf-8", "replace")
                if not secrets.compare_digest(given, app.token.encode()):
                    self._error(HTTPStatus.FORBIDDEN, "missing or wrong token: open the app again from its shortcut")
                    return False
                origin = self.headers.get("Origin")
                if origin and urllib.parse.urlsplit(origin).netloc not in app.allowed_hosts():
                    self._error(HTTPStatus.FORBIDDEN, "wrong origin")
                    return False
            app.last_request = time.monotonic()
            return True

        # routes
        def do_GET(self):  # noqa: N802
            url = urllib.parse.urlsplit(self.path)
            if url.path == "/api/ping":  # no token: only says the server is up, for a second launch
                if self._guard(False):
                    self._json({"app": APP_NAME, "pid": os.getpid(), "version": __version__})
                return
            api = url.path.startswith("/api/")
            if not self._guard(api):
                return
            try:
                if not api:
                    return self._static(url.path)
                q = urllib.parse.parse_qs(url.query)
                if url.path == "/api/state":
                    m = app.manager
                    return self._json({
                        "app": APP_NAME, "version": __version__, "disk_version": disk_version(),
                        "jobs": m.list(), "settings": m.settings, "secrets": secrets_state(),
                        "job_files": find_job_files(m), "project": str(PROJECT), "data": str(app.data),
                    })
                if url.path.startswith("/api/jobs/"):
                    job_id = url.path.split("/")[3]
                    offset = int((q.get("offset") or ["-1"])[0])
                    return self._json(app.manager.detail(job_id, offset))
                if url.path == "/api/vast":
                    return self._json(app.vast_view())
                if url.path == "/api/file":
                    body, ctype = read_user_file((q.get("path") or [""])[0])
                    return self._send(200, body, ctype)
                if url.path == "/api/jobfile":
                    p = Path((q.get("path") or [""])[0])
                    job = read_json(p)
                    if not isinstance(job, dict):
                        return self._error(400, f"cannot read {p}")
                    return self._json({"path": str(p), "job": job,
                                       "run_dir": str(jobs_mod.run_dir_for(job, p.resolve()))})
                return self._error(404, "not found")
            except KeyError:
                return self._error(404, "no such job")
            except (ValueError, OSError) as e:
                return self._error(400, str(e))

        def do_POST(self):  # noqa: N802
            url = urllib.parse.urlsplit(self.path)
            if not self._guard(True):
                return
            try:
                body = self._body()
                parts = url.path.strip("/").split("/")
                m = app.manager
                if url.path == "/api/jobs":
                    command, args, job_file = build_command(body, app.data)
                    rev = body.get("rev")
                    return self._json(m.submit(command, args, job_file=job_file, rev=None if rev is None else str(rev),
                                               rent_ok=body.get("rent_ok") is True))
                if len(parts) == 3 and parts[:2] == ["api", "guide"] and parts[2] in GUIDE_ROUTES:
                    return self._guide(parts[2], body)
                if len(parts) == 4 and parts[:2] == ["api", "jobs"]:
                    job_id, action = parts[2], parts[3]
                    if action == "stop":
                        return self._json(m.stop(job_id))
                    if action == "kill":
                        return self._json(m.kill(job_id))
                    if action == "retry":
                        return self._json(m.retry(job_id, rent_ok=body.get("rent_ok") is True))
                    if action == "remove":
                        m.remove(job_id)
                        return self._json({"ok": True})
                if len(parts) == 4 and parts[:2] == ["api", "vast"] and parts[3] == "destroy":
                    from . import vastacct

                    vastacct.destroy(int(parts[2]))
                    return self._json({"ok": True})
                if url.path == "/api/settings":
                    return self._json(m.update_settings(body))
                if url.path == "/api/browse":
                    return self._json({"path": browse(str(body.get("kind") or "file"),
                                                      str(body.get("title") or "Choose a file"),
                                                      body.get("initial"))})
                if url.path == "/api/open":
                    open_path(str(body.get("path") or ""))
                    return self._json({"ok": True})
                if url.path == "/api/savefile":
                    return self._json(save_json_file(str(body.get("path") or ""), body.get("text"),
                                                     body.get("overwrite") is True, app.data))
                if url.path == "/api/restart":  # the new files' own launch tells this server to quit
                    spawn_launch(app.port)
                    return self._json({"ok": True})
                if url.path == "/api/quit":
                    self._json({"ok": True, "running": m.active()})
                    threading.Thread(target=app.httpd.shutdown, daemon=True).start()
                    return None
                return self._error(404, "not found")
            except KeyError:
                return self._error(404, "no such job")
            except Conflict as e:
                return self._json({"error": str(e), "code": e.code, **e.extra}, 409)
            except FileExistsError as e:
                return self._json({"error": "the file exists", "exists": str(e)}, 409)
            except subprocess.TimeoutExpired:
                return self._error(408, "the dialog was open too long")
            except (ValueError, OSError, RuntimeError) as e:
                return self._error(400, str(e))

        def _guide(self, route: str, body: dict) -> None:
            try:
                out = getattr(app.guide, route)(body)
            except Conflict:
                raise
            except (ValueError, OSError) as e:
                return self._error(400, str(e))
            except Exception as e:  # noqa: BLE001 - a job file may hold any kind of value
                return self._error(400, f"the job could not be read: {type(e).__name__}: {e}")
            return self._json(out)

        def _static(self, path: str) -> None:
            if path == "/tools":
                if not DASHBOARD.is_file():
                    return self._error(404, "the tools page (dashboard/index.html) is missing from the program folder")
                return self._send(200, tools_page(), "text/html; charset=utf-8", {
                    "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; "
                                               "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
                                               "connect-src 'self'; frame-ancestors 'self'"})
            if path in ("", "/"):
                html = (STATIC / "index.html").read_text(encoding="utf-8")
                return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8", {
                    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                                               "script-src 'self' 'unsafe-inline'; frame-ancestors 'none'"})
            rel = urllib.parse.unquote(path.lstrip("/"))
            target = (STATIC / rel).resolve()
            if STATIC.resolve() not in target.parents or not target.is_file():
                return self._error(404, "not found")
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            return self._send(200, target.read_bytes(), ctype)

    return Handler


def _idle_watch(app: App) -> None:
    while True:
        time.sleep(30)
        if time.monotonic() - app.last_request > IDLE_EXIT_S and app.manager.active() == 0:
            app.httpd.shutdown()
            return


class _Server(ThreadingHTTPServer):
    # SO_REUSEADDR (the http.server default) lets a second server bind a port that is already listening on Windows;
    # SO_EXCLUSIVEADDRUSE also keeps another program from binding it over this one.
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self):
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def _instance_lock(data: Path):
    """An open file locked for as long as this server runs, so two servers never share one data folder (and its
    jobs). None when another server holds it."""
    f = open(data / "server.lock", "a+b")
    try:
        if os.name == "nt":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def serve(port: int = DEFAULT_PORT, *, open_window: bool = True, data: Path | None = None) -> int:
    data = Path(data or data_dir())
    data.mkdir(parents=True, exist_ok=True)
    lock = _instance_lock(data)
    if lock is None:
        print(f"{APP_NAME} is already running from {data}", file=sys.stderr)
        return 1
    httpd = None
    for candidate in [port] + list(range(port + 1, port + 20)):
        try:
            httpd = _Server(("127.0.0.1", candidate), BaseHTTPRequestHandler)
            port = candidate
            break
        except OSError:
            continue
    if httpd is None:
        raise RuntimeError(f"no free port from {port}")
    app = App(port, data)
    httpd.RequestHandlerClass = make_handler(app)
    httpd.daemon_threads = True
    app.httpd = httpd
    write_json(data / "server.json", {"port": port, "pid": os.getpid(), "started": time.time(), "token": app.token})
    app.manager.start()
    threading.Thread(target=_idle_watch, args=(app,), daemon=True).start()
    url = f"http://127.0.0.1:{port}/#t={app.token}"
    print(f"{APP_NAME}: http://127.0.0.1:{port}/", flush=True)
    if open_window:
        open_app_window(url, data)
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        app.manager.close()
        httpd.server_close()
        info = read_json(data / "server.json", {}) or {}
        if info.get("pid") == os.getpid():
            try:
                (data / "server.json").unlink()
            except OSError:
                pass
        lock.close()
    return 0


# --- windows and the launcher ------------------------------------------------------------------------------------

def _edge() -> str | None:
    if os.name != "nt":
        return None
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")):
        if base:
            p = Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            if p.is_file():
                return str(p)
    return shutil.which("msedge")


def background_mode(environ=None) -> bool:
    """RULZ_BACKGROUND is 1, true, yes or on (any case): a coding agent started the app to test it, so no window opens."""
    env = os.environ if environ is None else environ
    return str(env.get("RULZ_BACKGROUND", "")).strip().lower() in ("1", "true", "yes", "on")


def open_app_window(url: str, data: Path) -> None:
    if background_mode():  # nothing may pop up in front of the user's work; the server runs as usual
        return
    edge = _edge()
    if edge:
        try:
            subprocess.Popen([edge, f"--app={url}", f"--user-data-dir={data / 'window'}", "--window-size=1440,920",
                              "--no-first-run", "--no-default-browser-check"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except OSError:
            pass
    import webbrowser

    webbrowser.open(url)


def _running(data: Path) -> dict | None:
    """The server that runs on this data folder: its port, pid, token and version ("" before 0.7.1)."""
    info = read_json(data / "server.json", {}) or {}
    port = info.get("port")
    if not port or not jobs_mod.pid_alive(info.get("pid")):
        return None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ping", timeout=2) as r:
            ping = json.loads(r.read())
    except (OSError, ValueError):
        return None
    if ping.get("app") != APP_NAME or not info.get("token"):
        return None
    return {"port": port, "pid": info["pid"], "token": info["token"], "version": str(ping.get("version") or "")}


def running_server(data: Path) -> str | None:
    s = _running(data)
    return f"http://127.0.0.1:{s['port']}/#t={s['token']}" if s else None


def quit_server(server: dict, wait_s: float = QUIT_WAIT_S) -> bool:
    """Ask a running server to quit, as the power button does, and wait until it is gone. Its jobs carry on.
    False: it refused and goes on. TimeoutError: it is quitting, but not gone after `wait_s`."""
    req = urllib.request.Request(f"http://127.0.0.1:{server['port']}/api/quit", data=b"{}", method="POST",
                                 headers={"X-RulZ-Token": server["token"], "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            r.read()
    except urllib.error.HTTPError:
        return False
    except OSError:  # it may have quit before it answered
        pass
    end = time.monotonic() + wait_s
    while jobs_mod.pid_alive(server["pid"]):
        if time.monotonic() > end:
            raise TimeoutError("the earlier version is still quitting")
        time.sleep(0.2)
    return True


def spawn_launch(port: int) -> None:
    """Open the app again from the files on disk, in a process of its own that outlives this server."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    extra = ({"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
             else {"start_new_session": True})
    subprocess.Popen([sys.executable, "-m", "mqo", "app", "--port", str(port)], cwd=str(PROJECT), env=env,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **extra)


def launch(port: int = DEFAULT_PORT, *, open_window: bool = True) -> int:
    """Open the app: reuse a running server of this version, else start one in the background (Windows) and open its
    window. A server of another version quits first; the new one takes its port, where the page kept its edits."""
    data = data_dir()
    data.mkdir(parents=True, exist_ok=True)
    old = _running(data)
    if old and old["version"] != __version__:
        print(f"{APP_NAME} was updated: restarting it")
        try:
            gone = quit_server(old)
        except TimeoutError:  # never open a window on a server that is about to go
            print("The earlier version is still finishing its vast.ai checks. Open the app again in a minute.",
                  file=sys.stderr)
            return 1
        if gone:
            if port == DEFAULT_PORT:
                port = old["port"]
            old = None
        else:
            print("The earlier version did not quit; opening it instead.", file=sys.stderr)
    if old:
        url = f"http://127.0.0.1:{old['port']}/#t={old['token']}"
        if open_window:
            open_app_window(url, data)
        print(f"{APP_NAME} is already running: {url.split('#')[0]}")
        return 0
    if os.name != "nt":
        return serve(port, open_window=open_window, data=data)
    python = sys.executable
    if python.lower().endswith("pythonw.exe"):
        python = python[:-5] + ".exe"
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = 0  # SW_HIDE: the console exists (Stop needs it) but is never shown
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    args = [python, "-m", "mqo", "app", "--serve", "--port", str(port)] + ([] if open_window else ["--no-window"])
    with open(data / "server.log", "ab") as log:
        subprocess.Popen(args, cwd=str(PROJECT), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                         creationflags=subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_NEW_PROCESS_GROUP,
                         startupinfo=si)
    for _ in range(100):
        time.sleep(0.2)
        url = running_server(data)
        if url:
            print(f"{APP_NAME}: {url.split('#')[0]}")
            return 0
    print(f"{APP_NAME} did not start; see {data / 'server.log'}", file=sys.stderr)
    return 1
