"""Shared config: ComfyUI path, cache dir, cached JSON fetching."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

IS_WINDOWS = os.name == "nt"
# On Windows the suite looks for ComfyUI in C:\ai\ComfyUI first (as RulZ Model Quantization Optimizer does).
WINDOWS_COMFYUI = "C:\\ai\\ComfyUI"
DEFAULT_COMFYUI = WINDOWS_COMFYUI if IS_WINDOWS else str(Path.home() / "ComfyUI")
CACHE_DIR = Path(os.environ.get("WF2BUCKET_CACHE", Path.home() / ".cache" / "wf2bucket"))
# The RulZ ComfyUI Launcher keeps a profile per ComfyUI it starts inside WSL.
LAUNCHER_CONFIG = Path(os.environ.get("APPDATA") or Path.home()) / "RulZ ComfyUI Launcher" / "config.json"
_NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if IS_WINDOWS else {}


def is_comfy(path) -> bool:
    """A ComfyUI folder: it has models/ or ComfyUI's main.py."""
    p = Path(path)
    try:
        return (p / "models").is_dir() or (p / "main.py").is_file()
    except OSError:
        return False


def comfy_root(path: str) -> str:
    """The folder to read: ComfyUI_windows_portable (and other wrappers) hold ComfyUI one level down."""
    if not is_comfy(path) and is_comfy(Path(path) / "ComfyUI"):
        return str(Path(path) / "ComfyUI")
    return path


def usual_places() -> list[str]:
    """Where ComfyUI usually is on this computer, most likely first."""
    home = str(Path.home() / "ComfyUI")
    return [WINDOWS_COMFYUI, home] if IS_WINDOWS else [home]


def comfy_dir(override: str | None = None) -> str:
    """The page's field, else $COMFYUI_DIR, else the first usual place that is a ComfyUI folder, else the default."""
    chosen = override or os.environ.get("COMFYUI_DIR")
    if chosen:
        return comfy_root(chosen)
    for p in usual_places():
        if is_comfy(p):
            return p
    return DEFAULT_COMFYUI


# ---------- ComfyUI inside WSL, through the RulZ ComfyUI Launcher ----------

def wsl_default_distro(run=subprocess.run) -> str | None:
    """The first distro `wsl -l -q` lists (its output is UTF-16-LE). None on any error."""
    try:
        proc = run(["wsl.exe", "-l", "-q"], capture_output=True, timeout=10, check=False, **_NO_WINDOW)
        if proc.returncode != 0:
            return None
        text = (proc.stdout or b"").decode("utf-16-le", errors="ignore")
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    for line in text.replace("\x00", "").splitlines():
        name = line.strip().lstrip("\ufeff").strip()
        if name:
            return name
    return None


def wsl_user(distro: str, run=subprocess.run) -> str | None:
    """The default user of a WSL distro. Starts the distro when it is not running (a few seconds)."""
    try:
        proc = run(["wsl.exe", "-d", distro, "-e", "whoami"], capture_output=True, timeout=30, check=False, **_NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return None
    name = proc.stdout.decode("utf-8", errors="replace").strip() if proc.returncode == 0 else ""
    return name if re.fullmatch(r"[A-Za-z0-9._-]+", name) else None


def wsl_unc(distro: str, linux_path: str) -> str:
    """A folder inside WSL as Windows reaches it: \\\\wsl.localhost\\<distro>\\<path with backslashes>."""
    return "\\\\wsl.localhost\\" + distro + linux_path.replace("/", "\\")


def launcher_folders(config_path=LAUNCHER_CONFIG, default_distro=wsl_default_distro, user_of=wsl_user) -> list[dict]:
    """The ComfyUI folder of each RulZ ComfyUI Launcher profile, as a path Windows can open, without duplicates.

    An empty distro is the default distro and an empty user the distro's default user. A comfy_dir starting with ~ is
    in that user's home, an absolute Linux path is used as it is, and so is a Windows path (C:\\... or \\\\...)."""
    try:
        data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    profiles = data.get("profiles") if isinstance(data, dict) else None
    out: list[dict] = []
    users: dict[str, str | None] = {}
    for prof in profiles if isinstance(profiles, list) else []:
        if not isinstance(prof, dict):
            continue
        cd = str(prof.get("comfy_dir") or "~/ComfyUI").strip().rstrip("/\\") or "~/ComfyUI"
        if re.match(r"^[A-Za-z]:[\\/]", cd) or cd.startswith("\\\\"):
            path = cd
        else:
            distro = str(prof.get("distro") or "").strip() or default_distro() or ""
            if not distro:
                continue
            if cd.startswith("/"):
                linux = cd
            else:
                user = str(prof.get("user") or "").strip()
                if not user:
                    if distro not in users:
                        users[distro] = user_of(distro)
                    user = users[distro] or ""
                if not user:
                    continue
                home = f"/home/{user}" if user != "root" else "/root"
                linux = home if cd == "~" else home + cd[1:] if cd.startswith("~/") else home + "/" + cd
            path = wsl_unc(distro, linux.rstrip("/"))
        name = str(prof.get("name") or "").strip()
        if all(f["path"].lower() != path.lower() for f in out):
            out.append({"path": path, "source": f"RulZ ComfyUI Launcher: {name}" if name else "RulZ ComfyUI Launcher"})
    return out


def detect_folders(exists=is_comfy, launcher=launcher_folders) -> list[dict]:
    """Every ComfyUI folder found on this computer: the usual places, then (on Windows) the launcher's WSL folders."""
    found = [{"path": p, "source": "this PC"} for p in usual_places()]
    if IS_WINDOWS:
        found += launcher()
    out: list[dict] = []
    for f in found:
        if exists(f["path"]) and all(o["path"].lower() != f["path"].lower() for o in out):
            out.append(f)
    return out


# ---------- cached JSON ----------

def _cache_path(key: str) -> Path:
    return CACHE_DIR / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".json")


def cache_get(key: str, max_age: float = 86400):
    p = _cache_path(key)
    try:
        if time.time() - p.stat().st_mtime < max_age:
            return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return None


def cache_put(key: str, value) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(key).write_text(json.dumps(value), encoding="utf-8")
    except OSError:
        pass


def fetch_json(url: str, max_age: float = 86400, timeout: float = 30):
    """GET json with a disk cache. Returns None on any failure (callers degrade gracefully)."""
    hit = cache_get(url, max_age)
    if hit is not None:
        return hit
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "wf2bucket"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            val = json.loads(r.read().decode("utf-8"))
    except Exception:
        return None
    cache_put(url, val)
    return val
