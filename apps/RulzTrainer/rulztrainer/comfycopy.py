"""Copy a trained LoRA into a ComfyUI models/loras folder (the WebUI's Copy to ComfyUI button).

Standard library only, so every function can be tested without a page. ComfyUI in WSL is reached as
\\\\wsl.localhost\\<distro>\\...; the RulZ ComfyUI Launcher's config names those folders, and detect() finds the ones
that exist. The settings live in the app root's .rulz_settings.json."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable

DEFAULTS = {"version": 1, "comfy_loras": "", "comfy_subfolders": True}
CHUNK = 1 << 20  # 1 MiB


# ---- settings

def load_settings(path) -> dict:
    """The saved settings; a missing or broken file reads as the defaults."""
    out = dict(DEFAULTS)
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    if not isinstance(data, dict):
        return out
    if isinstance(data.get("comfy_loras"), str):
        out["comfy_loras"] = data["comfy_loras"]
    if isinstance(data.get("comfy_subfolders"), bool):
        out["comfy_subfolders"] = data["comfy_subfolders"]
    return out


def card_enabled(path) -> bool:
    """Is the info card written beside a copy (comfycard.py)? On unless the settings file says false."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    return not (isinstance(data, dict) and data.get("comfy_card") is False)


def save_settings(path, data: dict) -> None:
    """Write the settings whole or not at all (temporary file, then os.replace). Raises OSError on failure.
    Only this module's keys change: every other key in the file (notify, after_queue, ...) is kept; comfy_card too
    when data does not name it."""
    path = Path(path)
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        existing = {}
    payload = dict(existing) if isinstance(existing, dict) else {}
    payload.update({
        "version": 1,
        "comfy_loras": str(data.get("comfy_loras") or ""),
        "comfy_subfolders": bool(data.get("comfy_subfolders", True)),
    })
    if "comfy_card" in data:
        payload["comfy_card"] = bool(data["comfy_card"])
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()


# ---- finding ComfyUI through the RulZ ComfyUI Launcher

def resolve_default_distro(run: Callable = subprocess.run) -> str | None:
    """The name of the first distro `wsl -l -q` lists (its output is UTF-16-LE with NUL bytes). None on any error."""
    try:
        proc = run(["wsl", "-l", "-q"], capture_output=True, timeout=10, check=False)
        if getattr(proc, "returncode", 0) != 0:
            return None
        text = (proc.stdout or b"").decode("utf-16-le", errors="ignore")
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    for line in text.replace("\x00", "").splitlines():
        name = line.strip().lstrip("\ufeff").strip()
        if name:
            return name
    return None


def _unc(distro: str, linux_path: str) -> str:
    """A WSL folder as a Windows path: \\\\wsl.localhost\\<distro>\\<the Linux path with backslashes>."""
    return "\\\\wsl.localhost\\" + distro + linux_path.replace("/", "\\")


def launcher_candidates(config_path, resolve_user: Callable[[str], "str | None"]) -> list[str]:
    """The models/loras folder of each profile in the RulZ ComfyUI Launcher's config, in order, without duplicates.

    An empty distro means the default distro, an empty user means the one the caller's resolve_user finds for the
    distro. A comfy_dir starting with ~ is inside the user's home; an absolute Linux path is used as it is; a Windows
    absolute path (C:\\... or a UNC path) is used as it is too; any other path is taken from the home folder."""
    try:
        data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    profiles = data.get("profiles") if isinstance(data, dict) else None
    if not isinstance(profiles, list):
        return []
    out: list[str] = []
    for prof in profiles:
        if not isinstance(prof, dict):
            continue
        comfy_dir = str(prof.get("comfy_dir") or "~/ComfyUI").strip().rstrip("/\\") or "~/ComfyUI"
        if re.match(r"^[A-Za-z]:[\\/]", comfy_dir) or comfy_dir.startswith("\\\\"):
            folder = comfy_dir.rstrip("\\/") + "\\models\\loras"
        else:
            distro = str(prof.get("distro") or "").strip() or resolve_default_distro() or ""
            if not distro:
                continue
            if comfy_dir.startswith("/"):
                linux_dir = comfy_dir
            else:
                user = str(prof.get("user") or "").strip() or resolve_user(distro) or ""
                if not user:
                    continue
                home = f"/home/{user}"
                if comfy_dir == "~":
                    linux_dir = home
                elif comfy_dir.startswith("~/"):
                    linux_dir = home + comfy_dir[1:]
                else:
                    linux_dir = home + "/" + comfy_dir
            folder = _unc(distro, linux_dir.rstrip("/")) + "\\models\\loras"
        if folder not in out:
            out.append(folder)
    return out


def detect(config_path, resolve_user: Callable[[str], "str | None"], exists: Callable[[str], bool] = os.path.isdir
           ) -> list[str]:
    """The launcher's candidate folders that exist on this PC."""
    return [folder for folder in launcher_candidates(config_path, resolve_user) if exists(folder)]


# ---- the copy

def target_path(folder, arch: str, filename: str, subfolders: bool) -> Path:
    """folder/<arch>/<filename> with subfolders on (folder/<filename> when the family is unknown), else folder/<filename>."""
    base = Path(folder)
    if subfolders and arch:
        return base / arch / filename
    return base / filename


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def same_file(a, b) -> bool:
    """True when both files have the same size and the same SHA-256 (size is compared first, so a hash is read only
    when the sizes match)."""
    a, b = Path(a), Path(b)
    if a.stat().st_size != b.stat().st_size:
        return False
    return _digest(a) == _digest(b)


def copy_lora(src, dst, overwrite: bool = False) -> str:
    """Copy src to dst. Returns "copied", or "same" when dst already holds the same file. Raises FileExistsError when
    dst exists and differs (unless overwrite is True, which replaces it). The copy goes to dst.part first, is checked
    by size and then renamed into place; a failed copy removes its .part file."""
    src, dst = Path(src), Path(dst)
    if dst.exists():
        if same_file(src, dst):
            return "same"
        if not overwrite:
            raise FileExistsError(str(dst))
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    try:
        shutil.copyfile(src, part)
        want, got = src.stat().st_size, part.stat().st_size
        if got != want:
            raise OSError(f"The copy of {src.name} is {got} bytes, expected {want}")
        os.replace(part, dst)
    except BaseException:
        with contextlib.suppress(OSError):
            part.unlink()
        raise
    return "copied"


def free_name(dst) -> Path:
    """dst with _2, _3, ... before the extension: the first name that is neither a file nor a copy in progress."""
    dst = Path(dst)
    n = 2
    while True:
        cand = dst.with_name(f"{dst.stem}_{n}{dst.suffix}")
        if not cand.exists() and not cand.with_name(cand.name + ".part").exists():
            return cand
        n += 1


def family_note(arch: str) -> str:
    """A short note for the families ComfyUI does not load as they are saved; "" for the rest."""
    key = (arch or "").lower()
    if key == "fibo2":
        return ("ComfyUI's LoRA loader does not map FIBO 2.0 LoRAs, so use this one in diffusers "
                "(see the FIBO 2.0 section of the README).")
    if key == "pan2":
        return "PAN 2 needs a ComfyUI build with PAN 2 support; stock ComfyUI does not know the model."
    return ""
