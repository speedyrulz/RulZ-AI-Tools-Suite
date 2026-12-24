"""What starting a ComfyUI that is installed on Windows itself needs: its Python, its environment, the GPU
numbers, and the same start checks the WSL launch script makes (command.build_launch_script).

Two kinds of install are supported: a folder with a virtual environment (``venv`` or ``.venv``), and the
official portable build (``ComfyUI_windows_portable\\ComfyUI`` with ``python_embeded`` beside it).

No Qt imports here, so this module can be unit-tested on its own. wininstance.py runs what ``plan_start``
returns; every check that touches the system goes through a function that tests replace.
"""
from __future__ import annotations

import ntpath
import os
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping

from .command import (_ENV_NAME, EXIT_NO_FOLDER, EXIT_NO_GPU, EXIT_NO_MAIN, EXIT_NO_PYTHON, EXIT_NO_SMI,
                      EXIT_PORT_BUSY, _probe_host, head_args, tail_args)
from .model import GPU_LEAST, GPU_SELECT, Profile
from .options import Catalog

CREATE_NO_WINDOW = 0x08000000

# Where an install keeps its Python, in the order they are tried (relative to the ComfyUI folder).
VENV_PYTHONS = (("venv", "Scripts", "python.exe"), (".venv", "Scripts", "python.exe"))
PORTABLE_PYTHON = ("..", "python_embeded", "python.exe")

# Variables the launcher's own process may carry that must not reach ComfyUI's Python: a frozen launcher
# (PyInstaller) and Qt set some of these for themselves.
_SCRUB_NAMES = {"PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONEXECUTABLE", "_MEIPASS", "_MEIPASS2"}
_SCRUB_PREFIXES = ("_PYI_", "PYINSTALLER_", "QT_", "QML", "QTWEBENGINE")


def windows_folder(profile: Profile) -> str:
    """The configuration's ComfyUI folder as a Windows path (surrounding quotes from a paste removed)."""
    return profile.comfy_dir.strip().strip('"').strip()


@dataclass(frozen=True)
class PythonChoice:
    path: str = ""             # the interpreter, a full path; "" = not found
    embedded: bool = False     # the portable build's embedded Python: started with -s
    looked: tuple[str, ...] = ()   # every place looked at, for the error message

    @property
    def found(self) -> bool:
        return bool(self.path)


def _norm(path: str) -> str:
    return ntpath.normpath(path)


def is_embedded(python: str, listdir: Callable[[str], Iterable[str]] = os.listdir) -> bool:
    """Whether ``python`` is an embedded Python (the portable build's ``python_embeded``): its folder holds a
    ``python*._pth`` file, or is named python_embeded."""
    folder = ntpath.dirname(python)
    if ntpath.basename(folder).lower() in ("python_embeded", "python_embedded"):
        return True
    try:
        return any(name.lower().startswith("python") and name.lower().endswith("._pth") for name in listdir(folder))
    except OSError:
        return False


def find_python(comfy_dir: str, override: str = "", isfile: Callable[[str], bool] = os.path.isfile,
                listdir: Callable[[str], Iterable[str]] = os.listdir) -> PythonChoice:
    """The Python that runs ComfyUI from ``comfy_dir``.

    ``override`` (the configuration's python field): a full path, or a path inside the ComfyUI folder; it is
    used as given and nothing else is tried. Empty: ``venv\\Scripts\\python.exe``, then
    ``.venv\\Scripts\\python.exe`` in the folder, then the portable build's ``..\\python_embeded\\python.exe``.
    """
    folder = comfy_dir.strip().strip('"').strip()
    override = override.strip().strip('"').strip()
    if override:
        path = _norm(override if ntpath.isabs(override) or not folder else ntpath.join(folder, override))
        if isfile(path):
            return PythonChoice(path, is_embedded(path, listdir), (path,))
        return PythonChoice("", False, (path,))
    if not folder:
        return PythonChoice()
    looked = []
    for parts in VENV_PYTHONS:
        path = _norm(ntpath.join(folder, *parts))
        looked.append(path)
        if isfile(path):
            return PythonChoice(path, is_embedded(path, listdir), tuple(looked))
    path = _norm(ntpath.join(folder, *PORTABLE_PYTHON))
    looked.append(path)
    if isfile(path):
        return PythonChoice(path, True, tuple(looked))
    return PythonChoice("", False, tuple(looked))


def python_for(profile: Profile, isfile: Callable[[str], bool] = os.path.isfile) -> PythonChoice:
    return find_python(windows_folder(profile), profile.python, isfile)


def on_network_share(profile: Profile) -> bool:
    """Whether the ComfyUI folder or the Python is a network path (\\\\server\\share\\...). The window does not
    look for files there while the user types: an unreachable share can take many seconds to answer."""
    return any(text.strip().strip('"').startswith(("\\\\", "//")) for text in (profile.comfy_dir, profile.python))


def python_missing_text(choice: PythonChoice, override: str) -> str:
    if override.strip():
        return f"Python was not found: {choice.looked[0] if choice.looked else override.strip()}"
    if not choice.looked:
        return "Python was not found (no ComfyUI folder is set)."
    return "Python was not found. Looked for " + ", ".join(choice.looked) + "."


def python_args(choice: PythonChoice) -> list[str]:
    """The interpreter and its own flags: ``-s`` keeps the user's site-packages out of an embedded Python."""
    return [choice.path, *(["-s"] if choice.embedded else [])]


def _bundle_dir() -> str:
    """The frozen launcher's own folder (PyInstaller's ``sys._MEIPASS``), or "" when run from source."""
    return str(getattr(sys, "_MEIPASS", "") or "") if getattr(sys, "frozen", False) else ""


def _without_bundle(path_value: str, bundle: str) -> str:
    """``PATH`` without the folders inside the frozen launcher (its run-time hooks may add some)."""
    root = ntpath.normcase(ntpath.normpath(bundle))
    kept = []
    for part in path_value.split(";"):
        folder = ntpath.normcase(ntpath.normpath(part.strip().strip('"'))) if part.strip() else ""
        if folder and (folder == root or folder.startswith(root.rstrip("\\") + "\\")):
            continue
        kept.append(part)
    return ";".join(kept)


def scrubbed_environment(base: Mapping[str, str], bundle_dir: str | None = None) -> dict[str, str]:
    """``base`` without the variables of a frozen launcher and of Qt, and without the launcher's own folders
    on ``PATH``: what a program the launcher starts should get. ``bundle_dir``: the frozen launcher's folder;
    None finds it."""
    bundle = _bundle_dir() if bundle_dir is None else bundle_dir
    env: dict[str, str] = {}
    for name, value in base.items():
        upper = name.upper()
        if upper in _SCRUB_NAMES or upper.startswith(_SCRUB_PREFIXES):
            continue
        if upper == "PATH" and bundle:
            value = _without_bundle(value, bundle)
        env[name] = value
    return env


def child_environment(base: Mapping[str, str], pairs: Iterable[Iterable[str]] = (),
                      bundle_dir: str | None = None) -> dict[str, str]:
    """ComfyUI's environment: the launcher's own, without the variables of a frozen launcher and of Qt (and
    without the launcher's own folders on ``PATH``), with UTF-8 unbuffered output, then the configuration's
    variables from top to bottom. Values are used as typed (``%NAME%`` and ``$NAME`` are not replaced). Windows
    names do not depend on case, so a configuration's ``Path`` replaces the inherited ``PATH``.
    ``bundle_dir``: the frozen launcher's folder; None finds it."""
    env = scrubbed_environment(base, bundle_dir)
    _set(env, "PYTHONIOENCODING", "utf-8")
    _set(env, "PYTHONUNBUFFERED", "1")
    for pair in pairs:
        name, value = list(pair)
        name = name.strip()
        # The same rows the WSL script uses: a valid name and a single-line value.
        if _ENV_NAME.match(name) and "\n" not in value and "\r" not in value:
            _set(env, name, value)
    return env


def _set(env: dict[str, str], name: str, value: str) -> None:
    for old in [k for k in env if k.upper() == name.upper()]:
        del env[old]
    env[name] = value


def parse_gpu_map(text: str) -> dict[str, tuple[int, str]]:
    """``nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader`` output: uuid -> (index, name)."""
    found: dict[str, tuple[int, str]] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",", 2)]
        if len(parts) < 3 or not parts[1].startswith("GPU-"):
            continue
        try:
            found[parts[1]] = (int(parts[0]), parts[2])
        except ValueError:
            continue
    return found


def query_gpus(timeout_seconds: float = 15.0) -> tuple[bool, str]:
    """(True, nvidia-smi's output) or (False, why it failed), from the Windows nvidia-smi."""
    from .gpus import find_nvidia_smi   # gpus.py needs Qt; keep this module importable without it
    exe = find_nvidia_smi()
    if not exe:
        return False, "nvidia-smi was not found"
    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = CREATE_NO_WINDOW
    try:
        done = subprocess.run([exe, "--query-gpu=index,uuid,name", "--format=csv,noheader"],
                              capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout_seconds, **kwargs)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return False, str(exc)
    text = done.stdout.decode("utf-8", errors="replace")
    if done.returncode != 0:
        return False, (text + done.stderr.decode("utf-8", errors="replace")).strip() or f"exit code {done.returncode}"
    return True, text


def port_in_use(host: str, port: int, timeout: float | None = None) -> bool:
    """Whether something accepts a connection on host:port (the bash script's /dev/tcp test).

    Windows tries a refused connection again for about 2 seconds, so a free port costs the whole timeout. This PC
    itself answers at once, so there half a second is enough."""
    if timeout is None:
        timeout = 0.5 if host in ("127.0.0.1", "::1", "localhost") else 2.0
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except (OSError, ValueError):
        return False


@dataclass
class LaunchPlan:
    """What a Windows start does. ``lines`` are the launcher's lines for the log (without the prefix), in
    order; when ``exit_code`` is not 0 a start check failed, the last line says which, and nothing starts."""
    lines: list[str] = field(default_factory=list)
    exit_code: int = 0
    argv: list[str] = field(default_factory=list)
    cwd: str = ""
    env: dict[str, str] = field(default_factory=dict)


def plan_start(profile: Profile, catalog: Catalog, base_env: Mapping[str, str], *,
               isdir: Callable[[str], bool] = os.path.isdir,
               isfile: Callable[[str], bool] = os.path.isfile,
               listdir: Callable[[str], Iterable[str]] = os.listdir,
               port_busy: Callable[[str, int], bool] = port_in_use,
               gpu_query: Callable[[], tuple[bool, str]] = query_gpus) -> LaunchPlan:
    """The same checks, in the same order and with the same exit codes, as the WSL launch script: the
    folder, main.py, the port, the GPUs, Python. Blocks for the port test and nvidia-smi (run it off the GUI
    thread)."""
    plan = LaunchPlan()

    def fail(message: str, code: int) -> LaunchPlan:
        plan.lines.append("ERROR: " + message)
        plan.exit_code = code
        return plan

    folder = windows_folder(profile)
    if not folder or not isdir(folder):
        return fail(f"the ComfyUI folder was not found: {folder}", EXIT_NO_FOLDER)
    folder = ntpath.normpath(folder)
    if not isfile(ntpath.join(folder, "main.py")):
        return fail(f"there is no main.py in {folder}", EXIT_NO_MAIN)
    port = int(profile.port)
    if port_busy(_probe_host(profile), port):
        return fail(f"port {port} is already in use. Another ComfyUI may be running on it.", EXIT_PORT_BUSY)

    env = child_environment(base_env, profile.env)

    gpu_args: list[str] = []
    if profile.gpu_mode == GPU_LEAST:
        plan.lines.append('No card was picked for "Least used GPU", so ComfyUI sees every card.')
    if profile.gpu_mode == GPU_SELECT and profile.gpus:
        _set(env, "CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        ok, text = gpu_query()
        if not ok:
            return fail(f"nvidia-smi failed: {text.strip()}", EXIT_NO_SMI)
        mapping = parse_gpu_map(text)
        ids = []
        for ref in profile.gpus:
            if ref.uuid not in mapping:
                return fail(f"GPU {ref.uuid} was not found.", EXIT_NO_GPU)
            index, name = mapping[ref.uuid]
            plan.lines.append(f"GPU {index} (PCI bus order): {name}")
            ids.append(str(index))
        gpu_args = ["--cuda-device", ",".join(ids)]

    choice = find_python(folder, profile.python, isfile, listdir)
    if not choice.found:
        return fail(python_missing_text(choice, profile.python), EXIT_NO_PYTHON)

    args = [*head_args(profile), *gpu_args, *tail_args(profile, catalog)]
    plan.lines.append("command: " + subprocess.list2cmdline([choice.path, "main.py", *args]))
    plan.argv = [*python_args(choice), "-u", "main.py", *args]
    plan.cwd = folder
    plan.env = env
    return plan


def introspection_command(profile: Profile, isfile: Callable[[str], bool] = os.path.isfile
                          ) -> tuple[list[str], str] | None:
    """(program and arguments, working folder) that run the option-introspection script (sent on stdin) in
    this install's Python, or None when no Python is found."""
    choice = python_for(profile, isfile)
    if not choice.found:
        return None
    folder = ntpath.normpath(windows_folder(profile))
    return [*python_args(choice), "-", folder], folder
