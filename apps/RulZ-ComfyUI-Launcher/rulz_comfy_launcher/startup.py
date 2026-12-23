"""Start the launcher when the user signs in to Windows.

This module creates, removes and checks one shortcut in the user's Startup folder, and has a helper that waits
until WSL answers (right after sign-in WSL is often not ready yet). It has no Qt in it on purpose: the caller
decides the thread. The shortcut always passes ``--autostart``; whether that starts any server is a setting the
launcher reads itself.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Iterable

from .sysexe import POWERSHELL_EXE, WSL_EXE

_SHORTCUT_BASE = "RulZ ComfyUI Launcher"
_CREATE_NO_WINDOW = 0x08000000
_POWERSHELL_TIMEOUT = 15

# Fixed scripts. Every path and argument reaches them through environment variables, never through this text,
# because Windows PowerShell 5.1 strips embedded double quotes from a command line.
_CREATE_SCRIPT = (
    "$ErrorActionPreference = 'Stop'; "
    "[Console]::OutputEncoding = [Text.Encoding]::UTF8; "
    "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:RCL_LNK); "
    "$s.TargetPath = $env:RCL_TARGET; "
    "$s.Arguments = $env:RCL_ARGS; "
    "$s.WorkingDirectory = $env:RCL_DIR; "
    "$s.IconLocation = $env:RCL_TARGET + ',0'; "
    "$s.Description = 'Start RulZ ComfyUI Launcher when you sign in'; "
    "$s.Save()"
)
_READ_SCRIPT = (
    "$ErrorActionPreference = 'Stop'; "
    "[Console]::OutputEncoding = [Text.Encoding]::UTF8; "
    "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:RCL_LNK); "
    "[Console]::Out.Write($s.TargetPath + [char]10 + $s.Arguments + [char]10 + $s.WorkingDirectory)"
)


class StartupError(Exception):
    """The shortcut could not be created, removed or read. The message is fit to show to the user."""


def startup_folder() -> Path:
    """The user's Startup folder (the shell's own answer, so a moved profile folder still works)."""
    try:
        from ctypes import wintypes

        class _Guid(ctypes.Structure):
            _fields_ = [
                ("Data1", wintypes.DWORD),
                ("Data2", wintypes.WORD),
                ("Data3", wintypes.WORD),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        # FOLDERID_Startup = {B97D20BB-F46A-4C97-BA10-5E3608430854}
        guid = _Guid(
            0xB97D20BB, 0xF46A, 0x4C97,
            (ctypes.c_ubyte * 8)(0xBA, 0x10, 0x5E, 0x36, 0x08, 0x43, 0x08, 0x54),
        )
        out = ctypes.c_wchar_p()
        shell32 = ctypes.windll.shell32  # type: ignore[attr-defined]
        ole32 = ctypes.windll.ole32  # type: ignore[attr-defined]
        shell32.SHGetKnownFolderPath.argtypes = [
            ctypes.c_void_p, wintypes.DWORD, wintypes.HANDLE, ctypes.POINTER(ctypes.c_wchar_p)
        ]
        shell32.SHGetKnownFolderPath.restype = ctypes.c_long
        result = shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(out))
        try:
            if result == 0 and out.value:
                return Path(out.value)
        finally:
            ole32.CoTaskMemFree(out)
    except Exception:
        pass
    appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def _is_default(config_path: Path, default_config: Path) -> bool:
    return os.path.normcase(os.path.normpath(str(config_path))) == os.path.normcase(
        os.path.normpath(str(default_config))
    )


def shortcut_name(config_path: Path, default_config: Path) -> str:
    """File name of the shortcut. A launcher with its own ``--config`` gets its own name, so two do not clash."""
    if _is_default(config_path, default_config):
        return f"{_SHORTCUT_BASE}.lnk"
    # The same normal form as _is_default, so "C:/x/../y.json" and "c:\\y.json" name one shortcut.
    normal = os.path.normcase(os.path.normpath(str(config_path)))
    digest = hashlib.sha1(normal.encode("utf-8")).hexdigest()[:8]
    return f"{_SHORTCUT_BASE} ({digest}).lnk"


def launch_target() -> tuple[str, list[str], str]:
    """(program, base arguments, working folder) that start this launcher."""
    if getattr(sys, "frozen", False):
        exe = Path(sys.executable)
        return str(exe), [], str(exe.parent)
    app_folder = Path(__file__).resolve().parent.parent
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    program = pythonw if pythonw.is_file() else Path(sys.executable)
    return str(program), [str(app_folder / "main.pyw")], str(app_folder)


def shortcut_args(config_path: Path, default_config: Path) -> list[str]:
    """Arguments of the shortcut: always ``--minimized --autostart``, and ``--config`` when not the default."""
    _program, base, _folder = launch_target()
    args = [*base, "--minimized", "--autostart"]
    if not _is_default(config_path, default_config):
        args += ["--config", str(config_path)]
    return args


def _lnk_path(config_path: Path, default_config: Path) -> Path:
    return startup_folder() / shortcut_name(config_path, default_config)


def _run_powershell(script: str, env_extra: dict[str, str]) -> str:
    env = os.environ.copy()
    env.update(env_extra)
    try:
        done = subprocess.run(
            [POWERSHELL_EXE, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
            capture_output=True,
            timeout=_POWERSHELL_TIMEOUT,
            env=env,
            creationflags=_CREATE_NO_WINDOW,
        )
    except FileNotFoundError as exc:
        raise StartupError("PowerShell was not found, so the startup shortcut could not be handled.") from exc
    except subprocess.TimeoutExpired as exc:
        raise StartupError("PowerShell did not answer in time while handling the startup shortcut.") from exc
    except OSError as exc:
        raise StartupError(f"PowerShell could not be started: {exc}") from exc
    if done.returncode != 0:
        detail = (done.stderr or b"").decode("utf-8", "replace").strip()
        raise StartupError(
            "Windows refused the startup shortcut" + (f": {detail[:300]}" if detail else ".")
        )
    return (done.stdout or b"").decode("utf-8", "replace").strip()


def create_shortcut(config_path: Path, default_config: Path) -> None:
    """Create (or overwrite) the Startup shortcut. Raises StartupError with a readable message on failure."""
    program, _base, folder = launch_target()
    lnk = _lnk_path(config_path, default_config)
    try:
        lnk.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StartupError(f"The Startup folder could not be used: {exc}") from exc
    _run_powershell(
        _CREATE_SCRIPT,
        {
            "RCL_LNK": str(lnk),
            "RCL_TARGET": program,
            "RCL_ARGS": subprocess.list2cmdline(shortcut_args(config_path, default_config)),
            "RCL_DIR": folder,
        },
    )
    if not lnk.exists():
        raise StartupError("Windows did not create the startup shortcut.")


def remove_shortcut(config_path: Path, default_config: Path) -> None:
    """Delete the Startup shortcut. Nothing happens when it is not there."""
    lnk = _lnk_path(config_path, default_config)
    try:
        lnk.unlink()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise StartupError(f"The startup shortcut could not be removed: {exc}") from exc


def _norm(path: str) -> str:
    return os.path.normcase(os.path.normpath(path.strip()))


# The last shortcut read: (path, bytes of the file), what PowerShell said is in it.
_last_read: tuple[tuple[str, bytes], str] | None = None


def _read_shortcut(lnk: Path) -> str:
    """What the shortcut starts, one item per line. PowerShell takes a while to start, so it only runs again
    when the file is not the one it read last. Raises StartupError."""
    global _last_read
    try:
        key = (str(lnk), lnk.read_bytes())
    except OSError:
        key = None
    if key is not None and _last_read is not None and _last_read[0] == key:
        return _last_read[1]
    text = _run_powershell(_READ_SCRIPT, {"RCL_LNK": str(lnk)})
    if key is not None:
        _last_read = (key, text)
    return text


def shortcut_state(config_path: Path, default_config: Path) -> str:
    """"off" (no shortcut), "on" (it is exactly the shortcut ``create_shortcut`` writes: same program,
    arguments and working folder) or "other" (anything else: ticking rewrites it, unticking never deletes it)."""
    lnk = _lnk_path(config_path, default_config)
    if not lnk.exists():
        return "off"
    try:
        text = _read_shortcut(lnk)
    except StartupError:
        return "other"
    parts = text.replace("\r\n", "\n").split("\n")
    if len(parts) != 3:
        return "other"
    target, arguments, folder = (part.strip() for part in parts)
    program, _base, work_dir = launch_target()
    wanted_args = subprocess.list2cmdline(shortcut_args(config_path, default_config))
    if (target and _norm(target) == _norm(program) and arguments == wanted_args
            and folder and _norm(folder) == _norm(work_dir)):
        return "on"
    return "other"


def wait_for_wsl(
    timeout_seconds: float = 120,
    run: Callable[..., "subprocess.CompletedProcess"] = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    distros: Iterable[str] = ("",),
) -> bool:
    """Wait until ``wsl.exe [-d <distro>] -e true`` succeeds for every distro in ``distros`` ("" is the
    default one); True when all answered, False when the time ran out first (then nothing is started: a
    start that is not certain to work is not made at sign-in).

    This blocks (up to the timeout, plus at most one try of up to 30 s that began before it), so call it off
    the GUI thread, for example from a ``QThread`` or ``QThreadPool`` worker, and hand the result back with a
    signal. No try is begun once the time is up.
    """
    waiting = list(dict.fromkeys(d.strip() for d in distros)) or [""]
    deadline = clock() + timeout_seconds
    while True:
        for distro in list(waiting):
            if clock() >= deadline:
                return False
            args = [WSL_EXE, *(["-d", distro] if distro else []), "-e", "true"]
            try:
                done = run(args, capture_output=True, timeout=30, creationflags=_CREATE_NO_WINDOW)
                if done.returncode == 0:
                    waiting.remove(distro)
            except (OSError, subprocess.SubprocessError):
                pass
        if not waiting:
            return True
        if clock() >= deadline:
            return False
        sleep(min(3.0, max(0.0, deadline - clock())))
