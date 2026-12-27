"""Saved data: launch configurations ("profiles"), app settings, and the config file.

No Qt imports here, so this module can be unit-tested on its own.
"""
from __future__ import annotations

import copy
import json
import math
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, TypeVar

from .configdir import default_config_dir

CONFIG_VERSION = 1

GPU_AUTO = "auto"      # do not pass --cuda-device: ComfyUI sees every card
GPU_SELECT = "select"  # pass --cuda-device with the chosen cards
GPU_CPU = "cpu"        # pass --cpu
GPU_LEAST = "least"    # the window picks the least used allowed card at start (Profile.gpus = allowed)
GPU_MODES = (GPU_AUTO, GPU_SELECT, GPU_CPU, GPU_LEAST)

BACKEND_WSL = "wsl"            # ComfyUI inside WSL, started through wsl.exe
BACKEND_WINDOWS = "windows"    # ComfyUI installed on Windows itself (a folder with a venv, or the portable build)
BACKENDS = (BACKEND_WSL, BACKEND_WINDOWS)
WSL_DEFAULT_DIR = "~/ComfyUI"
WSL_DEFAULT_PYTHON = "venv/bin/python"

THEME_DARK = "dark"
THEME_LIGHT = "light"
THEMES = (THEME_DARK, THEME_LIGHT)

READ_TRIES = 5            # a file another program holds for a moment is read again
READ_RETRY_SECONDS = 0.2

_T = TypeVar("_T")


def try_again(use: Callable[[], _T], tries: int = READ_TRIES) -> _T:
    """What ``use()`` gives, which reads a file. When that fails (a backup or virus scanner holds the file, a
    network drive is not back yet) it is tried again for about a second; a missing file is not."""
    for left in range(tries - 1, -1, -1):
        try:
            return use()
        except FileNotFoundError:
            raise
        except OSError:
            if not left:
                raise
            time.sleep(READ_RETRY_SECONDS)
    raise AssertionError("not reached")


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


def _flag(data: dict, key: str, default: bool) -> bool:
    """A saved on/off value; anything that is not a real boolean gives the default."""
    value = data.get(key, default)
    return value if isinstance(value, bool) else default


def _clamped_int(data: dict, key: str, default: int, lo: int, hi: int) -> int:
    """A saved whole number kept inside lo..hi; a missing or wrong-type value gives the default."""
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    try:
        if not math.isfinite(value):
            return default
        return max(lo, min(hi, int(value)))
    except (OverflowError, ValueError):
        return default


def _clean_text(value):
    """Parsed JSON with half characters (a lone surrogate such as "\\ud800") replaced: they cannot be saved."""
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, list):
        return [_clean_text(v) for v in value]
    if isinstance(value, dict):
        return {_clean_text(k): _clean_text(v) for k, v in value.items()}
    return value


@dataclass
class OptionState:
    """One ComfyUI command line option as stored in a profile."""
    enabled: bool = False
    value: str = ""

    def to_dict(self) -> dict:
        return {"enabled": self.enabled, "value": self.value}

    @staticmethod
    def from_dict(data) -> "OptionState":
        if isinstance(data, bool):
            return OptionState(enabled=data)
        if not isinstance(data, dict):
            return OptionState()
        value = data.get("value", "")
        return OptionState(enabled=bool(data.get("enabled", False)),
                           value="" if value is None else str(value))


@dataclass
class GpuRef:
    """A GPU chosen in a profile. The UUID is what identifies the card; the name
    is only kept so the card can still be shown when it is not detected."""
    uuid: str
    name: str = ""

    def to_dict(self) -> dict:
        return {"uuid": self.uuid, "name": self.name}

    @staticmethod
    def from_dict(data) -> "GpuRef | None":
        if isinstance(data, str):
            return GpuRef(uuid=data) if data else None
        if isinstance(data, dict) and data.get("uuid"):
            return GpuRef(uuid=str(data["uuid"]), name=str(data.get("name") or ""))
        return None


@dataclass
class Profile:
    id: str = field(default_factory=_new_id)
    name: str = "ComfyUI"
    distro: str = ""                  # "" = the default WSL distro
    user: str = ""                    # "" = the distro's default user
    comfy_dir: str = "~/ComfyUI"
    python: str = "venv/bin/python"   # relative to comfy_dir, absolute, or a command name
    port: int = 8188
    listen: str = "127.0.0.1"
    gpu_mode: str = GPU_AUTO
    gpus: list[GpuRef] = field(default_factory=list)   # ordered: first = primary (cuda:0)
    options: dict[str, OptionState] = field(default_factory=dict)
    extra_args: str = ""
    env: list[list[str]] = field(default_factory=list)  # ordered [name, value] pairs
    pre_commands: str = ""            # bash lines run before ComfyUI starts
    auto_open: bool = False           # open the browser when the server is ready
    open_rulzflow: bool = False
    checked: bool = False             # part of the "start checked" set
    restart_on_crash: bool = False    # start again by itself when the server crashes
    restart_max_tries: int = 3        # automatic restarts allowed within the window (1..20)
    restart_window_minutes: int = 10  # length of that window in minutes (1..1440)
    log_to_file: bool = False         # also write the server output to a log file
    idle_stop_minutes: int = 0        # stop the server after this many idle minutes (0 = off, 1..1440)
    keep_running: bool = False        # the server keeps running when the launcher closes (detached.py)
    # Where ComfyUI runs. "windows": comfy_dir is a Windows folder and python is "" (found automatically) or a
    # path (full, or inside comfy_dir); distro, user, pre_commands and keep_running are not used then.
    backend: str = BACKEND_WSL

    @property
    def is_windows(self) -> bool:
        return self.backend == BACKEND_WINDOWS

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "distro": self.distro,
            "user": self.user,
            "comfy_dir": self.comfy_dir,
            "python": self.python,
            "port": self.port,
            "listen": self.listen,
            "gpu_mode": self.gpu_mode,
            "gpus": [g.to_dict() for g in self.gpus],
            "options": {k: v.to_dict() for k, v in self.options.items()
                        if v.enabled or v.value},
            "extra_args": self.extra_args,
            "env": [[k, v] for k, v in self.env],
            "pre_commands": self.pre_commands,
            "auto_open": self.auto_open,
            "open_rulzflow": self.open_rulzflow,
            "checked": self.checked,
            "restart_on_crash": self.restart_on_crash,
            "restart_max_tries": self.restart_max_tries,
            "restart_window_minutes": self.restart_window_minutes,
            "log_to_file": self.log_to_file,
            "idle_stop_minutes": self.idle_stop_minutes,
            "keep_running": self.keep_running,
            "backend": self.backend,
        }

    @staticmethod
    def from_dict(data: dict) -> "Profile":
        p = Profile()
        if not isinstance(data, dict):
            return p
        p.id = str(data.get("id") or _new_id())
        p.name = str(data.get("name") or "ComfyUI")
        backend = data.get("backend", BACKEND_WSL)
        p.backend = backend if backend in BACKENDS else BACKEND_WSL
        p.distro = str(data.get("distro") or "")
        p.user = str(data.get("user") or "")
        if p.is_windows:
            # No WSL defaults here: an empty python means "find it", an empty folder is reported by validate.
            p.comfy_dir = "" if data.get("comfy_dir") is None else str(data.get("comfy_dir"))
            p.python = "" if data.get("python") is None else str(data.get("python"))
        else:
            p.comfy_dir = str(data.get("comfy_dir") or WSL_DEFAULT_DIR)
            p.python = str(data.get("python") or WSL_DEFAULT_PYTHON)
        try:
            p.port = int(data.get("port", 8188))
        except (TypeError, ValueError, OverflowError):
            p.port = 8188
        p.listen = str(data.get("listen") or "127.0.0.1")
        mode = data.get("gpu_mode", GPU_AUTO)
        p.gpu_mode = mode if mode in GPU_MODES else GPU_AUTO
        seen = set()
        gpus = data.get("gpus")
        for raw in gpus if isinstance(gpus, list) else []:
            ref = GpuRef.from_dict(raw)
            if ref and ref.uuid not in seen:
                seen.add(ref.uuid)
                p.gpus.append(ref)
        options = data.get("options") or {}
        if isinstance(options, dict):
            for key, raw in options.items():
                p.options[str(key)] = OptionState.from_dict(raw)
        p.extra_args = str(data.get("extra_args") or "")
        env = data.get("env")
        for pair in env if isinstance(env, list) else []:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                p.env.append(["" if pair[0] is None else str(pair[0]),
                              "" if pair[1] is None else str(pair[1])])
        p.pre_commands = str(data.get("pre_commands") or "")
        p.auto_open = bool(data.get("auto_open", False))
        p.open_rulzflow = data.get("open_rulzflow") is True
        p.checked = bool(data.get("checked", False))
        p.restart_on_crash = _flag(data, "restart_on_crash", False)
        p.restart_max_tries = _clamped_int(data, "restart_max_tries", 3, 1, 20)
        p.restart_window_minutes = _clamped_int(data, "restart_window_minutes", 10, 1, 1440)
        p.log_to_file = _flag(data, "log_to_file", False)
        p.idle_stop_minutes = _clamped_int(data, "idle_stop_minutes", 0, 0, 1440)
        p.keep_running = _flag(data, "keep_running", False)
        return p

    def clone(self, name: str) -> "Profile":
        other = copy.deepcopy(self)
        other.id = _new_id()
        other.name = name
        return other

    def snapshot(self) -> "Profile":
        """An independent copy with the same id (used for a running instance)."""
        return copy.deepcopy(self)


@dataclass
class Settings:
    stagger_seconds: float = 3.0   # pause between instances when several start together
    stop_timeout: int = 10         # seconds to wait after Ctrl+C before forcing a stop
    log_max_lines: int = 5000
    last_profile: str = ""
    geometry: str = ""             # base64 of the saved window geometry
    splitter: list[int] = field(default_factory=list)
    close_to_tray: bool = False    # closing the window hides it to the tray instead of exiting
    theme: str = THEME_DARK        # "dark" (default) or "light"
    notify_ready: bool = False     # tray message when a server is ready
    notify_crash: bool = True      # tray message when a server crashes or is restarted
    notify_stopped: bool = False   # tray message when a server stops
    ram_warn_percent: int = 10     # warn when free RAM is below this share of the total (1..50)
    ram_notify: bool = False       # also send a tray message for the low-RAM warning
    notify_queue_done: bool = True   # a tray message when a queue has finished
    notify_job_failed: bool = True   # a tray message when a job fails
    log_file_max_mb: int = 20      # size of one log file before a new one is started (1..500)
    log_files_keep: int = 10       # how many log files are kept per configuration (1..100)
    control_http_enabled: bool = False   # the HTTP control service on 127.0.0.1 (off by default)
    control_http_port: int = 8799        # its port (1024..65535)
    autostart_checked: bool = False      # a start at sign-in (Startup shortcut) also starts the checked ones
    keep_awake: bool = True              # the PC does not go to sleep while a server's queue is running
    low_space_gb: int = 20               # warn when a drive a start writes to has less free (0 = off)

    def to_dict(self) -> dict:
        return {
            "stagger_seconds": self.stagger_seconds,
            "stop_timeout": self.stop_timeout,
            "log_max_lines": self.log_max_lines,
            "close_to_tray": self.close_to_tray,
            "theme": self.theme,
            "notify_ready": self.notify_ready,
            "notify_crash": self.notify_crash,
            "notify_stopped": self.notify_stopped,
            "ram_warn_percent": self.ram_warn_percent,
            "ram_notify": self.ram_notify,
            "notify_queue_done": self.notify_queue_done,
            "notify_job_failed": self.notify_job_failed,
            "log_file_max_mb": self.log_file_max_mb,
            "log_files_keep": self.log_files_keep,
            "control_http_enabled": self.control_http_enabled,
            "control_http_port": self.control_http_port,
            "autostart_checked": self.autostart_checked,
            "keep_awake": self.keep_awake,
            "low_space_gb": self.low_space_gb,
            "last_profile": self.last_profile,
            "geometry": self.geometry,
            "splitter": list(self.splitter),
        }

    @staticmethod
    def from_dict(data) -> "Settings":
        s = Settings()
        if not isinstance(data, dict):
            return s

        def number(key, default, lo, hi, cast):
            try:
                value = float(data.get(key, default))
                if not math.isfinite(value):
                    return default
                return max(lo, min(hi, cast(value)))
            except (TypeError, ValueError, OverflowError):
                return default

        s.stagger_seconds = number("stagger_seconds", 3.0, 0.0, 120.0, float)
        s.stop_timeout = number("stop_timeout", 10, 1, 300, int)
        s.log_max_lines = number("log_max_lines", 5000, 200, 200000, int)
        s.close_to_tray = data.get("close_to_tray") is True
        theme = data.get("theme")
        s.theme = theme if theme in THEMES else THEME_DARK
        s.notify_ready = _flag(data, "notify_ready", False)
        s.notify_crash = _flag(data, "notify_crash", True)
        s.notify_stopped = _flag(data, "notify_stopped", False)
        s.ram_warn_percent = _clamped_int(data, "ram_warn_percent", 10, 1, 50)
        s.ram_notify = _flag(data, "ram_notify", False)
        s.notify_queue_done = _flag(data, "notify_queue_done", True)
        s.notify_job_failed = _flag(data, "notify_job_failed", True)
        s.log_file_max_mb = _clamped_int(data, "log_file_max_mb", 20, 1, 500)
        s.log_files_keep = _clamped_int(data, "log_files_keep", 10, 1, 100)
        s.control_http_enabled = _flag(data, "control_http_enabled", False)
        s.control_http_port = _clamped_int(data, "control_http_port", 8799, 1024, 65535)
        s.autostart_checked = _flag(data, "autostart_checked", False)
        s.keep_awake = _flag(data, "keep_awake", True)
        s.low_space_gb = _clamped_int(data, "low_space_gb", 20, 0, 10000)
        s.last_profile = str(data.get("last_profile") or "")
        geometry = data.get("geometry")
        s.geometry = geometry if isinstance(geometry, str) and geometry.isascii() else ""   # base64
        splitter = data.get("splitter") or []
        if isinstance(splitter, list):
            sizes = [x for x in splitter if isinstance(x, (int, float)) and not isinstance(x, bool)
                     and not (isinstance(x, float) and not math.isfinite(x))]
            if all(0 <= x <= 100000 for x in sizes):   # Qt takes 32-bit sizes only
                s.splitter = [int(x) for x in sizes]
        return s


class ConfigStore:
    """Loads and saves the config file. Saving is atomic (write, then rename)."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else default_config_dir() / "config.json"
        self.profiles: list[Profile] = []
        self.settings = Settings()
        self.load_error: str = ""
        # Set when the unreadable config file could not be moved aside: save() must not
        # overwrite it until the move works.
        self._unsaved_backup: Path | None = None
        # Set when the config file was there but another program or a lost drive kept it from being read
        # ("unreadable"), or when there was none ("missing"). save() then never replaces a file whose
        # content was not loaded.
        self._not_loaded = ""

    # -- loading and saving -------------------------------------------------
    def load(self) -> None:
        self.profiles = []
        self.settings = Settings()
        self.load_error = ""
        self._unsaved_backup = None
        self._not_loaded = ""
        try:
            text = try_again(lambda: self.path.read_text(encoding="utf-8-sig"))   # with or without a BOM
        except FileNotFoundError:
            self._not_loaded = "missing"   # the first start, or its drive is not there yet: see save()
            self.profiles.append(Profile())
            return
        except OSError as exc:
            # Not damaged as far as anyone knows, so it stays where it is.
            self._not_loaded = "unreadable"
            self.load_error = (f"The config file could not be read ({exc}). It was left as it is, and your "
                               "configurations are not shown. Changes will not be saved. Close the launcher and "
                               "start it again once no other program uses the file.")
            self.profiles.append(Profile())
            return
        except UnicodeDecodeError as exc:
            self._set_aside(exc)
            return
        try:
            data = _clean_text(json.loads(text))
            if not isinstance(data, dict):
                raise ValueError("the file does not hold a JSON object")
            if "profiles" in data and not isinstance(data["profiles"], list):
                raise ValueError("'profiles' is not a list")
        except (ValueError, RecursionError) as exc:   # RecursionError: lists nested thousands deep
            self._set_aside(exc)
            return
        self.settings = Settings.from_dict(data.get("settings"))
        seen = set()
        for raw in data.get("profiles") or []:
            profile = Profile.from_dict(raw)
            if profile.id in seen:
                profile.id = _new_id()
            seen.add(profile.id)
            self.profiles.append(profile)
        if not self.profiles:
            self.profiles.append(Profile())

    def _set_aside(self, exc: Exception) -> None:
        """Keep the damaged file instead of overwriting it on the next save, and start with a new one."""
        backup = self.path.with_name(f"{self.path.stem}.unreadable-{int(time.time())}.json")
        try:
            os.replace(self.path, backup)
            self.load_error = (f"The config file could not be read ({exc}). "
                               f"It was kept as {backup.name} and a new one was started.")
        except OSError:
            self._unsaved_backup = backup
            self.load_error = (f"The config file could not be read ({exc}) and could not be "
                               "set aside. Changes will not be saved until the file can be "
                               "set aside.")
        self.profiles.append(Profile())

    @property
    def unreadable(self) -> bool:
        """The config file is there but could not be read, so its configurations are not known."""
        return self._not_loaded == "unreadable"

    def _refuse_to_replace(self) -> None:
        """Raise OSError when the config file is there but its content was never loaded."""
        try:
            os.stat(self.path)
        except FileNotFoundError:
            return   # nothing there to lose (a drive that is still away fails at the write)
        except OSError:
            pass     # it cannot be looked at: treat it as there
        if self._not_loaded == "missing":
            raise OSError("a config file that was not there when the launcher started is there now, so it was "
                          "not overwritten. Close the launcher and start it again to use that file")
        raise OSError("the config file could not be read when the launcher started, so it was not overwritten. "
                      "Close the launcher and start it again")

    def to_dict(self) -> dict:
        return {
            "version": CONFIG_VERSION,
            "settings": self.settings.to_dict(),
            "profiles": [p.to_dict() for p in self.profiles],
        }

    def save(self) -> None:
        if self._not_loaded:
            self._refuse_to_replace()
        if self._unsaved_backup is not None:
            try:
                if self.path.exists():
                    os.replace(self.path, self._unsaved_backup)
            except OSError as exc:
                raise OSError("the old config file could not be read or set aside, so it was "
                              f"not overwritten: {exc}") from exc
            self.load_error = (f"The old config file was kept as {self._unsaved_backup.name}.")
            self._unsaved_backup = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        text = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        with open(tmp, "w", encoding="utf-8", errors="replace", newline="\n") as handle:
            handle.write(text + "\n")
        os.replace(tmp, self.path)
        self._not_loaded = ""

    # -- profile helpers ----------------------------------------------------
    def find(self, profile_id: str) -> Profile | None:
        for profile in self.profiles:
            if profile.id == profile_id:
                return profile
        return None

    def unique_name(self, base: str) -> str:
        names = {p.name for p in self.profiles}
        if base not in names:
            return base
        n = 2
        while f"{base} ({n})" in names:
            n += 1
        return f"{base} ({n})"

    def free_port(self, start: int = 8188) -> int:
        used = {p.port for p in self.profiles}
        port = start
        while port in used and port < 65535:
            port += 1
        return port

    def add(self, profile: Profile, after: Profile | None = None) -> None:
        if after is not None and after in self.profiles:
            self.profiles.insert(self.profiles.index(after) + 1, profile)
        else:
            self.profiles.append(profile)

    def remove(self, profile: Profile) -> None:
        if profile in self.profiles:
            self.profiles.remove(profile)
