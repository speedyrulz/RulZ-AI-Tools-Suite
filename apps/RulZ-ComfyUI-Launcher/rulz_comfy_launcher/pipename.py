"""The name of the local socket (a Windows named pipe) that one launcher listens on, and the frame of the
control messages sent through it.

Shared by the launcher (``app.py``, ``ipc.py``) and the ``rcl`` console program. No Qt here: rcl must run
without it, and both sides must compute exactly the same name for the same config file.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .configdir import default_config_dir

PREFIX = b"RCL1 "            # a control message: PREFIX + one JSON object + b"\n"
MAX_LINE = 64 * 1024         # longest control line (prefix and newline included)
PIPE_ROOT = "\\\\.\\pipe\\"  # \\.\pipe\ : where QLocalServer puts its pipes on Windows


def config_path_from_arg(arg: str | None) -> Path:
    """The config file a launcher (or rcl) started with ``--config arg`` uses. A given path is resolved,
    the default one is not: the launcher has always done it this way, and the pipe name depends on it."""
    return Path(arg).resolve() if arg else default_config_dir() / "config.json"


def server_name(config_path: Path) -> str:
    """One name for each config file, so launchers with different ``--config`` files do not meet."""
    digest = hashlib.sha1(str(config_path).lower().encode("utf-8")).hexdigest()[:12]
    return f"rulz-comfyui-launcher-{digest}"


def pipe_path(name: str) -> str:
    """The path a plain ``open()`` uses to reach the launcher's local server."""
    return PIPE_ROOT + name

# What the status adds to the name of a running server whose configuration was deleted (an "orphan").
# Here so rcl can use it without loading the model.
ORPHAN_SUFFIX = " (configuration deleted)"
