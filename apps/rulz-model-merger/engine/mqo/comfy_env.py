"""Put ComfyUI on ``sys.path`` and start it in-process, on the CPU or on one CUDA device.

ComfyUI parses its command line the first time ``comfy.cli_args`` is imported, so :func:`setup`
must run before anything imports ``comfy``, ``folder_paths`` or ``nodes``. It is idempotent:
a second call with the same root and device is a no-op, a call with a different one raises.

Device handling:

* ``"cpu"`` sets ``CUDA_VISIBLE_DEVICES=-1`` and passes ``--cpu`` (no GPU can be touched). Not
  an empty string: on Windows an empty value removes the variable, and CUDA then sees every GPU.
* an ``int`` N sets ``CUDA_VISIBLE_DEVICES=N`` (the same thing ``--cuda-device N`` does in
  ComfyUI's ``main.py``, which we do not run), so inside the process the card is ``cuda:0``.
  This only works while CUDA has not been initialised yet.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

DEFAULT_ROOT_WINDOWS = "C:/ai/ComfyUI"
DEFAULT_ROOT_OTHER = "~/ComfyUI"

_STATE: dict = {"root": None, "device": None, "nodes": False, "custom_nodes": False}


class _NoOp:
    """Permissive placeholder for optional server components."""

    def __call__(self, *args, **kwargs):
        return None

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self

    def get_current_queue(self, *args, **kwargs):
        return ([], [])

    def get_tasks_remaining(self, *args, **kwargs):
        return 0


class _StubServer:
    """Headless PromptServer shared by node packs and the executor."""

    def __init__(self):
        from aiohttp import web

        self.routes = web.RouteTableDef()
        try:
            self.app = web.Application()
        except Exception:
            self.app = _NoOp()
        self.prompt_queue = _NoOp()
        self.client_id = None
        self.last_node_id = None
        self.last_prompt_id = None
        self.number = 0
        self.loop = None
        self.supports = set()

    def send_sync(self, *args, **kwargs):
        pass

    async def send(self, *args, **kwargs):
        pass

    async def send_json(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _NoOp()


_server = None


def _install_server():
    """Install a server before node imports, preserving any existing instance."""
    global _server
    try:
        import server
    except Exception as exc:
        print(f"[mqo] Could not import ComfyUI server: {exc}", file=sys.stderr)
        if _server is None:
            _server = _StubServer()
        return _server
    instance = getattr(server.PromptServer, "instance", None)
    if instance is None:
        if _server is None:
            _server = _StubServer()
        server.PromptServer.instance = _server
    else:
        _server = instance
    return _server


def default_root(windows: bool | None = None) -> Path:
    """The ComfyUI folder to use when a job names none.

    ``$MQO_COMFY_ROOT``, else ``C:/ai/ComfyUI`` on Windows, else ``ComfyUI`` in the home folder.
    ``windows`` defaults to the running platform (an argument so both cases can be tested anywhere).
    """
    env = os.environ.get("MQO_COMFY_ROOT")
    if env:
        return Path(env)
    if (os.name == "nt") if windows is None else windows:
        return Path(DEFAULT_ROOT_WINDOWS)
    return Path(DEFAULT_ROOT_OTHER).expanduser()


def is_setup() -> bool:
    return _STATE["root"] is not None


def state() -> dict:
    return dict(_STATE)


def setup(comfy_root, device="cpu", *, init_nodes: bool = False, load_custom_nodes: bool = False,
          extra_args=()) -> None:
    """Make ``import comfy`` work with the right arguments.

    Args:
        comfy_root: The ComfyUI folder (the one holding ``comfy/`` and ``main.py``).
        device: ``"cpu"`` or a CUDA device index (``int`` or digit string).
        init_nodes: Also import ComfyUI's built-in node packs (needed to run a workflow).
        load_custom_nodes: With ``init_nodes``, also load ``custom_nodes/`` (off by default: it
            runs arbitrary third-party import code).
        extra_args: More ComfyUI command-line arguments.
    """
    root = Path(comfy_root).resolve() if not str(comfy_root).startswith("/") else Path(comfy_root)
    dev = _norm_device(device)
    if is_setup():
        if _STATE["root"] != str(root) or _STATE["device"] != dev:
            raise RuntimeError(
                f"comfy_env.setup was already called for {_STATE['root']} on {_STATE['device']}; "
                f"cannot switch to {root} on {dev} in one process."
            )
    else:
        if not (root / "comfy").is_dir():
            raise FileNotFoundError(f"{root} does not look like a ComfyUI folder (no comfy/).")
        if "comfy.cli_args" in sys.modules:
            raise RuntimeError(
                "comfy.cli_args was imported before mqo.comfy_env.setup(); ComfyUI's arguments "
                "are already fixed. Call setup() first."
            )
        if dev == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
            args = ["--cpu"]
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = dev
            args = []
        args += ["--disable-api-nodes"]
        args += list(extra_args)
        sys.path.insert(0, str(root))
        saved = sys.argv
        sys.argv = ["mqo"] + args
        try:
            import comfy.options

            comfy.options.enable_args_parsing()
            import comfy.cli_args  # noqa: F401  (parses sys.argv now)
        finally:
            sys.argv = saved
        _STATE.update(root=str(root), device=dev)
    if init_nodes and not _STATE["nodes"]:
        import nodes

        _install_server()
        asyncio.run(nodes.init_extra_nodes(init_custom_nodes=load_custom_nodes, init_api_nodes=False))
        _STATE["nodes"] = True
        _STATE["custom_nodes"] = bool(load_custom_nodes)


def ensure(init_nodes: bool = False) -> None:
    """Set ComfyUI up on the CPU with the default root if nobody has done it yet."""
    if not is_setup():
        setup(default_root(), "cpu", init_nodes=init_nodes)
    elif init_nodes and not _STATE["nodes"]:
        setup(_STATE["root"], _STATE["device"], init_nodes=True)


def _norm_device(device) -> str:
    if device is None:
        return "cpu"
    s = str(device).strip().lower()
    if s in ("cpu", ""):
        return "cpu"
    if s.startswith("cuda:"):
        s = s[5:]
    if not s.isdigit():
        raise ValueError(f"device must be 'cpu' or a CUDA index, got {device!r}")
    return s


def torch_device():
    """The torch device mqo computes on: ``cuda:0`` when set up for a GPU and one is visible."""
    import torch

    if _STATE["device"] not in (None, "cpu") and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def register_folder(folder_name: str, directory, *, first: bool = False) -> None:
    """Add ``directory`` to ComfyUI's search path for models of ``folder_name``; ``first`` puts it in front."""
    import folder_paths

    if first:
        folder_paths.add_model_folder_path(folder_name, str(directory), is_default=True)
    else:
        folder_paths.add_model_folder_path(folder_name, str(directory))
    folder_paths.filename_list_cache.pop(folder_paths.map_legacy(folder_name), None)


def loaded_instead(folder_name: str, name: str, path) -> str | None:
    """The other file ComfyUI would load for ``name``, or ``None`` when it finds ``path`` (or nothing)."""
    import folder_paths

    found = folder_paths.get_full_path(folder_name, name)
    if found is None:
        return None
    try:
        same = os.path.samefile(found, path)
    except OSError:
        same = os.path.normcase(os.path.abspath(found)) == os.path.normcase(os.path.abspath(path))
    return None if same else str(found)


def versions() -> dict:
    """Version strings for the report's ``run`` block (best effort)."""
    out = {}
    try:
        import torch

        out["torch"] = torch.__version__
    except Exception:
        out["torch"] = None
    try:
        import comfyui_version

        out["comfy_version"] = comfyui_version.__version__
    except Exception:
        out["comfy_version"] = None
    try:
        from importlib import metadata

        out["comfy_kitchen"] = metadata.version("comfy_kitchen")
    except Exception:
        try:
            from importlib import metadata

            out["comfy_kitchen"] = metadata.version("comfy-kitchen")
        except Exception:
            out["comfy_kitchen"] = None
    return out
