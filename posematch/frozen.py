"""The two exes of the packaged app, and the self-check.

The PyInstaller folder holds two exes built from one analysis:

* `RulZ Pose and Body Match.exe` (no console): opens the window.
* `posematch.exe` (console): `worker` (the engine worker, started by the app itself),
  `setup-models`, `self-check`, and the command line of `python -m posematch`.

Which one is running is decided by the exe's file name (`exe_role`). This module imports nothing
heavy at the top, so it can be tested without PyInstaller; the entry script is
`packaging/entry.py`, which only calls `main()`.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Sequence

CONSOLE_EXE_STEM = "posematch"  # posematch.exe; the window exe has another name
WINDOW_EXE_NAME = "RulZ Pose and Body Match.exe"
CONSOLE_EXE_NAME = "posematch.exe"

__all__ = ["CONSOLE_EXE_NAME", "WINDOW_EXE_NAME", "exe_role", "is_frozen", "main", "run_self_check"]


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def exe_role(executable: str | os.PathLike[str] | None = None) -> str:
    """"console" for posematch.exe, "window" for any other exe name (the window exe)."""
    exe = sys.executable if executable is None else os.fspath(executable)
    stem = Path(exe.replace("\\", "/")).stem.lower()
    return "console" if stem == CONSOLE_EXE_STEM else "window"


def main(argv: Sequence[str] | None = None, executable: str | os.PathLike[str] | None = None) -> int:
    """Run what this exe is for, with the given arguments (default: the command line).
    Returns the exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    if exe_role(executable) == "window":
        from posematch.ui.app import main as window_main

        return window_main(args)
    return console_main(args)


def console_main(args: list[str]) -> int:
    if args and args[0] == "worker":
        return _run_worker()
    if args and args[0] == "setup-models":
        from posematch import modelfiles  # written lazily: only this command needs it

        return int(modelfiles.main(args[1:]) or 0)
    if args and args[0] == "self-check":
        return run_self_check()
    from posematch.__main__ import main as cli_main

    return cli_main(args)


def _run_worker() -> int:
    from posematch.engine import worker

    code = worker.main()
    try:
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass
    os._exit(code)  # like `python -m posematch.engine.worker`: no waiting for stray threads


# --------------------------------------------------------------------------------------------
# Self-check
# --------------------------------------------------------------------------------------------


def run_self_check(out=None) -> int:
    """Check that the bundled libraries load and that a worker process starts. Exit code 0
    only if both pass. Hides every GPU (the check never needs one)."""
    out = out or sys.stdout
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # before torch is imported
    failures: list[str] = []

    def say(line: str) -> None:
        print(line, file=out, flush=True)

    def check(label: str, fn) -> None:
        try:
            say(f"ok    {label}: {fn()}")
        except BaseException as exc:  # noqa: BLE001 - one clear line per failure
            if isinstance(exc, KeyboardInterrupt):
                raise
            failures.append(label)
            say(f"FAIL  {label}: {type(exc).__name__}: {exc}")

    def _numpy() -> str:
        import numpy

        return numpy.__version__

    def _cv2() -> str:
        import cv2

        return cv2.__version__

    def _pillow() -> str:
        import PIL
        import pillow_heif
        from PIL import Image

        pillow_heif.register_heif_opener()
        if not any(ext in Image.registered_extensions() for ext in (".heic", ".heif")):
            raise RuntimeError("pillow_heif did not register the HEIC format")
        return f"{PIL.__version__} (pillow_heif {pillow_heif.__version__})"

    def _pyside() -> str:
        import PySide6
        from PySide6 import QtWidgets  # noqa: F401

        return PySide6.__version__

    def _torch() -> str:
        import torch

        return torch.__version__

    def _torchvision() -> str:
        import torch
        import torchvision
        from torchvision.ops import nms

        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]])
        keep = nms(boxes, torch.tensor([0.9, 0.8]), 0.5)
        if keep.tolist() != [0]:
            raise RuntimeError(f"nms returned {keep.tolist()}, expected [0]")
        return f"{torchvision.__version__} (nms ok)"

    def _onnxruntime() -> str:
        import onnxruntime

        return f"{onnxruntime.__version__} providers={onnxruntime.get_available_providers()}"

    def _rtmlib() -> str:
        import rtmlib

        return str(getattr(rtmlib, "__version__", "imported"))

    say("Libraries:")
    check("numpy", _numpy)
    check("cv2", _cv2)
    check("PIL", _pillow)
    check("PySide6", _pyside)
    check("torch", _torch)
    check("torchvision", _torchvision)
    check("onnxruntime", _onnxruntime)
    check("rtmlib", _rtmlib)

    say("Worker round trip (fake engine, CPU):")

    def _worker() -> str:
        from posematch.engine.fake import make_fake_image
        from posematch.engine.worker_client import EngineWorker

        with tempfile.TemporaryDirectory(prefix="posematch-selfcheck-") as tmp:
            image = Path(tmp) / "check.png"
            make_fake_image(image, 20.0)
            worker = EngineWorker("fake", "cpu", start_timeout_s=120)
            try:
                result = worker.analyse_file(image)
            finally:
                worker.close()
        return f"{len(result.people)} person found, engine {worker.engine_id}"

    check("worker", _worker)

    say("Models:")
    try:
        from posematch.engine.rtmw3d import _default_models_root

        say(f"      models folder: {_default_models_root()}")
    except Exception as exc:  # noqa: BLE001
        say(f"      models folder: unknown ({type(exc).__name__}: {exc})")
    try:
        from posematch import modelfiles
    except ImportError:
        say("      model check: not available in this build")
    else:
        try:
            code = modelfiles.main(["--check"])
            say(f"      model check exit code: {code} (missing files do not fail the self-check)")
        except BaseException as exc:  # noqa: BLE001
            if isinstance(exc, KeyboardInterrupt):
                raise
            say(f"      model check could not run: {type(exc).__name__}: {exc}")

    if failures:
        say("SELF-CHECK FAILED: " + ", ".join(failures))
        return 1
    say("Self-check passed.")
    return 0
