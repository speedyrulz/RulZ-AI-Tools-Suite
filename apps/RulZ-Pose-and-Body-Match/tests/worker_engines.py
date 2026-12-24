"""Test engines for the worker tests: well-behaved and misbehaving ones.

The worker process loads this module through POSEMATCH_EXTRA_ENGINES=worker_engines (and
PYTHONPATH with this folder). The engines write what they do into the folder named by the
environment variable WORKER_TEST_DIR, so a test can see what happened in the child process.
"""

from __future__ import annotations

import json
import gc
import os
import struct
import sys
import time
import weakref
from pathlib import Path
from typing import Callable

import numpy as np

from posematch import gpu
from posematch.contract import NUM_JOINTS, Person
from posematch.engine.fake import FakeEngine

DIR_ENV = "WORKER_TEST_DIR"


def test_dir() -> Path:
    return Path(os.environ[DIR_ENV])


def note(name: str, text: str) -> None:
    """Append one line to a file in the test folder."""
    with open(test_dir() / name, "a", encoding="utf-8") as fh:
        fh.write(text + "\n")


def in_worker() -> bool:
    """True inside the worker process (its __main__ module has the frame stream, PROTO)."""
    return hasattr(sys.modules["__main__"], "PROTO")


def proto():
    return sys.modules["__main__"].PROTO


def win32_stdout_write(data: bytes) -> None:
    """Write through the Win32 standard output handle, as C code in a library would."""
    if os.name != "nt":
        return
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetStdHandle.restype = ctypes.c_void_p
    kernel32.WriteFile.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong),
        ctypes.c_void_p,
    ]
    handle = kernel32.GetStdHandle(ctypes.c_ulong(0xFFFFFFF5))  # STD_OUTPUT_HANDLE
    written = ctypes.c_ulong(0)
    kernel32.WriteFile(handle, data, len(data), ctypes.byref(written), None)


def bytes_person() -> Person:
    """A person whose float32 bytes contain 0x0A, 0x0D, 0x1A and NaN."""
    raw = bytes([0x0A, 0x0D, 0x1A, 0x3F] * (NUM_JOINTS * 3))
    j3 = np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(NUM_JOINTS, 3).copy()
    j3[0, 0] = np.nan
    conf = np.full(NUM_JOINTS, 0.5, dtype=np.float32)
    conf[0] = 0.0  # a joint with conf 0 may be NaN
    j2 = np.frombuffer(bytes([0x1A, 0x0D, 0x0A, 0x3E] * (NUM_JOINTS * 2)), dtype="<f4")
    j2 = j2.astype(np.float32).reshape(NUM_JOINTS, 2).copy()
    return Person(j3, conf, j2, (1.5, 2.5, 100.25, 200.75), 0.8125)


class Recording(FakeEngine):
    """The fake engine, plus a line in loads.txt for every load and unload."""

    engine_id = "t-rec-v1"

    def load(self, device: str) -> None:
        note("loads.txt", f"load pid={os.getpid()} device={device}")
        self.on_load()
        super().load(device)

    def on_load(self) -> None:
        pass

    def analyse(self, image_rgb, boxes=None):
        self.on_analyse()
        return super().analyse(image_rgb, boxes)

    def on_analyse(self) -> None:
        pass

    def unload(self) -> None:
        note("unloads.txt", f"unload pid={os.getpid()}")
        super().unload()


class FailsOnce(Recording):
    """After a CUDA failure every call in this process fails, as after a real driver reset. The text
    comes from cuda.txt in the test folder; without that file the engine works."""

    engine_id = "t-cuda-v1"
    broken = ""

    def analyse(self, rgb, boxes=None):
        text = test_dir() / "cuda.txt"
        if text.exists():
            self.broken = text.read_text(encoding="utf-8")
            text.unlink()
        if self.broken:
            raise RuntimeError(self.broken)
        return super().analyse(rgb, boxes)


class LoadRaises(Recording):
    engine_id = "t-load-raise-v1"

    def on_load(self) -> None:
        raise ValueError("bad model file")


class LoadCrashes(Recording):
    engine_id = "t-load-crash-v1"

    def on_load(self) -> None:
        print("about to die while loading", file=sys.stderr, flush=True)
        os._exit(3)


class LoadHangs(Recording):
    engine_id = "t-load-hang-v1"

    def on_load(self) -> None:
        note("state.txt", "loading")
        time.sleep(3600)


class SlowLoad(Recording):
    engine_id = "t-slow-load-v1"

    def on_load(self) -> None:
        note("state.txt", "loading")
        time.sleep(60)


class AnalyseRaises(Recording):
    engine_id = "t-analyse-raise-v1"

    def on_analyse(self) -> None:
        raise RuntimeError("analyse blew up")


class CountsKeptImages(Recording):
    """Every analysis fails; the message says how many earlier images are still in memory (with
    the garbage collector off, which does not run for pixels anyway)."""

    engine_id = "t-kept-images-v1"

    def __init__(self) -> None:
        super().__init__()
        self._seen: list[weakref.ref] = []

    def analyse(self, image_rgb, boxes=None):
        gc.disable()
        kept = sum(ref() is not None for ref in self._seen)
        self._seen.append(weakref.ref(image_rgb))
        raise RuntimeError(f"kept={kept}")


class AnalyseCrashes(Recording):
    engine_id = "t-analyse-crash-v1"

    def on_analyse(self) -> None:
        print("about to die while analysing", file=sys.stderr, flush=True)
        os._exit(7)


class AnalyseHangs(Recording):
    engine_id = "t-analyse-hang-v1"

    def on_analyse(self) -> None:
        note("state.txt", "analysing")
        time.sleep(3600)


class WaitForRelease(Recording):
    """Every analyse notes "analysing" and waits until the file `release` exists."""

    engine_id = "t-wait-release-v1"

    def on_analyse(self) -> None:
        note("state.txt", "analysing")
        end = time.monotonic() + 60
        while not (test_dir() / "release").exists() and time.monotonic() < end:
            time.sleep(0.02)


class HangOnce(Recording):
    """Hangs in analyse once: when the file hang-once exists, it is removed and the engine
    hangs. A fresh worker after that works."""

    engine_id = "t-hang-once-v1"

    def on_analyse(self) -> None:
        marker = test_dir() / "hang-once"
        if marker.exists():
            marker.unlink()
            note("state.txt", "analysing")
            time.sleep(3600)


class ThumbnailFails(Recording):
    """In the worker process only, breaks the thumbnail step of the next image when the file
    thumb-fails exists in the test folder (the engine removes the file as it fails)."""

    engine_id = "t-thumb-fails-v1"

    def __init__(self) -> None:
        super().__init__()
        if in_worker():
            from posematch.library import thumbs

            original = thumbs.thumbnail_jpeg

            def maybe_broken(rgb):
                marker = test_dir() / "thumb-fails"
                if marker.exists():  # fails once per marker; "oom" in it: an out-of-memory text
                    oom = marker.read_text(encoding="utf-8").strip() == "oom"
                    marker.unlink()
                    if oom:
                        raise MemoryError("out of memory while making the thumbnail")
                    raise ValueError("odd image: cannot make a thumbnail")
                return original(rgb)

            thumbs.thumbnail_jpeg = maybe_broken


class Prints(Recording):
    """Writes to standard output in every way, in load and in analyse."""

    engine_id = "t-prints-v1"

    @staticmethod
    def noise(tag: str) -> None:
        print(f"print from {tag}")
        sys.stdout.write(f"sys.stdout.write from {tag}\n")
        os.write(1, f"os.write(1) from {tag}\n".encode())
        win32_stdout_write(f"Win32 WriteFile from {tag}\n".encode())
        sys.stdout.flush()

    def on_load(self) -> None:
        self.noise("load")

    def on_analyse(self) -> None:
        self.noise("analyse")


class BytesPerson(Recording):
    engine_id = "t-bytes-v1"

    def analyse(self, image_rgb, boxes=None):
        return [bytes_person()]


class IdMismatch(Recording):
    @property
    def engine_id(self) -> str:  # type: ignore[override]
        return "t-mismatch-child" if in_worker() else "t-mismatch-parent"


class VramAtLoad(Recording):
    engine_id = "t-vram-load-v1"

    def on_load(self) -> None:
        raise gpu.NotEnoughVram(
            "'Card X' has 1000 MiB free, but the model needs at least 3072 MiB",
            card_name="Card X", free_mib=1000, need_mib=3072,
        )


class OomAtAnalyse(Recording):
    engine_id = "t-oom-analyse-v1"

    def on_analyse(self) -> None:
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")


class TorchOomAtAnalyse(Recording):
    engine_id = "t-oom-torch-v1"

    def on_analyse(self) -> None:
        import torch  # on the CPU: no CUDA call is made

        raise torch.cuda.OutOfMemoryError("allocation failed")


class SeesEnvironment(Recording):
    engine_id = "t-env-v1"

    def on_load(self) -> None:
        seen = {
            "device": None,  # filled in by load()
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "CUDA_DEVICE_ORDER": os.environ.get("CUDA_DEVICE_ORDER"),
        }
        (test_dir() / "env.json").write_text(json.dumps(seen), encoding="utf-8")

    def load(self, device: str) -> None:
        super().load(device)
        path = test_dir() / "env.json"
        seen = json.loads(path.read_text(encoding="utf-8"))
        seen["device"] = device
        path.write_text(json.dumps(seen), encoding="utf-8")


class BigFrame(Recording):
    """Sends a frame header that announces 70 MiB, then waits."""

    engine_id = "t-bigframe-v1"

    def on_analyse(self) -> None:
        out = proto()
        out.write(struct.pack("<I", 70 * 1024 * 1024))
        out.flush()
        time.sleep(3600)


class JunkFrame(Recording):
    engine_id = "t-junkframe-v1"

    def on_analyse(self) -> None:
        out = proto()
        junk = b"this is not json\n\r\x1a"
        out.write(struct.pack("<I", len(junk)) + junk)
        out.flush()
        time.sleep(3600)


class WrongId(Recording):
    engine_id = "t-wrongid-v1"

    def on_analyse(self) -> None:
        from posematch.engine import wire

        wire.write_frame(proto(), {"type": "reply", "id": 99999})
        time.sleep(3600)


ENGINE_FACTORIES: dict[str, Callable[[], object]] = {
    "t-rec": Recording,
    "t-cuda": FailsOnce,
    "t-load-raise": LoadRaises,
    "t-load-crash": LoadCrashes,
    "t-load-hang": LoadHangs,
    "t-slow-load": SlowLoad,
    "t-analyse-raise": AnalyseRaises,
    "t-analyse-crash": AnalyseCrashes,
    "t-kept-images": CountsKeptImages,
    "t-analyse-hang": AnalyseHangs,
    "t-wait-release": WaitForRelease,
    "t-hang-once": HangOnce,
    "t-thumb-fails": ThumbnailFails,
    "t-prints": Prints,
    "t-bytes": BytesPerson,
    "t-mismatch": IdMismatch,
    "t-vram-load": VramAtLoad,
    "t-oom-analyse": OomAtAnalyse,
    "t-oom-torch": TorchOomAtAnalyse,
    "t-env": SeesEnvironment,
    "t-bigframe": BigFrame,
    "t-junkframe": JunkFrame,
    "t-wrongid": WrongId,
}
