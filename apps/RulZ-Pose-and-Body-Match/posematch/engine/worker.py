"""The engine worker: the child process that runs a pose engine. Start it with
`python -m posematch.engine.worker`; `posematch.engine.worker_client.EngineWorker` does that.
The protocol is described in docs/worker.md.

Rules of this process:

* The frame stream is protected first: a copy of the original standard output handle is kept for
  frames, and file descriptor 1 is pointed at standard error, so anything rtmlib, torch or C
  code prints goes to stderr and never into a frame.
* Ctrl+C is ignored here; it reaches only the parent.
* A reader thread reads the parent's frames and ends the process when the parent's pipe closes
  or a frame is broken, so the worker dies with its parent, even while the main thread is busy
  loading a model.
* Only the standard library is imported before the stream is protected.
"""

from __future__ import annotations

import os
import queue
import signal
import sys
import threading
import time
from typing import Any

# The frame stream (a binary file), set by main(). Test engines reach it through
# sys.modules["__main__"].PROTO to send deliberately broken frames.
PROTO: Any = None


def _protect_stdout() -> Any:
    """Keep the real standard output for frames; send everything else to standard error."""
    proto = open(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    # On Windows the C runtime's dup2 also repoints the Win32 standard output handle, so a
    # WriteFile on it (C code in a library) lands on standard error too; tests/test_worker.py
    # proves it with a real Win32 write.
    return proto


def main() -> int:
    global PROTO
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    PROTO = proto = _protect_stdout()

    from posematch.engine import wire
    from posematch.engine.errors import (
        EngineAnalyseError,
        classify_vram_failure,
        type_name_of,
    )
    from posematch.engine.registry import create_engine
    from posematch.engine.runner import ReadAhead, analyse_path
    from posematch.imageio import ImageReadError

    def send(obj: dict[str, Any]) -> None:
        wire.write_frame(proto, obj)

    frames: queue.Queue[dict[str, Any]] = queue.Queue()

    def read_parent() -> None:
        stdin = sys.stdin.buffer
        try:
            while True:
                frame = wire.read_frame(stdin)
                if frame is None:  # the parent closed the pipe or died
                    os._exit(0)
                frames.put(frame)
        except wire.ProtocolError as exc:
            sys.stderr.write(f"worker: broken frame from the parent: {exc}\n")
            sys.stderr.flush()
            os._exit(0)
        except BaseException:  # noqa: BLE001 - any failure to read means the parent is gone
            os._exit(0)

    threading.Thread(target=read_parent, name="worker-reader", daemon=True).start()

    send({
        "type": "hello", "protocol": wire.PROTOCOL_VERSION, "pid": os.getpid(),
        "python": sys.version,
    })

    state: dict[str, Any] = {"engine": None, "name": None, "loaded": False, "load_s": None}
    ahead = ReadAhead()

    def get_engine(name: str) -> Any:
        if state["engine"] is None or state["name"] != name:
            state["engine"] = create_engine(name)
            state["name"] = name
            state["loaded"] = False
        return state["engine"]

    def load(engine: Any, device: str) -> None:
        t0 = time.perf_counter()
        engine.load(device)
        state["load_s"] = time.perf_counter() - t0
        state["loaded"] = True

    def loaded_fields(engine: Any) -> dict[str, Any]:
        return {
            "engine_id": engine.engine_id, "has_joint_conf": bool(engine.has_joint_conf),
            "load_s": state["load_s"],
        }

    def load_error(rid: int, exc: BaseException) -> None:
        failure = classify_vram_failure(exc)
        if failure is not None:
            send({
                "type": "error", "id": rid, "kind": "not_enough_vram", "phase": "load",
                "message": failure.message, "card_name": failure.card_name,
                "free_mib": failure.free_mib, "need_mib": failure.need_mib,
            })
        else:
            send({
                "type": "error", "id": rid, "kind": "load_failed",
                "type_name": type_name_of(exc), "message": str(exc),
            })

    def handle_load(rid: int, req: dict[str, Any]) -> None:
        try:
            engine = get_engine(req["engine"])
            if not state["loaded"]:
                load(engine, req["device"])
        except Exception as exc:  # noqa: BLE001
            load_error(rid, exc)
            return
        send({"type": "reply", "id": rid, **loaded_fields(engine)})

    def handle_analyse(rid: int, req: dict[str, Any]) -> None:
        phase = {"load": False}

        def ensure_loaded() -> None:
            if state["loaded"]:
                return
            phase["load"] = True
            send({"type": "event", "id": rid, "name": "loading"})
            load(engine, req["device"])
            send({"type": "event", "id": rid, "name": "loaded", **loaded_fields(engine)})
            phase["load"] = False

        try:
            engine = get_engine(req["engine"])
        except Exception as exc:  # noqa: BLE001 - only creating the engine and the load itself
            load_error(rid, exc)  # are load failures
            return
        try:
            boxes = req.get("boxes")
            if boxes is not None:
                boxes = [tuple(float(v) for v in b) for b in boxes]
            result = analyse_path(
                engine, ensure_loaded, req["path"], boxes=boxes,
                thumbnail=bool(req.get("thumbnail")), ahead=ahead, next_path=req.get("next_path"),
            )
        except ImageReadError as exc:
            send({
                "type": "error", "id": rid, "kind": "unreadable", "message": str(exc),
                "temporary": exc.temporary,
            })
            return
        except EngineAnalyseError as exc:
            # Only the engine's own failure can be "not enough VRAM", never a thumbnail's. The
            # cause is not kept in a variable: its traceback refers back to this frame, and that
            # circle kept the decoded image of every failed file in memory.
            failure = classify_vram_failure(exc.__cause__ or exc) if exc.stage == "engine" else None
            if failure is not None:
                send({
                    "type": "error", "id": rid, "kind": "not_enough_vram", "phase": "analyse",
                    "message": failure.message, "card_name": failure.card_name,
                    "free_mib": failure.free_mib, "need_mib": failure.need_mib,
                })
            else:
                send({
                    "type": "error", "id": rid, "kind": "engine_error",
                    "type_name": exc.type_name, "message": exc.message, "width": exc.width,
                    "height": exc.height, "thumbnail_b64": wire.bytes_to_b64(exc.thumbnail_jpeg),
                    "stage": exc.stage,
                })
            return
        except Exception as exc:  # noqa: BLE001
            if phase["load"]:
                load_error(rid, exc)
            else:
                send({
                    "type": "error", "id": rid, "kind": "engine_error",
                    "type_name": type_name_of(exc), "message": str(exc), "width": None,
                    "height": None, "thumbnail_b64": None,
                })
            return
        send({
            "type": "reply", "id": rid, "width": result.width, "height": result.height,
            "people": [wire.person_to_wire(p) for p in result.people],
            "analyse_s": result.analyse_s,
            "thumbnail_b64": wire.bytes_to_b64(result.thumbnail_jpeg),
        })

    while True:
        req = frames.get()
        rid = req.get("id")
        kind = req.get("type")
        try:
            if kind == "load":
                handle_load(rid, req)
            elif kind == "analyse":
                handle_analyse(rid, req)
            elif kind == "shutdown":
                engine = state["engine"]
                if engine is not None:
                    try:
                        engine.unload()
                    except Exception:  # noqa: BLE001
                        pass
                send({"type": "reply", "id": rid})
                break
            else:
                send({
                    "type": "error", "id": rid, "kind": "engine_error",
                    "type_name": "ProtocolError", "message": f"unknown request {kind!r}",
                    "width": None, "height": None, "thumbnail_b64": None,
                })
        except BaseException as exc:  # noqa: BLE001 - last resort: say so and end
            sys.stderr.write(f"worker: unexpected {type(exc).__name__}: {exc}\n")
            sys.stderr.flush()
            return 70
    return 0


if __name__ == "__main__":
    code = main()
    try:
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass
    os._exit(code)
