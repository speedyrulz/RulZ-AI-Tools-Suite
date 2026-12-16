"""`python -m rulztrainer.scorecli`: score pictures for likeness to a person on the CPU, for another app (RulZ Studio)
that starts this as a child process and reads its events from stdout.

    python -m rulztrainer.scorecli check
    python -m rulztrainer.scorecli download [--watch-stdin]
    python -m rulztrainer.scorecli score --request REQ.json --out RESULT.json [--watch-stdin]
    (all: [--models-dir DIR], default <trainer folder>/models)

Everything that decides a score is comfyui/rulztrainer_likeness/core.py (references, scale, per-picture scores,
group averages), loaded by path as loratest does; this module only reads the request, reports progress, and shapes
the result. The one place the combined score is made differently: a picture (or a group's average) with no face score
has no overall score when the request had usable face references, so a LoRA that breaks the face cannot win on its
body.

Output: one JSON object per line, prefixed `@rulz-score `, UTF-8, on a private copy of the original stdout; fd 1 itself
points at stderr, so a library's print cannot mix in. Events: check, progress, error (code bad-request, missing-models,
no-references, download, failed), done. Exit 0 = done, 2 = an error event, 3 = stdin closed (--watch-stdin).
`score` never downloads: it looks for every model file before it builds any scorer.

The import of the heavy libraries (torch, onnxruntime, mediapipe, transformers) is always inside a command, after
`_bootstrap` has set CUDA_VISIBLE_DEVICES=-1 (and, for `score`, HF_HUB_OFFLINE=1)."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import traceback
from pathlib import Path

CONTRACT = 1
PREFIX = "@rulz-score "
HEARTBEAT_SECONDS = 20.0
MAX_IMAGES = 400
DEFAULT_MAX_REFERENCES = 24
FACE_PACK = "buffalo_l"
FACE_MB, BODY_MB = 300, 380  # download sizes shown by `check` (the pack; pose + DINOv2)
PACKAGE_DIR = Path(__file__).resolve().parent
TRAINER_DIR = PACKAGE_DIR.parent
EXIT_ERROR, EXIT_STDIN = 2, 3


class Fail(Exception):
    """An error the caller is told about as an `error` event."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


# ---------------------------------------------------------------- output

_sink = None  # a binary stream, or a list that collects the events (tests)
_sink_lock = threading.Lock()


def emit(event: dict) -> None:
    line = PREFIX + json.dumps(event, ensure_ascii=False, allow_nan=False)
    with _sink_lock:
        if isinstance(_sink, list):
            _sink.append(event)
            return
        stream = _sink if _sink is not None else getattr(sys.stdout, "buffer", None)
        try:
            if stream is not None:
                stream.write(line.encode("utf-8") + b"\n")
                stream.flush()
        except (OSError, ValueError):  # the reader is gone: the stdin watch ends the process
            pass


class Progress:
    """The current step, repeated every HEARTBEAT_SECONDS from a thread while nothing new is reported: the app that
    started this kills it after minutes without an event, and loading a model or a library has no steps of its own."""

    def __init__(self, interval: float = HEARTBEAT_SECONDS):
        self.interval = interval
        self.step, self.done, self.total = "Starting", None, None
        self.last = time.monotonic()
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self.closed = False

    def set(self, step: str, done=None, total=None) -> None:
        self.step, self.done, self.total = step, done, total
        self._send()

    def _send(self) -> None:
        with self._lock:
            if self.closed:  # nothing after the terminal event
                return
            self.last = time.monotonic()
            event = {"event": "progress", "step": self.step}
            if self.done is not None and self.total:
                event.update(done=int(self.done), total=int(self.total))
            emit(event)

    def start(self) -> None:
        def beat():
            while not self._stop.wait(min(5.0, self.interval)):
                if time.monotonic() - self.last >= self.interval - 0.5:
                    self._send()

        self._thread = threading.Thread(target=beat, name="rulz-score-heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """No progress event after this returns: the heartbeat is joined and later set() calls are dropped."""
        self._stop.set()
        with self._lock:
            self.closed = True
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(5)

    def callback(self, text: str, frac=None) -> None:
        """A scorer's progress(text, fraction): the text is the step, "(i of n)" in it gives the counts (reported at
        the start of item i, so i - 1 are done)."""
        text = str(text or "").strip()
        m = re.search(r"\((\d+) of (\d+)\)", text)
        step = (text[:1].upper() + text[1:]) if text else self.step
        if m:
            self.set(step, max(0, int(m.group(1)) - 1), int(m.group(2)))
        elif frac is not None and not math.isnan(float(frac)):
            self.set(step, int(round(float(frac) * 100)), 100)
        else:
            self.set(step)


STDIN_POLL = 0.5  # seconds between looks at stdin on Windows


def _win_pipe_state(handle) -> tuple[str, int]:
    """("open", bytes waiting) / ("closed", 0) / ("unknown", 0) for a Windows pipe handle, without blocking on it."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    waiting = wintypes.DWORD(0)
    if kernel32.PeekNamedPipe(wintypes.HANDLE(handle), None, 0, None, ctypes.byref(waiting), None):
        return "open", int(waiting.value)
    return ("closed", 0) if ctypes.get_last_error() in (109, 232) else ("unknown", 0)  # broken pipe / being closed


def watch_stdin(stop: threading.Event, poll: float = STDIN_POLL) -> None:
    """Set `stop` when stdin closes (as renderhelper.watch_stdin; copied so no heavy module loads). On Windows stdin is
    never read with a blocking call: a thread waiting in ReadFile on a pipe makes every other thread's DLL load wait
    (importing torch hangs while the parent holds the pipe open); PeekNamedPipe asks without waiting. A stdin that is
    no pipe is not watched, and `stop` stays unset then."""
    try:
        fd = sys.stdin.fileno()
    except (AttributeError, OSError, ValueError):  # no stdin
        return
    if sys.platform != "win32":
        try:
            while os.read(fd, 4096):
                pass
        except OSError:
            pass
        stop.set()
        return
    import msvcrt

    try:
        handle = msvcrt.get_osfhandle(fd)
    except OSError:
        return
    while not stop.is_set():
        state, waiting = _win_pipe_state(handle)
        if state == "closed":
            break
        if state == "unknown":
            return
        if waiting:
            try:
                os.read(fd, waiting)  # data is there, so this does not wait
            except OSError:
                break
        stop.wait(poll)
    stop.set()


def _watch_stdin() -> None:
    """A daemon thread that ends the process with exit 3 when the app that started it closes our stdin."""
    def watch():
        stop = threading.Event()
        try:
            watch_stdin(stop)
        except Exception:  # noqa: BLE001
            return
        if stop.is_set():
            os._exit(EXIT_STDIN)

    threading.Thread(target=watch, name="rulz-score-stdin", daemon=True).start()


# ---------------------------------------------------------------- the process set-up


def find_command(argv) -> str:
    """The command wherever it stands (`--models-dir X score` too); "" when the line does not parse."""
    try:
        return build_parser().parse_known_args(list(argv))[0].command
    except Exception:  # noqa: BLE001 - Fail from the parser, SystemExit
        return ""


def _bootstrap(argv: list[str]) -> None:
    """Before anything imports torch, onnxruntime or huggingface_hub: CPU only, offline for `score`, fd 1 on stderr,
    lowered priority. Never fatal."""
    global _sink
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # "" would not hide the GPUs on Windows
    command = find_command(argv)
    if command == "score":
        os.environ["HF_HUB_OFFLINE"] = "1"  # read when huggingface_hub / transformers are imported
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    elif command == "download":
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
    try:
        sys.stdout.flush()
        saved = os.dup(1)
        os.dup2(2, 1)
        _sink = os.fdopen(saved, "wb", buffering=0)
        sys.stdout = sys.stderr
    except OSError:
        pass
    try:
        import psutil

        proc = psutil.Process()
        if sys.platform == "win32":
            proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            proc.nice(10)
    except Exception:  # noqa: BLE001
        try:
            os.nice(10)
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------- the model files


def _const(module: str, name: str):
    """A literal constant of a trainer module, read from its source: importing adaface or bodysim loads torch, and
    `check` must be quick."""
    path = PACKAGE_DIR / f"{module}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError(f"{name} is missing in {path.name}")


def _models_dir(arg) -> Path:
    return Path(arg) if arg else TRAINER_DIR / "models"


def _dinov2_present() -> bool:
    try:
        from huggingface_hub import snapshot_download

        patterns = _const("bodysim", "APPEARANCE_PATTERNS")
        folder = Path(snapshot_download(_const("bodysim", "APPEARANCE_MODEL"), allow_patterns=patterns,
                                        local_files_only=True))
        return all((folder / name).is_file() for name in patterns)
    except Exception:  # noqa: BLE001 - not cached, or no huggingface_hub
        return False


def check_models(models_dir: Path) -> dict:
    pack = Path(os.path.expanduser("~/.insightface")) / "models" / FACE_PACK
    face = pack.is_dir() and any(pack.glob("*.onnx"))
    second = (models_dir / "adaface" / _const("adaface", "LOCAL_NAME")).is_file()
    body = (models_dir / _const("bodysim", "POSE_MODEL_NAME")).is_file() and _dinov2_present()
    return {"face": {"present": bool(face), "mb": FACE_MB},
            "secondFace": {"present": bool(second), "mb": int(_const("adaface", "SIZE_MB"))},
            "body": {"present": bool(body), "mb": BODY_MB}}


def _version() -> str:
    from . import __version__

    return __version__


def cmd_check(args) -> int:
    emit({"event": "check", "contract": CONTRACT, "version": _version(), "models": check_models(_models_dir(args.models_dir))})
    emit({"event": "done"})
    return 0


def cmd_download(args) -> int:
    models_dir = _models_dir(args.models_dir)
    progress = Progress()
    progress.start()
    try:
        have = check_models(models_dir)
        try:
            if not have["face"]["present"]:
                from .downloads import ensure_insightface_pack

                progress.set("Downloading the face model")
                ensure_insightface_pack(FACE_PACK, progress=progress.callback)
            if not have["secondFace"]["present"]:
                from . import adaface

                progress.set("Downloading the second face model")
                adaface.ensure_weights(models_dir, progress=progress.callback)
            if not have["body"]["present"]:
                from . import downloads

                pose = _const("bodysim", "POSE_MODEL_NAME")
                if not (models_dir / pose).is_file():
                    progress.set("Downloading the pose model")
                    downloads.ensure_mediapipe_pose(models_dir, _const("bodysim", "POSE_MODEL_URL"), pose, progress.callback)
                if not _dinov2_present():
                    progress.set("Downloading the body model")
                    # (not ensure_hf_snapshot: its local-only look returns a snapshot that lacks the weights)
                    downloads._snapshot_download(_const("bodysim", "APPEARANCE_MODEL"), "DINOv2", progress.callback,
                                                 allow_patterns=_const("bodysim", "APPEARANCE_PATTERNS"))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            raise Fail("download", f"A model could not be downloaded: {_one_line(e)}") from e
        if not all(m["present"] for k, m in check_models(models_dir).items() if k != "secondFace"):
            raise Fail("download", "A model is still missing after the download.")
    finally:
        progress.stop()
    emit({"event": "done"})
    return 0


# ---------------------------------------------------------------- the request


def _one_line(e) -> str:
    text = " ".join(str(e).split()) or e.__class__.__name__
    return text if len(text) <= 300 else text[:297] + "..."


def read_request(path) -> dict:
    try:
        req = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        raise Fail("bad-request", f"The request file could not be read: {_one_line(e)}") from e
    return check_request(req)


def check_request(req) -> dict:
    def bad(msg):
        return Fail("bad-request", msg)

    if not isinstance(req, dict):
        raise bad("The request is not a JSON object.")
    if type(req.get("contract")) is not int or req["contract"] != CONTRACT:
        raise bad(f"The request is for contract {req.get('contract')!r}, this is contract {CONTRACT}.")
    out = {}
    for key in ("faceReferences", "bodyReferences"):
        val = req.get(key, [])
        if not isinstance(val, list) or not all(isinstance(v, str) and v.strip() for v in val):
            raise bad(f"{key} must be a list of file or folder paths.")
        out[key] = val
    mx = req.get("maxReferences", DEFAULT_MAX_REFERENCES)
    if isinstance(mx, bool) or not isinstance(mx, int) or not 1 <= mx <= 1000:
        raise bad("maxReferences must be a whole number from 1 to 1000.")
    out["maxReferences"] = mx
    second = req.get("secondFace", True)
    if not isinstance(second, bool):
        raise bad("secondFace must be true or false.")
    out["secondFace"] = second
    images = req.get("images")
    if not isinstance(images, list) or not 1 <= len(images) <= MAX_IMAGES:
        raise bad(f"images must be a list of 1 to {MAX_IMAGES} pictures.")
    seen, clean = set(), []
    for i, img in enumerate(images):
        if not isinstance(img, dict):
            raise bad(f"Picture {i + 1} is not an object.")
        pid, path, group = img.get("id"), img.get("path"), img.get("group", "0")
        base = img.get("baseline", False)
        if not isinstance(pid, str) or not pid or not isinstance(path, str) or not path.strip():
            raise bad(f"Picture {i + 1} needs a text id and a path.")
        if not isinstance(group, str) or not isinstance(base, bool):
            raise bad(f"Picture {pid!r} has a group that is not text or a baseline that is not true or false.")
        if pid in seen:
            raise bad(f"The picture id {pid!r} is used twice.")
        seen.add(pid)
        clean.append({"id": pid, "path": path, "group": group, "baseline": base})
    out["images"] = clean
    return out


def sample_evenly(items: list, limit: int) -> list:
    """At most `limit` items spread evenly over the list, the first and the last included."""
    n = len(items)
    if n <= limit:
        return list(items)
    if limit <= 1:
        return [items[0]]
    return [items[round(i * (n - 1) / (limit - 1))] for i in range(limit)]


# ---------------------------------------------------------------- scoring


def _load_core():
    """comfyui/rulztrainer_likeness/core.py by path (the way loratest does): importing its package would need ComfyUI."""
    import importlib.util

    path = TRAINER_DIR / "comfyui" / "rulztrainer_likeness" / "core.py"
    if not path.is_file():
        raise Fail("failed", "The likeness scoring code (comfyui/rulztrainer_likeness/core.py) is missing from this install.")
    spec = importlib.util.spec_from_file_location("rulztrainer_likeness_core", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _require_libraries(face: bool = True, body: bool = True) -> None:
    """The scorers of the requested kinds need insightface + onnxruntime / mediapipe: a broken install is one plain
    sentence."""
    try:
        if face:
            from . import facesim

            ok, msg = facesim.available()
            if not ok:
                raise Fail("failed", f"Face scoring is not installed properly: {_one_line(msg)}")
        if body:
            from . import bodysim

            ok, msg = bodysim.available()
            if not ok:
                raise Fail("failed", f"Body scoring is not installed properly: {_one_line(msg)}")
    except Fail:
        raise
    except Exception as e:  # noqa: BLE001 - torch, numpy... missing or broken
        traceback.print_exc()
        raise Fail("failed", f"The scoring libraries could not be loaded: {_one_line(e)}") from e


def _openable(path) -> bool:
    try:
        from PIL import Image

        with Image.open(path) as im:
            im.load()
        return True
    except Exception:  # noqa: BLE001
        return False


def _num(v, digits: int = 2):
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) or math.isinf(v) else round(v, digits)


def _file_key(path) -> list:
    p = Path(path)
    try:
        st = p.stat()
        return [str(p.resolve()), st.st_size, st.st_mtime_ns]
    except OSError:
        return [str(p), None, None]


def _used_references(refs) -> tuple[list, list]:
    face = sorted(i["image"] for i in refs.face_info if i.get("faces")) if refs.face is not None else []
    body = sorted(i["image"] for i in refs.body_info if i.get("used")) if refs.body is not None else []
    return face, body


def make_signature(refs, scale, gold_on: bool, face_used, body_used, appearance_model: str) -> str:
    ident = {"contract": CONTRACT,
             "scorers": {"face": refs.face_model, "gold": refs.gold_name if gold_on else None,
                         "body": f"appearance:{appearance_model}"},
             "scale": {k: [round(float(x), 6) for x in v] if v is not None else None
                       for k, v in (("face", scale.face), ("secondFace", scale.gold), ("body", scale.body))},
             "references": {"face": [_file_key(p) for p in face_used], "body": [_file_key(p) for p in body_used]}}
    return hashlib.sha1(json.dumps(ident, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()


def _failed_row(index: int, label: str, path) -> dict:
    return {"index": index, "image": label, "path": str(path), "faces": None, "face_cosine": None, "face_raw": None,
            "best_face_ref": None, "gold_cosine": None, "gold_raw": None, "body_raw": None, "body_compared": None,
            "face_skipped": "could not open the picture"}


class _NoDownloads:
    """While scoring, every fetch the scorers can reach (insightface, AdaFace, the pose model, Hugging Face) raises
    Fail("missing-models"): a model file that vanished after the check must not start a download."""

    NAMES = ("download_url", "_snapshot_download")

    def __enter__(self):
        from . import downloads

        def refuse(*a, **k):
            raise Fail("missing-models", "A model file is missing: run the model download first.")

        self.module, self.saved = downloads, {n: getattr(downloads, n) for n in self.NAMES if hasattr(downloads, n)}
        for n in self.saved:
            setattr(downloads, n, refuse)
        return self

    def __exit__(self, *exc):
        for n, f in self.saved.items():
            setattr(self.module, n, f)
        return False


def run_score(req: dict, out_path: Path, models_dir: Path, progress: Progress) -> dict:
    """The whole `score` job after the request was checked. Returns the result (also written to out_path)."""
    with _NoDownloads():
        return _run_score(req, out_path, models_dir, progress)


def _run_score(req: dict, out_path: Path, models_dir: Path, progress: Progress) -> dict:
    files = check_models(models_dir)  # before any scorer exists: nothing below may download
    if not files["face"]["present"] or not files["body"]["present"]:
        missing = [name for name, key in (("the face model", "face"), ("the body models", "body"))
                   if not files[key]["present"]]
        raise Fail("missing-models", f"{' and '.join(missing).capitalize()} {'is' if len(missing) == 1 else 'are'} "
                                     "not downloaded yet: run the model download first.")
    notes: list[str] = []
    gold = "adaface" if req["secondFace"] else "off"
    if req["secondFace"] and not files["secondFace"]["present"]:
        gold = "off"
        notes.append("The second face model is not downloaded: the pictures are scored on the first face model alone.")

    from .facesim import expand_refs

    face_found, body_found = expand_refs(req["faceReferences"]), expand_refs(req["bodyReferences"])
    if not face_found and not body_found:
        raise Fail("no-references", "None of the reference photos or folders could be found.")
    face_given = sample_evenly(face_found, req["maxReferences"])
    body_given = sample_evenly(body_found, req["maxReferences"])
    # one unreadable reference photo must not end the run: leave it out
    openable: dict[str, bool] = {}
    todo = list(dict.fromkeys(str(p) for p in face_given + body_given))
    for i, name in enumerate(todo):
        progress.set("Checking the reference photos", i, len(todo))
        openable[name] = _openable(name)
    face_paths = [str(p) for p in face_given if openable[str(p)]]
    body_paths = [str(p) for p in body_given if openable[str(p)]]
    dropped = sum(1 for ok in openable.values() if not ok)
    if dropped:
        notes.append(f"{dropped} reference photo{'s' if dropped != 1 else ''} could not be opened and "
                     f"{'was' if dropped == 1 else 'were'} left out.")
    if not face_paths and not body_paths:
        raise Fail("no-references", "None of the reference photos could be opened.")
    progress.set("Loading the scoring code")
    _require_libraries(bool(face_paths), bool(body_paths))
    core = _load_core()
    mdir = str(models_dir)

    # The scorers are cached by core: create them here, hang the progress on them, and build_references gets the same ones
    face_sc = body_sc = None
    if face_paths:
        progress.set("Loading the face model")
        face_sc = core.face_model("cpu", 640, FACE_PACK)
        face_sc.progress = progress.callback
        if gold != "off":
            progress.set("Loading the second face model")
            try:
                core.gold_model(mdir, "cpu", gold)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                gold = "off"
                notes.append(f"The second face model could not be loaded ({_one_line(e)}): "
                             "the pictures are scored on the first face model alone.")
    if body_paths:
        progress.set("Loading the body models")
        body_sc = core.body_model("appearance", mdir, "cpu")
        body_sc.progress = progress.callback
        window = getattr(body_sc, "window", None)
        if window is not None:  # the body references are read through window(): count them
            state = {"n": 0, "on": True}

            def counted(path, _window=window):
                state["n"] += 1
                if state["on"]:
                    progress.set("Reading the body reference photos", state["n"] - 1, len(body_paths))
                return _window(path)

            body_sc.window = counted
    progress.set("Reading the reference photos")
    refs = core.build_references(face_paths, body_paths, face_provider="cpu", body_kind="appearance",
                                 body_device="cpu", models_dir=mdir, gold=gold, face_model_name=FACE_PACK)
    if body_sc is not None and window is not None:
        state["on"] = False
    if refs.face is None and refs.body is None:
        raise Fail("no-references", "No face or body could be found in the reference photos.")
    notes += [n for n in refs.notes if n not in notes]

    images = req["images"]
    rows, unreadable = [], 0
    for i, img in enumerate(images):
        progress.set("Scoring the pictures", i, len(images))
        try:
            row = core.score_rows(refs, [(img["id"], img["path"])])[0]
            row["index"] = i + 1
        except Exception as e:  # noqa: BLE001
            if _openable(img["path"]):
                traceback.print_exc()
                raise
            unreadable += 1
            row = _failed_row(i + 1, img["id"], img["path"])
        rows.append(row)
    progress.set("Scoring the pictures", len(images), len(images))
    if unreadable:
        notes.append(f"{unreadable} picture{'s' if unreadable != 1 else ''} could not be opened and got no score.")

    progress.set("Working out the scores")
    baseline_rows = [r for r, img in zip(rows, images) if img["baseline"]]
    scale = core.build_scale(refs, normalize=True, baseline_rows=baseline_rows)
    fw, bw = core.FACE_WEIGHT, core.BODY_WEIGHT
    core.apply_scale(rows, scale, fw, bw, gold_select=False)
    has_gold, has_face = refs.has_gold, refs.face is not None
    for r in rows:
        if has_face and r["face"] is None:
            r["overall"] = None  # no face score: never the body score alone
        r["overall_second"] = (core.combine(r["gold"], r["body"], fw, bw)
                               if has_gold and r["gold"] is not None else None)

    groups = []
    for name in dict.fromkeys(img["group"] for img in images):
        members = [(r, img) for r, img in zip(rows, images) if img["group"] == name]
        counted_rows = [r for r, img in members if not img["baseline"]] or [r for r, _ in members]
        s = core.summarize(counted_rows, scale, fw, bw, gold_select=False)
        overall = None if has_face and s["face"] is None else s["overall"]
        second = core.combine(s["gold"], s["body"], fw, bw) if has_gold and s["gold"] is not None else None
        groups.append({"group": name, "pictures": s["images"], "face": _num(s["face"]), "secondFace": _num(s["gold"]),
                       "body": _num(s["body"]), "overall": _num(overall), "overallSecond": _num(second),
                       "min": _num(s["overall_min"]), "max": _num(s["overall_max"]), "withFace": s["face_count"]})

    def note_for(r):
        if r["face_skipped"]:
            return r["face_skipped"]
        return "no face" if has_face and r["face_raw"] is None else ""

    appearance = _const("bodysim", "APPEARANCE_MODEL")
    face_used, body_used = _used_references(refs)
    base_floor = scale.sources["face" if has_face else "body"]["floor"] if (has_face or refs.body is not None) else ""
    result = {
        "contract": CONTRACT, "version": _version(), "secondFace": bool(has_gold),
        "zeroPoint": "baseline" if str(base_floor).startswith("baseline") else "default",
        "references": {"faceFound": len(face_found), "faceGiven": len(face_given), "faceUsed": refs.face_count,
                       "bodyFound": len(body_found), "bodyGiven": len(body_given), "bodyUsed": refs.body_count},
        "weights": {"face": fw, "body": bw},
        "scale": {"face": [_num(x, 3) for x in scale.face],
                  "secondFace": [_num(x, 3) for x in scale.gold] if has_gold and scale.gold is not None else None,
                  "body": [_num(x, 3) for x in scale.body] if refs.body is not None else None},
        "signature": make_signature(refs, scale, has_gold, face_used, body_used, appearance),
        "notes": notes,
        "images": [{"id": img["id"], "face": _num(r["face"]), "secondFace": _num(r["gold"]), "body": _num(r["body"]),
                    "overall": _num(r["overall"]), "overallSecond": _num(r["overall_second"]),
                    "faces": int(r["faces"] or 0), "faceNote": note_for(r)} for r, img in zip(rows, images)],
        "groups": groups}
    write_json_atomic(out_path, result)
    return result


def write_json_atomic(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, ensure_ascii=False, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def cmd_score(args) -> int:
    if not args.request or not args.out:
        raise Fail("bad-request", "score needs --request and --out.")
    req = read_request(args.request)
    progress = Progress()
    progress.start()
    try:
        run_score(req, Path(args.out), _models_dir(args.models_dir), progress)
    finally:
        progress.stop()
    emit({"event": "done"})
    return 0


# ---------------------------------------------------------------- entry


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Fail("bad-request", f"Wrong command line: {message}")

    def exit(self, status=0, message=None):
        raise Fail("bad-request", "Wrong command line.")


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="python -m rulztrainer.scorecli", add_help=False)
    p.add_argument("command", choices=["check", "download", "score"])
    p.add_argument("--models-dir")
    p.add_argument("--request")
    p.add_argument("--out")
    p.add_argument("--watch-stdin", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        args = build_parser().parse_args(argv)
        if args.watch_stdin:
            _watch_stdin()
        return {"check": cmd_check, "download": cmd_download, "score": cmd_score}[args.command](args)
    except Fail as f:
        emit({"event": "error", "code": f.code, "message": f.message})
        return EXIT_ERROR
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        emit({"event": "error", "code": "failed", "message": f"The scoring stopped: {_one_line(e)}"})
        return EXIT_ERROR


if __name__ == "__main__":
    _bootstrap(sys.argv[1:])
    code = main()
    try:
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass
    os._exit(code)  # native libraries can keep the process alive at a normal exit
