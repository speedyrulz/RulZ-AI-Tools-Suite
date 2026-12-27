"""Talk to a RulZ AI Trainer install: validate a config, queue it locally or on vast.ai, open the WebUI.

Every write goes through the trainer's own Python code, run with the trainer's own interpreter. All subprocesses use
list arguments (no shell), a timeout and captured output. Call these from a worker thread (nicegui run.io_bound),
never from the UI thread.
"""

from __future__ import annotations

import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import _proc, runs, settings

IS_WINDOWS = sys.platform.startswith("win")
HELPER = Path(__file__).resolve().parent / "_trainer_helper.py"
WEBUI_PORT = 7870  # run_webui.bat / run_webui.sh default
VALIDATE_TIMEOUT = 120
QUEUE_TIMEOUT = 120
VAST_TIMEOUT = 300
COMFY_TIMEOUT = 900  # a LoRA copy into WSL (\\wsl.localhost) can be slow
HISTORY_TIMEOUT = 120  # reading a large run history (hundreds of records) through the trainer's own code

WEBUI_NOTE = ("The local queue only advances while the RulZ AI Trainer WebUI runs (it starts the next run when "
              "nothing is running). Open the WebUI to start it.")
VAST_NOTE = ("The vast.ai queue starts the run on the first idle instance, but only while something is watching: "
             "the RulZ AI Trainer WebUI's Fleet tab, or `python scripts/vast/rulz_fleet.py daemon`.")


@dataclass
class TrainerInstall:
    root: Path
    python: Path
    version: str | None
    has_venv: bool = True  # False: the trainer's own Python (its venv folder) is missing and this app's Python runs it


def venv_python(root: Path) -> Path:
    win = root / "venv" / "Scripts" / "python.exe"
    nix = root / "venv" / "bin" / "python"
    if IS_WINDOWS:
        return win if win.exists() else nix
    return nix if nix.exists() else win


def is_trainer_root(root: Path) -> bool:
    return (root / "rulztrainer" / "config.py").is_file()


def read_version(root: Path) -> str | None:
    try:
        text = (root / "rulztrainer" / "__init__.py").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', text)
    return m.group(1) if m else None


def preview_recipe_for(inst: TrainerInstall | None) -> str:
    """The preview recipe to write for this trainer: "fizgig", or "" for one without the setting, which would refuse a
    config naming it. Read from its config.py, so the trainer's version number does not matter. No trainer: "fizgig"."""
    if inst is None:
        return "fizgig"
    path = inst.root / "rulztrainer" / "config.py"
    try:
        return _preview_recipe_in(path, path.stat().st_mtime_ns)
    except OSError:
        return "fizgig"


@lru_cache(maxsize=4)  # the page asks again with every changed input, and config.py is large
def _preview_recipe_in(path: Path, mtime_ns: int) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    return "fizgig" if re.search(r"^\s+preview_recipe\s*:", text, re.M) else ""


def install_from(root: Path) -> TrainerInstall | None:
    """The trainer in this folder, or None when there is none or the folder cannot be read (no permission, a path that is
    too long, a share that refuses): every page asks for it, so an error here would keep the whole app closed."""
    try:
        root = settings.expand(root).resolve()  # absolute: the helper runs with cwd=root and also gets root
        if not is_trainer_root(root):
            return None
        py = venv_python(root)
        has_venv = py.exists()
    except (OSError, ValueError, RuntimeError):
        return None
    if not has_venv:
        py = Path(sys.executable)  # no venv yet: this app's Python, which lacks the trainer's packages (torch, numpy)
    return TrainerInstall(root=root, python=py, version=read_version(root), has_venv=has_venv)


_MISSING_MODULE = re.compile(r"No module named '([^']+)'")


def explain_missing(inst: TrainerInstall, text: str) -> str:
    """A missing-package error from a trainer without its own Python, said in plain words; any other text as it is."""
    m = _MISSING_MODULE.search(text or "")
    if inst.has_venv or not m:
        return text
    return (f"RulZ AI Trainer's own Python was not found (there is no venv folder in {inst.root}), so this needs "
            f"packages it does not have ({m.group(1)}). Install RulZ AI Trainer with its installer, or choose a "
            "trainer folder that has its venv in Settings.")


def _explained(inst: TrainerInstall, data: dict) -> dict:
    if not data.get("ok") and isinstance(data.get("message"), str):
        data = dict(data, message=explain_missing(inst, data["message"]))
    return data


def find_trainer(hint: Path | None = None) -> TrainerInstall | None:
    """The settings path first, then a RulzTrainer folder next to this app (apps/RulzTrainer in the suite)."""
    candidates: list[Path] = []
    if hint:
        candidates.append(Path(hint))
    here = Path(__file__).resolve().parents[1]  # <app>
    candidates.append(here.parent / "RulzTrainer")
    for cand in candidates:
        inst = install_from(cand)
        if inst:
            return inst
    return None


def _run(args: list[str], cwd: Path, timeout: int) -> tuple[int, str]:
    """(exit code, stdout + stderr). Exit code -1: timed out, -2: could not start."""
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    try:
        # run_capture kills the whole process tree on a timeout (not only the direct child)
        done = _proc.run_capture(args, cwd=str(cwd), timeout=timeout, env=env)
    except OSError as e:
        return -2, f"Could not start {args[0]}: {e}"
    if done.timed_out:
        partial = "\n".join(x for x in ((done.stdout or "").strip(), (done.stderr or "").strip()) if x)
        return -1, f"Timed out after {timeout} s." + (f"\n{partial}" if partial else "")
    out = (done.stdout or "").strip()
    err = (done.stderr or "").strip()
    return done.returncode, "\n".join(x for x in (out, err) if x)


def validate(inst: TrainerInstall, cfg_path: Path) -> tuple[bool, str]:
    """TrainConfig.load(path).validate() in the trainer's own Python."""
    code, text = _run([str(inst.python), str(HELPER), "validate", str(inst.root), str(cfg_path)],
                      inst.root, VALIDATE_TIMEOUT)
    if code == 0:
        return True, text or "Valid."
    return False, explain_missing(inst, text) or f"Validation failed (exit {code})."


class QueueResult(tuple):
    """(ok, message) of a queue call. .job: the name the run was queued under (another than asked for when that one
    was taken), None when not known. .unclear: it failed, but the run may be queued all the same."""

    def __new__(cls, ok: bool, message: str, job: str | None = None, unclear: bool = False):
        self = super().__new__(cls, (ok, message))
        self.job, self.unclear = job, unclear
        return self


def queue_local(inst: TrainerInstall, cfg_path: Path, label: str) -> QueueResult:
    """Validate, then TrainQueue(output/_queue.json).add(config, label) through the trainer's own code."""
    code, text = _run([str(inst.python), str(HELPER), "queue", str(inst.root), str(cfg_path), label],
                      inst.root, QUEUE_TIMEOUT)
    answer, job = _json_line(text), None
    if answer:
        text = str(answer.get("message") or "")
        job = str(answer["job"]) if answer.get("job") else None
    if code == 0:
        return QueueResult(True, f"{text}\n{WEBUI_NOTE}", job)
    unclear = code == -1 or (code != -2 and answer is None)  # timed out, or ended without saying what it did
    return QueueResult(False, explain_missing(inst, text) or f"Queueing failed (exit {code}).", unclear=unclear)


def _json_line(text: str) -> dict | None:
    """The last line of a helper's output that is a JSON object with "ok", else None."""
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                data = json.loads(line)
            except ValueError:
                continue
            if isinstance(data, dict) and "ok" in data:
                return data
    return None


def comfy_name(job: str, step: int | None, kind: str) -> str:
    """A clear file name for a checkpoint copied to ComfyUI: <job>_step<step>_<kind>.safetensors (no step part when
    step is None). kind: face | body | combined | best."""
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", str(job or ""))[:80] or "lora"
    kind = re.sub(r"[^A-Za-z0-9_-]", "_", str(kind or "")) or "best"
    middle = f"_step{int(step)}" if step is not None else ""
    return f"{safe}{middle}_{kind}.safetensors"


def _comfy_json(inst: TrainerInstall, args: list[str]) -> dict:
    """Run the helper's comfy command and parse its one JSON line. Never raises."""
    return _helper_json(inst, args, COMFY_TIMEOUT, "Copying took too long and was stopped.")


def _last_answer(inst: TrainerInstall, text: str) -> dict:
    """The last line of a helper's output that is a JSON object with "ok" (explained), else a "no usable answer" one."""
    data = _json_line(text)
    if data:
        return _explained(inst, data)
    tail = text.strip().splitlines()[-1] if text.strip() else ""
    return _explained(inst, {"ok": False, "message": "The RulZ AI Trainer gave no usable answer." + (f" {tail}" if tail else "")})


def _helper_json(inst: TrainerInstall, args: list[str], timeout: int, slow: str) -> dict:
    """Run a helper command that prints one JSON object and parse it ({"ok": False, "message"} on any trouble)."""
    code, text = _run([str(inst.python), str(HELPER), *args], inst.root, timeout)
    if code == -1:
        return {"ok": False, "message": slow}
    if code == -2:
        return {"ok": False, "message": text or "Could not start the RulZ AI Trainer's Python."}
    return _last_answer(inst, text)


def comfy_target(inst: TrainerInstall, src: Path, arch: str, filename: str) -> dict:
    """Where Copy to ComfyUI would put src, and whether that spot is free, holds the same file or a different one.
    arch becomes a sub-folder name, so anything but letters, digits, - and _ (such as ../x from a run's config) is
    dropped and the file goes straight into the loras folder."""
    arch = arch if re.fullmatch(r"[A-Za-z0-9_-]+", str(arch or "")) else ""
    try:
        return _comfy_json(inst, ["comfy-target", str(inst.root), str(src), arch, filename])
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "message": f"{type(e).__name__}: {e}"}


def comfy_copy(inst: TrainerInstall, src: Path, target: str, how: str) -> dict:
    """Copy src to target through the trainer's own code. how: new | replace | keep_both."""
    try:
        return _comfy_json(inst, ["comfy-copy", str(inst.root), str(src), str(target), how])
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "message": f"{type(e).__name__}: {e}"}


DATACHECK_TIMEOUT = 3600  # the check runs on the CPU and may take many minutes on a big set (first run: model downloads)
DATACHECK_STOPPED = "The dataset check was stopped before it finished. No report was made."
DATACHECK_SLOW = "The dataset check took more than an hour and was stopped. No report was made."
_PROGRESS_LINE = re.compile(r"^PROGRESS\s+([0-9.]+)\s*(.*)$")


def dataset_check_report(inst: TrainerInstall, folder: Path | str) -> dict:
    """The trainer's saved dataset check of a folder (helper `datacheck-report`, read-only): {"ok": True, "report":
    {...} or None (never checked)} or {"ok": False, "message"}. The report holds count, created, stale (the photos
    changed since), faces {available, no_face, ambiguous, too_small, cut_off (counts), size_share {bins, counts},
    pose}, framing {headshot, upper, full, unknown}, warnings, unavailable, unreadable. Never raises."""
    try:
        return _helper_json(inst, ["datacheck-report", str(inst.root), str(folder)], HISTORY_TIMEOUT,
                            "Reading the dataset check took too long.")
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "message": f"{type(e).__name__}: {e}"}


def _resolution_args(resolutions) -> list[str]:
    values = []
    for m in resolutions or []:
        if isinstance(m, bool) or not isinstance(m, (int, float)) or not math.isfinite(float(m)) or float(m) <= 0:
            continue
        values.append(float(m))
    return ["--resolutions", ",".join(f"{v:g}" for v in sorted(set(values)))] if values else []


def _run_streaming(args: list[str], cwd: Path, timeout: float, env: dict, on_line, cancel) -> tuple[str, int | None, str]:
    """Run args with its stdout read line by line. on_line(line) and cancel() are called from THIS thread, about every
    0.2 s. Returns (state, exit code, all stdout + stderr text); state is "done", "cancelled" or "timeout" (the whole
    process tree is killed for the last two). Raises OSError when the command cannot be started."""
    proc = subprocess.Popen(args, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, **_proc.own_group(IS_WINDOWS))
    lines: queue.Queue = queue.Queue()
    err_chunks: list[bytes] = []

    def read_out():
        try:
            for raw in iter(proc.stdout.readline, b""):
                lines.put(raw.decode("utf-8", "replace").rstrip("\r\n"))
        except (OSError, ValueError):
            pass

    threads = [threading.Thread(target=read_out, daemon=True),
               threading.Thread(target=_proc._reader, args=(proc.stderr, err_chunks), daemon=True)]
    for t in threads:
        t.start()
    seen: list[str] = []

    def drain():
        while True:
            try:
                line = lines.get_nowait()
            except queue.Empty:
                return
            seen.append(line)
            try:
                on_line(line)
            except Exception:  # noqa: BLE001 - a failing callback must not stop the run
                pass

    state = "done"
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                proc.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                pass
            drain()
            try:
                stop = bool(cancel and cancel())
            except Exception:  # noqa: BLE001
                stop = False
            if stop or time.monotonic() >= deadline:
                state = "cancelled" if stop else "timeout"
                _proc.kill_tree(proc)
                try:
                    proc.wait(timeout=_proc._GRACE)
                except subprocess.TimeoutExpired:
                    pass
                break
    except BaseException:
        _proc.kill_tree(proc)
        raise
    for t in threads:
        t.join(_proc._GRACE)
    drain()
    err = _proc._text(err_chunks).strip()
    return state, proc.returncode, "\n".join(x for x in ("\n".join(seen).strip(), err) if x)


def dataset_check_run(inst: TrainerInstall, folder: Path | str, resolutions=None, progress=None, cancel=None,
                      timeout: float = DATACHECK_TIMEOUT) -> dict:
    """Run the trainer's own dataset check on a folder (helper `datacheck-run`) on the CPU: the trainer's Python with
    the trainer root as working folder, CUDA_VISIBLE_DEVICES=-1, the trainer's models folder (it may download the
    detector models on the first run) and no control folder, so the check.json it saves is the one the trainer's
    Dataset page would make. resolutions: megapixels of the run (None: 1 MP). progress(fraction, text) and cancel()
    are called from the calling thread about every 0.2 s; cancel() answering True kills the whole process tree.
    Returns {"ok": True, "report": {...}} (as dataset_check_report) or {"ok": False, "message", "cancelled": bool,
    "timed_out": bool}; a stop or timeout never gives a half report. Never raises. Call it from a worker thread."""
    args = [str(inst.python), str(HELPER), "datacheck-run", str(inst.root), str(folder), *_resolution_args(resolutions)]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
               CUDA_VISIBLE_DEVICES="-1")  # on this PC an empty value is ignored by torch; -1 hides every GPU

    def on_line(line: str) -> None:
        m = _PROGRESS_LINE.match(line)
        if m and progress:
            try:
                fraction = min(1.0, max(0.0, float(m.group(1))))
            except ValueError:
                return
            progress(fraction, m.group(2).strip())

    try:
        state, code, text = _run_streaming(args, inst.root, timeout, env, on_line, cancel)
    except OSError as e:
        return {"ok": False, "message": f"Could not start {args[0]}: {e}"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "message": f"{type(e).__name__}: {e}"}
    if state == "cancelled":
        return {"ok": False, "cancelled": True, "message": DATACHECK_STOPPED}
    if state == "timeout":
        return {"ok": False, "timed_out": True, "message": DATACHECK_SLOW}
    return _last_answer(inst, text)


# (trainer root) -> (cache key, the helper's answer); only ok answers are kept
HISTORY_CACHE: dict[str, tuple[tuple, dict]] = {}
_HISTORY_LOCK = threading.Lock()


def _folder_signature(folder: str) -> tuple:
    """Names, mtimes and sizes of the *.json files in the history folder (the runs, _votes.json and the like); () when
    it cannot be listed. Cheap: no file is opened."""
    if not folder:
        return ()
    try:
        out = []
        for entry in os.scandir(folder):
            if entry.name.lower().endswith(".json") and entry.is_file():
                st = entry.stat()
                out.append((entry.name, st.st_mtime_ns, st.st_size))
        return tuple(sorted(out))
    except OSError:
        return ()


def _file_signature(path: str) -> tuple:
    if not path:
        return ()
    try:
        st = os.stat(path)
    except OSError:
        return ("missing",)
    return (st.st_mtime_ns, st.st_size)


def _status_paths(answer: dict) -> tuple:
    """The run folders' status.json files the helper read for the aliases (an older helper lists none)."""
    paths = answer.get("status_files")
    return tuple(str(p) for p in paths if isinstance(p, str) and p) if isinstance(paths, list) else ()


def _status_signature(answer: dict) -> tuple:
    """(path, mtime_ns, size) of each status file the answer depends on, (path, "missing") for one not there."""
    return tuple((path, *_file_signature(path)) for path in _status_paths(answer))


def _history_key(inst: TrainerInstall, answer: dict) -> tuple:
    """What decides the answer: the trainer (root, version), the history folder the trainer uses, the trainer's
    storage.json (where the user's choice of that folder is kept), the folder's *.json files, the run folders'
    status.json files the helper read (a changed, new or removed one changes a run's alias) and, last, the history
    folder's own mtime and size (a run file deleted while the helper ran changes it, see _recent)."""
    folder = str(answer.get("history_dir") or "")
    return (str(inst.root), inst.version, folder, _file_signature(str(answer.get("storage_file") or "")),
            _folder_signature(folder), _status_signature(answer), _file_signature(folder))


def history_runs(inst: TrainerInstall) -> dict:
    """The user's runs and blind votes from the trainer's history (the helper's `history` command, read-only):
    {"ok": True, "history_dir", "storage_file", "votes": bool, "runs": [...], "status_files": [...]} or
    {"ok": False, "message"}. Never
    raises. The answer is kept per trainer and reused while nothing it depends on changed (_history_key); the first
    call always asks the helper."""
    root = str(inst.root)
    with _HISTORY_LOCK:
        cached = HISTORY_CACHE.get(root)
    before = None  # the key taken BEFORE the helper runs (known once a first answer named the folder)
    if cached is not None:
        try:
            before = _history_key(inst, cached[1])
            if before == cached[0]:
                return cached[1]
        except Exception:  # noqa: BLE001 - recompute
            before = None
    started_ns = time.time_ns()
    try:
        answer = _helper_json(inst, ["history", root], HISTORY_TIMEOUT, "Reading your runs took too long.")
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "message": f"{type(e).__name__}: {e}"}
    if not answer.get("ok"):
        return answer
    if not isinstance(answer.get("runs"), list):
        return {"ok": False, "message": "The RulZ AI Trainer gave no usable answer."}
    try:
        after = _history_key(inst, answer)
    except Exception:  # noqa: BLE001 - nothing cached
        return answer
    if before is not None and before[:4] == after[:4] and _status_paths(cached[1]) == _status_paths(answer):
        key = before  # a file changed while the helper ran differs from this key, so the next call asks again
    elif _recent(after, started_ns):
        return answer  # first answer for this folder and something changed while it was read: not kept
    else:
        key = after
    with _HISTORY_LOCK:
        HISTORY_CACHE[root] = (key, answer)
    return answer


# a file this close before the helper started may have been written while it ran (coarse file system clocks)
HISTORY_CLOCK_SLACK_NS = 2_000_000_000


def _recent(key: tuple, started_ns: int) -> bool:
    """Does the key hold a file time at or after the helper's start (less the slack)? The history folder's own time
    counts too: a run file deleted while the helper ran leaves no file time, only the folder's."""
    limit = started_ns - HISTORY_CLOCK_SLACK_NS
    storage, files, statuses = key[3], key[4], key[5]
    folder = key[6] if len(key) > 6 else ()
    times = [t for _, t, _ in files] + ([storage[0]] if len(storage) == 2 else [])
    times += [s[1] for s in statuses if len(s) == 3]
    times += [folder[0]] if len(folder) == 2 else []
    return any(t >= limit for t in times)


FLEET_EXIT = {1: "refused", 2: "timed out", 3: "unreachable (no instance reachable)", -1: "timed out"}


def fleet_command(inst: TrainerInstall, cfg_path: Path, job: str, datasets: list[Path],
                  upload_files: bool = False) -> list[str]:
    """rulz_fleet.py queue add ... --push FOLDER: the fleet copies the folders to the instance and points the
    config's dataset paths at the copy. upload_files: also send the other files of this PC the config names; only after
    the user saw their list (needs_upload_ok)."""
    cmd = [str(inst.python), str(inst.root / "scripts" / "vast" / "rulz_fleet.py"), "queue", "add",
           "--job", job, "--config", str(cfg_path), "--label", "RulZ AI Trainer Optimizer"]
    for folder in datasets:
        cmd += ["--push", str(folder)]
    if upload_files:
        cmd.append("--upload-local-files")
    return cmd


def needs_upload_ok(text: str) -> str | None:
    """When the fleet tool refused because the config names other files of this PC (references in another folder, a
    local model file): its list of them, to show and ask about. None for any other answer."""
    m = re.search(r"would upload these from this computer[^\n]*\n(.*?)\n[^\n]*--upload-local-files", text or "", re.S)
    return m.group(1).strip("\n") if m else None


def queue_vast(inst: TrainerInstall, cfg_path: Path, job: str, datasets: list[Path],
               upload_files: bool = False) -> QueueResult:
    script = inst.root / "scripts" / "vast" / "rulz_fleet.py"
    if not script.is_file():
        return QueueResult(False, f"{script} not found: this RulZ AI Trainer has no vast.ai fleet tool.")
    code, text = _run(fleet_command(inst, cfg_path, job, datasets, upload_files), inst.root, VAST_TIMEOUT)
    if code == 0:
        names = _queued_names(text)
        new = names[0] if len(names) == 1 else None
        summary = f"Queued on vast.ai: {', '.join(names)}." if names else text or "Queued on vast.ai."
        if new and new != job:
            summary += f"\nIt is named '{new}' because '{job}' was taken."
        return QueueResult(True, f"{summary}\n{VAST_NOTE}", new)
    reason = FLEET_EXIT.get(code, f"failed (exit {code})")
    unclear = code not in (1, 3, -2)  # timed out, or ended in a way the fleet tool does not name
    return QueueResult(False, f"vast.ai queue {reason}: {text}".strip(), unclear=unclear)


def _queued_names(text: str) -> list[str]:
    """The job names the fleet tool says it queued (queued[].job of the JSON it prints), [] when it cannot be read."""
    try:  # the first object only: the list of sent files may follow it
        data = json.JSONDecoder().raw_decode(text[text.index("{"):])[0]
        return [str(q["job"]) for q in data.get("queued", []) if q.get("job")]
    except (ValueError, AttributeError, KeyError, TypeError):
        return []


def _dph(value) -> float | None:
    """Dollars per hour as a float when it is a finite number above 0, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    return num if math.isfinite(num) and num > 0 else None


def fleet_instances() -> list[dict]:
    """The instances the fleet knows (read-only, from ~/.rulz_vast/fleet/state.json): id, label, gpu, status, gone,
    enabled, dph (dollars per hour, None when unknown)."""
    try:
        data = json.loads((runs.vast_home() / "fleet" / "state.json").read_text(encoding="utf-8"))
        raw = data.get("instances", {})
    except (OSError, ValueError, AttributeError):
        return []
    if not isinstance(raw, dict):
        return []
    out = []
    for key, inst in raw.items():
        if not isinstance(inst, dict):
            continue
        out.append({"id": inst.get("id", key), "label": inst.get("label") or "", "gpu": inst.get("gpu") or "",
                    "status": inst.get("status") or "", "gone": bool(inst.get("gone")),
                    "enabled": inst.get("enabled", True), "dph": _dph(inst.get("dph"))})
    return out


def webui_running(port: int = WEBUI_PORT) -> bool:
    try:
        # no proxy: a proxy set for this PC cannot reach (or answers for) 127.0.0.1
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/", timeout=1.5):
            return True
    except Exception:  # noqa: BLE001
        return False


def open_webui(inst: TrainerInstall) -> str:
    """Start run_webui.bat / run_webui.sh unless the WebUI already answers. Returns a message for the user."""
    url = f"http://localhost:{WEBUI_PORT}"
    if webui_running():
        return f"The RulZ AI Trainer WebUI is already running: {url}"
    try:
        if IS_WINDOWS:
            bat = inst.root / "run_webui.bat"
            if not bat.is_file():
                return f"{bat} not found."
            # through a cmd that ends at once: the WebUI is then no child of this app, so Quit in the tray icon menu,
            # which ends everything this app started, never ends the trainer and a run it is training
            subprocess.Popen([os.environ.get("COMSPEC") or "cmd.exe", "/c", "start", "", "cmd", "/c", ".\\run_webui.bat"],
                             cwd=str(inst.root), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            sh = inst.root / "run_webui.sh"
            if not sh.is_file():
                return f"{sh} not found."
            subprocess.Popen(["bash", str(sh)], cwd=str(inst.root), start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    except OSError as e:
        return f"Could not start the WebUI: {e}"
    return f"Starting the RulZ AI Trainer WebUI (it opens {url} in a moment)."
