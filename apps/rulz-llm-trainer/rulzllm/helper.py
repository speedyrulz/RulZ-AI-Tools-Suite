"""The evaluation helper of Train + helper (`gpus.mode train_helper`, M4 contract 2, item 3): a second process on the
second card that answers the probes and scores the preference pairs of every checkpoint while the first card keeps
training.

    python -m rulzllm.helper <job dir> --device cuda:1 [--parent-pid N --parent-start T] [--revision COMMIT]
                             [--dtype bfloat16|float32] [--min-dim N] [--poll SECONDS]

train.py starts it (HelperProcess) once the training card's model is loaded, and stops it when the run ends. It reads the
job's own `config.yaml` (the trainer's copy: eval settings, LoRA shape, data.max_tokens, the model), loads the same base
the trainer prepared (the pinned commit the trainer passes; the prepared int8 / 4-bit folder the trainer wrote) onto its
card with no block swap and a LoRA of the same shape, and then:

* answers the probes and scores the pairs for step 0 once, before any checkpoint exists: the base model (LoRA off) or,
  for a run that continues from an earlier one, the adapter it started from (`<job>/start`);
* watches `checkpoints/step-N`. It takes a checkpoint only once `is_complete`, reads its `lora.safetensors` whole into
  memory and closes it, and loads those tensors into its own LoRA before it uses them, so the trainer's pruning
  (`keep_checkpoints`) can delete the folder at any moment (a read that fails because the folder went is recorded and
  the helper moves on to the newest). When it falls behind (several complete checkpoints it has not done) it skips to
  the newest and records which it skipped (`skipped`). Only when the probes are not due at the newest, it first answers
  those of the newest one behind it that is due (else a steady lag could miss every due checkpoint). A checkpoint the
  trainer saved only because of a new best held-out loss (`extra` in its trainer_state.json) is left alone, as in a run
  on one card: it is looked at again every time, because the trainer makes it an ordinary one when the run ends there.
  Once the trainer asked for a drain, the newest checkpoint is the run's last and is taken whatever it is marked;
* for a checkpoint: the probes when `probes_due` says so (eval.probe_every), and the preference pairs always (in helper
  mode eval.pairs_every is ignored: pairs are scored at checkpoints only); writing the same files the trainer would
  (`probes/step-N.jsonl`, `preference/step-N.json`, each whole or not at all);
* never writes status.json (the trainer is its only writer, and derives `probes` / `preference` from those files); its
  own state is `<job>/helper.json`:

      {"version": 1, "state": starting | loading | idle | evaluating | stopped | crashed, "pid", "device", "dtype",
       "started", "updated", "parent_pid", "model": {"family", "base_format", "layers"}, "current": {"step", "what",
       "since"} | null, "done": [steps], "skipped": [{"step", "why"}], "errors": [text], "evaluating_seconds",
       "probes": {...} | null, "preference": [[step, accuracy, margin, n]], "preference_info": {...} | null,
       "stop": {"requested": drain | now | null, "reason": text | null}, "error": text | null}

Lifetime. The helper exits when the trainer process is gone (its pid AND create time, checked every few seconds by a
watchdog thread, so it never keeps holding the second card), and the answer under way is abandoned (no half file). A
normal end is a request file `<job>/HELPER_STOP`: `drain` (the run ended: finish the checkpoint under way, take the
newest one not done yet if there is one, then exit) or `now` (the run failed: abandon what is under way). The trainer
waits for a drain a bounded time (HELPER_FINISH_SECONDS), then terminates the process. A crash of the helper is logged
in `helper.log` and in helper.json (`state: crashed`) and never fails the run: the trainer notes it in status.json.
"""
from __future__ import annotations

import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # before torch initialises CUDA: the trainer's card numbers

import argparse
import dataclasses
import gc
import json
import logging
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import torch

from . import __version__
from . import checkpoint as ckptio
from . import config as rcfg
from . import starting
from .evals import EvalStop, Evaluator, scan
from .evals import probes as eprobes

log = logging.getLogger("rulzllm")

HELPER_JSON = "helper.json"
HELPER_LOG = "helper.log"
STOP_FILE = "HELPER_STOP"
VERSION = 1
POLL_SECONDS = 2.0  # how often the helper looks for a new checkpoint
PARENT_CHECK_SECONDS = 2.0  # how often it checks that the trainer is still there
HELPER_FINISH_SECONDS = 600.0  # what the trainer waits for a drain before it terminates the helper
APP_DIR = Path(__file__).resolve().parents[1]  # the folder that holds the rulzllm package (on the child's PYTHONPATH)


# ------------------------------------------------------------------------------------------------ processes
def process_alive(pid: int, create_time: float | None = None) -> bool:
    """Whether process `pid` exists and, when `create_time` is given, is the process created at that time (a reused pid
    is another process). A process whose create time cannot be read is not ours: False."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        import psutil
    except ImportError:  # psutil is a requirement; without it only the pid can be checked
        psutil = None
    if psutil is not None:
        try:
            proc = psutil.Process(pid)
            if proc.status() == psutil.STATUS_ZOMBIE:
                return False
            if create_time is not None and abs(proc.create_time() - float(create_time)) > 2.0:
                return False
            return proc.is_running()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False
    if sys.platform == "win32":  # pragma: no cover
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return code.value == 259  # STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:  # pragma: no cover
        os.kill(pid, 0)
        return True
    except ProcessLookupError:  # pragma: no cover
        return False
    except PermissionError:  # pragma: no cover
        return True


def create_time_of(pid: int) -> float | None:
    try:
        import psutil

        return psutil.Process(pid).create_time()
    except Exception:  # noqa: BLE001  (psutil missing, no such process, access denied)
        return None


def read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def stop_request(job) -> str | None:
    """The request in `<job>/HELPER_STOP`: "drain", "now", or None when there is no file."""
    try:
        text = (Path(job) / STOP_FILE).read_text(encoding="utf-8").strip().lower()
    except OSError:
        return None
    return "now" if text == "now" else "drain"


# ------------------------------------------------------------------------------------------------ the helper process
class Helper:
    """What `python -m rulzllm.helper` runs (module docstring). `parent` is (pid, create_time) of the trainer, None for
    a helper that never looks (tests). `watchdog` starts the thread that ends the process when the parent is gone
    (main() only). `poll_seconds` and `parent_check_seconds` are the intervals (tests make them short)."""

    def __init__(self, job, *, device, dtype: torch.dtype | None = None, min_dim: int | None = None,
                 revision: str | None = None, parent: tuple[int, float | None] | None = None, watchdog: bool = False,
                 poll_seconds: float = POLL_SECONDS, parent_check_seconds: float = PARENT_CHECK_SECONDS):
        self.job = Path(job)
        self.device = torch.device(device)
        self.dtype = dtype or (torch.bfloat16 if self.device.type == "cuda" else torch.float32)
        self.min_dim, self.revision, self.parent = min_dim, revision, parent
        self.poll_seconds, self.parent_check_seconds = float(poll_seconds), float(parent_check_seconds)
        self.cfg = None
        self.model = self.info = self.lora = self.evaluator = None
        self.state = "starting"
        self.started = time.time()
        self.current: dict | None = None
        self.finished: set[int] = set()  # checkpoints done, skipped or found gone
        self.extras: set[int] = set()  # checkpoints saved only because of a new best held-out loss, when last looked at
        self.done: list[int] = []
        self.skipped: list[dict] = []
        self.errors: list[str] = []
        self.eval_seconds = 0.0
        self.stop_reason: str | None = None
        self.error: str | None = None
        self.model_facts: dict | None = None
        self._last_parent_check = 0.0
        self._parent_ok = True
        self._stop_seen: str | None = None
        self._lock = threading.Lock()
        self._watchdog = bool(watchdog)

    # ---- helper.json
    def write(self, **fields) -> None:
        """Replace helper.json whole (the trainer reads it), with the evaluation fields the files give."""
        from .common.atomic import writing

        for k, v in fields.items():
            setattr(self, k, v)
        res = scan(self.job)
        pinfo = self.evaluator.pair_info if self.evaluator is not None else None
        data = {"version": VERSION, "state": self.state, "pid": os.getpid(), "device": str(self.device),
                "dtype": str(self.dtype).replace("torch.", ""), "started": self.started, "updated": time.time(),
                "parent_pid": self.parent[0] if self.parent else None, "model": self.model_facts,
                "current": self.current, "done": sorted(self.done), "skipped": list(self.skipped),
                "errors": self.errors[-20:], "evaluating_seconds": round(self.eval_seconds, 3),
                "probes": res["probes"], "preference": res["preference"], "preference_info": pinfo,
                "probe_info": self.evaluator.probe_info if self.evaluator is not None else None,
                "stop": {"requested": self._stop_seen, "reason": self.stop_reason}, "error": self.error}
        with self._lock:
            try:
                with writing(self.job / HELPER_JSON) as tmp:
                    Path(tmp).write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
            except OSError as e:  # a status that cannot be written must not stop the helper
                log.warning("could not write %s: %s", HELPER_JSON, e)

    # ---- lifetime
    def parent_alive(self) -> bool:
        """Whether the trainer is there (checked at most every parent_check_seconds). True without a parent."""
        if self.parent is None:
            return True
        now = time.monotonic()
        if now - self._last_parent_check >= self.parent_check_seconds:
            self._last_parent_check = now
            self._parent_ok = process_alive(*self.parent)
        return self._parent_ok

    def stop_kind(self) -> str | None:
        kind = stop_request(self.job)
        if kind is not None and self._stop_seen is None:
            self._stop_seen = kind
            log.info("Stop requested by the trainer: %s", kind)
        return kind

    def check(self) -> None:
        """The evaluator's should_stop: abandon the answer under way when the trainer is gone, or asked to stop now."""
        if not self.parent_alive():
            self.stop_reason = "the trainer process is gone"
            raise EvalStop(self.stop_reason)
        if self.stop_kind() == "now":
            self.stop_reason = "the trainer asked the helper to stop now"
            raise EvalStop(self.stop_reason)

    def _start_watchdog(self) -> None:
        """A daemon thread that ends the process once the trainer is gone, whatever the helper is doing (loading the
        model, a long prompt): the second card is free the moment the process is."""
        def watch():
            while True:
                time.sleep(self.parent_check_seconds)
                if self.parent is not None and not process_alive(*self.parent):
                    log.warning("The trainer process is gone: the helper exits")
                    self.stop_reason = "the trainer process is gone"
                    self.state = "stopped"
                    self.current = None
                    try:
                        self.write()
                    finally:
                        os._exit(0)

        threading.Thread(target=watch, name="helper-watchdog", daemon=True).start()

    # ---- the model
    def free(self) -> None:
        gc.collect()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def load(self) -> None:
        """The same base the trainer trains on (no block swap, the whole model on this card), a LoRA of the run's shape,
        and the Evaluator over them."""
        from . import train
        from .model import inject_lora
        from .model import load as load_model
        from .model.load import resolve_source

        self.cfg = cfg = rcfg.load(self.job / "config.yaml")
        model_cfg = dataclasses.replace(cfg.model, revision=self.revision) if self.revision else cfg.model
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        train.apply_vram_limit(self.device, cfg.memory.vram_limit_gb)
        src = resolve_source(model_cfg.path, weights=False, revision=getattr(model_cfg, "revision", None))
        memory = dataclasses.replace(cfg.memory, block_swap=0)
        kw = {"min_dim": int(self.min_dim)} if self.min_dim else {}
        loaded = load_model(model_cfg, memory, self.device, log=log, dtype=self.dtype, source=src, **kw)
        self.model, self.info = loaded.model, loaded.info
        self.lora = inject_lora(self.model, cfg.lora, self.info)
        self.model.eval()
        self.model_facts = {"family": self.info.family, "base_format": self.info.base_format,
                            "layers": self.info.n_layers}
        build = None
        try:  # the run's own split (the trainer's data cache): which requests it trains on, so no such pair is scored
            if cfg.eval.pairs:  # (only the pairs need it, and it is the whole tokenized dataset)
                build = train.build_data(cfg, self.job, write=False, src=src,
                                         start=starting.read(self.job) if cfg.start.run else None)
        except Exception as e:  # noqa: BLE001  (pairs beside a training source are then not scored; probes go on)
            self.errors.append(f"the run's data split could not be read: {type(e).__name__}: {e}"[:300])
            log.warning("%s", self.errors[-1])
        self.evaluator = Evaluator(cfg, self.job, model=self.model, info=self.info, lora=self.lora,
                                   tokenizer=loaded.tokenizer, device=self.device, max_tokens=int(cfg.data.max_tokens),
                                   should_stop=self.check, on_oom=self.free, build=build)
        for note in self.evaluator.prepare():
            log.info("%s", note)
        self.evaluator.build = None  # the pairs are chosen: a second copy of the trainer's dataset is not kept
        self.errors.extend(self.evaluator.errors)

    # ---- work
    def timed(self, what: str, step: int, fn) -> None:
        """fn() with the helper's state saying what it is doing, its seconds counted."""
        self.write(state="evaluating", current={"step": int(step), "what": what, "since": time.time()})
        t0 = time.perf_counter()
        try:
            fn()
        finally:
            self.eval_seconds += time.perf_counter() - t0
            self.current = None

    def run_base(self) -> None:
        """Probes and pairs for step 0 once (a restarted helper finds them on disk): the base model, or the adapter a
        continued run started from, which goes into this card's LoRA first."""
        ev = self.evaluator
        if self.cfg.start.run and not self._outputs_complete(0):
            try:
                starting.apply(starting.read(self.job), self.lora)
            except starting.StartRefused as e:  # (nothing else needs that file once the run has a checkpoint)
                self.errors.append(f"step 0 is not evaluated: {e}"[:300])
                log.warning("%s", self.errors[-1])
                self.write(state="idle")
                return
        if ev.has_probes and not ev.probes_done(0):
            self.timed("probes", 0, lambda: ev.run_probes(0))
        if ev.has_pairs and not ev.preference_done(0):
            self.timed("preference", 0, lambda: ev.run_preference(0))
        self.write(state="idle")

    def _outputs_complete(self, step: int) -> bool:
        ev = self.evaluator
        return (not ev.has_probes or ev.probes_done(step)) and (not ev.has_pairs or ev.preference_done(step))

    def is_extra(self, step: int) -> bool:
        """Whether checkpoint `step` was saved only because of a new best held-out loss. Read again every time: it is an
        ordinary one once the run ended there."""
        try:
            extra = ckptio.read_state(ckptio.step_dir(self.job, step)).get("extra") is True
        except Exception:  # noqa: BLE001  (locked, or deleted just now: what it was when last looked at)
            return step in self.extras
        (self.extras.add if extra else self.extras.discard)(step)
        return extra

    def read_checkpoint(self, step: int) -> tuple[dict, dict] | str:
        """(trainer_state, LoRA tensors) of checkpoint `step`, copied whole into memory; or the reason it cannot be
        read (a folder the trainer pruned meanwhile)."""
        from safetensors.torch import load as load_safetensors

        ck = ckptio.step_dir(self.job, step)
        try:
            state = ckptio.read_state(ck)
            data = (ck / ckptio.LORA_FILE).read_bytes()
        except Exception as e:  # noqa: BLE001  (gone, locked, half deleted: all the same to a reader)
            return f"{type(e).__name__}: {e}"
        try:
            return state, load_safetensors(data)
        except Exception as e:  # noqa: BLE001
            return f"unreadable LoRA file ({type(e).__name__}: {e})"

    def probes_wanted(self, step: int, total: int) -> bool:
        """Whether checkpoint `step` still needs its probes answered (`total`: the run's steps, 0 = not known)."""
        ev, cfg = self.evaluator, self.cfg
        return (ev.has_probes and not ev.probes_done(step) and eprobes.probes_due(
            step, save_every=int(cfg.train.save_every or 0), probe_every=int(cfg.eval.probe_every), total=total))

    def due_behind(self, newest: int, behind: list[int]) -> int | None:
        """When the probes are not due at `newest`: the newest step of `behind` whose probes are due, else None."""
        try:
            total = int(ckptio.read_state(ckptio.step_dir(self.job, newest)).get("total_steps") or 0)
        except Exception:  # noqa: BLE001  (gone already: evaluate_checkpoint records that; the grid decides here)
            total = 0
        if not behind or self.probes_wanted(newest, total):
            return None
        return next((s for s in reversed(behind) if self.probes_wanted(s, total)), None)

    def evaluate_checkpoint(self, step: int, *, pairs: bool = True) -> str:
        """Everything the config asks of checkpoint `step` (without `pairs`: its probes only): returns "done",
        "nothing" (not due, nothing to do) or "gone" (the folder was pruned, or unreadable, before it could be
        read)."""
        ev = self.evaluator
        got = self.read_checkpoint(step)
        if isinstance(got, str):
            self.skipped.append({"step": int(step), "why": f"the checkpoint could not be read ({got[:160]})"})
            log.warning("Checkpoint step-%d could not be read (%s): skipped", step, got[:160])
            return "gone"
        state, raw = got
        total = int(state.get("total_steps") or 0)
        need_probes = self.probes_wanted(step, total)
        need_pairs = pairs and ev.has_pairs and not ev.preference_done(step)
        if not (need_probes or need_pairs):
            return "nothing"
        self.lora.load_raw(raw)  # copied into this card's LoRA: the checkpoint folder is no longer needed
        del raw
        if need_probes:
            self.timed("probes", step, lambda: ev.run_probes(step))
        if need_pairs:
            self.timed("preference", step, lambda: ev.run_preference(step))
        return "done"

    def cycle(self) -> str:
        """One look at the job: "worked", "idle" or "exit"."""
        kind = self.stop_kind()
        if kind == "now":
            self.stop_reason = self.stop_reason or "the trainer asked the helper to stop now"
            return "exit"
        steps = ckptio.list_steps(self.job)
        todo = []
        for s in steps:
            if s in self.finished:
                continue
            if self._outputs_complete(s):
                self.finished.add(s)
                if s not in self.done:
                    self.done.append(s)
                continue
            if self.is_extra(s) and not (kind == "drain" and s == steps[-1]):
                continue
            todo.append(s)
        if not todo:
            return "exit" if kind == "drain" else "idle"
        newest, behind = todo[-1], todo[:-1]
        due = self.due_behind(newest, behind)
        for s in behind:  # fallen behind: the older ones are not worth catching up on
            if s == due:
                continue
            self.finished.add(s)
            self.skipped.append({"step": int(s), "why": f"fell behind: skipped to the newest checkpoint, step-{newest}"})
            log.info("Behind: step-%d skipped, going to step-%d", s, newest)
        for step in ([] if due is None else [due]) + [newest]:  # (the older one first: it is pruned sooner)
            try:
                result = self.evaluate_checkpoint(step, pairs=step == newest)
            except EvalStop:
                raise
            except Exception as e:  # noqa: BLE001  (this checkpoint failed: recorded, the next one is tried)
                msg = f"step-{step}: {type(e).__name__}: {e}"
                log.error("%s\n%s", msg, traceback.format_exc())
                self.errors.append(msg[:300])
                result = "error"
            self.finished.add(step)
            if result in ("done", "nothing") and step not in self.done:
                self.done.append(step)
        self.write(state="idle")
        return "worked"

    def sleep(self, seconds: float) -> None:
        """Wait up to `seconds`, waking early for a stop request and checking the parent."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if not self.parent_alive():
                return
            if stop_request(self.job) is not None:
                return
            time.sleep(min(0.2, max(0.0, end - time.monotonic())))

    def run(self) -> int:
        """Load, base, then watch checkpoints until a stop request or the trainer's end. Returns the exit code: 0 for
        every kind of stop, 1 for a crash (helper.json says so; nothing of this reaches the run)."""
        try:
            self.write(state="loading")
            if self._watchdog:
                self._start_watchdog()
            self.check()
            self.load()
            self.write(state="idle")
            self.run_base()
            while True:
                self.check_alive_or_stop()
                what = self.cycle()
                if what == "exit":
                    break
                if what == "idle":
                    self.sleep(self.poll_seconds)
            self.stop_reason = self.stop_reason or ("drained: the run ended" if self._stop_seen == "drain" else None)
            self.write(state="stopped", current=None)
            log.info("The helper is done (%s)", self.stop_reason)
            return 0
        except EvalStop as e:
            self.stop_reason = self.stop_reason or str(e)
            log.warning("The helper stops: %s", self.stop_reason)
            self.write(state="stopped", current=None)
            return 0
        except BaseException as e:  # noqa: BLE001  (a crash: logged and recorded, never raised into the run)
            self.error = f"{type(e).__name__}: {e}"
            log.error("The helper crashed: %s\n%s", self.error, traceback.format_exc())
            self.write(state="crashed", current=None)
            return 1

    def check_alive_or_stop(self) -> None:
        if not self.parent_alive():
            self.stop_reason = "the trainer process is gone"
            raise EvalStop(self.stop_reason)


# ------------------------------------------------------------------------------------------------ the trainer's side
class HelperProcess:
    """The trainer's handle on the helper process: start, ask it to stop, wait, terminate, and read its helper.json.
    `device` is the helper card as torch names it in this process ("cuda:1"; "cpu" in tests)."""

    def __init__(self, job, device: str, *, dtype: str | None = None, min_dim: int | None = None,
                 revision: str | None = None, finish_seconds: float = HELPER_FINISH_SECONDS, poll_seconds: float | None = None,
                 python: str | None = None):
        self.job, self.device = Path(job), str(device)
        self.dtype, self.min_dim, self.revision = dtype, min_dim, revision
        self.finish_seconds = float(finish_seconds)
        self.poll_seconds = poll_seconds
        self.python = python or sys.executable
        self.proc: subprocess.Popen | None = None
        self.stop_requested: str | None = None
        self.result: str | None = None  # finished | timeout | crashed | not started
        self._log = None
        self._json_cache: tuple | None = None
        self._crash_reported = False

    def command(self) -> list[str]:
        cmd = [self.python, "-m", "rulzllm.helper", str(self.job), "--device", self.device, "--parent-pid",
               str(os.getpid())]
        start = create_time_of(os.getpid())
        if start is not None:
            cmd += ["--parent-start", repr(start)]
        if self.dtype:
            cmd += ["--dtype", self.dtype]
        if self.min_dim:
            cmd += ["--min-dim", str(int(self.min_dim))]
        if self.revision:
            cmd += ["--revision", str(self.revision)]
        if self.poll_seconds is not None:
            cmd += ["--poll", str(self.poll_seconds)]
        return cmd

    def start(self) -> None:
        """Start the helper (its output goes to `<job>/helper.log`, appended). A stop request or helper.json of an earlier
        run goes first."""
        for name in (STOP_FILE, HELPER_JSON):
            try:
                (self.job / name).unlink()
            except OSError:
                pass
        # the trainer's own folder is the helper's cwd (the config's relative paths mean the same there); the package is
        # found through PYTHONPATH, so a run from a source folder (no install) works too
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1",
               "PYTHONPATH": os.pathsep.join(p for p in (str(APP_DIR), os.environ.get("PYTHONPATH", "")) if p)}
        kwargs: dict = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # a Ctrl+C in the console spares it
        else:
            kwargs["start_new_session"] = True  # the same: a terminal's Ctrl+C goes to its foreground process group
        self._log = open(self.job / HELPER_LOG, "ab")
        self._log.write(f"--- helper started {time.strftime('%Y-%m-%d %H:%M:%S')} on {self.device} ---\n".encode())
        self._log.flush()
        self.proc = subprocess.Popen(self.command(), cwd=os.getcwd(), stdin=subprocess.DEVNULL, stdout=self._log,
                                     stderr=subprocess.STDOUT, env=env, **kwargs)
        log.info("Evaluation helper started on %s (pid %d, log %s)", self.device, self.proc.pid, HELPER_LOG)

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def exit_code(self) -> int | None:
        return None if self.proc is None else self.proc.poll()

    def request_stop(self, kind: str = "drain") -> None:
        """Ask for a drain (finish the checkpoint under way and the newest one, then exit) or `now`."""
        if kind not in ("drain", "now"):
            raise ValueError(kind)
        if self.stop_requested == "now" or (self.stop_requested == kind):
            return
        self.stop_requested = kind
        try:
            (self.job / STOP_FILE).write_text(kind + "\n", encoding="utf-8")
        except OSError as e:
            log.warning("could not write %s: %s", STOP_FILE, e)

    def crashed(self) -> str | None:
        """Once, the text to log when the helper exited without being asked to; None otherwise."""
        code = self.exit_code()
        if code is None or self.stop_requested is not None or self._crash_reported:
            return None
        self._crash_reported = True
        state = (read_json(self.job / HELPER_JSON) or {})
        return (f"The evaluation helper exited (code {code}, helper.json state {state.get('state')}"
                f"{': ' + str(state['error']) if state.get('error') else ''}); the run goes on without it. "
                f"See {HELPER_LOG}")

    def finish(self, seconds: float | None = None) -> str:
        """Wait for the helper to end after a drain request: "finished" (it exited on its own), "timeout" (it was
        still working after `seconds` and was terminated) or "crashed" (it exited with an error). Never raises."""
        if self.proc is None:
            self.result = "not started"
            return self.result
        seconds = self.finish_seconds if seconds is None else float(seconds)
        try:
            self.proc.wait(timeout=max(0.0, seconds))
            self.result = "finished" if self.proc.returncode == 0 else "crashed"
        except subprocess.TimeoutExpired:
            self.request_stop("now")
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.kill()
            self.result = "timeout"
        self._close_log()
        return self.result

    def stop_now(self, grace: float = 20.0) -> None:
        """The run failed or is leaving: abandon what is under way, wait a little, then terminate."""
        if self.proc is None or self.proc.poll() is not None:
            self._close_log()
            return
        self.request_stop("now")
        try:
            self.proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            self.kill()
        self.result = self.result or "stopped"
        self._close_log()

    def kill(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass

    def _close_log(self) -> None:
        """The process has ended: its log is closed and its stop request (read by nobody now) goes."""
        if self.proc is not None and self.proc.poll() is not None:
            try:
                (self.job / STOP_FILE).unlink()
            except OSError:
                pass
        if self._log is not None:
            try:
                self._log.close()
            except OSError:
                pass
            self._log = None

    def info(self) -> dict:
        """status.json `helper`: helper.json's content (the helper's own account) with `process` ({pid, running,
        exit_code}) and `result` (how the trainer's wait ended) added."""
        path = self.job / HELPER_JSON
        try:
            sig = (path.stat().st_mtime_ns, path.stat().st_size)
        except OSError:
            sig = None
        if self._json_cache is None or self._json_cache[0] != sig:
            self._json_cache = (sig, read_json(path))
        data = dict(self._json_cache[1] or {"state": "starting"})
        data["process"] = {"pid": self.proc.pid if self.proc else None, "running": self.running(),
                           "exit_code": self.exit_code()}
        data["result"] = self.result
        data["device"] = data.get("device") or self.device
        return data


# ------------------------------------------------------------------------------------------------ entry point
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rulzllm.helper", description=(__doc__ or "").splitlines()[0])
    ap.add_argument("job", type=Path, help="the trainer's job dir (config.yaml, checkpoints/)")
    ap.add_argument("--device", default=None, help="this process's card, as torch names it (cuda:1; cpu in tests)")
    ap.add_argument("--parent-pid", type=int, default=None, help="the trainer's pid: the helper exits when it is gone")
    ap.add_argument("--parent-start", type=float, default=None, help="the trainer's process create time (psutil)")
    ap.add_argument("--revision", default=None, help="the commit of a Hugging Face base the trainer resolved")
    ap.add_argument("--dtype", default=None, choices=("bfloat16", "float32"), help="the trainer's load dtype")
    ap.add_argument("--min-dim", type=int, default=None, help="the smallest Linear side that is quantized (tests)")
    ap.add_argument("--poll", type=float, default=POLL_SECONDS, help="seconds between looks at the checkpoints")
    a = ap.parse_args(argv)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S",
                            stream=sys.stderr)
    log.setLevel(logging.INFO)
    device = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    parent = (a.parent_pid, a.parent_start) if a.parent_pid else None
    dtype = getattr(torch, a.dtype) if a.dtype else None
    log.info("RulZ LLM Trainer %s evaluation helper: job %s on %s (parent %s)", __version__, a.job, device,
             parent[0] if parent else "none")
    helper = Helper(a.job, device=device, dtype=dtype, min_dim=a.min_dim, revision=a.revision, parent=parent,
                    watchdog=parent is not None, poll_seconds=a.poll)
    return helper.run()


if __name__ == "__main__":
    raise SystemExit(main())
