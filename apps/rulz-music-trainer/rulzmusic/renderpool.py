# Copied from rulztrainer 4.18.0 apps/RulzTrainer/rulztrainer/renderpool.py
# Adapted for RulZ Music Trainer: workers hold a renderhelper.Renderer (stage + scorer) and render songs, not pictures.
"""Render on this PC with several GPUs: one worker process per GPU, a round's songs dealt across them.

The helper (renderhelper.py) renders a round with one in-process Renderer when it has one GPU. With two or more it uses
this pool: one process per GPU, each holding one Renderer (the family's render-only stage and the scorer, loaded once).
A process and not a thread because the render path has process-global state (attention backend, sdpa flags, default
dtypes, torch.cuda.set_device) and because a process gives all its VRAM back when it dies.

The rules (RT docs/remote-render-contract.md section 5, MT contract section 5 (D) and amendments 2, 3, 11):
- Every worker sets CUDA_DEVICE_ORDER=PCI_BUS_ID and sees only its own GPU (CUDA_VISIBLE_DEVICES=<index>) before torch
  loads; its Renderer is given "cuda:0" (the one card it sees). The Renderer reports the card's name and UUID.
- Workers load one after another (a large model is read into system RAM once at a time). A GPU that fails to load is
  named and left out; the pool is ready when at least one loaded.
- A round's LoRA state is fetched once by the caller and sent to every worker with its chunk.
- A probe round uses FIXED equal contiguous chunks over the live GPUs in device order (every song is seeded on its own,
  so a song's audio does not depend on which chunk it is in). A sample round deals contiguous chunks by each GPU's
  measured seconds per song (EWMA per kind; the first render of a worker is a warm-up; an unmeasured GPU counts as the
  mean of the measured ones).
- A worker renders its chunk and (probe rounds) scores it; the round's renders and records come back in prompt order.
- A worker that errors, exits or does not answer within its cap is killed and dropped for the rest of the run; its chunk
  is dealt again, once, over the others when that is shown to fit in the round's deadline, else the round fails. Every
  worker has answered or been killed when a round returns or raises.
- When the round leaves no GPU, the pool reloads all of them (the next round starts with live GPUs again if any loads).
- On Windows every worker is in a kill-on-close Job Object held by the helper. close() asks each worker to stop and
  kills the ones still there after CLOSE_WAIT seconds.
"""
from __future__ import annotations

import logging
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("rulzmusic")

CONNECT_TIMEOUT = 120.0  # seconds a worker process gets to start and connect back (a hung import never does)
LOAD_TIMEOUT = 2700.0  # seconds a worker gets to load its stage and scoring models (the first time they are downloaded)
POLL = 0.05  # seconds between looks at the workers
CLOSE_WAIT = 5.0  # seconds a worker gets to leave after "stop", then it is killed
HANG_FACTOR = 3.0  # a chunk may take this many times the seconds it is expected to
HANG_FLOOR = 120.0  # ... but never less than this, and never more than the round's deadline
DEFAULT_DEADLINE = 1800.0  # a round that does not say its deadline
EWMA = 0.5  # weight of the newest measurement in a GPU's seconds per song
DEFAULT_RENDERER = "rulzmusic.renderhelper:Renderer"  # MT: C's class (amendment 11), resolved inside the worker


class Stopping(Exception):
    """The helper is stopping: the caller leaves (and the pool kills what is still running)."""


class RoundFailed(Exception):
    """The pool could not render the round; the message says why (it goes to the instance in error.json)."""


# ---------------------------------------------------------------- what needs a process (patched in the tests)


def device_index(device: str) -> int:
    """The PCI-bus-order index of 'cuda:N' (or 'N'). ValueError for anything else."""
    return int(str(device).rsplit(":", 1)[-1])


_JOB = None  # the Job Object handle: held for the life of the helper, closing it (at exit, however it exits) kills the workers


def adopt_process(proc) -> bool:
    """Windows: put the process in a Job Object that kills its members when the helper's last handle to it closes (the
    helper ended, crashed or was terminated). A no-op elsewhere and on any failure (never raises). True when adopted."""
    global _JOB
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class IoCounters(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("ro", "wo", "oo", "rb", "wb", "ob")]

        class Extended(ctypes.Structure):
            _fields_ = [("Basic", Basic), ("Io", IoCounters), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        if _JOB is None:
            job = k32.CreateJobObjectW(None, None)
            if not job:
                return False
            info = Extended()
            info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
                k32.CloseHandle(job)
                return False
            _JOB = job
        return bool(k32.AssignProcessToJobObject(_JOB, wintypes.HANDLE(int(proc._handle))))
    except Exception as e:  # noqa: BLE001 - no job object is a lost safety net, not an error
        log.debug("Could not put the worker in a job object: %s", e)
        return False


class PoolWorkerError(Exception):
    """A worker process failed (it said so, it exited, or its connection broke)."""


class PoolWorker:
    """The parent's end of one worker process. Nothing here blocks: messages are read only when they are there.

    Messages to the worker: ("load", prepare) / ("round", job_id, round, prompts, lora_state, score) / ("stop",).
    Messages from it: ("loaded", info) / ("done", job_id, renders, records, seconds) / ("error", job_id_or_None, text).
    """

    def __init__(self, spec: dict, device: str, log_path: Path, stop=None, on_start=None,
                 connect_timeout: float | None = None):
        import subprocess
        import threading
        from multiprocessing.connection import Listener

        self.device = device
        self.info: dict | None = None
        self.error: PoolWorkerError | None = None
        self.replies: dict = {}
        self._next_id = 1
        self._job = None
        self.conn = None
        self.log_path = Path(log_path)
        key = os.urandom(32)
        listener = Listener(("127.0.0.1", 0), authkey=key)
        root = str(Path(__file__).resolve().parent.parent)
        env = {**os.environ,
               "PYTHONPATH": os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH")) if p),
               "CUDA_DEVICE_ORDER": "PCI_BUS_ID",  # amendment 3: the same numbering as --list-gpus, before torch loads
               "CUDA_VISIBLE_DEVICES": str(device_index(device)),  # the worker sees only its own card (as cuda:0)
               "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
        self.log_file = open(self.log_path, "ab")
        try:
            self.proc = subprocess.Popen([sys.executable, "-m", "rulzmusic.renderpool", "--worker",
                                          str(listener.address[1])], stdin=subprocess.PIPE, stdout=self.log_file,
                                         stderr=subprocess.STDOUT, env=env, cwd=root)
        except BaseException:
            listener.close()
            self.log_file.close()
            raise
        adopt_process(self.proc)
        if on_start:
            on_start(self)
        limit = CONNECT_TIMEOUT if connect_timeout is None else connect_timeout
        try:
            self.proc.stdin.write(key.hex().encode() + b"\n")
            self.proc.stdin.close()
            accepted: list = []

            def accept():
                try:
                    accepted.append(listener.accept())
                except OSError:  # the listener was closed under it (a stop, a timeout): nothing to accept
                    pass

            t = threading.Thread(target=accept, daemon=True)
            t.start()
            end = time.monotonic() + limit
            while t.is_alive():
                t.join(0.5)
                if self.proc.poll() is not None:
                    raise PoolWorkerError(f"the render process exited (code {self.proc.returncode}) before "
                                          f"connecting; see {self.log_path}")
                if stop is not None and stop.is_set():
                    raise Stopping()
                if time.monotonic() > end:
                    raise PoolWorkerError(f"the render process did not connect within {limit:.0f} s; "
                                          f"see {self.log_path}")
            if not accepted:
                raise PoolWorkerError(f"the render process did not connect; see {self.log_path}")
        except BaseException:
            self.kill()
            self.release()
            raise
        finally:
            listener.close()
        self.conn = accepted[0]
        self._send(("load", spec))

    # -- plumbing
    def _send(self, msg) -> None:
        try:
            self.conn.send(msg)
        except Exception as e:  # noqa: BLE001 - a broken pipe, a dead process
            raise PoolWorkerError(f"the render process closed its connection ({type(e).__name__})") from e

    def _pump(self) -> None:
        """Read every message that is there (never waits)."""
        try:
            while self.conn.poll(0):
                msg = self.conn.recv()
                tag = msg[0]
                if tag == "loaded":
                    self.info = dict(msg[1] or {})
                elif tag == "done":
                    self.replies[msg[1]] = msg
                elif tag == "error":
                    if msg[1] is None:
                        self.error = PoolWorkerError(str(msg[2]))
                    else:
                        self.replies[msg[1]] = msg
        except (EOFError, OSError) as e:
            if self.info is None and self.error is None:
                self.error = PoolWorkerError(f"the render process closed its connection; see {self.log_path}")
            elif not self.replies:
                self.error = self.error or PoolWorkerError(f"the render process closed its connection ({type(e).__name__})")

    # -- what the pool uses
    def poll_ready(self) -> bool:
        """True once its renderer has loaded (raises its error); False while it loads. Never waits."""
        if self.info is not None:
            return True
        self._pump()
        if self.error is not None:
            raise self.error
        if self.info is not None:
            return True
        if self.proc.poll() is not None:
            raise PoolWorkerError(f"the render process exited (code {self.proc.returncode}); see {self.log_path}")
        return False

    def submit(self, round_: dict, prompts: list, lora_state, score: bool) -> None:
        job_id = self._next_id
        self._next_id += 1
        self._job = job_id
        self._send(("round", job_id, round_, prompts, lora_state, bool(score)))

    def poll_result(self):
        """(renders, records, seconds) once the chunk is done; None while it renders; raises when the worker failed."""
        job = self._job
        if job is None:
            return None
        self._pump()
        msg = self.replies.pop(job, None)
        if msg is None:
            if self.error is not None:
                raise self.error
            if self.proc.poll() is not None:
                raise PoolWorkerError(f"the render process exited (code {self.proc.returncode}); see {self.log_path}")
            return None
        self._job = None
        if msg[0] == "error":
            raise PoolWorkerError(str(msg[2]))
        return msg[2], msg[3], msg[4]

    def request_stop(self) -> None:
        try:
            self.conn.send(("stop",))
        except Exception:  # noqa: BLE001 - it may be gone already
            pass

    def exited(self) -> bool:
        return self.proc.poll() is not None

    def kill(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass

    def release(self) -> None:
        for f in (getattr(self.conn, "close", None), self.log_file.close):  # (conn: not there while connecting)
            try:
                if f:
                    f()
            except Exception:  # noqa: BLE001
                pass


def spawn_worker(spec: dict, device: str, log_path: Path, stop=None, on_start=None):
    """A started worker process loading its renderer on `device` (returns once it has connected, not once it is ready).
    on_start(worker) is called as soon as the process exists (it is already in the Job Object), so it can be killed
    while it connects; `stop` ends the wait. spec: {"renderer", "stage_factory", "scorer_factory"} as "module:attr"."""
    return PoolWorker(spec, device, log_path, stop=stop, on_start=on_start)


# ---------------------------------------------------------------- the worker process (python -m rulzmusic.renderpool)


def resolve_spec(spec: str):
    """'package.module:attr' -> the object (imported here, in the worker, after its GPU was chosen)."""
    import importlib

    module, _, attr = str(spec).partition(":")
    if not module or not attr:
        raise ValueError(f"not a 'module:attr' name: {spec!r}")
    obj = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def worker_loop(conn, resolve=resolve_spec) -> None:
    """The worker's loop over an open connection: build the Renderer on "load", render (and score) chunks on "round",
    close it on "stop" or when the parent goes away. Errors are sent as text, never raised (the parent decides)."""
    renderer = None
    try:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                return
            tag = msg[0]
            if tag == "stop":
                return
            if tag == "load":
                try:
                    spec = msg[1]
                    cls = resolve(spec.get("renderer") or DEFAULT_RENDERER)
                    stage_factory = resolve(spec["stage_factory"])
                    scorer_factory = resolve(spec["scorer_factory"]) if spec.get("scorer_factory") else None
                    renderer = cls(stage_factory, scorer_factory, "cuda:0")  # the one card this process sees
                    info = renderer.load(spec.get("prepare"))
                    conn.send(("loaded", {k: info.get(k) for k in ("gpu", "vram_gb", "uuid")} if info else {}))
                except BaseException as e:  # noqa: BLE001
                    conn.send(("error", None, "".join(traceback.format_exception_only(type(e), e)).strip() +
                               "\n" + traceback.format_exc()))
                    return
            elif tag == "round":
                _, job_id, round_, prompts, lora_state, score = msg
                try:
                    t0 = time.monotonic()
                    renders = renderer.render(round_, prompts, lora_state)
                    records = renderer.score(round_, renders) if score else []
                    conn.send(("done", job_id, renders, records, time.monotonic() - t0))
                except BaseException as e:  # noqa: BLE001
                    conn.send(("error", job_id, "".join(traceback.format_exception_only(type(e), e)).strip() +
                               "\n" + traceback.format_exc()))
    finally:
        if renderer is not None:
            try:
                renderer.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


def worker_main(argv: list[str]) -> int:
    """Entry of a worker process: the port on argv, the key on stdin (never on a command line). CUDA_DEVICE_ORDER and
    CUDA_VISIBLE_DEVICES are already in its environment (set by the parent): nothing here imports torch."""
    from multiprocessing.connection import Client

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    port = int(argv[argv.index("--worker") + 1])
    key = bytes.fromhex(sys.stdin.readline().strip())
    conn = Client(("127.0.0.1", port), authkey=key)
    worker_loop(conn)
    return 0


# ---------------------------------------------------------------- the split


def fixed_sizes(n_songs: int, n_gpus: int) -> list[int]:
    """The probe rounds' map: equal contiguous chunks over the GPUs in device order (the first n_songs % n_gpus get one
    more). The same for every probe round while the set of GPUs and the number of songs are unchanged."""
    if n_gpus <= 0:
        return []
    base, extra = divmod(max(0, n_songs), n_gpus)
    return [base + (1 if i < extra else 0) for i in range(n_gpus)]


def plan_split(n_songs: int, rates: list[float | None]) -> list[int]:
    """How many of the songs each GPU takes, as contiguous chunks in device order.

    rates: each GPU's measured seconds per song, None when it has none yet (it is given the mean of the measured ones;
    with none measured the split is equal). Shares are proportional to speed (1 / rate), rounded to the nearest by the
    cumulative edge. With fewer songs than GPUs the fastest GPUs take one song each and the rest none; with at least as
    many, every GPU takes at least one (its speed keeps being measured)."""
    k, n = len(rates), max(0, n_songs)
    if k == 0:
        return []
    if n == 0:
        return [0] * k
    measured = [r for r in rates if r and r > 0]
    mean = sum(measured) / len(measured) if measured else 1.0
    speeds = [1.0 / (r if r and r > 0 else mean) for r in rates]
    if n <= k:
        fastest = sorted(range(k), key=lambda i: (-speeds[i], i))[:n]
        return [1 if i in fastest else 0 for i in range(k)]
    total = float(sum(speeds))
    sizes, acc, given = [], 0.0, 0
    for i, s in enumerate(speeds):
        acc += s
        edge = n if i == k - 1 else int(n * acc / total + 0.5)
        sizes.append(max(0, edge - given))
        given = max(given, edge)
    while 0 in sizes:
        sizes[sizes.index(max(sizes))] -= 1
        sizes[sizes.index(0)] += 1
    return sizes


# ---------------------------------------------------------------- the pool


@dataclass
class Slot:
    """One GPU of the pool."""
    device: str
    name: str = ""
    uuid: str = ""
    vram_gb: float | None = None
    state: str = "loading"  # loading, ready, rendering, dropped or load_failed (also in the status file's gpus)
    worker: object = None
    renders: int = 0  # chunks answered: the first is a warm-up and is not timed
    rates: dict = field(default_factory=dict)  # round kind -> seconds per song (EWMA)
    error: str = ""
    chunk: list | None = None  # the prompts it is rendering now
    hang_at: float = 0.0

    def measure(self, kind: str, seconds: float, songs: int) -> None:
        self.renders += 1
        if self.renders == 1 or seconds <= 0 or songs <= 0:  # the first render of a worker warms up: not a speed
            return
        rate = seconds / songs
        old = self.rates.get(kind)
        self.rates[kind] = rate if old is None else EWMA * rate + (1 - EWMA) * old


def short_error(e: BaseException | str, limit: int = 220) -> str:
    """One line for a status message: the first line of a worker's error text, with an out-of-memory said plainly."""
    text = str(e).strip()
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    line = lines[0] if lines else type(e).__name__ if isinstance(e, BaseException) else "failed"
    if "out of memory" in text.lower():
        line = f"Out of GPU memory. {line}"
    return line[:limit]


@dataclass
class RoundResult:
    renders: list  # [{name, path, seconds}] in prompt order
    records: list  # score records in prompt order (empty for a round that was not scored)
    seconds: float  # wall seconds of the round


class RenderPool:
    """The workers of one helper. Everything here runs in the helper's worker thread (a round's polling included); the
    tick thread only calls kill_all() / close() when the run ends or the helper stops.

    Called by renderhelper (C):
        pool = RenderPool(devices, log_dir, prefix, stop, stage_factory="pkg.mod:fn", scorer_factory="pkg.mod:fn",
                          on_change=write_status)
        loaded = pool.load_all(prepare)               # slots that loaded (Stopping when the helper stops)
        pool.ready, pool.gpus()                       # ready: >= 1 loaded; gpus: [{device, name, uuid, vram_gb}]
        result = pool.run_round(round, prompts, lora_state, "probe"|"sample", deadline_s, claim)  # -> RoundResult
        pool.snapshot()                               # status: [{device, name, uuid, state, sec_per_song}]
        pool.note()                                   # a sentence naming GPUs that did not load / were dropped
        pool.close() / pool.kill_all()
    run_round raises RoundFailed (the helper reports the round as failed) or Stopping."""

    def __init__(self, devices: list[str], log_dir: Path, prefix: str, stop, stage_factory: str,
                 scorer_factory: str | None = None, renderer: str = DEFAULT_RENDERER, on_change=None,
                 clock=time.monotonic):
        self.slots = [Slot(d) for d in devices]
        self.log_dir, self.prefix, self.stop, self.on_change, self.clock = Path(log_dir), prefix, stop, on_change, clock
        self.spec = {"renderer": renderer, "stage_factory": stage_factory, "scorer_factory": scorer_factory}
        self.prepare: dict | None = None
        self.reloads = 0

    # ------------------------------------------------------------ state
    @property
    def live(self) -> list[Slot]:
        return [s for s in self.slots if s.state in ("ready", "rendering")]

    @property
    def ready(self) -> bool:
        return bool(self.live)

    def gpus(self) -> list[dict]:
        """The GPUs that loaded: [{device, name, uuid, vram_gb}] in device order (for ready.json)."""
        return [{"device": s.device, "name": s.name, "uuid": s.uuid, "vram_gb": s.vram_gb} for s in self.live]

    def snapshot(self) -> list[dict]:
        """The status file's `gpus`: [{device, name, uuid, state, sec_per_song}]."""
        out = []
        for s in self.slots:
            rate = s.rates.get("sample") or s.rates.get("probe")
            out.append({"device": s.device, "name": s.name, "uuid": s.uuid, "state": s.state,
                        "sec_per_song": float(f"{rate:.4g}") if rate else None})
        return out

    def note(self) -> str:
        """A sentence naming every GPU that did not load or was dropped, and why; empty when there is none."""
        bad = [s for s in self.slots if s.state in ("dropped", "load_failed")]
        if not bad:
            return ""
        what = "; ".join(f"{s.device} {'did not load' if s.state == 'load_failed' else 'was dropped'}: {s.error}"
                         for s in bad)
        live = ", ".join(s.device for s in self.live) or "no GPU"
        return f"{what}. Rendering on {live}."

    def _changed(self) -> None:
        if self.on_change:
            try:
                self.on_change()
            except Exception:  # noqa: BLE001 - a status write never ends a render
                log.debug("pool on_change failed", exc_info=True)

    # ------------------------------------------------------------ loading
    def load_all(self, prepare: dict | None = None) -> list[Slot]:
        """Load the workers one after another. Returns the slots that loaded; the others are "load_failed" (their error
        says why). Raises Stopping when the helper stops meanwhile. The prepare is kept for reload()."""
        if prepare is not None:
            self.prepare = prepare
        for slot in self.slots:
            slot.name = slot.uuid = ""
            slot.vram_gb, slot.error, slot.state = None, "", "loading"
            slot.renders, slot.rates = 0, {}
            self._changed()
            try:
                self._load_one(slot)
            except Stopping:
                self._discard(slot)
                raise
            except Exception as e:  # noqa: BLE001 - OOM, a missing file, a crashed process, the timeout
                log.error("Worker for %s did not load: %s", slot.device, e)
                slot.error = short_error(e)
                self._discard(slot)
                slot.state = "load_failed"
            else:
                slot.state = "ready"
            self._changed()
        return [s for s in self.slots if s.state == "ready"]

    def _load_one(self, slot: Slot) -> None:
        log_path = self.log_dir / f"{self.prefix}_{slot.device.replace(':', '')}.log"

        def started(w):  # the process exists: kill_all can reach it while it connects
            slot.worker = w

        spec = {**self.spec, "prepare": self.prepare}
        slot.worker = spawn_worker(spec, slot.device, log_path, stop=self.stop, on_start=started)
        end = self.clock() + LOAD_TIMEOUT
        while not slot.worker.poll_ready():
            if self.stop.is_set():
                raise Stopping()
            if self.clock() > end:
                raise TimeoutError(f"the model did not load within {LOAD_TIMEOUT / 60:.0f} minutes")
            self.stop.wait(POLL)
        if self.stop.is_set():
            raise Stopping()
        info = getattr(slot.worker, "info", None) or {}
        slot.name = str(info.get("gpu") or slot.device)
        slot.uuid = str(info.get("uuid") or "")
        slot.vram_gb = info.get("vram_gb")

    def reload(self) -> list[Slot]:
        """Kill every worker and load all the GPUs again (after a round left none; the speeds are measured anew)."""
        self.kill_all()
        self.reloads += 1
        return self.load_all()

    # ------------------------------------------------------------ closing
    def _discard(self, slot: Slot) -> None:
        """Kill the slot's process and let go of it (a worker that is already gone is no error)."""
        w, slot.worker, slot.chunk = slot.worker, None, None
        if w is not None:
            for fn in (w.kill, w.release):
                try:
                    fn()
                except Exception:  # noqa: BLE001
                    pass

    def _drop(self, slot: Slot, why: str) -> None:
        log.warning("Dropped %s: %s", slot.device, why)
        slot.error, slot.state = why, "dropped"
        self._discard(slot)
        self._changed()

    def kill_all(self) -> None:
        """Kill every worker at once (the helper is stopping). Safe to call from any thread, and twice."""
        for s in self.slots:
            self._discard(s)

    def close(self, wait: float | None = None) -> None:
        """Stop every worker: "stop" to each, up to `wait` seconds (CLOSE_WAIT) for all of them to leave together, then
        kill the rest. Bounded, so the tick thread never waits longer."""
        wait = CLOSE_WAIT if wait is None else wait
        workers = [s.worker for s in self.slots if s.worker is not None]
        for w in workers:
            try:
                w.request_stop()
            except Exception:  # noqa: BLE001
                pass
        end = self.clock() + wait
        while self.clock() < end and not all(self._exited(w) for w in workers):
            time.sleep(min(0.05, max(0.0, end - self.clock())))
        self.kill_all()

    @staticmethod
    def _exited(w) -> bool:
        try:
            return bool(w.exited())
        except Exception:  # noqa: BLE001
            return True

    def drain(self) -> None:
        """Before a round returns: every worker either answered or is killed, so none still writes files and none keeps
        a chunk queued for the next round."""
        for s in self.slots:
            if s.chunk is not None:
                self._drop(s, "was still rendering when the round ended")

    # ------------------------------------------------------------ a round
    def _deal(self, items: list, slots: list[Slot], kind: str) -> list[tuple[Slot, list]]:
        """Contiguous chunks of `items` (prompt indexes) over the slots in device order."""
        if kind == "probe":
            sizes = fixed_sizes(len(items), len(slots))
        else:
            sizes = plan_split(len(items), [s.rates.get(kind) for s in slots])
        out, at = [], 0
        for s, n in zip(slots, sizes):
            if n:
                out.append((s, items[at:at + n]))
            at += n
        return out

    def _expected(self, slot: Slot, chunk: list, kind: str) -> float | None:
        rate = slot.rates.get(kind)
        return rate * len(chunk) if rate else None

    def _send(self, chunks: list[tuple[Slot, list]], prompts: list, round_: dict, lora_state, kind: str, deadline_s: float,
              round_end: float, fail_fast: bool = False) -> list[list]:
        """Hand each worker its chunk, one after another. The chunks of the workers that could not be reached are
        returned (fail_fast: the first one raises RoundFailed).

        A chunk's hang cap is its own cap (3x its expected seconds, at least HANG_FLOOR, at most deadline_s; deadline_s
        when it has no speed yet) and never later than the round's end (claim + deadline_s)."""
        lost = []
        for slot, chunk in chunks:
            if self.stop.is_set():
                raise Stopping()
            try:
                slot.worker.submit(round_, [prompts[i] for i in chunk], lora_state, kind == "probe")
            except Exception as e:  # noqa: BLE001 - a dead process
                lost.append(chunk)
                self._drop(slot, short_error(e))
                if fail_fast:
                    raise RoundFailed(f"a GPU failed again on the songs dealt again ({self.note()})")
                continue
            slot.chunk, slot.state = chunk, "rendering"
            expected = self._expected(slot, chunk, kind)
            cap = deadline_s if expected is None else min(deadline_s, max(HANG_FLOOR, HANG_FACTOR * expected))
            now = self.clock()
            slot.hang_at = now + min(cap, round_end - now)
            self._changed()
        return lost

    def _valid(self, chunk: list, renders, records, kind: str) -> str:
        """'' when a worker's answer fits its chunk (one render per prompt, in order, and for a scored round one record
        per render), else why not (the worker is then dropped and its chunk dealt again)."""
        if not isinstance(renders, list) or len(renders) != len(chunk):
            return "answered with the wrong number of renders"
        if kind == "probe" and (not isinstance(records, list) or len(records) != len(renders)):
            return "answered with the wrong number of scores"
        return ""

    def _collect(self, kind: str, answers: dict, fail_fast: bool = False) -> list[list]:
        """Poll the workers until each has answered or failed. Answers land in `answers` (prompt index -> (render,
        record)). The chunks of the ones that failed are returned; with fail_fast the first failure raises RoundFailed
        at once (the caller's drain kills the others)."""
        lost = []
        while True:
            busy = [s for s in self.slots if s.chunk is not None]
            if not busy:
                return lost
            if self.stop.is_set():
                raise Stopping()
            for s in busy:
                w, chunk = s.worker, s.chunk
                if w is None or chunk is None:  # killed by kill_all meanwhile (the helper is stopping)
                    continue
                failure = ""
                result = None
                try:
                    result = w.poll_result()
                except Exception as e:  # noqa: BLE001 - the process said it failed, or it is gone
                    failure = short_error(e)
                if not failure and result is not None:
                    failure = self._valid(chunk, result[0], result[1], kind)
                if not failure and result is None and self.clock() > s.hang_at:
                    failure = "did not answer in time (killed)"
                if failure:
                    if s.chunk is None:  # (kill_all got there first)
                        continue
                    lost.append(chunk)
                    self._drop(s, failure)
                    if fail_fast:
                        raise RoundFailed(f"a GPU failed again on the songs dealt again ({self.note()})")
                    continue
                if result is None:
                    continue
                renders, records, seconds = result
                s.measure(kind, float(seconds), len(chunk))
                for n, i in enumerate(chunk):
                    answers[i] = (renders[n], records[n] if kind == "probe" else None)
                s.chunk, s.state = None, "ready"
                self._changed()
            if any(s.chunk is not None for s in self.slots):
                self.stop.wait(POLL)

    def run_round(self, round_: dict, prompts: list, lora_state, kind: str, deadline_s: float | None = None,
                  claim: float | None = None) -> RoundResult:
        """Render the prompts across the live GPUs; probe rounds are scored by the workers too. Returns the renders and
        score records in prompt order.

        kind: "probe" (fixed equal chunks, scored) or "sample" (chunks by measured speed, not scored).
        lora_state: what the caller fetched once for the round (passed on to every worker as it is).
        claim: the pool clock's time (time.monotonic) at which the helper claimed the round: the instance's deadline
        runs from there, so the LoRA fetch before this call already used some of it. Without it, from now.

        RoundFailed when it cannot be done: no GPU is left (the pool then reloads them all so the next round has some, if
        any loads); a chunk failed again after its re-deal (at once, the other re-dealt chunks are not waited for); or
        the re-deal cannot be shown to fit in the deadline. Every worker has answered or been killed when this returns
        or raises."""
        start = self.clock()
        t0 = start if claim is None else claim
        deadline_s = float(deadline_s) if deadline_s else DEFAULT_DEADLINE
        round_end = t0 + deadline_s
        if kind not in ("probe", "sample"):
            raise ValueError(f"unknown round kind {kind!r}")
        if not self.live:
            self.reload()
            if not self.live:
                raise RoundFailed(f"no GPU is left to render on ({self.note()})")
        if round_end - start <= 0:
            raise RoundFailed("the round's deadline passed before rendering could start")
        prompts = list(prompts)
        answers: dict = {}  # prompt index -> (render, record)
        try:
            # chunks hold prompt indexes, so a chunk dealt again puts its answers back at the right places
            lost = self._send(self._deal(list(range(len(prompts))), self.live, kind), prompts, round_, lora_state, kind,
                              deadline_s, round_end)
            lost += self._collect(kind, answers)
            if self.stop.is_set():
                raise Stopping()
            if lost:
                survivors = self.live
                if not survivors:
                    raise RoundFailed(f"every GPU failed ({self.note()})")
                again = sorted(i for chunk in lost for i in chunk)
                chunks = self._deal(again, survivors, kind)
                left = round_end - self.clock()
                predicted = [self._expected(s, c, kind) for s, c in chunks]
                if left <= 0 or any(p is not None and p > left for p in predicted) or (
                        any(p is None for p in predicted) and left < HANG_FLOOR):
                    raise RoundFailed(f"a GPU failed and dealing its songs again cannot be shown to fit in the "
                                      f"round's deadline ({self.note()})")
                self._send(chunks, prompts, round_, lora_state, kind, deadline_s, round_end, fail_fast=True)
                self._collect(kind, answers, fail_fast=True)
                if self.stop.is_set():
                    raise Stopping()
        except RoundFailed:
            self.drain()
            if not self.live and not self.stop.is_set():
                self.reload()  # every GPU is gone: load them all again for the next round
            raise
        finally:
            self.drain()
        if len(answers) != len(prompts):
            raise RoundFailed("the GPUs answered for fewer songs than the round has")
        renders = [answers[i][0] for i in range(len(prompts))]
        records = [answers[i][1] for i in range(len(prompts))] if kind == "probe" else []
        return RoundResult(renders, records, self.clock() - start)


if __name__ == "__main__" and "--worker" in sys.argv:
    sys.exit(worker_main(sys.argv))
