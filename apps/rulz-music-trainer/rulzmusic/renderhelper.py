# Copied from rulztrainer 4.18.0 apps/RulzTrainer/rulztrainer/renderhelper.py
# Adapted for RulZ Music Trainer: renders and scores songs (family stage + scorer) instead of pictures; self-check, GPU identity, parallel uploads.
"""Render on this PC: a helper that renders a vast.ai run's sample and probe songs, and scores the probe songs, on
GPUs of this computer.

The trainer on the instance writes a "round" (the adapter's weights and the songs to render) into the run's
remote_render folder; this helper, connected out over ssh, claims the round, renders it with the family's own stage
(the same code as the instance, so the songs are the ones the instance would have made), scores the probe songs with
the run's references, and uploads the WAV files and the scores. Training never waits for this PC: the instance takes a
round back when the heartbeat goes stale or a new set is due with two rounds outstanding.
The rules are in _research/m7c-contract.md (section 5 and amendments 1, 3, 5, 9, 11).

    python -m rulzmusic.renderhelper --instance 123456 --device cuda:1[,cuda:3] [--status-file PATH]
    python -m rulzmusic.renderhelper --instance 123456 --gpu-uuid GPU-xxxx[,GPU-yyyy]
    python -m rulzmusic.renderhelper --list-gpus      # JSON, loads no model and opens no CUDA context

Two ssh connections, each used from one thread only: the main loop's (runs, heartbeat, every few seconds) and the
worker's (preparing, rounds: big transfers). A round's files go up over several more connections. Windows OpenSSH has
no ControlMaster, so each is its own ssh process; the bridge (scripts/vast/rulz_render_bridge.py) is piped to the
instance, nothing is installed there.

With several devices (or the hidden `--workers process`) the model loads once in one worker process per GPU and each
round's songs are dealt across them (renderpool.py); with one device a Renderer runs in this process. Both use the
same Renderer class (amendment 11).

What the instance sends is never trusted (amendment 5): the model is resolved from family + variant with this PC's
own table, the model section goes through the family's own settings checks, and every number and name of a round is
bounded before it is used."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import math
import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # amendment 3: before torch is imported anywhere in this process

import re  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections import deque  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

from . import renderpool  # noqa: E402  (no torch at import: its workers import the Renderer only when they start)
from .renderpool import Stopping  # noqa: E402

log = logging.getLogger("rulzmusic")

APP = Path(__file__).resolve().parent.parent
BRIDGE_FILE = APP / "scripts" / "vast" / "rulz_render_bridge.py"
# python reads a script to EOF, so this reads one length-prefixed script, runs it, and leaves stdin to its frames
BOOTSTRAP = ('import sys,struct;s=sys.stdin.buffer;'
             'exec(compile(s.read(struct.unpack(">I",s.read(4))[0]),"bridge","exec"))')
MAGIC = b"RZRB"
HEARTBEAT_EVERY = 5.0  # seconds; the trainer calls a helper gone after 30
TICK = 1.0  # seconds between looks at the instance
LORA_STREAMS = 4  # a round's weights come in this many byte ranges at once: one ssh stream fell to ~0.8 MB/s, four ~5 MB/s
LORA_PARALLEL_MIN = 8 * 1024 * 1024  # bytes; smaller files come in one get
MAX_LORA_BYTES = 4 * 1024 ** 3  # an adapter state larger than this is refused (a rank-256 LoKr is still far below it)
UPLOAD_STREAMS = 4  # amendment 1: a round's WAV files go up over this many connections at once
UPLOAD_PARALLEL_MIN = 2  # fewer files than this go over the one connection
SSH_CIPHERS = "^aes128-gcm@openssh.com"
RETRY_PREPARE = 300.0  # seconds before a failed preparation is tried again (a model may have been put in place)
LICENSE_RETRY = 30.0  # seconds before a Stable Audio 3 refusal is looked at again (the user may have just accepted)
BACKOFF = (2.0, 5.0, 10.0, 20.0, 30.0)  # seconds between connection tries
VERSION_MISMATCH = "versions differ: update RulZ Music Trainer on the instance or this PC"
SELFCHECK_MEDIAN = 0.02
SELFCHECK_MAX = 0.08
SELFCHECK_STEP = -1  # a step no run has: the scorer then reports `from_start` (cosine to the baseline) and fills nothing
DEFAULT_SAMPLE_PROMPTS = 2  # the default sample set (train.default_sample_prompts) when the run names none
STATES = ("connecting", "preparing", "ready", "rendering", "not_ready", "idle", "stopped", "error")
KINDS = ("probe", "sample")
STAGE_FACTORY = "rulzmusic.renderhelper:default_stage_factory"  # "module:attr" names for the pool's worker processes
SCORER_FACTORY = "rulzmusic.renderhelper:default_scorer_factory"

# amendment 5: what the PC accepts from the instance
MAX_PROMPTS = 64  # per round
MAX_STEPS = 200  # sampler steps
MAX_GUIDANCE = 100.0
MAX_TEXT = 20000  # characters of a caption or of lyrics
MAX_REFS_BYTES = 1024 ** 3  # refs.npz larger than this is refused
MAX_REFS_JSON_BYTES = 64 * 1024 ** 2
MAX_REPLY_HEADER = 16 * 1024 ** 2  # MT: a bridge reply's JSON header larger than this ends the connection
MAX_REPLY_BODY = MAX_REFS_JSON_BYTES  # MT: the body of a reply other than a get
BRIDGE_IDLE_TIMEOUT = 120.0  # MT: seconds without a single byte moving on the ssh pipe, during a call, before ssh is killed
BRIDGE_CHUNK = 1024 ** 2  # MT: reads and writes of a body go in pieces of this size, so progress restarts the timer
MAX_SEEDS = 16
ACE_MAX_RENDER_SECONDS = 600.0  # ACE-Step 1.5 renders up to ten minutes; Stable Audio 3 uses its variant's own limit
SAFE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,119}")  # (remoterender.safe_name allows 120; no leading dot here)
MODEL_PATH_KEYS = ("dit_dir", "vae_dir", "text_encoder_dir", "model_dir", "hf_cache_dir")  # the instance's, never used here


class BridgeError(Exception):
    """The bridge answered {ok: false}: its message says why."""


class Disconnected(Exception):
    """The ssh connection is gone (or spoke nonsense): the caller reconnects."""


class NotReady(Exception):
    """This helper cannot render this run; the message is written to not_ready.json."""

    def __init__(self, reason: str, retry: bool = True, delay: float | None = None, selfcheck: dict | None = None):
        super().__init__(reason)
        self.reason, self.retry, self.delay = reason, retry, delay
        self.selfcheck = selfcheck


class RoundRefused(ValueError):
    """A round of the instance breaks a rule of amendment 5; the message goes to the instance in error.json."""


def split_devices(text: str) -> list[str]:
    """`cuda:1,cuda:3` as ["cuda:1", "cuda:3"] (a repeated device once, order kept); a single value is a list of one."""
    out: list[str] = []
    for d in str(text or "").split(","):
        d = d.strip()
        if d and d not in out:
            out.append(d)
    return out or ["cuda:0"]


# ---------------------------------------------------------------- the vast scripts (MT: state home from music_identity)


# MT: the vast.ai scripts are MT's copies (scripts/vast); the state home comes from music_identity
def _vast_path() -> None:
    folder = str(BRIDGE_FILE.parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)


def state_dir() -> Path:
    """<state home>/render_helper (MT: music_identity.state_home(), never RulZ AI Trainer's ~/.rulz_vast)."""
    _vast_path()
    import music_identity  # noqa: PLC0415 - a script beside the bridge, not a package

    return music_identity.state_home() / "render_helper"


# ---------------------------------------------------------------- the bridge's frames


class Bridge:
    """One connection to the instance's bridge, over a process's stdin and stdout. One thread at a time per bridge."""

    def __init__(self, proc, describe: str = ""):
        self.proc, self.describe = proc, describe
        self.lock = threading.Lock()
        self.errors: deque[str] = deque(maxlen=12)  # ssh's own words, for the message when it drops
        self.idle_timeout = BRIDGE_IDLE_TIMEOUT  # MT: no byte for this long during a call kills ssh (Disconnected)
        self._activity = time.monotonic()
        self._armed = False  # True while a call waits on the pipe
        self._timed_out = False
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        if getattr(proc, "stderr", None) is not None:
            self._threads.append(threading.Thread(target=self._drain, daemon=True))
        self._threads.append(threading.Thread(target=self._watch, daemon=True, name="bridge-watchdog"))
        for t in self._threads:
            t.start()

    def _watch(self) -> None:
        """MT: an inactivity deadline (not a total one): during a call, when no byte has moved on the pipe for
        idle_timeout seconds, ssh is killed, which ends the blocked read in the existing Disconnected path."""
        while not self._stop.wait(min(1.0, max(0.02, self.idle_timeout / 4))):
            poll = getattr(self.proc, "poll", None)
            if poll is not None and poll() is not None:
                return  # ssh is gone: nothing left to watch
            if self._armed and time.monotonic() - self._activity > self.idle_timeout:
                self._timed_out = True
                self._armed = False
                try:
                    self.proc.kill()
                except OSError:
                    pass
                return

    def _drain(self) -> None:
        try:
            for line in iter(self.proc.stderr.readline, b""):
                self.errors.append(line.decode("utf-8", "replace").strip())
        except (OSError, ValueError):
            pass

    def _stalled(self) -> Disconnected:
        return Disconnected(f"the instance's bridge sent nothing for {self.idle_timeout:g} s, so the connection "
                            "was closed")

    def _read(self, size: int) -> bytes:
        chunks = []
        stdout = self.proc.stdout
        read = getattr(stdout, "read1", None) or stdout.read  # read1: returns what has arrived (progress counts)
        while size:
            try:
                chunk = read(min(size, BRIDGE_CHUNK))
            except (OSError, ValueError) as e:  # (ValueError: closed by close() / shutdown)
                if self._timed_out:
                    raise self._stalled() from e
                raise Disconnected(f"the connection ended: {e}") from e
            if not chunk:
                if self._timed_out:
                    raise self._stalled()
                tail = "; ".join(e for e in self.errors if e)
                raise Disconnected("the connection ended" + (f" ({tail})" if tail else ""))
            self._activity = time.monotonic()
            chunks.append(chunk)
            size -= len(chunk)
        return b"".join(chunks)

    def call(self, op: str, body: bytes = b"", *, _limit: int | None = None, **fields) -> tuple[dict, bytes]:
        """One request and its reply. BridgeError when the bridge refused, Disconnected when the line is gone.
        MT (review fix): the reply's header and body lengths come from the instance, so both are capped before
        anything is read (`_limit` for the body: what the caller asked for; small by default)."""
        limit = MAX_REPLY_BODY if _limit is None else _limit
        header = json.dumps({"op": op, **fields}).encode("utf-8")
        with self.lock:
            self._activity, self._armed = time.monotonic(), True
            try:
                return self._call(op, header, body, limit)
            finally:
                self._armed = False

    def _call(self, op: str, header: bytes, body: bytes, limit: int) -> tuple[dict, bytes]:
        try:
            self.proc.stdin.write(MAGIC + struct.pack(">I", len(header)) + header + struct.pack(">Q", len(body)))
            for start in range(0, len(body), BRIDGE_CHUNK):  # MT: a big body in pieces: progress restarts the timer
                self.proc.stdin.write(body[start:start + BRIDGE_CHUNK])
                self._activity = time.monotonic()
            self.proc.stdin.flush()
        except (OSError, ValueError) as e:  # (ValueError: write to a closed file)
            try:
                self.proc.wait(timeout=1.5)  # ssh's own words (a refused key, no route) arrive just after it dies
            except (subprocess.TimeoutExpired, OSError):
                pass
            time.sleep(0.2)
            tail = "; ".join(x for x in self.errors if x)
            if self._timed_out:
                raise self._stalled() from e
            raise Disconnected(f"could not send: {e}" + (f" ({tail})" if tail else "")) from e
        if self._read(4) != MAGIC:
            raise Disconnected("the instance sent something that is not the bridge's reply")
        size = struct.unpack(">I", self._read(4))[0]
        if size > MAX_REPLY_HEADER:
            raise Disconnected(f"the instance sent a reply header of {size} bytes, over {MAX_REPLY_HEADER}")
        reply = json.loads(self._read(size).decode("utf-8"))
        size = struct.unpack(">Q", self._read(8))[0]
        if size > limit:
            raise Disconnected(f"the instance sent {size} bytes for {op}, over the {limit} asked for")
        data = self._read(size)
        if not reply.get("ok"):
            raise BridgeError(str(reply.get("error") or f"{op} failed"))
        return reply, data

    def get(self, path: str, offset: int | None = None, length: int | None = None, limit: int | None = None) -> bytes:
        fields = {} if offset is None and length is None else {"offset": offset, "length": length}
        cap = length if isinstance(length, int) and length >= 0 else (
            limit if limit is not None else max(MAX_LORA_BYTES, MAX_REFS_BYTES))
        return self.call("get", path=path, _limit=cap, **fields)[1]

    def size(self, path: str) -> int:
        return self.call("size", path=path)[0]["size"]

    def get_json(self, path: str):
        return json.loads(self.get(path, limit=MAX_REFS_JSON_BYTES).decode("utf-8"))  # MT: JSON is small

    def put(self, path: str, data: bytes) -> None:
        self.call("put", data, path=path)

    def write_json(self, path: str, data) -> None:
        self.call("write_json", path=path, data=data)

    def rename(self, src: str, dst: str) -> bool:
        return bool(self.call("rename", src=src, dst=dst)[0].get("renamed"))

    def close(self) -> None:
        self._stop.set()
        if self.lock.locked():  # a call is waiting on a stalled line: closing stdin would wait for it too
            try:
                self.proc.terminate()
            except OSError:
                pass
        for f in (self.proc.stdin,):
            try:
                f.close()
            except (OSError, ValueError):
                pass
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=3)  # MT: reaped, so no process is left behind
        except (OSError, subprocess.TimeoutExpired):
            pass
        for t in self._threads:  # MT: the watchdog and the stderr reader end with the connection
            if t is not threading.current_thread():
                t.join(timeout=3)


class SshConnector:
    """Opens bridges to one instance through scripts/vast/rulz_remote.py's routes: the saved one first, then the
    instance looked up again (its direct port, then vast's proxy)."""

    def __init__(self, instance: int | None, key: str | None = None):
        _vast_path()
        import rulz_remote  # noqa: PLC0415 - a script beside the bridge, not a package

        self.remote, self.instance, self.key = rulz_remote, instance, key
        self.conn = None
        self.lock = threading.Lock()  # the main loop and the worker both connect

    def _spawn(self, conn: dict) -> Bridge:
        shell = f"cd {self.remote.REMOTE_DIR} && {self.remote.PYTHON} -c {_quote(BOOTSTRAP)}"
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        cmd = self.remote.ssh_command(conn, self.key)
        # AES-GCM first (the ^ keeps the default list behind it): a single stream ran 99 -> 72 s for 84 MB on a vast host
        cmd = cmd[:-1] + ["-c", SSH_CIPHERS] + cmd[-1:] + [shell]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags)
        bridge = Bridge(proc, f"{conn.get('route')} {conn['host']}:{conn['port']}")
        script = BRIDGE_FILE.read_bytes()
        try:
            proc.stdin.write(struct.pack(">I", len(script)) + script)
            proc.stdin.flush()
            bridge.call("hello", protocol=remote().PROTOCOL)
        except Exception:
            bridge.close()
            raise
        return bridge

    def __call__(self) -> Bridge:
        """A new bridge, or Disconnected (whatever went wrong: ssh, vast's CLI, its output)."""
        errors = []
        with self.lock:
            if self.conn is None:
                try:
                    self.conn = self.remote.saved_connection(self.instance)
                except Exception:  # noqa: BLE001 - a garbled saved file
                    self.conn = None
            for attempt in range(2):
                fresh = self.conn is None
                try:
                    if fresh:
                        self.conn = self.remote.find_connection(self.instance, self.key, remember=False)
                    return self._spawn(self.conn)
                except Exception as e:  # noqa: BLE001 - e.g. a ValueError from garbled vastai output
                    errors.append(str(e) if isinstance(e, (Disconnected, BridgeError)) else f"{type(e).__name__}: {e}")
                    self.conn = None  # the next try asks vast again
                    if fresh:
                        break
        raise Disconnected("; ".join(errors))


def _quote(text: str) -> str:
    import shlex

    return shlex.quote(text)


# ---------------------------------------------------------------- the status file


class Status:
    """The status file (contract section 5): rewritten on each change and on every touch, so a quiet helper shows."""

    def __init__(self, path: Path | None, instance, gpu: str):
        self.path, self.lock, self.closed = Path(path) if path else None, threading.Lock(), False
        self.data = {"state": "connecting", "instance": instance, "job": "", "gpu": gpu, "message": "", "rounds_done": 0,
                     "last_round": "", "last_seconds": 0.0, "behind": 0, "time": time.time(), "pid": os.getpid(),
                     "gpus": []}  # gpus: one entry per GPU of a pool ({device, name, uuid, state, sec_per_song}); [] for one GPU

    def update(self, **kw) -> None:
        with self.lock:
            if self.closed:
                return
            if "state" in kw and kw["state"] not in STATES:
                raise ValueError(kw["state"])
            self.data.update(kw)
            self._write()

    def touch(self) -> None:
        self.update()

    def close(self, **kw) -> None:
        """The last write ("stopped"); nothing writes after it."""
        self.update(**kw)
        with self.lock:
            self.closed = True

    def _write(self) -> None:
        self.data["time"] = time.time()
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self.data), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:  # a reader has it open just now: the next touch writes it
            pass


# ---------------------------------------------------------------- GPUs (amendment 3)


def norm_uuid(text: str) -> str:
    """A GPU UUID as nvidia-smi and torch spell it, compared without case or the "GPU-" prefix."""
    t = str(text or "").strip().lower()
    return t[4:] if t.startswith("gpu-") else t


def _smi_gpus() -> list[dict]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.free",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20,
                         creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    if out.returncode != 0:
        raise OSError((out.stderr or out.stdout or "nvidia-smi failed").strip())
    gpus = []
    for line in out.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        gpus.append({"index": int(parts[0]), "name": parts[1], "uuid": parts[2], "pci_bus_id": parts[3],
                     "total_gb": round(float(parts[4]) / 1024, 1), "free_gb": round(float(parts[5]) / 1024, 1)})
    return gpus


def _torch_gpus() -> list[dict]:
    """The fallback without nvidia-smi: device properties under the pinned PCI order (free memory is not known)."""
    import torch

    gpus = []
    for i in range(torch.cuda.device_count() if torch.cuda.is_available() else 0):
        props = torch.cuda.get_device_properties(i)
        uuid = getattr(props, "uuid", None)
        gpus.append({"index": i, "name": props.name, "uuid": f"GPU-{uuid}" if uuid else "",
                     "pci_bus_id": "%04x:%02x:%02x.0" % (getattr(props, "pci_domain_id", 0), props.pci_bus_id,
                                                         props.pci_device_id) if isinstance(props.pci_bus_id, int) else "",
                     "total_gb": round(props.total_memory / 1024 ** 3, 1), "free_gb": 0.0})
    return gpus


# MT: amendment 3, GPUs by name, UUID and PCI bus id (RT listed index, name and sizes from torch)
def list_gpus() -> list[dict]:
    """[{index, name, uuid, pci_bus_id, total_gb, free_gb}] without a CUDA context on any card: nvidia-smi, or the device
    properties under CUDA_DEVICE_ORDER=PCI_BUS_ID when it is not there. The index is the CUDA index of that order."""
    try:
        return _smi_gpus()
    except (OSError, ValueError, subprocess.SubprocessError):
        return _torch_gpus()


class GpuNotFound(Exception):
    """A GPU the user picked (by UUID) is not in this PC any more."""


def resolve_devices(device: str, uuids: list[str], gpus: list[dict] | None) -> tuple[list[str], dict[str, dict]]:
    """(devices, expected): `cuda:N` strings and, for each, the {uuid, name} it must turn out to be after loading.
    UUIDs win over --device: they are mapped to this boot's indices. Without a listing nothing is expected."""
    gpus = list(gpus or [])
    if uuids:
        out, expected = [], {}
        for u in uuids:
            hit = next((g for g in gpus if norm_uuid(g.get("uuid")) == norm_uuid(u)), None)
            if hit is None:
                raise GpuNotFound(f"The GPU {u} is not in this PC any more (the GPU list changed). Pick the GPUs again.")
            dev = f"cuda:{hit['index']}"
            if dev not in out:
                out.append(dev)
                expected[dev] = {"uuid": hit["uuid"], "name": hit["name"]}
        return out, expected
    devices = split_devices(device)
    expected = {}
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):  # a remapped numbering would make the listing's index a different card
        for d in devices:
            n = d.split(":")[-1]
            hit = next((g for g in gpus if str(g["index"]) == n), None) if n.isdigit() else None
            if hit:
                expected[d] = {"uuid": hit.get("uuid", ""), "name": hit.get("name", "")}
    return devices, expected


def check_identity(expected: dict, loaded: list[dict]) -> str:
    """"" when every loaded card is the one that was chosen (UUID, else name), else a sentence saying which is not."""
    for g in loaded:
        want = expected.get(g.get("device") or "")
        if not want:
            continue
        got_uuid, got_name = g.get("uuid") or "", g.get("name") or ""
        if want.get("uuid") and got_uuid and norm_uuid(want["uuid"]) != norm_uuid(got_uuid):
            return (f"{g.get('device')} is {got_name or 'another card'} ({got_uuid}), not the chosen "
                    f"{want.get('name') or 'GPU'} ({want['uuid']}). The GPU numbering changed: pick the GPUs again.")
        if (not want.get("uuid") or not got_uuid) and want.get("name") and got_name \
                and want["name"].strip().lower() != got_name.strip().lower():
            return f"{g.get('device')} is {got_name}, not the chosen {want['name']}. Pick the GPUs again."
    return ""


def device_info(device: str) -> dict:
    """{gpu, vram_gb, uuid} of the card a device string names (this opens its CUDA context: the model goes there next)."""
    import torch

    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(torch.device(device))
    uuid = getattr(props, "uuid", None)
    return {"gpu": props.name, "vram_gb": round(props.total_memory / 1024 ** 3, 1),
            "uuid": ("GPU-" + str(uuid)) if uuid and not str(uuid).lower().startswith("gpu-") else str(uuid or "")}


def release_gpu() -> None:
    """Give the GPU's memory back. The caller has already dropped its reference to the Renderer: collecting while it
    still holds one frees nothing."""
    import gc

    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - nothing to free without torch
        pass


# ---------------------------------------------------------------- what the instance sends (amendment 5)


def remote():
    """rulzmusic.remoterender: written with the trainer's side; the one place its names come in."""
    from . import remoterender

    return remoterender


def pc_settings():
    """This PC's WebUI settings (the Hugging Face cache folder, the Stable Audio 3 licence). Patched in the tests."""
    from .webui import settings

    return settings.load()


def safe_name(name) -> bool:
    """A song name that may become a file name here: [A-Za-z0-9._-], no leading dot, no Windows device name."""
    if not isinstance(name, str) or not SAFE_NAME.fullmatch(name):
        return False
    _vast_path()
    from rulz_remote import windows_safe_part  # noqa: PLC0415

    return windows_safe_part(name)


def _number(value, what: str, lo: float, hi: float, whole: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RoundRefused(f"{what} is not a number")
    if whole and int(value) != value:
        raise RoundRefused(f"{what} is not a whole number")
    if not lo <= value <= hi:
        raise RoundRefused(f"{what} {value} is outside what this PC accepts ({lo:g} to {hi:g})")
    return int(value) if whole else float(value)


def _text(value, what: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise RoundRefused(f"{what} is not text")
    if len(value) > MAX_TEXT:
        raise RoundRefused(f"{what} is longer than {MAX_TEXT} characters")
    return value


def max_render_seconds(family: str, model: dict) -> float:
    """The family's longest song: Stable Audio 3's per-variant limit (variant_max_seconds), ACE-Step's ten minutes."""
    if family == "stableaudio3":
        from .families.stableaudio3.settings import variant_max_seconds

        return float(variant_max_seconds(model.get("variant") or "small-music-base"))
    return ACE_MAX_RENDER_SECONDS


def check_model_section(family: str, model, hf_cache_dir: str) -> dict:
    """The run's model section as this PC will use it, or NotReady. The instance's folders are dropped, the licence flag
    and the Hugging Face cache are this PC's, the settings go through the family's own checks (unknown keys, ranges)."""
    from .families import FAMILIES
    from .runsettings import RunConfig

    if family not in FAMILIES:
        raise NotReady(f"This PC's RulZ Music Trainer does not know the model family {family!r}.", retry=False)
    if not isinstance(model, dict):
        raise NotReady("The run's model section is not a mapping.", retry=False)
    clean = {k: v for k, v in model.items() if k not in MODEL_PATH_KEYS and k not in ("device", "license_accepted")}
    if hf_cache_dir:
        clean["hf_cache_dir"] = hf_cache_dir
    if family in ("yue2", "heartmula"):
        name = "YuE2" if family == "yue2" else "HeartMuLa"
        raise NotReady(f"Render on this PC does not support {name} yet: its samples render on the instance.",
                       retry=False)
    if family == "stableaudio3":
        clean["license_accepted"] = True  # this PC's own acceptance (checked by the caller), never the instance's flag
    try:
        RunConfig.from_dict({"family": family, "dataset": "-", "output_dir": "-", "model": clean})
        if family == "acestep15":
            import dataclasses

            from .families.acestep15.settings import AceStepSettings

            known = {f.name for f in dataclasses.fields(AceStepSettings)}
            unknown = sorted(set(clean) - known - {"hf_cache_dir"})
            if unknown:
                raise ValueError(f"unknown model keys: {', '.join(unknown)}")
            AceStepSettings(**{k: (tuple(v) if k == "targets" else v) for k, v in clean.items() if k in known})
        else:
            from .families.stableaudio3 import settings_from_model

            settings_from_model(clean)
        variants = FAMILIES[family]().variants
        if clean.get("variant") is not None and clean["variant"] not in variants:
            raise ValueError(f"variant must be one of {', '.join(variants)}, not {clean['variant']!r}")
    except (ValueError, TypeError) as e:
        raise NotReady(f"The run's model settings are not accepted here: {e}", retry=False) from e
    return clean


def localize_prepare(prep: dict, settings) -> dict:
    """The run's prepare.json as this PC works from it (a JSON-able dict the Renderer and pool workers get): model
    section checked and made local, samples and probes bounded. NotReady for what this PC cannot or will not do."""
    family = prep.get("family")
    if not isinstance(family, str):
        raise NotReady("The run's files name no model family.", retry=False)
    if family == "stableaudio3" and not getattr(settings, "sa3_license_accepted", False):
        raise NotReady("Stable Audio 3 needs its licence accepted in this PC's RulZ Music Trainer settings first "
                       "(Stability AI Community License and Gemma Terms of Use). Accept it there, then this helper "
                       "will prepare again.", retry=True, delay=LICENSE_RETRY)
    cache = str(getattr(settings, "hf_cache_dir", "") or "").strip()
    model = check_model_section(family, prep.get("model") or {}, cache)
    try:
        limit = max_render_seconds(family, model)
        samples = prep.get("samples") or {}
        if not isinstance(samples, dict):
            raise RoundRefused("samples is not a mapping")
        local_samples = {"seconds": _number(samples.get("seconds"), "samples.seconds", 0.1, limit),
                         "steps": _number(samples.get("steps"), "samples.steps", 1, MAX_STEPS, whole=True),
                         "guidance": _number(samples.get("guidance"), "samples.guidance", 0, MAX_GUIDANCE),
                         "seed": _number(samples.get("seed", 42), "samples.seed", -2 ** 63, 2 ** 63 - 1, whole=True)}
        n_sample = samples.get("prompts")
        probes = prep.get("probes") or {}
        if not isinstance(probes, dict):
            raise RoundRefused("probes is not a mapping")
        from .probes import ProbeSettings

        ps = ProbeSettings.from_dict({k: probes[k] for k in ("seeds", "held_out", "neutral", "scores") if k in probes})
        if len(ps.seeds) > MAX_SEEDS:
            raise RoundRefused(f"probes.seeds has {len(ps.seeds)} seeds (this PC accepts {MAX_SEEDS})")
        for s in ps.seeds:
            _number(s, "a probe seed", -2 ** 63, 2 ** 63 - 1, whole=True)
        prompts = []
        for p in probes.get("prompts") or []:
            if not isinstance(p, dict) or not safe_name(p.get("name")):
                raise RoundRefused(f"a probe name is not a plain name: {p.get('name') if isinstance(p, dict) else p!r}")
            prompts.append({"name": p["name"], "id": _text(p.get("id") or p["name"], "a probe id"),
                            "caption": _text(p.get("caption"), "a probe caption"),
                            "lyrics": _text(p.get("lyrics"), "a probe's lyrics"),
                            "own": p.get("own") if isinstance(p.get("own"), str) else None})
        if len(prompts) * len(ps.seeds) > MAX_PROMPTS:
            raise RoundRefused(f"the probe set is {len(prompts) * len(ps.seeds)} songs; this PC accepts {MAX_PROMPTS} per round")
    except RoundRefused as e:
        raise NotReady(f"The run's files are outside what this PC accepts: {e}", retry=False) from e
    except (ValueError, TypeError) as e:
        raise NotReady(f"The run's probe settings are not accepted here: {e}", retry=False) from e
    return {"run_token": prep.get("run_token"), "recipe_hash": prep.get("recipe_hash"),
            "render_hash": prep.get("render_hash"), "family": family, "model": model, "hf_cache_dir": cache,
            "max_seconds": limit, "samples": local_samples,
            "n_sample_prompts": len(n_sample) if isinstance(n_sample, list) and n_sample else DEFAULT_SAMPLE_PROMPTS,
            "probes": {"seeds": list(ps.seeds), "held_out": list(ps.held_out or []), "neutral": ps.neutral,
                       "scores": list(ps.scores), "prompts": prompts},
            "audio_source": prep.get("audio_source") if prep.get("audio_source") in ("mix", "instrumental") else "mix",
            "supports_lyrics": bool(prep.get("supports_lyrics", True))}


# MT: amendment 5, nothing the instance sends is trusted (RT used the round as it came)
def validate_round(rnd, token: str, name: str, local: dict) -> dict:
    """A round.json as it may be used here (amendment 5), or RoundRefused. Returns a clean copy."""
    if not isinstance(rnd, dict):
        raise RoundRefused("round.json is not a mapping")
    if rnd.get("run_token") != token:
        raise RoundRefused("the round belongs to another run")
    kind = rnd.get("kind")
    if kind not in KINDS or kind != name.split("_")[1]:
        raise RoundRefused(f"the round's kind {kind!r} does not fit its name")
    raw = rnd.get("prompts")
    if not isinstance(raw, list) or not raw:
        raise RoundRefused("the round has no songs")
    if len(raw) > MAX_PROMPTS:
        raise RoundRefused(f"the round has {len(raw)} songs; this PC accepts {MAX_PROMPTS}")
    seed = rnd.get("seed", local["samples"]["seed"])
    clean = {"kind": kind, "seq": _number(rnd.get("seq", 0), "seq", 0, 2 ** 53, whole=True),
             "step": _number(rnd.get("step", 0), "step", 0, 10 ** 9, whole=True),
             "seconds": _number(rnd.get("seconds"), "seconds", 0.1, local["max_seconds"]),
             "steps": _number(rnd.get("steps"), "steps", 1, MAX_STEPS, whole=True),
             "guidance": _number(rnd.get("guidance", local["samples"]["guidance"]), "guidance", 0, MAX_GUIDANCE),
             "seed": _number(seed, "seed", -2 ** 63, 2 ** 63 - 1, whole=True)}
    if rnd.get("deadline_s") is not None:
        clean["deadline_s"] = _number(rnd["deadline_s"], "deadline_s", 1, 7 * 86400)
    prompts, seen = [], set()
    for p in raw:
        if not isinstance(p, dict):
            raise RoundRefused("a song of the round is not a mapping")
        if not safe_name(p.get("name")):
            raise RoundRefused(f"a song name is not a plain name: {str(p.get('name'))[:60]!r}")
        if p["name"].lower() in seen:
            raise RoundRefused(f"the song name {p['name']!r} is used twice")
        seen.add(p["name"].lower())
        prompts.append({"name": p["name"], "caption": _text(p.get("caption"), "a caption"),
                        "lyrics": _text(p.get("lyrics"), "lyrics"),
                        "probe": _text(p.get("probe") or p["name"], "a probe name"),
                        "id": _text(p.get("id") or p.get("probe") or p["name"], "a probe id"),
                        "seed": _number(p.get("seed", seed), "a song's seed", -2 ** 63, 2 ** 63 - 1, whole=True),
                        "own": p.get("own") if isinstance(p.get("own"), str) else None})
    clean["prompts"] = prompts
    return clean


# ---------------------------------------------------------------- the adapter state (what a round's weights are)


def adapter_targets(nets: dict) -> dict:
    """{"<net>.<param name>": Parameter} for every trainable parameter (core.loop.trainable_parameters, the function
    remoterender.adapter_state uses on the instance): the adapter tensors (LoRA A/B, LoKr factors, DoRA magnitudes)
    are the only ones with requires_grad on a stage built for this."""
    from .core.loop import trainable_parameters

    return trainable_parameters(nets)


def apply_adapter_state(nets: dict, state) -> int:
    """Copy a round's weights ({"<net>.<name>": tensor}) in place into the stage's adapter parameters (amendment 8's way:
    the objects stay, only their values change). Every adapter tensor must be present with the right shape and finite
    numbers, and nothing may be left over: a half-loaded adapter would render something no instance ever made. A net's
    own parameter names ("<name>") work when there is one net. Returns how many tensors were copied."""
    import torch

    if not isinstance(state, dict) or not state:
        raise RoundRefused("the round's weights are empty or not a mapping")
    targets = adapter_targets(nets)
    alias = dict(targets)
    if len(nets) == 1:
        (only,) = nets
        alias.update({k[len(only) + 1:]: p for k, p in targets.items()})
    unknown = sorted(str(k) for k in state if k not in alias)
    if unknown:
        raise RoundRefused(f"the round's weights hold tensors this model has no place for: {', '.join(unknown[:3])}")
    given = {id(alias[k]) for k in state}
    if given != {id(p) for p in targets.values()}:
        raise RoundRefused(f"the round's weights cover {len(given)} of the model's {len(targets)} adapter tensors")
    for key, tensor in state.items():
        param = alias[key]
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
            raise RoundRefused(f"the weight {key} is not a floating point tensor")
        if tuple(tensor.shape) != tuple(param.shape):
            raise RoundRefused(f"the weight {key} has shape {tuple(tensor.shape)}, the model's is {tuple(param.shape)}")
        if not bool(torch.isfinite(tensor).all()):
            raise RoundRefused(f"the weight {key} has numbers that are not finite")
    with torch.no_grad():
        for key, tensor in state.items():
            param = alias[key]
            param.copy_(tensor.to(device=param.device, dtype=param.dtype))
    return len(state)


def load_adapter_file(payload: bytes):
    """The round's lora.pt: torch.load with weights_only=True (plain tensors and numbers, never pickled code)."""
    import torch

    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)


# ---------------------------------------------------------------- the Renderer (amendment 11)


def default_stage_factory(prepare: dict, device: str):
    """(stage, nets): the run's family stage built for rendering on `device`, an adapter of the run's shape injected.
    The files come from this PC's Hugging Face cache (downloaded when missing); the instance's paths never reach it."""
    import torch

    from .train import RunConfig, build_family

    model = dict(prepare["model"], device=device)
    cfg = RunConfig.from_dict({"family": prepare["family"], "dataset": "-", "output_dir": "-", "model": model})
    if str(device).startswith("cuda"):
        torch.cuda.set_device(device)
    _, stage = build_family(cfg)
    nets = stage.load_trainable(cfg.model)
    return stage, nets


def default_scorer_factory(prepare: dict, device: str):
    """The Scorer built from the run's references (probes.Scorer.from_references on the folder holding refs.npz and
    refs.json: no songs needed here); its scoring models download when missing. None when the run sent no references."""
    if not prepare.get("refs_dir"):
        return None
    from .probes import ProbeSettings, Scorer

    probes = prepare["probes"]
    settings = ProbeSettings.from_dict({"seeds": probes["seeds"], "neutral": probes["neutral"], "scores": probes["scores"],
                                        "held_out": probes.get("held_out") or None})
    return Scorer.from_references(prepare["refs_dir"], settings, device=device,
                                  hf_cache_dir=prepare.get("hf_cache_dir") or None)


def load_score_models(scorer) -> None:
    """Download and load the scoring models this run uses now, not inside the first scored set: that is the self-check,
    whose seconds tell the instance how fast this PC is. One that does not load is marked broken by the scorer."""
    from .probes import Scorer

    if not isinstance(scorer, Scorer):
        return
    for name in ("clap", "lyrics", "aesthetics"):
        if name != "lyrics" or (scorer.supports_lyrics and not scorer.instrumental):  # (else it is never scored)
            scorer._model(name)
            scorer.offload()  # one at a time on the GPU, as the sets score


# MT: amendment 11, one class for the in-process path and every pool worker (RT's Renderer lives in probeworker.py)
class Renderer:
    """Renders and scores songs on one GPU. In this process for one GPU, and inside each worker process of the pool.

        Renderer(stage_factory, scorer_factory, device)
        load(prepare) -> {gpu, vram_gb, uuid}
        render(round, prompts_chunk, lora_state) -> [{name, path, seconds, ...}]   (one per prompt, in order)
        score(round, renders) -> [records]                                       (one per render, in order)
        close()

    `stage_factory(prepare, device) -> (stage, nets)`; `scorer_factory(prepare, device) -> Scorer` (None: no scoring).
    `round` carries kind, step, seconds, steps, guidance, seed and `out_dir` (where the WAV files go); a prompt carries
    name, caption, lyrics, probe, id, seed, own. `lora_state` is the loaded weights (None: leave the adapter as it is,
    which at load time is the untrained one)."""

    def __init__(self, stage_factory, scorer_factory, device: str, host: str | None = None):
        self.stage_factory, self.scorer_factory, self.device = stage_factory, scorer_factory, device
        self.host = host or socket.gethostname()
        self.stage = self.nets = self.scorer = None
        self.rendered_on = ""
        self.info: dict = {}

    def load(self, prepare: dict | None) -> dict:
        self.stage, self.nets = self.stage_factory(prepare, self.device)
        self.scorer = self.scorer_factory(prepare, self.device) if self.scorer_factory else None
        load_score_models(self.scorer)
        self.info = device_info(self.device)
        self.rendered_on = f"{self.host} {self.info['gpu']}"
        return dict(self.info)

    def render(self, round_: dict, prompts: list, lora_state=None) -> list[dict]:
        from .core.loop import eval_mode

        if self.stage is None:
            raise RuntimeError("the Renderer is not loaded")
        if isinstance(lora_state, (bytes, bytearray)):  # the round's raw lora.pt: torch.load(weights_only=True) here
            lora_state = load_adapter_file(bytes(lora_state))
        if lora_state is not None:
            apply_adapter_state(self.nets, lora_state)
        out_dir = Path(round_["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out_dir / f".render_{os.getpid()}"
        order: dict[int, list[int]] = {}
        for i, p in enumerate(prompts):  # a song's noise comes from its own seed, so grouping by seed changes nothing (amendment 2)
            order.setdefault(int(p.get("seed", round_["seed"])), []).append(i)
        results: list[dict | None] = [None] * len(prompts)
        step = max(0, int(round_.get("step", 0)))
        try:
            with eval_mode(self.nets):
                for seed, idx in order.items():
                    named = [{"name": prompts[i]["name"], "caption": prompts[i].get("caption", ""),
                              "lyrics": prompts[i].get("lyrics", "")} for i in idx]
                    started = time.monotonic()
                    gen = self.stage.render(self.nets, named, round_["seconds"], seed, round_["steps"],
                                            round_["guidance"], tmp, step)
                    try:
                        made = list(gen)
                    finally:
                        close = getattr(gen, "close", None)
                        if callable(close):
                            close()
                    if len(made) != len(idx):
                        raise RuntimeError(f"the stage rendered {len(made)} songs for {len(idx)} prompts")
                    each = (time.monotonic() - started) / max(1, len(idx))
                    for i, r in zip(idx, made):
                        final = out_dir / f"{prompts[i]['name']}.wav"
                        os.replace(r["path"], final)
                        results[i] = {**{k: v for k, v in prompts[i].items()}, "path": str(final),
                                      "seconds": r.get("seconds"), "render_seconds": round(each, 3)}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return results  # type: ignore[return-value]

    def score(self, round_: dict, renders: list) -> list[dict]:
        items = [{"probe": r.get("probe") or r["name"], "seed": r["seed"], "path": r["path"], "path_out": f"{r['name']}.wav",
                  "caption": r.get("caption", ""), "lyrics": r.get("lyrics", ""), "own": r.get("own"),
                  "id": r.get("id") or r.get("probe") or r["name"]} for r in renders]
        if self.scorer is None:  # nothing to score with: one bare record per render (the helper then sends none)
            records = [{"step": int(round_.get("step", 0)), "probe": it["probe"], "probe_id": it["id"], "seed": it["seed"],
                        "path": it["path_out"]} for it in items]
        else:
            records = self.scorer.score_set(int(round_.get("step", 0)), items)
        for rec in records:
            rec["rendered_on"] = self.rendered_on
        return records

    def close(self) -> None:
        scorer, self.scorer = self.scorer, None
        if scorer is not None:
            try:
                scorer.close()
            except Exception:  # noqa: BLE001
                log.debug("scorer close failed", exc_info=True)
        self.stage = self.nets = None
        release_gpu()


def load_renderer(local: dict, device: str):
    """(Renderer, info) on this PC's GPU; raises what the load raises (OOM included)."""
    renderer = Renderer(default_stage_factory, default_scorer_factory, device)
    return renderer, renderer.load(local)


def scores_seen(records: list[dict], wanted: list[str]) -> list[str]:
    """The score names (of those wanted) that actually produced values in these records: what this PC can score."""
    def has(rec: dict, name: str) -> bool:
        if name == "clap":
            return any(rec.get(k) is not None for k in ("style_train", "style_held_out", "prompt_match"))
        if name == "lyrics":
            return rec.get("wer") is not None or "transcript" in rec  # (wer is None for instrumental text; Whisper still ran)
        if name == "aesthetics":
            return rec.get("aesthetics") is not None
        if name == "memorization":
            return rec.get("melody") is not None or rec.get("lyrics") is not None
        return False

    return [n for n in wanted if any(has(r, n) for r in records)]


# ---------------------------------------------------------------- the helper


ROUND_NAME = re.compile(r"[0-9]+_[A-Za-z0-9-]+_[0-9]+")


def job_ok(job) -> bool:
    """A job name as the bridge's job_folder takes it: one plain part (no separator, no Windows device or colon)."""
    if not isinstance(job, str) or not job or len(job) > 200 or job in (".", "..") or any(c in job for c in "/\\\x00"):
        return False
    _vast_path()
    from rulz_remote import windows_safe_part  # noqa: PLC0415

    return windows_safe_part(job)


OWNER_FILE = "owner.txt"  # in the work folder: which helper wrote it last


def run_folder(work_dir: Path, token) -> Path:
    """This PC's folder for a run: named by a hash of the instance's run token, never by the token itself, so no token
    (say "../..") can point it outside work_dir."""
    return work_dir / hashlib.sha256(str(token).encode("utf-8")).hexdigest()[:16]


def inside(path: Path, root: Path) -> Path:
    """path, after checking that it resolves to a folder under root (not root itself): the guard before anything is
    written to it or removed from it."""
    real, base = Path(path).resolve(), Path(root).resolve()
    if base not in real.parents:
        raise RuntimeError(f"{path} leaves the helper's work folder {root}")
    return path


@dataclass
class Options:
    instance: str
    device: str = "cuda:0"
    status_file: Path | None = None
    key: str | None = None
    work_dir: Path | None = None
    workers: str = "auto"  # "process": one worker process per GPU even for one GPU (auto: only for two or more)
    expected: dict = field(default_factory=dict)  # device -> {uuid, name} the card must be after loading


class Helper:
    """The state machine. tick() is one look at the instance (the main loop calls it every second); work (preparing
    for a run, rendering a round) runs in one worker thread at a time, so ticks and heartbeats go on meanwhile."""

    def __init__(self, opts: Options, connect, status: Status | None = None):
        self.o, self.connect = opts, connect
        self.host = socket.gethostname()
        self.status = status or Status(opts.status_file, opts.instance, opts.device)
        self.work_dir = Path(opts.work_dir) if opts.work_dir else (
            (Path(opts.status_file).parent if opts.status_file else state_dir()) / f"{opts.instance}_work")
        self.owner = f"{os.getpid()}-{time.time_ns()}"  # (see OWNER_FILE)
        self.stop = threading.Event()
        self.hb: Bridge | None = None  # the main loop's connection
        self.wb: Bridge | None = None  # the worker's
        self.range_bridges: list[Bridge] = []  # extra connections: a round's weights down, its songs up
        self.worker: threading.Thread | None = None
        self.renderer = None
        self.devices = split_devices(opts.device)
        self.use_pool = len(self.devices) > 1 or opts.workers == "process"
        self.pool = None  # renderpool.RenderPool when use_pool
        self.pool_note = ""  # which GPUs did not load or were dropped, kept in the status message
        self.pool_lost = False  # every GPU was dropped and the pool has not come back: no heartbeats until it does
        self.token: str | None = None  # the run this helper is prepared (or preparing) for
        self.prepared = False
        self.local: dict = {}  # localize_prepare's answer for the prepared run
        self.covered: set[str] = set()  # score names no scorer produces for this run (refs.json's broken, lyrics when there are none)
        self.kinds: list[str] = []
        self.scores: list[str] = []  # the score names this PC produces (ready.json)
        self.set_seconds: dict = {}  # measured seconds of a whole set per kind (self-check, then real rounds)
        self.gpu_name = opts.device
        self.next_prepare = 0.0
        self.not_ready_reason = ""
        self.old_ready_gone = False  # an earlier helper's ready.json was looked for (once per run)
        self.rounds_done = 0
        self.claims: set[tuple] = set()  # (run token, round) this helper claimed and has not put back
        self.given_back: set[str] = set()  # rounds this helper lost in claimed/ and put back once
        self.tries = 0
        self.next_connect = 0.0
        self.wtries, self.wnext = 0, 0.0  # the worker's own backoff
        self.last_beat = 0.0
        self.job = ""

    # ------------------------------------------------------------ the main loop's side
    def tick(self, now: float | None = None) -> None:
        """One look: connect if needed, find the running run, heartbeat, start work. Never raises for a dropped line."""
        now = time.time() if now is None else now
        if self.hb is None:
            if now < self.next_connect:
                self.status.touch()
                return
            try:
                self.hb = self.connect()
            except Disconnected as e:
                wait = BACKOFF[min(self.tries, len(BACKOFF) - 1)]
                self.tries += 1
                self.next_connect = now + wait
                self.status.update(state="connecting", message=f"Cannot reach instance {self.o.instance}: {e}. "
                                   f"Trying again in {wait:.0f} s")
                log.warning("Cannot reach instance %s: %s (again in %.0f s)", self.o.instance, e, wait)
                return
            log.info("Connected to instance %s", self.o.instance)
        try:
            self._look(now)
        except Disconnected as e:
            log.warning("Lost the connection to instance %s: %s", self.o.instance, e)
            self._drop_hb()
            self.status.update(state="connecting", message=f"The connection dropped: {e}")
        except BridgeError as e:
            log.warning("The instance refused: %s", e)
            self.status.update(state="error", message=str(e))

    def _drop_hb(self) -> None:
        if self.hb is not None:
            self.hb.close()
        self.hb = None
        self.next_connect = 0.0

    def _look(self, now: float) -> None:
        runs = self.hb.call("runs")[0].get("runs") or []
        self.tries = 0  # a call went through: only now is the connection good
        entry = runs[0] if runs else None
        if entry is None or not entry.get("run", {}).get("run_token") or not job_ok(entry.get("job")):
            if self.token is not None and not self._busy():
                self._reset(None)
            if not self._busy():
                self.status.update(state="idle", job="", behind=0,
                                   message="No run is rendering remotely on this instance yet.")
            else:
                self.status.touch()
            return
        run = entry["run"]
        job, token = entry["job"], run["run_token"]
        if token != self.token:
            if self._busy():  # still working for the old run: its end comes first
                self.status.touch()
                return
            self._reset(token)
        self.job = job
        # A ready.json an earlier helper of this PC left for this run would, with this helper's heartbeats, get it rounds
        # it cannot render yet. Not while the worker runs: it may just have written its own.
        if not self.prepared and not self.old_ready_gone and not self._busy():
            old = entry.get("ready")
            if isinstance(old, dict) and old and old.get("host") == self.host:
                self.hb.write_json(f"{job}/remote_render/prepare/ready.json", {})
            self.old_ready_gone = True
        # no heartbeat while every GPU of the pool is gone: the instance then sees the helper stale and stops delegating,
        # instead of handing rounds to a helper that can only fail them
        if (now - self.last_beat >= HEARTBEAT_EVERY or self.last_beat == 0.0) and not self.pool_lost:
            self.hb.call("heartbeat", job=job, run_token=token, host=self.host, gpu=self.gpu_name,
                         set_seconds=dict(self.set_seconds))
            self.last_beat = now
        mine = [r for r in entry.get("rounds") or []
                if isinstance(r, str) and ROUND_NAME.fullmatch(r) and self._kind(r) in self.kinds]
        self.status.data["job"] = job
        if self._busy():
            self.status.update(behind=len(mine))
            return
        if not entry.get("has_prepare"):
            self.status.update(state="preparing", job=job, behind=0, message="Waiting for the run to prepare its files.")
        elif not self.prepared:
            if now < self.next_prepare:
                self.status.update(state="not_ready", job=job, message=self.not_ready_reason)
            else:
                self._start(self._prepare, entry)
        elif self._give_back(job, entry.get("claimed")):
            self.status.touch()  # the next look finds the round where it now is
        elif mine:
            self.status.update(job=job, behind=len(mine) - 1)
            self._start(self._render, entry, sorted(mine, key=lambda r: (self._kind(r) != "probe", r))[0])
        else:
            self.status.update(state="ready", job=job, behind=0, message=self.pool_note)

    def _give_back(self, job: str, claimed) -> bool:
        """Rounds this helper claimed that are still in claimed/ while its worker is idle: the connection dropped during
        the round. The heartbeats go on, so the instance would wait for them. Each goes back to rounds/ once and is
        rendered again; the second time it goes to failed/, so the instance renders it. True when one moved.
        Any other round there may be in work at a second helper (another PC, another WebUI): left to the instance."""
        base, moved = f"{job}/remote_render", False
        for name in claimed or []:
            if not isinstance(name, str) or not ROUND_NAME.fullmatch(name) or (self.token, name) not in self.claims:
                continue
            again = name in self.given_back
            if again:
                try:
                    self.hb.write_json(f"{base}/claimed/{name}/error.json",
                                       {"error": "the connection dropped twice during this round"})
                except BridgeError:  # the instance took it back meanwhile
                    continue
            else:  # before the rename: from then on another helper may claim it, also when the reply is lost
                self.claims.discard((self.token, name))
            if self.hb.rename(f"{base}/claimed/{name}", f"{base}/{'failed' if again else 'rounds'}/{name}"):
                log.warning("Round %s was left unfinished: %s", name, "failed" if again else "rendering it again")
                self.given_back.add(name)
                moved = True
        return moved

    @staticmethod
    def _kind(round_name: str) -> str:
        parts = round_name.split("_")
        return parts[1] if len(parts) > 2 else ""

    def _busy(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def _start(self, fn, *args) -> None:
        self.worker = threading.Thread(target=self._guard, args=(fn, *args), daemon=True, name="render-worker")
        self.worker.start()

    def _guard(self, fn, *args) -> None:
        """The worker's body: nothing it raises may end the helper."""
        try:
            fn(*args)
        except Disconnected as e:
            log.warning("The worker's connection dropped: %s", e)
            self._drop_wb()
            self.status.update(state="connecting", message=f"The connection dropped: {e}")
        except Stopping:
            log.info("The worker stopped with the helper.")
        except Exception as e:  # noqa: BLE001
            log.error("Worker failed: %s", traceback.format_exc())
            self.status.update(state="error", message=f"{type(e).__name__}: {e}")

    def _drop_wb(self) -> None:
        self._drop_ranges()
        if self.wb is not None:
            self.wb.close()
        self.wb = None

    def _reset(self, token: str | None) -> None:
        """A different run (or none): the old run's model goes, the next one is prepared from scratch."""
        self._drop_ranges()
        self._free_renderer()
        self.token, self.prepared, self.kinds, self.next_prepare, self.not_ready_reason = token, False, [], 0.0, ""
        self.local, self.scores, self.set_seconds = {}, [], {}
        self.last_beat = 0.0
        self.old_ready_gone = False
        self.rounds_done = 0
        self.given_back = set()
        self.pool_note, self.pool_lost = "", False
        self.status.update(rounds_done=0, last_round="", last_seconds=0.0, gpus=[])

    # ------------------------------------------------------------ the worker's side
    def _free_renderer(self) -> None:
        """Drop the model (the only reference), then collect; with a pool, stop its worker processes (which gives their
        GPUs' memory back by dying). Bounded: the tick thread calls this too."""
        renderer, self.renderer = self.renderer, None
        pool, self.pool = self.pool, None
        if pool is not None:
            pool.close()
        elif renderer is not None:
            try:
                renderer.close()
            except Exception:  # noqa: BLE001
                log.debug("renderer close failed", exc_info=True)
            del renderer
            release_gpu()

    def _pool_changed(self) -> None:
        """The pool's GPUs changed state: the status file's gpus (and the message, when one was dropped)."""
        pool = self.pool
        if pool is None:
            return
        self.pool_note = pool.note()
        kw = {"gpus": pool.snapshot()}
        if self.pool_note:
            kw["message"] = self.pool_note
        self.status.update(**kw)

    def _bridge(self) -> Bridge:
        """The worker's connection, with the same backoff as the main loop's."""
        if self.wb is None:
            now = time.time()
            if now < self.wnext:
                raise Disconnected(f"waiting {self.wnext - now:.0f} s before trying again")
            try:
                self.wb = self.connect()
            except Disconnected:
                self.wnext = now + BACKOFF[min(self.wtries, len(BACKOFF) - 1)]
                self.wtries += 1
                raise
        return self.wb

    def _wok(self) -> None:
        self.wtries, self.wnext = 0, 0.0

    def _prepare(self, entry: dict) -> None:
        job, run = entry["job"], entry["run"]
        base = f"{job}/remote_render"
        self.status.update(state="preparing", job=job, message="Reading the run's settings.")
        t0 = time.time()
        problem = None
        try:
            try:
                ready = self._prepare_run(job, base, run)
                ready["load_seconds"] = round(time.time() - t0, 1)
                self._bridge().write_json(f"{base}/prepare/ready.json", ready)
            except (NotReady, Disconnected, Stopping):
                raise
            except Exception as e:  # noqa: BLE001 - whatever it is, say so and wait: no retry every second
                log.error("Preparing failed: %s", traceback.format_exc())
                problem = f"Could not prepare: {type(e).__name__}: {e}"[:400]
            if problem:  # (outside the except block: its traceback holds the model, so nothing would be freed)
                self._free_renderer()
                raise NotReady(problem, delay=60.0)
        except NotReady as e:
            self.prepared = False
            self.not_ready_reason = e.reason
            self.next_prepare = time.time() + (e.delay or RETRY_PREPARE) if e.retry else float("inf")
            log.warning("Not ready for %s: %s", job, e.reason)
            self.status.update(state="not_ready", message=e.reason)
            try:
                failure = {"run_token": run["run_token"], "reason": e.reason, "time": time.time()}
                if e.selfcheck is not None:
                    failure["selfcheck"] = e.selfcheck
                self._bridge().write_json(f"{base}/prepare/not_ready.json", failure)
            except (BridgeError, Disconnected) as err:
                log.warning("Could not tell the instance why not: %s", err)
                if isinstance(err, Disconnected):
                    self._drop_wb()
            return
        self.prepared = True
        self.pool_lost = False  # (a pool that came back beats at once)
        self.last_beat = 0.0
        log.info("Ready to render %s on %s (%s) for %s", job, self.gpu_name, self.host, self.kinds)
        self.status.update(state="ready", gpu=self.gpu_name, message=self.pool_note)

    def _prepare_run(self, job: str, base: str, run: dict) -> dict:
        shared = remote()
        w = self._bridge()
        prep = w.get_json(f"{base}/prepare/prepare.json")
        self._wok()
        if not isinstance(prep, dict) or prep.get("run_token") != run["run_token"]:
            raise NotReady("the run's files are from an earlier run", retry=True)
        try:
            same = prep.get("protocol") == shared.PROTOCOL and prep.get("render_hash") == shared.render_hash(prep["family"])
        except Exception as e:  # noqa: BLE001 - e.g. a family this checkout has no folder for
            log.warning("render_hash failed: %s", e)
            same = False
        if not same:
            raise NotReady(VERSION_MISMATCH, retry=False)
        local = localize_prepare(prep, pc_settings())  # licence, own model table, bounds: NotReady when refused
        refs_name, meta_name = prep.get("refs"), prep.get("refs_meta")  # None: the run exports no references
        for n in (refs_name, meta_name):
            if n is not None and not safe_name(n):
                raise NotReady(f"the run's references are named {str(n)[:60]!r}, which is not a plain file name", retry=False)
        work = inside(run_folder(self.work_dir, run["run_token"]), self.work_dir)
        self._free_renderer()  # workers first: none may still write into the folder that goes next
        self.pool_note = ""
        shutil.rmtree(self.work_dir, ignore_errors=True)  # an earlier run's references and rounds
        work.mkdir(parents=True, exist_ok=True)
        (self.work_dir / OWNER_FILE).write_text(self.owner, encoding="utf-8")
        local["refs_dir"], covered, baseline = None, set(), {}
        if refs_name and meta_name:
            self.status.update(message="Fetching the run's references.")
            for name, limit in ((refs_name, MAX_REFS_BYTES), (meta_name, MAX_REFS_JSON_BYTES)):
                if w.size(f"{base}/prepare/{name}") > limit:
                    raise NotReady(f"the run's reference file {name} is larger than this PC accepts", retry=False)
            refs = work / "refs"
            refs.mkdir(parents=True, exist_ok=True)
            (refs / "refs.npz").write_bytes(w.get(f"{base}/prepare/{refs_name}", limit=MAX_REFS_BYTES))  # the names Scorer.from_references reads
            meta_bytes = w.get(f"{base}/prepare/{meta_name}", limit=MAX_REFS_JSON_BYTES)
            (refs / "refs.json").write_bytes(meta_bytes)
            local["refs_dir"] = str(refs)
            try:
                meta = json.loads(meta_bytes.decode("utf-8"))
                baseline = meta.get("baseline") or {}
                covered = {b for b in meta.get("broken") or [] if isinstance(b, str)}  # what the instance cannot score either
                if meta.get("instrumental") or not meta.get("supports_lyrics", True):
                    covered.add("lyrics")  # never scored for this run, here or there
            except (ValueError, AttributeError):
                raise NotReady("the run's reference file refs.json cannot be read", retry=False) from None
        self.covered = covered
        self.local = local
        failure = None
        try:
            info = self._load_engine(local)
        except Stopping:
            raise
        except BaseException as e:  # noqa: BLE001 - an OOM comes as one of several kinds
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            log.error("Renderer load failed: %s", traceback.format_exc())
            text = f"{type(e).__name__}: {e}".strip().splitlines()[0][:300]
            if "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError":
                text = f"Out of GPU memory loading the model on {', '.join(self.devices)}. {text}"
            failure = f"Could not load the model on {', '.join(self.devices)}: {text}"
        if failure:  # (outside the except block: its traceback holds the half-loaded model)
            self._free_renderer()
            if not self.use_pool:  # a load that raised left no renderer to free, only what it had put on the GPU
                release_gpu()
            raise NotReady(failure)
        loaded = info["gpus"]
        problem = check_identity(self.o.expected, loaded)
        if problem:
            self._free_renderer()
            raise NotReady(problem, retry=False)
        self.gpu_name = " + ".join(g["name"] for g in loaded)
        selfcheck = self._self_check(local, work, baseline, prep.get("env"))
        self.kinds = list(KINDS)
        sizes = [g["vram_gb"] for g in loaded if g.get("vram_gb")]
        return {"run_token": run["run_token"], "recipe_hash": prep.get("recipe_hash"), "render_hash": prep.get("render_hash"),
                "host": self.host, "gpu": self.gpu_name, "vram_gb": min(sizes) if sizes else None,
                "uuid": ",".join(g.get("uuid") or "" for g in loaded).strip(","), "gpus": loaded,
                "scores": list(self.scores), "set_seconds": dict(self.set_seconds), "selfcheck": selfcheck,
                "kinds": list(self.kinds), "time": time.time()}

    def _load_engine(self, local: dict) -> dict:
        """Load the Renderer (one GPU in process) or the pool; {"gpus": [{device, name, uuid, vram_gb}]}."""
        if self.use_pool:
            log_dir = Path(self.o.status_file).parent if self.o.status_file else state_dir()
            log_dir.mkdir(parents=True, exist_ok=True)
            self.pool = renderpool.RenderPool(self.devices, log_dir, f"{self.o.instance}_worker", self.stop,
                                              stage_factory=STAGE_FACTORY, scorer_factory=SCORER_FACTORY,
                                              on_change=self._pool_changed)  # (set first: shutdown must reach it)
            self.status.update(message=f"Loading the model on {', '.join(self.devices)}, one after another.")
            self.pool.load_all(local)
            self._pool_changed()
            if not self.pool.ready:
                failure = "; ".join(f"{s.device}: {s.error}" for s in self.pool.slots)
                raise RuntimeError(f"no GPU loaded ({failure})"[:600])
            return {"gpus": self.pool.gpus()}
        device = self.devices[0]
        self.status.update(message=f"Loading the model on {device}.")
        self._free_renderer()  # never a second model on top of the first
        self.renderer, info = load_renderer(local, device)
        return {"gpus": [{"device": device, "name": info.get("gpu") or device, "uuid": info.get("uuid") or "",
                          "vram_gb": info.get("vram_gb")}]}

    def _engine_round(self, rnd: dict, state, claim: float | None = None) -> tuple[list, list, float, float]:
        """(renders, records, seconds, render_seconds) of one round on the pool or the in-process Renderer. Probe rounds
        are scored (the pool's workers score their own chunks)."""
        kind, prompts = rnd["kind"], rnd["prompts"]
        pool = self.pool
        t0 = time.monotonic()
        if pool is not None:
            res = pool.run_round(rnd, prompts, state, kind, rnd.get("deadline_s"), claim=claim)
            return res.renders, res.records, res.seconds, res.seconds  # (render and score run together in a worker)
        renderer = self.renderer
        renders = renderer.render(rnd, prompts, state)
        render_s = time.monotonic() - t0
        records = renderer.score(rnd, renders) if kind == "probe" else []
        return renders, records, time.monotonic() - t0, render_s

    # MT: amendment 9, a self-check instead of RT's shadow round
    def _self_check(self, local: dict, work: Path, baseline: dict, instance: dict | None) -> dict:
        """Amendment 9: render the step-0 probe set with the untrained adapter, score it against the references, and
        compare each song's CLAP vector to the baseline the instance sent. Far apart -> NotReady (nothing is claimed
        that would be wrong). Also measures the seconds of a set of each kind."""
        probes, samples = local["probes"], local["samples"]
        prompts = [{"name": f"{p['name']}_s{seed}", "caption": p["caption"], "lyrics": p["lyrics"], "probe": p["name"],
                    "id": p["id"], "seed": seed, "own": p.get("own")} for seed in probes["seeds"] for p in probes["prompts"]]
        if not prompts:
            self.scores, self.set_seconds = [], {}
            return {"status": "skipped", "reason": "the run has no probe songs"}
        out = work / "selfcheck"
        rnd = {"kind": "probe", "step": SELFCHECK_STEP, "seq": 0, "seconds": samples["seconds"], "steps": samples["steps"],
               "guidance": samples["guidance"], "seed": samples["seed"], "prompts": prompts, "out_dir": str(out),
               "name": "selfcheck"}
        self.status.update(message="Checking that renders here match the instance's.")
        try:
            renders, records, seconds, render_s = self._engine_round(rnd, None)
        finally:
            shutil.rmtree(out, ignore_errors=True)
        wanted = probes["scores"]
        seen = scores_seen(records, wanted)
        self.scores = [n for n in wanted if n in seen or n in self.covered] if seen else []
        per_song = render_s / max(1, len(prompts))
        self.set_seconds = {"probe": round(seconds, 1), "sample": round(per_song * local["n_sample_prompts"], 1)}
        if not any(r.get("from_start") is not None for r in records):
            return {"status": "skipped", "reason": "no CLAP score to compare", "songs": len(prompts)}
        log.info("Self-check CLAP distances per song (seed, probe): %s", ", ".join(
            f"{r.get('seed')}/{r.get('probe')}={1.0 - float(r['from_start']):.4f}" for r in records
            if r.get("from_start") is not None))
        # Records identify their prompts by probe id and seed; identical inputs represent one render.
        prompt_by_id = {(p["id"], p["seed"]): p for p in prompts}
        distinct, distances, offsets = set(), [], []
        for r in records:
            p = prompt_by_id.get((r.get("probe_id") or r.get("probe"), r.get("seed")))
            if p is None:
                continue
            key = (p["seed"], p["caption"], p["lyrics"])
            if key in distinct:
                continue
            distinct.add(key)
            if r.get("from_start") is not None:
                distances.append({"probe": r["probe"], "seed": r["seed"],
                                  "distance": 1.0 - float(r["from_start"])})
            base = (baseline.get(p["id"]) or {}).get(str(p["seed"])) or {}
            offset = {"probe": r["probe"], "seed": r["seed"]}
            for name in ("style_train", "wer"):
                if r.get(name) is not None and base.get(name) is not None:
                    offset[name] = round(float(r[name]) - float(base[name]), 4)
            if len(offset) > 2:
                offsets.append(offset)
        if not distances:
            return {"status": "skipped", "reason": "no CLAP score to compare", "songs": len(distinct)}
        median = statistics.median(d["distance"] for d in distances)
        worst = max(d["distance"] for d in distances)
        import torch
        result = {"status": "ok", "median_distance": round(median, 4), "max_distance": round(worst, 4),
                  "limits": {"median": SELFCHECK_MEDIAN, "max": SELFCHECK_MAX}, "songs": len(distinct),
                  "distances": [{**d, "distance": round(d["distance"], 4)} for d in distances],
                  "offsets": offsets, "pc": {"gpu": self.gpu_name, "torch": str(torch.__version__)},
                  "instance": instance}
        log.info("Self-check CLAP distance median %.4f, worst %.4f; offsets: %s", median, worst, offsets)
        if median > SELFCHECK_MEDIAN or worst > SELFCHECK_MAX:
            result["status"] = "failed"
            self._free_renderer()
            raise NotReady(f"renders here do not match the instance's (CLAP distance median {median:.3f}, worst {worst:.3f}; "
                           f"allowed {SELFCHECK_MEDIAN} and {SELFCHECK_MAX}). Check that the same model files and versions are used.",
                           retry=False, selfcheck=result)
        return result

    def _drop_ranges(self) -> None:
        bridges, self.range_bridges = self.range_bridges, []
        for bridge in bridges:
            bridge.close()

    def _more_bridges(self, want: int) -> list[Bridge]:
        """Up to `want` extra connections (kept for the next transfer); fewer when one cannot be opened."""
        while len(self.range_bridges) < want:
            if self.stop.is_set():  # stopping: no new connections for shutdown to miss
                raise BridgeError("the helper is stopping")
            try:
                self.range_bridges.append(self.connect())
            except Disconnected as e:
                raise BridgeError("could not open range connection") from e
        return self.range_bridges[:want]

    def _fetch_lora(self, w: Bridge, path: str) -> tuple[bytes, int]:
        try:
            size = w.size(path)
            if size > MAX_LORA_BYTES:
                raise RoundRefused(f"the round's weights are {size} bytes, over this PC's limit of {MAX_LORA_BYTES}")
            if size < LORA_PARALLEL_MIN:
                return w.get(path), 1
            bridges = [w, *self._more_bridges(LORA_STREAMS - 1)]
            with ThreadPoolExecutor(max_workers=LORA_STREAMS) as pool:
                futures = []
                for i, bridge in enumerate(bridges):
                    start, end = size * i // LORA_STREAMS, size * (i + 1) // LORA_STREAMS
                    futures.append(pool.submit(bridge.get, path, start, end - start))
                parts = []
                for i, future in enumerate(futures):
                    try:
                        part = future.result()
                    except Disconnected:
                        if i == 0:
                            raise
                        raise BridgeError("range connection disconnected")
                    expected = size * (i + 1) // LORA_STREAMS - size * i // LORA_STREAMS
                    if len(part) != expected:
                        raise BridgeError("short range read")
                    parts.append(part)
            payload = b"".join(parts)
            if len(payload) != size:
                raise BridgeError("incorrect weights length")
            return payload, LORA_STREAMS
        except Disconnected:
            self._drop_ranges()
            raise
        except (BridgeError, OSError):
            self._drop_ranges()
            return w.get(path), 1

    def _render(self, entry: dict, name: str) -> None:
        job = entry["job"]
        base = f"{job}/remote_render"
        if not ROUND_NAME.fullmatch(name):  # (_look only picks such names; this keeps _render safe on its own)
            raise RuntimeError(f"not a round name: {name!r}")
        w = self._bridge()
        started = time.monotonic()
        if not w.rename(f"{base}/rounds/{name}", f"{base}/claimed/{name}"):
            return  # the trainer took it back first
        self.claims.add((self.token, name))  # (only a sure claim: a lost reply may hide that another helper won)
        claim_time = time.monotonic() - started
        claimed = f"{base}/claimed/{name}"
        pool = self.pool  # (once: the tick thread may free it when the run ends)
        self.status.update(state="rendering", job=job, message=f"Rendering {name}.")
        work = inside(run_folder(self.work_dir, self.token) / "rounds" / name, self.work_dir)
        failed = False
        try:
            rnd = validate_round(w.get_json(f"{claimed}/round.json"), self.token, name, self.local)
            fetch_start = time.monotonic()
            payload, streams = self._fetch_lora(w, f"{claimed}/lora.pt")
            fetch_time = time.monotonic() - fetch_start
            load_adapter_file(payload)  # refuse pickled or broken weights here; workers get the raw bytes (the pool passes them on)
            state = payload
            work.mkdir(parents=True, exist_ok=True)
            rnd["out_dir"], rnd["name"] = str(work / "out"), name
            render_start = time.monotonic()
            # MT (review fix): the round's stall cap runs from the start of rendering, not from the claim: a slow link
            # fetching lora.pt must not fail a live round (the instance's stale-heartbeat rule judges a slow PC)
            renders, records, seconds, _ = self._engine_round(rnd, state, claim=render_start)
            render_time = time.monotonic() - render_start
            names = [p["name"] for p in rnd["prompts"]]
            for r, n in zip(renders, names):
                if Path(r["path"]).name != f"{n}.wav" or not Path(r["path"]).is_file():
                    raise FileNotFoundError(f"the render made no {n}.wav")
            upload_start = time.monotonic()
            files = self._upload(w, claimed, [Path(r["path"]) for r in renders], records if self.scores and rnd["kind"] == "probe" else None)
            upload_time = time.monotonic() - upload_start
            w.write_json(f"{claimed}/done.json", {"seconds": round(seconds, 2), "files": files, "host": self.host,
                                                  "gpu": self.gpu_name})
            if w.rename(claimed, f"{base}/done/{name}"):
                self.rounds_done += 1
                set_time = render_time + upload_time
                self.set_seconds[rnd["kind"]] = round(set_time, 1)
                mb = len(payload) / 1_000_000
                log.info("Round %s: claim %.2f s, weights %.2f s (%.2f MB, %.2f MB/s, %d streams), "
                         "render %.2f s, upload %.2f s, total %.2f s", name, claim_time, fetch_time, mb,
                         mb / max(fetch_time, 1e-9), streams, render_time, upload_time, time.monotonic() - started)
                self.status.update(state="ready", message=self.pool_note, rounds_done=self.rounds_done, last_round=name,
                                   last_seconds=round(seconds, 2))
            else:
                log.warning("Round %s: the instance took it back first; its songs are dropped", name)
                self.status.update(state="ready", message=f"{name} was taken back by the instance.")
        except Disconnected:
            raise
        except BridgeError as e:
            # FileNotFoundError: the round's files went from claimed/ while they were read (taken back)
            if "round is gone" not in str(e) and not str(e).startswith("FileNotFoundError"):
                raise
            # the bridge refuses writes into a round folder the instance has renamed away
            log.warning("Round %s: the instance took it back while it was sent; its songs are dropped", name)
            self.status.update(state="ready", message=f"{name} was taken back by the instance.")
        except Stopping:
            # the helper is stopping: leave the claimed round to the instance's stale-heartbeat take-back
            log.info("Round %s: stopped with the helper", name)
            raise
        except Exception as e:  # noqa: BLE001 - the instance is told, then renders the round itself
            log.error("Round %s failed: %s", name, traceback.format_exc())
            failed = True
            try:
                w.write_json(f"{claimed}/error.json", {"error": f"{type(e).__name__}: {e}",
                                                       "traceback": traceback.format_exc()})
                w.rename(claimed, f"{base}/failed/{name}")
            except (BridgeError, Disconnected) as err:
                log.warning("Could not report the failure: %s", err)
                if isinstance(err, Disconnected):
                    if pool is None:
                        release_gpu()  # (frees less than below, but this path does not get there)
                    raise
            self.status.update(state="ready", message=f"{name} failed: {type(e).__name__}: {e}")
            if pool is not None and not pool.live and not self.stop.is_set():
                # every GPU is gone: load them all again at once, and stay silent until one is back
                log.warning("Every GPU of the pool was dropped; loading the model again.")
                self.pool_lost, self.prepared, self.next_prepare = True, False, 0.0
                note = self.pool_note
                self._free_renderer()
                self.status.update(state="preparing", message=f"Every GPU was dropped. {note}".strip(), gpus=[])
        finally:
            shutil.rmtree(work, ignore_errors=True)
        if failed and pool is None:
            # an OOM leaves cached blocks behind (a pool's workers are processes: they died with it). Outside the except
            # block: its traceback holds the round's tensors
            release_gpu()

    # MT: amendment 1, uploads over several connections (RT parallelised only downloads); songs and scores.json, not pictures
    def _upload(self, w: Bridge, claimed: str, wavs: list[Path], records: list | None) -> list[str]:
        """Each WAV into claimed/<round>/out/<name>.wav, over several connections at once (amendment 1), then
        out/scores.json (the score records, when this PC scored the round). Returns the file names sent."""
        jobs = [(f"{claimed}/out/{p.name}", p) for p in wavs]
        n = min(UPLOAD_STREAMS, len(jobs)) if len(jobs) >= UPLOAD_PARALLEL_MIN else 1
        buckets = [jobs[i::n] for i in range(n)]

        def send(bridge: Bridge, bucket: list) -> None:
            for dst, src in bucket:
                bridge.put(dst, src.read_bytes())

        if n == 1:
            send(w, buckets[0])
        else:
            try:
                bridges = [w, *self._more_bridges(n - 1)]
            except BridgeError:
                self._drop_ranges()
                bridges = [w]
                buckets = [jobs]
            redo = []
            with ThreadPoolExecutor(max_workers=len(bridges)) as pool:
                futures = [pool.submit(send, b, bucket) for b, bucket in zip(bridges, buckets)]
                for i, future in enumerate(futures):
                    try:
                        future.result()
                    except (Disconnected, BridgeError):
                        if i == 0:
                            raise
                        redo.append(buckets[i])
            if redo:  # an extra connection dropped: its files go over the main one
                self._drop_ranges()
                for bucket in redo:
                    send(w, bucket)
        if records is not None:
            w.write_json(f"{claimed}/out/scores.json", records)
        return [p.name for p in wavs] + (["scores.json"] if records is not None else [])

    # ------------------------------------------------------------ the whole run
    def run(self) -> None:
        """Ticks every second in a thread of its own, so the main thread stays free for signals (Windows does not
        interrupt a blocking pipe read for one), until stop is set."""
        loop = threading.Thread(target=self._loop, daemon=True, name="render-loop")
        loop.start()
        try:
            while not self.stop.wait(0.5):
                pass
        finally:
            self.shutdown(loop)

    def _loop(self) -> None:
        while not self.stop.is_set():
            try:
                self.tick()
            except Exception as e:  # noqa: BLE001 - a bug here must not end the helper
                log.error("Look failed: %s", traceback.format_exc())
                self.status.update(state="error", message=f"{type(e).__name__}: {e}")
            self.stop.wait(TICK)

    def shutdown(self, loop: threading.Thread | None = None) -> None:
        """Stop: close both connections (which unblocks a worker waiting on one), give a render a few seconds, and
        write "stopped". A render cannot be interrupted: the instance takes its round back when the heartbeat stops."""
        self.stop.set()
        pool = self.pool
        if pool is not None:
            pool.kill_all()  # first of all: a worker process must not outlive the helper
        self._drop_hb()
        self._drop_wb()
        for t in (loop, self.worker):
            if t is not None and t.is_alive():
                t.join(10)
        if pool is not None:
            pool.kill_all()  # (one that was still starting when the first call ran)
        if not self._busy() and not (loop is not None and loop.is_alive()):
            # the references: instance ids are new for each rental, so no later helper would clear this folder. Only
            # while it is still ours: a restarted WebUI's helper for the same instance uses the same folder.
            try:
                ours = (self.work_dir / OWNER_FILE).read_text(encoding="utf-8") == self.owner
            except (OSError, ValueError):
                ours = False
            if ours:
                shutil.rmtree(self.work_dir, ignore_errors=True)
        self.status.close(state="stopped", message="Stopped.")
        log.info("Stopped.")


# ---------------------------------------------------------------- command line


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
    """Set `stop` when stdin closes: the WebUI's end of the pipe closes when it stops the helper or dies.

    On Windows stdin is never read with a blocking call: a thread waiting in ReadFile on a pipe makes every other
    thread's DLL load wait with it (a DLL's C runtime looks at the standard handles as it starts), so importing torch
    in the worker hung for as long as the WebUI kept the pipe open. PeekNamedPipe asks without waiting. A stdin that is
    no pipe (a console) is not watched."""
    try:
        fd = sys.stdin.fileno()
    except (AttributeError, OSError, ValueError):  # no stdin (pythonw)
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
            return  # not a pipe: nothing to watch, and no reason to stop
        if waiting:
            try:
                os.read(fd, waiting)  # data is there, so this does not wait
            except OSError:
                break
        stop.wait(poll)
    stop.set()


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m rulzmusic.renderhelper", description=__doc__.split("\n\n")[0])
    p.add_argument("--instance", help="the vast.ai instance id")
    p.add_argument("--device", default="cuda:0", help="the GPU of this PC to render on, e.g. cuda:1; several, "
                   "comma-separated (cuda:1,cuda:3), split each round's songs between them")
    p.add_argument("--gpu-uuid", default="", help="the GPU(s) by UUID, comma-separated (as --list-gpus prints them); "
                   "mapped to this boot's device numbers at start, and used instead of --device")
    p.add_argument("--workers", choices=("auto", "process"), default="auto", help=argparse.SUPPRESS)  # process: a worker
    # process even for one GPU (auto: only for two or more); to prove the pool on real hardware
    p.add_argument("--status-file", default="", help="default: <state home>/render_helper/<instance>.json")
    p.add_argument("--key", default=None, help="ssh key file")
    p.add_argument("--list-gpus", action="store_true", help="print this PC's GPUs as JSON and exit; loads no model")
    p.add_argument("--ignore-stdin", action="store_true", help="do not stop when stdin closes (the WebUI starts the "
                   "helper with a pipe and ends it by closing it)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.list_gpus:
        print(json.dumps(list_gpus()))
        return 0
    if not args.instance:
        print("--instance is required", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S",
                        stream=sys.stdout)
    status_file = Path(args.status_file) if args.status_file else state_dir() / f"{args.instance}.json"
    uuids = [u.strip() for u in args.gpu_uuid.split(",") if u.strip()]
    try:
        gpus = list_gpus()
    except Exception as e:  # noqa: BLE001 - no listing: nothing is expected of the cards, UUIDs cannot be mapped
        log.warning("Could not list the GPUs: %s", e)
        gpus = []
    try:
        devices, expected = resolve_devices(args.device, uuids, gpus)
    except GpuNotFound as e:
        Status(status_file, args.instance, args.device).close(state="error", message=str(e))
        print(str(e), file=sys.stderr)
        return 2
    opts = Options(instance=args.instance, device=",".join(devices), status_file=status_file, key=args.key,
                   workers=args.workers, expected=expected)
    helper = Helper(opts, SshConnector(int(args.instance) if str(args.instance).isdigit() else None, args.key))

    def stop(*_):
        helper.stop.set()

    for name in ("SIGTERM", "SIGINT", "SIGBREAK"):  # SIGBREAK: Ctrl+Break, Windows only
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), stop)
    if not args.ignore_stdin:
        threading.Thread(target=watch_stdin, args=(helper.stop,), daemon=True, name="stdin-watch").start()
    log.info("Render helper for instance %s on %s", args.instance, ",".join(devices))
    helper.run()
    if helper._busy():  # a render that would not stop: leave without waiting for the interpreter's teardown
        logging.shutdown()
        os._exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
