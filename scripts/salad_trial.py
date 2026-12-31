#!/usr/bin/env python3
"""Phase 0 of docs/saladcloud-plan.md: one short, paid trial on SaladCloud that answers whether the trainer can run
there. Not part of the app. Standard library and the OpenSSH client only.

    python scripts/salad_trial.py check                            # reads only: GPUs, prices, quota, your ssh key
    python scripts/salad_trial.py run --gpu "RTX 3090"             # shows the plan and the cost; creates nothing
    python scripts/salad_trial.py run --gpu "RTX 3090" --spend     # asks you to type yes, then bills
    python scripts/salad_trial.py schedule --gpu "RTX 3060 (12 GB)" [--spend]   # the timed stop instead (see below)
    python scripts/salad_trial.py app --gpu "RTX 3090 (24 GB)" [--spend]        # the trainer's own image (see below)
    python scripts/salad_trial.py stop                             # stops the last trial's group (after a crash)
    python scripts/salad_trial.py delete                           # deletes the last trial's group

Needs SALAD_API_KEY, SALAD_ORGANIZATION and SALAD_PROJECT in the environment, and your Ed25519 or RSA public key saved
in the SaladCloud Portal under SSH Keys. Turn off auto-recharge first: then the prepaid credit is a hard limit.

What it does: creates a group with one replica (stopped), reads it back, starts it, tests ssh, files and the GPU, lets
the container exit and watches what Salad does, then checks the disk after a restart and after a stop and start. The
group is stopped at the end, after an error and on Ctrl+C. Only losing this PC or its internet connection can leave it going:
then run `stop`, or stop it in the Portal. The container also ends itself after the time limit, but whether that ends
the billing is one of the questions. The report never holds the API key or an address.

`schedule` asks another question: can SaladCloud itself end a run while this PC is off? It gives the group a schedule that
sets it to 0 machines at a minute (UTC), moves that minute forward once, as the app would while the PC is on, and then
only watches. It uses a small image and no ssh, and its container waits twice the time limit. Whether the API takes the schedule is found out before anything bills.

`app` is the test at the end of phase 2: the public image of this version (Dockerfile.salad), reached as the app reaches it
(vast/rulz_salad.py, vast/rulz_remote.py). It sends a small made-up dataset, trains MOSS-Image for a few steps (15 GB of
models, downloaded there), reads the log, and downloads the run and compares it. SaladCloud's schedule is set as a second
stop before it starts."""
from __future__ import annotations

import argparse
import base64
import calendar
import contextlib
import ctypes
import email.utils
import hashlib
import http.client
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib
from decimal import Decimal, InvalidOperation
from pathlib import Path

BASE = "https://api.salad.com/api/public"
HOME = Path(os.environ.get("RULZ_SALAD_HOME") or Path.home() / ".rulz_salad")
IMAGE = "docker.io/pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime"
SMALL_IMAGE = "docker.io/library/ubuntu:24.04"  # for the schedule test: about 30 MB
PRIORITIES = ("high", "medium", "low", "batch")
NAME = re.compile(r"rulz-trial-[0-9a-f]{8}")
URL_NAME = re.compile(r"[a-z][a-z0-9-]{0,61}[a-z0-9]")  # organizations and projects, as the API takes them
GB = 1024 ** 3
OUTER_BYTES = 1024 * 1024
SPEED_BYTES = 32 * 1024 * 1024
EXIT_WATCH = 900  # seconds the group is watched after its container ended: long enough to see in the Portal's usage
STOP_WAIT = 300
NODE_WAIT = 1500  # seconds a machine gets to download the image and start (seen: 5 to 8 minutes)
FIRST_END = 480  # seconds from the start of the schedule test to the first planned end, which is moved
MOVED_BY = 480  # seconds it is moved forward
FIRE_WAIT = 900  # seconds after the planned end in which SaladCloud must have ended it
LATEST = 300  # seconds after the moved end in which it must act: later, the old time could have done it
QUIET_WATCH = 600  # seconds without a machine after that
STOP_ROUNDS = 72  # times STOP_WAIT: how long the stop is tried while SaladCloud cannot be reached
APP_IMAGE = "ghcr.io/speedyrulz/rulz-trainer-salad"  # (its tag is the version)
APP_JOB = "salad_trial"
APP_STEPS = 20
APP_RUN = {"dataset_dir": f"datasets/{APP_JOB}", "steps": APP_STEPS, "resolution": 512, "save_every": APP_STEPS,
           "sample_every": APP_STEPS, "sample_prompts": ["a plain colored square"], "save_state": False}
READY = "RULZ-READY"
NO_SSHD = "RULZ-NO-SSHD"
PYTHON = "PATH=/venv/main/bin:/opt/conda/bin:$PATH:/usr/lib/wsl/lib python3 -"  # (an ssh session has its own PATH)

# The container's start command: sshd's files (used through Salad's ssh, no port is opened), then wait for the exit
# file or the time limit. $RULZ_PUBKEY is a public key. One line: the API refuses a command part with a line break in
# it, or with more than TEXT_LIMIT characters.
TEXT_LIMIT = 1000
BOOT = "; ".join((
    "rm -f /tmp/rulz-ready /tmp/rulz-exit",
    "cat /proc/sys/kernel/random/uuid > /tmp/rulz-id",  # another one at every boot
    # apt without pipelining (a proxy on the way may answer it with 400), and only what sshd needs
    "a='apt-get -o Acquire::Retries=3 -o Acquire::http::Pipeline-Depth=0'",
    "for try in 1 2 3 4; do [ -x /usr/sbin/sshd ] && break; [ $try = 1 ] || sleep 5; "
    "($a update && $a install -y --no-install-recommends openssh-server) > /tmp/rulz-boot.log 2>&1; done",
    "mkdir -p /run/sshd /root/.ssh", "chmod 700 /root/.ssh",
    "echo \"$RULZ_PUBKEY\" > /root/.ssh/authorized_keys", "chmod 600 /root/.ssh/authorized_keys",
    "ssh-keygen -A >> /tmp/rulz-boot.log 2>&1",
    f"if [ -x /usr/sbin/sshd ]; then echo {READY}; else echo {NO_SSHD}; tail -n 3 /tmp/rulz-boot.log; fi"
    " > /tmp/rulz-ready",
    "end=$(( $(date +%s) + RULZ_LIMIT ))",
    "while [ ! -e /tmp/rulz-exit ] && [ \"$(date +%s)\" -lt \"$end\" ]; do sleep 2; done", "exit 0"))

GPU_PROBE = r"""
import json, os, shutil, subprocess, time
out = {}
def part(name, func):
    try:
        out[name] = func()
    except Exception as e:
        out[name] = "FAILED: %s: %s" % (type(e).__name__, str(e)[:300])
part("nvidia_smi", lambda: subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
     "--format=csv,noheader"], capture_output=True, text=True, timeout=60).stdout.strip())
def memory():
    info = {}
    for line in open("/proc/meminfo"):
        key, _, value = line.partition(":")
        if key in ("MemTotal", "MemAvailable"):
            info[key + "_gb"] = round(int(value.split()[0]) / 1024 ** 2, 1)
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        if os.path.exists(path):
            info["limit"] = open(path).read().strip()
    return info
part("ram", memory)
part("disk_free_gb", lambda: round(shutil.disk_usage("/").free / 1024 ** 3, 1))
part("shm_gb", lambda: round(shutil.disk_usage("/dev/shm").total / 1024 ** 3, 2))
part("cpus", os.cpu_count)
part("kernel", lambda: os.uname().release)
import torch
part("torch", lambda: [torch.__version__, torch.version.cuda, torch.cuda.is_available()])
def train():
    net = torch.nn.Sequential(torch.nn.Linear(2048, 4096), torch.nn.GELU(), torch.nn.Linear(4096, 2048)).cuda()
    opt, x = torch.optim.AdamW(net.parameters()), torch.randn(64, 2048, device="cuda")
    for _ in range(20):
        with torch.autocast("cuda", torch.bfloat16):
            loss = net(x).square().mean()
        loss.backward(); opt.step(); opt.zero_grad()
    return "loss %.4f" % loss.item()
part("bf16_training", train)
def pinned():
    a = torch.empty(2 * 1024 ** 3, dtype=torch.uint8).pin_memory()
    torch.cuda.synchronize(); t = time.time()
    b = a.to("cuda", non_blocking=True); torch.cuda.synchronize()
    up = 2 / (time.time() - t); t = time.time()
    a.copy_(b, non_blocking=True); torch.cuda.synchronize()
    return {"to_gpu_gb_s": round(up, 1), "to_ram_gb_s": round(2 / (time.time() - t), 1)}
part("pinned_2gb", pinned)
def compiled():
    f = torch.compile(lambda v: (v.sin() * v.cos()).sum())
    return round(f(torch.randn(1000, device="cuda")).item(), 3)
part("torch_compile", compiled)
print("RULZ-JSON " + json.dumps(out))
"""


class TrialError(Exception):
    pass


class ApiError(TrialError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib would send the API key along to wherever a redirect points."""

    def redirect_request(self, *args, **kwargs):
        return None


class Api:
    """Salad's REST API. Reads are tried again; a change is sent once, and its caller checks the result with a read."""

    def __init__(self, key: str, org: str, project: str, opener=None, sleep=time.sleep):
        self.key, self.sleep, self.place = key, sleep, f"{org}/{project}"
        self.date = None  # SaladCloud's own clock in its last answer
        self.open = opener or urllib.request.build_opener(NoRedirect).open
        self.org = f"/organizations/{urllib.parse.quote(org, safe='')}"
        self.groups = f"{self.org}/projects/{urllib.parse.quote(project, safe='')}/containers"

    def call(self, method: str, path: str, body=None):
        tries = 4 if method == "GET" else 1
        for attempt in range(tries):
            request = urllib.request.Request(
                BASE + path, method=method, data=None if body is None else json.dumps(body).encode(),
                headers={"Salad-Api-Key": self.key, "Accept": "application/json", "User-Agent": "salad-trial/1",
                         "Content-Type": "application/merge-patch+json" if method == "PATCH" else "application/json"})
            try:
                with self.open(request, timeout=30) as reply:
                    raw = reply.read()
                    self.date = (getattr(reply, "headers", None) or {}).get("Date")
                return json.loads(raw) if raw.strip() else {}
            except urllib.error.HTTPError as e:
                try:
                    said = json.loads(e.read())
                    text = " ".join(str(said[k]) for k in ("type", "title", "detail") if said.get(k))
                    if said.get("errors"):  # which field was refused, and why
                        text += " " + json.dumps(said["errors"])
                except (ValueError, OSError, TypeError, AttributeError, http.client.HTTPException):
                    text = ""
                error = ApiError(f"SaladCloud answered {e.code}: {self.scrub(text) or 'no reason given'}", e.code)
                again = e.code == 429 or e.code >= 500
            except (OSError, ValueError, http.client.HTTPException) as e:  # (the last: an answer cut off)
                error, again = ApiError(f"SaladCloud gave no usable answer ({type(e).__name__})"), True
            if not again or attempt + 1 == tries:
                raise error
            self.sleep(2 ** attempt)

    def scrub(self, text: str) -> str:
        return text.replace(self.key, "<key>")[:800]

    def gpu_classes(self) -> list[dict]:
        return self.call("GET", self.org + "/gpu-classes").get("items") or []

    def check_project(self) -> None:
        """A read that needs the organization and the project, before anything is created."""
        try:
            self.call("GET", self.groups)
        except ApiError as e:
            raise ApiError(f"The project {self.place} cannot be read. Both names must be as in the Portal's address: "
                           f"/organizations/<org>/projects/<project>. {e}", e.status) from None

    def group(self, name: str) -> dict:
        return self.call("GET", f"{self.groups}/{name}")

    def instances(self, name: str) -> list[dict]:
        return self.call("GET", f"{self.groups}/{name}/instances").get("instances") or []

    def do(self, name: str, action: str) -> None:
        self.call("POST", f"{self.groups}/{name}/{action}")


# ---------------------------------------------------------------- what is rented


def price_of(gpu: dict, priority: str) -> Decimal:
    for row in gpu.get("prices") or []:
        if row.get("priority") == priority:
            try:
                price = Decimal(str(row.get("price")).strip().lstrip("$"))
            except InvalidOperation:
                break
            if price.is_finite() and price > 0:
                return price
            break
    raise TrialError(f"SaladCloud shows no usable {priority} price for {gpu.get('name')}.")


def pick_gpu(classes: list[dict], wanted: str) -> dict:
    """The one class with this id or exact name, else the only one whose name contains it."""
    exact = [g for g in classes if wanted.lower() in (str(g.get("id")).lower(), str(g.get("name")).lower())]
    found = exact or [g for g in classes if wanted.lower() in str(g.get("name")).lower()]
    if len(found) != 1:
        names = ", ".join(sorted(f"{g.get('name')} ({g.get('id')})" for g in found or classes))
        raise TrialError(f"{'Several GPUs match' if found else 'No GPU matches'} {wanted!r}. Name one of: {names}")
    return found[0]


def group_body(name: str, gpu: dict, args, pubkey: str) -> dict:
    return {"name": name, "display_name": name, "autostart_policy": False, "restart_policy": "never", "replicas": 1,
            "container": {"image": args.image, "priority": args.priority, "command": ["sh", "-c", BOOT],
                          "environment_variables": {"RULZ_PUBKEY": pubkey, "RULZ_LIMIT": str(args.max_minutes * 60)},
                          "resources": {"cpu": args.cpu, "memory": args.ram * 1024, "gpu_classes": [gpu["id"]],
                                        "shm_size": min(8, args.ram // 2) * 1024, "storage_amount": args.disk * GB}}}


def schedule_body(name: str, gpu: dict, args) -> dict:
    """A small container that only waits, well past the end of the test: its own exit must not be taken for the stop."""
    return {"name": name, "display_name": name, "autostart_policy": False, "restart_policy": "never", "replicas": 1,
            "container": {"image": args.image, "priority": args.priority,
                          "command": ["sh", "-c", f"sleep {args.max_minutes * 120}"],
                          "resources": {"cpu": 1, "memory": 2048, "gpu_classes": [gpu["id"]]}}}


def app_version() -> str:
    text = (Path(__file__).resolve().parents[1] / "rulztrainer" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.M).group(1)


def app_body(name: str, gpu: dict, args, pubkey: str) -> dict:
    """The trainer's image with its own start command (scripts/salad/boot.py)."""
    body = group_body(name, gpu, args, pubkey)
    container = body["container"]
    del container["command"]
    container["environment_variables"] = {"RULZ_PUBKEY": pubkey}
    return body


def picture(shade: int, side: int = 512) -> bytes:
    """A PNG with a color gradient, made without Pillow."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\0" + b"".join(bytes((x // 2 % 256, y // 2 % 256, shade)) for x in range(side)) for y in range(side))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def cron(at: float) -> str:
    """The minute `at` (seconds, UTC) as a cron schedule for that date only: it comes back after a year, not each day."""
    t = time.gmtime(at)
    return f"{t.tm_min} {t.tm_hour} {t.tm_mday} {t.tm_mon} *"


def clock(at: float) -> str:
    return time.strftime("%H:%M:%SZ", time.gmtime(at))


def plans(actions) -> list:
    """Scaling actions in one form, whatever the order, spaces or leading zeros of the answer."""
    return sorted(([str(int(p)) if p.isdigit() else p for p in str(a.get("schedule")).split()], a.get("replicas"))
                  for a in actions or [])


def running(sample: dict) -> bool:
    return any(r["state"] == "running" for r in sample["rows"])


def scaled_at(samples: list[dict]) -> float | None:
    """When the group was first seen set to 0 or stopped, twice in a row: one odd answer proves nothing."""
    return next((a["at"] for a, b in zip(samples, samples[1:]) if a["off"] and b["off"]), None)


def judge(samples: list[dict], first: float, second: float, begin: float, end: float) -> dict:
    """What the record says about a planned end at `first` that was moved to `second` before it came."""
    times = [begin] + [s["at"] for s in samples] + [end]
    gap = max(b - a for a, b in zip(times, times[1:]))
    last, off = samples[-1], scaled_at(samples)
    out = {"planned": clock(first), "moved_to": clock(second), "longest_gap_s": round(gap), "group_at_end": last["group"],
           "replicas_at_end": last["replicas"], "instances_at_end": [r["state"] for r in last["rows"]]}
    # A change to a running group could make Salad start its container anew: a run would lose its work at every move.
    early = [s for s in samples if s["at"] < min(first - 10, off or first)]
    boots = {(r["id"], r["update_time"]) for s in early for r in s["rows"]}
    restarted = len(boots) != 1 or not all(running(s) for s in early)
    out["machine_after_the_changes"] = ("CHANGED or restarted: see the timeline" if restarted else
                                        "same instance, no sign of a restart")

    def says(verdict: str) -> dict:
        return {"verdict": verdict, **out}
    if gap > 120:
        return says("unclear: SaladCloud could not be read for part of the test")
    if off is None:
        return says(f"NO: still running {round((end - second) / 60)} minutes after the planned end" if running(last) else
                    "unclear: no machine is running, but the group still asks for one")
    out["ended_after_s"] = round(off - second)
    if off < first - 10:
        return says("unclear: it ended before either planned time: something else did that")
    if off < second - 90:
        return says("NO: it ended before the moved time: moving the planned end does not work")
    if off > second + LATEST:
        return says("unclear: it ended, but so late that the old time may have done it")
    before, after = [s for s in samples if s["at"] < off], [s for s in samples if s["at"] >= off]
    if any(s["off"] for s in before):
        return says("unclear: it was shown as ended once before that, and then not")
    if not running(before[-1]):
        return says("unclear: the machine had left before the planned end")
    ids = {r["id"] for r in before[-1]["rows"]} | {r["id"] for r in after[0]["rows"]}
    gone = next((n for n, s in enumerate(after) if not running(s)), None)
    if gone is None:
        return says("NO: the group was set to 0, but the machine went on running")
    out["billed_after_planned_end_s"] = max(0, round(after[gone]["at"] - second))
    if any(running(s) or not s["off"] or any(r["id"] not in ids for r in s["rows"]) for s in after[gone:]):
        return says("NO: it was ended, but a machine came back")
    if end - after[gone]["at"] < QUIET_WATCH - 60:
        return says("unclear: it ended, but was not watched long enough after that")
    if last["rows"]:
        return says(f"unclear: a machine is still shown as {last['rows'][0]['state']}")
    return says("YES: SaladCloud ended it by itself at the moved time, and no machine came back (check the Portal's "
                "usage too)" + (", BUT changing the schedule seems to restart the machine" if restarted else ""))


def check_created(group: dict, body: dict) -> None:
    """The group must be what was asked for before it may bill."""
    container = group.get("container") or {}
    resources = container.get("resources") or {}
    wanted = body["container"]
    seen = {"replicas": (group.get("replicas"), 1), "autostart": (group.get("autostart_policy"), False),
            "restart policy": (group.get("restart_policy"), "never"),
            "GPU": (resources.get("gpu_classes"), wanted["resources"]["gpu_classes"]),
            "priority": (group.get("priority") or container.get("priority"), wanted["priority"])}
    wrong = [f"{k} is {got!r}, not {want!r}" for k, (got, want) in seen.items() if got != want]
    if wrong:
        raise TrialError("The created group is not what was asked for: " + "; ".join(wrong))


def public_key(path: str | None) -> tuple[Path, str]:
    """(private key file, public key text)."""
    places = [Path(path)] if path else [Path.home() / ".ssh" / n for n in ("id_ed25519", "id_rsa")]
    for private in places:
        pub = Path(str(private) + ".pub")
        if private.is_file() and pub.is_file():
            text = pub.read_text(encoding="utf-8").strip()
            if not re.fullmatch(r"ssh-(ed25519|rsa) [A-Za-z0-9+/=]+( [^\r\n]*)?", text):
                raise TrialError(f"{pub.name} is not one Ed25519 or RSA key: SaladCloud takes only those.")
            if len(text) > TEXT_LIMIT - 200:
                raise TrialError(f"{pub.name} is too long for SaladCloud's environment values. Use an Ed25519 key.")
            return private, " ".join(text.split()[:2])  # (without the comment: it often names the user)
    raise TrialError("No ssh key found. Make one: ssh-keygen -t ed25519")


def key_works(private: Path, pubkey: str, run=subprocess.run) -> None:
    """ssh cannot ask for a passphrase here: the key needs none, or ssh-agent must hold it. Asked before any billing."""
    def said(*command: str) -> str:
        try:
            done = run(command, capture_output=True, timeout=20, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else ""
    blob = pubkey.split()[1]
    own = said("ssh-keygen", "-y", "-P", "", "-f", str(private))
    if own and blob not in own:
        raise TrialError(f"{private} and {private.name}.pub are not a pair.")
    if not own and blob not in said("ssh-add", "-L"):
        raise TrialError(f"{private} has a passphrase and is not in ssh-agent (or cannot be read). Run ssh-add first, or "
                         "use --key with a key that has none.")


@contextlib.contextmanager
def awake():
    """Windows must not go to sleep on its own while a group may bill: the time limit and the stop run on this PC."""
    keep = sys.platform == "win32"
    if keep:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # continuous, system required
    try:
        yield
    finally:
        if keep:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


# ---------------------------------------------------------------- the last group, kept for `stop`


def state_file() -> Path:
    return HOME / "trial.json"


def save_state(name: str, stopped: bool, place: str) -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    part = state_file().with_suffix(".part")
    part.write_text(json.dumps({"name": name, "stopped": stopped, "place": place}), encoding="utf-8")
    os.replace(part, state_file())


def load_state() -> dict | None:
    try:
        state = json.loads(state_file().read_text(encoding="utf-8"))
        if NAME.fullmatch(state["name"]):
            return state
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError):
        pass
    raise TrialError(f"{state_file()} cannot be read. Check the Portal for a rulz-trial group, then delete that file.")


# ---------------------------------------------------------------- the trial


class NodeError(TrialError):
    """This machine is no good: another one may be."""


def host_prints(known: str) -> dict[str, list[str]]:
    """Every usual way to write the fingerprint of each key in a known_hosts text: {key type: forms}, SHA256 first."""
    found = {}
    for line in known.splitlines():
        parts = line.split()
        if len(parts) < 3 or line.startswith("#"):
            continue
        try:
            blob = base64.b64decode(parts[2], validate=True)
        except ValueError:
            continue
        sha, md5 = hashlib.sha256(blob), hashlib.md5(blob, usedforsecurity=False)
        found[parts[1]] = ["SHA256:" + base64.b64encode(sha.digest()).decode(), sha.hexdigest(), md5.hexdigest(),
                           parts[2]]
    return found


def plain_print(text: str) -> str:
    """A fingerprint without its label, padding and colons. Only hex ignores upper and lower case."""
    words = [w for w in text.split() if not w.isdigit() and not w.startswith(("ssh-", "ecdsa-", "("))]
    text = re.sub(r"^(SHA256|MD5):", "", words[0] if words else "", flags=re.I).rstrip("=")
    bare = text.replace(":", "")
    return bare.lower() if re.fullmatch(r"[0-9a-fA-F]{32}|[0-9a-fA-F]{64}", bare) else text


class Trial:
    def __init__(self, api: Api, name: str, key: Path, minutes: int, now=time.monotonic, sleep=time.sleep,
                 run=subprocess.run, say=print, wall=time.time):
        self.api, self.name, self.key = api, name, key
        self.now, self.sleep, self.run_process, self.say, self.wall = now, sleep, run, say, wall
        self.ahead = self.safety = 0.0
        self.samples: list[dict] = []
        self.replicas = self.spelling = None  # (the group's, as last read; how the API spells the schedule's fields)
        self.limit, self.deadline = minutes * 60, None  # the deadline is set at the start
        self.check_price = None  # called before every start: raises when it is over what was agreed to
        self.started = True  # go() clears it: a group this program never started cannot bill
        self.report: dict = {"group": name, "results": {}, "timeline": []}
        self.seen = self.last = None
        self.folder = Path(tempfile.mkdtemp(prefix="rulz-salad-"))
        self.way = self.outer  # the nested ssh, once it is known to work
        self.ssh = shutil.which("ssh") or "ssh"
        self.conn: dict = {}
        self.hosts: set[str] = set()  # taken out of the report
        self.ran, self.ran_from = 0.0, None  # seconds with an instance in the state "running": what should be billed

    def note(self, text: str) -> None:
        self.say(text)
        self.report["timeline"].append([time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime()), text])

    def left(self) -> float:
        return float("inf") if self.deadline is None else self.deadline - self.now()

    def look(self) -> tuple[str, list[dict]]:
        group = self.api.group(self.name)
        status = str((group.get("current_state") or {}).get("status"))
        rows = self.api.instances(self.name)
        self.hosts |= {str(r["ssh_ip"]) for r in rows if r.get("ssh_ip")}
        self.replicas = group.get("replicas")
        now = self.now()
        if self.ran_from is not None:
            self.ran += now - self.ran_from
        self.ran_from = now if any(r.get("state") == "running" for r in rows) else None
        shown = (f"{status}, {self.replicas} wanted", [(str(r.get("id"))[:8], str(r.get("machine_id"))[:8], r.get("state")) for r in rows])
        if shown != self.seen:
            self.seen = shown
            self.note(f"  group {shown[0]}; instances {shown[1] or 'none'}")
        return status, rows

    def wait(self, what: str, test, limit: float | None = None, error=TrialError):
        """test() until it gives something, within the time limit (else TrialError) and `limit` (else `error`)."""
        until = self.now() + min(self.left(), limit or self.left())
        while True:
            try:
                found = test()
            except ApiError as e:
                if e.status is not None and e.status < 500 and e.status != 429:
                    raise
                found = None
            if found:
                return found
            if self.now() >= until:
                raise (error if self.left() > 0 else TrialError)(f"Time ran out: {what}.")
            self.sleep(5)

    # -------- ssh

    def known(self, name: str) -> str:
        path = (self.folder / name).as_posix()  # (ssh reads an unquoted space as two files)
        return f'UserKnownHostsFile="{path}"' if " " in path else f"UserKnownHostsFile={path}"

    def outer(self, *command: str) -> list[str]:
        return [self.ssh, "-p", str(self.conn["port"]), "-i", self.key.as_posix(), "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=15", "-o", "LogLevel=ERROR", "-o", "StrictHostKeyChecking=accept-new",
                "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
                "-o", self.known("known_outer"), f"root@{self.conn['host']}", *command]

    def nested(self, *command: str) -> list[str]:
        """A real sshd (-i: one connection on stdin and stdout) with Salad's ssh as the pipe."""
        inner = [a.replace('"', '\\"') for a in self.outer("/usr/sbin/sshd -i")]
        proxy = " ".join(f'"{a}"' for a in inner).replace("%", "%%")
        return [self.ssh, "-i", self.key.as_posix(), "-o", "BatchMode=yes", "-o", "ConnectTimeout=30",
                "-o", "LogLevel=ERROR", "-o", "StrictHostKeyChecking=accept-new",
                "-o", self.known("known_nested"), "-o", f"ProxyCommand={proxy}", "root@rulz-trial", *command]

    def ssh_run(self, command: list[str], data: bytes | None = None, timeout: float = 60):
        """Through files, not pipes: after a timeout on Windows the inner ssh may live on and hold a pipe open, and
        subprocess would wait for it without a limit, past the stop."""
        timeout = max(1, min(timeout, self.left()))
        with tempfile.TemporaryFile() as given, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            given.write(data or b"")
            given.seek(0)
            try:
                code = self.run_process(command, stdin=given, stdout=out, stderr=err, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                return subprocess.CompletedProcess(command, 124, b"", b"no answer in time")
            out.seek(0)
            err.seek(0)
            return subprocess.CompletedProcess(command, code, out.read(), err.read())

    def address(self) -> dict | None:
        """The row of the running instance that has an ssh address."""
        for row in self.look()[1]:
            if row.get("state") == "running" and row.get("ssh_ip") and row.get("ssh_port"):
                return row
        return None

    def aim(self, row: dict) -> None:
        """Send ssh to this row. Another node, or a new disk, has other host keys."""
        for old in ("known_outer", "known_nested"):
            (self.folder / old).unlink(missing_ok=True)
        self.conn = {"host": row["ssh_ip"], "port": int(row["ssh_port"])}
        self.hosts.add(row["ssh_ip"])

    def moved(self, row: dict) -> dict | None:
        """The running row, when it is another instance or address than `row`."""
        new = self.address()
        return new if new and any(new.get(k) != row.get(k) for k in ("id", "ssh_ip", "ssh_port")) else None

    def begin(self, reach=None) -> dict:
        """Start the group and reach it, on another machine when one is no good. Returns the instance's row."""
        for more in (True, True, False):
            # After a slow stop of the last machine, or a slow answer to the schedule. SaladCloud's own stop must still be well
            # ahead when the start is taken: its minute comes back only after a year, and nothing else ends a machine while
            # this PC is off.
            if self.left() < 120 or (self.safety and self.salad_time() > self.safety - 120):
                raise TrialError("The time limit was reached: no machine is started.")
            if self.check_price:
                self.check_price()
            save_state(self.name, False, self.api.place)
            self.began = self.now()
            self.api.do(self.name, "start")
            try:
                return (reach or self.reach)()
            except NodeError as e:
                if not more:
                    raise
                self.note(f"  {e}\n  Trying another machine")
                if not self.stop():
                    raise TrialError("The group did not stop.") from None

    def reach(self) -> dict:
        """Wait for the container and its ssh; returns the instance's row."""
        row = self.wait("no instance with an ssh address", self.address, NODE_WAIT, NodeError)
        self.aim(row)
        denied = 0

        def ready() -> bool:
            nonlocal denied, row
            done = self.ssh_run(self.outer("cat /tmp/rulz-ready"))
            if NO_SSHD.encode() in done.stdout:
                text = done.stdout.decode("utf-8", "replace").replace(NO_SSHD, "").strip()
                raise NodeError("This node could not install the ssh server (not a verdict on SaladCloud): "
                                 + text[-300:])
            denied += b"Permission denied" in done.stderr + done.stdout
            if denied >= 20:
                raise TrialError("SaladCloud's ssh refuses your key. Save it in the Portal under SSH Keys, then try again.")
            if READY.encode() in done.stdout:
                return True
            new = self.moved(row)  # (Salad may have replaced it, or given it another port)
            if new:
                row = new
                self.aim(row)
            return False
        self.wait("ssh or the setup in the container did not answer", ready, 600, NodeError)
        self.result("host_key", self.host_key(row.get("ssh_host_key_fingerprint")))
        return row

    def host_key(self, expected) -> str:
        """Compare the host key with the API's fingerprint. A difference is a result, not the end: the API does not
        document the fingerprint's format or which key it is for, and the trial sends nothing secret."""
        known = self.folder / "known_outer"
        used = host_prints(known.read_text("utf-8", "replace") if known.is_file() else "")
        if not expected:
            return "the API gives no fingerprint"
        try:  # every key the machine offers, not only the one ssh chose
            scan = self.ssh_run(["ssh-keyscan", "-T", "10", "-p", str(self.conn["port"]), self.conn["host"]], timeout=40)
            offered = host_prints(scan.stdout.decode("utf-8", "replace"))
        except OSError:
            offered = {}
        want = plain_print(str(expected))
        for where, prints in (("the one ssh used", used), ("offered, not the one ssh used", offered)):
            for kind, forms in prints.items():
                if want in map(plain_print, forms):
                    return f"matches the API's fingerprint ({kind}, {where})"
        shown = {kind: forms[0] for kind, forms in {**offered, **used}.items()}
        return f"DOES NOT MATCH: the API says {str(expected)[:200]!r}, ssh shows {shown or 'no key'}"

    # -------- tests

    def result(self, name: str, value) -> None:
        self.report["results"][name] = value
        self.note(f"  {name}: {value}")

    def attempt(self, name: str, test) -> None:
        """One test: its failure is a result, not the end (a time limit reached is)."""
        if self.left() <= 0:
            raise TrialError("The time limit was reached.")
        try:
            self.result(name, test())
        except (OSError, ValueError, KeyError, ApiError, NodeError) as e:
            self.result(name, f"FAILED: {type(e).__name__}: {e}")

    def channel(self, way) -> dict:
        """Exit code, stderr, stdin's end and unchanged bytes both ways."""
        plain = self.ssh_run(way("echo out; echo err >&2; exit 7"))
        data = bytes(range(256)) * 16 + os.urandom(OUTER_BYTES)
        up = self.ssh_run(way("sha256sum"), data, 120)
        back = self.ssh_run(way("cat"), data, 180)
        return {"answer": (plain.stdout + plain.stderr)[:80].decode("utf-8", "replace"), "exit_code_kept": plain.returncode == 7, "exit_code": plain.returncode,
                "stderr_separate": plain.stdout.strip() == b"out" and b"err" in plain.stderr,
                "upload_unchanged": hashlib.sha256(data).hexdigest().encode() in up.stdout,
                "round_trip_unchanged": back.stdout == data, "stdin_ends": 124 not in (up.returncode, back.returncode)}

    def speed(self) -> dict:
        data, out = os.urandom(SPEED_BYTES), {}
        start = self.now()
        sent = self.ssh_run(self.nested("cat > /tmp/rulz-speed && sha256sum < /tmp/rulz-speed"), data, 300)
        spent = max(self.now() - start, 0.001)
        good = hashlib.sha256(data).hexdigest().encode() in sent.stdout
        out["to_node_mbit_s"] = round(len(data) * 8 / spent / 1e6, 1) if good else "failed"
        start = self.now()
        got = self.ssh_run(self.nested("cat /tmp/rulz-speed"), None, 300)
        spent = max(self.now() - start, 0.001)
        out["from_node_mbit_s"] = round(len(data) * 8 / spent / 1e6, 1) if got.stdout == data else "failed"
        return out

    def python(self, way, program: str, timeout: float) -> dict:
        done = self.ssh_run(way(PYTHON), program.encode(), timeout)
        found = re.search(rb"RULZ-JSON (\{.*\})", done.stdout)
        if not found:
            raise ValueError((done.stderr or done.stdout).decode("utf-8", "replace")[-300:] or "no answer")
        return json.loads(found.group(1))

    def web_speed(self, way) -> dict:
        return self.python(way, "import json, time, urllib.request\nt = time.time(); n = 0\n"
                           "r = urllib.request.urlopen('https://huggingface.co/openai-community/gpt2/resolve/main/"
                           "model.safetensors', timeout=30)\n"
                           "while time.time() - t < 40:\n    b = r.read(1 << 20)\n    n += len(b)\n"
                           "    if not b: break\n"
                           "print('RULZ-JSON ' + json.dumps({'mb': round(n / 1e6), "
                           "'mbit_s': round(n * 8 / (time.time() - t) / 1e6, 1)}))\n", 90)

    def marker(self) -> bool:
        """Is the marker file of this trial there? The answer is asked for in words: the exit code cannot be trusted."""
        done = self.ssh_run(self.way("if [ -e /root/rulz-marker ]; then echo MARK-YES; else echo MARK-NO; fi"))
        if b"MARK-YES" in done.stdout:
            return True
        if b"MARK-NO" in done.stdout:
            return False
        raise ValueError(f"the disk check gave no answer: {(done.stdout + done.stderr)[:200]!r}")

    def mark(self) -> None:
        self.ssh_run(self.way("echo x > /root/rulz-marker"))
        if not self.marker():
            raise ValueError("the disk check could not write its file")

    def restart(self, before: dict) -> dict:
        self.mark()
        if b"RM-DONE" not in self.ssh_run(self.way("rm -f /tmp/rulz-ready && echo RM-DONE")).stdout:
            raise ValueError("the restart test could not be set up")  # (the old file would pass for a new boot)
        self.api.do(self.name, f"instances/{before['id']}/restart")
        self.sleep(10)
        return self.after_move(before)

    def after_move(self, before: dict) -> dict:
        row = self.last = self.reach()
        return {"disk_kept": self.marker(), "same_instance": row.get("id") == before.get("id"),
                "same_machine": row.get("machine_id") == before.get("machine_id")}

    def start_again(self) -> str:
        """After the container's exit: a clean start, so that the disk tests do not measure the exit."""
        if not self.stop():
            raise TrialError("The group did not stop.")
        self.last = self.begin()
        return "works"

    def stop_start(self, before: dict) -> dict:
        self.mark()
        self.start_again()
        row = self.last
        return {"disk_kept": self.marker(), "same_instance": row.get("id") == before.get("id"),
                "same_machine": row.get("machine_id") == before.get("machine_id")}

    def boot_id(self) -> str:
        """What this boot of the container wrote about itself, "" without an answer. Salad's own ssh can read a file."""
        self.heard = self.ssh_run(self.outer("cat /tmp/rulz-id"), timeout=30)
        found = re.search(rb"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", self.heard.stdout)
        return found.group().decode() if found else ""

    def end_container(self, boot: str) -> bool:
        """Tell the container to exit until its boot no longer answers. An answer to the command proves nothing: only
        a boot that is gone does."""
        for way in (self.way, self.outer, self.way):
            self.ssh_run(way("touch /tmp/rulz-exit"), timeout=30)
            self.note("  container told to exit")
            quiet = 0
            while quiet < 3:  # (one lost connection is no exit)
                self.sleep(10)
                now_id = self.boot_id()
                if now_id == boot:
                    break
                if now_id:
                    return True
                quiet += 1
            else:
                return True
        return False

    def watch_exit(self, before: dict) -> dict:
        """End the container and see whether Salad starts it again (each start would bill)."""
        new = self.moved(before)
        if new:  # replaced during the tests before this one
            before = self.reach()
        boot = self.boot_id() or self.boot_id() or self.boot_id()
        if not boot:
            raise ValueError("the container's boot id could not be read: it was not told to exit")
        if not self.end_container(boot):
            return {"verdict": "unclear: the container never ended, so this tested nothing"}
        with contextlib.suppress(ApiError):
            self.look()  # (the running time up to here belongs to the time before the exit)
        started, ran, statuses, rows, again = self.now(), self.ran, [], [], False
        seen_at, gap = started, 0.0  # the longest time without an answer: a start could hide in it
        until = started + min(EXIT_WATCH, self.left() - 120)
        while self.now() < until and not again:
            self.sleep(10)
            try:
                status, rows = self.look()
            except ApiError:
                continue
            seen_at, gap = self.now(), max(gap, self.now() - seen_at)
            statuses += [status] if status not in statuses[-1:] else []
            # another instance, or this one on its way up again: it will bill once it runs, however long that takes
            again = any(r.get("id") != before.get("id") or r.get("state") in
                        ("allocating", "downloading", "creating") for r in rows)
        if not statuses:
            raise ValueError("SaladCloud could not be read after the exit")
        watched, now_id, said = round(seen_at - started), "", ""
        if again:
            verdict = "SaladCloud starts it again: an exit does not end the billing"
        elif rows:  # the same instance is still listed: did its container begin anew?
            for _ in range(6):
                with contextlib.suppress(ApiError):
                    row = self.address()
                    if row:
                        self.aim(row)
                now_id = self.boot_id()
                if now_id:
                    break
                self.sleep(10)
            said = (self.heard.stdout + self.heard.stderr)[-200:].decode("utf-8", "replace").strip()
            if now_id and now_id != boot:
                verdict = "SaladCloud restarted it in place: an exit does not end the billing"
            elif now_id:
                verdict = "unclear: the container never ended, so this tested nothing"
            else:
                verdict = f"unclear: the container is gone, but the instance is still shown as {rows[0].get('state')}"
        elif statuses[-1] not in ("stopped", "succeeded", "failed"):
            verdict = f"unclear: no instance, but the group is {statuses[-1]}: it may be looking for another machine"
        elif watched < EXIT_WATCH - 60 or gap > 120:
            verdict = f"unclear: no instance, but it was watched for only {watched} s, with a gap of {round(gap)} s"
        else:
            verdict = f"not started again within {watched} s (check the Portal's usage too)"
        return {"verdict": verdict, "group_states": statuses, "instances_at_end": [r.get("state") for r in rows],
                "watched_s": watched, "shown_running_s": round(self.ran - ran), "ssh_said": said}

    # -------- the timed stop

    def set_end(self, at: float) -> None:
        """Have SaladCloud set the group to 0 machines at the minute `at`, and read it back. Setting it twice is safe.
        The end of the time limit stays in the schedule as well: the safety net while this PC is offline.
        The API's spec writes the two fields with hyphens, its examples with underscores."""
        want = [{"schedule": cron(t), "replicas": 0} for t in sorted({at, self.safety})]
        said = "nothing"
        for spelling in [self.spelling] * 4 if self.spelling else ["-", "_"] * 2:
            fields = [f"scheduled{spelling}scaling{spelling}enabled", f"scaling{spelling}actions"]
            try:
                self.api.call("PATCH", f"{self.api.groups}/{self.name}", {fields[0]: True, fields[1]: want})
            except ApiError as e:
                said = str(e)
            for _ in range(2):  # (a read right after a change may still show the old state)
                with contextlib.suppress(ApiError):
                    group = self.api.group(self.name)
                    for shown in ("-", "_"):
                        on = group.get(f"scheduled{shown}scaling{shown}enabled")
                        actions = group.get(f"scaling{shown}actions")
                        if on is True and plans(actions) == plans(want):
                            self.spelling = shown
                            self.note(f"  planned end: 0 machines at {clock(at)} ({cron(at)})")
                            return
                        if actions or on:
                            said = f"it shows enabled {on!r}, actions {actions!r}"
                self.sleep(3)
        raise TrialError(f"SaladCloud did not take the schedule ({said[:300]}).")

    def server_clock(self) -> float:
        """Seconds SaladCloud's clock is ahead of this PC's: the schedule runs on its clock. Asked before any billing."""
        for _ in range(5):
            asked = self.wall()
            self.api.group(self.name)
            if self.wall() - asked < 5:  # (a slow or repeated read says little about the time)
                break
            self.sleep(5)
        else:
            raise TrialError("SaladCloud answers too slowly to read its clock.")
        try:
            return calendar.timegm(email.utils.parsedate(self.api.date)) - (asked + self.wall()) / 2
        except (TypeError, ValueError):
            raise TrialError("SaladCloud's answer has no usable time: the schedule cannot be planned safely.") from None

    def set_limits(self) -> None:
        """The time limit, and SaladCloud's own stop just after it, should this PC go off: both counted from now, and set
        before anything bills."""
        self.ahead = self.server_clock()
        self.deadline = self.now() + self.limit
        self.safety = (self.salad_time() + self.limit + 120) // 60 * 60
        self.set_end(self.safety)

    def salad_time(self) -> float:
        return self.wall() + self.ahead

    def running_row(self) -> dict | None:
        return next((r for r in self.look()[1] if r.get("state") == "running"), None)

    def sample(self) -> None:
        """One look for the record that judge() reads. An answer that did not come leaves a gap in it."""
        if self.left() <= 0:
            raise TrialError("The time limit was reached.")
        with contextlib.suppress(ApiError):
            status, rows = self.look()
            self.samples.append({"at": self.salad_time(), "off": self.replicas == 0 or status in ("stopped", "succeeded"),
                                 "group": status, "replicas": self.replicas, "rows": [
                                     {k: r.get(k) for k in ("id", "state", "update_time")} for r in rows]})

    def watch_schedule(self) -> dict:
        if self.left() < FIRST_END + MOVED_BY + FIRE_WAIT + QUIET_WATCH + 120:
            raise TrialError("Too little of the time limit is left for the test of the timed stop.")
        self.samples, begin = [], self.salad_time()
        self.sample()
        first = (self.salad_time() + FIRST_END) // 60 * 60
        second = first + MOVED_BY
        self.set_end(first)
        while self.salad_time() < first - FIRST_END // 2:
            self.sleep(10)
            self.sample()
        self.set_end(second)
        if self.salad_time() > first - 60:
            raise ValueError("the planned end could not be moved in time: this tested nothing")
        until, left = second + FIRE_WAIT, None
        while self.salad_time() < until:
            self.sleep(10)
            self.sample()
            off = scaled_at(self.samples)
            if left is None and off is not None:  # ended: from the moment the machine is gone, it must stay away
                left = next((s["at"] for s in self.samples if s["at"] >= off and not running(s)), None)
                until = left + QUIET_WATCH if left else until
        if not self.samples:
            raise ValueError("SaladCloud could not be read")
        return judge(self.samples, first, second, begin, self.salad_time())

    def schedule_steps(self, body: dict) -> None:
        self.create(body)
        self.set_limits()
        self.report["salad_clock_ahead_s"] = round(self.ahead)
        self.result("schedule_accepted", f"yes, spelled with {self.spelling!r}")
        self.note("Starting it")
        self.started = True
        self.begin(lambda: self.wait("no running instance", self.running_row, NODE_WAIT, NodeError))
        self.result("start_to_running_s", round(self.now() - self.began))
        self.attempt("timed_stop", self.watch_schedule)

    # -------- the trainer's own image

    def reach_app(self) -> None:
        """Until the app's own way in works from end to end and the machine has looked at itself."""
        import rulz_remote
        import rulz_salad

        reader, said = rulz_salad.Api(self.api.key, *self.api.place.split("/"), opener=self.api.open), None
        self.wait("no running instance", self.running_row, NODE_WAIT, NodeError)
        # At every start again: only a change made on a running group is known to work (run 6). A minute later each time:
        # set_end() reads it back, and must not take the old schedule for a refused new one.
        self.safety += 60
        self.set_end(self.safety)
        self.wait("no instance with an ssh address", self.address, 300, NodeError)

        refused = 0

        def ready() -> dict | None:
            nonlocal said, refused
            try:
                conn = self.within(rulz_salad.find_connection, f"salad:{self.name}", self.key.as_posix(), api=reader)
            except rulz_salad.SaladError as e:
                refused = refused + 1 if isinstance(e, rulz_salad.Refused) else 0
                if refused >= 8:  # (a while: the key may take a moment to reach the machine) no other machine would take it
                    raise TrialError(str(e)) from None
                if str(e) != said:
                    said = str(e)
                    self.note(f"  {said}")
                return None
            return conn if conn["checked"] else None
        conn = self.wait("the trainer's image did not answer", ready, 600, NodeError)
        if conn["problems"]:
            raise NodeError("This machine does not fit: " + "; ".join(conn["problems"]))
        self.app = rulz_remote.Remote(conn["id"], self.key.as_posix(), rulz_remote.REMOTE_DIR, conn=conn, remember=False)
        self.remote = rulz_remote

    def within(self, call, *args, **kwargs):
        """The call, until the time limit: rulz_remote.py waits for tar over ssh without one. A call that hangs is left
        behind in its thread, and the stop of the group ends its connection."""
        ended = []

        def run():
            try:
                ended.append((call(*args, **kwargs), None))
            except BaseException as e:  # noqa: BLE001  (raised below)
                ended.append((None, e))
        thread = threading.Thread(target=run, name="app-call", daemon=True)
        thread.start()
        while thread.is_alive():
            if self.left() <= 0:
                raise TrialError("The time limit was reached.")
            thread.join(0.5)  # (in short waits: Ctrl+C gets through on Windows too)
        value, error = ended[0]
        if error is not None:
            raise error
        return value

    def on_app(self, work):
        """One test of the app: a refusal or a lost connection there is a result, like any other failure."""
        def test():
            try:
                return work()
            except (SystemExit, self.remote.Unreachable, tarfile.TarError) as e:
                raise ValueError(str(e) or type(e).__name__) from None
        return test

    def app_answers(self) -> dict:
        def up() -> dict | None:
            try:
                status = self.within(self.app.agent_json, "status")
            except SystemExit:
                return None
            return status if status["webui_running"] else None
        status = self.wait("the WebUI did not start", up, 180, NodeError)
        self.within(self.app.agent_json, "snapshot")
        return {"version": status["trainer"].get("version"), "gpus": status["gpus"],
                **({"no_gpu": status["no_gpu"]} if status.get("no_gpu") else {}), "disk_free_gb": status["disk_free_gb"]}

    def app_upload(self) -> str:
        made = self.folder / APP_JOB
        made.mkdir()
        for n in range(4):
            (made / f"{n}.png").write_bytes(picture(n * 60))
            (made / f"{n}.txt").write_text("a plain colored square", encoding="utf-8")
        self.within(self.remote.send, self.app, [(made, APP_JOB)], "datasets", hidden=False, staged=True,
                    marks={APP_JOB: "trial"})
        marks = self.within(self.app.agent_json, "status")["dataset_marks"]
        if marks.get(APP_JOB) != "trial":
            raise ValueError(f"the dataset did not arrive: {marks}")
        return "works"

    def app_trains(self) -> dict:
        begun = self.now()
        done = self.within(self.app.agent, "start", "--job", APP_JOB, config=json.dumps(APP_RUN).encode(), retry=False,
                           timeout=300)
        if done.returncode != 0:
            raise ValueError("the start was refused: " + (done.stderr or done.stdout).decode("utf-8", "replace")[-600:])
        said, lost = None, 0
        while True:
            if self.left() <= 0:
                raise TrialError("The time limit was reached.")
            self.sleep(15)
            with contextlib.suppress(ApiError):
                self.look()  # (the running time, and a machine that was replaced)
            try:
                answer = self.within(self.app.agent, "poll", APP_JOB)
                why = "" if answer.returncode == 0 else answer.stderr.decode("utf-8", "replace").strip()[-300:] or "?"
            except self.remote.Moved:  # (the run is gone)
                raise
            except self.remote.Unreachable as e:
                why = str(e)
            if why:  # a lost connection is no end; a machine that was replaced does not know the run
                lost += 1
                if lost >= 8:
                    raise ValueError(f"the run could not be read any more: {why}")
                continue
            job, lost = json.loads(answer.stdout), 0
            if job["state"] == "queued" and job.get("paused"):  # (what a run that cannot start leaves behind)
                raise ValueError("the run did not start: the machine's queue is paused")
            line = f"{job['state']} {job.get('stage') or ''} step {job.get('step')}/{job.get('total')}"
            if line != said:
                said = line
                self.note(f"  {line}")
            if job["state"] in ("done", "error", "ended"):
                break
        log = self.within(self.app.agent, "log", APP_JOB, "--console").stdout.decode("utf-8", "replace").strip()
        out = {"state": job["state"], "step": job.get("step"), "loss": job.get("avg_loss"),
               "seconds": round(self.now() - begun), "log_ends": log.splitlines()[-1:]}
        if job["state"] != "done" or job.get("step") != APP_STEPS:
            raise ValueError(f"the training did not finish: {out}; {job.get('error')}; {log[-1500:]}")
        return out

    def app_download(self) -> dict:
        listing = self.within(self.app.agent_json, "files", APP_JOB, "--what", "all")
        wrong = self.remote.listing_problem(listing.get("files"), under=APP_JOB)
        if wrong:
            raise ValueError(wrong)
        names, size = [f["path"] for f in listing["files"]], sum(f["size"] for f in listing["files"])
        # into a folder that stays: with the stop, the machine's own copy is gone
        base, here, begun = shlex.quote(listing["base"]), HOME / self.name, self.now()
        self.note(f"  The run's files are kept in the folder {self.name}, beside the report")
        missing = self.within(self.remote.fetch, self.app, listing["base"], names, here)
        spent = max(self.now() - begun, 0.001)
        sums = self.within(self.app.run, f"cd {base} && sha256sum -- {shlex.join(names)}", timeout=300).stdout
        sums = sums.decode("utf-8", "replace")
        there = {line[66:]: line[:64] for line in sums.splitlines()}
        same = {n: hashlib.sha256((here / n).read_bytes()).hexdigest() for n in names if n not in missing} == there
        out = {"files": len(names), "mb": round(size / 1e6, 1), "mbit_s": round(size * 8 / spent / 1e6, 1),
               "all_the_same": same, "lora": any(n.endswith(".safetensors") for n in names)}
        if not same or not out["lora"]:
            raise ValueError(f"the download is not whole: {out}")
        return out

    def app_steps(self, body: dict) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "vast"))
        self.create(body)
        self.set_limits()
        self.note("Starting it")
        self.started = True
        self.begin(self.reach_app)
        self.result("start_to_ready_s", round(self.now() - self.began))
        self.attempt("app", self.on_app(self.app_answers))
        self.attempt("upload", self.on_app(self.app_upload))
        self.attempt("training", self.on_app(self.app_trains))
        self.attempt("download", self.on_app(self.app_download))

    # -------- start to end

    def go(self, body: dict, stop_test: bool = True, steps=None) -> dict:
        save_state(self.name, False, self.api.place)
        self.started, self.created = False, True
        try:
            steps(body) if steps else self.steps(body, stop_test)
            self.report["ended"] = "complete"
        except KeyboardInterrupt:
            self.report["ended"] = "stopped with Ctrl+C"
        except TrialError as e:
            self.report["ended"] = str(e)
            self.say(f"[ended] {e}")
        except Exception as e:  # noqa: BLE001  (a bug here must not cost the report)
            self.report["ended"] = f"unexpected {type(e).__name__}: {e}"
            self.say(f"[ended] {self.report['ended']}")
        finally:
            if self.created:
                self.report["stopped"] = self.stop_surely()
                self.report["running_s"] = round(self.ran)
            else:
                self.report["stopped"] = True
                save_state(self.name, True, self.api.place)
                self.note("SaladCloud refused to create the group: nothing runs and nothing bills.")
            shutil.rmtree(self.folder, ignore_errors=True)
        text = json.dumps(self.report)
        for host in self.hosts:
            text = text.replace(host, "<address>")
        # one in an error's text too; not WSL's kernel, 5.15.167.4-microsoft
        return json.loads(re.sub(r"(?<![\d.])\d{1,3}(\.\d{1,3}){3}(?![\d.-])", "<address>", text))

    def nested_works(self) -> bool:
        got = self.report["results"]["nested_ssh"]
        return isinstance(got, dict) and got["exit_code_kept"]

    def create(self, body: dict) -> None:
        self.note(f"Creating {self.name} (stopped, does not bill)")
        try:
            self.api.call("POST", self.api.groups, body)
        except ApiError as e:
            if e.status is not None and e.status < 500 and e.status != 408:
                self.created = False  # a clear refusal
                raise
            self.note("  no clear answer: looking for it by name")
        check_created(self.api.group(self.name), body)

        def prepared():
            status = self.look()[0]
            if status == "failed":
                raise TrialError("SaladCloud could not prepare the image.")
            return status == "stopped"
        self.wait("the image was not prepared", prepared, 2400)  # not billed

    def steps(self, body: dict, stop_test: bool) -> None:
        self.create(body)
        self.note("Starting it")
        self.deadline = self.now() + self.limit
        self.started = True
        row = self.last = self.begin()
        self.result("start_to_ready_s", round(self.now() - self.began))
        self.attempt("salad_ssh", lambda: self.channel(self.outer))
        self.attempt("nested_ssh", lambda: self.channel(self.nested))
        works = self.nested_works()
        if not works:  # one lost connection must not cost all the tests after it
            self.attempt("nested_ssh", lambda: self.channel(self.nested))
            works = self.nested_works()
        # From here on a real shell: Salad's own ssh seems to hand the words of a command to one program, without a shell
        # (the second trial: "a && b" and "if" did nothing).
        way = self.way = self.nested if works else self.outer
        if works:
            self.attempt("speed_with_this_pc", self.speed)
        self.attempt("speed_from_hugging_face", lambda: self.web_speed(way))
        self.attempt("gpu", lambda: self.python(way, GPU_PROBE, 240))
        self.attempt("container_exit", lambda: self.watch_exit(row))  # first: it is the question that decides
        if stop_test:
            self.attempt("start_after_exit", self.start_again)
            if self.report["results"]["start_after_exit"] == "works":
                self.attempt("restart", lambda: self.restart(self.last))
                self.attempt("stop_and_start", lambda: self.stop_start(self.last))

    def stop(self) -> bool:
        """Ask for the stop and wait until no instance is left. The time limit does not cut this short."""
        until, asked, accepted, quiet, said = self.now() + STOP_WAIT, False, False, 0, set()

        def tell(e: ApiError) -> None:
            if str(e) not in said:  # (the same answer every ten seconds helps nobody)
                said.add(str(e))
                self.say(f"  stop: {e}")
        while self.now() < until:
            try:
                if not asked:
                    self.api.do(self.name, "stop")
                    asked = accepted = True
            except ApiError as e:
                if e.status == 404:
                    return True  # (never created)
                tell(e)
            try:
                status, rows = self.look()
                if not self.started and not rows:
                    return True
                # A start is answered before it shows. One quiet look right after it proves nothing, least of all when
                # SaladCloud has not accepted a stop.
                off = self.replicas == 0 or status in ("stopped", "succeeded", "failed")
                quiet = quiet + 1 if off and not rows else 0
                if quiet >= (2 if accepted else 6):
                    return True
                asked = asked and status not in ("running", "deploying")  # (asked again while it still goes)
            except ApiError as e:
                if e.status == 404:
                    return True
                tell(e)
            self.sleep(10)
        return False

    def stop_surely(self) -> bool:
        self.note("Stopping the group")
        done, broken = False, 0
        for _ in range(STOP_ROUNDS):
            try:
                done = self.stop()
                if done:
                    break
                self.say(f"\n*** {self.name} MAY STILL BE RUNNING AND BILLING. Still trying to stop it: leave this window "
                         "open, or stop it in https://portal.salad.com ***\n")
            except KeyboardInterrupt:
                broken += 1
                self.say("Still stopping it: please wait.")
            except Exception as e:  # noqa: BLE001  (never leave without the warning below)
                broken += 1
                self.say(f"  stop: {type(e).__name__}, trying again")
            if broken >= 3:
                break
        if done:
            save_state(self.name, True, self.api.place)
            self.note("  stopped: SaladCloud shows no instance")
        else:
            self.say(f"\n*** {self.name} MAY STILL BE RUNNING AND BILLING. Stop it now in https://portal.salad.com, "
                     "or run: python scripts/salad_trial.py stop ***\n")
        return done


# ---------------------------------------------------------------- commands


def make_api() -> Api:
    names = ("SALAD_API_KEY", "SALAD_ORGANIZATION", "SALAD_PROJECT")
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise TrialError("Set these environment variables first: " + ", ".join(missing))
    for n in names[1:]:
        if not URL_NAME.fullmatch(os.environ[n]):
            raise TrialError(f"{n} is {os.environ[n]!r}, but SaladCloud's names have only lowercase letters, numbers and "
                             "hyphens. Take it from the Portal's address (/organizations/<org>/projects/<project>), not "
                             "the name shown on the page.")
    return Api(*(os.environ[n] for n in names))


def cmd_check(api: Api, args) -> int:
    api.check_project()
    print(f"Project: {api.place}")
    quota = api.call("GET", api.org + "/quotas").get("container_groups_quotas") or {}
    print(f"Replicas: {quota.get('container_replicas_used')} of {quota.get('container_replicas_quota')} used")
    for gpu in sorted(api.gpu_classes(), key=lambda g: str(g.get("name"))):
        prices = "  ".join(f"{p.get('priority')} ${p.get('price')}" for p in gpu.get("prices") or [])
        ram = f"RAM up to {round(gpu['max_ram'] / 1024)} GB" if gpu.get("max_ram") else ""
        print(f"{str(gpu.get('name')):36} {str(gpu.get('gpu_class_type') or ''):10} {prices}  {ram}")
    private, pubkey = public_key(args.key)
    key_works(private, pubkey)
    print(f"ssh key: {private}.pub (it must be the one saved in the Portal under SSH Keys)")
    return 0


def cmd_run(api: Api, args, ask=input) -> int:
    last = load_state()
    if last and not last.get("stopped"):
        raise TrialError(f"The last trial ({last['name']}) is not known to be stopped. Run `stop` first.")
    timed, app = args.cmd == "schedule", args.cmd == "app"
    key, pubkey = (Path("-"), "") if timed else public_key(args.key)
    if not timed:
        key_works(key, pubkey)
    api.check_project()
    gpu = pick_gpu(api.gpu_classes(), args.gpu)
    price = price_of(gpu, args.priority)
    # after the time limit: the stop itself may take STOP_WAIT, and it can be tried again
    most = price * (args.max_minutes + STOP_WAIT // 60) / 60
    print(f"GPU:       {gpu['name']} ({gpu.get('gpu_class_type') or 'type not given'}), {args.priority} priority\n"
          f"Image:     {args.image}\n"
          f"Price:     ${price} per hour while running, CPU and RAM included (image download is not billed)\n"
          f"Time:      at most {args.max_minutes} minutes from the start, then it is stopped\n"
          f"Estimate:  at most ${most:.2f} (limit you set: ${args.max_dollars})\n"
          f"Not covered: SaladCloud not answering the stop, or this PC going off or offline during the trial. Turn off auto-recharge." +
          (" If that happens and the schedule does not work, it bills until you stop it in the Portal." if timed or app else "") +
          (" SaladCloud's own stop is set before the start, but it is known to work only once it was set on the running machine:"
           " keep this PC on at least until the second \"planned end\" line." if app else ""))
    if most > args.max_dollars:
        raise TrialError("That is over --max-dollars. Nothing was created.")
    if not args.spend:
        print("Nothing was created. Add --spend to run it.")
        return 0
    if ask("Type yes to start billing: ").strip().lower() != "yes":
        print("Nothing was created.")
        return 0
    name = f"rulz-trial-{uuid.uuid4().hex[:8]}"
    print("Keep this window open until it says the group is stopped: closing it skips the stop.")
    with awake():
        trial = Trial(api, name, key, args.max_minutes)

        def check_price() -> None:
            now = price_of(pick_gpu(api.gpu_classes(), str(gpu["id"])), args.priority)
            if now > price:
                raise TrialError(f"The price is ${now} per hour now, not ${price}: no machine is started.")
        trial.check_price = check_price
        report = (trial.go(schedule_body(name, gpu, args), steps=trial.schedule_steps) if timed else
                  trial.go(app_body(name, gpu, args, pubkey), steps=trial.app_steps) if app else
                  trial.go(group_body(name, gpu, args, pubkey), not args.no_stop_test))
    report.update(gpu=gpu["name"], gpu_class_type=gpu.get("gpu_class_type"), priority=args.priority,
                  price=str(price), platform=sys.platform)
    out = HOME / f"{name}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nEnded: {report['ended']}\nReport: {out}\n" + bill(report, price))
    return 0 if report["ended"] == "complete" and report["stopped"] else 1


def bill(report: dict, price: Decimal) -> str:
    """What the Portal should show for this group, with and without billing after the container's exit."""
    ran, exit_ = report.get("running_s", 0), report["results"].get("container_exit")
    lines = [f"Shown as running for {ran} s: about ${price * ran / 3600:.3f}. Compare that with the Portal's usage."]
    if isinstance(exit_, dict) and exit_["verdict"].startswith("not started again"):
        more = ran + max(0, exit_["watched_s"] - exit_["shown_running_s"])
        lines.append(f"If it went on billing after the exit, the Portal shows about ${price * more / 3600:.3f} instead.")
    return "\n".join(lines)


def same_place(api: Api, last: dict) -> None:
    """In another project the group is "not found", which would read as stopped."""
    if last.get("place") not in (None, api.place):
        raise TrialError(f"The last trial ran in {last['place']}, not in {api.place}. Set SALAD_ORGANIZATION and "
                         "SALAD_PROJECT to that first.")


def cmd_stop(api: Api, args) -> int:
    last = load_state()
    if not last:
        print("No trial on record.")
        return 0
    same_place(api, last)
    trial = Trial(api, last["name"], Path("-"), 1)
    try:
        with awake():
            return 0 if trial.stop_surely() else 1
    finally:
        shutil.rmtree(trial.folder, ignore_errors=True)


def cmd_delete(api: Api, args) -> int:
    last = load_state()
    if not last:
        print("No trial on record.")
        return 0
    if not last.get("stopped"):
        raise TrialError("Run `stop` first.")
    same_place(api, last)
    try:
        api.call("DELETE", f"{api.groups}/{last['name']}")
    except ApiError as e:
        if e.status != 404:
            raise
    state_file().unlink(missing_ok=True)
    print(f"Deleted {last['name']}.")
    return 0


def bounded(low: int, high: int):
    def read(text: str) -> int:
        value = int(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"must be {low} to {high}")
        return value
    return read


def dollars(text: str) -> Decimal:
    try:
        value = Decimal(text)
    except InvalidOperation:
        value = Decimal(0)
    if not value.is_finite() or value <= 0:
        raise argparse.ArgumentTypeError("must be an amount above 0")
    return value


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="A short paid trial on SaladCloud (docs/saladcloud-plan.md, phase 0)")
    ap.add_argument("--key", help="private ssh key file (default: ~/.ssh/id_ed25519, then id_rsa)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    run, timed, app = sub.add_parser("run"), sub.add_parser("schedule"), sub.add_parser("app")
    for cmd, image in ((run, IMAGE), (timed, SMALL_IMAGE), (app, f"{APP_IMAGE}:{app_version()}")):
        cmd.add_argument("--gpu", required=True, help="a GPU's name or id, as `check` lists it")
        cmd.add_argument("--priority", choices=PRIORITIES, default="high")
        cmd.add_argument("--max-minutes", type=bounded({timed: 75, app: 60}.get(cmd, 15), 120), default=90)
        cmd.add_argument("--max-dollars", type=dollars, default=Decimal("1.00"))
        cmd.add_argument("--image", default=image)
        cmd.add_argument("--spend", action="store_true", help="really run it (asks once more)")
    for cmd in (run, app):
        cmd.add_argument("--ram", type=bounded(4, 60), default=24, help="GB")
        cmd.add_argument("--cpu", type=bounded(1, 16), default=4)
        cmd.add_argument("--disk", type=bounded(20, 250), default=50, help="GB")
    run.add_argument("--no-stop-test", action="store_true",
                     help="skip the stop, second start and restart (saves a second download)")
    sub.add_parser("stop")
    sub.add_parser("delete")
    return ap


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        return {"check": cmd_check, "run": cmd_run, "schedule": cmd_run, "app": cmd_run, "stop": cmd_stop, "delete": cmd_delete}[args.cmd](make_api(), args)
    except TrialError as e:
        print(f"[stopped] {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
