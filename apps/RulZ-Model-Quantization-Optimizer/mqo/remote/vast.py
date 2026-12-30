"""Rent an instance for a single job and release it on every exit path.

Safety layers against a runaway rental: a detached local reaper (mqo.remote.reaper) that
outlives this process, a guest-side watchdog started by bootstrap.sh, and this function's
own destroy-first cleanup.

Environment for a program that starts this one:

* ``MQO_SSH_KEY``: the private key file ssh and scp use, and no other key (default: ssh's own choice).
* ``MQO_REAPER_MUST_OUTLIVE=1``: destroy the rental and fail when Windows does not let the reaper leave the job object
  this process runs in. Without it such a reaper is started all the same, with a warning: it may end together with
  the program that started this one.
"""
import base64
import contextlib
import gzip
import json
import math
import os
import re
import shlex
import shutil
import signal  # noqa: F401 - tests reach it here
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import requests

from mqo import sources, upload  # noqa: F401 - sources: tests and other programs reach it here
from mqo.config import secret_sources
from mqo.remote import progress, reaper, transfer
from mqo.remote.transfer import (  # noqa: F401 - shared with mqo.remote.own; still reached here under these names
    COMPARE_CLIP_OVERHEAD_S, COMPARE_SETUP_H, COMPARE_STEP_S, COMPARE_TAG, COMPARE_TRIAL_OVERHEAD_S, PACKS_TOTAL_LIMIT,
    SENS_EVAL_S, SENS_TARGETS_GUESS, _check_bucket, _check_recipe_model, _check_remote_sources, _held_note, _hours,
    _known_size, _last_line, _local_model, _machine_id, _model_dir, _move_tree, _no_interrupts, _plan_recipe, _positive,
    _rental_tokens, _say_uploads, _segment, _send_tokens, _sensitivity_hours, _signal_guard, _ssh_opts, plan_inputs,
    split_keys)

BASE = reaper.BASE
CREATE_BREAKAWAY_FROM_JOB = 0x01000000
IMAGE = "pytorch/pytorch:2.9.1-cuda13.0-cudnn9-devel"
REMOTE = "/root/mqo-work"
ONSTART_LIMIT = 4000  # vast.ai limits onstart to 4048 characters
GRACE_S = 300
LABEL = re.compile(r"mqo-[A-Za-z0-9._-]{1,80}")
SSH_START_S = 600  # sshd of a new rental gets this long to answer (or 30 tries, whichever ends first)
SSH_FAILS = 6  # polls in a row without an answer over ssh before vast.ai is asked about the machine
DOWN_CHECKS = 3  # answers in a row that say the machine is down before the run gives up on it (one can be a blip)
SSH_DEAD_S = 1800  # the machine runs, or its host is offline and may come back, but ssh does not answer for this long: give up
FIND_TRIES = 20  # after an interrupted rental request: about a minute of looking for the instance
COMPARE_TAG_TRIES = 3
COMPARE_COPY_S = 120  # a stalled clip copy must not hide a failed or finished job for long
COMPARE_SALVAGE_S = 300  # all clip copies of a failed job together


class VastError(RuntimeError):
    def __init__(self, message, status=None, reason=""):
        super().__init__(message)
        self.status = status
        self.reason = reason  # vast.ai's own words, when it gave any


class RentalRefused(RuntimeError):
    """vast.ai rented nothing. The text never changes: Model Merger's launcher (engine/win/mqo_run.py) looks for exactly
    this one. Why it refused is in ``reason``, which mqo.cli prints behind it."""

    def __init__(self, reason=""):
        super().__init__("Vast refused the rental request")
        self.reason = reason


class _CapReached(Exception):
    pass


def _said(data, key):
    """Why vast.ai refused something, from its answer, as one short line without the key; '' when it does not say."""
    if not isinstance(data, dict):
        return ""
    text = next((data[k] for k in ("msg", "message", "error") if isinstance(data.get(k), str) and data[k].strip()), "")
    return " ".join((text.replace(key, "***") if key else text).split())[:200]


def _api(method, path, key, **kwargs):
    status, reason = None, ""
    timeout = kwargs.pop("timeout", 30)
    try:
        response = requests.request(method, BASE + path, headers={"Authorization": "Bearer " + key}, timeout=timeout, **kwargs)
        status = response.status_code
        if status >= 400:
            with contextlib.suppress(Exception):
                reason = _said(response.json(), key)
        response.raise_for_status()
        return response.json()
    except Exception:
        raise VastError("Vast API request failed: " + method + " " + path, status, reason) from None


FAVORITE_PRICE_MARGIN = 0.15


def _machine_ids(job, key):
    """The machine ids in a job.json list ("ignore_machines", "favorite_machines"; docs/vast-ignore-contract.md).

    Missing key = none. Compared as integers; 0, negative, non-integer and boolean entries never match."""
    ids = set()
    for item in job.get(key) or []:
        if isinstance(item, bool):
            continue
        try:
            number = int(item) if isinstance(item, (int, str)) else None
        except ValueError:
            number = None
        if number is not None and number > 0:
            ids.add(number)
    return ids


def _ignored_machines(job):
    return _machine_ids(job, "ignore_machines")


def _pick_offer(eligible, favorites):
    """The cheapest offer, or the cheapest favorite whose price is at most base * (1 + FAVORITE_PRICE_MARGIN).

    base is the price of the offer picked without favorites; when it is 0 a favorite wins only at an equal or lower price."""
    best = min(eligible, key=lambda o: float(o["dph_total"]))
    base = float(best["dph_total"])
    close = [o for o in eligible if _machine_id(o) in favorites and float(o["dph_total"]) <= base * (1 + FAVORITE_PRICE_MARGIN) + 1e-9]
    return min(close, key=lambda o: float(o["dph_total"])) if close else best


def _offer(job, key):
    v = job.get("vast", {})
    names = v.get("gpu_names") or ["RTX 5090"]
    disk = float(v.get("disk_gb", 150))
    reliability = float(v.get("reliability", 0.95))
    min_ram = float(v.get("min_ram_gb", 48))
    min_down = float(v.get("min_inet_down_mbps", 1000))  # tens of GB of model files come down first
    max_inet = float(v.get("max_inet_per_gb", 0.01))  # traffic is billed apart from dph_total and the spend cap
    excluded = [str(c).strip().upper() for c in v.get("exclude_countries", ["CN"])]  # Hugging Face is blocked there
    # Filter values checked against the live API: GPU names have spaces, sizes are in MB, and a "32 GB"
    # card reports 32607 MB, so a GB here counts as 1000 MB. allocated_storage adds the disk to dph_total.
    query = {"type": "ondemand", "limit": 1000, "order": [["dph_total", "asc"]],
             "gpu_name": {"in": [n.replace("_", " ") for n in names]}, "num_gpus": {"eq": 1},
             "gpu_ram": {"gte": float(v.get("min_vram_gb", 32)) * 1000},
             "cpu_ram": {"gte": min_ram * 1000},
             "inet_down_cost": {"lte": max_inet}, "inet_up_cost": {"lte": max_inet},
             "inet_down": {"gte": min_down},
             "disk_space": {"gte": disk}, "allocated_storage": disk,
             "compute_cap": {"gte": 1200}, "cuda_max_good": {"gte": 13.0},
             "reliability": {"gte": reliability},
             "verified": {"eq": v.get("verified", True)}, "rentable": {"eq": v.get("rentable", True)},
             "rented": {"eq": False}}
    if excluded:
        query["geolocation"] = {"notin": excluded}
    if v.get("max_dph") is not None:
        query["dph_total"] = {"lte": float(v["max_dph"])}
    offers = _api("POST", "bundles/", key, json=query).get("offers", [])
    wanted = {n.replace("_", " ").lower() for n in names}

    def matches(o):
        try:
            rel = o["reliability2"] if "reliability2" in o else o["reliability"]
            price = float(o["dph_total"])
            return (str(o["gpu_name"]).replace("_", " ").lower() in wanted
                    and float(o["gpu_ram"]) >= query["gpu_ram"]["gte"]
                    and float(o["cpu_ram"]) >= query["cpu_ram"]["gte"]
                    and float(o["inet_down_cost"]) <= max_inet and float(o["inet_up_cost"]) <= max_inet
                    and float(o["inet_down"]) >= min_down
                    and int(o["num_gpus"]) == 1
                    and str(o.get("geolocation") or "").split(",")[-1].strip().upper() not in excluded
                    and float(o["disk_space"]) >= disk
                    and float(o["compute_cap"]) >= 1200
                    and float(o["cuda_max_good"]) >= 13.0
                    and float(rel) >= reliability
                    and (o.get("verified") is True or o.get("verification") == "verified") == query["verified"]["eq"]
                    and o["rentable"] == query["rentable"]["eq"]
                    and not o.get("rented", False) and not o.get("is_bid", False)
                    and math.isfinite(price) and price > 0
                    and price <= float(v.get("max_dph", math.inf)))
        except (KeyError, TypeError, ValueError):
            return False
    eligible = [o for o in offers if matches(o)]
    if not eligible:
        raise RuntimeError("No matching Vast offer")
    ignored = _ignored_machines(job)
    if ignored:
        kept = [o for o in eligible if _machine_id(o) not in ignored]
        if not kept:
            raise RuntimeError(f"Every matching Vast offer ({len(eligible)}) is on a machine on your ignored list. Un-ignore a machine or change the rental options.")
        eligible = kept
    return _pick_offer(eligible, _machine_ids(job, "favorite_machines") - ignored)


# The instance writes UTF-8 (progress bars included). Windows would decode it as cp1252, fail on some characters and
# return no text at all, so a finished job would never be seen as complete.
_TEXT = {"capture_output": True, "text": True, "encoding": "utf-8", "errors": "replace"}


def _ssh(host, port, command, *, check=True, timeout=60, known_hosts=None):
    return subprocess.run([transfer.ssh_program("ssh")] + _ssh_opts(known_hosts) + ["-p", str(port), "root@" + host, command],
                          check=check, timeout=timeout, **_TEXT)


def _scp(host, port, source, target, *, recursive=False, check=True, timeout=3600, known_hosts=None):
    args = [transfer.ssh_program("scp")] + _ssh_opts(known_hosts) + ["-P", str(port)]
    if recursive:
        args.append("-r")
    return subprocess.run(args + ["--", str(source), str(target)], check=check, timeout=timeout, **_TEXT)


def _label(job, run_id):
    """The instance's label. ``vast.label`` in the job sets it exactly: a program that must find its rental again, also
    after a crash, picks a label nobody else uses before it starts the run (one label per run, never used twice)."""
    fixed = (job.get("vast") or {}).get("label")
    if fixed is not None:
        if not isinstance(fixed, str) or not LABEL.fullmatch(fixed):
            raise ValueError("vast.label must be mqo- and 1 to 80 letters, digits, dots, dashes or underscores")
        return fixed
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(job.get("name") or "job")).strip("-")[:40] or "job"
    return f"mqo-{name}-{run_id}"


def _plan_inputs(job_path, job):
    """See mqo.remote.transfer.plan_inputs; with the folders of a rental."""
    return plan_inputs(job_path, job, REMOTE, "/root/ComfyUI", packs_limit=PACKS_TOTAL_LIMIT)


def _keys():
    return split_keys(secret_sources())


def _onstart():
    bootstrap = Path(__file__).with_name("bootstrap.sh").read_bytes()
    packed = base64.b64encode(gzip.compress(bootstrap, 9)).decode("ascii")
    command = ("echo " + packed + " | base64 -d | gunzip > /root/mqo-bootstrap.sh; "
               "nohup setsid bash /root/mqo-bootstrap.sh > /root/mqo-bootstrap.out 2>&1 < /dev/null &")
    if len(command) > ONSTART_LIMIT:
        raise ValueError("bootstrap.sh is too large for the vast.ai onstart limit")
    return command


def _find_by_label(label, key):
    """Return ids of instances carrying this label (empty when none or the lookup fails)."""
    try:
        data = _api("GET", "instances/", key)
    except VastError:
        return None
    items = data.get("instances", []) if isinstance(data, dict) else []
    if isinstance(items, dict):
        items = [items]
    return [i["id"] for i in items if isinstance(i, dict) and i.get("label") == label and "id" in i]


def _create_instance(offer, payload, label, key):
    """PUT the rental. An unclear outcome is resolved by looking the label up and destroying."""
    try:
        data = _api("PUT", f"asks/{offer['id']}/", key, json=payload)
    except VastError as exc:
        if exc.status is not None and 400 <= exc.status < 500:
            raise RentalRefused(exc.reason) from None
    except Exception:  # an answer that could not be read: the rental may exist
        pass
    else:
        if isinstance(data, dict) and data.get("success") is False:
            raise RentalRefused(_said(data, key))
        contract = data.get("new_contract") if isinstance(data, dict) else None
        if isinstance(contract, str) and contract.isdecimal():
            contract = int(contract)
        if isinstance(contract, int) and not isinstance(contract, bool) and contract > 0:
            return contract
    print(f"Vast create response unclear; looking for instance labelled {label}")
    for attempt in range(4):
        found = _find_by_label(label, key)
        if found:
            left = [contract for contract in found if not reaper.destroy_with_retry(contract, key)]
            for contract in left:
                print(f"Could not destroy instance {contract}; run: {reaper.manual_command(contract)}", flush=True)
            gone = [contract for contract in found if contract not in left]
            parts = [f"destroyed instance(s) {gone} labelled {label}"] if gone else []
            if left:
                parts.append(f"could not destroy instance(s) {left} labelled {label}, so they may still cost money: "
                             f"destroy them in the vast.ai console")
            raise RuntimeError("Vast create response was unclear; " + "; ".join(parts))
        time.sleep(3)
    raise RuntimeError(f"Vast create response was unclear and no instance labelled {label} was found; "
                       f"check the vast.ai console and destroy it if present")


def _destroy_interrupted_create(label, key):
    """After an interrupted rental request: find the instance by its label and destroy it. Later interrupts are held
    back until this is done, as in _destroy."""
    print(f"Interrupted while renting; looking for instance labelled {label} to destroy it", flush=True)
    for _ in range(FIND_TRIES):
        try:
            found = _find_by_label(label, key)
            if found:
                for contract in found:
                    if not reaper.destroy_with_retry(contract, key):
                        print(f"Could not destroy instance {contract}; run: {reaper.manual_command(contract)}", flush=True)
                    else:
                        print(f"Destroyed instance {contract} ({label})", flush=True)
                return
            time.sleep(3)
        except BaseException:  # noqa: BLE001 - a second Ctrl+C must not stop the cleanup; the caller re-raises the first
            continue
    print(f"No instance labelled {label} was found; check the vast.ai console", flush=True)


class _MachineWatch:
    """Notices a rental that died during the job, so it is not paid for until the time or spend cap.

    Only failures of ssh itself count, never those of the command it ran. vast.ai is asked after a few in a row, and only
    its answers count: when it does not answer either, this PC may be offline and the job on the rental is fine."""

    def __init__(self, instance, key):
        self.instance, self.key = instance, key
        self._reset()

    def _reset(self):
        self.failures = self.down = 0
        self.dead_s, self.last = 0.0, None

    def answered(self):
        self._reset()

    def failed(self):
        """One more poll without an answer. Raises RuntimeError when the machine is gone."""
        self.failures += 1
        if self.failures < SSH_FAILS:
            return
        try:
            data = _api("GET", f"instances/{self.instance}/", self.key)
        except VastError as exc:
            if exc.status != 404:
                self.down, self.dead_s, self.last = 0, 0.0, None
                return
            data = {"instances": None}
        info = data.get("instances", data.get("instance", data)) if isinstance(data, dict) else {}
        if isinstance(info, list):
            info = info[0] if info else None
        # Gone only on a clear answer, as in reaper._gone: an odd body says nothing about the machine. "offline" is not
        # down either: the host lost its connection, and the job may still run there.
        if isinstance(data, dict) and "instances" in data and not info:
            status = "gone"
        else:
            status = info.get("actual_status") if isinstance(info, dict) else None
        self.down = self.down + 1 if status in ("exited", "gone", "destroying", "destroyed") else 0
        if self.down >= DOWN_CHECKS:
            raise RuntimeError(f"The rented machine stopped during the job (vast.ai says: {status}); its results were not copied")
        # Each step counts for at most one slow poll: a PC that slept in between must not end a good run.
        now = time.monotonic()
        if self.last is not None:
            self.dead_s += min(now - self.last, 75)
        self.last = now
        if self.dead_s >= SSH_DEAD_S:
            raise RuntimeError(f"The rented machine did not answer over SSH for {SSH_DEAD_S // 60} minutes; its results were not copied")


def _start_reaper(instance, key, marker, deadline, log_path):
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, VAST_API_KEY=key)
    env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    command = [sys.executable, "-m", "mqo.remote.reaper", "--instance", str(instance), "--pid", str(os.getpid()),
               "--marker", str(marker), "--deadline", repr(float(deadline))]
    kwargs = dict(stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT, env=env, cwd=str(root), close_fds=True,
                  start_new_session=True)
    with open(log_path, "ab") as log:
        if os.name != "nt":
            return subprocess.Popen(command, stdout=log, **kwargs)
        # A hidden console of its own (CREATE_NO_WINDOW, not DETACHED_PROCESS: a venv's python.exe is a launcher, and the
        # interpreter it starts would then open a visible window), and outside the job object of whoever started this
        # run: a job that ends its programs when it closes would take the reaper along.
        hidden = 0x08000000 | 0x00000200  # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
        try:
            return subprocess.Popen(command, stdout=log, creationflags=hidden | CREATE_BREAKAWAY_FROM_JOB, **kwargs)
        except PermissionError:  # the job does not allow it
            if os.environ.get("MQO_REAPER_MUST_OUTLIVE") == "1":
                raise RuntimeError("Windows does not let the backup that destroys the rental outlive this program") from None
            print("Warning: the backup that destroys the rental may end together with the program that started this run", flush=True)
            return subprocess.Popen(command, stdout=log, creationflags=hidden, **kwargs)


def _destroy(instance, key, marker):
    """Destroy with retries; shields the DELETE from Ctrl+C. Raises if it could not be confirmed."""
    pending, ok = None, False
    try:
        with _no_interrupts():
            progress.step_soon("deleting the machine")
    except BaseException as exc:  # an interrupt must not come between here and the destroy
        pending = exc
    for _ in range(5):
        try:
            with _no_interrupts():
                ok = reaper.destroy_with_retry(instance, key)
            break
        except BaseException as exc:  # includes KeyboardInterrupt and SystemExit
            pending = pending or exc
    if ok:
        with contextlib.suppress(OSError):
            Path(marker).write_text("destroyed", encoding="utf-8")
        progress.step_soon("the machine is deleted")
    if pending is not None:
        raise pending
    if not ok:
        raise RuntimeError(f"Destroy failed for instance {instance}; run: {reaper.manual_command(instance)}")
    return ok


def run_vast(job_path, job, out_dir, *, dry_run=False):
    job_path, out_dir = Path(job_path).resolve(), Path(out_dir).resolve()
    v = job.get("vast", {})
    secrets, held = _keys()  # read once: the checks and the rental use the same tokens
    key = secrets["VAST_API_KEY"]
    if not key:
        raise ValueError("VAST_API_KEY is required")
    max_cost, max_hours = float(v.get("max_total_usd", 0)), float(v.get("max_hours", 4))
    if not math.isfinite(max_cost) or not math.isfinite(max_hours) or max_cost <= 0 or max_hours <= 0:
        raise ValueError("Positive finite max_total_usd and max_hours are required")
    remote_job, workflow, uploads = _plan_inputs(job_path, job)
    run_id = uuid.uuid4().hex[:8]
    label = _label(job, run_id)  # a bad vast.label fails here, before anything is rented
    sent = _rental_tokens(secrets, held) if _send_tokens(job) else {"HF_TOKEN": "", "CIVITAI_TOKEN": ""}
    if (job.get("build") or {}).get("upload") and _held_note("HF_TOKEN", sent, secrets):
        raise ValueError("build.upload needs HF_TOKEN on the rental" + _held_note("HF_TOKEN", sent, secrets))
    sizes = _check_remote_sources(job, secrets, held)
    if not dry_run:
        _check_recipe_model(remote_job, uploads)  # reads the whole model file, so before an offer is picked
    offer = _offer(job, key)
    rate, estimate = float(offer["dph_total"]), _hours(job, _known_size(job, workflow, remote_job, uploads, sizes))
    machine_id = _machine_id(offer)
    machine_note = f", machine {machine_id}" if machine_id is not None else ""
    print(f"Offer {offer['id']}: {offer['gpu_name']}, ${rate:.3f}/hour; estimate {estimate:.2f} hours, ${rate * estimate:.2f} (limit ${max_cost:.2f}){machine_note}")
    _say_uploads(uploads, estimate, min(max_hours, max_cost / rate))
    if dry_run:
        return out_dir
    if rate * estimate > max_cost:
        raise ValueError("Estimated cost exceeds max_total_usd")
    _check_bucket(remote_job)
    if v.get("label") is not None:
        # The cleanup finds and destroys by label, so a label that is in use already could cost another run its machine.
        taken = _find_by_label(label, key)
        if taken is None:
            raise RuntimeError("vast.ai did not say whether the label is free, so nothing was rented; try again")
        if taken:
            raise ValueError(f"vast.label {label} is in use by instance(s) {taken}; every run needs its own label")
    limit_s = min(max_hours, max_cost / rate) * 3600
    tokens = _send_tokens(job)  # false: the instance gets empty tokens (public models only)
    payload = {"image": v.get("image") or IMAGE, "disk": float(v.get("disk_gb", 150)), "runtype": "ssh", "label": label,
               "onstart": _onstart(),
               "env": {"HF_XET_HIGH_PERFORMANCE": "1", "HF_TOKEN": sent["HF_TOKEN"] if tokens else "",
                       "CIVITAI_TOKEN": sent["CIVITAI_TOKEN"] if tokens else "",
                       "MQO_MAX_HOURS": str(max_hours), "MQO_MAX_USD": str(max_cost), "MQO_RATE_DPH": repr(rate)}}
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / f".mqo-{run_id}.state"
    known_hosts = out_dir / f".mqo-{run_id}.known_hosts"
    instance = None
    host = port = None
    ready = capped = success = retrieved = False
    started = time.monotonic()

    def elapsed_h():
        return (time.monotonic() - started) / 3600

    def remaining():
        """Seconds left before the time or spend cap."""
        used = elapsed_h()
        return min(max_hours - used, (max_cost - used * rate) / rate) * 3600

    def copy_file(source, target, *, recursive=False, check=True, per=3600):
        """``per``: time limit of this copy in seconds; None for big files, which only the caps limit (a slow upload
        takes hours, and ssh's keep-alive ends a dead connection)."""
        left = remaining()
        if left <= 0:
            raise _CapReached()
        try:
            return _scp(host, port, source, target, recursive=recursive, check=check, timeout=left if per is None else min(per, left), known_hosts=known_hosts)
        except subprocess.TimeoutExpired:
            if remaining() <= 0:
                raise _CapReached() from None
            raise RuntimeError("File copy timed out") from None
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Copying {Path(str(source)).name} failed: {_last_line(exc) or f'scp ended with code {exc.returncode}'}") from None

    def remote(command, *, check=True):
        left = remaining()
        if left <= 0:
            raise _CapReached()
        try:
            return _ssh(host, port, command, check=check, timeout=min(60, left), known_hosts=known_hosts)
        except subprocess.TimeoutExpired:
            if remaining() <= 0:
                raise _CapReached() from None
            raise RuntimeError("Remote command timed out") from None
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"A command on the rental failed: {_last_line(exc) or f'ssh ended with code {exc.returncode}'}") from None

    def wait_for_ssh():
        """Until ssh answers. A slow or refused answer is normal while the rental's sshd starts, so it is tried again."""
        began, why = time.monotonic(), ""
        for _ in range(30):
            try:
                probe = remote("true", check=False)
                if getattr(probe, "returncode", 0) == 0:
                    return
                why = _last_line(probe) or why
            except RuntimeError as exc:  # timed out
                why = str(exc)
            if time.monotonic() - began >= SSH_START_S:
                break
            time.sleep(min(10, max(remaining(), 0)))
        raise RuntimeError("SSH to the instance never became available" + (f": {why}" if why else ""))

    def upload_progress(n, name, plain, size):
        """While file ``n`` is copied: its size on the machine so far (asked over an ssh of its own, which only reads)."""
        ask = [transfer.ssh_program("ssh")] + _ssh_opts(known_hosts) + ["-p", str(port), "root@" + host, "stat -c %s -- " + plain]

        def look(watch):
            done = watch.number(ask)
            return None if done is None else progress.upload_line(n, len(uploads), name, done, size)
        return progress.Watch(look)

    def copy_progress(name):
        """While a folder of results is copied: what is here so far, and its whole size once the machine said it."""
        ask = [transfer.ssh_program("ssh")] + _ssh_opts(known_hosts) + ["-p", str(port), "root@" + host, f"du -sb -- {REMOTE}/{name}"]
        whole = []

        def look(watch):
            if not whole:
                whole.extend(n for n in [watch.number(ask)] if n)
            return progress.copy_line(name, progress.folder_bytes(stage / name), whole[0] if whole else None)
        return progress.Watch(look)

    stage = out_dir / f".mqo-{run_id}.part"

    def fetch(name, target, *, required=None, attempts=3):
        """Copy the remote folder ``name`` into ``target`` through a staging folder. True when it all arrived."""
        nonlocal trouble
        for _ in range(attempts):
            stage.mkdir(parents=True, exist_ok=True)
            with copy_progress(name):
                result = copy_file(f"root@{host}:{REMOTE}/{name}", stage, recursive=True, check=False, per=None)
            got = stage / name
            if result.returncode == 0 and got.is_dir() and (required is None or (got / required).is_file()):
                _move_tree(got, target)
                return True
            trouble = _last_line(result) or trouble
        return False

    trouble = ""  # why results could not be copied
    report_early = False

    def grab(name, target):
        """One short best-effort copy of a remote file; True when it arrived. Only _CapReached escapes."""
        try:
            return copy_file(f"root@{host}:{REMOTE}/{name}", target, check=False, per=60).returncode == 0
        except _CapReached:
            raise
        except Exception:
            return False

    def early_report():
        try:
            if remote(f"test -f {REMOTE}/results/report.json", check=False).returncode != 0:
                return False
        except RuntimeError:
            return False
        return grab("results/report.json", out_dir / "report.json")

    compare_job = job.get("compare") is not None
    main_result = "compare.json" if compare_job else "report.json"
    tag_tries = {}
    tag_done = set()
    tag_stage = out_dir / f".mqo-{run_id}.tag"

    def fetch_tag(tag, per):
        """Copy one finished model folder through a staging folder; only a complete copy reaches out_dir/compare."""
        tag_tries[tag] = tag_tries.get(tag, 0) + 1
        try:
            shutil.rmtree(tag_stage, ignore_errors=True)
            tag_stage.mkdir(parents=True, exist_ok=True)
            result = copy_file(f"root@{host}:{REMOTE}/results/compare/{tag}", tag_stage, recursive=True, check=False, per=per)
            got = tag_stage / tag
            if result.returncode == 0 and (got / "result.json").is_file():
                target = out_dir / "compare" / tag
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(got, target, dirs_exist_ok=True)
                tag_done.add(tag)
        except _CapReached:
            raise
        except Exception:
            pass  # one failing copy never fails the job; it is retried on a later poll (3 tries)
        finally:
            shutil.rmtree(tag_stage, ignore_errors=True)

    def sync_compare(total=None):
        """Refresh compare.json and copy each newly finished model folder, starting none after ``total`` seconds
        and each with a time limit. Only _CapReached escapes."""
        end = None if total is None else time.monotonic() + total
        try:
            listing = remote(f"ls {REMOTE}/results/compare/*/result.json 2>/dev/null", check=False)
            lines = str(listing.stdout or "").splitlines()
        except _CapReached:
            raise
        except Exception:
            return
        grab("results/compare.json", out_dir / "compare.json")  # best effort; only _CapReached escapes
        pattern = re.compile(re.escape(REMOTE) + r"/results/compare/(" + COMPARE_TAG.pattern + r")/result\.json")
        for line in lines:
            match = pattern.fullmatch(line.strip())
            if match and match.group(1) not in tag_done and tag_tries.get(match.group(1), 0) < COMPARE_TAG_TRIES:
                left = COMPARE_COPY_S if end is None else min(COMPARE_COPY_S, end - time.monotonic())
                if left <= 0:
                    return
                fetch_tag(match.group(1), left)

    def salvage():
        """A failed run: copy what explains it (bounded, best effort); the destroy still comes after."""
        wanted = [("results/uploads.json", "uploads.json")]
        if compare_job:
            wanted.insert(0, ("results/compare.json", "compare.json"))
        elif not report_early:
            wanted.insert(0, ("results/report.json", "report.json"))
        for name, target in wanted:
            with contextlib.suppress(Exception):
                grab(name, out_dir / target)
        if compare_job:
            with contextlib.suppress(Exception):
                sync_compare(total=COMPARE_SALVAGE_S)
        with contextlib.suppress(Exception):
            grab("progress.log", out_dir / "remote_progress.log")

    def retrieve():
        # The main result matters and it is small, so it comes first on its own.
        with contextlib.suppress(RuntimeError):
            copy_file(f"root@{host}:{REMOTE}/results/{main_result}", out_dir / main_result, check=False)
        if v.get("fetch_calibration", True) is False:  # the captures are large; best effort: on failure they are copied
            with contextlib.suppress(RuntimeError, OSError, subprocess.SubprocessError):
                remote(f"rm -rf {REMOTE}/results/calibration", check=False)
        ok = fetch("results", out_dir, required=main_result)
        if remote(f'test -n "$(ls -A {REMOTE}/models 2>/dev/null)"', check=False).returncode == 0:
            ok = fetch("models", _model_dir(job_path, job) or out_dir / "models") and ok
        return ok

    backup, backed_up = None, False
    latest = time.monotonic() + limit_s + GRACE_S

    def keep_backup():
        """Start the reaper, and start it again when it ended although the rental still runs (it was closed, say)."""
        nonlocal backup, backed_up
        if backed_up and (backup is None or backup.poll() is None):
            return
        if backed_up:
            print("The backup that destroys the rental had ended; starting it again", flush=True)
        # The reaper takes a clock time: worked out again for each start, so a changed clock does not move the moment.
        deadline = time.time() + max(0.0, latest - time.monotonic())
        backup = _start_reaper(instance, key, marker, deadline, out_dir / f".mqo-{run_id}.reaper.log")
        backed_up = True

    with _signal_guard():
        try:
            try:
                instance = _create_instance(offer, payload, label, key)
            except (KeyboardInterrupt, SystemExit):
                # Stopped while the request was out, or before its answer was kept: the rental may exist with no id known.
                for _ in range(5):
                    with contextlib.suppress(KeyboardInterrupt, SystemExit):  # one more stop before they are ignored
                        with _no_interrupts():
                            _destroy_interrupted_create(label, key)
                        break
                raise
            print(f"Vast instance {instance} created ({label})", flush=True)
            marker.write_text("active", encoding="utf-8")
            keep_backup()
            progress.step("waiting for the machine")
            failures = 0
            rate_known = False
            said = None
            while True:
                if remaining() <= 0:
                    capped = True
                    print("Remote run reached its time or spend limit")
                    break
                try:
                    data = _api("GET", f"instances/{instance}/", key)
                except VastError:
                    failures += 1
                    if failures >= 5:
                        raise
                    time.sleep(min(10, max(remaining(), 0)))
                    continue
                failures = 0
                keep_backup()
                info = data.get("instances", data.get("instance", data)) if isinstance(data, dict) else {}
                if isinstance(info, list):
                    info = info[0] if info else {}
                if not isinstance(info, dict):
                    info = {}
                if not rate_known and _positive(info.get("dph_total")):
                    rate, rate_known = _positive(info["dph_total"]), True
                    print(f"Instance rate ${rate:.3f}/hour (used for the spend cap)")
                if info.get("actual_status") in ("exited", "offline", "unknown"):
                    raise RuntimeError("Vast instance failed to start")
                words = progress.plain(info.get("status_msg") or info.get("actual_status"))
                if words and words != said and info.get("actual_status") != "running":
                    said = words
                    progress.step(f"waiting for the machine: {words}")
                host, port = info.get("ssh_host"), info.get("ssh_port")
                if info.get("actual_status") == "running" and host and port:
                    ready = True
                    break
                time.sleep(min(10, max(remaining(), 0)))
            if ready and not capped:
                try:
                    progress.step("connecting")
                    wait_for_ssh()
                    with tempfile.TemporaryDirectory() as tmp:
                        remote("mkdir -p " + REMOTE + "/inputs " + REMOTE + "/packs")
                        copy_file(Path(__file__).resolve().parents[1], f"root@{host}:{REMOTE}/", recursive=True)
                        copy_file(workflow, f"root@{host}:{REMOTE}/workflow.json")
                        for n, (local, remote_path) in enumerate(uploads):
                            # scp may hand the remote path to the rental's shell, so a file name with spaces, quotes
                            # or $ would break the copy (or run something). Copy to a plain name, then rename it
                            # with a quoted mv.
                            plain = f"{REMOTE}/inputs/.upload-{n}"
                            remote("mkdir -p " + shlex.quote(remote_path.rsplit("/", 1)[0]))
                            size = progress.file_bytes(local)
                            progress.step(progress.upload_line(n + 1, len(uploads), local.name, 0, size))
                            with upload_progress(n + 1, local.name, plain, size):
                                copy_file(local, f"root@{host}:{plain}", per=None)
                            progress.step(progress.upload_line(n + 1, len(uploads), local.name, size, size))
                            remote(f"mv -f -- {shlex.quote(plain)} {shlex.quote(remote_path)}")
                        from mqo import packs
                        total = 0
                        for entry, remote_pack in zip(job.get("custom_node_packs", []), remote_job.get("custom_node_packs", [])):
                            path = Path(entry["source"]).resolve()
                            single = path.is_file() and path.suffix == '.py'
                            if (not (path.is_dir() or single) or single != remote_pack["single_file"]
                                    or (path.stem if single else path.name) != remote_pack["name"]):
                                raise ValueError("pack source changed since planning")
                            method, files, problem = packs.pack_files(path)
                            if problem:
                                raise ValueError(problem)
                            base = path.parent if single else path
                            total += sum((base / f).stat().st_size for f in files)
                            if total > PACKS_TOTAL_LIMIT:
                                raise ValueError("custom node packs exceed the 800 MB total limit")
                            archive = Path(tmp) / (remote_pack["name"] + ".tar.gz")
                            packs.make_archive(path, method, files, archive)
                            copy_file(archive, f"root@{host}:{remote_pack['archive']}")
                        job_file = Path(tmp) / "job.json"
                        job_file.write_text(json.dumps(remote_job), encoding="utf-8")
                        copy_file(job_file, f"root@{host}:{REMOTE}/job.json")
                        remote("touch " + REMOTE + "/ready")
                    progress.step("installing")
                    log = progress.Follower()
                    watch = _MachineWatch(instance, key)
                    while True:
                        if remaining() <= 0:
                            raise _CapReached()
                        keep_backup()
                        try:
                            result = remote(f"cat {REMOTE}/status 2>/dev/null; tail -n {progress.TAIL_LINES} {REMOTE}/progress.log 2>/dev/null", check=False)
                        except RuntimeError:
                            result = None
                        # 255 is ssh's own failure; any other code comes from the command (no progress.log yet, say).
                        if result is None or result.returncode == 255:
                            watch.failed()
                        else:
                            watch.answered()
                        if result is not None:
                            status = result.stdout.splitlines()[0] if result.stdout else ""
                            if status in progress.STATUS:
                                log.show(status, result.stdout.split("\n", 1)[1] if "\n" in result.stdout else "")
                            elif result.returncode != 255:
                                log.show("", result.stdout)
                            if status == "running" and compare_job:
                                sync_compare()  # finished models are copied now: a cap or failure must not lose them
                            elif status == "running" and not report_early:
                                report_early = early_report()  # the measured report must survive a failed build or upload
                            if status == "failed":
                                salvage()
                                raise RuntimeError("Remote job failed")
                            if status == "complete":
                                success = True
                                break
                        time.sleep(min(10, max(remaining(), 0)))
                except _CapReached:
                    capped = True
                    print("Remote run reached its time or spend limit")
        finally:
            if instance is not None:
                try:
                    if success and not capped:
                        # Success: copy results (bounded by the remaining budget), then destroy.
                        try:
                            progress.step("copying results")
                            retrieved = retrieve()
                        except Exception as exc:
                            trouble = ("the time or spend limit was reached" if isinstance(exc, _CapReached)
                                       else str(exc) or type(exc).__name__)
                        if retrieved:
                            with contextlib.suppress(OSError):
                                shutil.rmtree(stage)
                            shutil.rmtree(tag_stage, ignore_errors=True)
                        else:
                            print("Could not retrieve all remote results")  # Model Merger looks for exactly this line
                            if trouble:
                                print(f"Copying them failed: {trouble}")
                finally:
                    # Cap, error or signal: no copies, the DELETE comes first.
                    try:
                        _destroy(instance, key, marker)
                    finally:
                        used = elapsed_h()
                        with contextlib.suppress(Exception):
                            (out_dir / "remote_run.json").write_text(json.dumps({
                                "schema": "mqo/1", "kind": "remote_run", "gpu": offer["gpu_name"], "instance_id": instance, "machine_id": machine_id,
                                "label": label, "hours": used, "cost_usd": used * rate,
                                "outcome": ("complete" if retrieved else "results_missing") if success else ("capped" if capped else "failed")}, indent=2) + "\n", encoding="utf-8")
                        with contextlib.suppress(OSError):
                            known_hosts.unlink()
    if success and not retrieved:
        raise RuntimeError(f"The remote job finished but not all results were copied (see {out_dir} and {stage})"
                           + (f": {trouble}" if trouble else ""))
    return out_dir
