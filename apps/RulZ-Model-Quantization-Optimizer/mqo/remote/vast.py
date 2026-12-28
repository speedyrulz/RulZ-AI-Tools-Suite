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
import copy
import gzip
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import requests

from mqo import sources, upload
from mqo.config import secret_sources
from mqo.remote import reaper

BASE = reaper.BASE
CREATE_BREAKAWAY_FROM_JOB = 0x01000000
IMAGE = "pytorch/pytorch:2.9.1-cuda13.0-cudnn9-devel"
REMOTE = "/root/mqo-work"
ONSTART_LIMIT = 4000  # vast.ai limits onstart to 4048 characters
PACKS_TOTAL_LIMIT = 800 * 1024 * 1024
GRACE_S = 300
LABEL = re.compile(r"mqo-[A-Za-z0-9._-]{1,80}")
SSH_START_S = 600  # sshd of a new rental gets this long to answer (or 30 tries, whichever ends first)
SSH_FAILS = 6  # polls in a row without an answer over ssh before vast.ai is asked about the machine
DOWN_CHECKS = 3  # answers in a row that say the machine is down before the run gives up on it (one can be a blip)
SSH_DEAD_S = 1800  # the machine runs, or its host is offline and may come back, but ssh does not answer for this long: give up
FIND_TRIES = 20  # after an interrupted rental request: about a minute of looking for the instance
# Planning estimate for compare jobs (the step time is MiniMax H3 bf16 on an RTX PRO 6000, 832x480, 124 frames).
COMPARE_SETUP_H = 0.6
COMPARE_STEP_S = 3.0
COMPARE_CLIP_OVERHEAD_S = 45.0
COMPARE_TRIAL_OVERHEAD_S = 90.0
COMPARE_TAG = re.compile(r"[A-Za-z0-9_-]{1,64}")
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


def _machine_id(offer):
    """The offer's vast.ai machine_id as a positive int, or None."""
    value = offer.get("machine_id")
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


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


def _hours(job):
    """Rough planning estimate: one setup hour plus 2 minutes per calibration step/sample.

    A compare job: setup, every clip, and (when trial_steps is set) one short trial per model."""
    if job.get("compare") is not None:
        from mqo import compare
        plan = compare.validate_compare(job)
        hours = COMPARE_SETUP_H + compare.clip_count(plan) * (plan["steps"] * COMPARE_STEP_S + COMPARE_CLIP_OVERHEAD_S) / 3600
        if plan.get("trial_steps"):
            hours += len(plan["models"]) * (plan["trial_steps"] * COMPARE_STEP_S + COMPARE_TRIAL_OVERHEAD_S) / 3600
        return hours
    c = job.get("calibration", {})
    samples = max(1, len(c.get("prompts", [])), len(c.get("seeds", [])))  # as in calibrate.run_calibration
    return 1 + samples * max(1, int(c.get("steps", 8))) / 30 + _sensitivity_hours(job)


# Planning estimate for the model-output test (measure.sensitivity): the model is not read before renting, so
# the target count is a guess per granularity (MiniMax H3 has about 100 groups, FLUX.2 klein about 80).
SENS_TARGETS_GUESS = {"group": 120, "linear": 400, "block": 60}
SENS_EVAL_S = 3.0  # one conditional model evaluation plus quantizing the target, on a large GPU


def _sensitivity_hours(job) -> float:
    raw = (job.get("measure") or {}).get("sensitivity")
    if raw is None or raw is False:
        return 0.0  # the common case needs no torch import ({} is on: validate_config applies the defaults)
    from mqo import sensitivity

    cfg = sensitivity.validate_config(job)
    if cfg is None:
        return 0.0
    evals = SENS_TARGETS_GUESS[cfg["granularity"]] * len(cfg["formats"]) * cfg["steps"] * cfg["runs"]
    return evals * SENS_EVAL_S / 3600


def _ssh_opts(known_hosts):
    key = os.environ.get("MQO_SSH_KEY")
    return ((["-i", key, "-o", "IdentitiesOnly=yes"] if key else [])
            + ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15",
               "-o", "StrictHostKeyChecking=accept-new", "-o", "UserKnownHostsFile=\"%s\"" % (known_hosts or os.devnull)])  # quoted: ssh splits the value on spaces


# The instance writes UTF-8 (progress bars included). Windows would decode it as cp1252, fail on some characters and
# return no text at all, so a finished job would never be seen as complete.
_TEXT = {"capture_output": True, "text": True, "encoding": "utf-8", "errors": "replace"}


def _ssh(host, port, command, *, check=True, timeout=60, known_hosts=None):
    return subprocess.run(["ssh"] + _ssh_opts(known_hosts) + ["-p", str(port), "root@" + host, command],
                          check=check, timeout=timeout, **_TEXT)


def _scp(host, port, source, target, *, recursive=False, check=True, timeout=3600, known_hosts=None):
    args = ["scp"] + _ssh_opts(known_hosts) + ["-P", str(port)]
    if recursive:
        args.append("-r")
    return subprocess.run(args + ["--", str(source), str(target)], check=check, timeout=timeout, **_TEXT)


def _last_line(result):
    """The last thing ssh or scp said on stderr: the reason, after any banner of the machine. '' when it said nothing."""
    lines = [line.strip() for line in str(getattr(result, "stderr", None) or "").splitlines()]
    return next((line[:300] for line in reversed(lines) if line and not line.startswith("Warning: Permanently added")), "")


def _move_tree(source, target):
    """Move the files of a folder into ``target``; a file that is there already is replaced. On one drive this takes no
    extra space or time, which matters for a model while the rental is still paid for. When a file cannot simply be
    moved (another drive) it is copied under a temporary name first, so a full disk never leaves half a model under
    its final name."""
    target.mkdir(parents=True, exist_ok=True)
    for item in sorted(source.iterdir()):
        to = target / item.name
        if item.is_dir():
            _move_tree(item, to)
            continue
        try:
            os.replace(item, to)
        except OSError:
            part = to.with_name(to.name + ".part")
            try:
                shutil.copy2(item, part)
                os.replace(part, to)
            except BaseException:
                with contextlib.suppress(OSError):
                    part.unlink(missing_ok=True)
                raise
            with contextlib.suppress(OSError):  # it arrived; the staging folder is removed as a whole later
                item.unlink()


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


def _segment(value, what):
    if (not isinstance(value, str) or not value or value in (".", "..")
            or any(c in value for c in "/\\\0") or any(ord(c) < 32 for c in value)):
        raise ValueError(f"Invalid {what}: must be a single path segment")
    return value


def _local_model(comfy_root, folder, name):
    _segment(folder, "comfy_folder")
    _segment(name, "file name")
    base = (Path(comfy_root).expanduser() / "models").resolve()
    path = (base / folder / name).resolve()
    try:
        path.relative_to(base)
    except ValueError:
        raise ValueError("Local model path escapes the ComfyUI models folder") from None
    if not path.is_file():
        raise FileNotFoundError("Local model file not found: " + name)
    return path


def _send_tokens(job):
    """``vast.send_tokens`` (default true): whether HF_TOKEN and CIVITAI_TOKEN go to the instance."""
    send = (job.get("vast") or {}).get("send_tokens", True)
    if not isinstance(send, bool):
        raise ValueError("vast.send_tokens must be true or false")
    if not send and (job.get("build") or {}).get("upload"):
        raise ValueError("vast.send_tokens false cannot be used with build.upload: the upload needs HF_TOKEN")
    return send


def _model_dir(job_path, job):
    """``output.model_dir`` as a full path (relative to the job file, like every path in it), or None when not set."""
    model_dir = (job.get("output") or {}).get("model_dir")
    return job_path.parent / Path(model_dir).expanduser() if model_dir else None


def _plan_recipe(job_path, job, model_file):
    """The recipe file of a job that builds a mix. It is read here, because the rental uses it only after the whole
    measurement: a missing or unusable one must fail before anything is rented. ``model_file``: the model, when it is
    on this PC."""
    from mqo import build, pipeline  # only for such a job: they import torch

    path = pipeline.recipe_path_for(job, job_path.parent)
    recipe = build.load_recipe(path)
    if not (recipe.get("model") or {}).get("sha256"):
        raise ValueError("the recipe has no model.sha256, so the rental could not check it against the model")
    model_dir = _model_dir(job_path, job)
    if model_file is not None and model_dir is not None:  # the mix is copied to this folder at the end
        build.refuse_source(model_file, pipeline.mixed_output_path(job, recipe, model_dir, job_path.parent))
    return path


def _check_recipe_model(remote_job, uploads):
    """Before renting: a model that is uploaded must be the one the recipe was made for. One that the rental downloads
    itself is checked there, before the calibration."""
    files = {remote_path: local for local, remote_path in uploads}
    recipe, model = files.get(remote_job.get("recipe")), files.get((remote_job.get("model") or {}).get("source"))
    if recipe is None or model is None:
        return
    from mqo import build
    from mqo.inspect_model import file_sha256

    print(f"Checking that the recipe was made for {model.name}", flush=True)
    build.check_model(build.load_recipe(recipe), file_sha256(model), model.name)


def _plan_inputs(job_path, job):
    """Validate local inputs and build the remote job. Returns (remote_job, workflow, uploads)."""
    _send_tokens(job)
    remote_job = copy.deepcopy(job)
    remote_job["target"] = "local"
    remote_job["local"] = {"comfy_root": "/root/ComfyUI", "cuda_device": 0, "load_custom_nodes": True}
    remote_job["output"] = {"dir": REMOTE + "/results", "model_dir": REMOTE + "/models"}
    if job.get("compare") is not None:
        from mqo import compare
        for entry in compare.validate_compare(job)["models"]:  # a bad block fails before anything is rented
            if not str(entry["source"]).startswith(("hf:", "hf-bucket:")):
                raise ValueError("compare models on vast must use hf: or hf-bucket: sources")
        remote_job["output"]["work_dir"] = REMOTE + "/compare-work"  # outside results: the large frames are not copied
    if remote_job.get("build") is not None:
        plan = upload.validate_build(remote_job)  # a bad build block fails before anything is rented
        if not plan["upload"]:
            raise ValueError("a vast job with build needs build.upload: built models are not copied back")
        # Not under models/: retrieve() copies a non-empty models folder to this PC.
        remote_job["output"]["build_dir"] = REMOTE + "/build"
    workflow = (job_path.parent / job["workflow"]).resolve()
    if not workflow.is_file():
        raise FileNotFoundError("Workflow file not found")
    remote_job["workflow"] = REMOTE + "/workflow.json"
    uploads = []
    from mqo import packs
    pack_specs = job.get("custom_node_packs", [])
    if not isinstance(pack_specs, list):
        raise ValueError("custom_node_packs must be a list")
    remote_packs, seen, total = [], set(), 0
    for entry in pack_specs:
        if not isinstance(entry, dict):
            raise ValueError("custom_node_packs entries must be objects")
        name = _segment(entry.get("name"), "pack name")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError("pack name contains unsafe characters")
        if name.lower() in seen:
            raise ValueError("duplicate custom node pack name: " + name)
        seen.add(name.lower())
        source = entry.get("source")
        if not isinstance(source, str) or not Path(source).is_absolute():
            raise ValueError("pack source must be an absolute path")
        path = Path(source).resolve()
        if not (path.is_dir() or (path.is_file() and path.suffix == '.py')):
            raise ValueError("pack source must be an existing folder or .py file")
        if (path.stem if path.is_file() else path.name) != name:
            raise ValueError("pack name and source name must match")
        method, files, problem = packs.pack_files(path)
        if problem:
            raise ValueError(problem)
        base = path.parent if method == 'file' else path
        total += sum((base / f).stat().st_size for f in files)
        remote_packs.append({"name": name, "archive": f"{REMOTE}/packs/{name}.tar.gz", "single_file": method == 'file'})
    if total > PACKS_TOTAL_LIMIT:
        raise ValueError("custom node packs exceed the 800 MB total limit")
    if remote_packs:
        remote_job["custom_node_packs"] = remote_packs
    else:
        remote_job.pop("custom_node_packs", None)
    has_model = remote_job.get("model") is not None
    model_file = None
    if not has_model and job.get("compare") is None:
        raise ValueError("job.model is required")
    for index, item in enumerate(([remote_job["model"]] if has_model else []) + remote_job.get("extra_files", [])):
        source = item["source"]
        if source.startswith(("hf:", "hf-bucket:")):
            continue
        if source.startswith(("civitai:", "http://", "https://")):
            version = sources._version(source)
            if not version:
                raise ValueError("Unsupported remote source URL")
            item["source"] = "civitai:" + version  # no query string, userinfo or token reaches the remote job
            continue
        if source == "local":
            root = (job.get("local") or {}).get("comfy_root")
            if not root:
                raise ValueError("local.comfy_root is required for local sources")
            local = _local_model(root, "diffusion_models" if has_model and index == 0 else item.get("comfy_folder"), item.get("name"))
        else:
            local = Path(source).expanduser()
            if not local.is_absolute():
                local = job_path.parent / local
            local = local.resolve()
            if not local.is_file():
                raise FileNotFoundError("Input file not found: " + local.name)
        if has_model and index == 0:
            model_file = local
        filename = _segment(item["name"] if item.get("name") is not None else local.name, "input name")
        remote_path = f"{REMOTE}/inputs/{index}/{filename}"
        item["source"] = remote_path
        uploads.append((local, remote_path))
    specs = sources.input_file_specs(job)
    for index, (item, (source, name)) in enumerate(zip(remote_job.get("input_files") or [], specs)):
        if source.startswith(("hf:", "hf-bucket:")):
            continue
        if source.startswith(("civitai:", "http://", "https://")):
            raise ValueError("input_files sources must be a file, hf: or hf-bucket:")
        local = Path(source).expanduser()
        if not local.is_absolute():
            local = job_path.parent / local
        local = local.resolve()
        if not local.is_file():
            raise FileNotFoundError("Input file not found: " + name)
        remote_path = f"{REMOTE}/inputs/input_{index}_{name}"  # never the numeric names above; name is a plain file name
        item["source"] = remote_path
        uploads.append((local, remote_path))
    if job.get("recipe"):
        remote_job["recipe"] = REMOTE + "/inputs/recipe.json"
        uploads.append((_plan_recipe(job_path, job, model_file), remote_job["recipe"]))
    return remote_job, workflow, uploads


def _keys():
    """The keys and the names only the launcher's Settings hold, from one read, so the two always agree."""
    found = secret_sources()
    return {k: v for k, (v, _) in found.items()}, {k for k, (_, src) in found.items() if src == "launcher"}


def _rental_tokens(secrets, held):
    """The tokens a rental gets. One that only the launcher's Settings holds stays on this PC (see mqo.config)."""
    return {k: ("" if k in held else secrets.get(k) or "") for k in ("HF_TOKEN", "CIVITAI_TOKEN")}


def _held_note(name, sent, secrets):
    """Why the rental has no ``name`` although this PC has one, or ''."""
    if secrets.get(name) and not sent.get(name):
        return f"; the {name} saved in the launcher is not sent to a rental: put {name} in the .env file to send it"
    return ""


def _check_remote_sources(job, secrets, held):
    """Before renting: every hf:/civitai: source the instance will download must exist and be fetchable there."""
    wanted = []
    if isinstance(job.get("model"), dict):
        wanted.append(job["model"].get("source"))
    wanted.extend(item.get("source") for item in job.get("extra_files") or [] if isinstance(item, dict))
    wanted.extend(source for source, _ in sources.input_file_specs(job) if source.startswith("hf:"))
    wanted = [s for s in dict.fromkeys(wanted) if isinstance(s, str)]
    tokens = _send_tokens(job)  # what the rental will have
    sent = _rental_tokens(secrets, held) if tokens else {}
    bad = []
    for result in sources.probe_sources(wanted, use_tokens=sent if tokens else False):
        status, detail, source = result["status"], result["detail"], sources.shown_source(result["source"])
        if status == "unreachable":
            print(f"Source not checked: {source} ({detail})")
        elif status in ("not-found", "denied", "invalid"):
            if status == "denied" and not tokens:
                detail += "; the rental gets no tokens (send tokens is off)"
            elif status in ("denied", "not-found"):
                detail += _held_note("HF_TOKEN" if result["source"].startswith("hf:") else "CIVITAI_TOKEN", sent, secrets)
            bad.append(f"{source} ({status.replace('-', ' ')}: {detail})")
    if bad:
        raise ValueError("Remote sources not usable: " + "; ".join(bad))


def _check_bucket(remote_job):
    """Before renting: the bucket must be writable and none of the output names may exist there.

    Checked again on the instance. Skipped with a note when this PC's huggingface_hub has no bucket support.
    """
    plan = upload.validate_build(remote_job)
    if plan is None or not plan["upload"] or remote_job.get("model") is None:
        return
    try:
        uploader = upload.open_uploader(plan["upload"])
    except RuntimeError as exc:
        print(f"Bucket not checked before renting: {exc}")
        return
    source, name = remote_job["model"]["source"], remote_job["model"].get("name")
    if source.startswith(("hf:", "hf-bucket:")):
        name = name or source
    elif not source.startswith(("civitai:", "http://", "https://")):
        name = source
    if name:  # a Civitai file name is only known after the download
        for target in plan["targets"]:
            uploader.refuse_existing(upload.output_name(Path(name.rsplit("/", 1)[-1]).stem, target))
    uploader.probe()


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


@contextlib.contextmanager
def _no_interrupts():
    """Ctrl+C, Ctrl+Break and SIGTERM do nothing inside: the DELETE and its confirmation must not be cut short."""
    saved = {}
    try:  # from the first change on: a signal while the others are still being set must not leave one ignored
        for name in ("SIGINT", "SIGBREAK", "SIGTERM", "SIGHUP"):
            if hasattr(signal, name):
                with contextlib.suppress(ValueError, OSError):  # not the main thread
                    signum = getattr(signal, name)
                    saved[signum] = signal.getsignal(signum)
                    signal.signal(signum, signal.SIG_IGN)
        yield
    finally:
        for signum, old in saved.items():
            with contextlib.suppress(Exception):
                signal.signal(signum, old)


def _destroy(instance, key, marker):
    """Destroy with retries; shields the DELETE from Ctrl+C. Raises if it could not be confirmed."""
    pending, ok = None, False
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
    if pending is not None:
        raise pending
    if not ok:
        raise RuntimeError(f"Destroy failed for instance {instance}; run: {reaper.manual_command(instance)}")
    return ok


@contextlib.contextmanager
def _signal_guard():
    """Turn SIGTERM/SIGHUP into SystemExit so cleanup runs."""
    saved = {}

    def handler(signum, frame):
        raise SystemExit(128 + signum)
    try:
        for name in ("SIGTERM", "SIGHUP"):
            if hasattr(signal, name):
                saved[getattr(signal, name)] = signal.signal(getattr(signal, name), handler)
    except ValueError:  # not the main thread
        pass
    try:
        yield
    finally:
        for signum, old in saved.items():
            with contextlib.suppress(Exception):
                signal.signal(signum, old)


def _positive(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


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
    _check_remote_sources(job, secrets, held)
    if not dry_run:
        _check_recipe_model(remote_job, uploads)  # reads the whole model file, so before an offer is picked
    offer = _offer(job, key)
    rate, estimate = float(offer["dph_total"]), _hours(job)
    machine_id = _machine_id(offer)
    machine_note = f", machine {machine_id}" if machine_id is not None else ""
    print(f"Offer {offer['id']}: {offer['gpu_name']}, ${rate:.3f}/hour; estimate {estimate:.2f} hours, ${rate * estimate:.2f} (limit ${max_cost:.2f}){machine_note}")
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

    stage = out_dir / f".mqo-{run_id}.part"

    def fetch(name, target, *, required=None, attempts=3):
        """Copy the remote folder ``name`` into ``target`` through a staging folder. True when it all arrived."""
        nonlocal trouble
        for _ in range(attempts):
            stage.mkdir(parents=True, exist_ok=True)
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
            failures = 0
            rate_known = False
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
                host, port = info.get("ssh_host"), info.get("ssh_port")
                if info.get("actual_status") == "running" and host and port:
                    ready = True
                    break
                time.sleep(min(10, max(remaining(), 0)))
            if ready and not capped:
                try:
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
                            copy_file(local, f"root@{host}:{plain}", per=None)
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
                    previous = ""
                    watch = _MachineWatch(instance, key)
                    while True:
                        if remaining() <= 0:
                            raise _CapReached()
                        keep_backup()
                        try:
                            result = remote(f"cat {REMOTE}/status 2>/dev/null; tail -n 20 {REMOTE}/progress.log 2>/dev/null", check=False)
                        except RuntimeError:
                            result = None
                        # 255 is ssh's own failure; any other code comes from the command (no progress.log yet, say).
                        if result is None or result.returncode == 255:
                            watch.failed()
                        else:
                            watch.answered()
                        if result is not None:
                            if result.stdout != previous:
                                print(result.stdout, end="")
                                previous = result.stdout
                            status = result.stdout.splitlines()[0] if result.stdout else ""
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
