"""What a job needs before and while it runs on another machine: its inputs, tokens, checks, estimate and file moves.

Shared by the rentals (mqo.remote.vast) and by a run on an instance the user already has (mqo.remote.own). Nothing here
rents, changes or ends a machine, and nothing here may import the modules that do.
"""
import contextlib
import copy
import math
import os
import re
import shutil
import signal
from pathlib import Path

from mqo import sources, upload
from mqo.remote import progress
from mqo.remote.estimate import (  # noqa: F401 - vast.py and own.py take theirs from here
    COMPARE_CLIP_OVERHEAD_S, COMPARE_SETUP_H, COMPARE_STEP_S, COMPARE_TRIAL_OVERHEAD_S, SENS_EVAL_S, SENS_TARGETS_GUESS,
    UPLOAD_MBIT_S, _hours, _makes_video, _sensitivity_hours)

PACKS_TOTAL_LIMIT = 800 * 1024 * 1024
COMPARE_TAG = re.compile(r"[A-Za-z0-9_-]{1,64}")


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


def _known_size(job, workflow, remote_job, uploads, found):
    """The model's bytes for :func:`_hours`, or None when they are not known or say little about the time it takes.
    ``found``: the sizes :func:`_check_remote_sources` got."""
    source = (job.get("model") or {}).get("source")
    there = (remote_job.get("model") or {}).get("source")
    size = next((progress.file_bytes(local) for local, path in uploads if path == there), None) or (found or {}).get(source)
    return size if size and not _makes_video(workflow) else None


def _say_uploads(uploads, estimate=0.0, limit_h=math.inf):
    """The files that must go from this PC to the machine, and about how long that takes: a number of its own, not part
    of the estimate, because nobody knows how fast this PC's connection is. So it is also no reason to refuse the job,
    but with the ``estimate`` it may not fit in the hours that the job's limits allow, and that is said."""
    size = sum(progress.file_bytes(local) for local, _ in uploads)
    if size:
        progress.step(f"to upload: {len(uploads)} file(s), {size} bytes, about {size * 8 / (UPLOAD_MBIT_S * 1e6) / 3600:.2f} "
                      f"hours at {UPLOAD_MBIT_S} Mbit/s (a guess)")
        hours = size * 8 / (UPLOAD_MBIT_S * 1e6) / 3600
        if hours + estimate > limit_h:
            print(f"[mqo] warning: the upload may take {hours:.2f} hours and the job {estimate:.2f} hours, but the limits end it "
                  f"after {limit_h:.2f} hours, finished or not", flush=True)


def ssh_program(name, windows=os.name == "nt"):
    """``ssh`` or ``scp`` to start. On Windows its own one when it is there, whatever the PATH says: in a Git Bash window
    the PATH has Git's first, which reads command lines and paths by other rules."""
    if windows:
        program = Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32" / "OpenSSH" / (name + ".exe")
        if program.is_file():
            return str(program)
    return name


def _ssh_opts(known_hosts):
    key = os.environ.get("MQO_SSH_KEY")
    hosts = str(known_hosts or os.devnull)
    if any(c.isspace() for c in hosts):
        hosts = f'"{hosts}"'  # ssh splits the value on spaces. Only then: Git's ssh misreads quotes in a word without spaces
    return ((["-i", key, "-o", "IdentitiesOnly=yes"] if key else [])
            + ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15",
               "-o", "StrictHostKeyChecking=accept-new", "-o", "UserKnownHostsFile=" + hosts])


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


def plan_inputs(job_path, job, remote, comfy_root, *, packs_limit=PACKS_TOTAL_LIMIT):
    """Validate local inputs and build the remote job. Returns (remote_job, workflow, uploads).

    ``remote``: the folder on the machine that holds this run; ``comfy_root``: ComfyUI's folder there."""
    _send_tokens(job)
    remote_job = copy.deepcopy(job)
    remote_job["target"] = "local"
    remote_job["local"] = {"comfy_root": comfy_root, "cuda_device": 0, "load_custom_nodes": True}
    remote_job["output"] = {"dir": remote + "/results", "model_dir": remote + "/models"}
    if job.get("compare") is not None:
        from mqo import compare
        for entry in compare.validate_compare(job)["models"]:  # a bad block fails before anything is rented
            if not str(entry["source"]).startswith(("hf:", "hf-bucket:")):
                raise ValueError("compare models on vast must use hf: or hf-bucket: sources")
        remote_job["output"]["work_dir"] = remote + "/compare-work"  # outside results: the large frames are not copied
    if remote_job.get("build") is not None:
        plan = upload.validate_build(remote_job)  # a bad build block fails before anything is rented
        if not plan["upload"]:
            raise ValueError("a vast job with build needs build.upload: built models are not copied back")
        # Not under models/: retrieve() copies a non-empty models folder to this PC.
        remote_job["output"]["build_dir"] = remote + "/build"
    workflow = (job_path.parent / job["workflow"]).resolve()
    if not workflow.is_file():
        raise FileNotFoundError("Workflow file not found")
    remote_job["workflow"] = remote + "/workflow.json"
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
        remote_packs.append({"name": name, "archive": f"{remote}/packs/{name}.tar.gz", "single_file": method == 'file'})
    if total > packs_limit:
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
        remote_path = f"{remote}/inputs/{index}/{filename}"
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
        remote_path = f"{remote}/inputs/input_{index}_{name}"  # never the numeric names above; name is a plain file name
        item["source"] = remote_path
        uploads.append((local, remote_path))
    if job.get("recipe"):
        remote_job["recipe"] = remote + "/inputs/recipe.json"
        uploads.append((_plan_recipe(job_path, job, model_file), remote_job["recipe"]))
    return remote_job, workflow, uploads


def split_keys(found):
    """The keys and the names only the launcher's Settings hold, from one read (mqo.config.secret_sources), so the two
    always agree."""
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
    """Before renting: every hf:/civitai: source the instance will download must exist and be fetchable there. Returns
    ``{source: bytes}`` for the ones whose size the site gave."""
    wanted = []
    if isinstance(job.get("model"), dict):
        wanted.append(job["model"].get("source"))
    wanted.extend(item.get("source") for item in job.get("extra_files") or [] if isinstance(item, dict))
    wanted.extend(source for source, _ in sources.input_file_specs(job) if source.startswith("hf:"))
    wanted = [s for s in dict.fromkeys(wanted) if isinstance(s, str)]
    tokens = _send_tokens(job)  # what the rental will have
    sent = _rental_tokens(secrets, held) if tokens else {}
    bad, sizes = [], {}
    for result in sources.probe_sources(wanted, use_tokens=sent if tokens else False):
        if result.get("size"):
            sizes[result["source"]] = result["size"]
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
    return sizes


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


@contextlib.contextmanager
def _no_interrupts():
    """Ctrl+C, Ctrl+Break and SIGTERM do nothing inside: the step that ends a run must not be cut short."""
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
