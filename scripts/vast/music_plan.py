"""Offline inventory and rewriting of a RulZ Music Trainer run config for a send to vast.ai (not a copy).

`plan_send(config, root, gpus)` reads the PC's run config (a `rulzmusic.train.RunConfig` as a dict) and says what has to
travel and what has to change for the instance: the dataset folder (as `datasets/<name>`, with the `.rulz_stems` files
that travel), local model folders and a checkpoint to resume from (an upload, or the instance's own download), the run
folder (`output/<job>`), settings that only mean something on this PC (the encoding cache, the Hugging Face cache
folder), and the facts that live in files that do not travel (the dataset's rights, its held-out songs), which are
pinned into the config. Anything that cannot be sent is a blocker. `apply(plan, choices)` returns the config the
instance runs. The dataclass and the two functions have the shape of RulZ AI Trainer's `rulz_plan`, which the send
manager calls the same way.

Every path written into the config is a POSIX string: local paths are only read here (never joined into a written
value with `Path` on Windows), and the instance's places are built with "/". The rulzmusic package is imported inside
the functions that need it (it pulls in torch); the rest is the standard library.
"""
from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

STEMS_DIR = ".rulz_stems"  # rulzmusic.prep.stems.STEMS_DIR: inside a dataset, only its *.flac and *.stems.json travel
MODEL_KEYS = ("model_dir", "dit_dir", "vae_dir", "text_encoder_dir")  # local model folders in the config's model section
PATH_KEYS = {"dataset", "output_dir", "cache_dir", "resume_from", *(f"model.{k}" for k in MODEL_KEYS), "model.hf_cache_dir"}
JOB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")  # rulzmusic.webui.jobs.JOB_NAME_RE
RACES_REASON = "races on vast.ai come in 0.9.0; send the runs one at a time"
LICENSE_REASON = ("accept the licence in the WebUI first (the Stability AI Community License and the Gemma Terms of Use)")


@dataclass
class SendPlan:
    datasets: list[dict] = field(default_factory=list)
    files: list[dict] = field(default_factory=list)
    changes: list[dict] = field(default_factory=list)
    blockers: list[dict] = field(default_factory=list)
    total_bytes: int = 0
    config: dict = field(default_factory=dict, repr=False)
    _rewrites: list = field(default_factory=list, repr=False)


# One rule for a model folder's place on the instance: the send's file step makes the name (letters, digits and . _ + -
# only, no leading dot); models/sent/<12 hex>/<name> is what the agent's sent_parts accepts.
REMOTE_RE = re.compile(r"models/sent/[0-9a-f]{12}/[A-Za-z0-9._+-]+")


def remote_ok(target) -> bool:
    return isinstance(target, str) and bool(REMOTE_RE.fullmatch(target)) and PurePosixPath(target).name not in (".", "..")


def _safe(name):
    return re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .") or "item"


def _identity(path):
    return str(path.resolve()).replace("\\", "/").casefold().rstrip("/")


def _absolute(value):
    return Path(value).is_absolute() or PureWindowsPath(value).is_absolute()


def _travels_in_stems(name: str) -> bool:
    return name.endswith(".flac") or name.endswith(".stems.json")


def _inventory(path: Path) -> tuple[int, int, int]:
    """(files, bytes, stems files) of what a send carries of `path`: a file as it is; a folder without hidden files and
    folders, except that `.rulz_stems` goes with its `*.flac` and `*.stems.json` only (the cache, the preparation
    folder and `.rulz_dataset.json` stay here). Every file is opened once, so an unreadable one is found now."""
    if path.is_file():
        with path.open("rb"):
            pass
        return 1, path.stat().st_size, 0
    count = size = stems = 0

    def fail(exc):
        raise exc

    for base, dirs, names in os.walk(path, onerror=fail):
        inside = Path(base) == path
        in_stems = not inside and Path(base).relative_to(path).parts[0] == STEMS_DIR
        if in_stems:
            names = [n for n in names if _travels_in_stems(n)]
        else:
            dirs[:] = [d for d in dirs if not d.startswith(".") or (inside and d == STEMS_DIR)]
            names = [n for n in names if not n.startswith(".")]
        for name in names:
            item = Path(base) / name
            with item.open("rb"):
                pass
            count += 1
            size += item.stat().st_size
            stems += 1 if in_stems else 0
    return count, size, stems


def _held_out_pin(dataset: Path):
    from rulzmusic import probes

    return [str(p).replace("\\", "/") for p in probes.held_out_songs(dataset, None)]


def plan_send(config: dict, root: Path, gpus: int = 1) -> SendPlan:
    root = Path(root).resolve()
    plan = SendPlan(config=copy.deepcopy(config))

    def blocker(key, value, reason):
        plan.blockers.append({"key": key, "path": value, "reason": reason})

    def change(path, old, new, reason):
        plan.changes.append({"key": ".".join(str(p) for p in path), "path": list(path), "old": old, "new": new,
                             "reason": reason})

    def location(value):
        p = Path(str(value)).expanduser()
        return (p if p.is_absolute() else root / p).resolve()

    for key in ("race", "races", "race_configs"):
        if config.get(key):
            blocker(key, "", RACES_REASON)
    try:
        from rulzmusic import train

        train.RunConfig.from_dict(config)
    except (ValueError, TypeError) as e:  # a config the trainer would refuse is not sent
        blocker("config", "", f"the run settings are not valid: {e}")
        return plan
    model = config.get("model") or {}
    probes_cfg = config.get("probes")

    # ---- the dataset
    dataset_loc = None
    value = config.get("dataset")
    if not value:
        blocker("dataset", value, "empty path")
    else:
        p = location(value)
        if not p.is_dir():
            blocker("dataset", value, "missing dataset folder")
        else:
            try:
                count, size, stems = _inventory(p)
            except OSError as exc:
                blocker("dataset", str(p), f"unreadable: {exc}")
            else:
                dataset_loc = p
                name = _safe(p.name)
                plan.datasets.append({"path": str(p), "name": name, "files": count, "bytes": size, "kind": "folder",
                                      "stems_files": stems})
                plan._rewrites.append((("dataset",), f"datasets/{name}"))

    # ---- the run folder, and settings that only mean something on this PC
    old_out = config.get("output_dir")
    job = PureWindowsPath(str(old_out or "").rstrip("/\\")).name
    if not JOB_NAME_RE.match(job):
        blocker("output_dir", old_out, "the run folder's name must be letters, digits, dot, dash and underscore only "
                                       "(up to 64) and start with a letter or digit")
    elif old_out != f"output/{job}":
        change(("output_dir",), old_out, f"output/{job}", "instance folder")
    if config.get("cache_dir"):
        change(("cache_dir",), config["cache_dir"], None, "local cache")
    if model.get("hf_cache_dir"):
        change(("model", "hf_cache_dir"), model["hf_cache_dir"], None, "the instance uses its own Hugging Face cache")
    if isinstance(model.get("device"), str):  # the stage's device (the probes' own is auto or cpu)
        new = re.sub(r"cuda:(\d+)", lambda m: "cuda:0" if int(m.group(1)) >= max(1, gpus) else m.group(0), model["device"])
        if new != model["device"]:
            change(("model", "device"), model["device"], new, "GPU unavailable")

    # ---- the licence of a family that needs the owner's acceptance
    if config.get("family") == "stableaudio3" and model.get("license_accepted") is not True:
        blocker("model.license_accepted", model.get("license_accepted"), LICENSE_REASON)

    # ---- facts that live in files that do not travel, pinned into the config
    if dataset_loc is not None:
        local = train.RunConfig.from_dict(dict(config, dataset=str(dataset_loc)))
        rights = train.resolve_rights(local)
        if config.get("rights") != rights:
            change(("rights",), config.get("rights"), rights, "pinned: the dataset's rights file stays on this PC")
        if isinstance(probes_cfg, dict) and probes_cfg.get("held_out") is None:
            change(("probes", "held_out"), None, _held_out_pin(dataset_loc),
                   "pinned: the dataset's held-out list stays on this PC")  # [] means none, and is kept as such

    # ---- local model folders and a checkpoint to resume from
    requests = []
    for key, loc in [(f"model.{k}", ("model", k)) for k in MODEL_KEYS] + [("resume_from", ("resume_from",))]:
        val = model.get(loc[1]) if loc[0] == "model" else config.get(key)
        if not val or val in ("auto", "none"):
            continue
        p = location(val)
        if not p.exists():
            blocker(key, val, "missing file or folder")
            continue
        requests.append((p, loc, key))
    by_path = {}
    for p, loc, key in requests:
        ident = _identity(p)
        if ident not in by_path:
            try:
                _, size, _ = _inventory(p)
            except OSError as exc:
                blocker(key, str(p), f"unreadable: {exc}")
                continue
            # a model folder can be downloaded again by the instance; a checkpoint to resume from cannot
            standard = None if key == "resume_from" else {"repo": "the model's standard files", "file": p.name,
                                                          "bytes": None}
            entry = {"keys": [], "path": str(p), "bytes": size, "kind": "folder" if p.is_dir() else "file",
                     "standard": standard}
            by_path[ident] = entry
            plan.files.append(entry)
        entry = by_path[ident]
        if key not in entry["keys"]:
            entry["keys"].append(key)
        if (key == "resume_from") != (entry["standard"] is None):
            entry["standard"] = None  # one path used as a model folder and as a checkpoint: it must be uploaded
        plan._rewrites.append((loc, ("file", entry["path"])))
    plan.total_bytes = sum(d["bytes"] for d in plan.datasets) + sum(f["bytes"] for f in plan.files)
    return plan


def apply(plan: SendPlan, choices: dict) -> dict:
    if plan.blockers:
        raise ValueError("Cannot apply a plan with blockers")
    result = copy.deepcopy(plan.config)

    def set_at(loc, value):
        obj = result
        for part in loc[:-1]:
            if obj.get(part) is None:
                obj[part] = {}
            obj = obj[part]
        obj[loc[-1]] = value

    for ch in plan.changes:
        set_at(ch["path"], copy.deepcopy(ch["new"]))
    for loc, target in plan._rewrites:
        if isinstance(target, tuple):
            path = target[1]
            entry = next(f for f in plan.files if f["path"] == path)
            choice = choices.get(path) or next((v for k, v in choices.items() if str(k).casefold() == path.casefold()),
                                               None)
            if not choice:
                choice = {"how": "standard"} if entry["standard"] else None
            if not choice or choice.get("how") not in ("upload", "bucket", "standard"):
                raise ValueError(f"Choose how to send {path}")
            if choice["how"] == "standard":
                if not entry["standard"]:
                    raise ValueError(f"No standard file for {path}")
                target = None  # cleared: the instance downloads the model into its own cache
            else:
                target = choice.get("remote", "")
                if not remote_ok(target):
                    raise ValueError(f"Invalid remote path for {path}")
        set_at(loc, target)
    return result
