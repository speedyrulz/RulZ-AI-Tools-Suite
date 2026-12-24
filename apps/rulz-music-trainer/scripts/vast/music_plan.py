"""Offline inventory and rewriting of a RulZ Music Trainer run config for a send to vast.ai (not a copy).

`plan_send(config, root, gpus)` reads the PC's run config (a `rulzmusic.train.RunConfig` as a dict) and says what has to
travel and what has to change for the instance: the dataset folder (as `datasets/<name>`, with the `.rulz_stems` files
that travel), local model folders and a checkpoint to resume from (an upload, or the instance's own download), the run
folder (`output/<job>`), settings that only mean something on this PC (the encoding cache, the Hugging Face cache
folder), and the facts that live in files that do not travel (the dataset's rights, its excluded, trimmed and held-out
songs), which are pinned into the config. A race (0.9.0) is planned as the base config plus `config["race"] = {"name", "setting",
"values"}`: the plan checks them, says "Race: ..." in its changes (a row with `apply: False`: a line of text, not a
setting), and keeps the normalized spec in `plan.race`. The config `apply` returns is always the base config the
trainer reads, never with a `race` key (RunConfig refuses unknown keys). Anything that cannot be sent is a blocker. `apply(plan, choices)` returns the config the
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

import music_identity

STEMS_DIR = ".rulz_stems"  # rulzmusic.prep.stems.STEMS_DIR: inside a dataset, only its *.flac and *.stems.json travel
PREP_DIR = ".rulz_prep"  # rulzmusic.prep.store.STORE_DIR: only the lyric timings directly in it travel (*.timing.json)
MODEL_KEYS = ("model_dir", "dit_dir", "vae_dir", "text_encoder_dir")  # local model folders in the config's model section
PATH_KEYS = {"dataset", "output_dir", "cache_dir", "resume_from", "finetune.resume", *(f"model.{k}" for k in MODEL_KEYS),
             "model.hf_cache_dir"}
JOB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")  # rulzmusic.webui.jobs.JOB_NAME_RE
SA3_LICENSE_NOTE = ("Your acceptance of the Stability AI Community License and the Gemma Terms of Use applies to "
                    "this run on your rented instance.")  # the same words as the send dialog's (vastui.SA3_LICENSE_NOTE)
LICENSE_REASON = ("accept the licence in the WebUI first (the Stability AI Community License and the Gemma Terms of Use)")
YUE2_LICENSE_REASON = ("accept YuE2's non-commercial licence first (on the Train page, press Read and accept in the Model "
                       "card)")


@dataclass
class SendPlan:
    datasets: list[dict] = field(default_factory=list)
    files: list[dict] = field(default_factory=list)
    changes: list[dict] = field(default_factory=list)
    blockers: list[dict] = field(default_factory=list)
    total_bytes: int = 0
    config: dict = field(default_factory=dict, repr=False)
    race = None  # MT: not a field (the plan keeps RT's shape): {"name", "setting", "values" (parsed)} of a race, else None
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


def _travels_in_stems(name: str) -> bool:
    return name.endswith(".flac") or name.endswith(".stems.json")


def _inventory(path: Path) -> tuple[int, int, int]:
    """(files, bytes, stems files) of what a send carries of `path`: a file as it is; a folder without hidden files and
    folders, except that `.rulz_stems` goes with its `*.flac` and `*.stems.json` only and `.rulz_prep` with its lyric
    timings only (the cache, the preparation records and `.rulz_dataset.json` stay here). Every file is opened once, so
    an unreadable one is found now."""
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
        elif Path(base).relative_to(path).parts == (PREP_DIR,):
            dirs[:] = []
            names = [n for n in names if n.endswith(".timing.json")]
        else:
            dirs[:] = [d for d in dirs if not d.startswith(".") or (inside and d in (STEMS_DIR, PREP_DIR))]
            names = [n for n in names if not n.startswith(".")]
        for name in names:
            item = Path(base) / name
            with item.open("rb"):
                pass
            count += 1
            size += item.stat().st_size
            stems += 1 if in_stems else 0
    return count, size, stems


def _held_out_pin(dataset: Path, exclude: list):
    from rulzmusic import probes

    return [str(p).replace("\\", "/") for p in probes.held_out_songs(dataset, None, exclude=exclude)]


def _value_label(value) -> str:
    if isinstance(value, dict):  # an adapter value: lora, or lokr@0.001
        adapter, lr = str(value.get("adapter") or ""), value.get("lr")
        return f"{adapter}@{format(lr, 'g')}" if lr is not None else adapter
    return value if isinstance(value, str) else format(value, "g")


def race_line(race: dict) -> str:
    """The plan's words for a race: "Race: rank = 8, 16 (2 runs, one after another on this instance)"."""
    values = race.get("values") or []
    return (f"Race: {race.get('setting')} = {', '.join(_value_label(v) for v in values)} "
            f"({len(values)} runs, one after another on this instance)")


def plan_send(config: dict, root: Path, gpus: int = 1) -> SendPlan:
    root = Path(root).resolve()
    plan = SendPlan(config={k: copy.deepcopy(v) for k, v in config.items() if k != "race"})  # MT: the race is the plan's own

    def blocker(key, value, reason):
        plan.blockers.append({"key": key, "path": value, "reason": reason})

    def change(path, old, new, reason):
        plan.changes.append({"key": ".".join(str(p) for p in path), "path": list(path), "old": old, "new": new,
                             "reason": reason})

    def location(value):
        p = Path(str(value)).expanduser()
        return (p if p.is_absolute() else root / p).resolve()

    race = config.get("race") if isinstance(config.get("race"), dict) else None  # MT: a race is base config + race spec
    if config.get("race") is not None and race is None:
        blocker("race", "", "the race is not a name, a setting and values")
    base = {k: v for k, v in config.items() if k != "race"}  # what the trainer reads: the race key is the plan's own
    try:
        from rulzmusic import race_plan, runsettings  # not rulzmusic.train: it loads torch

        runsettings.RunConfig.from_dict(base)
    except (ValueError, TypeError) as e:  # a config the trainer would refuse is not sent
        blocker("config", "", f"the run settings are not valid: {e}")
        return plan
    model = config.get("model") or {}
    probes_cfg = config.get("probes")
    if race is not None:  # validated once here; the normalized spec is what the instance's race is made from
        name = race.get("name")
        try:
            if not isinstance(name, str) or not JOB_NAME_RE.match(name):
                raise ValueError(f"The race name {name!r} must be letters, digits, dot, dash and underscore only "
                                 "(up to 64) and start with a letter or digit.")
            values = race_plan.validate(str(race.get("setting") or ""), race.get("values") or [],
                                        str(config.get("family") or "acestep15"))
            for value in values:  # the run's own config must be valid for its value (rank, adapter, variant ...)
                race_plan.apply_setting(base, race["setting"], value)
            if not isinstance(probes_cfg, dict):
                raise ValueError("A race compares runs by their probe scores: turn Probes and scores on.")
        except ValueError as e:
            blocker("race", name if isinstance(name, str) else "", str(e))
        else:
            normal = {"name": name, "setting": race["setting"], "values": values}
            plan.race = normal
            plan.changes.append({"key": "race", "path": ["race"], "old": None, "new": race_line(normal),
                                 "reason": "the whole race goes to this instance", "apply": False})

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
    if config.get("family") == "yue2" and model.get("license_accepted") is not True:  # a loaded or remembered form
        blocker("model.license_accepted", model.get("license_accepted"), YUE2_LICENSE_REASON)

    # ---- facts that live in files that do not travel, pinned into the config
    if dataset_loc is not None:
        local = runsettings.RunConfig.from_dict(dict(base, dataset=str(dataset_loc)))
        rights = runsettings.resolve_rights(local)
        if config.get("rights") != rights:
            change(("rights",), config.get("rights"), rights, "pinned: the dataset's rights file stays on this PC")
        try:
            songs = runsettings.run_songs(local)
            songs.check()
        except ValueError as e:
            blocker("dataset", str(dataset_loc), str(e))
            return plan
        for key, now, what in (("exclude", songs.excluded, "excluded songs"), ("trim", songs.trim, "trims")):
            # only when there are any: an app version before 0.29.0 refuses the keys. The dataset file is not on the
            # instance, so a config without them means none there (a race writes its own lists when it is made)
            if now and config.get(key) != now:
                change((key,), config.get(key), now, f"pinned: the dataset's list of {what} stays on this PC")
            elif not now:
                plan.config.pop(key, None)
        if isinstance(probes_cfg, dict) and probes_cfg.get("held_out") is None:
            change(("probes", "held_out"), None, _held_out_pin(dataset_loc, songs.excluded),
                   "pinned: the dataset's held-out list stays on this PC")  # [] means none, and is kept as such

    # ---- a full fine-tune cannot be part of a race; its delta to continue from travels like a checkpoint
    ft_cfg = config.get("finetune") if isinstance(config.get("finetune"), dict) else {}
    if ft_cfg.get("enabled") is True and race is not None:
        blocker("race", "", "a race cannot run full fine-tunes: turn the full fine-tune off, or start it without a race")

    # ---- local model folders and a checkpoint (or a fine-tune delta) to resume from
    requests = []
    for key, loc in ([(f"model.{k}", ("model", k)) for k in MODEL_KEYS] + [("resume_from", ("resume_from",)),
                                                                             ("finetune.resume", ("finetune", "resume"))]):
        val = model.get(loc[1]) if loc[0] == "model" else (ft_cfg.get("resume") if loc[0] == "finetune"
                                                           else config.get(key))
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
            standard = None if key in ("resume_from", "finetune.resume") else {"repo": "the model's standard files", "file": p.name,
                                                          "bytes": None}
            entry = {"keys": [], "path": str(p), "bytes": size, "kind": "folder" if p.is_dir() else "file",
                     "standard": standard}
            by_path[ident] = entry
            plan.files.append(entry)
        entry = by_path[ident]
        if key not in entry["keys"]:
            entry["keys"].append(key)
        if (key in ("resume_from", "finetune.resume")) != (entry["standard"] is None):
            entry["standard"] = None  # one path used as a model folder and as a checkpoint: it must be uploaded
        plan._rewrites.append((loc, ("file", entry["path"])))
    plan.total_bytes = sum(d["bytes"] for d in plan.datasets) + sum(f["bytes"] for f in plan.files)
    return plan


def songs_too_old(plan: SendPlan, version) -> str:
    """music_identity.songs_too_old for the config this plan sends."""
    return music_identity.songs_too_old({**plan.config, **{c["key"]: c["new"] for c in plan.changes}}, version)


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
        if ch.get("apply") is False:  # a line of the plan's text (the race), not a setting
            continue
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


def _blocker_sentence(blockers: list) -> str:
    parts = []
    for b in blockers[:4]:
        reason = str(b.get("reason") or "a problem")
        where = str(b.get("path") or "")
        parts.append(f"{reason} ({where})" if where else reason)
    return "This run cannot be queued: " + "; ".join(parts) + "."


def plan_queue(config: dict, root, race: dict | None = None) -> dict:
    """What the Fleet tab's "Add a run" needs, from the same planning as the Send dialog: the config the instance runs,
    what is pushed, what changes, and whether the run is refused. `race` (`{"name", "setting", "values"}`) makes it a
    whole race (see `race` in the answer).

    Returns {"config", "race", "push", "changes", "licence_line", "refused", "datasets", "stems_files"}:
    - race: the normalized `{"name", "setting", "values" (parsed)}` of a whole race, else None. Never inside `config`,
      which is always what the trainer reads (RunConfig refuses a `race` key).
    - config: the instance config (dataset as `datasets/<folder name>`, `output_dir` as `output/<job>`, the rights and
      the held-out songs pinned, the encoding cache and the HF cache folder dropped); the PC's own config when refused.
    - push: the local dataset folders to send (strings). Their stems (`.rulz_stems`: *.flac and *.stems.json) go with
      them and the encoding cache does not; `datasets` has each folder's file count, bytes and `stems_files`.
    - changes: [{"key", "old", "new", "reason"}], as the Send dialog lists them (the race line included).
    - licence_line: the Stable Audio 3 note when that family's licence is accepted, else "".
    - refused: one sentence, or "". A Stable Audio 3 or YuE2 config without `license_accepted` is refused; so is anything the
      send plan blocks, and a model file only on this PC that is not a standard one (a checkpoint to resume from): the
      queue uploads datasets, not model files, so those go through Send to vast.ai."""
    cfg = copy.deepcopy(config)
    if race is not None:
        cfg["race"] = {k: race.get(k) for k in ("name", "setting", "values")}
    plan = plan_send(cfg, Path(root), 1)
    cfg.pop("race", None)
    out = {"config": cfg, "race": None, "push": [], "changes": [], "licence_line": "", "refused": "", "datasets": [],
           "stems_files": 0}
    if plan.blockers:
        out["refused"] = _blocker_sentence(plan.blockers)
        return out
    local_only = [f for f in plan.files if not f.get("standard")]
    if local_only:
        names = ", ".join(Path(f["path"]).name for f in local_only)
        out["refused"] = (f"This run cannot be queued: {names} is only on this PC and the queue does not upload model "
                          "files. Send the run with Send to vast.ai instead.")
        return out
    final = apply(plan, {})
    changes = [{k: c[k] for k in ("key", "old", "new", "reason")} for c in plan.changes]
    for f in plan.files:  # a standard file: the instance downloads it into its own cache
        for key in f["keys"]:
            changes.append({"key": key, "old": f["path"], "new": None,
                            "reason": "the instance downloads the model's standard files"})
    push = [d["path"] for d in plan.datasets]
    for d in plan.datasets:  # the Fleet sends a folder as datasets/<its own name>: the config must read that
        own = Path(d["path"]).name
        if own != d["name"]:
            changes.append({"key": "dataset", "old": final["dataset"], "new": f"datasets/{own}",
                            "reason": "the folder keeps its own name on the instance"})
            final["dataset"] = f"datasets/{own}"
    accepted = (final.get("model") or {}).get("license_accepted") is True
    if final.get("family") == "stableaudio3" and accepted:
        out["licence_line"] = SA3_LICENSE_NOTE
    out.update(config=final, race=copy.deepcopy(plan.race), push=push, changes=changes, datasets=plan.datasets,
               stems_files=sum(int(d.get("stems_files") or 0) for d in plan.datasets))
    return out
