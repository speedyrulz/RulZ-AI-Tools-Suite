"""Offline inventory and rewriting of a trainer config for a remote send."""
from __future__ import annotations

import copy
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

PATH_KEYS = {"output_dir", "models_dir", "cache_dir", "dataset_dir", "reg_dir", "model_path",
             "transformer_file", "text_encoder_file", "vae_file", "tokenizer_path", "sample_model_path",
             "turbo_lora", "turbo_lora_2", "sample_lora", "training_adapter", "resume_from", "finetune_resume",
             "resume_state", "nlf_model", "sam3_model", "soup_files", "noise_files", "face_refs", "body_refs"}
NOT_PATHS = {"save_state", "compile_model", "face_model", "fused_lora"}
_MODELS = PATH_KEYS - {"output_dir", "models_dir", "cache_dir", "dataset_dir", "reg_dir", "face_refs", "body_refs"}
_REPO_KEYS = {"model_path", "sample_model_path", "sam3_model"}
_REFS = {"face_refs", "body_refs"}


@dataclass
class SendPlan:
    datasets: list[dict] = field(default_factory=list)
    files: list[dict] = field(default_factory=list)
    changes: list[dict] = field(default_factory=list)
    blockers: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # why something goes another way than expected (shown as is)
    total_bytes: int = 0  # bytes this PC uploads (an hf_zip dataset counts 0: the instance downloads it)
    config: dict = field(default_factory=dict, repr=False)
    _rewrites: list = field(default_factory=list, repr=False)


# One rule for a model file's place on the instance: rulz_files.clean_name makes the name (letters, digits and . _ + -
# only, no leading dot), models/sent/<12 hex>/<name> is what rulz_files.check_dest and the agent's sent_parts accept.
REMOTE_RE = re.compile(r"models/sent/[0-9a-f]{12}/[A-Za-z0-9._+-]+")


def remote_ok(target) -> bool:
    return isinstance(target, str) and bool(REMOTE_RE.fullmatch(target)) and PurePosixPath(target).name not in (".", "..")


def _safe(name):
    return re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .") or "item"


def _identity(path):
    return str(path.resolve()).replace("\\", "/").casefold().rstrip("/")


def _inside(path, parent):
    a, b = _identity(path), _identity(parent)
    return a == b or a.startswith(b + "/")


def _relative(path, parent):
    # Identity comparison above is case insensitive even on a non-Windows test host.
    return "/".join(path.parts[len(parent.parts):])


def _repo(value):
    return bool(re.fullmatch(r"[\w.-]+/[\w.-]+(?:#[\w.-]+)?", value))


def _absolute(value):
    return Path(value).is_absolute() or PureWindowsPath(value).is_absolute()


def _inventory(path):
    if path.is_file():
        with path.open("rb"):
            pass
        return 1, path.stat().st_size
    count = size = 0
    def fail(exc):
        raise exc
    for base, dirs, names in os.walk(path, onerror=fail):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in names:
            if name.startswith("."):
                continue
            item = Path(base) / name
            with item.open("rb"):
                pass
            count += 1
            size += item.stat().st_size
    return count, size


def _hf_sources(datasets_root):
    """find(path) -> (source, folder) | None over the Hugging Face zip datasets of this datasets folder: which source
    holds the path is hfzip.source_containing's answer (the WebUI asks the same), the row is list_sources' (changed_here
    included). Never finds anything when the module or its file cannot be read (then every dataset goes the old way)."""
    try:
        app = str(Path(__file__).resolve().parents[2])
        if app not in sys.path:
            sys.path.insert(0, app)
        from rulztrainer import hfzip
        root = Path(datasets_root)
        rows = {src["name"]: (src, (root / src["name"]).resolve()) for src in hfzip.list_sources(root)}
    except Exception:  # noqa: BLE001
        return lambda p: None

    def find(p):
        try:
            src = hfzip.source_containing(str(p), root) if rows else None
        except Exception:  # noqa: BLE001
            return None
        return rows.get(src["name"]) if src else None
    return find


def _standard(config, key, path):
    """Ask the trainer's own download planner, with this setting reset to its default."""
    try:
        from rulztrainer.config import TrainConfig
        from rulztrainer.comfy_files import planned_downloads
        fields = TrainConfig.__dataclass_fields__
        values = {k: v for k, v in config.items() if k in fields}
        values[key] = "auto" if key in {"turbo_lora", "turbo_lora_2", "sample_lora", "training_adapter"} else ""
        cfg = TrainConfig(**values)
        for field_name, repo, filename in planned_downloads(cfg):
            if field_name == key and Path(filename).name.casefold() == path.name.casefold():
                return {"repo": repo, "file": filename, "bytes": None}
    except (ImportError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


def _unused(effective):
    """The model keys a run with this effective config does not read (those of the other model_source)."""
    return {"model_path"} if effective.get("model_source", "files") == "files" else {
        "transformer_file", "text_encoder_file", "vae_file", "tokenizer_path"}


def _base_unused(config, overrides=None):
    """The keys of the base config that no run reads: unused by the base's effective config (config with the
    overrides over it) and by every race row's (the row merged over that). A row may switch model_source and so read
    what the base alone does not."""
    base = {**config, **(overrides or {})}
    unused = _unused(base)
    for row in config.get("race_configs") or []:
        if isinstance(row, dict):
            unused = unused & _unused({**base, **row})
    return unused


def _file_settings(row, prefix=(), effective=None, unused=None, skip=()):
    """(location, key, value, effective config) of each file setting of one settings row that the run reads: the
    model files and the reference files (_MODELS | _REFS), a list setting item by item (location ends in the index),
    empty values and "auto" / "none" left out. The keys the run does not read for its model_source are skipped
    (`unused`, else the effective config's own), and so are the keys in `skip`."""
    effective = effective or row
    unused = _unused(effective) if unused is None else unused
    for key in sorted((_REFS | _MODELS) - unused - set(skip)):  # (the other model source's files are not read by the run)
        if key not in row:
            continue
        value = row[key]
        for index, val in enumerate(value if isinstance(value, list) else [value]):
            if not val or val in ("auto", "none"):
                continue
            yield prefix + (key,) + ((index,) if isinstance(value, list) else ()), key, val, effective


def local_files(config: dict, overrides: dict | None = None) -> list:
    """Every file setting of a config and of each of its race_configs rows, as plan_send walks them: a list of
    (location, key, value, effective config) with the location a tuple into the config (("race_configs", 1,
    "sample_lora"), ("soup_files", 0)) and the effective config the row merged over the config (and over overrides,
    the KEY=VALUE changes put over the base config on the instance). A base key is left out when no run reads it (the
    base's and every row's model_source say so) or when overrides replace it."""
    overrides = overrides or {}
    base = {**config, **overrides}
    found = list(_file_settings(config, (), base, _base_unused(config, overrides), overrides))
    for i, row in enumerate(config.get("race_configs") or []):
        if isinstance(row, dict):
            found += _file_settings(row, ("race_configs", i), {**base, **row})
    return found


def plan_send(config: dict, root: Path, gpus: int = 1, datasets_root: Path | None = None) -> SendPlan:
    """datasets_root: where the WebUI keeps its datasets and the Hugging Face zip sources (default root/datasets). A
    dataset folder that came from a source goes as kind "hf_zip" (the instance downloads the zip; nothing uploads),
    even when the folder is not on this PC, unless its files changed here since it was unpacked: then it is uploaded
    as a folder and plan.notes says why."""
    root = Path(root).resolve()
    plan = SendPlan(config=copy.deepcopy(config))
    dataset_requests, references, model_requests, hf_requests, hf_refs = [], [], [], [], []
    find_hf = _hf_sources(Path(datasets_root) if datasets_root is not None else root / "datasets")
    noted = set()

    def hf_of(p):
        """The source whose folder holds p, when it goes as an hf_zip (not when its files changed here)."""
        found = find_hf(p)
        if found is None:
            return None
        src, folder = found
        if src["changed_here"]:
            if src["name"] not in noted:
                noted.add(src["name"])
                plan.notes.append(f"{src['name']}: its files changed on this PC since the zip was unpacked, "
                                  "so the folder is uploaded instead of downloaded from Hugging Face.")
            return None
        return src, folder

    def location(value):
        p = Path(value).expanduser()
        return (p if p.is_absolute() else root / p).resolve()

    def blocker(key, value, reason):
        plan.blockers.append({"key": key, "path": value, "reason": reason})

    base_unused = _base_unused(config)

    def gather(row, prefix=(), effective=None):
        effective = effective or row
        def dataset(value, loc, required=False):
            if not value:
                if required:
                    blocker("dataset_dir", value, "empty path")
                return
            p = location(value)
            hf = hf_of(p)
            if hf is not None:
                hf_requests.append((p, loc, hf))
                return
            if not p.is_dir():
                blocker(str(loc[-1]), value, "missing dataset folder")
                return
            dataset_requests.append((p, loc))
        if "datasets" in row and row["datasets"]:
            for i, item in enumerate(row["datasets"]):
                dataset(item.get("path", ""), prefix + ("datasets", i, "path"), True)
        elif "dataset_dir" in row and not row.get("datasets"):
            dataset(row["dataset_dir"], prefix + ("dataset_dir",), True)
        if row.get("reg_dir"):
            dataset(row["reg_dir"], prefix + ("reg_dir",))
        for loc, key, val, _ in _file_settings(row, prefix, effective, None if prefix else base_unused):
            p = location(val)
            if not p.exists():
                hf = hf_of(p) if key in _REFS else None
                if hf is not None:  # inside a zip dataset that is not on this PC
                    hf_refs.append((p, loc, key, effective, hf))
                    continue
                if key in _REPO_KEYS and not _absolute(val) and _repo(val):
                    continue
                blocker(key, val, "missing file or folder")
                continue
            (references if key in _REFS else model_requests).append((p, loc, key, effective))
        for key, new in (("output_dir", "output"), ("models_dir", "models")):
            if key in row and row[key] != new:
                plan.changes.append({"key": key, "path": list(prefix + (key,)), "old": row[key], "new": new, "reason": "instance folder"})
        if row.get("cache_dir") and _absolute(row["cache_dir"]):
            plan.changes.append({"key": "cache_dir", "path": list(prefix + ("cache_dir",)), "old": row["cache_dir"], "new": "", "reason": "local cache"})
        if gpus <= 1 and row.get("multi_gpu") not in (None, "off", False):
            plan.changes.append({"key": "multi_gpu", "path": list(prefix + ("multi_gpu",)), "old": row["multi_gpu"], "new": "off", "reason": "one GPU"})
        for key in ("device", "devices", "text_encoder_device", "body_device", "probe_device", "split_plan"):
            if isinstance(row.get(key), str):
                new = re.sub(r"cuda:(\d+)", lambda m: "cuda:0" if int(m.group(1)) >= max(1, gpus) else m.group(0), row[key])
                if new != row[key]:
                    plan.changes.append({"key": key, "path": list(prefix + (key,)), "old": row[key], "new": new, "reason": "GPU unavailable"})

    gather(config)
    for i, row in enumerate(config.get("race_configs") or []):
        gather(row, ("race_configs", i), {**config, **row})
    # Parents precede children so an inner dataset is sent only once.
    dataset_requests.sort(key=lambda item: len(item[0].parts))
    used = set()
    hf_folders = []  # (entry, the folder it has or would have here)

    def hf_entry(src, folder, key, p):
        """The plan's hf_zip entry of that source (made once), or None after a blocker (not checked yet)."""
        entry = next((e for e, f in hf_folders if e["name"] == src["name"]), None)
        if entry is None:
            if not (src.get("sha256") and src.get("commit") and src.get("size")):
                blocker(key, str(p), "Hugging Face zip not checked yet (check it in the dataset list)")
                return None
            entry = {"path": str(folder) if folder.is_dir() else "", "name": src["name"], "kind": "hf_zip",
                     "files": 0, "bytes": int(src["size"]),
                     "source": {k: src[k] for k in ("repo_type", "repo_id", "path", "commit", "sha256", "size")}}
            used.add(src["name"].casefold())
            hf_folders.append((entry, folder))
            plan.datasets.append(entry)
        return entry

    for p, loc, (src, folder) in hf_requests:
        entry = hf_entry(src, folder, str(loc[-1]), p)
        if entry is None:
            continue
        suffix = _relative(p, folder)
        plan._rewrites.append((loc, "datasets/" + entry["name"] + ("/" + suffix if suffix else "")))
    # A reference file inside a zip dataset that is not on this PC: that zip goes too (named before other datasets).
    for p, loc, key, effective, (src, folder) in hf_refs:
        known = any(e["name"] == src["name"] for e, _ in hf_folders)
        if hf_entry(src, folder, key, p) is None:
            continue
        if not known:
            plan.notes.append(f"{src['name']}: holds reference files of this run ({key}), so the instance downloads "
                              "that zip from Hugging Face too.")
        references.append((p, loc, key, effective))

    def container(p):
        """(dataset entry, its folder here) that holds p: a zip dataset's folder, or a folder that goes up."""
        found = find_hf(p) if hf_folders else None  # the same containment rule as hf_of
        for e, f in hf_folders:
            if found is not None and e["name"] == found[0]["name"]:
                return e, f
        for d in plan.datasets:
            if d.get("kind") == "folder" and d["path"] and _inside(p, Path(d["path"])):
                return d, Path(d["path"])
        return None, None

    def name_for(path, initial=None):
        base = _safe(initial or path.name)
        candidate = base
        if candidate.casefold() in used:
            candidate = _safe(path.parent.name + "_" + base)
        stem = candidate
        n = 2
        while candidate.casefold() in used:
            candidate = f"{stem}_{n}"
            n += 1
        used.add(candidate.casefold())
        return candidate
    for p, loc in dataset_requests:
        parent, where = container(p)
        if parent is None:
            try:
                count, size = _inventory(p)
            except OSError as exc:
                blocker(str(loc[-1]), str(p), f"unreadable: {exc}")
                continue
            parent = {"path": str(p), "name": name_for(p), "files": count, "bytes": size, "kind": "folder"}
            plan.datasets.append(parent)
            where = p
        suffix = _relative(p, where)
        plan._rewrites.append((loc, "datasets/" + parent["name"] + ("/" + suffix if suffix else "")))
    outside = []
    for p, loc, key, _ in references:
        parent, where = container(p)
        if parent:
            plan._rewrites.append((loc, "datasets/" + parent["name"] + "/" + _relative(p, where)))
        else:
            outside.append((p, loc, key))
    if outside:
        name = name_for(root, "refs_" + _safe(str(config.get("job_name") or "job")))
        entries, seen = [], {}
        for p, loc, key in outside:
            identity = _identity(p)
            if identity not in seen:
                try:
                    _, size = _inventory(p)
                    if not p.is_file() or p.name.startswith("."):
                        raise OSError("reference is not a visible file")
                except OSError as exc:
                    blocker(key, str(p), f"unreadable: {exc}")
                    continue
                target = _safe(p.name)
                stem, ext = os.path.splitext(target)
                n = 2
                while target.casefold() in {e["name"].casefold() for e in entries}:
                    target = f"{stem}_{n}{ext}"
                    n += 1
                seen[identity] = target
                entries.append({"path": str(p), "name": target, "bytes": size})
            plan._rewrites.append((loc, f"datasets/{name}/{seen[identity]}"))
        if entries:
            plan.datasets.append({"path": "", "name": name, "kind": "files", "files": entries, "bytes": sum(e["bytes"] for e in entries)})
    by_path = {}
    for p, loc, key, effective in model_requests:
        ident = _identity(p)
        if ident not in by_path:
            try:
                _, size = _inventory(p)
            except OSError as exc:
                blocker(key, str(p), f"unreadable: {exc}")
                continue
            entry = {"keys": [], "path": str(p), "bytes": size, "kind": "folder" if p.is_dir() else "file", "standard": _standard(effective, key, p)}
            by_path[ident] = entry
            plan.files.append(entry)
        entry = by_path[ident]
        if key not in entry["keys"]:
            entry["keys"].append(key)
        standard = _standard(effective, key, p)
        if entry["standard"] != standard:
            entry["standard"] = None
        plan._rewrites.append((loc, ("file", entry["path"])))
    plan.total_bytes = sum(d["bytes"] for d in plan.datasets if d.get("kind") != "hf_zip") + sum(
        f["bytes"] for f in plan.files)
    return plan


def apply(plan: SendPlan, choices: dict) -> dict:
    if plan.blockers:
        raise ValueError("Cannot apply a plan with blockers")
    result = copy.deepcopy(plan.config)
    def set_at(loc, value):
        obj = result
        for part in loc[:-1]:
            obj = obj[part]
        obj[loc[-1]] = value
    for change in plan.changes:
        set_at(change["path"], change["new"])
    for loc, target in plan._rewrites:
        if isinstance(target, tuple):
            path = target[1]
            entry = next(f for f in plan.files if f["path"] == path)
            choice = choices.get(path) or next((v for k, v in choices.items() if str(k).casefold() == path.casefold()), None)
            if not choice:
                choice = {"how": "standard"} if entry["standard"] else None
            if not choice or choice.get("how") not in ("upload", "bucket", "standard"):
                raise ValueError(f"Choose how to send {path}")
            if choice["how"] == "standard":
                if not entry["standard"]:
                    raise ValueError(f"No standard file for {path}")
                target = "auto" if loc[-1] in ("turbo_lora", "turbo_lora_2", "sample_lora", "training_adapter") else ""
            else:
                target = choice.get("remote", "")
                if not remote_ok(target):
                    raise ValueError(f"Invalid remote path for {path}")
        set_at(loc, target)
    return result
