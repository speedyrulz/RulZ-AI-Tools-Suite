"""Offline inventory and rewriting of a trainer config for a remote send."""
from __future__ import annotations

import copy
import importlib
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

PATH_KEYS = {"output_dir", "models_dir", "cache_dir", "dataset_dir", "reg_dir", "model_path",
             "transformer_file", "transformer_file_2", "text_encoder_file", "vae_file", "tokenizer_path",
             "sample_model_path", "turbo_lora", "turbo_lora_2", "sample_lora", "guidance_lora", "training_adapter", "resume_from",
             "finetune_resume", "resume_state", "nlf_model", "sam3_model", "soup_files", "noise_files", "face_refs",
             "body_refs", "sample_start_images", "sample_end_images", "sample_reference_images", "merge_loras"}
NOT_PATHS = {"save_state", "compile_model", "face_model", "fused_lora", "holdout_images", "holdout_percent",
             "training_maps_images", "selftrain_images", "nvfp4_fused_lora", "skip_unreadable_images"}
# the pictures a run reads (likeness references, the sample clips' first / last frames and reference pictures): sent as
# a dataset's files, the rest of the path settings as model files
_REFS = {"face_refs", "body_refs", "sample_start_images", "sample_end_images", "sample_reference_images"}
_MODELS = PATH_KEYS - {"output_dir", "models_dir", "cache_dir", "dataset_dir", "reg_dir"} - _REFS
# settings whose list items are rows ({"path", "strength", "expert"} for merge_loras): only the row's `path` names a
# file (rewritten in place; the rest of the row is kept), and such a file is the person's own, never a standard download
_ROWS = {"merge_loras": "path"}
_REPO_KEYS = {"model_path", "sample_model_path", "sam3_model"}
# settings whose list items each hold up to a few paths separated by ";" (one sample prompt's reference pictures,
# h3.reference.parse_reference_entry); an item is read by its index, so an empty one stays in place
_JOINED = {"sample_reference_images"}
# Wan 2.2 A14B's expert pair: the trainer refuses one of them empty, so neither is ever made "standard" alone
_PAIRED = {"transformer_file": "transformer_file_2", "transformer_file_2": "transformer_file"}
# the settings whose names tell the model family (TrainConfig.arch_name reads these two)
_FAMILY_NAMES = ("model_path", "transformer_file")
# settings whose "auto" also hangs on a variant told by the model's names (Turbo, Base: samples_on_distilled_model,
# samples_on_base_model, zimage_variant_resolved), the sampling model's included
_VARIANT_KEYS = {"turbo_lora", "turbo_lora_2", "sample_lora", "guidance_lora", "training_adapter"}
_VARIANT_NAMES = _FAMILY_NAMES + ("sample_model_path",)
# a model given as a Civitai / Hugging Face link (rulztrainer.modellink): not a path of this PC, so in neither PATH_KEYS
# nor NOT_PATHS (its name ends in none of the path suffixes). plan_send gives it a files entry of kind "link" (the
# instance downloads the file itself from a signed address) and apply turns it into the instance's transformer_file.
LINK_KEYS = ("transformer_link",)
LINK_FILE = {"transformer_link": "transformer_file"}  # the setting a link stands for
# what of a checked source goes into a plan, a send and the sent config (never a token, never a signed address)
LINK_SOURCE_KEYS = ("kind", "link", "name", "size", "sha256", "repo_id", "path", "commit", "version", "file", "model",
                    "base_model", "early_access")
# a LoRA that is in the user's Google Drive ("drive-lora:<uid>/<name>": rulztrainer.drivelib, which alone recognises it;
# docs/drive-to-rentals-contract.md, section 8): only to continue from, and only in the base settings. plan_send gives
# it a files entry of kind "link" too, and `links` holds what of it was checked (never a Drive file id).
DRIVE_LORA_KEY = "resume_from"
DRIVE_LORA_KEYS = ("store", "uid", "name", "sha256", "size")
DRIVE_LORA_LINE = "This LoRA is in Google Drive. Use Send to vast.ai, or download it to this PC first."


@dataclass
class SendPlan:
    datasets: list[dict] = field(default_factory=list)
    files: list[dict] = field(default_factory=list)
    changes: list[dict] = field(default_factory=list)
    blockers: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # why something goes another way than expected (shown as is)
    links: dict = field(default_factory=dict)  # {link as set: its checked source} of the links the plan used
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


def _app_module(name):
    """rulztrainer.<name> (the app's own folder on the path)."""
    app = str(Path(__file__).resolve().parents[2])
    if app not in sys.path:
        sys.path.insert(0, app)
    return importlib.import_module(f"rulztrainer.{name}")


def _zip_rows(module, root, digests=True):
    """The saved zip sources of one module (hfzip or drivezip); none when it or its file cannot be read."""
    try:
        return list(_app_module(module).list_sources(root, digests=digests))
    except Exception:  # noqa: BLE001
        return []


def drive_zips(datasets_root, digests=True) -> list[dict]:
    """The datasets of this datasets folder whose zip is in Google Drive (rulztrainer.drivezip.list_sources)."""
    return _zip_rows("drivezip", Path(datasets_root), digests)


def _hf_sources(datasets_root):
    """find(path) -> (source, folder) | None over the zip datasets of this datasets folder, those of Hugging Face and
    those of Google Drive (their row says store "drive"): which source holds the path is the module's
    source_containing's answer (the WebUI asks the same), the row is list_sources' (changed_here included). Never finds
    anything when a module or its file cannot be read (then every dataset goes the old way)."""
    root = Path(datasets_root)
    rows = {m: {src["name"]: (src, (root / src["name"]).resolve()) for src in _zip_rows(m, root)}
            for m in ("hfzip", "drivezip")}

    def find(p):
        for module, known in rows.items():
            try:
                src = _app_module(module).source_containing(str(p), root) if known else None
            except Exception:  # noqa: BLE001
                continue
            if src and src["name"] in known:
                return known[src["name"]]
        return None
    return find


def _modellink():
    """rulztrainer.modellink."""
    return _app_module("modellink")


def drive_loras(config: dict) -> list:
    """(location, key, text as set) of each value of the settings a run reads that names a LoRA in Google Drive
    (drivelib.parse_lora), wherever it stands: in the path settings, in the dataset paths, and in a race's rows."""
    parse = _app_module("drivelib").parse_lora
    out = []

    def walk(value, loc, key):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, loc + (k,), key)
        elif isinstance(value, (list, tuple)):
            for i, v in enumerate(value):
                walk(v, loc + (i,), key)
        elif isinstance(value, str):
            for piece in value.split(";") if key in _JOINED else [value]:
                if parse(piece) is not None:
                    out.append((loc, key, piece.strip()))
    for prefix, row in [((), config), *((("race_configs", i), row) for i, row in race_rows(config))]:
        for key in sorted(PATH_KEYS | {"datasets"}):
            walk(row.get(key), prefix + (key,), key)
    return out


def config_links(config: dict) -> list:
    """(location, key, link text as set, effective config) of each model link a run of this config reads: the base
    config's, and in a race each row's own (a race refuses a row that changes the model; plan_send says so)."""
    out = []
    for key in LINK_KEYS:
        value = config.get(key)
        if isinstance(value, str) and value.strip():
            out.append(((key,), key, value.strip(), config))
    for i, row in race_rows(config):
        for key in LINK_KEYS:
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                out.append((("race_configs", i, key), key, value.strip(), {**config, **row}))
    return out


def check_links(config: dict, check=None) -> dict:
    """{link as set: checked source} for every model link of the config (config_links), asked on this PC with its
    tokens (network: modellink.check_for_config, which also holds the Civitai file's base model against the run's
    family). A link that cannot be used maps to {"error": <readable, scrubbed message>}."""
    out = {}
    for _loc, _key, link, effective in config_links(config):
        if link in out:
            continue
        try:
            ml = _modellink()
            source = (check or ml.check_for_config)(effective)
            out[link] = {k: source[k] for k in LINK_SOURCE_KEYS if k in source}
        except ValueError as e:
            try:
                text = _modellink().scrub(e)
            except Exception:  # noqa: BLE001
                text = "the link could not be checked"
            out[link] = {"error": text}
        except Exception as e:  # noqa: BLE001  (the module could not be loaded, say)
            out[link] = {"error": f"the link could not be checked ({type(e).__name__})"}
    return out


def link_dest(source: dict) -> str:
    """Where a linked file lands on the instance: models/sent/<sha256[:12]>/<its clean name> (as an uploaded file)."""
    sha = str(source.get("sha256") or "").lower()
    name = re.sub(r"[^A-Za-z0-9._+-]+", "_", str(source.get("name") or "")).lstrip(".")[:120]
    return f"models/sent/{sha[:12]}/{name}" if re.fullmatch(r"[0-9a-f]{64}", sha) and name else ""


def network_text(value) -> bool:
    """rulz_fleet.network_path's rule (kept here: this module does not load the fleet): a Windows network or device
    path, told by its text alone after the surrounding spaces (\\\\host\\share\\x, //host/share/x, \\\\?\\...,
    \\\\.\\...)."""
    if not isinstance(value, str):
        return False
    text = value.strip()
    return len(text) >= 2 and text[0] in "\\/" and text[1] in "\\/"


def _without_network(value, joined: bool = False):
    """value with every network path in it (a text, or one inside a list or a row) replaced by "". joined: the value
    of a _JOINED setting, whose texts are items of several paths separated by ";": each piece is judged on its own."""
    if isinstance(value, str):
        if joined and ";" in value:
            return ";".join("" if network_text(piece) else piece for piece in value.split(";"))
        return "" if network_text(value) else value
    if isinstance(value, list):
        return [_without_network(v, joined) for v in value]
    if isinstance(value, dict):
        return {k: _without_network(v, k in _JOINED) for k, v in value.items()}
    return value


def _standard(config, key, path, lexical=False):
    """Ask the trainer's own download planner, with this setting reset to its default. Wan 2.2 A14B's experts go as a
    pair: one of them is the standard file only when the other is its standard partner too (both reset; the trainer
    refuses a pair with one of them empty). lexical: the config came from an instance (Fleet.plan "refuse"), so no
    file it names is looked at on this computer: the model family is told by the names (never a file's header), and an
    Anima run with a sampling model set has no standard file (the planner would look that model up). In any mode a
    network path is never handed to the planner; a network model_path or transformer_file still tells the family by
    its name (a local transformer file's header first, outside lexical), and none when no name tells one. A setting
    whose auto hangs on the model's variant (_VARIANT_KEYS) has no standard file while a network model_path,
    transformer_file or sample_model_path is set. A merge LoRA (_ROWS) is the person's own file: never a standard
    download."""
    if key in _ROWS:
        return None
    try:
        from rulztrainer.config import TrainConfig, family_named_in
        from rulztrainer.comfy_files import planned_downloads
        fields = TrainConfig.__dataclass_fields__
        written = {k: v for k, v in config.items() if k in fields}  # (as written: a network path read as a name only)
        written[key] = "auto" if key in _VARIANT_KEYS else ""
        partner = _PAIRED.get(key)
        partner_value = config.get(partner) if partner in fields else None  # (its name only is compared below)
        if partner_value:
            written[partner] = ""
        if key in _VARIANT_KEYS and any(network_text(written.get(k)) for k in _VARIANT_NAMES):
            # the planner never sees a network model's name, so it cannot tell a Turbo or Base model by it: never
            # judged standard on a guessed variant (the file goes up as the person's own)
            return None
        # (a network path is never handed to the planner, in any mode: it stats transformer_file to tell the family
        # and sample_model_path for Anima, which on Windows reaches the host over SMB)
        values = {k: _without_network(v, k in _JOINED) for k, v in written.items()}
        arch = values.get("model_arch")
        # a network model file still tells the family by its name: model_path and transformer_file are the names
        # arch_name reads, so taking one of them out would plan the fallback family's files
        lost = any(network_text(written.get(k)) for k in _FAMILY_NAMES)
        if (lexical or lost) and not (isinstance(arch, str) and arch and arch != "auto"):  # (JSON: false, 0, [], {})
            family = None
            if not lexical:  # the person's own local transformer file names its family first, as guess_arch_name does
                cfg = TrainConfig(**values)
                if cfg.model_source == "files" and cfg.transformer_file:
                    from rulztrainer.archs import arch_from_transformer_file
                    family = arch_from_transformer_file(cfg.transformer_file)
            # by the names as written (family_named_in reads no file; guess_arch_name would read transformer_file's
            # header, and a network path is never looked up)
            family = family or family_named_in(" ".join([written.get("model_path") or "",
                                                         written.get("transformer_file") or ""]))
            if family is None:
                if lost:
                    return None  # (no name tells the family: never a guessed family's standard file)
                family = "moss_image"  # (arch_name's own fallback)
            values["model_arch"] = family
        if lexical and values.get("model_arch") == "anima" and values.get("sample_model_path"):
            return None
        planned = planned_downloads(TrainConfig(**values))

        def named(field_name, name):
            return next(((repo, filename) for fn, repo, filename in planned
                         if fn == field_name and Path(filename).name.casefold() == name.casefold()), None)

        hit = named(key, path.name)
        if hit is None:
            return None
        if (partner_value and any(fn == partner for fn, _, _ in planned)
                and named(partner, PurePosixPath(str(partner_value).replace("\\", "/")).name) is None):
            return None  # (the other expert is a file of its own: neither is cleared)
        return {"repo": hit[0], "file": hit[1], "bytes": None}
    except (ImportError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


def _standard_of(effectives, key, path, lexical=False):
    """_standard's answer when every effective config that reads the setting gives the same one, else None."""
    answers = [_standard(e, key, path, lexical) for e in effectives]
    return answers[0] if answers and all(a == answers[0] for a in answers) else None


def _unused(effective):
    """The model keys a run with this effective config does not read (those of the other model_source)."""
    return {"model_path"} if effective.get("model_source", "files") == "files" else {
        "transformer_file", "transformer_file_2", "text_encoder_file", "vae_file", "tokenizer_path"}


def racing(effective) -> bool:
    """Whether a run with this effective config is a configuration race: only then does it read its race_configs rows
    (the trainer: rows = cfg.race_configs if cfg.race else []; a relay, race_follow, is a race with race on too)."""
    value = effective.get("race", False)
    if isinstance(value, str):
        return value.strip().lower() in ("true", "on", "yes", "1")
    return bool(value)


def race_rows(config, overrides=None) -> list:
    """(index, row) of the race_configs rows a run reads: none unless it is a race (racing: the config with the
    overrides over it)."""
    if not racing({**config, **(overrides or {})}):
        return []
    return [(i, row) for i, row in enumerate(config.get("race_configs") or []) if isinstance(row, dict)]


def base_reading(config, overrides=None) -> dict:
    """{key: (effective configs, owners)} for each model or reference key of the base config that a run reads. When
    the base's effective config (config with the overrides over it) reads it: ([that], {"base"}). Else the race rows
    that read the base's value (a row that switches model_source and does not set the key itself): (their merged
    configs, {their indexes}), so a standard file is told by a config that reads it, and a split race's part without
    those rows does not take the file along. A key no run reads is left out."""
    base = {**config, **(overrides or {})}
    rows = race_rows(config, overrides)
    out = {}
    for key in _REFS | _MODELS:
        if key not in _unused(base):
            out[key] = ([base], {"base"})
            continue
        readers = [(i, merged) for i, row in rows if key not in row
                   for merged in [{**base, **row}] if key not in _unused(merged)]
        if readers:
            out[key] = ([merged for _, merged in readers], {i for i, _ in readers})
    return out


def _file_settings(row, prefix=(), effective=None, unused=None, skip=()):
    """(location, key, value, effective config) of each file setting of one settings row that the run reads: the
    model files and the reference files (_MODELS | _REFS), a list setting item by item (location ends in the index),
    an item of several paths (_JOINED, separated by ";") path by path (the location then ends in the path's place in
    the item), a row item (_ROWS, merge_loras) by its path (the location then ends in "path"; an item that is not a
    row with a text path is left out), empty values and "auto" / "none" left out. The keys the run does not read for
    its model_source are skipped (`unused`, else the effective config's own), and so are the keys in `skip`."""
    effective = effective or row
    unused = _unused(effective) if unused is None else unused
    for key in sorted((_REFS | _MODELS) - unused - set(skip)):  # (the other model source's files are not read by the run)
        if key not in row:
            continue
        value = row[key]
        for index, val in enumerate(value if isinstance(value, list) else [value]):
            at = prefix + (key,) + ((index,) if isinstance(value, list) else ())
            if key in _ROWS:
                if not isinstance(val, dict) or not isinstance(val.get(_ROWS[key]), str):
                    continue
                at, val = at + (_ROWS[key],), val[_ROWS[key]]
            if key in _JOINED and isinstance(val, str):
                for place, text in enumerate(val.split(";")):
                    text = text.strip()
                    if text and text not in ("auto", "none"):
                        yield at + (place,), key, text, effective
                continue
            if not val or val in ("auto", "none"):
                continue
            yield at, key, val, effective


def set_at(config, loc, value) -> None:
    """Put value at a location of local_files / plan_send in a config: a list item by its index, and one path of an
    item of several (_JOINED, separated by ";") by its place in that item (the others stay as they are)."""
    obj = config
    for n, part in enumerate(loc[:-1]):
        inner = obj[part]
        if isinstance(inner, str) and n == len(loc) - 2:
            pieces = inner.split(";")
            pieces[loc[-1]] = value
            obj[part] = ";".join(pieces)
            return
        obj = inner
    obj[loc[-1]] = value


def local_files(config: dict, overrides: dict | None = None) -> list:
    """Every file setting of a config and, in a race, of each of its race_configs rows, as plan_send walks them: a list
    of (location, key, value, effective config) with the location a tuple into the config (("race_configs", 1,
    "sample_lora"), ("soup_files", 0)) and the effective config the row merged over the config (and over overrides,
    the KEY=VALUE changes put over the base config on the instance). A base key is left out when no run reads it (the
    base's and every row's model_source say so) or when overrides replace it; one read only by race rows comes with
    the first such row's merged config (base_reading)."""
    overrides = overrides or {}
    base = {**config, **overrides}
    reading = base_reading(config, overrides)
    found = [(loc, key, val, reading[key][0][0]) for loc, key, val, _ in
             _file_settings(config, (), base, (_REFS | _MODELS) - set(reading), overrides)]
    for i, row in race_rows(config, overrides):
        found += _file_settings(row, ("race_configs", i), {**base, **row})
    return found


_SECOND_GPU = ("probe_async", "sample_async", "maps_async", "sweep_async")  # rendered on a second GPU while one trains


def plan_send(config: dict, root: Path, gpus: int = 1, datasets_root: Path | None = None,
              links: dict | None = None, drive: bool = True) -> SendPlan:
    """datasets_root: where the WebUI keeps its datasets and the Hugging Face zip sources (default root/datasets). A
    dataset folder that came from a source (or whose zip is in Google Drive) goes as kind "hf_zip" (the instance
    downloads the zip; nothing uploads), even when the folder is not on this PC, unless its files changed here since it
    was unpacked: then it is uploaded as a folder and plan.notes says why. Its source carries "cache" ({path, sha256,
    size, commit}) when a dataset cache was saved for it, and the entry "save_cache": True (with "protected": whether
    the zip has a password here) when the source saves one (contract section 13); they are left out otherwise. A zip in
    Google Drive has source["store"] "drive" and the file's uid, always says "protected", and is a blocker when it is
    encrypted and its password is not on this PC (docs/drive-to-rentals-contract.md, sections 6 and 13).

    links: {link as set: checked source or {"error": text}} (check_links: the network is asked there, once, never
    here). A model link (transformer_link) becomes one files entry of kind "link" {"keys", "path": <pinned link>,
    "name", "bytes", "kind": "link", "standard": None, "source", "dest"}: the instance downloads it (nothing uploads,
    total_bytes counts it 0); apply sets transformer_file to its dest and clears the link. A link not in `links`, one
    whose check failed, one the offline rules refuse (modellink.link_problem) and one in a race row are blockers.
    A LoRA in Google Drive to continue from (DRIVE_LORA_KEY) goes the same way: `links` has what was checked of it under
    the setting's own text, and its entry's "path" is that text.

    drive: False for what cannot fetch from the user's Google Drive (Colab, a workflow): a dataset whose zip is there is
    the plain folder on this PC, a blocker without it, and a LoRA in Google Drive is a blocker."""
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
        if src.get("store") == "drive" and not drive:
            return None
        if src["changed_here"]:
            if src["name"] not in noted:
                noted.add(src["name"])
                plan.notes.append(f"{src['name']}: its files changed on this PC since " +
                                  ("its zip was saved in Google Drive, so the folder is uploaded from this PC instead."
                                   if src.get("store") == "drive" else
                                   "the zip was unpacked, so the folder is uploaded instead of downloaded from Hugging "
                                   "Face."))
            return None
        return src, folder

    def missing(p, reason):
        """Why p is not there: that its dataset is only in Google Drive, else `reason`."""
        found = None if drive else find_hf(p)
        if found is not None and found[0].get("store") == "drive" and not found[1].is_dir():
            return (f"the zip of {found[0]['name']} is in Google Drive and its folder is not on this PC. Use Send to "
                    "vast.ai")
        return reason

    def location(value):
        p = Path(value).expanduser()
        return (p if p.is_absolute() else root / p).resolve()

    def blocker(key, value, reason):
        plan.blockers.append({"key": key, "path": value, "reason": reason})

    in_drive = {value for _, _, value in drive_loras(config)}  # (asked before anything is looked for as a file)
    reading = base_reading(config)  # a base key read only by race rows: told standard by their configs
    base_unused = (_REFS | _MODELS) - set(reading)

    def gather(row, prefix=(), effective=None):
        effective = effective or row
        def dataset(value, loc, required=False):
            if not value:
                if required:
                    blocker("dataset_dir", value, "empty path")
                return
            if value.strip() in in_drive:
                return
            p = location(value)
            hf = hf_of(p)
            if hf is not None:
                hf_requests.append((p, loc, hf))
                return
            if not p.is_dir():
                blocker(str(loc[-1]), value, missing(p, "missing dataset folder"))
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
            if isinstance(val, str) and val.strip() in in_drive:
                continue
            readers = [effective] if prefix else reading[key][0]
            p = location(val)
            if not p.exists():
                hf = hf_of(p) if key in _REFS else None
                if hf is not None:  # inside a zip dataset that is not on this PC
                    hf_refs.append((p, loc, key, readers, hf))
                    continue
                if key in _REPO_KEYS and not _absolute(val) and _repo(val):
                    continue
                blocker(key, val, missing(p, "missing merge LoRA file" if key == "merge_loras" else
                                          "missing file or folder"))
                continue
            (references if key in _REFS else model_requests).append((p, loc, key, readers))
        for key, new in (("output_dir", "output"), ("models_dir", "models")):
            if key in row and row[key] != new:
                plan.changes.append({"key": key, "path": list(prefix + (key,)), "old": row[key], "new": new, "reason": "instance folder"})
        if row.get("cache_dir") and _absolute(row["cache_dir"]):
            plan.changes.append({"key": "cache_dir", "path": list(prefix + ("cache_dir",)), "old": row["cache_dir"], "new": "", "reason": "local cache"})
        if gpus <= 1 and row.get("multi_gpu") not in (None, "off", False):
            plan.changes.append({"key": "multi_gpu", "path": list(prefix + ("multi_gpu",)), "old": row["multi_gpu"], "new": "off", "reason": "one GPU"})
        # The training device set to the CPU (a PC with no GPU, or one hidden from the app), or left empty (settings that
        # name a GPU, loaded on such a PC), trains on the instance's GPU: a rented GPU is never meant to sit idle, and
        # training without a device ends at once. The helper devices (text encoder, probes) may stay on the CPU.
        if "device" in row and str("" if row["device"] is None else row["device"]).strip().lower() in ("", "cpu"):
            plan.changes.append({"key": "device", "path": list(prefix + ("device",)), "old": row["device"], "new": "cuda:0",
                                 "reason": "the instance trains on its GPU"})
        # a run on several GPUs keeps one GPU per device: one that is not there takes a GPU the run does not name yet
        there = {}  # GPU number as set -> on the instance
        multi = effective.get("multi_gpu") not in (None, "off", False)
        second = not multi and any(effective.get(k) for k in _SECOND_GPU)  # (one GPU trains, another renders the probes)
        if gpus > 1 and (multi or second):
            uses = ("devices",) if multi else ("device", "probe_device" if effective.get("probe_device") else "devices")
            named = [int(n or 0) for k in uses for n in re.findall(r"cuda(?::(\d+))?", str(effective.get(k) or ""))]
            if second and "cuda" not in str(effective.get("device") or ""):  # (not given, or the CPU: it trains on cuda:0)
                named.insert(0, 0)
            free = [n for n in range(gpus) if n not in named]
            there = {n: free.pop(0) for n in dict.fromkeys(named) if n >= gpus and free}
        for key in ("device", "devices", "text_encoder_device", "body_device", "probe_device", "split_plan"):
            if isinstance(row.get(key), str):
                moved = there if second or key in ("devices", "split_plan") else {}
                new = re.sub(r"cuda:(\d+)", lambda m: f"cuda:{moved.get(int(m.group(1)), 0)}"
                             if int(m.group(1)) >= max(1, gpus) else m.group(0), row[key])
                if key == "devices" and gpus > 1 and new != row[key]:  # more devices than GPUs: each GPU once
                    new = ",".join(dict.fromkeys(d.strip() for d in new.replace(";", ",").split(",") if d.strip()))
                if new != row[key]:
                    plan.changes.append({"key": key, "path": list(prefix + (key,)), "old": row[key], "new": new, "reason": "GPU unavailable"})

    gather(config)
    for i, row in race_rows(config):
        gather(row, ("race_configs", i), {**config, **row})
    _plan_links(plan, config, links or {}, blocker)
    if drive:
        _plan_drive_loras(plan, config, links or {}, blocker)
    else:
        for _loc, key, value in drive_loras(config):
            blocker(key, _app_module("drivelib").parse_lora(value)[1], DRIVE_LORA_LINE.rstrip("."))
    # Parents precede children so an inner dataset is sent only once.
    dataset_requests.sort(key=lambda item: len(item[0].parts))
    used = set()
    hf_folders = []  # (entry, the folder it has or would have here)

    def hf_entry(src, folder, key, p):
        """The plan's hf_zip entry of that source (made once), or None after a blocker (not checked yet)."""
        entry = next((e for e, f in hf_folders if e["name"] == src["name"]), None)
        if entry is None and src.get("store") == "drive":
            entry = _drive_zip_entry(src, folder, lambda reason: blocker(key, src["name"], reason))
            if entry is None:
                return None
            used.add(src["name"].casefold())
            hf_folders.append((entry, folder))
            plan.datasets.append(entry)
        if entry is None:
            if not (src.get("sha256") and src.get("commit") and src.get("size")):
                blocker(key, str(p), "Hugging Face zip not checked yet (check it in the dataset list)")
                return None
            entry = {"path": str(folder) if folder.is_dir() else "", "name": src["name"], "kind": "hf_zip",
                     "files": 0, "bytes": int(src["size"]),
                     "source": {k: src[k] for k in ("repo_type", "repo_id", "path", "commit", "sha256", "size")}}
            cache = src.get("cache")  # a saved dataset cache (contract section 13): put back on the instance
            if isinstance(cache, dict) and all(cache.get(k) for k in ("path", "sha256", "size", "commit")):
                entry["source"]["cache"] = {k: cache[k] for k in ("path", "sha256", "size", "commit")}
            if src.get("save_cache"):  # and saved after the run (the send's "cache" step)
                entry["save_cache"] = True
                entry["protected"] = bool(src.get("has_password"))  # its pack is never uploaded unencrypted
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
            place = "Google Drive" if src.get("store") == "drive" else "Hugging Face"
            plan.notes.append(f"{src['name']}: holds reference files of this run ({key}), so the instance downloads "
                              f"that zip from {place} too.")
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
    for p, loc, key, readers in model_requests:
        ident = _identity(p)
        if ident not in by_path:
            try:
                _, size = _inventory(p)
            except OSError as exc:
                blocker(key, str(p), f"unreadable: {exc}")
                continue
            entry = {"keys": [], "path": str(p), "bytes": size, "kind": "folder" if p.is_dir() else "file", "standard": _standard_of(readers, key, p)}
            by_path[ident] = entry
            plan.files.append(entry)
        entry = by_path[ident]
        if key not in entry["keys"]:
            entry["keys"].append(key)
        standard = _standard_of(readers, key, p)
        if entry["standard"] != standard:
            entry["standard"] = None
        plan._rewrites.append((loc, ("file", entry["path"])))
    plan.total_bytes = sum(d["bytes"] for d in plan.datasets if d.get("kind") != "hf_zip") + sum(
        f["bytes"] for f in plan.files if f.get("kind") != "link")
    return plan


def _plan_links(plan: SendPlan, config: dict, links: dict, blocker) -> None:
    """plan_send's model links: a files entry of kind "link" per checked source, or a blocker."""
    for loc, key, link, effective in config_links(config):
        if loc[0] == "race_configs":
            blocker(key, "", "a race configuration cannot change the model: set the model link in the base settings")
            continue
        try:
            problem = _modellink().link_problem(effective)
        except Exception as e:  # noqa: BLE001
            problem = f"the model link could not be read ({type(e).__name__})"
        if problem:
            blocker(key, "", problem)
            continue
        source = links.get(link)
        if not isinstance(source, dict):
            blocker(key, "", "model link not checked yet")
            continue
        if source.get("error"):
            blocker(key, "", f"model link: {source['error']}")
            continue
        dest = link_dest(source)
        if not remote_ok(dest) or not isinstance(source.get("size"), int) or source["size"] <= 0:
            blocker(key, "", "model link: its check gave no usable file name, size or sha256")
            continue
        clean = {k: source[k] for k in LINK_SOURCE_KEYS if k in source}
        plan.links[link] = clean
        entry = next((f for f in plan.files if f.get("kind") == "link" and f["dest"] == dest), None)
        if entry is None:
            entry = {"keys": [key], "path": clean["link"], "name": clean["name"], "bytes": clean["size"],
                     "kind": "link", "standard": None, "source": clean, "dest": dest}
            plan.files.append(entry)
        plan._rewrites.append((loc[:-1] + (LINK_FILE[key],), dest))
        plan._rewrites.append((loc, ""))


def _drive_zip_entry(src: dict, folder: Path, blocker) -> dict | None:
    """The hf_zip entry of a dataset whose zip is in Google Drive, or None after a blocker."""
    if not (src.get("sha256") and src.get("uid") and src.get("size")):
        blocker("Google Drive zip not complete: save the dataset to Google Drive again")
        return None
    if src.get("missing_password") or (src.get("encrypted") and not src.get("has_password")):
        blocker("the password of its zip in Google Drive is not on this PC: enter it on the dataset's page")
        return None
    source = {"store": "drive", "repo_type": "drive", "repo_id": "", "path": src["path"], "commit": "",
              "uid": src["uid"], "sha256": src["sha256"], "size": int(src["size"]),
              "encrypted": bool(src.get("encrypted"))}
    cache = src.get("cache")
    if isinstance(cache, dict) and all(cache.get(k) for k in ("uid", "sha256", "size")):
        source["cache"] = {"store": "drive", "uid": cache["uid"], "sha256": cache["sha256"], "size": int(cache["size"]),
                           "path": cache.get("path") or _app_module("hfzip").cache_path_for(src)}
    return {"path": str(folder) if folder.is_dir() else "", "name": src["name"], "kind": "hf_zip", "files": 0,
            "bytes": int(src["size"]), "source": source,
            "protected": bool(src.get("encrypted") or src.get("has_password")),  # its cache is never packed openly
            **({"save_cache": True} if src.get("save_cache") else {})}


def _plan_drive_loras(plan: SendPlan, config: dict, links: dict, blocker) -> None:
    """plan_send's LoRAs in Google Drive: a files entry of kind "link" for the one to continue from, else a blocker."""
    lib = _app_module("drivelib")
    for loc, key, value in drive_loras(config):
        uid, name = lib.parse_lora(value)
        if loc[0] == "race_configs":
            blocker(key, name, "a race configuration cannot take a LoRA from Google Drive: set it in the base settings")
            continue
        if loc != (DRIVE_LORA_KEY,):
            blocker(key, name, "a LoRA in Google Drive can only be continued from (resume_from). Download it to this "
                               "PC to use it here")
            continue
        if _expert_file(name):
            blocker(key, name, PAIR_IN_DRIVE)
            continue
        source = links.get(value)
        if not isinstance(source, dict):
            blocker(key, name, "LoRA in Google Drive not checked yet")
            continue
        if source.get("error"):
            blocker(key, name, f"LoRA in Google Drive: {source['error']}")
            continue
        clean = {k: source.get(k) for k in DRIVE_LORA_KEYS}
        dest = link_dest(clean)
        if (clean["store"] != "drive" or clean["uid"] != uid or not remote_ok(dest) or clean["sha256"][:16] != uid
                or type(clean["size"]) is not int or clean["size"] <= 0):
            blocker(key, name, "LoRA in Google Drive: its check gave no usable file name, size or sha256")
            continue
        if _expert_file(clean["name"]):
            blocker(key, name, PAIR_IN_DRIVE)
            continue
        plan.links[value] = clean
        plan.files.append({"keys": [key], "path": value, "name": clean["name"], "bytes": clean["size"], "kind": "link",
                           "standard": None, "source": clean, "dest": dest})
        plan._rewrites.append((loc, dest))


PAIR_IN_DRIVE = ("one file of a high / low noise pair: a pair cannot be continued from Google Drive yet. Download both "
                 "files to this PC")


def _expert_file(name: str) -> bool:
    return _app_module("ckptnames").split_expert(PurePosixPath(name).stem)[1] is not None


def apply(plan: SendPlan, choices: dict) -> dict:
    if plan.blockers:
        raise ValueError("Cannot apply a plan with blockers")
    result = copy.deepcopy(plan.config)
    for change in plan.changes:
        set_at(result, change["path"], change["new"])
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
                target = "auto" if loc[-1] in ("turbo_lora", "turbo_lora_2", "sample_lora", "guidance_lora",
                                                "training_adapter") else ""
            else:
                target = choice.get("remote", "")
                if not remote_ok(target):
                    raise ValueError(f"Invalid remote path for {path}")
        set_at(result, loc, target)
    return result
