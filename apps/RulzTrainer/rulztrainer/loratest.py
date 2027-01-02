"""LoRA test: render finished LoRAs of one base model side by side, across strengths, prompts and seeds, and score every
picture on the trainer's likeness scale.

    python -m rulztrainer.loratest new --spec <file>      validate a spec, make output/_tests/<test_id>/, print the id
    python -m rulztrainer.loratest run <test_dir>         render, score and write results.json (the process owns the GPUs)
    python -m rulztrainer.loratest list                   one JSON line per test folder

The rules (spec, refusals, status.json, results.json) are in docs/lora-test-contract.md, sections 1 to 4. This module is
the run side: the WebUI tab, the exports and the vast.ai agent only read and write the files it describes.

Why it is built this way:
- Refusals come first and need no GPU: a spec is checked in full (files, base model, sizes) before anything loads, and a
  refused test says why in status.json, so the tab and the instance agent can show the reason.
- Heavy imports (torch, the Renderer, the scorers) happen inside the functions that need them, so `new`, `list` and the
  validation import fast on a machine without a GPU, and the tests run on fakes.
- Everything that touches a GPU or a model is reached through `Hooks` (the runner, the prompt cache, the soup, the
  scorer). The defaults are the real code; the tests replace them with fakes and run the whole `run` flow.
- One strength path: `lora.set_multiplier` on the Renderer's own slots (never the sampling LoRAs), which is exactly
  neutral at 1.0, so a strength 1.0 picture is the probes' picture. Two or more GPUs go through renderpool, whose
  workers take only a LoRA state (not a multiplier), so there the strength is baked into the state's scale (see
  payload_from_file).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import re
import secrets
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from . import atomic, nora, promptcheck, testmeasures

log = logging.getLogger("rulztrainer")

INSTALL_DIR = Path(__file__).resolve().parent.parent  # the folder holding webui.py
TESTS_SUBDIR = Path("output") / "_tests"
SPEC_VERSION = 1
RESULTS_VERSION = 1
MAX_CELLS = 2000
STRENGTH_RANGE = (0.0, 2.0)
MAX_COMPANIONS = 4  # "Also load": other LoRAs at fixed strengths, on in every picture of the test
STATUS_EVERY = 5.0  # seconds: status.json is rewritten at least this often while the run is going
FINAL_STATES = ("refused", "done", "stopped", "failed")
KINDS = ("face", "body", "both")
TEST_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
DEVICE_RE = re.compile(r"^cuda:\d+$")

# What two contestants must share so that one Renderer serves the whole test (contract section 2, "Refusals"):
# the base model, how it is loaded and the kind of LoRA.
BASE_KEYS = ("model_arch", "model_source", "model_path", "transformer_file", "transformer_quant", "model_file_quant",
             "sample_model_path", "sample_model_quant", "network_type", "dora")
# ... and the shape of the LoRA slots the Renderer injects once from the first contestant's config: a file of another
# rank or layer set would not load into them (lora.load_lora_weights raises on a rank mismatch), so that is refused
# up front as well. Not in the contract's list: reported to the orchestrator.
LAYOUT_KEYS = ("lora_targets", "lora_blocks", "lora_rank", "lokr_factor", "oft_block_size", "boft_stages")
# the settings that decide which likeness scale a run's pictures were scored on (comfyui/rulztrainer_likeness/README.md)
SCALE_KEYS = (("face_model", "buffalo_l"), ("body_score", "appearance"), ("face_gold", "auto"))


class SpecError(ValueError):
    """A spec the run refuses; the message is the reason that goes into status.json (it names the file or field)."""


MERGED_KEY = "rulztrainer_merged_loras"  # lora_merge.META_KEY (not imported here: it brings torch in)


def merge_rows(cfg: dict, what: str) -> list[tuple[str, str, float, str]]:
    """(path, file name, strength, expert) of a run config's merge_loras rows (the LoRAs merged into its base model
    as it loads; lora_merge.rows reads them the same way), rows without a path left out."""
    raw = cfg.get("merge_loras") or []
    if not isinstance(raw, list):
        raise SpecError(f"{what}: merge_loras is not a list of {{path, strength, expert}} rows")
    out = []
    for r in raw:
        if not isinstance(r, dict):
            raise SpecError(f"{what}: a merge_loras row is not a {{path, strength, expert}} mapping: {r!r}")
        path = str(r.get("path") or "").strip()
        if not path:
            continue
        try:
            strength = 1.0 if r.get("strength") in (None, "") else float(r["strength"])
        except (TypeError, ValueError):
            raise SpecError(f"{what}: merge_loras strength {r.get('strength')!r} is not a number") from None
        out.append((path, re.split(r"[\\/]", path)[-1], strength, str(r.get("expert") or "both").strip().lower()))
    return out


def merge_text(sig) -> str:
    """[(name, strength, expert)] as "a.safetensors x0.8, b.safetensors x1 (high)", or "none"."""
    return ", ".join(f"{n} x{s:g}" + (f" ({e})" if e != "both" else "") for n, s, e in sig) or "none"


def recorded_merges(path: Path) -> list[tuple[str, float, str]] | None:
    """[(name, strength, expert)] of the LoRAs a saved file says were merged into its base model (its
    rulztrainer_merged_loras), [] when it names none, None when its header cannot be read."""
    from safetensors import safe_open

    try:
        with safe_open(str(path), framework="pt") as f:
            raw = (f.metadata() or {}).get(MERGED_KEY)
        data = json.loads(raw) if raw else []
    except Exception:  # noqa: BLE001 - not readable here: the run reports it when it loads
        return None
    if not isinstance(data, list):
        return None
    out = []
    for e in data:
        if isinstance(e, dict):
            try:
                out.append((str(e.get("name") or "?"), float(e.get("strength", 1.0)), str(e.get("expert") or "both")))
            except (TypeError, ValueError):
                return None
    return out


# ---------------------------------------------------------------- small helpers


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_test_id(now: datetime | None = None) -> str:
    """t + UTC YYYYMMDD-HHMMSS + - + 4 lowercase hex characters (t20261122-153012-a3f9)."""
    now = now or datetime.now(timezone.utc)
    return f"t{now.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"


def tests_root(base: Path | None = None) -> Path:
    return Path(base or INSTALL_DIR) / TESTS_SUBDIR


def write_json(path: Path, data) -> None:
    """The file whole or not at all (atomic.py); readers poll status.json while it is being rewritten."""
    with atomic.writing(path) as tmp:
        Path(tmp).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


SLIM_SETTLE_NS = 100_000_000  # a file changed less than this ago may change again within the clock's tick, unseen
SLIM_KEPT = 2000  # rows held (a row is a few values)
STATUS_KEYS = ("state", "pid", "pid_created")  # what effective_state reads of a status.json
SPEC_KEYS = ("name", "created")  # what a list of tests shows of a spec.json
_slim_rows: dict[str, tuple[tuple, dict]] = {}  # file -> ((mtime_ns, size, keys), their values), oldest first
_slim_lock = threading.Lock()


def read_json_slim(path, keys, max_bytes: int | None = None) -> tuple[object, os.stat_result]:
    """(`keys` of the JSON file `path`, its os.stat) as read_json would give them, raising what it raises (OSError,
    ValueError; ValueError too above `max_bytes`). The file is parsed once per change: a row is kept by the file's
    (mtime_ns, size) once that stamp is older than SLIM_SETTLE_NS (a rewrite after it shows in the stamp) and the file
    did not change while it was read. The dict is shared: read it, never change it. A JSON value that is not an
    object comes back as it is, unkept; so does a row holding a list or an object."""
    key = os.fspath(path)
    st = os.stat(key)
    if max_bytes is not None and st.st_size > max_bytes:
        raise ValueError(f"{key}: larger than {max_bytes} bytes")
    stamp = (st.st_mtime_ns, st.st_size)
    mark = (*stamp, tuple(keys))  # (a row made for other keys is not this one)
    with _slim_lock:
        held = _slim_rows.pop(key, None)
        if held is not None and held[0] == mark:
            _slim_rows[key] = held
            return held[1], st
    data = read_json(key)
    if not isinstance(data, dict):
        return data, st
    row = {k: data[k] for k in keys if k in data}
    if time.time_ns() - stamp[0] > SLIM_SETTLE_NS and not any(isinstance(v, (dict, list)) for v in row.values()):
        try:
            after = os.stat(key)
        except OSError:
            return row, st
        if (after.st_mtime_ns, after.st_size) == stamp:  # (unchanged while it was read)
            with _slim_lock:
                _slim_rows[key] = (mark, row)
                while len(_slim_rows) > SLIM_KEPT:
                    del _slim_rows[next(iter(_slim_rows))]
    return row, st


def forget_slim_rows(root: Path, kept: set[str]) -> None:
    """Drop the rows of test folders under `root` that are not in `kept` (a test that was deleted)."""
    prefix = os.path.join(os.fspath(root), "")
    with _slim_lock:
        for key in [k for k in _slim_rows if k.startswith(prefix) and k[len(prefix):].split(os.sep, 1)[0] not in kept]:
            del _slim_rows[key]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


PID_CREATED_TOLERANCE = 1.0  # seconds between a recorded process start and psutil's create_time
QUEUED_START_GAP = 120.0  # seconds a queued status without a pid may be old before it counts as failed


def pid_alive(pid, created=None) -> bool:
    """Whether the process `pid` runs. With `created` (its start time as psutil's create_time, which the vast agent
    records as pid_created) a process that has the pid but started at another time is a reused pid: not the run.
    Without psutil on Windows it cannot be told (os.kill(pid, 0) would terminate the process there), so it counts as
    alive."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        import psutil

        if not psutil.pid_exists(pid):
            return False
        if isinstance(created, (int, float)) and not isinstance(created, bool):
            try:
                return abs(psutil.Process(pid).create_time() - float(created)) <= PID_CREATED_TOLERANCE
            except psutil.Error:
                return False
        return True
    except ImportError:
        if sys.platform == "win32":
            return True
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True
        return True


def effective_state(status: dict, age: float | None = None) -> str:
    """The state readers show: a pid that no longer runs (or is another process that reused it: pid_created) while the
    state is not final means the run died (failed). A queued status with no pid is the gap between the folder being
    made and the process starting: it is failed only once status.json is older than QUEUED_START_GAP seconds (`age`,
    unknown: still queued)."""
    state = status.get("state") or "queued"
    if state in FINAL_STATES:
        return state
    if state == "queued" and status.get("pid") is None:
        return "failed" if age is not None and age > QUEUED_START_GAP else state
    if not pid_alive(status.get("pid"), status.get("pid_created")):
        return "failed"
    return state


def resolve_path(base: Path, text, what: str) -> Path:
    """A path of the spec: relative to the install folder, or absolute. A relative one must not climb out (`..`)."""
    if not isinstance(text, str) or not text.strip():
        raise SpecError(f"{what}: a path is needed")
    p = Path(text)
    if p.is_absolute():
        return p
    if ".." in p.parts:
        raise SpecError(f"{what}: {text!r} climbs out of the install folder (..)")
    return Path(base) / p


def read_config(path: Path) -> dict:
    """A run's config.yaml as a plain dict (no torch)."""
    import yaml

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError) as e:
        raise SpecError(f"{path}: cannot read the config ({e})") from e
    if not isinstance(data, dict):
        raise SpecError(f"{path}: the config is not a YAML mapping")
    return data


def _cfg_get(cfg: dict, key: str):
    """A config's value, the TrainConfig default when the file does not have it (imported only then). The network
    type is the kind the run's file is read as: a DeLoRA, PSOFT or HRA run's file is a plain LoRA
    (lora.plain_kind)."""
    if key == "network_type":
        from .lora import plain_kind

        return plain_kind(str(cfg["network_type"]) if cfg.get("network_type") is not None else "lora")
    if key in cfg and cfg[key] is not None:
        return cfg[key]
    try:
        import dataclasses

        from .config import TrainConfig

        for f in dataclasses.fields(TrainConfig):
            if f.name == key:
                if f.default is not dataclasses.MISSING:
                    return f.default
                if f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
                    return f.default_factory()  # type: ignore[misc]
    except Exception:  # noqa: BLE001 - a default only completes the picture
        pass
    return None


def _layout_get(cfg: dict, key: str):
    """_cfg_get, except that boft_stages counts only for a BOFT file (no other kind's tensors depend on it)."""
    if key == "boft_stages" and str(_cfg_get(cfg, "network_type")) != "boft":
        return None
    return _cfg_get(cfg, key)


def _same(cfgs: list[tuple[str, dict]], keys, what: str) -> None:
    """Raise SpecError when the configs (id, dict) differ in any of the keys."""
    first_id, first = cfgs[0]
    for key in keys:
        want = json.dumps(_layout_get(first, key), sort_keys=True, default=str)
        for cid, cfg in cfgs[1:]:
            got = json.dumps(_layout_get(cfg, key), sort_keys=True, default=str)
            if got != want:
                raise SpecError(f"{what}: {first_id} and {cid} differ in {key} "
                                f"({_layout_get(first, key)!r} against {_layout_get(cfg, key)!r})")


# ---------------------------------------------------------------- settings of a LoRA without its run's folder

# A LoRA kept in Google Drive is tested where nothing of its run may be left. Its settings come from the run's record,
# or from what the file says of itself, and are made into a config file here; the rest of the test is as always.

MOVED_TEXT_CACHE = "output/_test_text"  # (its run's dataset folder is not made on a machine that lacks it, and a folder
#                                         in output/_tests would count as a test that goes on)
RENDER_FILES = ("model_path", "transformer_file", "transformer_file_2", "text_encoder_file", "vae_file",
                "tokenizer_path", "sample_model_path", "turbo_lora", "turbo_lora_2", "sample_lora",
                "guidance_lora")  # loaded by path
REPO_KEYS = ("model_path", "sample_model_path", "tokenizer_path")  # those of them that may name a Hugging Face repo
REPO_RE = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+(?:#\w+)?")
OWN_FOLDERS = ("models", "output", "datasets")  # the install folder's own: "models/x" is a path, not a repo
NO_SETTINGS = "Its settings are not known: neither its run's record nor the file itself has them."
HEADER_MAX = 100 * 1024 * 1024  # bytes: safetensors' own limit
FETCH_KEY = "test_fetches_models"  # in a config file made here, for an instance on 5.28 to 5.31.0: later ones always fetch


@dataclass(frozen=True)
class MovedSettings:
    """cfg: the settings. needs: the files a render reads that the machine must have. wants: the reference photos and
    dataset folders, which a test does without."""
    cfg: dict
    needs: tuple[str, ...] = ()
    wants: tuple[str, ...] = ()
    from_file: bool = False


def recorded_settings(path) -> dict:
    """What a saved LoRA file says of its own run, for the record of its upload: {"config" (its rulztrainer_config),
    "base_model" (its ss_base_model, "" when unknown), "merged" (other LoRAs were merged into its base model)}.
    {} for a file that names no settings or cannot be read. Never a path (savemeta.public_config). No torch."""
    try:
        with open(path, "rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 2 <= size <= HEADER_MAX:
                return {}
            meta = json.loads(f.read(size)).get("__metadata__")
        config = json.loads(meta["rulztrainer_config"])
        merged = json.loads(meta.get(MERGED_KEY) or "[]") != []
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return {}
    if not isinstance(config, dict) or not config:
        return {}
    return {"config": config, "base_model": str(meta.get("ss_base_model") or "")[:300], "merged": merged}


def is_repo(value) -> bool:
    """A Hugging Face repo id, not a path of this app's folders or a file name."""
    return isinstance(value, str) and bool(REPO_RE.fullmatch(value)) and value.split("/")[0] not in OWN_FOLDERS


def official_model(file: str, family: str) -> str | None:
    """The model_path whose single-file download (config.COMFY_DIFFUSION_FILES) has this file name; None for a file that
    is no such download, or that two different models share."""
    from .config import (COMFY_DIFFUSION_FILES, COMFY_DIFFUSION_QUANTS, COMFY_QUANT_NAMES, WAN22_14B_FAMILIES,
                         family_named_in)

    if family in WAN22_14B_FAMILIES:  # (two files each, and not for a test)
        return None
    spelled = COMFY_QUANT_NAMES.get(family, {})
    found = []
    for path, pattern in COMFY_DIFFUSION_FILES.items():
        if family_named_in(path) != family:
            continue
        names = ([f for _, f in pattern.values()] if isinstance(pattern, dict) else
                 [pattern.format(quant=spelled.get(q, q)) for q in COMFY_DIFFUSION_QUANTS.get(family, ())])
        if file in {n.rsplit("/", 1)[-1] for n in names}:
            found.append(path)
    # a gated repo and its open mirror (Ideogram 4) name one download: the mirror, which comes last, needs no access
    same = all(COMFY_DIFFUSION_FILES[path] == COMFY_DIFFUSION_FILES[found[0]] for path in found)
    return found[-1] if found and same else None


def _file_settings(cfg: dict, about: dict) -> dict:
    """The settings a file records, which hold no path at all, with the base model put back by its name."""
    from .config import (ARCH_FULL_SAMPLE, ARCH_SAMPLE_MODEL, ARCH_TURBO, WAN22_14B_FAMILIES, TrainConfig,
                         family_named_in, preview_recipe_for)

    if about.get("merged") or cfg.get("merge_loras"):
        raise SpecError("Other LoRAs were merged into its base model, and the file does not say where they are.")
    if cfg.get("race"):
        raise SpecError("It is of a race, and the file does not say of which configuration.")
    base = str(about.get("base_model") or "").strip()
    if not base:
        raise SpecError("The file does not say which base model it was trained on.")
    family = str(cfg.get("model_arch") or "auto")
    family = family if family != "auto" else family_named_in(base) or ""
    model = base if is_repo(base) else official_model(base, family)
    if model is None and family not in WAN22_14B_FAMILIES:
        raise SpecError(f"It was trained on a model file of your own ({base}), and the file does not say where that "
                        "is.")
    cfg = {**cfg, "model_path": model or base, "model_arch": family or "auto", "dataset_dir": "", "datasets": [],
           "face_refs": [], "body_refs": []}  # (a default folder's name could be another person's here)
    tc = TrainConfig.from_dict(trainer_cfg_dict(cfg))
    # which model rendered its samples is a path too, so the file never says it. Without guidance they came from a
    # distilled one: a turbo LoRA (auto), or the family's own sampling model
    if (float(tc.sample_cfg) <= 1 < ARCH_FULL_SAMPLE.get(family, (0, 1.0))[1] and family not in ARCH_TURBO
            and not tc.samples_on_distilled_model()):
        usual = {**{k: v["path"] for k, v in ARCH_SAMPLE_MODEL.items()}, "anima": "circlestone-labs/Anima-Turbo"}
        if model := preview_recipe_for(family, tc.preview_recipe).get("model"):
            usual[family] = model["path"]
        if family not in usual:
            raise SpecError("The file does not say which distilled model its samples were made with.")
        cfg["sample_model_path"] = usual[family]
    return cfg


def _race_settings(cfg: dict, name: str, job: str) -> dict:
    """The settings of the race configuration that a file of the race is of. After a race the names say no more: then
    any configuration's, when they differ in nothing that a test reads."""
    from . import race
    from .app import subruns

    names = subruns.clean_names([n for n, _, _ in race.variant_configs(subruns._train_config(cfg))])
    owner = subruns.adapter_owner(name, job, names)
    made = [subruns.config_settings(cfg, n) for n in ([owner] if owner in names else names)]
    if not made or None in made or any(m.get(k) != made[0].get(k) for m in made[1:] for k in set(m) | set(made[0])
                                       if not subruns.test_ignores(k)):
        raise SpecError("It is of a race whose configurations have different models or LoRA layouts, and which one it "
                        "is of is not known.")
    return made[0]


def moved_settings(about: dict, name: str) -> MovedSettings:
    """The settings to test the LoRA file `name` with, away from its run. about: {"config": its run's config.yaml, or
    what recorded_settings() gives of the file, "base_model" included; "job", "merged"}. SpecError says why there are
    none that a test could render with. Nothing is read from a disk or asked of a machine: see settings_there()."""
    from .config import ARCH_NAMES, WAN22_14B_FAMILIES, TrainConfig

    raw = about.get("config") if isinstance(about, dict) else None
    if not isinstance(raw, dict) or not raw:
        raise SpecError(NO_SETTINGS)
    cfg = {k: v for k, v in raw.items() if isinstance(k, str) and "password" not in k.lower()}
    # a run's config that names no model had the default one; a file's record never names it, and must not get that
    from_file = about.get("base_model") is not None or ("model_path" not in cfg and not about.get("job"))
    try:
        if from_file:
            cfg = _file_settings(cfg, about)
        elif cfg.get("race"):
            cfg = _race_settings(cfg, name, str(about.get("job") or ""))
        tc = TrainConfig.from_dict(trainer_cfg_dict(cfg))
        family = tc.arch_name()
        frames, *_ = [float(getattr(tc, k)) for k in ("probe_frames", "sample_steps", "sample_cfg", "sample_width",
                                                      "sample_height", "lora_rank", "lora_alpha")]
        merges = [row[0] for row in merge_rows(cfg, "its settings")]
        folders = [spec.path for spec in tc.dataset_specs() if spec.path]
        refs = [str(p) for key in ("face_refs", "body_refs") for p in cfg.get(key) or []]
    except SpecError:
        raise
    except Exception as e:  # noqa: BLE001 - (they may come from an instance or another version: any shape)
        raise SpecError("Its settings cannot be read by this version.") from e
    if tc.finetune:
        raise SpecError("It is of a fine-tune, which is a whole model and not a LoRA.")
    if family in WAN22_14B_FAMILIES:
        raise SpecError("Not available for Wan 2.2 A14B yet (two-expert LoRA pairs).")
    if family not in ARCH_NAMES:
        raise SpecError("Its settings name a model this version does not know.")
    if frames > 1:
        raise SpecError("Its probes render clips, and a LoRA test renders single pictures only.")
    if str(tc.transformer_link or "").strip() and not tc.transformer_file:
        raise SpecError("Its base model is a link, which a test does not download.")
    needs = list(merges)
    for key in RENDER_FILES:
        value = str(cfg.get(key) or "").strip()
        if value and value.lower() != "auto" and not (key in REPO_KEYS and is_repo(value)):
            needs.append(value)
    cfg.update(cache_dir=MOVED_TEXT_CACHE, models_dir="models")
    return MovedSettings(cfg, tuple(dict.fromkeys(needs)), tuple(dict.fromkeys(refs + folders)), from_file)


def settings_there(found: MovedSettings, there) -> tuple[dict, str]:
    """(the config for a machine that has the paths `there`, what the test does without). SpecError names the model
    files it lacks. Reference photos that are not there are left out: the scorer reads them after every picture is
    rendered, and would fail the test on them."""
    missing = [re.split(r"[\\/]", p.rstrip("\\/"))[-1] for p in found.needs if p not in there]
    if missing:
        raise SpecError(f"Its settings use model files that are not on this instance: {', '.join(missing[:4])}"
                        + (f" and {len(missing) - 4} more." if len(missing) > 4 else "."))
    cfg = dict(found.cfg)
    for key in ("face_refs", "body_refs"):
        cfg[key] = [p for p in cfg.get(key) or [] if str(p) in there]
    folders = [d.get("path") if isinstance(d, dict) else d for d in cfg.get("datasets") or []]
    folders = folders or [cfg.get("dataset_dir")]
    if not all(p and str(p).strip() in there for p in folders):
        cfg.update(datasets=[], dataset_dir="")
    cfg[FETCH_KEY] = True
    notes = []
    if found.from_file:
        notes.append("Its settings are the file's own, which name no files: a turbo LoRA or sampling model of your own "
                     "is not used.")
    if not cfg["face_refs"] and not cfg["body_refs"]:
        notes.append("Its reference photos are not on this instance, so its pictures get no likeness scores.")
    return cfg, " ".join(notes)


def _asked(cfg: dict):
    """The TrainConfig whose downloads a test needs: all of the run's but its training adapter, which is off in every
    picture (left at "auto", none is attached). A model that has no single-file download (a folder of your own) is read
    as the renderer reads it, and only its sampling LoRAs are fetched."""
    from .comfy_files import planned_downloads
    from .config import TrainConfig

    tc = TrainConfig.from_dict(trainer_cfg_dict(cfg))
    if tc.training_adapter == "auto":
        tc.training_adapter = ""
    try:
        planned_downloads(tc)
    except ValueError:
        tc.model_source = "hf"  # (asked for no model file; with_downloads leaves the settings' own model_source)
    return tc


def leaves_files(cfg: dict) -> bool:
    """The settings leave a model file or a sampling LoRA to a download (an empty file, an "auto" turbo LoRA)."""
    from .comfy_files import planned_downloads

    return bool(planned_downloads(_asked(cfg)))


def with_downloads(cfg: dict, say: Callable) -> dict:
    """cfg with the model files it leaves to a download (an empty file, an "auto" turbo LoRA) fetched and named, as the
    trainer does before it loads (a file already in the cache is not fetched again). A run's config.yaml is saved before
    the trainer does that, so it still says "auto". Without them the renderer takes the whole model repo and no turbo
    LoRA. say(text, share)."""
    from .comfy_files import resolve_downloads

    asked = _asked(cfg)
    before, after = asked.to_dict(), resolve_downloads(asked, progress=say).to_dict()
    return {**cfg, **{k: v for k, v in after.items() if v != before.get(k)}}


def settings_file(cfg: dict) -> bytes:
    """A config file's bytes for settings: the same settings always give the same bytes."""
    import yaml

    return yaml.safe_dump(cfg, sort_keys=True, allow_unicode=True).encode("utf-8")


# ---------------------------------------------------------------- the spec


@dataclass
class Plan:
    """A validated spec with its paths resolved: what the run works from."""
    spec: dict
    base: Path
    files: list[dict]  # contestants: {id, label, lora, config (text as in the spec), lora_path, config_path, cfg,
    #                                  scale_dir (the run folder whose likeness.jsonl is the scale)}
    soups: list[dict]  # {id, label, of, weights (normalized), out}
    prompts: list[str]
    kinds: list[str]
    seeds: list[int]
    strengths: list[float]
    devices: list[str]
    from_id: str
    total: int
    notes: list = field(default_factory=list)  # warnings the test runs with (a file trained on other merged LoRAs)
    companions: list = field(default_factory=list)  # {name, path (resolved), strength}: the Also load LoRAs

    @property
    def contestants(self) -> list[dict]:
        """Every contestant of the grid in order: the files, then the soups."""
        return self.files + self.soups

    def cfg_of(self, cid: str) -> dict:
        for c in self.files:
            if c["id"] == cid:
                return c["cfg"]
        for s in self.soups:  # a soup's base model is its ingredients'
            if s["id"] == cid:
                return self.cfg_of(s["of"][0])
        raise KeyError(cid)


def strength_name(s: float) -> str:
    return f"{s:.2f}"


def without_once(spec: dict, strengths) -> bool:
    """The spec's `without_once` (true: strength 0, the base model without any LoRA, is the same picture for every
    contestant, so only the first renders it) and a strength 0 in the test."""
    return spec.get("without_once") is True and any(strength_name(float(s)) == strength_name(0.0) for s in strengths)


def picture_count(n_contestants: int, strengths, n_prompts: int, n_seeds: int, once: bool = False) -> int:
    """How many pictures a test renders; once (without_once): strength 0 for the first contestant only."""
    total = n_contestants * len(strengths) * n_prompts * n_seeds
    if once and n_contestants:
        total -= (n_contestants - 1) * n_prompts * n_seeds
    return total


def image_rel(cid: str, strength: float, pi: int, seed: int) -> str:
    """images/<contestant_id>/s<strength>_p<prompt_index>_seed<seed>.png, strength with two decimals."""
    return f"images/{cid}/s{strength_name(strength)}_p{pi}_seed{seed}.png"


def file_kind(path: Path) -> str | None:
    """"kohya" (lora_unet_ keys), "oft_dora" (OFT, BOFT, a combined file or DoRA), "glora", or "" (comfy / PEFT LoRA,
    LoKr or LoHa): from the key names only. None: the file's header cannot be read."""
    from safetensors import safe_open

    from . import lycoris_kinds as LY
    from .combined import is_combined_key

    try:
        with safe_open(str(path), framework="pt") as f:
            keys = list(f.keys())
    except Exception:  # noqa: BLE001 - not readable here: a contestant's run reports it when it loads
        return None
    if any(k.endswith((".oft_blocks", ".dora_scale")) or ".lora_magnitude_vector" in k  # (PEFT's DoRA magnitude)
           or is_combined_key(k) for k in keys):  # (a LoRA + LoKr file has no oft_blocks, but its prefixed keys are no
        return "oft_dora"  # plain LoRA's either)
    if "glora" in LY.file_entries(set(keys)).values():
        return "glora"
    return "kohya" if any(k.startswith("lora_unet_") for k in keys) else ""


def _companions(spec: dict, base: Path, files: list[dict], devices: list[str]) -> list[dict]:
    """The spec's `companions` checked ({name, path, strength}); SpecError names what is wrong. No model is needed: how
    much of each file the model takes is found when it is attached (LocalRunner.load_companions)."""
    raw = spec.get("companions")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise SpecError("companions: must be a list of {path, strength}")
    if not raw:
        return []
    if len(raw) > MAX_COMPANIONS:
        raise SpecError(f"Also load takes at most {MAX_COMPANIONS} extra LoRAs; this test has {len(raw)}.")
    if len(devices) >= 2:  # renderpool's workers only take the tested LoRA's state: they would render without these
        raise SpecError("Also load works with one GPU for now: tick one GPU, or remove the extra LoRAs.")

    def same(p: Path) -> str:
        return os.path.normcase(str(p.resolve()))

    tested = {same(f["lora_path"]) for f in files}
    seen: set[str] = set()
    out = []
    for i, c in enumerate(raw):
        if not isinstance(c, dict):
            raise SpecError(f"companions[{i}]: not an object")
        path = resolve_path(base, c.get("path"), f"companions[{i}].path")
        name = path.name
        if not path.is_file():
            raise SpecError(f"Also load: the file {name} does not exist ({c.get('path')}).")
        if path.suffix.lower() != ".safetensors":
            raise SpecError(f"Also load: {name} is not a .safetensors file.")
        s = c.get("strength")
        if isinstance(s, bool) or not isinstance(s, (int, float)) or not STRENGTH_RANGE[0] <= s <= STRENGTH_RANGE[1]:
            raise SpecError(f"Also load: the strength of {name} must be a number from {STRENGTH_RANGE[0]:g} to "
                            f"{STRENGTH_RANGE[1]:g}.")
        key = same(path)
        if key in seen:
            raise SpecError(f"Also load: {name} is listed twice.")
        seen.add(key)
        if key in tested:
            raise SpecError(f"Also load: {name} is one of the tested LoRAs. Remove it from one of the two lists.")
        kind = file_kind(path)
        if kind is None:
            raise SpecError(f"Also load: {name} cannot be read as a .safetensors file.")
        if kind in ("oft_dora", "glora"):  # the loader of extras would leave out their rotation / scale
            what = "a GLoRA" if kind == "glora" else "an OFT, BOFT, combined or DoRA"
            raise SpecError(f"Also load: {name} is {what} file, which cannot be added on top of another LoRA.")
        out.append({"name": name, "path": path, "strength": float(s)})
    return out


def companion_sig(items) -> list[tuple[str, float]]:
    """What the pictures of a test were made with besides the tested LoRA, order aside: [(sha256, strength)]."""
    out = []
    for c in items if isinstance(items, list) else []:
        s = c.get("strength") if isinstance(c, dict) else None
        out.append((str(c.get("sha256")), float(s)) if isinstance(s, (int, float)) else ("?", -1.0))
    return sorted(out)


def validate(spec: dict, base: Path | None = None, folder_name: str | None = None,
             config_reader: Callable[[Path], dict] | None = None) -> Plan:
    """Check a spec in full without touching a GPU; raises SpecError (the reason) or returns the Plan.

    folder_name: the test folder's name, which must be the spec's test_id (run); new passes None."""
    base = Path(base or INSTALL_DIR)
    config_reader = config_reader or read_config
    if not isinstance(spec, dict):
        raise SpecError("spec.json: not a JSON object")
    tid = spec.get("test_id")
    if not isinstance(tid, str) or not TEST_ID_RE.match(tid):
        raise SpecError(f"test_id: {tid!r} is not a valid id (only a-z, 0-9 and -)")
    if folder_name is not None and folder_name != tid:
        raise SpecError(f"test_id: {tid!r} is not the test folder's name {folder_name!r}")

    for key in ("scoring", "render"):
        if spec.get(key) is not None and not isinstance(spec[key], dict):
            raise SpecError(f"{key}: must be an object")
    if spec.get("soups") is not None and not isinstance(spec["soups"], list):
        raise SpecError("soups: must be a list")
    for key in ("face_refs", "body_refs"):
        v = (spec.get("scoring") or {}).get(key)
        if v is not None and (not isinstance(v, list) or not all(isinstance(x, str) for x in v)):
            raise SpecError(f"scoring.{key}: must be null or a list of paths")
    prompts = spec.get("prompts")
    if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) and p.strip() for p in prompts):
        raise SpecError("prompts: a non-empty list of prompts is needed")
    seeds = spec.get("seeds")
    if not isinstance(seeds, list) or not seeds:
        raise SpecError("seeds: a non-empty list of seeds is needed")
    if not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise SpecError("seeds: every seed must be a whole number")
    if len(set(seeds)) != len(seeds):
        raise SpecError("seeds: a seed is listed twice (the pictures would overwrite each other)")
    strengths = spec.get("strengths")
    if not isinstance(strengths, list) or not strengths:
        raise SpecError("strengths: a non-empty list of strengths is needed")
    for s in strengths:
        if isinstance(s, bool) or not isinstance(s, (int, float)):
            raise SpecError(f"strengths: {s!r} is not a number")
        if not STRENGTH_RANGE[0] <= s <= STRENGTH_RANGE[1]:
            raise SpecError(f"strengths: {s} is outside {STRENGTH_RANGE[0]:g} to {STRENGTH_RANGE[1]:g}")
    strengths = [float(s) for s in strengths]
    if len({strength_name(s) for s in strengths}) != len(strengths):
        raise SpecError("strengths: two strengths are the same at two decimals (the pictures would overwrite each other)")
    kinds = spec.get("prompt_kinds")
    if kinds is None:
        kinds = ["both"] * len(prompts)
    if not isinstance(kinds, list) or len(kinds) != len(prompts):
        raise SpecError("prompt_kinds: needs one entry per prompt")
    if any(k not in KINDS for k in kinds):
        raise SpecError(f"prompt_kinds: each must be one of {', '.join(KINDS)}")

    devices = spec.get("devices") or ["cuda:0"]
    if not isinstance(devices, list) or not all(isinstance(d, str) and DEVICE_RE.match(d) for d in devices):
        raise SpecError("devices: a list of cuda:N names is needed")
    if len(set(devices)) != len(devices):
        raise SpecError("devices: a device is listed twice")

    raw = spec.get("contestants")
    if not isinstance(raw, list) or not raw:
        raise SpecError("contestants: at least one contestant is needed")
    files: list[dict] = []
    seen: set[str] = set()
    for i, c in enumerate(raw):
        if not isinstance(c, dict):
            raise SpecError(f"contestants[{i}]: not an object")
        cid = c.get("id")
        if not isinstance(cid, str) or not re.fullmatch(r"[a-z0-9]+", cid or ""):
            raise SpecError(f"contestants[{i}].id: {cid!r} is not a valid id")
        if cid in seen:
            raise SpecError(f"contestants[{i}].id: {cid!r} is used twice")
        seen.add(cid)
        lora = resolve_path(base, c.get("lora"), f"contestants[{i}].lora ({cid})")
        if not lora.is_file():
            raise SpecError(f"contestants[{i}].lora: the LoRA file {c.get('lora')} of {cid} does not exist")
        cpath = resolve_path(base, c.get("config"), f"contestants[{i}].config ({cid})")
        if not cpath.is_file():
            raise SpecError(f"contestants[{i}].config: the config file {c.get('config')} of {cid} does not exist")
        # scale_dir (optional): the run folder whose likeness.jsonl is the scale, when the config file is not in it (a
        # race configuration's settings, written beside the tests); else the config's own folder
        scale_dir = cpath.parent
        if c.get("scale_dir") is not None:
            scale_dir = resolve_path(base, c.get("scale_dir"), f"contestants[{i}].scale_dir ({cid})")
            if not scale_dir.is_dir():
                raise SpecError(f"contestants[{i}].scale_dir: the run folder {c.get('scale_dir')} of {cid} does not exist")
        files.append({"id": cid, "label": str(c.get("label") or cid), "lora": c["lora"], "config": c["config"],
                      "lora_path": lora, "config_path": cpath, "cfg": config_reader(cpath),
                      "run_id": c.get("run_id"), "scale_dir": scale_dir})

    soups: list[dict] = []
    by_id = {f["id"]: f for f in files}
    for i, s in enumerate(spec.get("soups") or []):
        sid = s.get("id") if isinstance(s, dict) else None
        if not isinstance(sid, str) or not re.fullmatch(r"[a-z0-9]+", sid or ""):
            raise SpecError(f"soups[{i}].id: {sid!r} is not a valid id")
        if sid in seen:
            raise SpecError(f"soups[{i}].id: {sid!r} is used twice")
        seen.add(sid)
        of = s.get("of")
        if not isinstance(of, list) or len(of) < 2:
            raise SpecError(f"soups[{i}].of: a soup ({sid}) needs two or more contestants")
        for o in of:
            if o not in by_id:  # a soup of soups, or an id that is not a contestant
                raise SpecError(f"soups[{i}].of: {o!r} is not a file contestant (a soup is made of files only)")
        if len(set(of)) != len(of):
            raise SpecError(f"soups[{i}].of: {sid} lists a contestant twice")
        _same([(o, by_id[o]["cfg"]) for o in of], BASE_KEYS + LAYOUT_KEYS, f"soups[{i}] ({sid}) mixes base models")
        w = s.get("weights")
        if w is None:
            weights = [1.0 / len(of)] * len(of)
        else:
            if (not isinstance(w, list) or len(w) != len(of) or any(isinstance(x, bool) or not isinstance(x, (int, float))
                                                                  or x < 0 for x in w) or sum(w) <= 0):
                raise SpecError(f"soups[{i}].weights: {sid} needs null or one number (0 or more, not all 0) per entry of of")
            weights = [float(x) / sum(w) for x in w]
        soups.append({"id": sid, "label": str(s.get("label") or sid), "of": list(of), "weights": weights,
                      "out": f"soups/{sid}.safetensors"})

    for f in files:  # video models render clips: the test grid is of still pictures
        frames = _cfg_get(f["cfg"], "probe_frames")
        if isinstance(frames, (int, float)) and frames > 1:
            raise SpecError(f"{f['config']}: probe_frames is {frames}, so its probes render clips; LoRA tests "
                            "render single pictures only (set probe_frames to 1 in a copy of the config)")
    _same([(f["id"], f["cfg"]) for f in files], BASE_KEYS, "contestants have different base models")
    _same([(f["id"], f["cfg"]) for f in files], LAYOUT_KEYS, "contestants have different LoRA layouts")
    # the LoRAs merged into the base model as it loads (merge_loras): one model renders every contestant, so they agree
    # (by file name, strength and expert), and the files are on this machine (the renderer merges them as it loads)
    merges = [(f["id"], [(n, s, e) for _, n, s, e in merge_rows(f["cfg"], f["config"])]) for f in files]
    for cid, sig in merges[1:]:
        if sig != merges[0][1]:
            raise SpecError(f"contestants have different LoRAs merged into the base model (merge_loras): "
                            f"{merges[0][0]} {merge_text(merges[0][1])} against {cid} {merge_text(sig)}")
    for path, name, _, _ in merge_rows(files[0]["cfg"], files[0]["config"]):
        if not Path(path).expanduser().is_file():
            raise SpecError(f"{files[0]['config']}: merge_loras merges {name} into the base model, and the file is not "
                            f"on this machine ({path}): put it there under that path, or test where the run trained")
    notes = []
    for f in files:  # a file trained on another merge than the one this test renders on
        rec = recorded_merges(f["lora_path"])
        if rec is not None and rec != merges[0][1]:
            notes.append(f"{f['id']}: {Path(str(f['lora'])).name} was trained with {merge_text(rec)} merged into the "
                         f"base model; this test renders on {merge_text(merges[0][1])}, so its pictures are not what it "
                         "was trained to give")

    if len(devices) >= 2:  # renderpool's workers take a state, not a multiplier: strength is baked into LoRA / LoKr
        for f in files:
            if str(_cfg_get(f["cfg"], "network_type")) not in ("lora", "lokr", "loha") or _cfg_get(f["cfg"], "dora"):
                raise SpecError(f"devices: two or more GPUs can apply a strength only to plain LoRA, LoKr and LoHa "
                                f"files (GLoRA, OFT + LoRA, OFT + LoKr, LoRA + LoKr, OFT + LoRA + LoKr, OFT, BOFT and DoRA need "
                                f"one device); {f['id']} is not one")

    for sp in soups:
        # A soup is a plain LoRA file, which DoRA slots cannot take: LoKr / LoHa ones load none of it, LoRA ones refuse
        # its rank (an exact soup's is the sum of its files'). (dora is shared by every contestant: BASE_KEYS.)
        if _cfg_get(by_id[sp["of"][0]]["cfg"], "dora"):
            raise SpecError(f"soup {sp['id']}: the contestants' configs train with DoRA, whose layers cannot take a "
                            "soup (a plain LoRA file); soup files of runs without DoRA")
        for o in sp["of"]:
            kind = file_kind(by_id[o]["lora_path"])
            if kind:
                what = {"kohya": "kohya", "glora": "GLoRA"}.get(kind, "OFT / BOFT / combined (OFT, LoRA, LoKr) / DoRA")
                raise SpecError(f"soup {sp['id']}: {by_id[o]['lora']} is a {what}"
                                " file, which cannot be averaged from the file alone; soup comfy or PEFT LoRA / LoKr / "
                                "LoHa files")
    if len(devices) >= 2:
        for f in files:
            if file_kind(f["lora_path"]) == "kohya":
                raise SpecError(f"devices: {f['lora']} is a kohya file, which two or more GPUs cannot load; use one device")

    companions = _companions(spec, base, files, devices)
    total = picture_count(len(files) + len(soups), strengths, len(prompts), len(seeds), without_once(spec, strengths))
    if total > MAX_CELLS:
        raise SpecError(f"{total} pictures is more than the {MAX_CELLS} a test may render")

    from_id = (spec.get("scoring") or {}).get("from_contestant") or files[0]["id"]
    if from_id not in by_id:
        raise SpecError(f"scoring.from_contestant: {from_id!r} is not a file contestant")
    return Plan(spec=spec, base=base, files=files, soups=soups, prompts=list(prompts), kinds=list(kinds),
                seeds=list(seeds), strengths=strengths, devices=list(devices), from_id=from_id, total=total,
                notes=notes, companions=companions)


def render_settings(plan: Plan) -> dict:
    """width, height, steps, cfg, negative: the spec's `render` fields, else the first contestant's sample settings."""
    cfg = plan.files[0]["cfg"]
    given = plan.spec.get("render") or {}
    out = {}
    for key, cfg_key in (("width", "sample_width"), ("height", "sample_height"), ("steps", "sample_steps"),
                         ("cfg", "sample_cfg"), ("negative", "sample_negative")):
        v = given.get(key)
        out[key] = v if v is not None else _cfg_get(cfg, cfg_key)
    return out


# ---------------------------------------------------------------- the scale and the references


def resolve_refs(plan: Plan) -> tuple[list[str], list[str]]:
    """(face reference paths, body reference paths): the spec's lists, else from_contestant's config (relative paths
    are the install folder's). Both empty: the test still renders and the scores are null."""
    scoring = plan.spec.get("scoring") or {}
    cfg = next(f["cfg"] for f in plan.files if f["id"] == plan.from_id)

    def paths(given, key):
        items = given if given is not None else (cfg.get(key) or [])
        return [str(resolve_path(plan.base, p, f"scoring.{key}")) for p in items]

    return paths(scoring.get("face_refs"), "face_refs"), paths(scoring.get("body_refs"), "body_refs")


def _per_person_run(job_dir) -> bool | None:
    """Does the run's likeness.jsonl hold per-person rows (a `people` map)? A line that is not JSON is skipped. None
    when the type cannot be told (no readable file, or no line that parses). Never raises."""
    seen = False
    try:
        with open(Path(job_dir) / "likeness.jsonl", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    seen = True
                    if rec.get("people"):
                        return True
    except (OSError, ValueError):  # ValueError: undecodable bytes
        return None
    return False if seen else None


def recorded_scale_problems(plan: Plan, first: dict) -> list[str]:
    """Why from_contestant's likeness.jsonl cannot be this test's scale (empty: it can). Never raises: a scale that
    cannot be read only means the references' own scale, never a failed test after the rendering."""
    run_dir = first.get("scale_dir") or first["config_path"].parent
    try:
        job = _load_core(plan.base).job_scale(run_dir)
    except Exception as e:  # noqa: BLE001 - missing file, no scale, no scoring code
        return [f"{first['id']}'s run has no usable likeness.jsonl ({str(e).splitlines()[0][:120] if str(e) else type(e).__name__})"]
    out = []
    cfg = first["cfg"]
    per_person = _per_person_run(run_dir)
    if per_person:
        # the flat scale of a per-person row is the weakest person's at that probe, and the config's references mix
        # every person's: no single scale of the run fits a picture of one person scored against all of them
        out.append(f"{first['id']}'s run scored each person on their own scale (per-person likeness)")
    elif per_person is None:  # cannot tell: the references' own scale is the conservative one
        out.append(f"{first['id']}'s likeness.jsonl cannot tell whether the run scored each person on their own scale")
    if str(job.get("face_model") or "buffalo_l") != str(_cfg_get(cfg, "face_model") or "buffalo_l"):
        out.append(f"the run recorded face_model {job.get('face_model')}, its config says {_cfg_get(cfg, 'face_model')}")
    if job.get("body_score") and str(job["body_score"]) != str(_cfg_get(cfg, "body_score") or "appearance"):
        out.append(f"the run recorded body_score {job['body_score']}, its config says {_cfg_get(cfg, 'body_score')}")
    gold = str(_cfg_get(cfg, "face_gold") or "auto")
    if gold not in ("auto", "off", "none", "") and gold != str(job.get("gold_name") or "facenet"):
        out.append(f"the run recorded the {job.get('gold_name')} gold face, its config says {gold}")
    return out


def decide_scale(plan: Plan) -> tuple[str, str | None]:
    """("run" | "references", note). "run": every contestant's run shares face_model, body_score and the gold face, the
    references come from from_contestant's config and that run's likeness.jsonl is there to read the scale from. Else
    the references' own scale, and the note says why (scores on the two scales are not comparable)."""
    scoring = plan.spec.get("scoring") or {}
    why = []
    first = next(f for f in plan.files if f["id"] == plan.from_id)
    for key, default in SCALE_KEYS:
        values = {f["id"]: str(_cfg_get(f["cfg"], key) or default) for f in plan.files}
        if len(set(values.values())) > 1:
            why.append(f"the runs differ in {key} ({', '.join(f'{i}: {v}' for i, v in values.items())})")
    if scoring.get("face_refs") is not None or scoring.get("body_refs") is not None:
        why.append("the references were given in the test, not taken from the run's config")
    if not why:  # the recorded scale must be readable and be the scale this scorer will use
        why += recorded_scale_problems(plan, first)
    if why:
        return "references", "Scored on the references' own scale: " + "; ".join(why) + "."
    return "run", None


# ---------------------------------------------------------------- status.json


class StatusWriter:
    """status.json, rewritten atomically after every change and by a heartbeat thread at least every STATUS_EVERY
    seconds while the run is going (a long load, one slow picture or the scoring would otherwise leave it silent, and a
    reader cannot tell a slow run from a dead one except by `updated`)."""

    def __init__(self, test_dir: Path, test_id: str, every: float = STATUS_EVERY, clock=time.time):
        self.path = Path(test_dir) / "status.json"
        self.every, self.clock = every, clock
        self.lock = threading.Lock()
        self.data = {"state": "queued", "test_id": test_id, "pid": os.getpid(), "started": utc_now(),
                     "updated": utc_now(), "done": 0, "total": 0, "current": None, "eta_s": None, "reason": None,
                     "error": None}
        try:  # keys another writer put there (the agent's pid_created, anything unknown) stay
            old = read_json(self.path)
            if isinstance(old, dict):
                self.data.update({k: v for k, v in old.items() if k not in self.data})
        except (OSError, ValueError):
            old = None
        # this process's start time next to its pid, so a reused pid is told from the run after a crash; the launcher's
        # own record (the vast agent's) stays when it is for this same pid
        if not (isinstance(old, dict) and old.get("pid") == self.data["pid"] and old.get("pid_created") is not None):
            try:
                import psutil

                self.data["pid_created"] = psutil.Process(os.getpid()).create_time()
            except Exception:  # noqa: BLE001 - no psutil: no start time
                self.data.pop("pid_created", None)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pictures: list[float] = []  # seconds each picture took

    def update(self, **kw) -> None:
        with self.lock:
            if kw.get("pid", 0) is None and self.data.get("pid") is not None:  # a pid is never written back to null
                del kw["pid"]
            self.data.update(kw)
            self._write()

    def _write(self) -> None:
        self.data["updated"] = utc_now()
        try:
            write_json(self.path, self.data)
        except OSError:  # a poll holding the file on Windows: the next write (at most `every` later) lands
            log.debug("status.json not written", exc_info=True)

    def picture_done(self, seconds: float, current: str | None) -> None:
        """One more picture: done + 1, and the ETA from the mean seconds per picture so far."""
        with self.lock:
            self._pictures.append(seconds)
            left = max(0, self.data["total"] - self.data["done"] - 1)
            mean = sum(self._pictures) / len(self._pictures)
            self.data.update(done=self.data["done"] + 1, current=current, eta_s=int(round(mean * left)))
            self._write()

    def start(self) -> None:
        def beat():
            while not self._stop.wait(self.every):
                with self.lock:
                    self._write()

        self._thread = threading.Thread(target=beat, daemon=True, name="loratest-status")
        self._thread.start()

    def finish(self, state: str, **kw) -> None:
        """The final state; stops the heartbeat first so it cannot rewrite an older state over it."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self.update(state=state, eta_s=None, **kw)


# ---------------------------------------------------------------- the real renderers (heavy imports inside)


def _dump(state: dict) -> bytes:
    import torch

    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.getvalue()


def blank_slots(injected: dict) -> None:
    """Zero the LoRA / LoKr factors (and set OFT blocks to the identity) before a file is loaded, so a layer the file
    does not have contributes nothing: lora.load_lora_weights skips layers missing from a file and would otherwise leave
    the previous contestant's weights there. DoRA's magnitude is left (a zero magnitude would silence the layer)."""
    import torch

    with torch.no_grad():
        for m in injected.values():
            for part, p in m.adapter_params().items():
                if part not in ("dora_scale",):
                    p.zero_()


def rotation_layout(path: Path) -> tuple[str, int, int] | None:
    """(kind, block size, stages) of an OFT, BOFT or combined file with an OFT part, read from its oft_blocks tensors (3-D:
    OFT [n, b, b]; 4-D: BOFT [m, n, b, b]), not from any config: the largest b and (BOFT) the largest m over its layers,
    which reproduce each layer's own shape (oft_shape / boft_shape give every layer the largest block size up to the
    block, and the most stages up to the stages, that fit it). A combined file (OFT + LoRA, OFT + LoKr, OFT + LoRA +
    LoKr: its keys under rz_ / rz2_ prefixes) gives its own kind, with the rotation its 3-D one. None when the file has
    no oft_blocks; stages is 0 for OFT and the combined kinds."""
    from safetensors import safe_open

    from . import combined as CB

    with safe_open(str(path), framework="pt") as f:
        keys = list(f.keys())
        got = CB.classify(path, keys, f.metadata() or {})  # (a malformed combined file raises its own message)
        combined = got[0] if got else None
        shapes = [tuple(f.get_slice(k).get_shape()) for k in keys
                  if k.endswith(".oft_blocks") and (combined is None or CB.part_of_key(k)[1] == "oft")]
    if not shapes:
        return None
    dims = {len(s) for s in shapes}
    if combined is not None:
        if dims != {3}:
            raise ValueError(f"{path}: an {CB.display_name(combined)} file's oft_blocks are all 3-D ([n, b, b]), these "
                             f"are {sorted(dims)}-D")
        return combined, max(s[-1] for s in shapes), 0
    if dims == {3}:
        return "oft", max(s[-1] for s in shapes), 0
    if dims == {4}:
        return "boft", max(s[-1] for s in shapes), max(s[0] for s in shapes)
    raise ValueError(f"{path}: its oft_blocks tensors are not all 3-D (OFT) or all 4-D (BOFT): {sorted(dims)}")


def combined_layout(path: Path) -> tuple[str, dict] | None:
    """(kind, {"block", "rank", "factor"}) of a combined file, read from its tensors' shapes (a part the kind lacks is
    None): the block size (the largest b of its oft_blocks), the rank (the largest first dimension of its LoRA pairs) and
    the LoKr factor (the largest side of its w1 factors, which gives every layer its own w1 again: factorization takes
    the largest divisor up to the factor). None for a file with no combined keys."""
    from safetensors import safe_open

    from . import combined as CB

    with safe_open(str(path), framework="pt") as f:
        keys = list(f.keys())
        got = CB.classify(path, keys, f.metadata() or {})
        if got is None:
            return None
        kind = got[0]
        block = rank = factor = None
        for k in keys:
            shape = tuple(f.get_slice(k).get_shape())
            part = CB.part_of_key(k)[1]
            if part == "oft" and k.endswith(".oft_blocks"):
                block = max(block or 0, shape[-1])
            elif part == "lora" and k.endswith((".lora_down.weight", ".lora_A.weight")):
                rank = max(rank or 0, shape[0])
            elif part == "lokr" and k.endswith(".lokr_w1"):
                factor = max(factor or 0, *shape)
    return kind, {"block": block, "rank": rank, "factor": factor}


def payload_from_file(path: Path, cfg: dict, strength: float) -> bytes:
    """The bytes renderpool's workers take (what Renderer.render loads: torch.save of lora.lora_state) built from a
    LoRA, LoKr or LoHa file without a model: the layers soup.read_ingredient reads, with `strength` folded into each layer's
    scale (a LoRA / LoKr change is linear in its scale, so this is exactly what lora.set_multiplier does to it). Used
    for two or more GPUs, where there is no model in this process to load the file into. OFT / DoRA files are refused
    (soup.read_ingredient raises); a layer the file lacks keeps whatever the worker held, so contestants of one test
    must cover the same layers (they share lora_targets and lora_blocks)."""
    from . import soup

    entries = soup.read_ingredient(path)
    factor = int(_cfg_get(cfg, "lokr_factor") or 8)
    block = int(_cfg_get(cfg, "oft_block_size") or 32)
    rank = int(_cfg_get(cfg, "lora_rank") or 1)
    state = {}
    for name, (kind, first, second, scale) in entries.items():
        if kind == "lokr":
            params, r = {"lokr_w1": first.float().contiguous(), "lokr_w2": second.float().contiguous()}, rank
        else:
            params, r = {"lora_down": first.float().contiguous(), "lora_up": second.float().contiguous()}, first.shape[0]
        state[name] = {"kind": kind, "dora": False, "block": block, "params": params, "alpha": float(scale) * r,
                       "scale": float(scale) * float(strength), "rank": int(r), "factor": factor, "constraint": 0.0,
                       "trainable": True, "dropout": 0.0}
    return _dump(state)


class LocalRunner:
    """One Renderer on one GPU. Each contestant's file becomes the state Renderer.render mirrors into its own `injected`
    slots (see use: built from the file for comfy / PEFT LoRA, LoKr and soups, so a rank change is resized by
    mirror_lora; lora.load_lora_weights for kohya, OFT and DoRA files). The strength is lora.set_multiplier on those
    slots before each render: mirror_lora copies weights, alpha and scale only, never `multiplier`, and the sampling
    LoRAs are separate extras, so neither is touched."""

    def __init__(self, cfg: dict, device: str, test_dir: Path):
        from . import renderhelper

        self.renderer, info = renderhelper.load_renderer(trainer_cfg_dict(cfg), device)
        self.gpus = [info["gpu"]]
        self.payload = b""

    def load_companions(self, companions: list[dict]) -> list[dict]:
        """Attach the Also load LoRAs to the rendering model as sampling-only extras, as turbo and sample LoRAs are
        attached: every picture has them, the tested LoRA's strength (set_multiplier) does not touch them and no
        contestant's file replaces them. [{matched, missed, unread, warning}] in the given order. A file that does not
        load or matches nothing raises SpecError: a test never renders without a companion it names."""
        from . import lora

        model, arch, cfg = self.renderer.slot.model, self.renderer.tr.arch, self.renderer.tr.cfg
        distill = {Path(str(p)).name.lower(): what for what, p in (("turbo", cfg.turbo_lora), ("sample", cfg.sample_lora))
                   if p and p != "auto"}
        out = []
        for c in companions:
            report: dict = {}
            try:
                arch.check_lora_file(c["path"], model=model)
                n = lora.attach_extra_lora(model, c["path"], c["strength"],
                                           rename=getattr(arch, "lora_module_name", None),
                                           convert=getattr(arch, "extra_lora_converter", None), report=report)
            except Exception as e:  # noqa: BLE001 - whatever stops one file stops the test, and names it
                log.warning("Also load: %s did not load", c["name"], exc_info=True)
                why = str(e).strip().splitlines()
                raise SpecError(f"Also load: {c['name']} could not be loaded: {why[0] if why else type(e).__name__}") from e
            if not n:
                raise SpecError(f"Also load: {c['name']} matches no layer of this {arch.label} model. Pick a LoRA made "
                                "for it, or remove it.")
            warn = []
            if report.get("missed"):
                warn.append(f"Partial match: {report['missed']} of {n + report['missed']} layers in this file match no "
                            "layer of this model and were left out.")
            if report.get("unread"):
                warn.append(f"{report['unread']} entries of a kind this app cannot apply were ignored "
                            f"({', '.join(report.get('unread_kinds') or [])}).")
            if c["name"].lower() in distill:
                warn.append(f"It is also the run's {distill[c['name'].lower()]} LoRA, so it is applied twice.")
            out.append({"matched": n, "missed": int(report.get("missed") or 0),
                        "unread": int(report.get("unread") or 0), "warning": " ".join(warn) or None})
        lora.set_extras_enabled(model, True)  # (after the last one: the extras are staged and switched on together)
        return out

    def use(self, path: Path, cfg: dict) -> str | None:
        """Plain LoRA / LoKr / LoHa files and soups (comfy / PEFT layouts) become a state built from the file
        (payload_from_file) that Renderer.render's mirror_lora copies into the slots, resizing a layer whose rank
        differs: correct in any contestant order. Layers the file lacks get zeroed copies of the slots' own entries, so
        nothing of the previous contestant stays. A file that route cannot read or that maps to no slot (kohya SDXL
        keys, OFT, DoRA) goes through lora.load_lora_weights, after the slots are put back to the config's rank.
        A layer of the file that has no slot gets one (Renderer.add_layers); what the model has no layer for is left out,
        and the sentence that says so is returned (None: the pictures show the whole file)."""
        import io

        import torch

        from . import lora
        from .archs import get_arch
        from .config import TrainConfig

        tc = TrainConfig.from_dict(trainer_cfg_dict(cfg))
        get_arch(tc).check_lora_file(path, cfg=tc)  # (Anima: a LoRA of the 2.9B's 40 blocks on 28-block Base is refused)
        inj = self.renderer.injected
        state = None
        # (LoHa: its files and its soups, which are plain LoRA files, both read as LoRA / LoKr entries)
        if str(_cfg_get(cfg, "network_type")) in ("lora", "lokr", "loha") and not _cfg_get(cfg, "dora"):
            try:
                state = torch.load(io.BytesIO(payload_from_file(path, cfg, 1.0)), weights_only=True)
            except ValueError:  # OFT / DoRA keys or no layers: not readable without a model
                state = None
        names = sorted(state if state is not None else lora.file_module_names(path))
        found, missing = lora.match_layers(names, inj)
        if missing:
            found, missing = self.renderer.add_layers(names)
        note = None
        if missing and found:
            note = (f"Partial match: {len(missing)} of {len(names)} layers in this file match no layer of this model and "
                    "were left out.")
            log.warning("%s: %s First: %s", Path(path).name, note, ", ".join(missing[:3]))
        if getattr(self, "pristine", None) is None:  # the slots as the Renderer built them: config rank, no weights
            self.pristine = {}
        for name, entry in lora.lora_state({n: m for n, m in inj.items() if n not in self.pristine}).items():
            entry["params"] = {k: torch.zeros_like(v) for k, v in entry["params"].items()}
            self.pristine[name] = entry
        if state is not None:  # (a kohya or Ostris MGIT file names the slots differently: load_lora_weights reads it)
            state = {n: e for n, e in state.items() if n in found} if all(n in inj for n in found) else None
        if state:
            for name, entry in lora.lora_state(inj).items():
                if name not in state:
                    entry["params"] = {k: torch.zeros_like(v) for k, v in entry["params"].items()}
                    state[name] = entry
            self.payload = _dump(state)
            return note
        # load_lora_weights raises on a rank mismatch and a soup may have resized the slots: back to the config's rank
        lora.mirror_lora(lora.lora_snapshots(self.pristine), inj)
        blank_slots(inj)
        combo = combined_layout(path)
        layout = None if combo is not None else rotation_layout(path)
        if combo is not None:  # a combined file: the slots take its kind and its parts' sizes (block, rank, LoKr factor)
            kind, dims = combo
            for m in inj.values():
                if dims["rank"]:  # (before the switch: the shapes follow the rank and the factor)
                    m.rank = int(dims["rank"])
                if dims["factor"]:
                    m.factor = int(dims["factor"])
                m.set_kind(kind, block=dims["block"] or m.block)
        elif layout is not None:  # an OFT / BOFT file: the slots take its kind, block size and stages, not the config's
            kind, block, stages = layout
            for m in inj.values():
                m.set_kind(kind, block=block, stages=stages or m.stages)
        else:  # no rotation in the file: slots an OFT / BOFT / combined config built take this contestant's own kind
            rotations = lora.ROTATION_KINDS + lora.CB.COMBINED_KINDS  # (a DoRA LoRA would otherwise be read into those layers)
            want = str(_cfg_get(cfg, "network_type"))
            if want not in rotations:
                for m in inj.values():
                    if m.kind in rotations:
                        m.set_kind(want, dora=bool(_cfg_get(cfg, "dora")))
        lora.fit_ranks_to_file(inj, path)  # (an EVA LoRA has a rank per layer; other kinds are left alone)
        if lora.load_lora_weights(inj, path) == 0:
            raise ValueError(f"{path}: none of its layers fit this model (wrong base model or layer names?)")
        self.payload = _dump(nora.bake_state(lora.lora_state(inj)))
        return note

    def render(self, jobs: list, strength: float) -> list[str]:
        from . import lora

        lora.set_multiplier(self.renderer.injected, strength)
        images, _ = self.renderer.render(jobs, self.payload)
        return images

    def close(self) -> None:
        from . import renderhelper

        self.renderer = None
        renderhelper.release_gpu()


class PoolRunner:
    """renderpool.RenderPool over two or more GPUs: one worker process per GPU, a round's pictures dealt across them
    (the probes' fixed map). The pool's workers take only a LoRA state, so the payload is built from the file with the
    strength folded in (payload_from_file). A column (one contestant at one strength) is one round, so a STOP waits for
    the round in hand rather than a single picture."""

    def __init__(self, cfg: dict, devices: list[str], test_dir: Path):
        from . import renderpool

        cfg = trainer_cfg_dict(cfg)
        self.pool = renderpool.RenderPool(devices, Path(test_dir) / "pool_logs", "loratest", threading.Event())
        Path(test_dir, "pool_logs").mkdir(parents=True, exist_ok=True)
        if not self.pool.load_all(cfg, renderpool.resolve_model_dir(cfg, devices[0])):
            raise RuntimeError(f"no GPU loaded the model: {self.pool.note()}")
        self.gpus = [s.name or s.device for s in self.pool.live]
        self.path: Path | None = None
        self.cfg: dict = {}

    def use(self, path: Path, cfg: dict) -> None:
        self.path, self.cfg = path, cfg

    def render(self, jobs: list, strength: float) -> list[str]:
        self.pool.run_round(jobs, payload_from_file(self.path, self.cfg, strength), "probe")
        return [str(j.out_path) for j in jobs]

    def close(self) -> None:
        self.pool.close()


def trainer_cfg_dict(cfg: dict) -> dict:
    """A run's config as TrainConfig.from_dict takes it: keys this version no longer has are dropped (a config saved
    by an older version), missing ones take their defaults."""
    import dataclasses

    from .config import TrainConfig

    known = {f.name for f in dataclasses.fields(TrainConfig)}
    out = {k: v for k, v in cfg.items() if k in known}
    from .lora import CONVERTED_KINDS

    if out.get("network_type") in CONVERTED_KINDS:  # DeLoRA, PSOFT, HRA: its file is a plain LoRA, the Renderer
        # builds plain layers to read it (a PSOFT wrapper would need a basis it has no weights for)
        out["network_type"] = "lora"
        out["lora_alpha"] = float(out.get("lora_rank") or TrainConfig.lora_rank)
    return out


def make_runner(cfg: dict, devices: list[str], test_dir: Path):
    return PoolRunner(cfg, devices, test_dir) if len(devices) > 1 else LocalRunner(cfg, devices[0], test_dir)


def make_job(**fields):
    from .trainer import RenderJob

    return RenderJob(**fields)


def render_text(cfg: dict, prompt: str) -> str:
    """A test prompt as prepare_prompts caches it and the Renderer looks it up, under the test's shared config."""
    if not _cfg_get(cfg, "preview_recipe"):
        return prompt
    from .archs import get_arch
    from .config import TrainConfig

    tc = TrainConfig.from_dict(trainer_cfg_dict(cfg))
    return get_arch(tc).preview_prompt(tc, prompt)


def prepare_prompts(cfg: dict, prompts: list[str], device: str) -> None:
    """Cache the prompts' text embeds under the first contestant's config (with_downloads' of it), as the trainer does before probes: the
    Renderer has no text encoder and reads each prompt (and the negative) from the cache. A prompt already there costs
    nothing; otherwise the text encoder is loaded, the missing ones are encoded and it is unloaded again before the
    sampling model loads."""
    from . import renderhelper
    from .archs import get_arch
    from .config import TrainConfig
    from .dataset import cache_text, text_cache_path
    from .trainer import free_cuda, unload_model

    tc = TrainConfig.from_dict({**trainer_cfg_dict(cfg), "device": device})
    arch = get_arch(tc)
    # the negative Renderer.render asks for (Trainer.negative_prompt('probe') for stills): the config's, else the arch's
    wanted = [arch.preview_prompt(tc, p) for p in prompts] + [arch.preview_negative(tc)]
    rc = arch.sampling_text_cfg(tc)  # the renders read the cache of the model that renders them (Anima Turbo's own)
    if not any(not text_cache_path(rc, p).exists() for p in wanted):
        return
    folder = rc.resolved_cache_dir()
    if rc.cache_dir or folder.parent.is_dir():  # (a dataset folder that is gone is not made again)
        (folder / "text").mkdir(parents=True, exist_ok=True)
    model_dir = arch.resolve_for_config(tc)
    te, tok = arch.get_text_encoder(rc, model_dir)
    cache_text([], rc, te, tok, extra_prompts=wanted, encode_batch_fn=arch.encode_prompts)
    unload_model(te)
    del te, tok
    free_cuda()
    renderhelper.release_gpu()


def cook_soup(paths: list[Path], out: Path, weights: list[float], cfg: dict, device: str = "cpu") -> dict:
    """soup.make_soup on the CPU: exact (rank 0) for LoRA files, the config's rank for LoKr (not low-rank), its square
    for LoHa (a LoHa's change reaches rank r^2)."""
    from . import soup

    kind = str(_cfg_get(cfg, "network_type"))
    rank = 0 if kind == "lora" else int(_cfg_get(cfg, "lora_rank") or 32)
    if kind == "loha":
        rank = rank * rank
    out.parent.mkdir(parents=True, exist_ok=True)
    return soup.make_soup([str(p) for p in paths], out, rank=rank, weights=weights, device=device)


# ---------------------------------------------------------------- the real scorer


def _load_core(base: Path):
    """comfyui/rulztrainer_likeness/core.py by path: the nodes' own scoring code (references, the scale, per-image
    scores) with no ComfyUI imports; importing the package would run its __init__ and need ComfyUI's modules."""
    import importlib.util

    path = next((q for q in (Path(base) / "comfyui" / "rulztrainer_likeness" / "core.py",
                             INSTALL_DIR / "comfyui" / "rulztrainer_likeness" / "core.py") if q.is_file()),
                Path(base) / "comfyui" / "rulztrainer_likeness" / "core.py")
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: the likeness scoring code is not in this install")
    spec = importlib.util.spec_from_file_location("rulztrainer_likeness_core", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class LikenessScorer:
    """Scores a picture on the trainer's likeness scale: the face (ArcFace or antelopev2), the gold face, the body, the
    face / body weighting (likeness.combine) of the run `from_contestant` came from. `scale` and `note` say which scale
    the numbers are on. Pictures of kind "face" get no body score, kind "body" no face score."""

    def __init__(self, plan: Plan, scale: str, note: str | None, face_refs: list[str], body_refs: list[str],
                 device: str):
        from .likeness import combine

        self.combine = combine
        cfg = next(f["cfg"] for f in plan.files if f["id"] == plan.from_id)
        core = self.core = _load_core(plan.base)
        notes = [note] if note else []
        body_kind = str(_cfg_get(cfg, "body_score") or "appearance")
        if body_kind not in ("appearance", "proportions"):
            if body_refs:
                notes.append(f"body_score {body_kind} is not available in tests: no body scores.")
            body_refs = []
        gold = str(_cfg_get(cfg, "face_gold") or "auto")
        job = None
        if scale == "run":  # decide_scale read it already; "auto" gold is the recognizer the run recorded
            first = next(f for f in plan.files if f["id"] == plan.from_id)
            job = core.job_scale(first.get("scale_dir") or first["config_path"].parent)
        if gold == "auto":
            gold = str(job.get("gold_name") or "facenet") if job else "adaface"
        elif gold in ("off", "none", ""):
            gold = "off"
        self.refs = core.build_references(
            face_refs, body_refs, face_provider=str(_cfg_get(cfg, "face_provider") or "cpu"),
            det_size=int(_cfg_get(cfg, "face_det_size") or 640), body_kind=body_kind if body_refs else "appearance",
            body_backend=str(_cfg_get(cfg, "body_backend") or "mediapipe+sam3"), body_device=device,
            sam3_model=str(_cfg_get(cfg, "sam3_model") or "facebook/sam3"),
            models_dir=str(plan.base / str(_cfg_get(cfg, "models_dir") or "models")), gold=gold,
            face_model_name=str(_cfg_get(cfg, "face_model") or "buffalo_l"))
        self.scale_info = core.build_scale(self.refs, normalize=True, job=job)
        self.fw, self.bw = float(_cfg_get(cfg, "face_weight")), float(_cfg_get(cfg, "body_weight"))
        self.gold_select = bool(_cfg_get(cfg, "face_gold_select"))
        self.scale = scale
        self.scale_note = " ".join(notes) or None
        self.notes = self.refs.notes

    def score(self, path: Path, kind: str) -> dict:
        rows = self.core.score_rows(self.refs, [(Path(path).name, path)])
        if kind == "face":
            rows[0]["body_raw"] = None
        elif kind == "body":
            rows[0]["face_raw"] = rows[0]["gold_raw"] = None
        r = self.core.apply_scale(rows, self.scale_info, self.fw, self.bw, self.gold_select)[0]
        return {"face": r["face"], "body": r["body"], "gold": r["gold"], "combined": r["overall"]}

    def frame(self, path: Path, expect: str) -> dict | None:
        """The picture's framing (promptcheck.read_frame), from the face boxes score() has just found and the body
        scorer's pose; None without a face reference. Read while the models are loaded: close() drops them."""
        from . import promptcheck

        if self.refs is None or self.refs.face is None:
            return None
        return promptcheck.read_frame(path, expect, self.refs.face, self.refs.body)

    def close(self) -> None:
        self.refs = None


def make_scorer(plan: Plan, scale: str, note: str | None, face_refs: list[str], body_refs: list[str]):
    return LikenessScorer(plan, scale, note, face_refs, body_refs, plan.devices[0])


def make_copy_checker(models_dir: str, provider: str):
    """The SSCD copy check for testmeasures, on the face scorer's device as in training (the CPU by default)."""
    import torch

    from . import facesim
    from .copycheck import CopyChecker

    index = facesim.cuda_index(provider)
    return CopyChecker(models_dir, f"cuda:{index}" if index is not None and torch.cuda.is_available() else "cpu")


@dataclass
class Hooks:
    """Everything the run reaches a GPU, a model or a scorer through. The defaults are the real implementations; a test
    passes fakes (a runner that writes small pictures, a scorer that reads a number from the file name)."""
    read_config: Callable | None = None
    make_runner: Callable | None = None  # (cfg, devices, test_dir) -> runner: .gpus, .use(path, cfg), .render(jobs, strength), .close()
    make_job: Callable | None = None  # (**RenderJob fields)
    prepare_prompts: Callable | None = None  # (cfg, prompts, device)
    fetch_models: Callable | None = None  # (cfg, say) -> cfg with its downloads named (with_downloads)
    cook_soup: Callable | None = None  # (paths, out, weights, cfg) -> report
    make_scorer: Callable | None = None  # (plan, scale, note, face_refs, body_refs) -> scorer: .score(path, kind) -> dict, .close()
    # (a scorer may also have .frame(path, expect) -> promptcheck.frame_of(...) for the framing measure)
    make_copy_checker: Callable | None = None  # (models_dir, face_provider) -> copycheck.CopyChecker
    release_gpu: Callable | None = None
    status_every: float = STATUS_EVERY

    def filled(self) -> "Hooks":
        def release():
            from .renderhelper import release_gpu

            release_gpu()

        return Hooks(read_config=self.read_config or read_config, make_runner=self.make_runner or make_runner,
                     make_job=self.make_job or make_job, prepare_prompts=self.prepare_prompts or prepare_prompts,
                     fetch_models=self.fetch_models or with_downloads,
                     cook_soup=self.cook_soup or cook_soup, make_scorer=self.make_scorer or make_scorer,
                     make_copy_checker=self.make_copy_checker or make_copy_checker,
                     release_gpu=self.release_gpu or release, status_every=self.status_every)


# ---------------------------------------------------------------- results


def _mean(values: list[float]):
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _r(v):
    return None if v is None else round(float(v), 2)


def build_columns(cells: list[dict], order: list[str]) -> list[dict]:
    """One column per (contestant, strength) that has cells: the means over its scored cells, n = how many cells have a
    combined score. Contestants in the grid's order, strengths ascending."""
    groups: dict[tuple, list[dict]] = {}
    for c in cells:
        groups.setdefault((c["contestant"], c["strength"]), []).append(c)
    columns = []
    for (cid, s), cs in sorted(groups.items(), key=lambda kv: (order.index(kv[0][0]), kv[0][1])):
        col = {"contestant": cid, "strength": s}
        for k in ("face", "body", "gold", "combined"):
            col[k] = _mean([c[k] for c in cs])
        col["n"] = sum(c["combined"] is not None for c in cs)
        columns.append(col)
    return columns


def pick_best(columns: list[dict], order: list[str]) -> tuple[dict, dict | None]:
    """({contestant: its best strength}, the winner column). The highest column `combined`; ties (to six decimals) go to
    the lower strength, then the earlier contestant. A contestant or test with no scored column gets None."""
    def key(c):
        return (-round(c["combined"], 6), c["strength"], order.index(c["contestant"]))

    scored = [c for c in columns if c["combined"] is not None]
    best = {cid: None for cid in order}
    for cid in order:
        mine = [c for c in scored if c["contestant"] == cid]
        if mine:
            best[cid] = min(mine, key=key)["strength"]
    winner = min(scored, key=key) if scored else None
    return best, winner


def _round_cells(cells: list[dict]) -> list[dict]:
    """The cells as written: scores rounded to two decimals (aggregating and ranking use the full values)."""
    return [{**c, **{k: _r(c[k]) for k in ("face", "body", "gold", "combined", "clarity") if k in c},
             **({"copy": _copy_r(c["copy"])} if "copy" in c else {})} for c in cells]


def _copy_r(v):
    return None if v is None else round(float(v), 4)  # (a cosine, as the training probes log it)


def _round_columns(columns: list[dict]) -> list[dict]:
    return [{**c, **{k: _r(c[k]) for k in ("face", "body", "gold", "combined", "clarity") if k in c},
             **({"copy": _copy_r(c["copy"])} if "copy" in c else {})} for c in columns]


# ---------------------------------------------------------------- the run


def refuse(test_dir: Path, test_id: str, reason: str) -> int:
    StatusWriter(test_dir, test_id).update(state="refused", reason=reason)
    log.error("Refused: %s", reason)
    return 1


def tail_of(text: str, lines: int = 12) -> str:
    return "\n".join(text.strip().splitlines()[-lines:])


DONE_CELLS = "done_cells.json"  # keep: the pictures rendered so far, written after each one
FETCHED_KEY = "model_files_fetched"  # in results.json and done_cells.json: rendered with with_downloads(). Before 5.31.1
#                                      a run's "auto" turbo LoRA was left out, and such pictures do not mix with new ones


def kept_companions(test_dir: Path, companions: list[dict]) -> list[dict] | None:
    """keep with nothing left to render: the companions as an earlier run of this test recorded them (how much of each
    matched), or None."""
    for name in ("results.json", DONE_CELLS):
        try:
            data = read_json(test_dir / name)
        except (OSError, ValueError):
            continue
        rows = data.get("companions") if isinstance(data, dict) else None
        if isinstance(rows, list) and companion_sig(rows) == companion_sig(companions):
            return rows
    return None


def drop_other_records(test_dir: Path, companions: list[dict]) -> None:
    """Before pictures are rendered: an earlier run's results.json or done_cells.json made with other companions goes.
    This run overwrites its pictures, so if it ends early a later keep must not take them for that run's."""
    for name in ("results.json", DONE_CELLS):
        path = test_dir / name
        try:
            data = read_json(path)
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and companion_sig(data.get("companions")) != companion_sig(companions):
            path.unlink(missing_ok=True)


def kept_cells(test_dir: Path, contestants: list[dict], companions: list[dict] | None = None,
               fetched: bool = False) -> dict[tuple, dict]:
    """keep: the pictures of an earlier run of this test that still count, by (contestant, strength, prompt, seed): in
    its results.json or done_cells.json, the picture still there, made from the same file (its SHA-256) with the same
    companions ({sha256, strength}). fetched: only pictures rendered with the files the settings leave to a download."""
    sha = {c["id"]: c["sha256"] for c in contestants}
    found: list[dict] = []
    for name in ("results.json", DONE_CELLS):
        try:
            data = read_json(test_dir / name)
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not isinstance(data.get("cells"), list):
            continue
        if companion_sig(data.get("companions")) != companion_sig(companions or []):
            continue
        if fetched and data.get(FETCHED_KEY) is not True:
            continue
        made = {c.get("id"): c.get("sha256") for c in data.get("contestants") or [] if isinstance(c, dict)}
        for c in data["cells"]:
            if isinstance(c, dict):
                found.append({**c, "sha256": c.get("sha256") or made.get(c.get("contestant"))})
    out = {}
    for c in found:
        try:
            cid, s, pi, seed = c["contestant"], float(c["strength"]), int(c["prompt"]), int(c["seed"])
        except (KeyError, TypeError, ValueError):
            continue
        rel = image_rel(cid, s, pi, seed)
        if cid in sha and c.get("sha256") == sha[cid] and c.get("image") == rel and (test_dir / rel).is_file():
            out[(cid, strength_name(s), pi, seed)] = {"contestant": cid, "strength": s, "prompt": pi, "seed": seed,
                                                       "image": rel}
    return out


def run(test_dir, base: Path | None = None, hooks: Hooks | None = None, keep: bool = False) -> int:
    """Run one test to its end: refusals, soups, render, score, results.json. Returns the exit status (0 done or
    stopped; 1 refused or failed). The state is in status.json throughout. keep: the pictures an earlier run of this
    test finished (kept_cells) are not rendered again, and each new one is listed in done_cells.json as it is made."""
    test_dir = Path(test_dir)
    base = Path(base or INSTALL_DIR)
    h = (hooks or Hooks()).filled()
    try:
        spec = read_json(test_dir / "spec.json")
    except (OSError, ValueError) as e:
        return refuse(test_dir, test_dir.name, f"spec.json: cannot read it ({e})")
    test_id = spec.get("test_id") if isinstance(spec, dict) and isinstance(spec.get("test_id"), str) else test_dir.name
    try:
        plan = validate(spec, base, folder_name=test_dir.name, config_reader=h.read_config)
    except SpecError as e:
        return refuse(test_dir, test_id, str(e))

    status = StatusWriter(test_dir, test_id, every=h.status_every)
    status.update(state="loading", total=plan.total, current="starting")
    status.start()
    started = time.time()
    try:
        return _run(test_dir, plan, h, status, started, keep)
    except SpecError as e:  # found after the soups were cooked, still before any GPU work
        status.finish("refused", reason=str(e))
        return 1
    except Exception:  # noqa: BLE001 - whatever it is ends the test as failed, with the traceback's end
        text = traceback.format_exc()
        log.error("The test failed:\n%s", text)
        status.finish("failed", error=tail_of(text))
        return 1
    finally:
        status._stop.set()


def pool_layer_check(plan: Plan, paths: dict[str, Path]) -> None:
    """Two or more GPUs send each worker a state built from the file alone (payload_from_file), and a worker keeps its
    previous weights in any layer the state lacks; the parent has no slots to complete it from. So every contestant
    and soup must have the same set of layers (they share lora_targets and lora_blocks, so in practice they do), or the
    test is refused before any GPU work. A layer the workers' model lacks still fails the round with the worker's error
    (the parent cannot see the slots to check that earlier). One GPU has no such limit: LocalRunner completes the state
    from its own slots."""
    from . import soup

    layers: dict[str, frozenset] = {}
    for cid, path in paths.items():
        try:
            layers[cid] = frozenset(soup.read_ingredient(path))
        except Exception as e:  # noqa: BLE001
            raise SpecError(f"devices: {path.name} ({cid}) cannot be read for a multi-GPU test: {e}") from e
    first = next(iter(layers))
    for cid, got in layers.items():
        if got != layers[first]:
            raise SpecError(f"devices: {cid} and {first} do not have the same layers ({len(got)} against "
                            f"{len(layers[first])}); with two or more GPUs every LoRA must cover the same layers "
                            "(use one device)")


def _run(test_dir: Path, plan: Plan, h: Hooks, status: StatusWriter, started: float, keep: bool = False) -> int:
    order = [c["id"] for c in plan.contestants]
    paths: dict[str, Path] = {f["id"]: f["lora_path"] for f in plan.files}

    # contestants as they are in the results (file hashes first: they are what the test is about)
    out_contestants = []
    for f in plan.files:
        out_contestants.append({"id": f["id"], "label": f["label"], "lora": f["lora"], "sha256": sha256_of(f["lora_path"]),
                                "kind": "file"})
    companions = [{"name": c["name"], "sha256": sha256_of(c["path"]), "strength": c["strength"]}
                  for c in plan.companions]
    # soups: cooked on the CPU before any GPU work
    for s in plan.soups:
        status.update(state="loading", current=f"cooking soup {s['id']}")
        out = test_dir / s["out"]
        h.cook_soup([paths[o] for o in s["of"]], out, s["weights"], plan.cfg_of(s["of"][0]))
        paths[s["id"]] = out
        out_contestants.append({"id": s["id"], "label": s["label"], "lora": s["out"], "sha256": sha256_of(out),
                                "kind": "soup", "of": s["of"], "weights": s["weights"]})

    if len(plan.devices) > 1:
        pool_layer_check(plan, paths)
    for note in plan.notes:  # (merge_loras: a file trained on other merged LoRAs than this test renders on)
        log.warning("%s", note)
    cfg = dict(plan.files[0]["cfg"])
    settings = render_settings(plan)
    if (plan.spec.get("render") or {}).get("negative") is not None:
        cfg["sample_negative"] = settings["negative"]
    once = without_once(plan.spec, plan.strengths)
    kept = kept_cells(test_dir, out_contestants, companions, fetched=leaves_files(cfg)) if keep else {}
    shas = {c["id"]: c["sha256"] for c in out_contestants}
    pairs = [(pi, seed) for pi in range(len(plan.prompts)) for seed in plan.seeds]

    def wanted(cid: str, strength: float) -> bool:
        return not (once and strength_name(strength) == strength_name(0.0) and cid != order[0])

    def todo(cid: str) -> bool:
        return any((cid, strength_name(s), pi, seed) not in kept
                   for s in plan.strengths if wanted(cid, s) for pi, seed in pairs)

    # a run again in the same folder (--keep-done) starts its warnings afresh: each file says its own again when it is
    # loaded. A file whose pictures are all kept is not loaded, so what was said of it stays
    notes = list(plan.notes) + [n for n in status.data.get("notes") or [] if n not in plan.notes
                                and any(str(n).startswith(f"{cid}: ") and not todo(cid) for cid in order)]
    if notes or status.data.get("notes"):
        status.update(notes=notes)
    runner = None
    if any(todo(cid) for cid in order):  # (every picture kept: no model is loaded)
        cfg = h.fetch_models(cfg, lambda text, share=None: status.update(state="loading", current=str(text)))
        status.update(state="loading", current="caching the prompts' text")
        h.prepare_prompts(cfg, plan.prompts, plan.devices[0])
        status.update(state="loading", current="loading the model")
        runner = h.make_runner(cfg, plan.devices, test_dir)
    stopped = False
    render_seconds = 0.0
    cells: list[dict] = []
    try:
        if companions and runner is None:  # every picture kept: what the run that made them recorded
            companions = kept_companions(test_dir, companions) or companions
        elif companions:
            status.update(state="loading", current="loading the extra LoRAs")
            attach = getattr(runner, "load_companions", None)
            if attach is None:
                raise SpecError("Also load works with one GPU for now: tick one GPU, or remove the extra LoRAs.")
            companions = [{**c, **r} for c, r in zip(companions, attach(plan.companions), strict=True)]
        warnings = [f"{c['name']}: {c['warning']}" for c in companions if c.get("warning")]
        for text in warnings:
            log.warning("Also load: %s", text)
        if warnings:
            status.update(notes=notes + warnings)
        if runner is not None:
            drop_other_records(test_dir, companions)
        status.update(state="rendering")
        for cid in order:
            if stopped:
                break
            if todo(cid):
                partial = runner.use(paths[cid], plan.cfg_of(cid))
                if partial:
                    status.update(notes=[*(status.data.get("notes") or []), f"{cid}: {partial}"])
            for strength in plan.strengths:
                if stopped:
                    break
                if not wanted(cid, strength):
                    continue
                # the pool renders a whole column per round; one GPU renders picture by picture
                batches = [pairs] if len(plan.devices) > 1 else [[p] for p in pairs]
                for batch in batches:
                    if (test_dir / "STOP").exists():
                        stopped = True
                        break
                    for pi, seed in batch:
                        k = (cid, strength_name(strength), pi, seed)
                        if k in kept:
                            cells.append({**kept[k], "strength": strength})
                            status.update(done=status.data["done"] + 1)
                    batch = [(pi, seed) for pi, seed in batch if (cid, strength_name(strength), pi, seed) not in kept]
                    if not batch:
                        continue
                    jobs = []
                    for pi, seed in batch:
                        rel = image_rel(cid, strength, pi, seed)
                        (test_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                        jobs.append(h.make_job(
                            prompt=render_text(cfg, plan.prompts[pi]), width=int(settings["width"]), height=int(settings["height"]),
                            steps=int(settings["steps"]), cfg_scale=float(settings["cfg"]), seed=int(seed),
                            out_path=test_dir / rel, label=f"{cid} at {strength_name(strength)}, prompt {pi}, seed {seed}",
                            kind=plan.kinds[pi] if plan.kinds[pi] != "both" else "sample",
                            shown=plan.prompts[pi]))
                    t0 = time.time()
                    runner.render(jobs, strength)
                    took = time.time() - t0
                    render_seconds += took
                    for pi, seed in batch:
                        cells.append({"contestant": cid, "strength": strength, "prompt": pi, "seed": seed,
                                      "image": image_rel(cid, strength, pi, seed)})
                        status.picture_done(took / len(batch),
                                            f"{cid} at {strength_name(strength)}, prompt {pi}, seed {seed}")
                    if keep:
                        write_json(test_dir / DONE_CELLS, {"version": RESULTS_VERSION, FETCHED_KEY: True, "cells": [
                            {**c, "sha256": shas[c["contestant"]]} for c in cells],
                            **({"companions": companions} if companions else {})})
                    if (test_dir / "STOP").exists():  # one that came while this batch was in hand, the last included
                        stopped = True
                        break
        gpus = list(getattr(runner, "gpus", []))
    finally:
        if runner is not None:
            runner.close()
        h.release_gpu()

    # score what exists
    status.update(state="scoring", current="scoring the pictures")
    scale, note = decide_scale(plan)
    face_refs, body_refs = resolve_refs(plan)
    scorer = h.make_scorer(plan, scale, note, face_refs, body_refs) if (face_refs or body_refs) else None
    expects = [promptcheck.guess_expect(p) for p in plan.prompts]
    frames: dict[str, dict | None] = {}  # the framing of each picture, read while the face model is loaded
    frame_problem = "No face reference, so the framing could not be read."
    try:
        if scorer is not None:
            scale, note = getattr(scorer, "scale", scale), getattr(scorer, "scale_note", note)
            read_frame = getattr(scorer, "frame", None)
            if read_frame is not None and face_refs:
                frame_problem = None
            for n, cell in enumerate(cells):
                status.update(current=f"scoring {n + 1} of {len(cells)}")
                s = scorer.score(test_dir / cell["image"], plan.kinds[cell["prompt"]])
                cell.update({k: s.get(k) for k in ("face", "body", "gold", "combined")})  # full precision
                if read_frame is not None and expects[cell["prompt"]]:
                    try:  # its own try: a framing that cannot be read never fails the scoring
                        frames[cell["image"]] = read_frame(test_dir / cell["image"], expects[cell["prompt"]])
                    except Exception as e:  # noqa: BLE001
                        if frame_problem is None:
                            log.warning("LoRA test: could not read a picture's framing (%s)", e)
                        frame_problem = f"The framing could not be read: {str(e)[:200]}"
        else:
            for cell in cells:
                cell.update(face=None, body=None, gold=None, combined=None)
            note = (note + " " if note else "") + "No references: the pictures are not scored."
    finally:
        if scorer is not None and hasattr(scorer, "close"):
            scorer.close()
        h.release_gpu()

    columns = build_columns(cells, order)
    best, winner = pick_best(columns, order)
    # framing, clarity and copies, and the advice they give (testmeasures.py): extra keys; the winner is not theirs
    status.update(current="measuring framing, clarity and copies of training photos")
    configs = {f["id"]: [f["cfg"]] for f in plan.files}
    configs.update({s["id"]: [plan.cfg_of(o) for o in s["of"]] for s in plan.soups})
    measures, suggested = testmeasures.measure(
        test_dir, cells, columns, order=order, expects=expects, full=len(pairs), frames=frames,
        why_no_frames=frame_problem, configs=configs, base=plan.base, make_checker=h.make_copy_checker,
        complete=not stopped, companions=bool(companions))
    h.release_gpu()
    results = {
        "version": RESULTS_VERSION, FETCHED_KEY: True, "test_id": plan.spec["test_id"], "complete": not stopped, "scale": scale,
        "scale_note": note, "contestants": out_contestants, "cells": _round_cells(cells),
        "columns": _round_columns(columns),
        "best_strength": best, "measures": measures, "suggested": suggested,
        **({"companions": companions} if companions else {}),
        "winner": None if winner is None else {"contestant": winner["contestant"], "strength": winner["strength"],
                                               "combined": _r(winner["combined"])},
        "render": {"width": settings["width"], "height": settings["height"], "steps": settings["steps"],
                   "cfg": settings["cfg"], "seconds": round(render_seconds, 1), "gpus": gpus}}
    write_json(test_dir / "results.json", results)
    status.finish("stopped" if stopped else "done", current=None)
    return 0


# ---------------------------------------------------------------- new / list and the command line


def cmd_new(spec_text: str, base: Path | None = None, config_reader=None) -> str:
    """Validate a spec, make output/_tests/<test_id>/ with spec.json (test_id, created and version filled when missing)
    and a queued status.json; returns the test_id. SpecError when the spec is refused (nothing is made)."""
    base = Path(base or INSTALL_DIR)
    try:
        spec = json.loads(spec_text)
    except ValueError as e:
        raise SpecError(f"spec: not valid JSON ({e})") from e
    if not isinstance(spec, dict):
        raise SpecError("spec: not a JSON object")
    spec.setdefault("version", SPEC_VERSION)
    if not spec.get("test_id"):
        spec["test_id"] = new_test_id()
    spec.setdefault("created", utc_now())
    validate(spec, base, config_reader=config_reader)
    folder = tests_root(base) / spec["test_id"]
    if folder.exists():
        raise SpecError(f"test_id: {spec['test_id']} already exists")
    folder.mkdir(parents=True)
    write_json(folder / "spec.json", spec)
    status = StatusWriter(folder, spec["test_id"])
    status.data.pop("pid_created", None)
    status.data["pid"] = None  # nothing runs yet (set directly: update never writes a pid back to null)
    status.update(state="queued", total=0)
    return spec["test_id"]


def list_tests(base: Path | None = None) -> list[dict]:
    """One entry per test folder, newest first: id, name, state, created (state as readers show it: a dead pid is
    failed). A folder without a readable spec is listed by its name with state unknown."""
    root = tests_root(base)
    out = []
    dirs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True) if root.is_dir() else []
    for d in dirs:
        try:
            spec, _ = read_json_slim(d / "spec.json", SPEC_KEYS)
        except (OSError, ValueError):
            spec = {}
        try:  # (each file is parsed once per change; the state is worked out afresh: a pid dies, a queued test ages)
            status, st = read_json_slim(d / "status.json", STATUS_KEYS)
            state = effective_state(status, age=time.time() - st.st_mtime)
        except (OSError, ValueError):
            state = "unknown"
        out.append({"id": d.name, "test_id": d.name, "name": spec.get("name"), "state": state,
                    "created": spec.get("created")})
    forget_slim_rows(root, {d.name for d in dirs})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rulztrainer.loratest", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("new", help="validate a spec and make its test folder")
    p.add_argument("--spec", required=True, help="the spec JSON file ('-' reads stdin)")
    p = sub.add_parser("run", help="run a test folder")
    p.add_argument("test_dir")
    p.add_argument("--keep-done", action="store_true", help="keep the pictures an earlier run of this test finished")
    sub.add_parser("list", help="one JSON line per test")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if args.cmd == "new":
        text = sys.stdin.read() if args.spec == "-" else Path(args.spec).read_text(encoding="utf-8")
        try:
            print(cmd_new(text))
        except SpecError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 1
        return 0
    if args.cmd == "list":
        for t in list_tests():
            print(json.dumps(t, ensure_ascii=False))
        return 0
    return run(args.test_dir, keep=args.keep_done)


if __name__ == "__main__":
    sys.exit(main())
