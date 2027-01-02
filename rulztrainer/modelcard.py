"""Model card: a Hugging Face model card and Civitai text for one LoRA of a finished local run, written into
<job folder>/card/, and an optional upload of exactly that folder's files to Hugging Face.

    card/card.json     manifest (the folder contract shared with HF Manager: format, version, source_lora, upload,
                       written, trainer_version)
    card/README.md     the Hugging Face card (YAML front matter + markdown)
    card/civitai.txt   the fields Civitai's upload form asks for, for pasting (never uploaded)
    card/<repo_file>   a copy of the chosen LoRA with a cleaned safetensors header (tensors untouched)
    card/images/sample_NN.png   the sample images the user ticked, neutral names, no PNG text chunks or EXIF

Nothing personal may end up in a card: the header is cleaned, the images re-saved, and privacy_scan() reads what is on
disk (README.md and civitai.txt may be edited by hand after writing) for paths, the job and dataset folder names, the
user name, e-mail addresses and tokens. It runs at the end of write_card() and again right before an upload.
Nothing here uses a GPU or touches a model: a LoRA's header is read and rewritten as bytes.
"""
from __future__ import annotations

import contextlib
import getpass
import hashlib
import json
import os
import re
import shutil
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__
from . import combined as CB
from . import runreport
from .history import probe_racer
from .savemeta import _clean, _is_path

_HUB = ("CommitOperationAdd", "HfApi")


def __getattr__(name: str):
    """CommitOperationAdd and HfApi, names of this module so a test can replace them (None without huggingface_hub).
    huggingface_hub is imported when one is first asked for, not with this module: the WebUI imports it at every start,
    and only repo_state() and upload_card() reach the hub."""
    if name not in _HUB:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        import huggingface_hub

        value = getattr(huggingface_hub, name)
    except Exception:  # noqa: BLE001
        value = None
    return globals().setdefault(name, value)


def _hub(name: str):
    """One of _HUB as this module has it now (__getattr__ is asked for modelcard.X, not for a plain X in here)."""
    return globals()[name] if name in globals() else __getattr__(name)


FORMAT = "rulz-model-card"
VERSION = 1
CARD_DIR = "card"
LICENSES = {  # the choices offered (HF licence ids); "" = not chosen
    "": "Not chosen (the card says it follows the base model's licence)", "other": "Other (name and link below)", "apache-2.0": "Apache 2.0",
    "mit": "MIT", "openrail++": "OpenRAIL++", "creativeml-openrail-m": "CreativeML OpenRAIL-M",
    "cc-by-nc-4.0": "CC BY-NC 4.0", "flux-1-dev-non-commercial-license": "FLUX.1 [dev] Non-Commercial License"}
# base model names Civitai's form offers, where the mapping is certain (anything else is sent as "Other")
CIVITAI_BASES = {"sdxl": "SDXL 1.0", "flux2_klein": "Flux.2 Klein 9B", "flux2_klein4b": "Flux.2 Klein 4B"}
_VIDEO_ARCHS = ("wan22", "ltx")  # by prefix
_VIDEO_NAMES = ("minimax_h3", "pan2")  # whole names: minimax_h3_image makes images
_PLAIN = {"output", "outputs", "jobs", "job", "runs", "run", "train", "training", "trainer", "data", "models", "model",
          "loras", "lora", "users", "user", "home", "desktop", "documents", "downloads", "coding", "ai", "temp", "tmp",
          "projects", "apps", "app", "work", "workspace", "src", "code", "rulztrainer", "rulz", "repos", "git",
          "appdata", "local", "claude", "worktrees", "images", "image", "dataset", "datasets", "photos", "pics",
          "input", "inputs", "img", "imgs", "files", "samples", "probes", "card",
          # names every card says itself (an install or output folder under ComfyUI's is common)
          "comfyui", "civitai", "hugging face", "huggingface", "rulz ai trainer", "rulz-ai-trainer", "rulz_ai_trainer"}


class CardError(Exception):
    """A card that cannot be made or uploaded; the message says why. `problems` holds privacy problems if any."""

    def __init__(self, message: str, problems: list | None = None):
        super().__init__(message)
        self.problems = problems or []


CARD_BUSY = "This run's card is being written or uploaded; wait for that to finish."
CARD_EXISTS = "This run already has a card folder; confirm that it is replaced."
# what an upload that failed did (UploadFailed.outcome), from the phase it reached, never from the error's text
FAILED_NOTHING = "failed_nothing_uploaded"  # before the repo was created or a commit started
CREATED_NOTHING = "repo_created_nothing_uploaded"  # the new repo was made, the commit was refused or never began
MAY_HAVE = "may_have_uploaded"  # the commit started and its end is not known (a timeout, a broken connection)
REPO_MAY_EXIST = "repo_may_exist_nothing_uploaded"  # creating the repo failed without a clear answer; no commit began
HUB_TIMEOUT = 30.0  # seconds for repo_info (huggingface_hub's create_repo / create_commit take no timeout)


class CardBusy(CardError):
    """The run's card lock is held: a write or an upload of this run's card is going on (either page)."""

    def __init__(self, message: str = CARD_BUSY):
        super().__init__(message)


class CardExists(CardError):
    """write_card(replace=False) found a card folder there."""

    def __init__(self, message: str = CARD_EXISTS):
        super().__init__(message)


class UploadFailed(CardError):
    """An upload that went wrong after its checks; .outcome says what may be on the hub (FAILED_NOTHING,
    CREATED_NOTHING, REPO_MAY_EXIST or MAY_HAVE)."""

    def __init__(self, message: str, outcome: str):
        super().__init__(message)
        self.outcome = outcome


_card_locks: dict[str, threading.Lock] = {}
_card_locks_guard = threading.Lock()


def _lock_key(job_dir, name: str | None = None) -> str:
    try:
        p = Path(job_dir).resolve()
    except OSError:
        p = Path(job_dir).absolute()
    # (the name normcased too: `A` and `a` are one folder on Windows, so one lock)
    return os.path.normcase(str(p)) + (f"\0{os.path.normcase(name)}" if name else "")


def card_lock(job_dir, name: str | None = None) -> threading.Lock:
    """The one lock of a run's card (keyed by its job folder): write_card and upload_card hold it, on both pages, so a
    card is never rebuilt while it is uploaded and two writes never mix. name: a race configuration's card
    (card/_configs/<name>/, the new UI's release 4e), with a lock of its own per (job folder, name)."""
    key = _lock_key(job_dir, name)
    with _card_locks_guard:
        return _card_locks.setdefault(key, threading.Lock())


CONFIGS_DIR = "_configs"  # card/_configs/<name>/: the race configurations' cards, a namespace of their own


def card_dir(job_dir, name: str | None = None) -> Path:
    """<job_dir>/card, or a race configuration's <job_dir>/card/_configs/<name> (the caller checks the name first).
    The configurations' cards live under card/_configs/, never beside the run's own entries (README.md, images/ ...),
    so no name (`images`, `IMAGES`, `README.md`) can land on them; the run's own card never reads, lists, serves,
    clears or uploads card/_configs/ (only its files and images/)."""
    return Path(job_dir) / CARD_DIR / CONFIGS_DIR / name if name else Path(job_dir) / CARD_DIR


def card_exists(job_dir, name: str | None = None) -> bool:
    """Is there a card (or what is left of one) of the run, or of a race configuration (name)? The run's own card is
    its files in card/ and card/images/; a configuration's card/_configs/<name>/ folder beside them is not the run's."""
    card = card_dir(job_dir, name)
    if name or not card.is_dir():
        return card.exists()
    try:
        return any(p.is_file() or p.name == "images" for p in card.iterdir())
    except OSError:
        return True


def _clear_run_card(card: Path) -> None:
    """The run's own card files taken away before a new one is written: the files in card/ and card/images/, never
    a race configuration's card/_configs/<name>/ folder beside them (each has a lock and an upload of its own)."""
    if not card.is_dir():
        if card.exists():
            card.unlink()
        return
    for p in list(card.iterdir()):
        if p.is_symlink():
            try:
                p.unlink()
            except OSError:  # (a directory link on Windows)
                os.rmdir(p)
        elif p.is_dir():
            if p.name == "images":
                shutil.rmtree(p)
        else:
            p.unlink()


@contextlib.contextmanager
def holding_card(job_dir, held: bool = False, name: str | None = None):
    """The card lock of job_dir (and name: a race configuration's) for one write or upload, taken without waiting
    (CardBusy when it is held). held: the caller holds it already (the new UI's background upload) and releases it
    itself."""
    if held:
        yield
        return
    lock = card_lock(job_dir, name)
    if not lock.acquire(blocking=False):
        raise CardBusy()
    try:
        yield
    finally:
        lock.release()


@dataclass
class Problem:
    level: str  # "block" (never uploaded) or "warn" (the job name: the user may allow it)
    where: str
    message: str

    def __str__(self) -> str:
        return f"{self.where}: {self.message}"


@dataclass
class CardOptions:
    source_lora: str  # file name in the job folder
    title: str = ""
    repo_file: str = ""
    trigger_word: str = ""
    description: str = ""
    license_id: str = ""  # an HF licence id (LICENSES), or "" / "other" with the name and link below
    license_name: str = ""
    license_link: str = ""
    images: list = field(default_factory=list)  # probe image paths ticked by the user
    include_scores: bool = False
    widget_prompt: str = ""  # the text of a Hugging Face widget example; the trigger word when blank
    allow_job_name: bool = False  # the user accepts the job name appearing in the card


# ---------------------------------------------------------------- reading a LoRA

def read_header(path) -> dict:
    """A safetensors file's metadata (str -> str), read from its header alone."""
    return _read_raw_header(Path(path))[1].get("__metadata__") or {}


def _read_raw_header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise CardError(f"{path.name} is not a safetensors file")
        (n,) = struct.unpack("<Q", raw)
        if n > 100_000_000:
            raise CardError(f"{path.name} is not a safetensors file")
        try:
            head = json.loads(f.read(n).decode("utf-8"))
        except ValueError as e:
            raise CardError(f"{path.name} is not a safetensors file ({e})") from e
    if not isinstance(head, dict):
        raise CardError(f"{path.name} is not a safetensors file")
    return n, head


def _step_of(path: Path, header: dict) -> int | None:
    try:
        return int(header.get("ss_steps"))
    except (TypeError, ValueError):
        m = re.search(r"_(\d{6})(?:_r\d+)?$", path.stem)
        return int(m[1]) if m else None


def scored_step(path: Path, header: dict) -> int | None:
    """The step whose probe scores and pictures are this file's: its own, or None for a LoRA saved at a timestep switch
    (rulztrainer_switch), which holds the weights after the pull while that step's probe used the ones before it."""
    return None if header.get("rulztrainer_switch") else _step_of(path, header)


def list_loras(job_dir) -> list[dict]:
    """The LoRAs directly in a job folder: [{name, path, step, scored_step, final, size}], the final file first, then the step
    checkpoints by step. A fine-tune's delta file is not a LoRA and is left out."""
    out = []
    for p in sorted(Path(job_dir).glob("*.safetensors")):
        if p.name.endswith("_finetune.safetensors") or not p.is_file():
            continue
        try:
            header = read_header(p)
        except (OSError, CardError):
            continue
        step = _step_of(p, header)
        final = not re.search(r"_\d{6}(?:_r\d+)?$", p.stem)
        out.append({"name": p.name, "path": p, "step": step, "scored_step": scored_step(p, header), "final": final,
                    "size": p.stat().st_size})
    out.sort(key=lambda d: (not d["final"], d["step"] if d["step"] is not None else 0, d["name"]))
    return out


_arch_map: dict | None = None


def _arch_info(header: dict, cfg: dict) -> dict:
    """{name, label, modelspec} of the LoRA's architecture, from modelspec.architecture (the archs.py classes)."""
    global _arch_map
    spec = str(header.get("modelspec.architecture") or "")
    spec = spec[:-5] if spec.endswith("/lora") else spec
    if _arch_map is None:
        _arch_map = {}
        try:
            from . import archs

            for name in list(archs._ARCHS):
                a = archs.arch_by_name(name)
                _arch_map.setdefault(a.modelspec, {"name": a.name, "label": a.label, "modelspec": a.modelspec})
        except Exception:  # noqa: BLE001  (archs needs torch: without it the card names the modelspec only)
            pass
    if spec in _arch_map:
        return _arch_map[spec]
    name = str(cfg.get("model_arch") or "")
    return {"name": name if name not in ("", "auto") else spec, "label": spec or "", "modelspec": spec}


def _is_video(arch: dict) -> bool:
    name = str(arch.get("name") or "")
    return name in _VIDEO_NAMES or any(name.startswith(p) for p in _VIDEO_ARCHS)


def _slug(text: str, fallback: str = "lora") -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or fallback


def _config_json(header: dict) -> dict:
    try:
        data = json.loads(header.get("rulztrainer_config") or "{}")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _run_config(job_dir: Path) -> dict:
    import yaml

    try:
        data = yaml.safe_load((job_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return {}
    return data if isinstance(data, dict) else {}


def default_options(job_dir, source_lora: str, cfg: dict | None = None) -> CardOptions:
    """The options a dialog starts from for one LoRA: a neutral title (never the job name), the repo file name made
    from it, the trigger word from config.yaml, the licence from an LTX header. cfg: the settings to read instead of
    config.yaml (a race configuration's own, release 4e)."""
    job_dir = Path(job_dir)
    path = _lora_path(job_dir, source_lora)
    header = read_header(path)
    cfg = _run_config(job_dir) if cfg is None else cfg
    arch = _arch_info(header, _config_json(header) or cfg)
    title = f"{arch['label']} LoRA" if arch.get("label") else "LoRA"
    opts = CardOptions(source_lora=source_lora, title=title, repo_file=_slug(title) + ".safetensors",
                       trigger_word=str(cfg.get("trigger_word") or "").strip())
    if header.get("license"):  # an LTX header names its licence (a name, not an id) and asks for a notice
        opts.license_id, opts.license_name = "other", str(header["license"])
        opts.license_link = str(header.get("license_link") or "")
    return opts


def _lora_path(job_dir: Path, name: str) -> Path:
    if not name or "/" in name or "\\" in name or not name.lower().endswith(".safetensors"):
        raise CardError(f"{name!r} is not a LoRA file of the run")
    p = job_dir / name
    if not p.is_file():
        raise CardError(f"{name} is not in the run's folder")
    return p


def _race_rows(job_dir: Path, rows: list[dict], file: str) -> list[dict]:
    """Of the probe records of one step, those of the race configuration a LoRA file holds: every configuration counts
    its own steps, so a race has a record of each at the same step. The file's header names it (rulztrainer_race),
    else its name (<job>_<configuration>_...); without a file, or with the run's own names, it is the winner. All of them without a race."""
    race = (runreport._json(job_dir / "race.json", None)
            or (runreport._json(job_dir / "status.json", {}) or {}).get("race"))
    names = [str(n) for n in race.get("names") or []] if isinstance(race, dict) else []
    if not names:
        return rows
    owner = str(race.get("winner") or "")
    if file:
        try:
            text = str(read_header(job_dir / file).get("rulztrainer_race") or "")
        except (OSError, CardError):
            text = ""
        named = [n for n in names if file.startswith(f"{job_dir.name}_{n}_")]
        owner = next((n for n in names if text.startswith(f"{n}: ")), max(named, key=len, default=owner))
    # the one that trained on after the race: its later probes carry no name ("last"; the winner in an older race.json)
    mine = {owner, ""} if owner and owner == race.get("last", race.get("winner")) else {owner} if owner else {""}
    return [r for r in rows if probe_racer(r, names) in mine]


def matching_scores(job_dir, step, keep=None, file: str = "") -> dict | None:
    """The likeness.jsonl record whose step is `step`, reduced to its score fields; None when no record has that step.
    Another step's scores are never used. keep(row): only the rows it keeps (a race configuration's own probes, by
    their images: release 4e). file: the LoRA's name in the folder, for a race: whose record it is (_race_rows)."""
    if step is None:
        return None
    rows = [r for r in runreport._jsonl(Path(job_dir) / "likeness.jsonl") if isinstance(r, dict)]
    rows = [r for r in rows if r.get("step") == step and (keep is None or keep(r))]
    if keep is None:
        rows = _race_rows(Path(job_dir), rows, file)
    if not rows:
        return None
    rec = rows[-1]
    keep = ("face", "body", "combined", "face_norm", "body_norm")
    return {k: rec[k] for k in keep if isinstance(rec.get(k), (int, float))} or None


def sample_images(job_dir, step, keep=None) -> dict:
    """The probe renders of a run for the picker: {"step": [paths of that step], "all": {step: [paths]}}. Per-person
    renders (they carry a person's name) are not offered. keep(path): only the pictures it keeps (a race
    configuration's own, release 4e)."""
    run = runreport.probe_images(Path(job_dir) / "probes")
    by_step: dict = {}
    for (_racer, s, _kind), seeds in sorted(run.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        got = [seeds[k] for k in sorted(seeds) if keep is None or keep(seeds[k])]
        if got:
            by_step.setdefault(s, []).extend(got)
    return {"step": by_step.get(step, []), "all": by_step}


# ---------------------------------------------------------------- the texts

def _base_model_id(value) -> str | None:
    v = str(value or "").strip()
    if v.count("/") == 1 and not _is_path(v) and not re.search(r"\s", v) and not v.startswith(("/", "."))\
            and not v.endswith("/"):
        return v
    return None


def _network(header: dict, cfg: dict) -> tuple[str, str]:
    kind = str(cfg.get("network_type") or "lora").lower()
    try:
        trained = str(json.loads(header.get("rulztrainer_trained_as") or "{}").get("kind") or "")
    except (TypeError, ValueError, AttributeError):
        trained = ""
    if kind == "delora" or trained == "delora":  # a converted kind: the file is a plain LoRA of the DeLoRA's change
        return "lora", "LoRA (trained as DeLoRA)"
    if kind == "psoft" or trained == "psoft":  # a converted kind: the file is a plain LoRA of rank r
        return "lora", f"LoRA (trained as PSOFT, rank {cfg.get('lora_rank') or header.get('ss_network_dim') or '?'})"
    if kind == "hra" or trained == "hra":  # a converted kind: the file is a plain LoRA of HRA's weight change
        return "lora", f"LoRA (trained as HRA, rank {cfg.get('lora_rank') or header.get('ss_network_dim') or '?'})"
    dora = bool(cfg.get("dora"))
    label = {"lora": "LoRA", "lokr": "LoKr", "oft": "OFT", "boft": "BOFT", "loha": "LoHa", "glora": "GLoRA",
             **CB.DISPLAY}.get(kind, kind)
    if dora and kind == "lora":
        label = "DoRA"
    return kind, label


def effective_header(header: dict, cfg_json: dict, cfg: dict) -> dict:
    """The header's keys with the gaps filled from the run's config.yaml (public fields only, never a path): an older
    likeness "_best" LoRA carries almost no ss_* keys. The base model falls back to the config's model_path when that
    is an HF repo id and the model comes from the hub."""
    h = dict(header)
    kind = str(cfg_json.get("network_type") or cfg.get("network_type") or "lora").lower()
    size_key = {"lokr": "lokr_factor", "oft": "oft_block_size", "boft": "oft_block_size"}.get(
        "oft" if CB.is_combined(kind) and not CB.has_part(kind, "lora") else kind, "lora_rank")  # (OFT + LoKr: no rank)

    def put(key, value):
        if str(h.get(key) or "").strip() or value is None or isinstance(value, (bool, list, dict)):
            return
        v = str(value).strip()
        if v and not _is_path(v):
            h[key] = v

    def pick(*keys):
        for k in keys:
            for c in (cfg_json, cfg):
                if c.get(k) not in (None, ""):
                    return c[k]
        return None

    put("ss_network_dim", pick(size_key))
    own = str(header.get("rulztrainer_alpha") or "")  # lora.py writes "folded into lora_B: read at alpha = rank"
    own = "same as rank" if "alpha = rank" in own else own if re.fullmatch(r"[0-9.eE+-]+", own) else ""
    put("ss_network_alpha", own or (pick("lora_alpha") if kind in ("lora", "loha", "glora") or CB.has_part(kind, "lora") else None))
    put("ss_optimizer", pick("optimizer"))
    put("ss_learning_rate", pick("learning_rate"))
    put("ss_lr_scheduler", pick("lr_scheduler"))
    put("ss_max_train_steps", pick("steps"))
    put("ss_batch_size_per_device", pick("batch_size"))
    put("ss_gradient_accumulation_steps", pick("gradient_accumulation"))
    put("ss_seed", pick("seed"))
    res = pick("resolutions")
    if isinstance(res, (list, tuple)) and res:
        put("ss_resolution", ", ".join(f"{r:g}" for r in res if isinstance(r, (int, float))) + " MP")
    elif pick("resolution") is not None:
        put("ss_resolution", f"({pick('resolution')}, {pick('resolution')})")
    ema = pick("lora_ema")
    if isinstance(ema, (int, float)) and not isinstance(ema, bool) and ema > 0:
        put("rulztrainer_ema", f"{ema:g}")
    if not str(h.get("ss_base_model") or "").strip():
        model = _base_model_id(cfg.get("model_path"))
        if model and str(cfg.get("model_source") or "hf") == "hf":
            h["ss_base_model"] = model
    return h


def _trained_as_text(header: dict) -> str:
    """The header's rulztrainer_trained_as (a PSOFT run's record: the file is a plain LoRA) as a sentence, "" without it."""
    try:
        data = json.loads(header.get("rulztrainer_trained_as") or "null")
    except (TypeError, ValueError):
        return ""
    if not isinstance(data, dict) or data.get("kind") != "psoft":
        return ""
    note = str(data.get("note") or "").strip()
    return (f"PSOFT (a rotation inside each layer's top {data.get('rank', '?')} singular directions), saved as a plain "
            f"LoRA of rank {data.get('rank', '?')}" + (f"; {note}" if note else ""))


def _settings_rows(header: dict, cfg: dict) -> list[tuple[str, str]]:
    _, net = _network(header, cfg)
    rows = [("Network", net)]
    kind = _network(header, cfg)[0]
    if CB.is_combined(kind):  # (rank and alpha are the LoRA part's; the rotation has a block size, the LoKr a factor)
        block, factor = cfg.get("oft_block_size"), cfg.get("lokr_factor")
        if CB.has_part(kind, "oft") and block:
            rows.append(("OFT block size", str(block)))
        if CB.has_part(kind, "lokr") and factor:
            rows.append(("LoKr factor", str(factor)))
    trained = _trained_as_text(header)
    if trained:
        rows.append(("Trained as", trained))
    pairs = (("Rank / factor", "ss_network_dim"), ("Alpha", "ss_network_alpha"), ("Optimizer", "ss_optimizer"),
             ("Learning rate", "ss_learning_rate"), ("Scheduler", "ss_lr_scheduler"), ("Steps (this file)", "ss_steps"),
             ("Max steps", "ss_max_train_steps"), ("Batch size", "ss_batch_size_per_device"),
             ("Gradient accumulation", "ss_gradient_accumulation_steps"), ("Resolution", "ss_resolution"),
             ("Seed", "ss_seed"), ("Weight average (EMA)", "rulztrainer_ema"))
    for label, key in pairs:
        if CB.is_combined(kind) and not CB.has_part(kind, "lora") and key in ("ss_network_dim", "ss_network_alpha"):
            continue  # (OFT + LoKr has no rank and no alpha: its dim and alpha keys hold the rotation's block and cap)
        v = str(header.get(key) or "").strip()
        if v:
            rows.append((label, v))
    try:  # a LoRA from an EVA or NoRA start says so (eva.metadata, nora.metadata); a default one has no such key
        start = json.loads(header.get("rulztrainer_lora_init") or "{}")
    except (TypeError, ValueError):
        start = {}
    if isinstance(start, dict) and start.get("lora_init") == "eva":
        rows.append(("LoRA start", "EVA: A started from the data's principal directions (per-layer ranks when "
                                   f"redistributed, eva_rho {start.get('eva_rho', 1):g})"))
    elif isinstance(start, dict) and start.get("lora_init") == "nora_init":
        rows.append(("LoRA start", "NoRA init: A normalised once, after the random start"))
    elif isinstance(start, dict) and start.get("lora_init") == "nora":
        rows.append(("LoRA start", "NoRA: trained with A normalised in every use; this file holds the normalised A"))
    return rows


def _merged_lines(header: dict, cfg: dict) -> list[str]:
    """The card's section on the LoRAs merged into the base model before training (rulztrainer_merged_loras): one line
    per LoRA and strength, and that they are loaded first, at the same strengths; [] when nothing was merged."""
    from .lora_merge import recorded

    merged = recorded(header) or []
    if not merged:
        return []
    out = ["## LoRAs merged into the base model", "",
           "This LoRA was trained on the base model with these LoRAs merged into it first, in this order:", ""]
    for e in merged:
        sha = str(e.get("sha256") or "")[:12]
        expert = str(e.get("expert") or "both")
        try:
            strength = f"{float(e.get('strength', 1.0)):g}"
        except (TypeError, ValueError):
            strength = "?"
        out.append(f"- `{e.get('name') or '?'}` at strength {strength}"
                   + (f", on the {expert}-noise expert" if expert != "both" else "")
                   + (f" (sha256 {sha}...)" if sha else ""))
    kind = _network(header, cfg)[0]
    scaled = bool(header.get("rulztrainer_dora")) or kind in ("oft", "boft") or CB.has_part(kind, "oft")
    out += ["", "Load each of them first, in that order and at the same strength, then this LoRA after them: it holds "
                "only what training added on that model." + (
                    " A DoRA, OFT or BOFT LoRA (as this one is) rescales or rotates the weights it is applied to, so it "
                    "reproduces its training only that way." if scaled else ""), ""]
    return out


def _fmt(v) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)


def build_body(header: dict, cfg: dict, opts: CardOptions, arch: dict, scores, n_images: int,
               gallery: bool = True) -> str:
    """The markdown below the YAML (also Civitai's description, without the gallery)."""
    lines = [f"# {opts.title.strip() or 'LoRA'}", ""]
    if opts.description.strip():
        lines += [opts.description.strip(), ""]
    base = str(header.get("ss_base_model") or "").strip()
    if base:
        lines += [f"Base model: {'[' + base + '](https://huggingface.co/' + base + ')' if _base_model_id(base) else '`' + base + '`'}"
                  + (f" ({arch['label']})" if arch.get("label") else ""), ""]
    elif arch.get("label"):
        lines += [f"Base model: {arch['label']}", ""]
    if opts.trigger_word.strip():
        lines += ["## Trigger word", "", f"`{opts.trigger_word.strip()}`", ""]
    net_kind = _network(header, cfg)[0]
    if CB.is_combined(net_kind):  # several adapters in one file: only one ComfyUI node reads it
        parts = CB.parts_of(net_kind)
        names = " and ".join(CB.display_name_of_part(p) for p in parts)
        order = ""
        if "oft" in parts:  # the rotation acts on whatever was patched before it: right only on the weight it trained on
            where = ('after the LoRAs listed under "LoRAs merged into the base model" below and before any other LoRA'
                     if _merged_lines(header, cfg) else "straight after the model loader")
            order = f", {where} (its OFT part rotates whatever patches came before it)"
        lines += ["## How to use", "",
                  f"- ComfyUI: put `{opts.repo_file}` in `models/loras` and load it with the {CB.NODE} node"
                  f"{' (called RulZ OFT + LoRA Loader before 1.18.0)' if net_kind == 'oftlora' else ''} from ComfyUI-RulZnodes {CB.NODE_VERSION[net_kind]} or later{order}. It has a "
                  f"separate strength for each part ({names}; 1.0 is a good start). "
                  "Stock LoRA loader nodes load nothing from this file.",
                  "- diffusers cannot load this file.", ""]
    else:
        lines += ["## How to use", "",
                  f"- ComfyUI: put `{opts.repo_file}` in `models/loras`, add a LoRA loader node after the base model, and set "
                  "the strength (1.0 is a good start).",
                  f"- diffusers: `pipe.load_lora_weights(\"<this repo>\", weight_name=\"{opts.repo_file}\")`, then generate "
                  "as you do with the base model.", ""]
    lines += _merged_lines(header, cfg)
    if "(trained as HRA" in _network(header, cfg)[1]:
        lines += ["This file was trained as HRA (Householder reflection adaptation) and saved as a plain LoRA of HRA's "
                  "weight change: it is exact for the base weights it was trained on and slightly off on a base of "
                  "another precision.", ""]
    notice = str(header.get("license_notice") or "").strip()
    if notice:
        lines += ["## License notice", "", notice, ""]
    if not _license_front(opts):
        lines += ["Licence: follows the base model's licence.", ""]
    rows = _settings_rows(header, cfg)
    lines += ["## Training settings", "", "| Setting | Value |", "| --- | --- |"]
    lines += [f"| {k} | {v.replace('|', '/')} |" for k, v in rows]
    lines.append("")
    if opts.include_scores:
        lines += ["## Likeness scores", ""]
        if scores:
            lines += [f"Measured at step {header.get('ss_steps', '')} (the step of this file).", "",
                      "| Score | Value |", "| --- | --- |"] + [f"| {k} | {_fmt(v)} |" for k, v in scores.items()] + [""]
        else:
            lines += ["No scores were recorded for this step.", ""]
    if gallery and n_images:
        lines += ["## Samples", ""]
        lines += [f"![sample {i}](images/sample_{i:02d}.png)" for i in range(1, n_images + 1)]
        lines.append("")
    lines += [f"Trained with RulZ AI Trainer {__version__}.", ""]
    return "\n".join(lines)


def _license_front(opts: CardOptions) -> dict:
    """The licence keys of the front matter: an HF licence id, or "other" with its name (and link); nothing when no
    licence was picked (or "other" has no name): the card then says it follows the base model's licence."""
    lic = (opts.license_id or "").strip()
    if lic in LICENSES and lic not in ("", "other"):
        return {"license": lic}
    if lic == "other" and opts.license_name.strip():
        out = {"license": "other", "license_name": opts.license_name.strip()}
        if opts.license_link.strip():
            out["license_link"] = opts.license_link.strip()
        return out
    return {}


def build_readme(header: dict, cfg: dict, opts: CardOptions, arch: dict, scores, n_images: int) -> str:
    import yaml

    video = _is_video(arch)
    tags = ["lora", "rulz-ai-trainer"]
    for t in (_slug(arch.get("modelspec") or arch.get("name") or "", ""), "text-to-video" if video else "text-to-image"):
        if t and t not in tags:
            tags.append(t)
    front: dict = {"tags": tags,
                   "pipeline_tag": ("image-to-video" if arch.get("name") == "wan22_14b_i2v" else "text-to-video")
                   if video else "text-to-image"}
    base = _base_model_id(header.get("ss_base_model"))
    if base:
        front["base_model"] = base
        front["base_model_relation"] = "adapter"
    if opts.trigger_word.strip():
        front["instance_prompt"] = opts.trigger_word.strip()
    front.update(_license_front(opts))
    if n_images:
        text = opts.widget_prompt.strip() or opts.trigger_word.strip() or opts.title.strip() or "sample"
        front["widget"] = [{"text": text, "output": {"url": f"images/sample_{i:02d}.png"}}
                           for i in range(1, n_images + 1)]
    head = yaml.safe_dump(front, sort_keys=False, allow_unicode=True, default_flow_style=False)
    return f"---\n{head}---\n\n" + build_body(header, cfg, opts, arch, scores, n_images)


def build_civitai(header: dict, cfg: dict, opts: CardOptions, arch: dict, scores, n_images: int) -> str:
    kind, label = _network(header, cfg)
    ctype = "DoRA" if label == "DoRA" else "LoRA" if kind == "lora" else "LoCon"
    base = CIVITAI_BASES.get(arch.get("name") or "")
    base_line = base or "Other"
    real = f"{arch['label']}" + (f" ({header['ss_base_model']})" if header.get("ss_base_model") else "") \
        if arch.get("label") else str(header.get("ss_base_model") or "")
    step = str(header.get("ss_steps") or "").strip()
    rows = _settings_rows(header, cfg)
    out = [f"Model name: {opts.title.strip() or 'LoRA'}", f"Type: {ctype}", f"Base model: {base_line}"]
    if not base and real:
        out.append(f"Real base model (type it in the description if Civitai has no entry): {real}")
    out += [f"Trigger words: {opts.trigger_word.strip()}", "Recommended weight: 1.0",
            f"Version name: {'step ' + step if step else 'v1'}", "", "Description (markdown):", "",
            build_body(header, cfg, opts, arch, scores, n_images, gallery=False), "",
            "Training settings summary:", "", "; ".join(f"{k}: {v}" for k, v in rows), ""]
    return "\n".join(out)


# ---------------------------------------------------------------- the cleaned copy and the images

HEADER_KEYS = {"format", "rulztrainer_version", "rulztrainer_network", "rulztrainer_oftlora_layout", "rulztrainer_dora", "rulztrainer_alpha",
               "rulztrainer_ema", "rulztrainer_finetune", "rulztrainer_lora_init", "rulztrainer_config", "rulztrainer_trained_as", "lora_adapter_metadata", "license",
               "license_link", "license_notice", "likeness_best", "rulztrainer_merged_loras"}

def clean_header(header: dict, job_dir, scanner=None) -> dict:
    """A LoRA's metadata without anything personal: rulztrainer_config loses job_name and every private or path-like
    value (savemeta._clean again), any other value that looks like a path or names the job folder, the job or the user
    is dropped. ss_training_comment and the other settings stay."""
    sc = scanner or _Scanner(Path(job_dir))
    out = {}
    for k, v in header.items():
        if not (k in HEADER_KEYS or k.startswith(("modelspec.", "ss_"))):
            continue  # an allowlist: a key this code does not know is not carried over
        if k == "rulztrainer_config":
            try:
                data = json.loads(v)
            except (TypeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            data.pop("job_name", None)
            data = _drop_hits(_clean(data), sc)
            out[k] = json.dumps(data)
            continue
        if k == "rulztrainer_merged_loras":  # each row's known fields; a file name that names the job or user: withheld
            try:
                data = json.loads(v)
            except (TypeError, ValueError):
                continue
            if not isinstance(data, list):
                continue
            rows = []
            for i, e in enumerate(r for r in data if isinstance(r, dict)):
                name = Path(str(e.get("name") or "")).name
                if not name or _is_path(name) or sc.hits(name, with_job=True):
                    name = f"merged LoRA {i + 1}"
                rows.append({"name": name, **{f: e[f] for f in ("bytes", "sha256", "strength", "expert") if f in e
                                               and not sc.hits(str(e[f]), with_job=True)}})
            out[k] = json.dumps(rows)
            continue
        v = str(v)
        if _is_path(v) or sc.hits(v, with_job=True):
            continue
        out[str(k)] = v
    return out


def _drop_hits(value, sc):
    if isinstance(value, dict):
        return {k: _drop_hits(v, sc) for k, v in value.items() if not sc.hits(str(k), with_job=True)
                and not (isinstance(v, str) and sc.hits(v, with_job=True))}
    if isinstance(value, list):
        return [_drop_hits(v, sc) for v in value if not (isinstance(v, str) and sc.hits(v, with_job=True))]
    return value


def write_cleaned_lora(src: Path, dest: Path, metadata: dict) -> None:
    """Copy a safetensors file with a new metadata header, tensors byte for byte (the header JSON is rewritten, the
    data offsets are relative to the data and stay)."""
    n, head = _read_raw_header(src)
    head = {k: v for k, v in head.items() if k != "__metadata__"}
    ordered = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}, **head}
    raw = json.dumps(ordered, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    with open(src, "rb") as fin, open(dest, "wb") as fout:
        fin.seek(8 + n)
        fout.write(struct.pack("<Q", len(raw)))
        fout.write(raw)
        shutil.copyfileobj(fin, fout, 1 << 24)


def write_clean_image(src: Path, dest: Path) -> None:
    """Re-save an image as PNG from its pixels alone: no text chunks, no EXIF, no other metadata."""
    from PIL import Image

    with Image.open(src) as im:
        im.load()
        if im.mode not in ("RGB", "RGBA", "L"):
            im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
        clean = Image.frombytes(im.mode, im.size, im.tobytes())
    clean.save(dest, format="PNG")


# ---------------------------------------------------------------- the privacy scan

def _name_re(name: str):
    parts = [p for p in re.split(r"[ _\-.]+", name.strip()) if p]
    if not parts:
        return None
    return re.compile(r"(?<![A-Za-z0-9])" + r"[ _\-.]*".join(re.escape(p) for p in parts) + r"(?![A-Za-z0-9])", re.I)


_PATH_RES = (
    (re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]"), "a Windows drive path"),
    (re.compile(r"\\\\[^\s\\]+\\"), "a network path"),
    (re.compile(r"(?<![\w.:-])(?:/home/|/Users/|/mnt/|/root/|/tmp/|/var/|~/)", re.I), "a folder path"),
    (re.compile(r"(?<![\w.:-])(?:[A-Za-z0-9_.-]+\\){2,}[A-Za-z0-9_.-]+"), "a Windows path"),
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_URL_CRED_RE = re.compile(r"[?&;][A-Za-z_]*(?:token|key|secret|password|passwd|auth|sig|signature|credential)"
                          r"[A-Za-z_]*=[^&\s)]+", re.I)
_PLAIN_URL_RE = re.compile(r"https?://[^\s?#]*(?=\s|$|[)\]>\"'])")  # a link without a query string or fragment
_SECRET_RES = (
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "a Hugging Face token"),
    (re.compile(r"sk-[A-Za-z0-9_-]{20,}"), "an API key"),
    (re.compile(r"(?<![A-Za-z0-9])[A-Fa-f0-9]{32,}(?![A-Za-z0-9])"), "a long hex secret"),
    (re.compile(r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/_-]{40,}={0,2}(?![A-Za-z0-9+/=_-])"), "a long key-like string"),
)


_ROW_LABELS = ("Rank / factor", "Alpha", "Optimizer", "Learning rate", "Scheduler", "Steps (this file)", "Max steps",
               "Batch size", "Gradient accumulation", "Resolution", "Seed", "Weight average (EMA)")
_own_words: list | None = None


def _own_patterns() -> list:
    """What every card says itself, whoever made it: the labels of its settings table (in README.md, and in
    civitai.txt's one line), its header's key for the steps, this program's name, and the base models' names as the
    label, the file name and the repo id write them. The user name or a folder name inside one of these is no leak."""
    global _own_words
    if _own_words is None:
        _arch_info({}, {})  # fills _arch_map
        labels = "|".join(re.escape(x) for x in _ROW_LABELS)
        names = {n for a in (_arch_map or {}).values() for n in (a["label"], a["name"], a["modelspec"])}
        _own_words = [re.compile(rf"^\| (?:{labels}) \|", re.M), re.compile(rf"(?:^|; )(?:{labels}): ", re.M),
                      re.compile(r"^ss_(?:max_train_steps|seed)="),
                      re.compile(r"RulZ (?:AI )?Trainer|rulz-ai-trainer|RulZ OFT \+ LoRA Loader"),
                      *(rx for rx in map(_name_re, sorted(names)) if rx is not None)]
    return _own_words


class _Scanner:
    """What a card must not contain, for one job folder: hits(text) lists the problems found in a text."""

    def __init__(self, job_dir: Path):
        self.job_dir = Path(job_dir)
        self.cfg = _run_config(self.job_dir)
        self.job_name = str(self.cfg.get("job_name") or self.job_dir.name or "")
        self.names: list[tuple[re.Pattern, str]] = []  # (pattern, what it is)
        users = {getpass.getuser(), Path.home().name}
        for u in users:
            if u and len(u) >= 3 and _name_re(u):
                self.names.append((_name_re(u), "the user name"))
        for part in self.job_dir.resolve().parts[:-1]:
            if len(part) >= 4 and part.lower().rstrip(":\\/") not in _PLAIN and not re.fullmatch(r"[A-Za-z]:\\?", part) \
                    and _name_re(part):
                self.names.append((_name_re(part), f"the folder name {part!r}"))
        for raw in self._dataset_paths():
            self._add_folder(raw)
        self.job_re = _name_re(self.job_name) if len(self.job_name) >= 3 else None
        self.job_dir_re = _name_re(self.job_dir.name) if len(self.job_dir.name) >= 3 else None

    def _dataset_paths(self) -> list:
        """Every dataset folder the config names: datasets[] entries (path, and any other *_dir / *_path / *_folder
        value), and the top-level dataset_dir, dataset_path and other keys with "dataset" in the name."""
        out = []
        for d in self.cfg.get("datasets") or []:
            if isinstance(d, dict):
                out += [v for k, v in d.items() if isinstance(v, str) and (
                    k in ("path", "dir", "folder") or str(k).endswith(("_dir", "_path", "_folder", "_file")))]
            elif isinstance(d, str):
                out.append(d)
        for k, v in self.cfg.items():
            if isinstance(v, str) and "dataset" in str(k).lower() and k != "datasets":
                out.append(v)
            elif isinstance(v, str) and str(k).lower() in ("reg_dir", "data_dir", "image_dir", "images_dir"):
                out.append(v)
        return out

    def _add_folder(self, raw) -> None:
        if not raw:
            return
        last = re.split(r"[\\/]", str(raw).rstrip("\\/"))[-1]
        if len(last) >= 3 and last.lower() not in _PLAIN and _name_re(last):
            self.names.append((_name_re(last), f"the dataset folder name {last!r}"))

    def hits(self, text: str, with_job: bool = False) -> list[tuple[str, str]]:
        """[(level, message)]. The job name is a "warn" (the user may allow it), or a "block" with_job (header values,
        which are cleaned, not allowed)."""
        found = []
        for rx, what in _PATH_RES:
            if rx.search(text):
                found.append(("block", f"contains {what}"))
        if _EMAIL_RE.search(text):
            found.append(("block", "contains an e-mail address"))
        if _URL_CRED_RE.search(text):
            found.append(("block", "contains a credential in a link"))
        # a plain link's long path is not a key (the long-string guess skips it); a link with a query string is scanned
        no_urls = _PLAIN_URL_RE.sub(" ", text)
        for rx, what in _SECRET_RES:
            for m in (rx.finditer(text) if what != "a long key-like string" else rx.finditer(no_urls)):
                s = m[0]  # a long key-like string counts only when it mixes cases and digits (not a slug or a word)
                if what != "a long key-like string" or (re.search(r"[a-z]", s) and re.search(r"[A-Z]", s)
                                                         and re.search(r"\d", s)):
                    found.append(("block", f"contains {what}"))
                    break
        jd = str(self.job_dir)
        if jd and (jd in text or jd.replace("\\", "/") in text):
            found.append(("block", "contains the job folder path"))
        own = None
        for rx, what in self.names:
            for m in rx.finditer(text):
                if own is None:
                    own = [o.span() for p in _own_patterns() for o in p.finditer(text)]
                if not any(a <= m.start() and m.end() <= b for a, b in own):
                    found.append(("block", f"contains {what}"))
                    break
        for rx, what in ((self.job_re, "the job name"), (self.job_dir_re, "the job folder name")):
            if rx is not None and rx.search(text):
                found.append(("block" if with_job else "warn", f"contains {what}"))
        seen, out = set(), []
        for h in found:
            if h not in seen:
                seen.add(h)
                out.append(h)
        return out


def privacy_scan(card_dir, job_dir, allow_job_name: bool = False) -> list[Problem]:
    """Problems found in a card folder as it is on disk: README.md and civitai.txt (hand edits included), every file
    name to upload, the cleaned LoRA's header values and the sample images. Paths, the job and dataset folder names,
    the user name, e-mail addresses and tokens block; the job name alone is a "warn" the user may allow."""
    card_dir, job_dir = Path(card_dir), Path(job_dir)
    sc = _Scanner(job_dir)
    problems: list[Problem] = []
    readme = _read_text(card_dir / "README.md")

    def add(where: str, text: str, with_job: bool = False) -> None:
        for level, msg in sc.hits(text, with_job=with_job):
            if level == "warn" and allow_job_name:
                continue
            problems.append(Problem(level, where, msg))

    add("README.md", readme)
    add("civitai.txt", _read_text(card_dir / "civitai.txt"))
    names = []
    try:
        manifest = read_manifest(card_dir)
        names = list(manifest["upload"])
    except CardError as e:
        if (card_dir / "card.json").exists():
            problems.append(Problem("block", "card.json", str(e)))
        # (a race configuration's card/_configs/<name>/ folder beside the run's own card files is a card of its own, never
        # uploaded with this one: release 4e)
        names = [rel for rel in (p.relative_to(card_dir).as_posix() for p in card_dir.rglob("*")
                                 if p.is_file() and p.name not in ("card.json", "civitai.txt"))
                 if "/" not in rel or rel.startswith("images/")] if card_dir.is_dir() else []
        if sum(1 for x in names if "/" not in x and x.lower().endswith(".safetensors")) > 1:
            problems.append(Problem("block", "card folder", "more than one .safetensors file"))
    for name in names:
        if not allowed_upload(name):
            problems.append(Problem("block", f"file {name}", "not a file a card uploads (README.md, one .safetensors "
                                    "file, images/sample_NN.png)"))
            continue
        add(f"file name {name}", name)
        p = card_dir / name
        if name.lower().endswith(".safetensors") and p.is_file():
            try:
                for k, v in read_header(p).items():
                    add(f"{name} header {k}", f"{k}={v}")
            except (OSError, CardError) as e:
                problems.append(Problem("block", name, f"the header cannot be read ({e})"))
        elif name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")) and p.is_file():
            try:
                from PIL import Image

                with Image.open(p) as im:
                    meta = [k for k in list(getattr(im, "text", {}) or {}) + [k for k in im.info if k in ("exif", "xmp")]]
                    meta += ["xmp"] if im.info.get("XML:com.adobe.xmp") else []
                if meta:
                    problems.append(Problem("block", name, f"the image carries metadata ({', '.join(meta)})"))
            except Exception:  # noqa: BLE001
                problems.append(Problem("block", name, "the image cannot be read"))
    return problems


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


# ---------------------------------------------------------------- writing the card

def _valid_repo_file(name: str) -> str:
    name = (name or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.safetensors", name):
        raise CardError("The repo file name must be letters, digits, dots, dashes or underscores, ending in "
                        ".safetensors.")
    return name


def write_card(job_dir, opts: CardOptions, *, replace: bool = True, held: bool = False, name: str | None = None,
               cfg: dict | None = None, keep_row=None) -> Path:
    """Write <job_dir>/card/ from scratch (the old card files are deleted first) and return it. Raises CardError when
    the LoRA or options are not usable, or when the privacy scan finds problems (the exception's .problems; the folder
    is then left in place without card.json, so it cannot be uploaded, for the user to read and fix). Holds the run's
    card lock (CardBusy while a write or an upload of this card goes on, either page). replace False: an existing card
    is refused (CardExists; the new UI asks first), checked under the lock; the classic dialog replaces.
    name, cfg, keep_row (the new UI's release 4e): a race configuration's card in card/_configs/<name>/ under its own lock, from
    its settings (cfg, instead of config.yaml) and its own likeness.jsonl rows (keep_row). The run's own card never
    deletes a configuration's card/_configs/<name>/ folder."""
    with holding_card(job_dir, held, name):
        if not replace and card_exists(job_dir, name):
            raise CardExists()
        return _write_card(job_dir, opts, name, cfg, keep_row)


def _write_card(job_dir, opts: CardOptions, name: str | None = None, run_cfg: dict | None = None,
                keep_row=None) -> Path:
    job_dir = Path(job_dir)
    src = _lora_path(job_dir, opts.source_lora)
    repo_file = _valid_repo_file(opts.repo_file)
    header = read_header(src)
    cfg = _run_config(job_dir) if run_cfg is None else run_cfg
    cfg_json = _config_json(header)
    arch = _arch_info(header, cfg_json or cfg)
    images = []
    for img in opts.images or []:
        p = Path(img)
        try:
            p.resolve().relative_to((job_dir / "probes").resolve())
        except ValueError as e:
            raise CardError("A sample image must be a probe render of this run.") from e
        if not p.is_file():
            raise CardError(f"The sample image {p.name} is gone.")
        images.append(p)
    card = card_dir(job_dir, name)
    if name:
        if card.exists():
            shutil.rmtree(card)
        card.mkdir(parents=True)
    else:
        _clear_run_card(card)
        card.mkdir(exist_ok=True)
    scanner = _Scanner(job_dir)
    write_cleaned_lora(src, card / repo_file, clean_header(header, job_dir, scanner))
    upload = ["README.md", repo_file]
    if images:
        (card / "images").mkdir()
        for i, p in enumerate(images, 1):
            dest = f"images/sample_{i:02d}.png"
            write_clean_image(p, card / dest)
            upload.append(dest)
    scores = matching_scores(job_dir, scored_step(src, header), keep_row, src.name) if opts.include_scores else None
    cfg_for_text = {**{k: cfg[k] for k in ("network_type", "dora") if k in cfg}, **cfg_json}
    header = effective_header(header, cfg_json, cfg)
    (card / "README.md").write_text(build_readme(header, cfg_for_text, opts, arch, scores, len(images)),
                                    encoding="utf-8", newline="\n")
    (card / "civitai.txt").write_text(build_civitai(header, cfg_for_text, opts, arch, scores, len(images)),
                                      encoding="utf-8", newline="\n")
    problems = privacy_scan(card, job_dir, allow_job_name=opts.allow_job_name)
    if problems:
        raise CardError("The card was not finished: " + "; ".join(str(p) for p in problems), problems)
    manifest = {"format": FORMAT, "version": VERSION, "source_lora": opts.source_lora, "upload": upload,
                "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "trainer_version": __version__}
    (card / "card.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")
    return card


# ---------------------------------------------------------------- uploading

def allowed_upload(rel: str) -> bool:
    """README.md, a .safetensors file at the card root, or images/sample_NN.png: the only files a card uploads."""
    return rel == "README.md" or bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.safetensors", rel)) \
        or bool(re.fullmatch(r"images/sample_\d{2,}\.png", rel))


def read_manifest(card_dir) -> dict:
    """card.json, validated by the folder contract; CardError when anything is wrong."""
    card_dir = Path(card_dir)
    try:
        m = json.loads((card_dir / "card.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise CardError(f"card.json is missing or unreadable ({e})") from e
    if not isinstance(m, dict) or m.get("format") != FORMAT or m.get("version") != VERSION:
        raise CardError("card.json is not a rulz-model-card version 1 manifest")
    upload = m.get("upload")
    if not isinstance(upload, list) or not upload or not all(isinstance(x, str) for x in upload):
        raise CardError("card.json has no list of files to upload")
    root = card_dir.resolve()
    if upload.count("README.md") != 1 or len(set(upload)) != len(upload) \
            or sum(1 for x in upload if "/" not in x and x.lower().endswith(".safetensors")) != 1:
        raise CardError("card.json must list README.md, exactly one .safetensors file and the sample images")
    for rel in upload:
        if not allowed_upload(rel):
            raise CardError(f"card.json lists {rel!r}: only README.md, one .safetensors file in the card folder and "
                            f"images/sample_NN.png are uploaded")
        if not rel or rel.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", rel) or ".." in rel.split("/") \
                or "\\" in rel or ".." in rel:
            raise CardError(f"card.json lists an unsafe path: {rel!r}")
        if rel in ("card.json", "civitai.txt"):
            raise CardError(f"{rel} is never uploaded")
        p = card_dir / rel
        try:
            p.resolve().relative_to(root)
        except ValueError as e:
            raise CardError(f"card.json lists a file outside the card folder: {rel!r}") from e
        if not p.is_file():
            raise CardError(f"card.json lists {rel}, which does not exist in the card folder")
    return m


def upload_list(card_dir) -> list[tuple[str, int]]:
    """[(path, size in bytes)] of the files an upload would send, from the validated manifest."""
    card_dir = Path(card_dir)
    return [(rel, (card_dir / rel).stat().st_size) for rel in read_manifest(card_dir)["upload"]]


def _valid_repo_id(repo_id: str) -> str:
    repo_id = (repo_id or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", repo_id):
        raise CardError("The repo id must look like user/name.")
    return repo_id


def _api(token, api_factory):
    """The hub client: api_factory(token) (the new UI's injected one), else huggingface_hub.HfApi (the classic
    dialog's)."""
    if api_factory is not None:
        return api_factory(token or None)
    if _hub("HfApi") is None:
        raise CardError("huggingface_hub is not installed")
    return _hub("HfApi")(token=token or None)


def repo_state(repo_id: str, token: str | None = None, api_factory=None) -> dict:
    """{"exists": bool, "private": bool | None} for a model repo (private: None when it does not exist)."""
    repo_id = _valid_repo_id(repo_id)
    api = _api(token, api_factory)
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        info = api.repo_info(repo_id, repo_type="model", timeout=HUB_TIMEOUT)
    except RepositoryNotFoundError:
        return {"exists": False, "private": None}
    return {"exists": True, "private": bool(getattr(info, "private", False))}


SMALL_FILE = 8 << 20  # files up to this size are hashed by content in card_fingerprint; larger ones by size and time


def card_fingerprint(card_dir) -> str:
    """A hash of what an upload sends: card.json's bytes and, for each file it lists, its name and size plus its
    content (README.md and the pictures: they can be edited by hand) or, for a file over SMALL_FILE (the LoRA copy),
    its change time. CardError for a card that cannot be uploaded."""
    card_dir = Path(card_dir)
    manifest = read_manifest(card_dir)
    h = hashlib.sha256((card_dir / "card.json").read_bytes())
    for rel in manifest["upload"]:
        p = card_dir / rel
        st = p.stat()
        h.update(f"\0{rel}\0{st.st_size}\0".encode())
        if st.st_size <= SMALL_FILE:
            h.update(hashlib.sha256(p.read_bytes()).digest())
        else:
            h.update(str(st.st_mtime_ns).encode())
    return h.hexdigest()


def plan_hash(repo_id: str, info: dict) -> str:
    """The hash an upload is bound to: the repo id, whether it exists, its visibility, a new repo's visibility, the
    files and their sizes, and the card's fingerprint (confirm_info's "fingerprint")."""
    data = {"repo_id": repo_id, "exists": info["exists"], "private": info["private"],
            "create_private": info["create_private"], "files": [list(f) for f in info["files"]],
            "fingerprint": info.get("fingerprint")}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def hub_token() -> str | None:
    """The token huggingface_hub already has (HF_TOKEN or a saved login), None when there is none."""
    try:
        from huggingface_hub import get_token

        return get_token() or None
    except Exception:  # noqa: BLE001
        return None


def card_info(card_dir) -> dict:
    """The local half of confirm_info: {"files": [(path, size)], "fingerprint"}. CardError / OSError for a card that
    cannot be uploaded; never reaches the hub."""
    return {"files": [(rel, int(size)) for rel, size in upload_list(card_dir)],
            "fingerprint": card_fingerprint(card_dir)}


def confirm_info(card_dir, repo_id: str, token: str | None, private: bool, api_factory=None,
                 local: dict | None = None) -> dict:
    """What a confirm dialog shows and an upload is bound to: {"files": [(path, size)], "exists", "private" (the
    existing repo's visibility, None when new), "create_private" (the visibility a new repo would get), "fingerprint"
    (card_fingerprint)}. local: card_info() already read (the new UI reads it first, to tell a card error from a hub
    error)."""
    repo_id = _valid_repo_id(repo_id)
    local = local if local is not None else card_info(card_dir)
    state = repo_state(repo_id, token, api_factory)
    return {"files": local["files"], "exists": state["exists"], "private": state["private"],
            "create_private": bool(private), "fingerprint": local["fingerprint"]}


def _hub_rejected(e: BaseException) -> bool:
    """The hub answered the request with a refusal (a 4xx other than a timeout): nothing of it was kept."""
    code = getattr(getattr(e, "response", None), "status_code", None)
    return isinstance(code, int) and 400 <= code < 500 and code not in (408, 409, 425, 429)


def upload_card(card_dir, repo_id: str, token: str | None, private: bool, message: str = "",
                allow_job_name: bool = False, *, confirmed: dict | None = None, api_factory=None,
                held: bool = False, job_dir=None, name: str | None = None) -> str:
    """Upload exactly the manifest's files to a model repo in one commit; returns the repo URL. `confirmed` is the
    confirm_info() the user said yes to: the upload refuses unless the files and sizes (and, when it has one, the
    card's fingerprint), the repo's existence and visibility (and a new repo's visibility) are still exactly what was
    shown. Refuses a bad manifest or a card the privacy scan flags. The repo is created only when it does not exist
    (exist_ok=False, then read back for its visibility: _create_repo); an existing repo keeps its visibility. README.md replaces any README there. Holds the run's card lock throughout
    (held: the caller holds it). Never retries. A failure after the checks raises UploadFailed with what may be on the
    hub (its .outcome), from the phase it reached: before or in creating the repo, nothing; in the commit, unknown
    unless the hub refused it (a 4xx answer)."""
    add = _hub("CommitOperationAdd")
    if add is None:
        raise CardError("huggingface_hub is not installed")
    if not isinstance(confirmed, dict):
        raise CardError("Not uploaded: there is no confirmation of what would be sent.")
    card_dir = Path(card_dir)
    # job_dir, name (release 4e): a race configuration's card/_configs/<name>/ is scanned against the run's job folder and held
    # by its own lock; without them the card folder's parent is the job folder, as before
    job_dir = Path(job_dir) if job_dir is not None else card_dir.parent
    with holding_card(job_dir, held, name):
        repo_id = _valid_repo_id(repo_id)
        manifest = read_manifest(card_dir)
        problems = privacy_scan(card_dir, job_dir, allow_job_name=allow_job_name)
        if problems:
            raise CardError("Not uploaded, the card has problems: " + "; ".join(str(p) for p in problems), problems)
        now = confirm_info(card_dir, repo_id, token, private, api_factory)
        if [tuple(f) for f in confirmed.get("files") or []] != now["files"] \
                or ("fingerprint" in confirmed and confirmed["fingerprint"] != now["fingerprint"]):
            raise CardError("Not uploaded: the card's files changed after you confirmed. Confirm again.")
        if any(confirmed.get(k) != now[k] for k in ("exists", "private", "create_private")):
            raise CardError("Not uploaded: the repo or its visibility changed after you confirmed. Confirm again.")
        api = _api(token, api_factory)
        ops = [add(path_in_repo=rel, path_or_fileobj=str(card_dir / rel)) for rel in manifest["upload"]]
        created = False
        if not now["exists"]:
            _create_repo(api, repo_id, bool(private), token, api_factory)
            created = True
        try:
            api.create_commit(repo_id=repo_id, repo_type="model", operations=ops,
                              commit_message=(message or "Add model card and LoRA").strip())
        except Exception as e:  # noqa: BLE001 - what the hub or the connection said
            if not _hub_rejected(e):
                raise UploadFailed(f"The upload may have gone through ({type(e).__name__}: {e}). Look at the repo "
                                   "before you upload again.", MAY_HAVE) from e
            outcome = CREATED_NOTHING if created else FAILED_NOTHING
            what = "The repo was created, but nothing was uploaded" if created else "Not uploaded"
            raise UploadFailed(f"{what}: {type(e).__name__}: {e}", outcome) from e
    return f"https://huggingface.co/{repo_id}"


def _status_of(e: BaseException):
    return getattr(getattr(e, "response", None), "status_code", None)


def _create_repo(api, repo_id: str, private: bool, token, api_factory) -> None:
    """Create the repo the confirmed plan said was new, with exist_ok=False, then read it back: it must exist with the
    confirmed visibility. Raises UploadFailed (nothing committed) otherwise: FAILED_NOTHING when it was there already
    (409: made by someone or something else after the plan, its visibility never confirmed) or the hub refused;
    CREATED_NOTHING when it was made but cannot be read back or has another visibility; after an unclear failure
    (a timeout, a broken connection, a 5xx) the repo is looked up: CREATED_NOTHING when it is there, FAILED_NOTHING
    when it is not, REPO_MAY_EXIST when that cannot be told."""
    want = "private" if private else "public"
    try:
        api.create_repo(repo_id, repo_type="model", private=private, exist_ok=False)
    except Exception as e:  # noqa: BLE001 - what the hub or the connection said
        if _status_of(e) == 409:
            raise UploadFailed(f"Not uploaded: {repo_id} appeared on the hub after you confirmed, so its visibility "
                               "was never confirmed. Nothing was uploaded; look at the plan again.", FAILED_NOTHING) \
                from e
        if _hub_rejected(e):
            raise UploadFailed(f"Not uploaded: {type(e).__name__}: {e}", FAILED_NOTHING) from e
        try:
            state = repo_state(repo_id, token, api_factory)
        except Exception:  # noqa: BLE001
            state = None
        if state is None:
            raise UploadFailed(f"Creating the repo got no clear answer ({type(e).__name__}: {e}), so it may exist "
                               f"now; nothing was uploaded. Look at {repo_id} on the hub, and its visibility, before "
                               "you upload again.", REPO_MAY_EXIST) from e
        if state["exists"]:
            raise UploadFailed(f"The repo was created, but nothing was uploaded (creating it got no clear answer: "
                               f"{type(e).__name__}: {e}). Check its visibility on the hub before you upload again.",
                               CREATED_NOTHING) from e
        raise UploadFailed(f"Not uploaded: {type(e).__name__}: {e}", FAILED_NOTHING) from e
    try:
        state = repo_state(repo_id, token, api_factory)
    except Exception as e:  # noqa: BLE001
        raise UploadFailed(f"The repo was created, but it could not be read back to check that it is {want} "
                           f"({type(e).__name__}: {e}), so nothing was uploaded. Check it on the hub.",
                           CREATED_NOTHING) from e
    if not state["exists"] or bool(state["private"]) != private:
        seen = "not found" if not state["exists"] else ("private" if state["private"] else "public")
        raise UploadFailed(f"The repo was created, but reading it back says {seen}, not the {want} repo you "
                           "confirmed, so nothing was uploaded. Check it on the hub.", CREATED_NOTHING)
