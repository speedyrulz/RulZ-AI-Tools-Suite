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

import getpass
import json
import re
import shutil
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__
from . import combined as CB
from . import runreport
from .savemeta import _clean, _is_path

try:  # imported here so a test can replace them; the hub is only reached by repo_state() and upload_card()
    from huggingface_hub import CommitOperationAdd, HfApi
except Exception:  # noqa: BLE001
    CommitOperationAdd = HfApi = None

FORMAT = "rulz-model-card"
VERSION = 1
CARD_DIR = "card"
LICENSES = {  # the choices offered (HF licence ids); "" = not chosen
    "": "Not chosen (the card says it follows the base model's licence)", "other": "Other (name and link below)", "apache-2.0": "Apache 2.0",
    "mit": "MIT", "openrail++": "OpenRAIL++", "creativeml-openrail-m": "CreativeML OpenRAIL-M",
    "cc-by-nc-4.0": "CC BY-NC 4.0", "flux-1-dev-non-commercial-license": "FLUX.1 [dev] Non-Commercial License"}
# base model names Civitai's form offers, where the mapping is certain (anything else is sent as "Other")
CIVITAI_BASES = {"sdxl": "SDXL 1.0", "flux2_klein": "Flux.2 Klein 9B", "flux2_klein4b": "Flux.2 Klein 4B"}
_VIDEO_ARCHS = ("wan22", "ltx")
_PLAIN = {"output", "outputs", "jobs", "job", "runs", "run", "train", "training", "trainer", "data", "models", "model",
          "loras", "lora", "users", "user", "home", "desktop", "documents", "downloads", "coding", "ai", "temp", "tmp",
          "projects", "apps", "app", "work", "workspace", "src", "code", "rulztrainer", "rulz", "repos", "git",
          "appdata", "local", "claude", "worktrees", "images", "image", "dataset", "datasets", "photos", "pics",
          "input", "inputs", "img", "imgs", "files", "samples", "probes", "card"}


class CardError(Exception):
    """A card that cannot be made or uploaded; the message says why. `problems` holds privacy problems if any."""

    def __init__(self, message: str, problems: list | None = None):
        super().__init__(message)
        self.problems = problems or []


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


def list_loras(job_dir) -> list[dict]:
    """The LoRAs directly in a job folder: [{name, path, step, final, size}], the final file first, then the step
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
        out.append({"name": p.name, "path": p, "step": step, "final": final, "size": p.stat().st_size})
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
    return any(str(arch.get("name") or "").startswith(p) for p in _VIDEO_ARCHS)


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


def default_options(job_dir, source_lora: str) -> CardOptions:
    """The options a dialog starts from for one LoRA: a neutral title (never the job name), the repo file name made
    from it, the trigger word from config.yaml, the licence from an LTX header."""
    job_dir = Path(job_dir)
    path = _lora_path(job_dir, source_lora)
    header = read_header(path)
    cfg = _run_config(job_dir)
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


def matching_scores(job_dir, step) -> dict | None:
    """The likeness.jsonl record whose step is `step` (the last one when a race wrote several), reduced to its score
    fields; None when no record has that step. Another step's scores are never used."""
    if step is None:
        return None
    rows = [r for r in runreport._jsonl(Path(job_dir) / "likeness.jsonl") if isinstance(r, dict)]
    rows = [r for r in rows if r.get("step") == step]
    if not rows:
        return None
    rec = rows[-1]
    keep = ("face", "body", "combined", "face_norm", "body_norm")
    return {k: rec[k] for k in keep if isinstance(rec.get(k), (int, float))} or None


def sample_images(job_dir, step) -> dict:
    """The probe renders of a run for the picker: {"step": [paths of that step], "all": {step: [paths]}}. Per-person
    renders (they carry a person's name) are not offered."""
    run = runreport.probe_images(Path(job_dir) / "probes")
    by_step: dict = {}
    for (_racer, s, _kind), seeds in sorted(run.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        by_step.setdefault(s, []).extend(seeds[k] for k in sorted(seeds))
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
    """The header's keys with the gaps filled from the run's config.yaml (public fields only, never a path): a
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
    try:  # a LoRA from an EVA start says so (eva.metadata); a default one has no such key
        start = json.loads(header.get("rulztrainer_lora_init") or "{}")
    except (TypeError, ValueError):
        start = {}
    if isinstance(start, dict) and start.get("lora_init") == "eva":
        rows.append(("LoRA start", "EVA: A started from the data's principal directions (per-layer ranks when "
                                   f"redistributed, eva_rho {start.get('eva_rho', 1):g})"))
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
        for rx, what in self.names:
            if rx.search(text):
                found.append(("block", f"contains {what}"))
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
        names = [p.relative_to(card_dir).as_posix() for p in card_dir.rglob("*")
                 if p.is_file() and p.name not in ("card.json", "civitai.txt")] if card_dir.is_dir() else []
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


def write_card(job_dir, opts: CardOptions) -> Path:
    """Write <job_dir>/card/ from scratch (the old folder is deleted first) and return it. Raises CardError when the
    LoRA or options are not usable, or when the privacy scan finds problems (the exception's .problems; the folder is
    then left in place without card.json, so it cannot be uploaded, for the user to read and fix)."""
    job_dir = Path(job_dir)
    src = _lora_path(job_dir, opts.source_lora)
    repo_file = _valid_repo_file(opts.repo_file)
    header = read_header(src)
    cfg = _run_config(job_dir)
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
    card = job_dir / CARD_DIR
    if card.exists():
        shutil.rmtree(card)
    card.mkdir()
    scanner = _Scanner(job_dir)
    write_cleaned_lora(src, card / repo_file, clean_header(header, job_dir, scanner))
    upload = ["README.md", repo_file]
    if images:
        (card / "images").mkdir()
        for i, p in enumerate(images, 1):
            dest = f"images/sample_{i:02d}.png"
            write_clean_image(p, card / dest)
            upload.append(dest)
    scores = matching_scores(job_dir, _step_of(src, header)) if opts.include_scores else None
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
        or bool(re.fullmatch(r"images/sample_\d{2}\.png", rel))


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


def repo_state(repo_id: str, token: str | None = None) -> dict:
    """{"exists": bool, "private": bool | None} for a model repo (private: None when it does not exist)."""
    if HfApi is None:
        raise CardError("huggingface_hub is not installed")
    repo_id = _valid_repo_id(repo_id)
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        info = HfApi(token=token or None).repo_info(repo_id, repo_type="model")
    except RepositoryNotFoundError:
        return {"exists": False, "private": None}
    return {"exists": True, "private": bool(getattr(info, "private", False))}


def hub_token() -> str | None:
    """The token huggingface_hub already has (HF_TOKEN or a saved login), None when there is none."""
    try:
        from huggingface_hub import get_token

        return get_token() or None
    except Exception:  # noqa: BLE001
        return None


def confirm_info(card_dir, repo_id: str, token: str | None, private: bool) -> dict:
    """What a confirm dialog shows and an upload is bound to: {"files": [(path, size)], "exists", "private" (the
    existing repo's visibility, None when new), "create_private" (the visibility a new repo would get)}."""
    repo_id = _valid_repo_id(repo_id)
    state = repo_state(repo_id, token)
    return {"files": [(rel, int(size)) for rel, size in upload_list(card_dir)], "exists": state["exists"],
            "private": state["private"], "create_private": bool(private)}


def upload_card(card_dir, repo_id: str, token: str | None, private: bool, message: str = "",
                allow_job_name: bool = False, *, confirmed: dict | None = None) -> str:
    """Upload exactly the manifest's files to a model repo in one commit; returns the repo URL. `confirmed` is the
    confirm_info() the user said yes to: the upload refuses unless the files and sizes, the repo's existence and
    visibility (and a new repo's visibility) are still exactly what was shown. Refuses a bad manifest or a card the
    privacy scan flags. The repo is created only when it does not exist; an existing repo keeps its visibility.
    README.md replaces any README there."""
    if HfApi is None or CommitOperationAdd is None:
        raise CardError("huggingface_hub is not installed")
    if not isinstance(confirmed, dict):
        raise CardError("Not uploaded: there is no confirmation of what would be sent.")
    card_dir = Path(card_dir)
    repo_id = _valid_repo_id(repo_id)
    manifest = read_manifest(card_dir)
    problems = privacy_scan(card_dir, card_dir.parent, allow_job_name=allow_job_name)
    if problems:
        raise CardError("Not uploaded, the card has problems: " + "; ".join(str(p) for p in problems), problems)
    now = confirm_info(card_dir, repo_id, token, private)
    if [tuple(f) for f in confirmed.get("files") or []] != now["files"]:
        raise CardError("Not uploaded: the card's files changed after you confirmed. Confirm again.")
    if any(confirmed.get(k) != now[k] for k in ("exists", "private", "create_private")):
        raise CardError("Not uploaded: the repo or its visibility changed after you confirmed. Confirm again.")
    api = HfApi(token=token or None)
    if not now["exists"]:
        api.create_repo(repo_id, repo_type="model", private=bool(private), exist_ok=True)
    ops = [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(card_dir / rel)) for rel in manifest["upload"]]
    api.create_commit(repo_id=repo_id, repo_type="model", operations=ops,
                      commit_message=(message or "Add model card and LoRA").strip())
    return f"https://huggingface.co/{repo_id}"
