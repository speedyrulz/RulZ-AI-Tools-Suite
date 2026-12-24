"""Publish a run's LoRA to a Hugging Face model repository, with a model card.

    python -m rulzmusic.publish <run folder> <lora file name> <user/repo> [--public] [--samples] [--dry-run]

What goes up: the LoRA, the files that belong to it (its ComfyUI workflow with the prompt emptied, Stable Audio 3's
NOTICE and LICENSE, the Stability-format copy), a README.md model card (base model, adapter and training settings, the rights you recorded,
how to load it) and, only when asked, the sample renders of that step. Never the dataset, its captions or lyrics,
local paths or the run's logs. The repository is created private unless asked otherwise; an existing repository keeps
its visibility. A run whose rights are unknown is refused: record them on the Dataset page first.

The token is huggingface_hub's own: HF_TOKEN, or the one saved by `hf auth login`.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

log = logging.getLogger("rulzmusic")

REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}$")
COMPANIONS = (".workflow.json", ".NOTICE.txt", ".LICENSE.md")
MAX_SAMPLES = 4
DELTA_NAME = "finetune-delta.safetensors"  # rulzmusic.core.loop.DELTA_FILE (importing it loads torch)
PUBLISHABLE_RIGHTS = ("own", "licensed", "public-domain", "other")
BASE_MODELS = {
    "acestep15": {"base": "ACE-Step/acestep-v15-base", "sft": "ACE-Step/acestep-v15-sft",
                  "xl-base": "ACE-Step/acestep-v15-xl-base", "xl-sft": "ACE-Step/acestep-v15-xl-sft"},
    "stableaudio3": {v: f"stabilityai/stable-audio-3-{v}" for v in ("small-music-base", "small-sfx-base", "medium-base")},
    "yue2": {"3b": "m-a-p/YuE2-3B"},
    "heartmula": {"3b": "HeartMuLa/HeartMuLa-oss-3B-happy-new-year"},
}
DEFAULT_VARIANTS = {"acestep15": "base", "stableaudio3": "small-music-base", "yue2": "3b", "heartmula": "3b"}
FAMILY_NAMES = {"acestep15": "ACE-Step 1.5", "stableaudio3": "Stable Audio 3", "yue2": "YuE2",
                "heartmula": "HeartMuLa"}
RIGHTS_TEXT = {"own": "the songs are the trainer's own work", "licensed": "the songs were used under a licence",
               "public-domain": "the songs are in the public domain", "other": "see the note below"}


class PublishError(ValueError):
    """A sentence for the user: why this cannot be published as asked."""


# ---- what a run has
def run_config(run: str | Path) -> dict:
    path = Path(run) / "run_config.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise PublishError(f"{path.name} is missing or unreadable in this run: {e}") from None
    if not isinstance(data, dict):
        raise PublishError(f"{path.name} does not hold a run configuration")
    return data


def lora_files(run: str | Path) -> list[str]:
    """The LoRA files at the top of a run folder that can be published (the run's own, kept checkpoints, LoRAs
    extracted from a fine-tune), newest first. Stable Audio 3's `_sa3` copy goes along with its LoRA instead; a
    fine-tune's delta file is no LoRA."""
    run = Path(run)
    files = [p for p in run.glob("*.safetensors") if p.is_file() and not p.stem.endswith("_sa3")
             and p.name != DELTA_NAME]
    return [p.name for p in sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)]


def companions(lora: Path) -> list[Path]:
    out = [lora.with_name(lora.stem + suffix) for suffix in COMPANIONS]
    out.append(lora.with_name(lora.stem + "_sa3.safetensors"))
    return [p for p in out if p.is_file()]


def lora_metadata(lora: Path) -> dict[str, str]:
    """The file's metadata; ACE-Step's and Stable Audio 3's `rulzmusic_<name>` entries also as `<name>`, which is how
    YuE2 and HeartMuLa write them."""
    try:
        from safetensors import safe_open

        with safe_open(str(lora), framework="pt") as f:
            raw = dict(f.metadata() or {})
    except Exception as e:  # noqa: BLE001
        raise PublishError(f"{lora.name} is not a readable .safetensors file: {e}") from None
    prefix = "rulzmusic_"
    return {**{k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}, **raw}


def lora_step(meta: dict[str, str]) -> int | None:
    for key in ("steps", "step"):
        try:
            return int(meta[key])
        except (KeyError, ValueError, TypeError):
            continue
    return None


def sample_files(run: str | Path, step: int | None, limit: int = MAX_SAMPLES) -> list[Path]:
    """Up to `limit` sample renders of the run at `step` (else its last step with samples), from status.json."""
    run = Path(run)
    try:
        samples = json.loads((run / "status.json").read_text(encoding="utf-8")).get("samples") or []
    except (OSError, ValueError, AttributeError):
        return []
    from .webui.jobs import safe_relative

    # the text is checked before the disk is touched: status.json may come from a rented machine
    rows = [s for s in samples if isinstance(s, dict) and isinstance(s.get("path"), str) and safe_relative(s["path"])
            and isinstance(s.get("step"), int)]
    if not rows:
        return []
    steps = sorted({s["step"] for s in rows})
    chosen = step if step in steps else max(steps)
    out = []
    for s in rows:
        path = (run / s["path"]).resolve()
        if s["step"] == chosen and path.is_file() and run.resolve() in path.parents and path not in out:
            out.append(path)
    return out[:limit]


def custom_tag(cfg: dict) -> str:
    """The first custom tag of the run's songs (the word to put in a caption), when the dataset is reachable."""
    dataset = Path(str(cfg.get("dataset") or ""))
    if not str(cfg.get("dataset") or "") or not dataset.is_dir():
        return ""
    try:
        from .runsettings import read_sidecars, scan_dataset, song_edits

        excluded, _ = song_edits(dataset, cfg.get("exclude"), {})
        songs = [p for p in scan_dataset(dataset) if p.relative_to(dataset).as_posix() not in excluded]
        for audio in songs[:50]:
            tag = str(read_sidecars(audio).get("custom_tag") or "").strip()
            if tag:
                return tag
    except Exception:  # noqa: BLE001
        pass
    return ""


def check_rights(meta: dict[str, str], cfg: dict) -> dict[str, str]:
    source = meta.get("rights_source") or ((cfg.get("rights") or {}).get("source") if isinstance(cfg.get("rights"), dict) else None)
    source = str(source or "unknown")
    if source not in PUBLISHABLE_RIGHTS:
        raise PublishError("The rights of this run's songs are unknown. Record them on the Dataset page (Rights) and "
                           "train or keep the LoRA again, so the published card can say what the songs are.")
    return {"source": source, "note": str(meta.get("rights_note") or "")}


# ---- the card
def model_card(cfg: dict, lora: Path, meta: dict[str, str], rights: dict[str, str], repo_id: str,
               samples: list[str], tag: str = "", rights_note: bool = False, samples_step: int | None = None,
               workflow: bool = False) -> str:
    family = str(cfg.get("family") or "acestep15")
    model = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    train = cfg.get("train") if isinstance(cfg.get("train"), dict) else {}
    variant = str(model.get("variant") or DEFAULT_VARIANTS.get(family, ""))
    base = BASE_MODELS.get(family, {}).get(variant, "")
    extracted = bool(meta.get("finetune"))  # a plain LoRA taken from a full fine-tune, whatever the run's adapter says
    adapter = "lora" if extracted else str(model.get("adapter") or "lora")
    kind = adapter.upper() if adapter != "lokr" else "LoKr"
    if model.get("dora") and not extracted:
        kind += " with DoRA"
    name = repo_id.split("/", 1)[1]
    sa3 = family == "stableaudio3"
    comfy = family != "heartmula"  # ComfyUI has no HeartMuLa nodes
    front = ["---", f"base_model: {base}" if base else None, "library_name: comfyui" if comfy else None,
             "tags:", "- lora", f"- {family}", "- text-to-audio", "- music", "- rulz-music-trainer",
             "license: other" if sa3 else "license: cc-by-nc-4.0" if family == "yue2" else None,
             "license_name: stability-ai-community" if sa3 else None,
             "---"]
    lines = [l for l in front if l is not None]
    lines += ["", f"# {name}", "",
              f"A {kind} {'extracted from a full fine-tune of' if extracted else 'for'} "
              f"{FAMILY_NAMES.get(family, family)} ({variant}), trained with "
              "[RulZ Music Trainer](https://github.com/speedyrulz/RulZ-AI-Tools-Suite).", ""]
    if tag:
        lines += [f"Put **{tag}** in your caption: the songs it was trained on were captioned with it.", ""]
    lines += ["## Use it", ""]
    if comfy:
        # YuE2's file also holds keys for the text encoder (its token expert), which the model-only node skips
        loader = "LoraLoader* (model and CLIP)" if family == "yue2" else "LoraLoaderModelOnly*"
        lines.append(f"- **ComfyUI:** put `{lora.name}` in `models/loras` and load it with *{loader} on the "
                     f"{FAMILY_NAMES.get(family, family)} model. "
                     + (f"`{lora.stem}.workflow.json` is a ready workflow: drag it into ComfyUI. " if workflow else "")
                     + "Start at strength 1 and try 0.5 to 1.25.")
    else:
        lines.append(f"- `{lora.name}` names its layers after heartlib's own parameters (`<module>.lora_A.weight` and "
                     "`<module>.lora_B.weight`, alpha / rank already in lora_B), for a loader that merges such files. "
                     "ComfyUI has no built-in HeartMuLa nodes.")
    if sa3 and lora.with_name(lora.stem + "_sa3.safetensors").is_file():
        lines.append(f"- **Stability's own code:** `{lora.stem}_sa3.safetensors`.")
    lines += ["", "## Training", "", "| Setting | Value |", "| --- | --- |",
              f"| Base model | {base or variant} |", f"| Adapter | {kind} |"]
    if adapter == "lokr":
        lines.append(f"| LoKr factor | {model.get('lokr_factor', 8)} |")
    else:
        lines.append(f"| Rank / alpha | {meta.get('rank') or model.get('rank', '')} / {meta.get('alpha') or model.get('alpha', '')} |")
    step = lora_step(meta)
    rows = [("Steps", step if step is not None else train.get("steps")), ("Learning rate", train.get("lr")),
            ("Gradient accumulation", train.get("grad_accum")), ("Crop length (s)", model.get("max_seconds")),
            ("Weight average (EMA decay)", train.get("ema_decay")),
            ("Section crops", "on" if model.get("section_crops") else None),
            ("Train on", "instrumental stems" if model.get("audio_source") == "instrumental" else None),
            ("Loudness target (LUFS)", model.get("loudness_lufs"))]
    lines += [f"| {k} | {v:g} |" if isinstance(v, float) else f"| {k} | {v} |" for k, v in rows if v not in (None, "", 0)]
    lines += ["", "## Training data", "",
              f"Rights recorded by the trainer: **{rights['source']}** ({RIGHTS_TEXT.get(rights['source'], '')}). "
              "The songs themselves are not published."]
    if rights_note and rights.get("note"):
        lines += ["", f"> {rights['note']}"]
    if samples:
        at = "" if samples_step is None else \
            ", at the step of this LoRA" if samples_step == step else f", at step {samples_step}"
        lines += ["", "## Samples", "", f"Rendered during training{at}:", ""]
        lines += [f"- [{Path(s).name}](samples/{Path(s).name})" for s in samples]
    if sa3:
        lines += ["", "## Licence", "",
                  "Stable Audio 3 is under the Stability AI Community License: this LoRA comes with the base model's "
                  "licence and notice files, which must stay with it. Powered by Stability AI."]
    elif family in ("yue2", "heartmula") and meta.get("license"):
        lines += ["", "## Licence", "", meta["license"]]
    else:
        lines += ["", "## Licence", "", "The base model's licence applies to the base model; see its model page."]
    return "\n".join(lines).rstrip() + "\n"


# ---- staging and upload

def workflow_without_prompt(path: Path) -> str | None:
    """The ComfyUI workflow's JSON with its prompts emptied: the export fills them with a training song's caption and
    lyrics. None when the file is not a workflow that can be read (it is then left out)."""
    try:
        graph = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(graph, dict):
        return None
    empty = {"TextEncodeAceStepAudio1.5": ["", "[Instrumental]"], "CLIPTextEncode": [""]}
    for node in graph.get("nodes") if isinstance(graph.get("nodes"), list) else []:
        texts = empty.get(str(node.get("type"))) if isinstance(node, dict) else None
        widgets = node.get("widgets_values") if texts else None
        if isinstance(widgets, list):
            node["widgets_values"] = texts + widgets[len(texts):]
        elif texts:  # a shape this app does not write: nothing of it goes up
            node.pop("widgets_values", None)
    return json.dumps(graph, indent=1, ensure_ascii=False)


def stage(run: str | Path, lora_name: str, repo_id: str, folder: str | Path, include_samples: bool = False,
          rights_note: bool = False) -> list[str]:
    """Put everything that will be uploaded into `folder`; returns the file names (README.md first)."""
    run = Path(run)
    if not REPO_ID.match(repo_id or ""):
        raise PublishError("Give the repository as user/name (letters, digits, '-', '_' and '.').")
    if Path(lora_name).name != lora_name or lora_name not in lora_files(run):
        raise PublishError(f"{lora_name} is not a LoRA of this run.")
    lora = run / lora_name
    cfg = run_config(run)
    meta = lora_metadata(lora)
    rights = check_rights(meta, cfg)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for path in [lora, *companions(lora)]:
        if path.name.endswith(".workflow.json"):
            text = workflow_without_prompt(path)
            if text is None:
                log.warning("%s cannot be read and is left out", path.name)
                continue
            (folder / path.name).write_text(text, encoding="utf-8")
            names.append(path.name)
            continue
        shutil.copy2(path, folder / path.name)
        names.append(path.name)
    sa3_license = next((n for n in names if n.endswith(".LICENSE.md")), None)
    if sa3_license:  # also under the name the card's metadata links to
        shutil.copy2(folder / sa3_license, folder / "LICENSE.md")
        names.append("LICENSE.md")
    samples = sample_files(run, lora_step(meta)) if include_samples else []
    if samples:
        (folder / "samples").mkdir(exist_ok=True)
        for s in samples:
            shutil.copy2(s, folder / "samples" / s.name)
            names.append(f"samples/{s.name}")
    at = re.fullmatch(r"step-(\d+)", samples[0].parent.name) if samples else None
    card = model_card(cfg, lora, meta, rights, repo_id, [s.name for s in samples], custom_tag(cfg), rights_note,
                      int(at.group(1)) if at else None, workflow=f"{lora.stem}.workflow.json" in names)
    if sa3_license:
        card = card.replace("license_name: stability-ai-community\n",
                            "license_name: stability-ai-community\nlicense_link: LICENSE.md\n", 1)
    (folder / "README.md").write_text(card, encoding="utf-8")
    return ["README.md", *names]


def publish(run: str | Path, lora_name: str, repo_id: str, private: bool = True, include_samples: bool = False,
            rights_note: bool = False, api: Any = None, token: str | None = None) -> dict[str, Any]:
    """Create the repository (private unless `private` is False; an existing one keeps its visibility) and upload.
    Returns {"url", "files"}."""
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
    with tempfile.TemporaryDirectory(prefix="rulz-publish-") as tmp:
        files = stage(run, lora_name, repo_id, tmp, include_samples, rights_note)
        url = api.create_repo(repo_id, private=private, exist_ok=True, repo_type="model")
        api.upload_folder(repo_id=repo_id, folder_path=tmp, repo_type="model",
                          commit_message=f"{lora_name} from RulZ Music Trainer")
    return {"url": str(url), "files": files}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rulzmusic.publish", description=(__doc__ or "").splitlines()[0])
    parser.add_argument("run", help="run folder")
    parser.add_argument("lora", help="LoRA file name in the run folder")
    parser.add_argument("repo", help="Hugging Face repository, user/name")
    parser.add_argument("--public", action="store_true", help="create the repository public (default: private)")
    parser.add_argument("--samples", action="store_true", help="also upload the step's sample renders")
    parser.add_argument("--rights-note", action="store_true", help="also put your rights note in the card")
    parser.add_argument("--dry-run", metavar="DIR", help="only write what would be uploaded into DIR")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.dry_run:
            files = stage(args.run, args.lora, args.repo, args.dry_run, args.samples, args.rights_note)
            log.info("would upload to %s (%s):\n  %s", args.repo, "public" if args.public else "private",
                     "\n  ".join(files))
            return 0
        result = publish(args.run, args.lora, args.repo, not args.public, args.samples, args.rights_note)
    except PublishError as e:
        log.error("%s", e)
        return 1
    except Exception as e:  # noqa: BLE001 - Hugging Face or the network refused: a sentence, not a traceback
        code = getattr(getattr(e, "response", None), "status_code", None)
        hint = " (sign in with: hf auth login)" if code in (401, 403) or "Token" in type(e).__name__ else ""
        log.error("Not published: %s: %s%s", type(e).__name__, e, hint)
        return 1
    log.info("published to %s: %s", result["url"], ", ".join(result["files"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
