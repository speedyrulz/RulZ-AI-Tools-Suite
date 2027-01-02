"""Single-file downloads: Comfy-Org's ComfyUI repackages for the model a config trains (model_source "files" with a
file left empty), in the quant picked for it, the family's turbo LoRA (turbo_lora "auto"; none when samples render a
Turbo checkpoint), its sampling LoRA (sample_lora "auto": MOSS-Image Base's SFT LoRA) and its training adapter
(training_adapter "auto").

    planned_downloads(cfg)  what a run would fetch: [(field, repo, file)]
    resolve_downloads(cfg)  a copy of cfg with those fields set to the local files, downloading what is missing
                            (Hugging Face's cache: a second run, or another model sharing a file, reuses it)
"""
from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

from .config import (ARCH_GUIDANCE_LORA, ARCH_SAMPLE_MODEL, ARCH_TRAINING_ADAPTER, ARCH_TURBO, COMFY_DIFFUSION_FILES, COMFY_DIFFUSION_QUANTS, COMFY_REPOS,
                     COMFY_TEXT_ENCODER_FILES, COMFY_TEXT_ENCODER_QUANTS, COMFY_VAE_FILES, SDXL_SINGLE_FILE, TrainConfig)
from .config import (COMFY_DEFAULT_QUANT, COMFY_TEXT_ENCODER_REPOS, COMFY_VAE_REPOS, MGIT_FILE, MGIT_REPO,
                     WAN22_14B_FAMILIES, training_adapter_for, training_adapter_in_finetune)
from .config import COMFY_QUANT_NAMES, auto_sample_lora, auto_turbo_entry, preview_recipe_for

log = logging.getLogger("rulztrainer")


def _file_quant(fam: str, quant: str) -> str:
    """The format to fetch: the config's default names the family's own default where it has no int8 file."""
    return COMFY_DEFAULT_QUANT.get(fam, quant) if quant == "int8_convrot" else quant


def _has_model(cfg: TrainConfig) -> bool:
    """The diffusion model is the user's own: transformer_file, or a link (transformer_link) the start's pre-pass
    downloads (rulztrainer.modellink.materialize_links). Never planned as the standard download then."""
    return bool(cfg.transformer_file or getattr(cfg, "transformer_link", ""))


def _ltx2_downloads(cfg: TrainConfig) -> list[tuple[str, str, str]]:
    """LTX-2.3's files: Lightricks' all-in-one model file (bf16 or fp8; it holds both VAEs and the vocoder, so
    vae_file stays empty and means the same file) and Comfy-Org's Gemma 3 12B. The defaults (int8_convrot) name no
    LTX file: bf16 for the model (quantized on load as transformer_quant says), fp8_scaled for Gemma."""
    from .config import LTX2_DEFAULT_QUANTS, LTX2_MODEL_FILES, LTX2_TEXT_ENCODER_REPO

    out = []
    if not _has_model(cfg):
        quant = cfg.model_file_quant
        # model_path names one of Lightricks' two repos, or nothing (TrainConfig's default is another family's repo id).
        # Any other path is refused, as for the other families: the dev model in its place would be another model
        named = (cfg.model_path or "").strip().rstrip("/").lower()
        dev, fp8 = LTX2_MODEL_FILES["bf16"][0], LTX2_MODEL_FILES["fp8"][0]
        if named == fp8.lower():
            if quant == "bf16":
                raise ValueError(f"model_file_quant 'bf16': {fp8} has fp8 only. Set model_path {dev} for the bf16 file")
            quant = "fp8" if quant == "int8_convrot" else quant
        elif named not in ("", dev.lower(), TrainConfig.model_path.lower()):
            raise ValueError(f"LTX-2.3: no single-file download for model_path {cfg.model_path!r}. Set transformer_file "
                             f"to your own LTX-2.3 file, or model_path to {dev} or {fp8}")
        quant = LTX2_DEFAULT_QUANTS["model"] if quant == "int8_convrot" else "fp8" if quant == "fp8_scaled" else quant
        if quant not in LTX2_MODEL_FILES:
            raise ValueError(f"model_file_quant {cfg.model_file_quant!r}: LTX-2.3 has {', '.join(LTX2_MODEL_FILES)} "
                             "files (Lightricks' nvfp4 file is not read: set transformer_quant nvfp4 instead)")
        out.append(("transformer_file", *LTX2_MODEL_FILES[quant]))
    if not cfg.text_encoder_file:
        quant = cfg.text_encoder_file_quant
        quant = LTX2_DEFAULT_QUANTS["text_encoder"] if quant == "int8_convrot" else quant
        if quant not in COMFY_TEXT_ENCODER_QUANTS["ltx2"]:
            raise ValueError(f"text_encoder_file_quant {cfg.text_encoder_file_quant!r}: {LTX2_TEXT_ENCODER_REPO} has "
                             f"{', '.join(COMFY_TEXT_ENCODER_QUANTS['ltx2'])}")
        out.append(("text_encoder_file", LTX2_TEXT_ENCODER_REPO, COMFY_TEXT_ENCODER_FILES["ltx2"][quant]))
    return out


def _wan14_downloads(cfg: TrainConfig, fam: str) -> list[tuple[str, str, str]]:
    """Wan 2.2 A14B's files (Comfy-Org's repackage): the high-noise expert (transformer_file), the low-noise one
    (transformer_file_2) in fp16 (model_file_quant bf16) or fp8_scaled (the default: int8_convrot has no file), the
    5B's UMT5-XXL, and the Wan 2.1 VAE. A file already set is not fetched."""
    from .config import COMFY_QUANT_NAMES, WAN22_14B_FILES

    repo = COMFY_REPOS[fam]
    out = []
    if bool(cfg.transformer_file) != bool(cfg.transformer_file_2):  # (validate refuses it first; a pair is two files)
        raise ValueError("Wan 2.2 A14B needs both experts: set transformer_file (high-noise) and transformer_file_2 "
                         "(low-noise), or leave both empty to download them")
    if not (cfg.transformer_file and cfg.transformer_file_2):
        quant = _file_quant(fam, cfg.model_file_quant)
        if quant not in COMFY_DIFFUSION_QUANTS[fam]:
            raise ValueError(f"model_file_quant {cfg.model_file_quant!r}: {repo} has "
                             f"{', '.join(COMFY_DIFFUSION_QUANTS[fam])} for Wan 2.2 A14B")
        token = COMFY_QUANT_NAMES[fam].get(quant, quant)
        if not cfg.transformer_file:
            out.append(("transformer_file", repo, WAN22_14B_FILES[fam].format(expert="high", quant=token)))
        if not cfg.transformer_file_2:
            out.append(("transformer_file_2", repo, WAN22_14B_FILES[fam].format(expert="low", quant=token)))
    if not cfg.text_encoder_file:
        te_quant = cfg.text_encoder_file_quant
        if te_quant not in COMFY_TEXT_ENCODER_QUANTS[fam]:
            raise ValueError(f"text_encoder_file_quant {cfg.text_encoder_file_quant!r}: {repo} has "
                             f"{', '.join(COMFY_TEXT_ENCODER_QUANTS[fam])}")
        out.append(("text_encoder_file", COMFY_TEXT_ENCODER_REPOS.get(fam, {}).get(te_quant, repo),
                    COMFY_TEXT_ENCODER_FILES[fam][te_quant]))
    if not cfg.vae_file:
        out.append(("vae_file", repo, COMFY_VAE_FILES[fam]))
    return out


def auto_turbo(cfg: TrainConfig, fam: str | None = None) -> tuple[str, str] | None:
    """(repo, file) turbo_lora "auto" stands for: the family's turbo LoRA, None for a family without one or when
    samples render a model that is already distilled."""
    from .archs import guess_arch_name

    fam = fam or guess_arch_name(cfg)
    entry = auto_turbo_entry(fam, cfg.preview_recipe)
    if entry is None or cfg.samples_on_distilled_model():
        return None
    return entry["repo"], entry["file"]


def auto_turbo_2(cfg: TrainConfig, fam: str | None = None) -> tuple[str, str] | None:
    """(repo, file) turbo_lora_2 "auto" stands for. Wan 2.2 A14B's Lightning LoRA is a pair: turbo_lora the
    high-noise expert's, turbo_lora_2 the low-noise one's (the family's own pair comes together: turbo_lora set to a
    file of yours leaves turbo_lora_2 to you)."""
    from .archs import guess_arch_name

    fam = fam or guess_arch_name(cfg)
    if cfg.turbo_lora != "auto" or fam not in WAN22_14B_FAMILIES or cfg.samples_on_distilled_model():
        return None
    return ARCH_TURBO[fam]["repo"], ARCH_TURBO[fam]["file_2"]


def _recipe_model_file(cfg: TrainConfig, fam: str) -> tuple[str, str] | None:
    """(repo, file) of the preview recipe's sampling model as one of Comfy-Org's single files (model_source "files"):
    Fizgig renders Z-Image Base and FLUX 3 Klein Base on their distilled file, not a whole diffusers repo. None without
    the recipe, for a sampling model of the user's own, and for one with no such file (Anima Turbo: its own rule)."""
    model = preview_recipe_for(fam, cfg.preview_recipe).get("model")
    if (not model or cfg.model_source != "files" or cfg.finetune  # (a fine-tune renders itself)
            or cfg.sample_model_path.strip().rstrip("/").lower() != model["path"].lower()):
        return None
    pattern = COMFY_DIFFUSION_FILES.get(model["path"])
    if pattern is None:
        return None
    # the training model's format where the sampling model has it, else int8 (which both have)
    quant = _file_quant(fam, cfg.model_file_quant)
    has = pattern if isinstance(pattern, dict) else COMFY_DIFFUSION_QUANTS[fam]
    quant = quant if quant in has else "int8_convrot"
    if isinstance(pattern, dict):
        return pattern[quant]
    return COMFY_REPOS[fam], pattern.format(quant=COMFY_QUANT_NAMES.get(fam, {}).get(quant, quant))


def planned_downloads(cfg: TrainConfig) -> list[tuple[str, str, str]]:
    """(config field, repo, file) for every file the config leaves to a download."""
    from .archs import guess_arch_name

    fam = guess_arch_name(cfg)  # (a single file names its own family: an SDXL checkpoint with no hint in its name)
    out = []
    if cfg.model_source == "files" and fam == "sdxl":
        # SDXL's all-in-one checkpoint holds the UNet, both text encoders and the VAE: transformer_file alone (an empty
        # text_encoder_file / vae_file means the same file; a separate VAE file may be set). Left empty, the base 1.0
        # checkpoint is downloaded
        if not _has_model(cfg):
            out.append(("transformer_file", *SDXL_SINGLE_FILE))
    elif cfg.model_source == "files" and fam == "ostris_mgit":
        # Ostris MGIT's one all-in-one file (about 17 GB, bf16) holds the transformer, the word table that is its text
        # encoder, the vision tower and the image tokenizer: transformer_file alone (text_encoder_file and vae_file mean the
        # same file). Left empty, Ostris' release is downloaded; the prompt tokenizer (the repo's tokenizer/ folder) is
        # fetched by mgit/loading.py when the file has none beside it
        if not _has_model(cfg):
            out.append(("transformer_file", MGIT_REPO, MGIT_FILE))
    elif cfg.model_source == "files" and fam == "ltx2":
        out += _ltx2_downloads(cfg)
    elif fam == "ltx25" and cfg.model_source == "files":
        # LTX-2.5 is read from its diffusers repo only (rulztrainer.ltx2.loading25, which downloads what it reads, the
        # gated-repo message included); only the distilled LoRA below is a file download
        from .ltx2.single_file import LTX25_SINGLE_FILE_MESSAGE

        raise ValueError(LTX25_SINGLE_FILE_MESSAGE)
    elif cfg.model_source == "files" and fam in WAN22_14B_FAMILIES:
        out += _wan14_downloads(cfg, fam)
    elif cfg.model_source == "files" and fam not in COMFY_REPOS:
        # a family nobody publishes single files of (PAN 2): every file has to be set
        missing = [f for f in ("transformer_file", "text_encoder_file", "vae_file")
                   if not (_has_model(cfg) if f == "transformer_file" else getattr(cfg, f))]
        if missing:
            raise ValueError(f"No single-file download exists for {fam}: set {', '.join(missing)} (for PAN 2, the "
                             "files scripts/pan2/convert_pan2.py makes), or use the Hugging Face source")
    elif cfg.model_source == "files":
        repo = COMFY_REPOS[fam]
        if not _has_model(cfg):
            pattern = COMFY_DIFFUSION_FILES.get(cfg.model_path)
            if pattern is None:
                raise ValueError(f"No single-file download for {cfg.model_path}: pick one of the listed models, set the "
                                 "diffusion model file, or use the Hugging Face source")
            model_quant = _file_quant(fam, cfg.model_file_quant)
            if model_quant not in COMFY_DIFFUSION_QUANTS[fam]:
                raise ValueError(f"model_file_quant {cfg.model_file_quant!r}: {COMFY_REPOS[fam]} has "
                                 f"{', '.join(COMFY_DIFFUSION_QUANTS[fam])}")
            quant = COMFY_QUANT_NAMES.get(fam, {}).get(model_quant, model_quant)
            if isinstance(pattern, dict):  # one repo per format (FLUX.2 Klein's, Z-Image's)
                if quant not in pattern:  # (Z-Image Base has no nvfp4 file)
                    raise ValueError(f"model_file_quant {cfg.model_file_quant!r}: {cfg.model_path} has "
                                     f"{', '.join(pattern)}")
                out.append(("transformer_file", *pattern[quant]))
            else:
                out.append(("transformer_file", repo, pattern.format(quant=quant)))
        if not cfg.text_encoder_file:
            te_quant = (cfg.text_encoder_file_quant if fam == "wan22_5b"
                        else _file_quant(fam, cfg.text_encoder_file_quant))
            if te_quant not in COMFY_TEXT_ENCODER_QUANTS[fam]:
                raise ValueError(f"text_encoder_file_quant {cfg.text_encoder_file_quant!r}: {COMFY_REPOS[fam]} has "
                                 f"{', '.join(COMFY_TEXT_ENCODER_QUANTS[fam])}")
            te_repo = COMFY_TEXT_ENCODER_REPOS.get(fam, {}).get(te_quant, repo)
            te_file = COMFY_TEXT_ENCODER_FILES[fam]
            out.append(("text_encoder_file", te_repo,
                        te_file[te_quant] if isinstance(te_file, dict) else te_file.format(quant=te_quant)))
        if not cfg.vae_file:
            out.append(("vae_file", COMFY_VAE_REPOS.get(fam, repo), COMFY_VAE_FILES[fam]))
    if cfg.turbo_lora == "auto" and (turbo := auto_turbo(cfg, fam)):
        out.append(("turbo_lora", *turbo))
    if fam == "anima" and cfg.sample_model_path and not Path(cfg.sample_model_path).expanduser().exists():
        # the sampling model by a release name (circlestone-labs/Anima-Turbo): downloaded and replaced by its local file
        # before the run, so the text cache of its LLM adapter is tagged by the file's own fingerprint from the start
        from .anima.loading import named_file

        named = named_file(cfg.sample_model_path)
        if named is not None:
            out.append(("sample_model_path", *named))
    default = ARCH_SAMPLE_MODEL.get(fam)
    if (default is not None and not cfg.finetune  # (a fine-tune renders itself)
            and cfg.sample_model_path.strip().rstrip("/").lower() == default["path"].lower()):
        # the family's default sampling model: fetched with the other files, so a gated repo stops the start of the run
        # and not its first sample
        out.append(("sample_model_path", default["path"], default["file"]))
    if named := _recipe_model_file(cfg, fam):
        out.append(("sample_model_path", *named))
    if cfg.turbo_lora_2 == "auto" and (turbo := auto_turbo_2(cfg, fam)):
        out.append(("turbo_lora_2", *turbo))
    look = auto_sample_lora(fam, cfg.preview_recipe)
    if cfg.sample_lora == "auto" and look and cfg.samples_on_base_model():
        out.append(("sample_lora", look["repo"], look["file"]))
    if cfg.guidance_lora == "auto" and fam in ARCH_GUIDANCE_LORA:
        out.append(("guidance_lora", ARCH_GUIDANCE_LORA[fam]["repo"], ARCH_GUIDANCE_LORA[fam]["file"]))
    if (cfg.training_adapter == "auto" and fam in ARCH_TRAINING_ADAPTER
            and (not cfg.finetune or training_adapter_in_finetune(fam, cfg))):  # ("finetune" in its ARCH_TRAINING_ADAPTER entry)
        adapter = training_adapter_for(fam, cfg.model_path, cfg)
        if adapter is not None:  # (Z-Image Base has none: the field resolves to "" below)
            out.append(("training_adapter", *adapter))
    return out


def fam_is_wan14(cfg: TrainConfig) -> bool:
    from .archs import guess_arch_name

    return guess_arch_name(cfg) in WAN22_14B_FAMILIES


def resolve_downloads(cfg: TrainConfig, progress=None) -> TrainConfig:
    """cfg with every planned file downloaded (or found in the cache) and its field set to the local path."""
    from .downloads import ensure_hf_file

    changes = {}
    for field, repo, file in planned_downloads(cfg):
        try:
            path = ensure_hf_file(repo, file, file.rsplit("/", 1)[-1], progress)
        except Exception as e:  # noqa: BLE001
            from .flux3.loading import gated_error, is_gated_error

            if is_gated_error(e):  # a gated repo (Black Forest Labs'): say what to accept, not just "401"
                raise gated_error(repo, e) from e
            raise
        log.info("%s: %s (%s)", field, path, repo)
        changes[field] = str(path)
    if cfg.turbo_lora == "auto" and "turbo_lora" not in changes:
        if cfg.samples_on_distilled_model():
            log.info("turbo_lora auto: none, the sampling model is already a distilled (Turbo) checkpoint")
        changes["turbo_lora"] = ""  # a family without a turbo LoRA, or a Turbo model that needs none
    if cfg.turbo_lora_2 == "auto" and "turbo_lora_2" not in changes and fam_is_wan14(cfg):
        changes["turbo_lora_2"] = ""  # the low-noise Lightning file: none (turbo_lora "" or a distilled sampling model)
    if cfg.sample_lora == "auto" and "sample_lora" not in changes:
        changes["sample_lora"] = ""  # samples render another model than the family's base checkpoint (SFT, Turbo)
    if cfg.guidance_lora == "auto" and "guidance_lora" not in changes:
        changes["guidance_lora"] = ""  # another family than Ideogram 4
    if cfg.training_adapter == "auto" and "training_adapter" not in changes:
        changes["training_adapter"] = ""  # a family without a training adapter (or a fine-tune of one that drops it)
    return dataclasses.replace(cfg, **changes) if changes else cfg
