"""The Train page's form: defaults, the wizard's recommendations, the run config it makes and its validation.

The form is a flat dict (`form_defaults()` lists every key). `to_config` turns it into the nested dict the trainer
reads (`RunConfig`); `validate` builds `RunConfig`, `LoopConfig` and `AceStepSettings` from it and returns their error
texts. The contract's `samples` block may not be known to this checkout's `RunConfig` yet (the trainer side lands it
separately), so it is checked here and left out of the `RunConfig` that is built for validation when RunConfig lacks it.
`rights` is not written: the trainer reads it from `<dataset>/.rulz_dataset.json`.
"""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any

import yaml

from ..core.config import SCHEDULERS, LoopConfig
from ..families.acestep15.stage import AceStepSettings
from ..train import FILE_KEYS, RunConfig, check_loop_for_family
from .jobs import job_name_error

VARIANTS = ("base", "sft", "turbo")
TRAIN_VARIANTS = ("base", "sft")
AUDIO_SOURCES = {"mix": "Full songs", "instrumental": "Instrumental stems"}
PROMPT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
# A "24 GB" card reports 23.99 GiB (an RTX 4090: 24564 MiB), so the threshold sits a little below 24.
SMALL_GPU_GB = 23.5


def form_defaults(output_root: str = "", dataset: str = "") -> dict[str, Any]:
    """Every field of the Train page with the values of the wizard's recommendation for a small dataset."""
    form: dict[str, Any] = {
        "name": "my-style", "dataset": dataset, "output_root": output_root,
        "variant": "base", "rank": 8, "alpha": 16.0, "max_seconds": 30.0, "gradient_checkpointing": True,
        "audio_source": "mix", "loudness_lufs": None,
        "steps": 300, "lr": 1e-4, "lr_scheduler": "cosine", "warmup_steps": 15, "grad_accum": 4,
        "caption_dropout": 0.1, "seed": 0, "save_every": 75, "timestep_mode": "reference",
        "samples_every": 75, "samples_at_start": True, "samples_seconds": 30.0, "samples_steps": 50,
        "samples_guidance": 7.0, "samples_seed": 42,
        "prompts": [],
    }
    return form


def recommend(gpu_gb: float | None, songs: int, variant: str = "base") -> dict[str, Any]:
    """The wizard's starting settings for a dataset of `songs` songs on a GPU with `gpu_gb` GB (None: no CUDA GPU).

    Rank 8, alpha 16, lr 1e-4, cosine, warm-up 5 % of the steps, grad_accum 4, caption dropout 0.1, save and sample
    every steps / 4. Crop length: 30 s below 24 GB (twice as fast per step; measured on a 5090: 30 s crops need about
    6.5 GB including encoding, whole songs of 3-4 minutes about 5 GB), whole songs (240 s) from 24 GB up.
    Steps: 100 per song, at least 300 and at most 3000."""
    steps = max(300, min(3000, 100 * max(int(songs), 0)))
    quarter = max(1, steps // 4)
    return {
        "variant": variant if variant in TRAIN_VARIANTS else "base",
        "rank": 8, "alpha": 16.0, "lr": 1e-4, "lr_scheduler": "cosine",
        "max_seconds": 30.0 if gpu_gb is None or gpu_gb < SMALL_GPU_GB else 240.0,
        "steps": steps, "warmup_steps": round(steps * 0.05), "grad_accum": 4, "caption_dropout": 0.1,
        "save_every": quarter, "samples_every": quarter,
    }


# ----------------------------------------------------------------------------------------------------------------
# Form -> config
# ----------------------------------------------------------------------------------------------------------------

def _int(form: dict, key: str) -> int:
    value = form.get(key)
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key.replace('_', ' ')} must be a whole number") from None
    if number != int(number):
        raise ValueError(f"{key.replace('_', ' ')} must be a whole number")
    return int(number)


def _float(form: dict, key: str) -> float:
    try:
        return float(form.get(key))
    except (TypeError, ValueError):
        raise ValueError(f"{key.replace('_', ' ')} must be a number") from None


def _optional_float(form: dict, key: str) -> float | None:
    value = form.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        raise ValueError(f"{key.replace('_', ' ')} must be a number")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key.replace('_', ' ')} must be a number") from None


def job_dir_of(form: dict) -> Path:
    return Path(str(form.get("output_root") or "")) / str(form.get("name") or "")


def prompts_of(form: dict) -> list[dict[str, str]]:
    return [{"name": str(p.get("name") or "").strip(), "caption": str(p.get("caption") or ""),
             "lyrics": str(p.get("lyrics") or "")} for p in (form.get("prompts") or [])]


def to_config(form: dict, hf_cache_dir: str = "") -> dict[str, Any]:
    """The nested config dict for the trainer. Raises ValueError when a number field does not hold a number."""
    audio_source = str(form["audio_source"]) if "audio_source" in form and form["audio_source"] is not None else "mix"
    model: dict[str, Any] = {
        "variant": str(form.get("variant") or "base"), "rank": _int(form, "rank"), "alpha": _float(form, "alpha"),
        "max_seconds": _float(form, "max_seconds"), "gradient_checkpointing": bool(form.get("gradient_checkpointing")),
        "audio_source": audio_source, "loudness_lufs": _optional_float(form, "loudness_lufs"),
    }
    if hf_cache_dir.strip():
        model["hf_cache_dir"] = hf_cache_dir.strip()
    train = {
        "steps": _int(form, "steps"), "lr": _float(form, "lr"), "lr_scheduler": str(form.get("lr_scheduler") or ""),
        "warmup_steps": _int(form, "warmup_steps"), "batch_size": 1, "grad_accum": _int(form, "grad_accum"),
        "timestep_mode": str(form.get("timestep_mode") or "reference"),
        "caption_dropout": _float(form, "caption_dropout"), "save_every": _int(form, "save_every"),
        "seed": _int(form, "seed"),
    }
    samples = {
        "every": _int(form, "samples_every"), "at_start": bool(form.get("samples_at_start")),
        "seconds": _float(form, "samples_seconds"), "steps": _int(form, "samples_steps"),
        "guidance": _float(form, "samples_guidance"), "seed": _int(form, "samples_seed"),
        "prompts": prompts_of(form),
    }
    return {
        "family": "acestep15", "dataset": str(form.get("dataset") or ""), "output_dir": str(job_dir_of(form)),
        "name": str(form.get("name") or ""), "model": model, "train": train, "samples": samples,
    }


def to_yaml(cfg: dict) -> str:
    return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, default_flow_style=False)


def run_config_fields() -> set[str]:
    return {f.name for f in dataclasses.fields(RunConfig)}


def validate_config(cfg: dict) -> list[str]:
    """Error texts from building RunConfig, LoopConfig and AceStepSettings (the trainer's own checks) plus the
    checks of the blocks this checkout's RunConfig may not know yet."""
    errors: list[str] = []
    known = run_config_fields()
    extra = {k: cfg[k] for k in ("samples", "rights") if k in cfg and k not in known}
    try:
        RunConfig.from_dict({k: v for k, v in cfg.items() if k not in extra})
    except (ValueError, TypeError) as e:
        errors.append(str(e))
    model = cfg.get("model") or {}
    try:
        fields = {f.name for f in dataclasses.fields(AceStepSettings)}
        unknown = sorted(set(model) - fields - set(FILE_KEYS))
        if unknown:
            raise ValueError(f"unknown model keys: {', '.join(unknown)}")
        AceStepSettings(**{k: v for k, v in model.items() if k in fields})
    except (ValueError, TypeError) as e:
        errors.append(str(e))
    try:
        loop = LoopConfig.from_dict({**(cfg.get("train") or {}), "output_dir": str(Path(cfg.get("output_dir") or ".") / "checkpoints")})
        check_loop_for_family(str(cfg.get("family")), loop)
        if loop.steps < 1:
            errors.append("steps must be at least 1")
        if loop.lr <= 0:
            errors.append("lr must be above 0")
        if loop.warmup_steps < 0 or loop.warmup_steps > loop.steps:
            errors.append("warm-up must be between 0 and the number of steps")
        if loop.save_every < 0:
            errors.append("save every must be 0 or more")
    except (ValueError, TypeError) as e:
        errors.append(str(e))
    errors += _samples_errors(cfg.get("samples"))
    return errors


def _samples_errors(samples: Any) -> list[str]:
    if samples is None:
        return []
    errors = []
    if not isinstance(samples, dict):
        return ["samples must be a block of settings"]
    if samples.get("every", 0) < 0:
        errors.append("samples every must be 0 or more")
    if not samples.get("seconds", 1) > 0:
        errors.append("sample seconds must be above 0")
    if samples.get("steps", 1) < 1:
        errors.append("sample steps must be at least 1")
    if not samples.get("guidance", 1) >= 0:
        errors.append("sample guidance must be 0 or more")
    seen: set[str] = set()
    for i, p in enumerate(samples.get("prompts") or [], 1):
        name = str((p or {}).get("name") or "")
        if not PROMPT_NAME_RE.match(name):
            errors.append(f"sample prompt {i}: the name is used as the file name, so it uses letters, digits, dot, dash "
                          "and underscore only")
        elif name.lower() in seen:
            errors.append(f"sample prompt {i}: the name {name!r} is used twice")
        seen.add(name.lower())
    return errors


def validate(form: dict, hf_cache_dir: str = "", check_folders: bool = True) -> tuple[list[str], dict | None]:
    """`(errors, config)`: the config dict when the form holds numbers everywhere, else None."""
    errors: list[str] = []
    name_error = job_name_error(str(form.get("name") or ""))
    if name_error:
        errors.append(name_error)
    if not str(form.get("output_root") or "").strip():
        errors.append("Choose an output folder.")
    if check_folders:
        dataset = str(form.get("dataset") or "").strip()
        if not dataset:
            errors.append("Choose a dataset folder.")
        elif not Path(dataset).is_dir():
            errors.append(f"The dataset folder {dataset} does not exist.")
    try:
        cfg = to_config(form, hf_cache_dir)
    except ValueError as e:
        return errors + [str(e)], None
    if not check_folders and not cfg["dataset"]:
        cfg["dataset"] = "(dataset)"
    errors += [e for e in validate_config(cfg) if e not in errors and not e.startswith("missing config keys")]
    return errors, cfg


__all__ = ["AUDIO_SOURCES", "SCHEDULERS", "VARIANTS", "TRAIN_VARIANTS", "form_defaults", "recommend", "to_config",
           "to_yaml", "validate", "validate_config", "job_dir_of", "prompts_of"]
