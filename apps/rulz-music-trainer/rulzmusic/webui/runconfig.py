"""The Train page's form: defaults, the wizard's recommendations, the run config it makes and its validation.

The form is a flat dict (`form_defaults()` lists every key). `to_config` turns it into the nested dict the trainer
reads (`RunConfig`); `validate` builds `RunConfig`, `LoopConfig` and `AceStepSettings` from it and returns their error
texts. The contract's `samples` block may not be known to this checkout's `RunConfig` yet (the trainer side lands it
separately), so it is checked here and left out of the `RunConfig` that is built for validation when RunConfig lacks it.
`rights` is not written: the trainer reads it from `<dataset>/.rulz_dataset.json`.
"""
from __future__ import annotations

import dataclasses
import math
import os
import re
import stat
from pathlib import Path
from typing import Any

import yaml

from ..core.config import (FINETUNE_DEFAULT_LR, FINETUNE_OPTIMIZERS, MODES, SCHEDULERS, FinetuneConfig,
                           LoopConfig)
from ..families.acestep15.settings import ADAPTERS, BASE_PRECISIONS, TRAIN_VARIANTS, VARIANTS, AceStepSettings
from ..probes import ProbeSettings
from ..runsettings import (FILE_KEYS, RunConfig, SampleSettings, check_finetune_config, check_loop_for_family,
                           loop_settings)
from .jobs import job_name_error

FAMILIES = ("acestep15", "stableaudio3", "yue2", "heartmula")
FAMILY_LABELS = {"acestep15": "ACE-Step 1.5", "stableaudio3": "Stable Audio 3", "yue2": "YuE2",
                 "heartmula": "HeartMuLa"}
YUE2_DEFAULTS = {"rank": 16, "alpha": 16.0, "max_seconds": 60.0, "caption_dropout": 0.0, "lr": 1e-4}
HEARTMULA_DEFAULTS = {"rank": 16, "alpha": 16.0, "max_seconds": 120.0, "caption_dropout": 0.1, "lr": 1e-4}
TRAIN_VARIANT_LABELS = {v: (f"XL {v[3:]}" if v.startswith("xl-") else v) for v in TRAIN_VARIANTS}
ADAPTER_LABELS = {"lora": "LoRA", "lokr": "LoKr"}
SA3_VARIANTS = ("small-music-base", "small-sfx-base", "medium-base")
SA3_VARIANT_LABELS = {
    "small-music-base": "Small (music)",
    "small-sfx-base": "Small (sound effects)",
    "medium-base": "Medium",
}
SA3_ADAPTERS = ("lora", "dora-rows")
YUE2_LICENSE_NEEDED = ("Accept YuE2's non-commercial licence first: press Read and accept in the Model card of the "
                       "Train page.")
SA3_LICENSE_NEEDED = "Accept the Stable Audio 3 licence first: press Read and accept in the Model card."
SA3_ADAPTER_LABELS = {"lora": "LoRA", "dora-rows": "DoRA (rows)"}
SA3_MAX_SECONDS: dict[str, float] = {
    "small-music-base": 120.7,
    "small-sfx-base": 120.7,
    "medium-base": 380.4,
}
SA3_MODEL_KEYS = (
    "variant", "adapter", "rank", "alpha", "dropout", "include_conditioner", "targets",
    "model_dtype", "device", "max_seconds", "audio_source", "loudness_lufs", "license_accepted",
)
AUDIO_SOURCES = {"mix": "Full songs", "instrumental": "Instrumental stems"}
PROBE_SCORES = ("clap", "memorization", "lyrics", "aesthetics")
SCORE_LABELS = {
    "clap": "CLAP style",
    "memorization": "Memorization",
    "lyrics": "Lyric accuracy (WER)",
    "aesthetics": "Audiobox aesthetics",
}
PROBE_DEVICES = ("auto", "cpu")
SEED_POOL = (42, 7, 1234, 99, 2024, 314, 777, 101, 512, 888, 1337, 9001, 17, 63, 256, 4096)
DEFAULT_NEUTRAL_CAPTION = "acoustic folk song with a solo singer and guitar"
PROMPT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
# A "24 GB" card reports 23.99 GiB (an RTX 4090: 24564 MiB), so the threshold sits a little below 24.
SMALL_GPU_GB = 23.5
DELTA_NAME = "finetune-delta.safetensors"  # rulzmusic.core.loop.DELTA_FILE
FINETUNE_OPTIMIZER_LABELS = {"adafactor": "Adafactor (lowest memory)", "adamw": "AdamW (more memory)"}
FINETUNE_EXPLAIN = ("Full fine-tune trains the model's own weights instead of a small LoRA. It needs far more GPU memory: "
                    "the trainer works on a window of layers at a time and takes the window size from the memory that is "
                    "free. It saves a delta file (the change from the base model, several GB) and extracts LoRA files "
                    "from it. A LoRA extracted from a fine-tune is an approximation of it; it is not known to beat a "
                    "LoRA trained directly.")


def _load_sa3_stage() -> Any | None:
    try:
        import importlib

        return importlib.import_module("rulzmusic.families.stableaudio3.settings")
    except Exception:  # noqa: BLE001
        return None


def sa3_variants() -> tuple[str, ...]:
    stage = _load_sa3_stage()
    if stage is not None:
        raw = getattr(stage, "TRAIN_VARIANTS", None) or getattr(stage, "VARIANTS", None)
        if isinstance(raw, (tuple, list)) and raw:
            return tuple(str(v) for v in raw)
    return SA3_VARIANTS


def sa3_adapters() -> tuple[str, ...]:
    stage = _load_sa3_stage()
    if stage is not None:
        raw = getattr(stage, "ADAPTERS", None)
        if isinstance(raw, (tuple, list)) and raw:
            return tuple(str(a) for a in raw)
    return SA3_ADAPTERS


def sa3_max_seconds(variant: str = "small-music-base") -> float:
    stage = _load_sa3_stage()
    if stage is not None:
        for attr in ("VARIANT_MAX_SECONDS", "MAX_SECONDS_BY_VARIANT", "MAX_SECONDS"):
            mapping = getattr(stage, attr, None)
            if isinstance(mapping, dict) and variant in mapping:
                return float(mapping[variant])
        fn = getattr(stage, "variant_max_seconds", None)
        if callable(fn):
            try:
                return round(float(fn(variant)), 1)
            except Exception:  # noqa: BLE001
                pass
    return float(SA3_MAX_SECONDS.get(variant, 120.7 if str(variant).startswith("small-") else 380.4))


def _sa3_setting_accepted() -> bool:
    try:
        from . import state as state_mod

        if state_mod._state is not None:  # noqa: SLF001
            return bool(state_mod._state.settings.sa3_license_accepted)  # noqa: SLF001
    except Exception:  # noqa: BLE001
        pass
    try:
        from . import settings as settings_mod

        return bool(settings_mod.load().sa3_license_accepted)
    except Exception:  # noqa: BLE001
        return False


def form_defaults(output_root: str = "", dataset: str = "") -> dict[str, Any]:
    """Every field of the Train page with the values of the wizard's recommendation for a small dataset."""
    form: dict[str, Any] = {
        "family": "acestep15",
        "name": "my-style", "dataset": dataset, "output_root": output_root,
        "variant": "base", "adapter": "lora", "dora": False, "lokr_factor": 8, "base_precision": "bf16",
        "rank": 8, "alpha": 16.0, "max_seconds": 30.0, "gradient_checkpointing": True,
        "audio_source": "mix", "loudness_lufs": None, "section_crops": False,
        "steps": 300, "lr": 1e-4, "lr_scheduler": "cosine", "warmup_steps": 15, "grad_accum": 4,
        "caption_dropout": 0.1, "seed": 0, "save_every": 75, "timestep_mode": "reference", "ema_decay": 0.0,
        "samples_every": 75, "samples_at_start": True, "samples_seconds": 30.0, "samples_steps": 50,
        "samples_guidance": 7.0, "samples_seed": 42,
        "prompts": [],
        "probes_enabled": True, "probes_seeds": 4, "probes_neutral": DEFAULT_NEUTRAL_CAPTION,
        "probes_scores": list(PROBE_SCORES), "probes_device": "auto", "probes_held_out": None,
        "race_setting": "rank", "race_values": "",
        "ft_enabled": False, "ft_window_gb": 0.0, "ft_reserve_gb": 0.0, "ft_window_steps": 100,
        "ft_extract_ranks": "64", "ft_anchor": 0.01, "ft_save_delta": True, "ft_resume": "", "ft_optimizer": "adafactor",
    }
    return form


def apply_finetune_switch(form: dict, enabled: bool) -> None:
    """What turning "Full fine-tune" on or off does to the rest of the form: on sets the learning rate to the fine-tune's
    1e-5 and the adapter to LoRA (the adapter options are ignored); off puts the LoRA learning rate back. Both stay
    editable afterwards."""
    form["ft_enabled"] = bool(enabled)
    if enabled:
        form["lr"] = FINETUNE_DEFAULT_LR
        form["adapter"] = "lora"
        form["dora"] = False
        form["ema_decay"] = 0.0  # a fine-tune has no weight average
        form.setdefault("ft_optimizer", "adafactor")
    elif form.get("lr") == FINETUNE_DEFAULT_LR:
        form["lr"] = 1e-4


def ranks_of(form: dict) -> list[int]:
    """`ft_extract_ranks` (text like "32, 64", a number or a list) as a list of whole numbers."""
    raw = form["ft_extract_ranks"] if "ft_extract_ranks" in form else "64"
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        raw = [raw]
    if isinstance(raw, str):
        raw = [p for p in re.split(r"[,\s]+", raw.strip()) if p]
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("extract ranks must be one or more whole numbers, like 64 or 32, 64")
    ranks = []
    for item in raw:
        try:
            number = float(item)
        except (TypeError, ValueError):
            raise ValueError("extract ranks must be whole numbers, like 64 or 32, 64") from None
        if isinstance(item, bool) or not math.isfinite(number) or number != int(number):
            raise ValueError("extract ranks must be whole numbers, like 64 or 32, 64")
        ranks.append(int(number))
    return ranks


def finetune_of(form: dict) -> dict[str, Any] | None:
    """The config's `finetune` section from the form, or None while the switch is off."""
    if not bool(form.get("ft_enabled")):
        return None
    return {"enabled": True, "window_gb": _float(form, "ft_window_gb"), "reserve_gb": _float(form, "ft_reserve_gb"),
            "window_steps": _int(form, "ft_window_steps"), "extract_ranks": ranks_of(form),
            "anchor": _float(form, "ft_anchor"), "save_delta": bool(form.get("ft_save_delta", True)),
            "resume": str(form.get("ft_resume") or "").strip(),
            "optimizer": str(form.get("ft_optimizer") or "adafactor")}


def list_deltas(output_root: str | Path) -> dict[str, str]:
    """{path: label} of the fine-tune delta files in the run folders of `output_root`, newest first."""
    root = Path(os.path.expanduser(str(output_root or "")))
    found: list[tuple[float, Path, int]] = []
    try:
        entries = list(root.iterdir()) if root.is_dir() else []
    except OSError:
        entries = []
    for run in entries:  # one stat per file, each guarded: a run folder deleted meanwhile is skipped
        p = run / DELTA_NAME
        try:
            info = p.stat()
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode):
            found.append((info.st_mtime, p, info.st_size))
    found.sort(key=lambda item: (item[0], str(item[1])), reverse=True)
    return {str(p): f"{p.parent.name} ({size / 2 ** 30:.2f} GB)" for _, p, size in found}


def recommend(gpu_gb: float | None, songs: int, variant: str = "base", family: str = "acestep15") -> dict[str, Any]:
    """The wizard's starting settings for a dataset of `songs` songs on a GPU with `gpu_gb` GB (None: no CUDA GPU).

    Rank 8, alpha 16 (or rank 16, alpha 16 for Stable Audio 3), lr 1e-4, cosine, warm-up 5 % of the steps, grad_accum 4,
    caption dropout 0.1, save and sample every steps / 4. Crop length: 30 s below 24 GB, whole songs (240 s for
    ACE-Step 1.5, or the variant's cap for Stable Audio 3) from 24 GB up. For an XL variant below 24 GB, base_precision
    is int8. Steps: 100 per song, at least 300 and at most 3000."""
    small_gpu = gpu_gb is None or gpu_gb < SMALL_GPU_GB
    steps = max(300, min(3000, 100 * max(int(songs), 0)))
    quarter = max(1, steps // 4)
    sa3_vars = sa3_variants()
    if family == "stableaudio3" or (family == "acestep15" and variant in sa3_vars):
        chosen_sa3 = variant if variant in sa3_vars else sa3_vars[0]
        return {
            "family": "stableaudio3",
            "variant": chosen_sa3,
            "adapter": "lora",
            "rank": 16, "alpha": 16.0, "lr": 1e-4, "lr_scheduler": "cosine",
            "max_seconds": 30.0 if small_gpu else sa3_max_seconds(chosen_sa3),
            "steps": steps, "warmup_steps": round(steps * 0.05), "grad_accum": 4, "caption_dropout": 0.1,
            "save_every": quarter, "samples_every": quarter, "probes_enabled": True,
        }
    chosen = variant if variant in TRAIN_VARIANTS else "base"
    return {
        "family": "acestep15",
        "variant": chosen,
        "adapter": "lora", "dora": False, "lokr_factor": 8,
        "base_precision": "int8" if chosen.startswith("xl-") and small_gpu else "bf16",
        "rank": 8, "alpha": 16.0, "lr": 1e-4, "lr_scheduler": "cosine",
        "max_seconds": 30.0 if small_gpu else 240.0,
        "steps": steps, "warmup_steps": round(steps * 0.05), "grad_accum": 4, "caption_dropout": 0.1,
        "save_every": quarter, "samples_every": quarter, "probes_enabled": True,
    }


# ----------------------------------------------------------------------------------------------------------------
# Form -> config
# ----------------------------------------------------------------------------------------------------------------

# config key -> the field as the Train page calls it (without the unit or the "0 = Auto" in brackets)
FIELD_LABELS = {
    "lr": "Learning rate", "grad_accum": "Gradient accumulation", "lr_scheduler": "Scheduler",
    "caption_dropout": "Caption dropout", "max_seconds": "Crop length", "warmup_steps": "Warm-up steps",
    "save_every": "Save every", "ema_decay": "Weight average (EMA decay)", "lokr_factor": "LoKr factor",
    "base_precision": "Base weights", "audio_source": "Train on", "loudness_lufs": "Loudness target",
    "section_crops": "Section crops", "gradient_checkpointing": "Gradient checkpointing",
    "finetune.window_gb": "Window size", "finetune.reserve_gb": "Reserve", "finetune.anchor": "Anchor",
    "finetune.window_steps": "Steps per window", "finetune.extract_ranks": "Extract LoRA ranks",
    "finetune.optimizer": "Optimizer", "finetune.resume": "Continue from a delta",
    "finetune.save_delta": "Keep the delta file",
}
# keys with no field of their own: in words
_KEY_WORDS = {"batch_size": "batch size", "timestep_mode": "timestep mode", "timestep_shift": "timestep shift",
              "cache_max_seconds": "cache length"}
_KEY_NAMES = {**FIELD_LABELS, **_KEY_WORDS}
del _KEY_NAMES["lr"]  # two letters: only where a message starts with it
# whole keys only, so that a folder or a file name that holds one stays as it is
_KEY_RE = re.compile(r"(?<![\w.\\/-])(" + "|".join(map(re.escape, _KEY_NAMES)) + r")(?![\w\\/-]|\.\w)")
_PATH_START = re.compile(r"(?<!\w)[A-Za-z]:[\\/]|\\\\|(?<![\w.])/(?=\w)")


def plain_keys(text: Any) -> str:
    """A trainer message as a page shows it: config keys and family ids replaced by the names on the screen. The
    raised text stays as it is for the command line and the logs."""
    text = str(text or "")
    if text.startswith("unknown "):  # lists the keys of a file somebody wrote: they are what to look for there
        return text
    # what follows the start of a path may still be the path (a folder name with spaces): it stays as it is
    path = _PATH_START.search(text)
    end = path.start() if path else len(text)
    text = _KEY_RE.sub(lambda m: _KEY_NAMES[m.group(1)], text[:end]) + text[end:]
    text = re.sub(r"^lr (?=must )", f"{FIELD_LABELS['lr']} ", text)
    return re.sub(r"^(acestep15|stableaudio3|yue2|heartmula)(?= (?:trains|has) )",
                  lambda m: FAMILY_LABELS[m.group(1)], text)


def _field(key: str) -> str:
    """A form key as the Train page calls the field."""
    return FIELD_LABELS.get(key, key.replace("_", " "))


def _int(form: dict, key: str) -> int:
    value = form.get(key)
    if isinstance(value, bool):
        raise ValueError(f"{_field(key)} must be a whole number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{_field(key)} must be a whole number") from None
    if not math.isfinite(number) or number != int(number):
        raise ValueError(f"{_field(key)} must be a whole number")
    return int(number)


def _float(form: dict, key: str) -> float:
    value = form.get(key)
    if isinstance(value, bool):
        raise ValueError(f"{_field(key)} must be a number")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{_field(key)} must be a number") from None


def _optional_float(form: dict, key: str) -> float | None:
    value = form.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        raise ValueError(f"{_field(key)} must be a number")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{_field(key)} must be a number") from None


def output_root_of(form: dict) -> Path:
    """The form's output folder, with a leading ~ as the home folder (like the Settings page's)."""
    return Path(os.path.expanduser(str(form.get("output_root") or "")))


def job_dir_of(form: dict) -> Path:
    return output_root_of(form) / str(form.get("name") or "")


def prompts_of(form: dict) -> list[dict[str, str]]:
    return [{"name": str(p.get("name") or "").strip(), "caption": str(p.get("caption") or ""),
             "lyrics": str(p.get("lyrics") or "")} for p in (form.get("prompts") or [])]


def _parse_seed_item(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("probes.seeds must be a non-empty list of different whole numbers")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("probes.seeds must be a non-empty list of different whole numbers") from None
    if not math.isfinite(number) or number != int(number):
        raise ValueError("probes.seeds must be a non-empty list of different whole numbers")
    return int(number)


MAX_PROBE_SEEDS = 64  # each one renders every probe again


def seeds_of(form: dict) -> list[int]:
    """Turn `probes_seeds` (a seed count like 4, or a list / comma-separated string of seeds) into a seed list."""
    raw = form["probes_seeds"] if "probes_seeds" in form else 4
    if isinstance(raw, (list, tuple)):
        seeds = [_parse_seed_item(x) for x in raw]
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("probes.seeds must be a non-empty list of different whole numbers")
        return seeds
    if isinstance(raw, str) and ("," in raw or len(raw.split()) > 1):
        parts = [p.strip() for p in (raw.split(",") if "," in raw else raw.split()) if p.strip()]
        seeds = [_parse_seed_item(p) for p in parts]
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("probes.seeds must be a non-empty list of different whole numbers")
        return seeds
    if isinstance(raw, bool):
        raise ValueError("probes seeds must be a whole number")
    count = _int({"probes_seeds": raw}, "probes_seeds")
    if count < 1:
        raise ValueError("probes seeds must be at least 1")
    if count > MAX_PROBE_SEEDS:
        raise ValueError(f"probes seeds is how many seeds each probe is rendered at, not a seed: at most {MAX_PROBE_SEEDS}")
    seeds = list(SEED_POOL[:count])
    candidate = 1000
    while len(seeds) < count:
        if candidate not in seeds:
            seeds.append(candidate)
        candidate += 1
    return seeds


def scores_of(form: dict) -> list[str]:
    raw = form["probes_scores"] if "probes_scores" in form else list(PROBE_SCORES)
    if raw is None or isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple, set)):
        raise ValueError("probes.scores must be a list of score names")
    return [str(s) for s in raw]


def to_config(form: dict, hf_cache_dir: str = "") -> dict[str, Any]:
    """The nested config dict for the trainer. Raises ValueError when a number field does not hold a number."""
    family = str(form["family"]).strip() if "family" in form and form["family"] is not None else "acestep15"
    if not family:
        family = "acestep15"
    audio_source = str(form["audio_source"]) if "audio_source" in form and form["audio_source"] is not None else "mix"
    adapter = str(form["adapter"]) if "adapter" in form and form["adapter"] is not None else "lora"
    if family == "yue2":
        raw_lic = form.get("license_accepted", None)
        if raw_lic not in (None, True, False):
            raise ValueError(f"license_accepted must be true or false, not {raw_lic!r}")
        model = {
            "rank": _int(form, "rank"), "alpha": _float(form, "alpha"), "max_seconds": _float(form, "max_seconds"),
            "gradient_checkpointing": bool(form.get("gradient_checkpointing")), "audio_source": audio_source,
            "license_accepted": bool(raw_lic),
        }
    elif family == "heartmula":
        model = {
            "rank": _int(form, "rank"), "alpha": _float(form, "alpha"), "max_seconds": _float(form, "max_seconds"),
            "gradient_checkpointing": bool(form.get("gradient_checkpointing")), "audio_source": audio_source,
        }
    elif family == "stableaudio3":
        variant = (str(form["variant"])
                   if "variant" in form and form["variant"] is not None else "small-music-base")
        raw_lic = form.get("license_accepted", None)
        if raw_lic not in (None, True, False):
            raise ValueError(f"license_accepted must be true or false, not {raw_lic!r}")
        setting_accepted = _sa3_setting_accepted()
        license_accepted = bool(setting_accepted) if raw_lic is None else bool(setting_accepted and raw_lic)
        model: dict[str, Any] = {
            "variant": variant or "small-music-base",
            "adapter": adapter,
            "rank": _int(form, "rank"),
            "alpha": _float(form, "alpha"),
            "max_seconds": _float(form, "max_seconds"),
            "audio_source": audio_source,
            "loudness_lufs": _optional_float(form, "loudness_lufs"),
            "license_accepted": license_accepted,
        }
    else:
        variant = str(form["variant"]) if "variant" in form and form["variant"] is not None else "base"
        base_precision = (str(form["base_precision"])
                          if "base_precision" in form and form["base_precision"] is not None else "bf16")
        raw_dora = form.get("dora", False)
        if raw_dora not in (None, True, False):
            raise ValueError(f"dora must be true or false, not {raw_dora!r}")
        lokr_form = form if "lokr_factor" in form else {**form, "lokr_factor": 8}
        model = {
            "variant": variant or "base", "adapter": adapter, "dora": bool(raw_dora),
            "lokr_factor": _int(lokr_form, "lokr_factor"), "base_precision": base_precision,
            "rank": _int(form, "rank"), "alpha": _float(form, "alpha"),
            "max_seconds": _float(form, "max_seconds"),
            "gradient_checkpointing": bool(form.get("gradient_checkpointing")),
            "audio_source": audio_source, "loudness_lufs": _optional_float(form, "loudness_lufs"),
        }
        if form.get("section_crops"):  # left out when off, so a config stays readable by an older instance
            model["section_crops"] = True
    if hf_cache_dir.strip():
        model["hf_cache_dir"] = hf_cache_dir.strip()
    train = {
        "steps": _int(form, "steps"), "lr": _float(form, "lr"), "lr_scheduler": str(form.get("lr_scheduler") or ""),
        "warmup_steps": _int(form, "warmup_steps"), "batch_size": 1, "grad_accum": _int(form, "grad_accum"),
        "timestep_mode": str(form.get("timestep_mode") or "reference"),
        "caption_dropout": _float(form, "caption_dropout"), "save_every": _int(form, "save_every"),
        "seed": _int(form, "seed"),
    }
    if family == "yue2" and train["timestep_mode"] == "reference":
        train["timestep_mode"] = "logit_normal"  # YuE2 has no reference sampler: ai-toolkit's sigmoid default
    ema = _optional_float(form, "ema_decay")
    if ema:  # left out when off, so a config stays readable by an instance with an older version
        train["ema_decay"] = ema
    samples = {
        "every": _int(form, "samples_every"), "at_start": bool(form.get("samples_at_start")),
        "seconds": _float(form, "samples_seconds"), "steps": _int(form, "samples_steps"),
        "guidance": _float(form, "samples_guidance"), "seed": _int(form, "samples_seed"),
        "prompts": prompts_of(form),
    }
    out: dict[str, Any] = {
        "family": family, "dataset": str(form.get("dataset") or ""), "output_dir": str(job_dir_of(form)),
        "name": str(form.get("name") or ""), "model": model, "train": train, "samples": samples,
    }
    finetune = finetune_of(form)
    if finetune is not None:
        out["finetune"] = finetune
    if bool(form.get("probes_enabled", True)):
        neutral = str(form["probes_neutral"]).strip() if "probes_neutral" in form and form["probes_neutral"] is not None \
            else ("" if "probes_neutral" in form else DEFAULT_NEUTRAL_CAPTION)
        device = str(form["probes_device"]) if "probes_device" in form and form["probes_device"] is not None \
            else ("" if "probes_device" in form else "auto")
        out["probes"] = {
            "seeds": seeds_of(form),
            "held_out": form.get("probes_held_out"),
            "neutral": neutral,
            "scores": scores_of(form),
            "device": device,
        }
    return out


# ----------------------------------------------------------------------------------------------------------------
# Config -> form
# ----------------------------------------------------------------------------------------------------------------

def clean_form(values: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The values of a saved or rebuilt form that this version's fields can hold (a choice a field does not offer
    would stop the page from building), and the keys of the others. Keys the form does not have are ignored."""
    defaults = form_defaults()
    family = values.get("family") if values.get("family") in FAMILIES else defaults["family"]
    if family in ("yue2", "heartmula"):
        variants, adapters = ("3b",), ("lora",)
    elif family == "stableaudio3":
        variants, adapters = sa3_variants(), sa3_adapters()
    else:
        variants, adapters = TRAIN_VARIANTS, ADAPTERS
    choices = {"family": FAMILIES, "variant": variants, "adapter": adapters, "base_precision": BASE_PRECISIONS,
               "audio_source": tuple(AUDIO_SOURCES), "lr_scheduler": SCHEDULERS, "timestep_mode": MODES,
               "probes_device": PROBE_DEVICES, "ft_optimizer": FINETUNE_OPTIMIZERS}
    good: dict[str, Any] = {}
    dropped = []
    for key, default in defaults.items():
        if key not in values:
            continue
        value = values[key]
        if key in choices:
            ok = value in choices[key]
        elif isinstance(default, bool):
            ok = isinstance(value, bool)
        elif isinstance(default, str):
            ok = isinstance(value, str)
        elif key == "prompts":
            ok = isinstance(value, list) and all(isinstance(p, dict) and all(isinstance(v, str) for v in p.values())
                                                 for p in value)
        elif key == "probes_scores":
            ok = isinstance(value, list) and all(s in PROBE_SCORES for s in value)
        else:  # a number field: an int box holds floats, and an empty box (or "no target") holds None
            ok = value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))
        if ok:
            good[key] = value
        else:
            dropped.append(key)
    good.setdefault("variant", variants[0])  # the other families' default is not one of this family's choices
    good.setdefault("adapter", adapters[0])
    return good, dropped


def _plain(value: Any) -> Any:
    return [_plain(v) for v in value] if isinstance(value, (list, tuple)) else value


def _effective(cfg: dict[str, Any]) -> dict[str, Any]:
    """Every setting a run of this config uses, section by section, with the trainer's own defaults filled in (they
    are not always the form's). Two configs that give the same answer train the same way."""
    family = cfg["family"]
    if family == "stableaudio3":
        cls = _load_sa3_stage().SA3Settings
    elif family == "yue2":
        from ..families.yue2.settings import YuE2Settings as cls
    elif family == "heartmula":
        from ..families.heartmula.settings import HeartMuLaSettings as cls
    else:
        cls = AceStepSettings
    model = {f.name: f.default for f in dataclasses.fields(cls) if f.default is not dataclasses.MISSING}
    model.update(cfg.get("model") or {})
    if family == "stableaudio3":  # None is the variant's longest crop, and a longer one is cut to it
        limit = sa3_max_seconds(str(model.get("variant")))
        model["max_seconds"] = limit if model.get("max_seconds") is None else min(model["max_seconds"], limit)
    finetune = cfg.get("finetune")
    ft = FinetuneConfig.from_dict(finetune) if finetune is not None else None
    ft = ft if ft is not None and ft.enabled else None
    run = RunConfig(family=family, dataset="x", output_dir="x", train=cfg.get("train") or {})
    train = LoopConfig.from_dict(loop_settings(run, ft)).to_dict()
    train.pop("output_dir")
    samples = cfg.get("samples")
    if samples is not None:
        samples = dataclasses.asdict(SampleSettings.from_dict(samples))
        samples["prompts"] = prompts_of(samples)
    probes = cfg.get("probes")
    if probes is not None:
        probes = dataclasses.asdict(ProbeSettings.from_dict(probes))
    return {"model": {k: _plain(v) for k, v in model.items()}, "train": train, "samples": samples, "probes": probes,
            "finetune": None if ft is None else ft.to_dict(),
            "run": {"cache_dir": cfg.get("cache_dir"), "remote_render": cfg.get("remote_render") or "auto"}}


# what a loaded run never carries over (each says so itself), or what is not the run's to say
_NOT_COMPARED = ("model.license_accepted", "finetune.resume", "probes.held_out")


def form_from_config(cfg: dict[str, Any], hf_cache_dir: str = "") -> tuple[dict[str, Any], list[str]]:
    """The reverse of `to_config`: a whole form with this run config's settings, and a sentence for every setting of
    it that the form does not carry. The name, dataset and output folder are not set here. Nothing that continues an
    earlier run (`resume_from`, a fine-tune's delta, fixed held-out, excluded or trimmed songs), no rights statement and
    no licence acceptance is carried. ValueError when the config is not one this version can read."""
    family = str(cfg.get("family") or "")
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; expected one of {', '.join(FAMILIES)}")
    had = _effective(cfg)
    model, train, samples, probes, ft = (had[k] for k in ("model", "train", "samples", "probes", "finetune"))
    values: dict[str, Any] = {k: v for k, v in model.items() if k in form_defaults()}
    values["family"] = family
    values.update({k: train[k] for k in ("steps", "lr", "lr_scheduler", "warmup_steps", "grad_accum", "timestep_mode",
                                         "caption_dropout", "save_every", "seed", "ema_decay")})
    if family == "yue2" and values["timestep_mode"] == "logit_normal":
        values["timestep_mode"] = "reference"  # to_config turns it back: the form keeps the other families'
    if samples is not None:
        values.update({f"samples_{k}": v for k, v in samples.items() if k != "prompts"})
        values["prompts"] = samples["prompts"]
    values["probes_enabled"] = probes is not None
    if probes is not None:
        values.update(probes_seeds=min(len(probes["seeds"]), MAX_PROBE_SEEDS), probes_neutral=probes["neutral"],
                      probes_scores=list(probes["scores"]), probes_device=probes["device"])
    values["ft_enabled"] = ft is not None
    if ft is not None:
        values.update({f"ft_{k}": ft[k] for k in ("window_gb", "reserve_gb", "window_steps", "anchor", "save_delta",
                                                  "optimizer")})
        values["ft_extract_ranks"] = ", ".join(str(r) for r in ft["extract_ranks"])
    form = form_defaults()
    form.update(clean_form(values)[0])  # what it drops shows as a difference below

    got = _effective(to_config({**form, "name": "x", "dataset": "x", "output_root": "x"}, hf_cache_dir))

    def shown(value: Any) -> str:
        return "not set" if value is None or value == "" else str(value)

    notes = []
    if cfg.get("resume_from"):
        notes.append("The checkpoint it continued from is not loaded, so this starts a new training. To go on from a "
                     "run, press Continue on the Monitor.")
    if ft is not None and ft["resume"]:
        notes.append("The fine-tune delta it continued from is not loaded. Choose it under Continue from a delta if "
                     "you want it.")
    if probes is not None and probes["held_out"] is not None:
        notes.append("Its fixed list of held-out songs is not loaded: the dataset's own held-out choice applies.")
    if cfg.get("exclude") or cfg.get("trim"):
        notes.append("Its fixed list of excluded and trimmed songs is not loaded: what the Dataset page says now applies.")
    if cfg.get("rights") is not None:
        notes.append("Its rights statement is not loaded: the trainer reads the rights from the dataset folder.")
    for section, was in had.items():
        now = got[section]
        if not isinstance(was, dict) or not isinstance(now, dict):
            if was != now:
                notes.append(f"The run had no {section} section. This form adds one.")
            continue
        for key in sorted(set(was) | set(now)):
            name = key if section == "run" else f"{section}.{key}"
            if name in _NOT_COMPARED or (name == "model.hf_cache_dir" and was.get(key) is None):
                continue  # the cache folder comes from the Settings page
            if was.get(key) != now.get(key):
                notes.append(f"{name} was {shown(was.get(key))} in the run. From this form it is "
                             f"{shown(now.get(key))}.")
    return form, notes


def to_yaml(cfg: dict) -> str:
    return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, default_flow_style=False)


def run_config_fields() -> set[str]:
    return {f.name for f in dataclasses.fields(RunConfig)}


def _validate_sa3_model(model: dict[str, Any]) -> None:
    stage = _load_sa3_stage()
    sa3_cls = getattr(stage, "SA3Settings", None) if stage is not None else None
    if sa3_cls is not None and dataclasses.is_dataclass(sa3_cls):
        fields = {f.name for f in dataclasses.fields(sa3_cls)}
    else:
        fields = set(SA3_MODEL_KEYS)
    unknown = sorted(set(model) - fields - set(FILE_KEYS) - {"model_dir"})
    if unknown:
        raise ValueError(f"unknown model keys: {', '.join(unknown)}")
    if "license_accepted" in model and not isinstance(model["license_accepted"], bool):
        raise ValueError(f"license_accepted must be true or false, not {model['license_accepted']!r}")
    variants = sa3_variants()
    variant = model.get("variant", variants[0])
    if variant not in variants:
        raise ValueError(f"variant must be one of {', '.join(variants)}, not {variant!r}")
    adapters = sa3_adapters()
    adapter = model.get("adapter", "lora")
    if adapter not in adapters:
        raise ValueError(f"adapter must be one of {', '.join(adapters)}, not {adapter!r}")
    rank = model.get("rank", 16)
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError(f"rank must be >= 1, not {rank!r}")
    alpha = model.get("alpha", 16.0)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or float(alpha) <= 0:
        raise ValueError(f"alpha must be > 0, not {alpha!r}")
    max_sec = model.get("max_seconds", 30.0)
    limit = sa3_max_seconds(str(variant))
    if max_sec is None:  # the stage's default: the variant's maximum
        pass
    elif isinstance(max_sec, bool) or not isinstance(max_sec, (int, float)) or float(max_sec) <= 0 or float(max_sec) > limit:
        raise ValueError(f"max_seconds for {variant} must be between 0 and {limit:g} s, not {max_sec!r}")
    audio_source = model.get("audio_source", "mix")
    if audio_source not in AUDIO_SOURCES:
        raise ValueError(f"audio_source must be mix or instrumental, not {audio_source!r}")
    lufs = model.get("loudness_lufs")
    if lufs is not None:
        if isinstance(lufs, bool) or not isinstance(lufs, (int, float)):
            raise ValueError(f"loudness_lufs must be a number in LUFS, not {lufs!r}")
        try:
            from ..prep.loudness import LUFS_RANGE
        except ImportError:
            LUFS_RANGE = (-40.0, -5.0)
        lo, hi = float(LUFS_RANGE[0]), float(LUFS_RANGE[1])
        if not (lo <= float(lufs) <= hi):
            raise ValueError(f"loudness_lufs must be between {lo:g} and {hi:g} LUFS, not {lufs!r}")
    if sa3_cls is not None:
        sa3_cls(**{k: (tuple(v) if k == "targets" and isinstance(v, list) else v)
                   for k, v in model.items() if k in fields})


def validate_config(cfg: dict) -> list[str]:
    """Error texts from building RunConfig, LoopConfig and the family's stage settings (the trainer's own checks) plus
    the checks of the blocks this checkout's RunConfig may not know yet."""
    errors: list[str] = []
    known = run_config_fields()
    extra = {k: cfg[k] for k in ("samples", "rights", "probes") if k in cfg and k not in known}
    try:
        RunConfig.from_dict({k: v for k, v in cfg.items() if k not in extra})
    except ImportError:
        try:
            RunConfig.from_dict({k: v for k, v in cfg.items() if k not in extra and k != "probes"})
        except (ValueError, TypeError) as e:
            errors.append(str(e))
    except (ValueError, TypeError) as e:
        errors.append(str(e))
    family = str(cfg.get("family") or "acestep15")
    model = cfg.get("model") or {}
    try:
        if family not in FAMILIES:
            raise ValueError(f"unknown family {family!r}; expected one of {', '.join(FAMILIES)}")
        if family == "stableaudio3":
            _validate_sa3_model(model)
        elif family == "yue2":
            from ..families.yue2 import settings_from_model as yue2_settings

            yue2_settings(model)
        elif family == "heartmula":
            from ..families.heartmula import settings_from_model as heartmula_settings

            heartmula_settings(model)
        else:
            fields = {f.name for f in dataclasses.fields(AceStepSettings)}
            unknown = sorted(set(model) - fields - set(FILE_KEYS))
            if unknown:
                raise ValueError(f"unknown model keys: {', '.join(unknown)}")
            if "dora" in model and not isinstance(model["dora"], bool):
                raise ValueError(f"dora must be true or false, not {model['dora']!r}")
            settings = AceStepSettings(**{k: v for k, v in model.items() if k in fields})
            if settings.variant not in TRAIN_VARIANTS:
                raise ValueError(
                    f"variant must be one of {', '.join(TRAIN_VARIANTS)}, not {settings.variant!r}"
                )
    except (ValueError, TypeError) as e:
        errors.append(str(e))
    try:
        loop = LoopConfig.from_dict({**(cfg.get("train") or {}), "output_dir": str(Path(cfg.get("output_dir") or ".") / "checkpoints")})
        check_loop_for_family(family, loop)
        if family == "stableaudio3" and loop.batch_size != 1:
            raise ValueError("stableaudio3 trains with batch_size 1; raise Gradient accumulation instead")
        if loop.steps < 1:
            errors.append("steps must be at least 1")
        if loop.lr <= 0:
            errors.append("Learning rate must be above 0")
        if loop.warmup_steps < 0 or loop.warmup_steps > loop.steps:
            errors.append("warm-up must be between 0 and the number of steps")
        if loop.save_every < 0:
            errors.append("save every must be 0 or more")
    except (ValueError, TypeError) as e:
        errors.append(str(e))
    errors += _samples_errors(cfg.get("samples"))
    for err in _probes_errors(cfg.get("probes"), cfg.get("samples")):
        if err not in errors:
            errors.append(err)
    return errors


def _probes_errors(probes: Any, samples: Any) -> list[str]:
    if probes is None:
        return []
    if not isinstance(probes, dict):
        return ["probes must be a mapping"]
    errors: list[str] = []
    if samples is None:
        errors.append("probes need the samples section (they use its cadence, seconds, steps and guidance)")
    unknown_keys = sorted(set(probes) - {"seeds", "held_out", "neutral", "scores", "device"})
    if unknown_keys:
        errors.append(f"unknown probes keys: {', '.join(unknown_keys)}")
    seeds = probes.get("seeds")
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
            or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds)):
        errors.append("probes.seeds must be a non-empty list of different whole numbers")
    held_out = probes.get("held_out")
    if held_out is not None and (not isinstance(held_out, list) or not all(isinstance(p, str) for p in held_out)):
        errors.append("probes.held_out must be null or a list of song paths")
    neutral = probes.get("neutral")
    if not isinstance(neutral, str) or not neutral.strip():
        errors.append("probes.neutral must be a caption")
    scores = probes.get("scores")
    if not isinstance(scores, list) or not all(isinstance(s, str) for s in scores):
        errors.append("probes.scores must be a list of score names")
    else:
        unknown = sorted(set(scores) - set(PROBE_SCORES))
        if unknown:
            errors.append(f"unknown probes.scores: {', '.join(unknown)} (expected {', '.join(PROBE_SCORES)})")
    if probes.get("device", "auto") not in PROBE_DEVICES:
        errors.append("probes.device must be auto or cpu")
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
    for error in validate_config(cfg):
        if not error.startswith("missing config keys") and (shown := plain_keys(error)) not in errors:
            errors.append(shown)
    if cfg["family"] == "yue2" and not cfg["model"]["license_accepted"]:  # a loaded or remembered form
        errors.append(YUE2_LICENSE_NEEDED)
    return errors, cfg


def race_refusal(cfg: dict | None) -> str:
    """The sentence that refuses a race for a config with the full fine-tune on, else ""."""
    if not cfg or not isinstance(cfg.get("finetune"), dict) or not cfg["finetune"].get("enabled"):
        return ""
    try:
        check_finetune_config(RunConfig(family="x", dataset="x", output_dir="x", finetune=cfg["finetune"]), race=True)
    except ValueError as e:
        return str(e)
    return ""


__all__ = ["ADAPTERS", "ADAPTER_LABELS", "AUDIO_SOURCES", "BASE_PRECISIONS",
           "DEFAULT_NEUTRAL_CAPTION", "FAMILIES", "FAMILY_LABELS", "PROBE_DEVICES",
           "PROBE_SCORES", "SA3_ADAPTERS", "SA3_ADAPTER_LABELS", "SA3_MAX_SECONDS",
           "SA3_VARIANTS", "SA3_VARIANT_LABELS", "SCHEDULERS", "SCORE_LABELS", "SMALL_GPU_GB",
           "TRAIN_VARIANTS", "TRAIN_VARIANT_LABELS", "VARIANTS", "DELTA_NAME", "FINETUNE_EXPLAIN",
           "FINETUNE_OPTIMIZERS", "FINETUNE_OPTIMIZER_LABELS", "apply_finetune_switch", "finetune_of", "list_deltas",
           "race_refusal", "ranks_of", "clean_form", "form_from_config", "form_defaults", "job_dir_of", "prompts_of", "recommend", "sa3_adapters", "sa3_max_seconds", "sa3_variants", "scores_of",
           "seeds_of", "to_config", "to_yaml", "validate", "validate_config",
           "FIELD_LABELS", "plain_keys"]
