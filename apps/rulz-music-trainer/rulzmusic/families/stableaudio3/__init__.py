"""Stable Audio 3 (Small music, Small sound effects, Medium; base models): LoRA and DoRA-rows on the DiT, SAME codec,
exports in the official and the ComfyUI layout. Powered by Stability AI."""
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from ...lazy import lazy_names
from .settings import SA3Files, SA3Settings


FILE_KEYS = ("model_dir", "hf_cache_dir")

if TYPE_CHECKING:
    from .family import StableAudio3Family
    from .stage import StableAudio3Stage

__getattr__ = lazy_names(__name__, {  # these need torch: loaded when first used
    ".family": ("StableAudio3Codec", "StableAudio3Family"),
    ".stage": ("StableAudio3Stage",),
})

__all__ = ["build", "StableAudio3Family", "StableAudio3Codec", "StableAudio3Stage", "SA3Files", "SA3Settings"]


def settings_from_model(model: dict) -> SA3Settings:
    """SA3Settings from a run config's `model` mapping; an unknown key is an error."""
    known = {f.name for f in dataclasses.fields(SA3Settings)}
    unknown = sorted(set(model) - known - set(FILE_KEYS))
    if unknown:
        raise ValueError(f"unknown model keys: {', '.join(unknown)}")
    values = {k: v for k, v in model.items() if k in known}
    if isinstance(values.get("targets"), list):
        values["targets"] = tuple(values["targets"])
    return SA3Settings(**values)


def build_offline(cfg: Any) -> tuple[StableAudio3Family, StableAudio3Stage]:
    """A stage that can only export a fine-tune's factors: settings from the model section, no file resolved and no
    download (the licence text comes from the delta file, see StableAudio3Stage.use_delta_metadata)."""
    from .family import StableAudio3Family

    settings = settings_from_model(dict(getattr(cfg, "model", None) or {}))
    family = StableAudio3Family(settings=settings)
    family._make_stage()
    return family, family.stages["acoustic"]


def build(cfg: Any) -> tuple[StableAudio3Family, StableAudio3Stage]:
    """The family and its trainable stage for a run (`cfg` is a RunConfig): the settings are checked, then the files
    are resolved (refused without `license_accepted`)."""
    from .family import StableAudio3Family

    model = dict(getattr(cfg, "model", None) or {})
    settings = settings_from_model(model)
    family = StableAudio3Family(settings=settings)
    family.configure(model)
    return family, family.stages["acoustic"]
