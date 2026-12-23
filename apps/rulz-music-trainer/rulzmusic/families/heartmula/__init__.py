"""HeartMuLa (HeartMuLa-oss-3B, MuLa Labs): a LoRA on the backbone and the codebook decoder, trained with next-token
cross entropy on HeartCodec tokens (HeartMuLa published no training code). Apache-2.0."""
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from ...lazy import lazy_names
from .settings import HeartMuLaSettings


FILE_KEYS = ("model_dir", "hf_cache_dir")

if TYPE_CHECKING:
    from .family import HeartMuLaFamily
    from .stage import HeartMuLaStage

__getattr__ = lazy_names(__name__, {  # these need torch: loaded when first used
    ".family": ("HeartMuLaFamily",),
    ".stage": ("HeartMuLaFiles", "HeartMuLaStage"),
})

__all__ = ["build", "HeartMuLaFamily", "HeartMuLaStage", "HeartMuLaFiles", "HeartMuLaSettings",
           "settings_from_model"]


def settings_from_model(model: dict) -> HeartMuLaSettings:
    known = {f.name for f in dataclasses.fields(HeartMuLaSettings)}
    unknown = sorted(set(model) - known - set(FILE_KEYS))
    if unknown:
        raise ValueError(f"unknown model keys: {', '.join(unknown)}")
    return HeartMuLaSettings(**{k: v for k, v in model.items() if k in known})


def build(cfg: Any) -> tuple[HeartMuLaFamily, HeartMuLaStage]:
    from .family import HeartMuLaFamily

    model = dict(getattr(cfg, "model", None) or {})
    settings = settings_from_model(model)
    family = HeartMuLaFamily(settings=settings)
    family.configure(model)
    return family, family.stages["acoustic"]
