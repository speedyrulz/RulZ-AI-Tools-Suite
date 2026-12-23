"""YuE2 (YuE2-3B, m-a-p): one LoRA over the AR and NAR experts, trained as ai-toolkit trains it ("cot off": no ABC
sheet), exported in ComfyUI's layout. Weights CC BY-NC 4.0 (non-commercial)."""
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from ...lazy import lazy_names
from .settings import YuE2Settings


FILE_KEYS = ("model_dir", "hf_cache_dir")

if TYPE_CHECKING:
    from .family import YuE2Family
    from .stage import YuE2Stage

__getattr__ = lazy_names(__name__, {  # these need torch: loaded when first used
    ".family": ("YuE2Family",),
    ".stage": ("YuE2Files", "YuE2Stage"),
})

__all__ = ["build", "YuE2Family", "YuE2Stage", "YuE2Files", "YuE2Settings", "settings_from_model"]


def settings_from_model(model: dict) -> YuE2Settings:
    known = {f.name for f in dataclasses.fields(YuE2Settings)}
    unknown = sorted(set(model) - known - set(FILE_KEYS))
    if unknown:
        raise ValueError(f"unknown model keys: {', '.join(unknown)}")
    return YuE2Settings(**{k: v for k, v in model.items() if k in known})


def build(cfg: Any) -> tuple[YuE2Family, YuE2Stage]:
    from .family import YuE2Family

    model = dict(getattr(cfg, "model", None) or {})
    settings = settings_from_model(model)
    family = YuE2Family(settings=settings)
    family.configure(model)
    return family, family.stages["acoustic"]
