"""ACE-Step 1.5: acoustic stage (LoRA on the DiT decoder), codec, exports."""
from __future__ import annotations

from ...lazy import lazy_names
from .settings import AceStepFiles, AceStepSettings

__getattr__ = lazy_names(__name__, {  # these need torch: loaded when first used
    ".family": ("AceStep15Family", "AceStepCodec"),
    ".stage": ("AceStepAcousticStage",),
})

__all__ = ["AceStep15Family", "AceStepCodec", "AceStepAcousticStage", "AceStepFiles", "AceStepSettings"]


def build_offline(cfg):
    """A stage that can only export a fine-tune's factors: settings from the model section, no file resolved and no
    download."""
    import dataclasses

    from .family import AceStep15Family, AceStepCodec
    from .stage import AceStepAcousticStage

    known = {f.name for f in dataclasses.fields(AceStepSettings)}
    settings = AceStepSettings(**{k: (tuple(v) if k == "targets" else v) for k, v in cfg.model.items() if k in known})
    codec = AceStepCodec(None, settings.vae_dtype, settings.device)
    return AceStep15Family(settings=settings), AceStepAcousticStage(settings, None, codec=codec)


def build(cfg):
    """Build the family and its acoustic stage for a run."""
    import dataclasses

    from ...runsettings import FILE_KEYS
    from .family import AceStep15Family

    known = {f.name for f in dataclasses.fields(AceStepSettings)}
    unknown = sorted(set(cfg.model) - known - set(FILE_KEYS))
    if unknown:
        raise ValueError(f"unknown model keys: {', '.join(unknown)}")
    settings = AceStepSettings(**{k: (tuple(v) if k == "targets" else v)
                                  for k, v in cfg.model.items() if k in known})
    family = AceStep15Family(settings=settings)
    family.configure(cfg.model)
    return family, family.stages["acoustic"]
