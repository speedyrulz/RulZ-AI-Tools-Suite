"""Model-independent training core: windows, cache manifests, losses, timesteps and the loop."""
from ..lazy import lazy_names
from .config import LoopConfig
from .window import Window, pick_window

__getattr__ = lazy_names(__name__, {  # these need torch: loaded when first used
    ".losses": ("masked_ce", "masked_mse"),
    ".stage": ("CacheField", "Family", "Stage"),
    ".timesteps": ("apply_shift", "sample_timesteps"),
})

__all__ = [
    "CacheField", "Family", "LoopConfig", "Stage", "Window", "apply_shift", "masked_ce",
    "masked_mse", "pick_window", "sample_timesteps",
]
