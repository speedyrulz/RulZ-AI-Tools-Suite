"""Model families: `get_family(name)` returns the family object; each family's code loads on first use."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from ..core.stage import Family

FAMILIES: dict[str, "Callable[..., Family]"] = {}


def _acestep15(*args: Any, **kwargs: Any) -> Family:
    return import_module(".acestep15", __name__).AceStep15Family(*args, **kwargs)


FAMILIES["acestep15"] = _acestep15


def _stableaudio3(*args: Any, **kwargs: Any) -> Family:
    return import_module(".stableaudio3.family", __name__).StableAudio3Family(*args, **kwargs)


FAMILIES["stableaudio3"] = _stableaudio3


def _yue2(*args: Any, **kwargs: Any) -> Family:
    return import_module(".yue2.family", __name__).YuE2Family(*args, **kwargs)


FAMILIES["yue2"] = _yue2


def _heartmula(*args: Any, **kwargs: Any) -> Family:
    return import_module(".heartmula.family", __name__).HeartMuLaFamily(*args, **kwargs)


FAMILIES["heartmula"] = _heartmula


def family_module(name: str):
    """Load a registered family's package on first use."""
    if name not in FAMILIES:
        raise ValueError(f"unknown family {name!r}; known: {', '.join(sorted(FAMILIES))}")
    return import_module(f".{name}", __name__)


def get_family(name: str, *args: Any, **kwargs: Any) -> Family:
    """A new family object by name; extra arguments go to the family's constructor."""
    try:
        factory = FAMILIES[name]
    except KeyError:
        raise ValueError(f"unknown family {name!r}; known: {', '.join(sorted(FAMILIES))}") from None
    return factory(*args, **kwargs)
