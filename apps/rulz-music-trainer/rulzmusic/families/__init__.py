"""Model families: `get_family(name)` returns the family object; each family's code loads on first use."""
from __future__ import annotations

from importlib import import_module
from typing import Any, Callable

from ..core.stage import Family

FAMILIES: dict[str, Callable[..., Family]] = {}


def _acestep15(*args: Any, **kwargs: Any) -> Family:
    return import_module(".acestep15", __name__).AceStep15Family(*args, **kwargs)


FAMILIES["acestep15"] = _acestep15


def get_family(name: str, *args: Any, **kwargs: Any) -> Family:
    """A new family object by name; extra arguments go to the family's constructor."""
    try:
        factory = FAMILIES[name]
    except KeyError:
        raise ValueError(f"unknown family {name!r}; known: {', '.join(sorted(FAMILIES))}") from None
    return factory(*args, **kwargs)
