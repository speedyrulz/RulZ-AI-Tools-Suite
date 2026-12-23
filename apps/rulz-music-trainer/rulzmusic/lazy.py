"""Names a package loads on first use, so that importing the package does not import torch."""
from __future__ import annotations

import sys
from importlib import import_module
from typing import Any, Callable


def lazy_names(package: str, names: dict[str, tuple[str, ...]]) -> Callable[[str], Any]:
    """A module `__getattr__` (PEP 562) for `package`: `names` maps a submodule (".stage")
    to the names taken from it."""
    source = {name: module for module, found in names.items() for name in found}

    def load(name: str) -> Any:
        if name not in source:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        value = getattr(import_module(source[name], package), name)
        setattr(sys.modules[package], name, value)  # found without this function from now on
        return value

    return load
