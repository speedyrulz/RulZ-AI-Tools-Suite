"""File names of rendered songs: one rule for the stages, which write them, and remote render, which expects them."""
from __future__ import annotations

import re
from typing import Any, Iterable


def unique_names(names: Iterable[Any]) -> list[str]:
    """The file stems for one render set's prompt names: anything outside [A-Za-z0-9._-] becomes "_", leading/trailing
    dots and underscores go, an empty name is "prompt" and a repeat gets _2, _3, ... Names that differ only in case
    count as repeats: they would be one file on Windows."""
    used: set[str] = set()
    out = []
    for raw in names:
        base = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or "")).strip("._") or "prompt"
        name, n = base, 2
        while name.lower() in used:
            name, n = f"{base}_{n}", n + 1
        used.add(name.lower())
        out.append(name)
    return out
