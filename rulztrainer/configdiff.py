"""Compare two or more run configs (the dicts a config.yaml holds). Standard library only: the vast.ai scripts import
it too, so it must not load PyTorch, NiceGUI or rulztrainer.config."""
from __future__ import annotations

DEFAULT_IGNORE = ("job_name",)


def normalize(value):
    """A value in the form two equal settings share: numbers by value (1e-4 == 0.0001, 2 == 2.0), list and tuple as a
    list, dicts key by key, a bool apart from the numbers 0 and 1. Anything else as it is."""
    if isinstance(value, bool):
        return ("bool", value)  # True is not 1
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, (list, tuple)):
        return [normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items()}
    return value


def same(a, b) -> bool:
    return normalize(a) == normalize(b)


def diff(a: dict, b: dict, ignore=DEFAULT_IGNORE) -> list[tuple[str, object, object]]:
    """The settings that differ, as (key, a's value, b's value) sorted by key; a missing key reads as None."""
    a, b = a or {}, b or {}
    out = []
    for key in sorted((set(a) | set(b)) - set(ignore)):
        if not same(a.get(key), b.get(key)):
            out.append((key, a.get(key), b.get(key)))
    return out


def diff_many(configs: list[dict], ignore=DEFAULT_IGNORE) -> list[tuple[str, list]]:
    """The settings whose values are not the same in all of the configs, as (key, [value per config]) sorted by key."""
    configs = [c or {} for c in configs]
    keys = set()
    for c in configs:
        keys |= set(c)
    out = []
    for key in sorted(keys - set(ignore)):
        values = [c.get(key) for c in configs]
        if any(not same(values[0], v) for v in values[1:]):
            out.append((key, values))
    return out
