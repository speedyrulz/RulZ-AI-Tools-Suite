"""Short display names."""

from __future__ import annotations


def engine_label(engine: str) -> str:
    """'nlf-l' -> 'NLF': the engine family in capitals."""
    return engine.split("-")[0].upper() or engine


def device_label(device: str) -> str:
    if device.lower() == "cpu":
        return "CPU"
    return "Automatic card" if device.lower() == "auto" else device
