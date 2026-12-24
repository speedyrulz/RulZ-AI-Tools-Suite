"""Is a GPU of a new run already in use by something else (ComfyUI, a game)? A warning only: it never stops a start.

Standard library only, and nothing here looks at a GPU: the WebUI reads them (nvidia-smi), says which of them the app
itself is using and what its own process holds, and warnings() turns that into sentences. The memory is not put down to
programs, and the app's own not to its processes: on Windows nvidia-smi does not say which process holds how much."""
from __future__ import annotations

import math

from rulztrainer import notify

DEFAULT_GB = 2.5  # above what a desktop with a browser holds, well below an idle ComfyUI with a model loaded
MAX_GB = 64.0
KEY = "gpu_busy_warn_gb"  # under "pc" in .rulz_settings.json; 0 = off
# a run, a test or a render helper that has just ended: its memory can still be in the last sample, and its worker
# processes take a few seconds to exit. A GPU it held is left out for this long.
RECENT_SECONDS = 30.0


def valid(value) -> bool:
    """A threshold that can be saved: a number from 0 to MAX_GB (not true/false, not NaN)."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            and 0 <= value <= MAX_GB)


def load(path) -> float:
    """The saved threshold in GB; a missing or broken value reads as the default."""
    data = notify.read_key(path, "pc")
    value = data.get(KEY) if isinstance(data, dict) else None
    return float(value) if valid(value) else DEFAULT_GB


def save(path, value) -> float:
    """Save the threshold (the caller has checked valid()); what else is under "pc" and in the file stays. Raises
    OSError when the file cannot be written."""
    old = notify.read_key(path, "pc")
    notify.write_key(path, "pc", {**(old if isinstance(old, dict) else {}), KEY: float(value)})
    return load(path)


class Recent:
    """Which devices the app held lately."""

    def __init__(self):
        self.seen: dict[str, float] = {}  # "cuda:N" -> when it was last seen held

    def note(self, devices, now: float) -> None:
        for d in devices:
            self.seen[d] = now

    def since(self, sample_at: float) -> set[str]:
        """The devices whose memory in a sample taken at `sample_at` may still be the app's own."""
        return {d for d, at in self.seen.items() if sample_at - at < RECENT_SECONDS}


def _row_of(stats: list[dict], device: str, bus: str | None) -> dict | None:
    """The nvidia-smi row of cuda:N: by its PCI bus id (cuda numbers cards in its own order), else by the index."""
    if bus:
        tail = bus.strip().lower()[-12:]  # (nvidia-smi writes the domain with eight digits, torch with four)
        for row in stats:
            if str(row.get("bus") or "").strip().lower()[-12:] == tail:
                return row
    index = int(device.partition(":")[2] or 0)
    return next((row for row in stats if row.get("index") == index), None)


def warnings(stats: list[dict], chosen, ours, own_mib: dict, threshold_gb: float,
             buses: dict | None = None) -> list[str]:
    """One sentence for each `chosen` GPU ("cuda:N") where other programs hold `threshold_gb` or more. stats:
    webui.gpu_stats() rows (MiB). ours: GPUs the app is using, which are left out. own_mib: {device: MiB} the WebUI's
    own process holds, taken off the used memory. buses: {device: PCI bus id}. threshold_gb 0: none."""
    if not threshold_gb or threshold_gb <= 0:
        return []
    out = []
    for device in sorted(set(chosen) - set(ours), key=lambda d: (len(d), d)):
        if not device.startswith("cuda:") or not device[5:].isdigit():
            continue
        row = _row_of(stats, device, (buses or {}).get(device))
        if row is None:
            continue
        others = row["used"] - own_mib.get(device, 0.0)
        if others < threshold_gb * 1024:
            continue
        out.append(f"GPU {device[5:]} ({row.get('name') or 'unknown'}) is already in use: other programs hold "
                   f"{others / 1024:.1f} of its {row['total'] / 1024:.1f} GB. Close ComfyUI, games or other programs "
                   "that use it, or the run may be slow or run out of memory.")
    return out
