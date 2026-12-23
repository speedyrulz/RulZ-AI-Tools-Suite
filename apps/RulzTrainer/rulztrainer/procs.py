"""Facts about a process that the WebUI, the model cleanup lock and the Score runs each need. Standard library and psutil
only (psutil is imported when asked: it may be missing)."""
from __future__ import annotations


def process_created(pid) -> float | None:
    """When a process started (psutil's create_time, seconds since 1970), None when it cannot be read: it is gone,
    access is denied or psutil is missing. With the pid it tells a run from a later process that reused the pid."""
    try:
        import psutil

        return psutil.Process(pid).create_time()
    except Exception:  # noqa: BLE001
        return None
