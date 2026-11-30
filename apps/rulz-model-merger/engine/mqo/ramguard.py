"""RAM guard: stop this process before it can take the machine down.

A daemon thread polls ``/proc`` every ~0.25 s and ends the process with exit code 86 when

* (a) this process's ``RssAnon + RssShmem + VmSwap`` (``VmRSS + VmSwap`` where ``RssAnon`` is
  missing) exceeds ``max_ram_gb``. File-backed pages (a memory-mapped safetensors file) are not
  counted: the kernel can drop them. Default: 70 % of ``MemTotal``, or 90 % of the cgroup
  ``memory.max`` when that cap is what limits the machine.
* (b) the system's ``MemAvailable`` falls below ``min_free_ram_gb`` (default: 8 GB or 10 % of
  total RAM, whichever is smaller), or
* (c) the numbers cannot be read: it fails closed after 8 failed polls in a row.

"Total RAM" is ``MemTotal`` or the smallest finite cgroup ``memory.max`` of this process's
cgroup and its ancestors, whichever is smaller. :func:`start` makes one synchronous check
before it returns, so loading cannot begin below the floor. The job keys ``local.max_ram_gb``
and ``local.min_free_ram_gb`` override the defaults.

On a breach it prints one line to stderr, flushes and calls ``os._exit(86)`` (a thread cannot
unwind the main thread). Where ``/proc`` is missing (Windows) the guard does nothing and says
so once.

The guard is a Python thread: a native call that holds the GIL, or a machine that is already
swapping hard, can delay it. ``scripts/run-capped.sh`` (cgroup ``MemoryMax``) is the real
backstop and the recommended way to run large models.

Everything that reads or decides is a pure function of its arguments, so it can be tested with
fake numbers.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

EXIT_CODE = 86
POLL_S = 0.25
GB = 1024 ** 3
DEFAULT_LIMIT_FRACTION = 0.70
CGROUP_LIMIT_FRACTION = 0.90
DEFAULT_FLOOR_FRACTION = 0.10
DEFAULT_FLOOR_BYTES = 8 * GB
MAX_FAILED_POLLS = 8


# --- parsing /proc text (pure) ------------------------------------------------------------------
def parse_kb_fields(text: str) -> dict:
    """``{"MemTotal": bytes, ...}`` from ``/proc/meminfo`` or ``/proc/<pid>/status`` text."""
    out = {}
    for line in text.splitlines():
        key, sep, rest = line.partition(":")
        parts = rest.split()
        if sep and parts and parts[0].isdigit():
            out[key.strip()] = int(parts[0]) * (1024 if len(parts) > 1 and parts[1].lower() == "kb" else 1)
    return out


def process_usage(status_text: str) -> int:
    """Memory this process really holds, in bytes, from ``/proc/self/status`` text.

    ``RssAnon + RssShmem + VmSwap``; where ``RssAnon`` is absent (old kernels) ``VmRSS + VmSwap``.
    Raises ``ValueError`` when neither is present: an unreadable number is not zero.
    """
    f = parse_kb_fields(status_text)
    swap = f.get("VmSwap", 0)
    if "RssAnon" in f:
        return f["RssAnon"] + f.get("RssShmem", 0) + swap
    if "VmRSS" in f:
        return f["VmRSS"] + swap
    raise ValueError("no RssAnon or VmRSS in /proc/self/status")


def parse_cgroup_limit(text: str | None) -> int | None:
    """A cgroup ``memory.max`` / ``memory.limit_in_bytes`` value, or ``None`` when unlimited/unset."""
    if text is None:
        return None
    t = text.strip()
    if not t or t == "max" or not t.isdigit():
        return None
    v = int(t)
    return v if v < (1 << 60) else None  # v1 reports a huge number for "no limit"


def effective_total(mem_total: int, cgroup_limit: int | None) -> int:
    return min(mem_total, cgroup_limit) if cgroup_limit else mem_total


def ancestor_paths(path: str) -> list[str]:
    """``/a/b/c`` -> ``["/a/b/c", "/a/b", "/a", "/"]``."""
    parts = [p for p in path.split("/") if p]
    return ["/" + "/".join(parts[:n]) if n else "/" for n in range(len(parts), -1, -1)]


def cgroup_limit_files(cgroup_text: str) -> list[str]:
    """Every file that may hold a memory limit for the process described by ``/proc/self/cgroup``.

    v2: ``memory.max`` of its cgroup and all ancestors. v1: ``memory.limit_in_bytes`` of its
    memory-controller path and all ancestors.
    """
    files = []
    for line in cgroup_text.splitlines():
        hid, _, rest = line.partition(":")
        ctrl, _, path = rest.partition(":")
        path = "/" + path.strip().lstrip("/")
        if hid == "0" and ctrl == "":
            files += ["/sys/fs/cgroup" + ("" if a == "/" else a) + "/memory.max" for a in ancestor_paths(path)]
        elif "memory" in ctrl.split(","):
            files += ["/sys/fs/cgroup/memory" + ("" if a == "/" else a) + "/memory.limit_in_bytes"
                      for a in ancestor_paths(path)]
    return files


def smallest_limit(texts) -> int | None:
    """The smallest finite value among cgroup limit file contents (``None`` entries are skipped)."""
    vals = [v for v in (parse_cgroup_limit(t) for t in texts) if v]
    return min(vals) if vals else None


# --- limits (pure) ------------------------------------------------------------------------------
def default_limits(total: int, from_cgroup: bool = False) -> tuple[int, int]:
    """``(max_ram_bytes, min_free_bytes)`` for ``total`` bytes of RAM.

    The process limit is 70 % of ``MemTotal``, or 90 % when ``total`` is a cgroup cap (the cap
    is already a deliberate margin below the machine's RAM).
    """
    frac = CGROUP_LIMIT_FRACTION if from_cgroup else DEFAULT_LIMIT_FRACTION
    return int(total * frac), int(min(DEFAULT_FLOOR_BYTES, total * DEFAULT_FLOOR_FRACTION))


def _gb_value(local: dict, key: str, *, allow_zero: bool) -> float | None:
    if key not in local or local[key] is None:
        return None
    v = local[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v in (float("inf"), float("-inf")):
        raise ValueError(f"local.{key} must be a number of GB, got {v!r}")
    if v < 0 or (v == 0 and not allow_zero):
        raise ValueError(f"local.{key} must be {'>= 0' if allow_zero else '> 0'} GB, got {v!r}")
    return float(v)


def resolve_limits(local: dict | None, total: int, from_cgroup: bool = False) -> tuple[int, int]:
    """Defaults for ``total``, overridden by ``local.max_ram_gb`` / ``local.min_free_ram_gb``.

    Raises ``ValueError`` for a value that is not a positive (``min_free_ram_gb``: non-negative)
    number. ``min_free_ram_gb: 0`` switches the free-RAM floor off.
    """
    local = local or {}
    limit, floor = default_limits(total, from_cgroup)
    mx = _gb_value(local, "max_ram_gb", allow_zero=False)
    mf = _gb_value(local, "min_free_ram_gb", allow_zero=True)
    if mx is not None:
        limit = int(mx * GB)
    if mf is not None:
        floor = int(mf * GB)
    return limit, floor


def decide(used: int, available: int | None, limit: int, floor: int) -> str | None:
    """The message to print when a limit is breached, else ``None``."""
    if used > limit:
        return (f"process memory {used / GB:.1f} GB (anonymous+shared+swap) exceeds the limit of "
                f"{limit / GB:.1f} GB (local.max_ram_gb)")
    if available is not None and floor > 0 and available < floor:
        return (f"available system memory {available / GB:.1f} GB is below the floor of {floor / GB:.1f} GB "
                f"(local.min_free_ram_gb); process uses {used / GB:.1f} GB")
    return None


# --- reading the machine ------------------------------------------------------------------------
def _read(path) -> str | None:
    try:
        return Path(path).read_text(encoding="ascii", errors="replace")
    except OSError:
        return None


def proc_available() -> bool:
    return Path("/proc/meminfo").is_file() and Path("/proc/self/status").is_file()


def read_cgroup_limit(read=_read) -> int | None:
    """The smallest finite memory limit over this process's cgroup and its ancestors."""
    files = cgroup_limit_files(read("/proc/self/cgroup") or "")
    return smallest_limit(read(f) for f in files)


def read_total() -> tuple[int, bool]:
    """``(total bytes, True if a cgroup cap is what limits it)``."""
    mem_total = parse_kb_fields(_read("/proc/meminfo") or "").get("MemTotal", 0)
    cg = read_cgroup_limit()
    return effective_total(mem_total, cg), bool(cg and cg < mem_total)


def sample() -> tuple[int, int]:
    """``(process usage, MemAvailable)`` in bytes right now; raises when either cannot be read."""
    status = _read("/proc/self/status")
    if status is None:
        raise OSError("cannot read /proc/self/status")
    used = process_usage(status)
    avail = parse_kb_fields(_read("/proc/meminfo") or "").get("MemAvailable")
    if avail is None:
        raise ValueError("no MemAvailable in /proc/meminfo")
    return used, avail


# --- the guard ----------------------------------------------------------------------------------
class RamGuard(threading.Thread):
    """Polls ``sampler`` and calls ``on_breach(message)`` once, then stops."""

    def __init__(self, limit: int, floor: int, *, sampler=None, on_breach=None, interval: float = POLL_S,
                 max_failures: int = MAX_FAILED_POLLS):
        super().__init__(name="mqo-ramguard", daemon=True)
        self.limit, self.floor = int(limit), int(floor)
        self.sampler = sampler or (lambda: sample())  # looked up at call time
        self.on_breach = on_breach or _die
        self.interval = interval
        self.max_failures = max_failures
        self.failures = 0
        self._stop_evt = threading.Event()
        self.breach: str | None = None

    def check_once(self) -> str | None:
        """One poll. A message means stop; a read failure is counted and only fatal when repeated."""
        try:
            used, avail = self.sampler()
            msg = decide(used, avail, self.limit, self.floor)
        except Exception as e:  # fail closed, but ride out a hiccup
            self.failures += 1
            if self.failures >= self.max_failures:
                return (f"cannot read memory usage ({self.failures} failed polls in a row, last: "
                        f"{type(e).__name__}: {e})")
            return None
        self.failures = 0
        return msg

    def run(self) -> None:
        while not self._stop_evt.is_set():
            try:
                msg = self.check_once()
            except BaseException as e:  # never die silently
                msg = f"RAM guard failed: {type(e).__name__}: {e}"
            if msg:
                self.breach = msg
                self.on_breach(msg)
                return
            self._stop_evt.wait(self.interval)

    def stop(self) -> None:
        self._stop_evt.set()


def _die(msg: str) -> None:
    try:
        print(f"mqo: RAM guard stopped the run (exit {EXIT_CODE}): {msg}", file=sys.stderr, flush=True)
    finally:
        os._exit(EXIT_CODE)


_ACTIVE: RamGuard | None = None


def start(local: dict | None = None, *, on_breach=None) -> RamGuard | None:
    """Check once, then start the guard for this process (once).

    Returns the guard, or ``None`` where it cannot run. If the very first check already fails
    (below the floor, over the limit, unreadable) ``on_breach`` runs (default: print and exit 86)
    before any model can load.
    """
    global _ACTIVE
    if _ACTIVE is not None:
        return _ACTIVE
    if not proc_available():
        print("mqo: warning: /proc is not available here, so the RAM guard is off", file=sys.stderr, flush=True)
        return None
    total, from_cgroup = read_total()
    if total <= 0:
        print("mqo: warning: could not read total RAM, so the RAM guard is off", file=sys.stderr, flush=True)
        return None
    limit, floor = resolve_limits(local, total, from_cgroup)
    g = RamGuard(limit, floor, on_breach=on_breach)
    g.max_failures = 1  # the synchronous check must not be forgiving
    msg = g.check_once()
    g.max_failures = MAX_FAILED_POLLS
    g.failures = 0
    if msg:
        g.breach = msg
        g.on_breach(msg)
        return g
    g.start()
    _ACTIVE = g
    print(f"[mqo] RAM guard: stop at {limit / GB:.1f} GB used by mqo or under {floor / GB:.1f} GB available "
          f"(total {total / GB:.1f} GB{', cgroup cap' if from_cgroup else ''})", file=sys.stderr, flush=True)
    return g


def stop() -> None:
    global _ACTIVE
    if _ACTIVE is not None:
        _ACTIVE.stop()
        _ACTIVE = None
