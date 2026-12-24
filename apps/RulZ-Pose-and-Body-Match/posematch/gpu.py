"""NVIDIA card helpers: list the cards, find one by name, make one the process's only CUDA card.

Why a process must see exactly one card: the NLF model's built-in person detector is fixed to
`cuda:0`, so on a PC with two cards the process has to be limited to the one that was asked for
before CUDA starts. The way to do that is `CUDA_VISIBLE_DEVICES=<card uuid>` (with
`CUDA_DEVICE_ORDER=PCI_BUS_ID`), and `use_only` checks that it worked through the CUDA driver's
own card list, which needs no CUDA context, so no context is ever created on the wrong card.

Only the standard library is used: this module never imports torch.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import astuple, dataclass
from typing import Sequence

_ENV_VISIBLE = "CUDA_VISIBLE_DEVICES"
_ENV_ORDER = "CUDA_DEVICE_ORDER"

# The device value of a settings file nobody changed: "the preferred card if this PC has it,
# otherwise the first NVIDIA card". A card name the user chose is never replaced by another card.
AUTO_DEVICE = "auto"
PREFERRED_CARD = "RTX 4060 Ti"


class GpuError(RuntimeError):
    """A card cannot be listed, found, or made the only card of this process."""


class NotEnoughVram(GpuError):
    """A card has less free memory than a model needs. Raised before the model is loaded."""

    def __init__(self, message: str, *, card_name: str, free_mib: int, need_mib: int) -> None:
        super().__init__(message)
        self.card_name = card_name
        self.free_mib = free_mib
        self.need_mib = need_mib


@dataclass(frozen=True)
class Card:
    index: int  # nvidia-smi index
    name: str  # for example "NVIDIA GeForce RTX 4060 Ti"
    uuid: str  # as nvidia-smi prints it, for example "GPU-00000000-0000-0000-0000-00000000000a"
    free_mib: int
    total_mib: int


# --------------------------------------------------------------------------------------------
# Listing and finding cards
# --------------------------------------------------------------------------------------------


def _nvidia_smi_path() -> str:
    """The program to start for `nvidia-smi`. On Windows always a full path: for a bare name Windows
    looks in the current folder first, which can be a folder of downloaded pictures."""
    if os.name != "nt":
        return "nvidia-smi"
    system32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    old_drivers = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "NVIDIA Corporation", "NVSMI")
    on_path = [p.strip('"') for p in os.environ.get("PATH", "").split(os.pathsep)]
    for folder in (system32, old_drivers, *on_path):
        exe = os.path.join(folder, "nvidia-smi.exe")
        if os.path.isabs(folder) and os.path.isfile(exe):
            return exe
    return os.path.join(system32, "nvidia-smi.exe")  # not there: starting it says "not found"


def _nvidia_smi_csv() -> str:
    """The raw CSV text of `nvidia-smi`. The only place that starts a process; tests replace it."""
    cmd = [
        _nvidia_smi_path(),
        "--query-gpu=index,name,uuid,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    # The windowed app has no console of its own, so without this flag Windows would open a
    # console window for nvidia-smi for a moment (when Settings opens, when a search starts).
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False,
                              creationflags=flags)
    except FileNotFoundError as exc:
        raise GpuError("nvidia-smi was not found: is an NVIDIA driver installed?") from exc
    except subprocess.TimeoutExpired as exc:
        raise GpuError("nvidia-smi did not answer within 30 seconds") from exc
    except OSError as exc:
        raise GpuError(f"nvidia-smi could not be started: {exc}") from exc
    if done.returncode != 0:
        detail = (done.stderr or done.stdout or "").strip()
        raise GpuError(f"nvidia-smi failed with exit code {done.returncode}: {detail}")
    return done.stdout


def list_cards() -> list[Card]:
    """The NVIDIA cards in nvidia-smi order. Raises GpuError when they cannot be listed."""
    cards: list[Card] = []
    unusable: GpuError | None = None
    for line in _nvidia_smi_csv().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        try:
            if len(parts) != 5:
                raise ValueError(f"expected 5 fields, got {len(parts)}")
            cards.append(
                Card(int(parts[0]), parts[1], parts[2], int(parts[3]), int(parts[4]))
            )
        except ValueError as exc:
            error = GpuError(f"cannot read the nvidia-smi line {line!r}: {exc}")
            if len(parts) != 5 or not any(p.startswith("[") for p in parts[3:]):
                raise error from exc
            # "[N/A]" or "[Unknown Error]" for its memory: that card cannot be used, the others can
            unusable = unusable or error
    if not cards and unusable is not None:
        raise unusable
    return cards


def _names(cards: Sequence[Card]) -> str:
    return ", ".join(repr(c.name) for c in cards) if cards else "(no NVIDIA cards found)"


def default_card(cards: Sequence[Card]) -> Card:
    """The card for the untouched default device: the one whose name contains PREFERRED_CARD,
    else the first NVIDIA card. Raises GpuError when there is no NVIDIA card."""
    if not cards:
        raise GpuError(
            "no NVIDIA card was found, and NLF needs one. Open Settings (the gear button) and "
            "choose the engine 'RTMW3D-x (CPU only)' to run without a card"
        )
    for card in cards:
        if PREFERRED_CARD.lower() in card.name.lower():
            return card
    return cards[0]


def find_card(device: str, cards: Sequence[Card] | None = None) -> Card:
    """The one card that `device` names: a full name, part of a name, or a `GPU-...` UUID.
    Of several cards with that same full name it is the first; a UUID names any one of them."""
    value = device.strip()
    if value.lower() == "cpu" or value in ("", "-1"):
        raise GpuError(f"device {device!r} is not an NVIDIA card")
    if cards is None:
        try:
            cards = list_cards()
        except GpuError as exc:
            if value.lower() == AUTO_DEVICE:
                raise GpuError(
                    f"{exc}. NLF needs an NVIDIA card: open Settings (the gear button) and "
                    "choose the engine 'RTMW3D-x (CPU only)' to run without one"
                ) from exc
            raise
    if value.lower() == AUTO_DEVICE:
        return default_card(cards)
    if value.upper().startswith("GPU-"):
        found = [c for c in cards if c.uuid.lower() == value.lower()]
        if len(found) != 1:
            raise GpuError(f"no card has the UUID {value!r}; cards: {_names(cards)}")
        return found[0]
    low = value.lower()
    found = [c for c in cards if c.name.lower() == low][:1]
    if not found:
        found = [c for c in cards if low in c.name.lower()]
    if len(found) != 1:
        problem = "no card matches" if not found else "several cards match"
        raise GpuError(f"{problem} {device!r}; cards: {_names(cards)}")
    return found[0]


# The app looks the card up and starts the worker for it; the worker needs the same facts a moment
# later. They are handed over in this variable, so that nvidia-smi runs once per start, not twice.
_ENV_CARD = "POSEMATCH_CARD"
_HANDED_MAX_AGE_S = 15.0  # older than this the free memory may have changed: ask again


def hand_over(card: Card) -> dict[str, str]:
    """The environment that tells a process started now about a card that was looked up just now."""
    return {_ENV_CARD: json.dumps([time.time(), *astuple(card)])}


def handed_card(device: str) -> Card | None:
    """The card this process was started with, if `device` is its UUID and it was looked up a
    moment ago; else None. It is given once: a later load asks nvidia-smi."""
    raw = os.environ.pop(_ENV_CARD, None)
    if raw is None:
        return None
    try:
        when, index, name, uuid, free_mib, total_mib = json.loads(raw)
        fresh = 0 <= time.time() - when <= _HANDED_MAX_AGE_S
        card = Card(int(index), str(name), str(uuid), int(free_mib), int(total_mib))
    except (ValueError, TypeError):
        return None
    return card if fresh and card.uuid.lower() == device.strip().lower() else None


# --------------------------------------------------------------------------------------------
# Making one card the only card of this process
# --------------------------------------------------------------------------------------------

_CUDA_ERROR_NO_DEVICE = 100


def _load_cuda_driver():
    """The CUDA driver library. The only place that loads it; tests replace it."""
    import ctypes

    try:
        if os.name == "nt":
            return ctypes.WinDLL("nvcuda.dll")
        return ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        raise GpuError(f"the CUDA driver library could not be loaded: {exc}") from exc


def _driver_card_uuids() -> list[str]:
    """UUIDs ("GPU-...") of the cards the CUDA driver shows this process, in CUDA's order.

    Creates no CUDA context and allocates nothing on a card. The driver reads
    CUDA_VISIBLE_DEVICES once, the first time anything in the process initialises it, and torch
    uses the same list afterwards.
    """
    import ctypes
    import uuid

    lib = _load_cuda_driver()
    code = lib.cuInit(0)
    if code == _CUDA_ERROR_NO_DEVICE:
        return []
    if code != 0:
        raise GpuError(f"the CUDA driver failed to start (cuInit error {code})")
    count = ctypes.c_int(-1)
    code = lib.cuDeviceGetCount(ctypes.byref(count))
    if code != 0:
        raise GpuError(f"the CUDA driver could not count the cards (cuDeviceGetCount error {code})")
    get_uuid = getattr(lib, "cuDeviceGetUuid_v2", None) or lib.cuDeviceGetUuid
    found = []
    for i in range(count.value):
        dev = ctypes.c_int(-1)
        code = lib.cuDeviceGet(ctypes.byref(dev), i)
        if code != 0:
            raise GpuError(f"the CUDA driver could not open card {i} (cuDeviceGet error {code})")
        raw = (ctypes.c_ubyte * 16)()
        code = get_uuid(ctypes.byref(raw), dev)
        if code != 0:
            raise GpuError(f"the CUDA driver gave no UUID for card {i} (error {code})")
        found.append("GPU-" + str(uuid.UUID(bytes=bytes(raw))))
    return found


def use_only(card: Card) -> None:
    """Make `card` the only CUDA card of this process, and prove it.

    The proof is the CUDA driver's own list of cards (`_driver_card_uuids`): it must be exactly
    this card. `use_only` never creates a CUDA context; the first context is created later by
    whoever loads a model onto `cuda:0`, on the one card that was proven. Calling it again with
    the same card is fine.
    """
    env = os.environ
    value = env.get(_ENV_VISIBLE)
    we_set = False
    old_order = env.get(_ENV_ORDER)
    if value is not None:
        if value.strip().lower() != card.uuid.lower():
            raise GpuError(
                f"{_ENV_VISIBLE} is {value!r} but has to be {card.uuid!r} (the UUID of "
                f"{card.name!r}) so that this process sees only that card; start the process "
                f"with {_ENV_VISIBLE}={card.uuid}"
            )
    else:
        env[_ENV_ORDER] = "PCI_BUS_ID"
        env[_ENV_VISIBLE] = card.uuid
        we_set = True

    def undo() -> None:
        if we_set:
            env.pop(_ENV_VISIBLE, None)
            if old_order is None:
                env.pop(_ENV_ORDER, None)
            else:
                env[_ENV_ORDER] = old_order

    try:
        uuids = _driver_card_uuids()
    except BaseException:
        undo()
        raise
    if len(uuids) != 1 or uuids[0].lower() != card.uuid.lower():
        seen = env.get(_ENV_VISIBLE)
        undo()
        raise GpuError(
            f"the CUDA driver shows this process {len(uuids)} card(s) {uuids}, not exactly "
            f"{card.uuid} ({_ENV_VISIBLE} was {seen!r} when checked); start the process with "
            f"{_ENV_VISIBLE}={card.uuid} or call use_only before anything else uses CUDA"
        )
