"""Which checkpoint is the right one, and which ones stay: the best held-out loss, early stop's rule and the pins.
Used by the trainer and by the WebUI, so there is one answer to each question. Standard library only (no torch).

The held-out history is the run's list of [step, loss] rows (status.json and trainer_state.json `held_out`). Step 0 is
what the run started from: the base model or, for a run that continues from an earlier one, that run's adapter
(zero_name). It is the line to beat, never a checkpoint.

    best_of(held_out)                 # (step, loss) of the lowest loss after step 0, or None
    best_of(held_out, steps=[50, 75]) # ... among these steps only (the checkpoints on disk)
    beats_base(held_out, step)        # True / False, None without a step-0 loss
    zero_name(status)                 # what step 0 is, for a sentence
    early_stop_due(held_out, 3)       # the last 3 measurements were all no better than the best one before them
    read_pins(job); set_pin(job, step, True)

Pins: `<job>/pins.json` {"format": 1, "steps": [..]}, the checkpoints the user keeps. The WebUI writes the file, the
trainer only reads it, while it runs, right before it deletes a checkpoint. A file that is there but cannot be read says
nothing about what is pinned: PinsUnreadable, and the trainer then deletes nothing.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

PINS_FILE = "pins.json"
PINS_FORMAT = 1
TRIES = 5  # on Windows another program can briefly lock a file
WAIT_SECONDS = 0.05
LARGE_TRIES = 16  # `replace` for files of several GB just written: a virus scan of one can take seconds (6 s in all)
# the files of a complete checkpoint: rulzllm.checkpoint.FILES, which cannot be imported here (it needs torch)
CHECKPOINT_FILES = ("lora.safetensors", "lora_config.json", "optimizer.pt", "rng.pt", "trainer_state.json")

_LOCK = threading.Lock()  # two clicks in one WebUI: each reads the file, changes it and writes it back


class PinError(RuntimeError):
    """A pin that could not be set or removed; the message says why."""


class PinsUnreadable(PinError):
    """pins.json is there but cannot be read: which checkpoints are pinned is not known."""


# ------------------------------------------------------------------------------------------------ the held-out history
def _measured(held_out: Any) -> dict[int, float]:
    """{step: loss} of the rows that are a measurement, in step order; a step measured twice has its last loss. The loss
    can be NaN or infinite here (a measurement that is no improvement). Malformed rows are left out."""
    out: dict[int, float] = {}
    for row in held_out if isinstance(held_out, (list, tuple)) else ():
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            continue
        step, loss = row[0], row[1]
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in (step, loss)):
            continue
        try:
            if math.isfinite(step) and step == int(step) and step >= 0:
                out[int(step)] = float(loss)
        except OverflowError:  # a whole number too large for a float
            continue
    return dict(sorted(out.items()))


def best_of(held_out: Any, steps: Iterable[int] | None = None) -> tuple[int, float] | None:
    """(step, loss) of the lowest held-out loss after step 0, only among `steps` when given; the earliest step when two
    are equal. None when there is none."""
    among = None if steps is None else {int(s) for s in steps}
    best = None
    for step, loss in _measured(held_out).items():
        if step > 0 and math.isfinite(loss) and (among is None or step in among) and (best is None or loss < best[1]):
            best = (step, loss)
    return best


def base_loss(held_out: Any) -> float | None:
    """The held-out loss at step 0 (zero_name), or None."""
    loss = _measured(held_out).get(0)
    return loss if loss is not None and math.isfinite(loss) else None


def beats_base(held_out: Any, step: int) -> bool | None:
    """Whether the held-out loss at `step` is lower than the one at step 0; None when either is not known."""
    base, loss = base_loss(held_out), _measured(held_out).get(int(step))
    if base is None or loss is None:
        return None
    return loss < base


def zero_name(status: Any) -> str:
    """What step 0 of a run is, by its status.json: "the base model", or for a run that continues from an earlier one
    "the adapter of run-a, step 150"."""
    start = status.get("start") if isinstance(status, dict) else None
    if not isinstance(start, dict) or not start.get("run"):
        return "the base model"
    return f"the adapter of {start['run']}, step {start.get('step')}"


def since_best(held_out: Any) -> int:
    """How many measurements came after the best one. One that is not a number counts: it is no improvement. All of them
    when none was a number."""
    best = best_of(held_out)
    after = best[0] if best is not None else 0
    return sum(1 for step in _measured(held_out) if step > after)


def early_stop_due(held_out: Any, patience: int) -> bool:
    """Whether `patience` measurements in a row brought no new best (0: never)."""
    patience = int(patience or 0)
    return patience > 0 and since_best(held_out) >= patience


# ------------------------------------------------------------------------------------------------ pins
def pins_path(job) -> Path:
    return Path(job) / PINS_FILE


def _parse(data: bytes) -> set[int]:
    raw = json.loads(data.decode("utf-8-sig"))
    if not isinstance(raw, dict) or raw.get("format") != PINS_FORMAT or not isinstance(raw.get("steps"), list):
        raise ValueError("not a pins file of this version")
    if any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in raw["steps"]):
        raise ValueError("a pinned step is not a step number")
    return set(raw["steps"])


def read_pins(job) -> set[int]:
    """The pinned steps of a run; no file is no pins. PinsUnreadable when the file is there but cannot be read."""
    path = pins_path(job)
    for attempt in range(TRIES):
        try:
            return _parse(path.read_bytes())
        except FileNotFoundError:
            return set()
        except (OSError, ValueError, RecursionError) as e:
            if attempt == TRIES - 1:
                raise PinsUnreadable(f"{path} cannot be read ({type(e).__name__}: {e}), so which checkpoints are "
                                     f"pinned is not known. Close the program that has it open, or delete the file "
                                     f"and pin the checkpoints again") from e
            time.sleep(WAIT_SECONDS)
    raise AssertionError("not reached")


def replace(src, dst, *, tries: int = TRIES, wait: float = WAIT_SECONDS) -> None:
    """os.replace, trying again for a moment while another program has one of the files open (Windows): after `wait`
    seconds, then after twice as long, three times, ..."""
    for attempt in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(wait * (attempt + 1))


def _write(job, steps: set[int]) -> None:
    """pins.json written whole: a reader sees the old or the new pins, never half a file."""
    path = pins_path(job)
    tmp = path.with_name(f"{PINS_FILE}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"format": PINS_FORMAT, "steps": sorted(steps)}) + "\n")
            f.flush()
            with contextlib.suppress(OSError):  # a file system that cannot do that is no reason to refuse a pin
                os.fsync(f.fileno())
        replace(tmp, path)
    except OSError as e:
        raise PinError(f"the pins could not be saved in {path} ({type(e).__name__}: {e})") from e
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def is_complete(job, step: int) -> bool:
    """Whether checkpoint `step` of a run has all its files."""
    folder = Path(job) / "checkpoints" / f"step-{int(step)}"
    return all((folder / name).is_file() for name in CHECKPOINT_FILES)


def set_pin(job, step: int, on: bool) -> set[int]:
    """Pin checkpoint `step` (or remove its pin) and return the pins. PinError when it is not possible: PinsUnreadable
    for a file that cannot be read (never replaced: it may hold other pins).

    The trainer may be deleting this very checkpoint. It makes a checkpoint incomplete first and then looks at the pins
    once more; here the pin is written first and then the checkpoint is looked at. So whoever comes second sees the
    other: a pin this returns for is one the trainer has seen or will see."""
    step = int(step)
    gone = f"step-{step} cannot be pinned: the checkpoint is not there any more or is not complete"
    with _LOCK:
        pins = read_pins(job)
        if not on:
            if step in pins:
                pins = pins - {step}
                _write(job, pins)
            return pins
        if not is_complete(job, step):
            raise PinError(gone)
        if step not in pins:
            _write(job, pins | {step})
            if not is_complete(job, step):
                _write(job, pins)
                raise PinError(gone)
        return pins | {step}


def clear_pins(job) -> None:
    """A fresh run's start: the pins of an earlier run in this folder (its checkpoints are gone) mean nothing."""
    with contextlib.suppress(OSError):
        pins_path(job).unlink()
