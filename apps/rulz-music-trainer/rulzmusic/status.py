"""The run's status file: `<job dir>/status.json`, written by the trainer and read by the WebUI (version 1).

The file is replaced whole (temporary file, then os.replace), so a reader sees the old or the new status, never half.
During training it is written at most once a second; a state change and the end always write.

`excluded` and `trim` are the songs the run leaves out and the part it uses of a song, as it read them when it started (the
run's config names them only when they were fixed there).

Optional keys are there for the time estimate (rulzmusic.estimate), which compares runs on the same GPU: `gpu` (torch's
name of the GPU the run trains on), `gpu_gb` (its memory, from 0.33.0) and `timing`, in seconds: `micro_batch` (one of
the grad_accum x batch_size parts of a step: the median of the last steps), `render_unit` (one sampler step for one
second of one sample song, scoring included: the median of the sets rendered here), `encode_song` (one freshly encoded
song, the mean; from 0.33.0 without the run's first, which loads the encoders) and `held_out_check` (one measurement of
the held-out loss, the median). A number is left out until it was measured. `resumed_from` ({"step", "checkpoint"}) is
there when the run continued from a checkpoint.

`held_loss` is there when the run measures the loss on held-out songs (rulzmusic.heldout): {"songs": [the songs measured],
"points": [[step, loss], ...]} and sometimes "note", a sentence about the curve. checkpoints/probes_state.json has the
values of every song and draw.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import statistics
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable

STATUS_NAME = "status.json"
STOP_NAME = "STOP"
VERSION = 1
STATES = ("starting", "downloading", "encoding", "training", "sampling", "scoring", "exporting",
          "analysing", "separating", "transcribing", "captioning", "comparing",  # the dataset preparation job (rulzmusic.prepare)
          "done", "stopped", "failed")
FINAL_STATES = ("done", "stopped", "failed")
MAX_LOSSES = 2000  # the losses list stays under this many entries
AVERAGE_OVER = 20  # avg_loss and the ETA use the last 20 steps
TIMED_STEPS = 200  # timing.micro_batch is the median over this many step times
MIN_TIMED_STEPS = 20  # with fewer step times than this no timing.micro_batch is written
MIN_INTERVAL = 1.0  # seconds between throttled writes
REPLACE_TRIES = 6  # on Windows a reader can briefly lock the file

log = logging.getLogger("rulzmusic")


def finetune_lines(ft: Any, step: int = 0) -> list[str]:
    """Plain-text lines about a full fine-tune from the status file's `finetune` section (the Monitor card and the run
    report share them); [] for a run that is not one. `step` is the run's current step."""
    if not isinstance(ft, dict) or not ft:
        return []

    def num(key: str, default: float = 0) -> float:
        v = ft.get(key)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else default

    weights = num("weights")
    size = f"{weights / 1e9:.2f}B" if weights >= 1e9 else f"{weights / 1e6:.1f}M"
    windows = int(num("windows", 1))
    resets = int(num("optimizer_resets"))
    lines = [f"Full fine-tune: {size} weights in {int(num('layers'))} layers"]
    if windows > 1:
        started = int(num("window_started_step"))
        per = int(num("window_steps"))
        lines.append(f"Training window {int(num('active')) + 1} of {windows} ({max(0, int(step) - started)} of {per} "
                     f"steps); {resets} optimizer reset{'' if resets == 1 else 's'} so far")
    else:
        lines.append("The weights fit in one window: nothing rotates and the optimizer is never reset")
    budget = f"window budget {num('budget_gb'):.1f} GB"
    if ft.get("free_gb") is not None:
        budget += f" (free {num('free_gb'):.1f} GB less {num('reserve_gb'):.1f} GB reserve)"
    else:
        budget += f" (reserve {num('reserve_gb'):.1f} GB)"
    lines.append(f"Memory: {budget}; optimizer {ft.get('optimizer', '?')}, anchor {ft.get('anchor', '?')}")
    ranks = ft.get("extract_ranks")
    if isinstance(ranks, list) and ranks:
        lines.append("LoRA ranks " + ", ".join(str(r) for r in ranks) + " are extracted at each save")
    if ft.get("partial"):
        lines.append("Partial: the layers have trained unequal numbers of steps (the save came inside a cycle of "
                     "windows)")
    if ft.get("delta"):
        lines.append(f"Delta file: {ft['delta']}")
    if ft.get("continued_from"):
        lines.append(f"Continued from {ft['continued_from']} (fresh optimizer and schedule, not an exact resume)")
    return lines


def _finite(value: Any) -> float | None:
    """`value` as a float, or None when it is missing, not a number, NaN or infinite."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def stop_requested(job_dir: str | Path) -> bool:
    """True once the WebUI has put a `STOP` file into the run folder."""
    return (Path(job_dir) / STOP_NAME).exists()


def _peak_vram_gb() -> float | None:
    """Peak CUDA memory allocated by this process in GB, or None when CUDA is not in use."""
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
    except Exception:  # a driver problem must never stop the status file
        pass
    return None


def rel_path(job_dir: str | Path, path: str | Path) -> str:
    """`path` relative to the run folder with forward slashes (the absolute path when it lies outside)."""
    p = Path(path)
    try:
        p = p.resolve().relative_to(Path(job_dir).resolve())
    except ValueError:
        pass
    return p.as_posix()


def by_step(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`rows` (samples, score rows or probe summaries) in step order; rows of one step keep their order. Score rows
    carry `rendered_on` ("instance", or "<host> <gpu>" of the PC that rendered them, 0.10.0) as they are."""
    def key(r: dict[str, Any]) -> int:
        try:
            return int(r.get("step") or 0)
        except (TypeError, ValueError):
            return 0

    return sorted(rows, key=key)


def _run_id(path: Path) -> str:
    """The run's id: a uuid4 hex made when the run starts and kept when the same folder is started again (a resume), so
    a fleet that watches an instance can tell this run from another that used the same job name."""
    try:
        old = json.loads(path.read_text(encoding="utf-8")).get("run_id")
    except (OSError, ValueError, AttributeError):
        old = None
    return old if isinstance(old, str) and re.fullmatch(r"[0-9a-f]{32}", old) else uuid.uuid4().hex


class StatusWriter:
    """Keeps the status dict of the contract and writes it to `<job_dir>/status.json`.

    `set_state` and `finish` always write; `step`, `encode_progress` and `update` are throttled. `clock` and
    `vram` can be replaced (tests); steps are timed with `clock` too then, else with perf_counter, because time.time
    can move in ticks of about 16 ms on Windows.
    """

    def __init__(self, job_dir: str | Path, job: str, steps: int, *, clock: Callable[[], float] = time.time,
                 vram: Callable[[], float | None] = _peak_vram_gb, min_interval: float = MIN_INTERVAL) -> None:
        self.job_dir = Path(job_dir)
        self.job_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.job_dir / STATUS_NAME
        self._clock, self._vram, self._min_interval = clock, vram, min_interval
        self._step_clock = time.perf_counter if clock is time.time else clock
        now = clock()
        self.data: dict[str, Any] = {
            "version": VERSION, "job": job, "run_id": _run_id(self.path), "state": "starting", "step": 0, "steps": int(steps),
            "loss": None, "avg_loss": None, "lr": None, "losses": [], "encode": {"done": 0, "total": 0},
            "samples": [], "checkpoints": [], "exports": {}, "started": now, "updated": now, "eta_seconds": None,
            "peak_vram_gb": None, "error": None,
        }
        self._committed: list[list[float]] = []  # thinned loss history
        self._stride = 1  # a step is kept when (step - 1) % stride == 0
        self._recent: deque[float] = deque(maxlen=AVERAGE_OVER)
        self._dts: deque[float] = deque(maxlen=TIMED_STEPS)  # step times; the ETA uses the last AVERAGE_OVER
        self.micro_batches = 1  # micro-batches per optimizer step (grad_accum x batch_size), for timing.micro_batch
        self._timed: dict[str, list[float]] = {"render_unit": [], "encode_song": [], "held_out_check": []}
        self._last_step_time: float | None = None
        self._last_loss: list[float] | None = None
        self._last_write = float("-inf")
        self.write(force=True)

    # ---- writing
    def write(self, force: bool = False) -> bool:
        """Write the file now when `force` or when a second has passed since the last write."""
        now = self._clock()
        if not force and now - self._last_write < self._min_interval:
            return False
        self.data["updated"] = now
        self.data["peak_vram_gb"] = self._vram()
        self.data["losses"] = self._losses_out()
        timing = self._timing_out()
        if timing:
            self.data["timing"] = timing
        payload = json.dumps(self.data).encode("utf-8")  # ASCII: a file name may not be valid UTF-8
        tmp = self.path.with_name(f"{STATUS_NAME}.{os.getpid()}.tmp")
        try:
            tmp.write_bytes(payload)
            for attempt in range(REPLACE_TRIES):
                try:
                    os.replace(tmp, self.path)
                    break
                except PermissionError:
                    if attempt == REPLACE_TRIES - 1:
                        raise
                    time.sleep(0.05 * (attempt + 1))
        except OSError as e:  # a status that cannot be written must not stop the training
            log.warning("could not write %s: %s", self.path, e)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return False
        self._last_write = now
        return True

    # ---- state
    def set_state(self, state: str, **fields: Any) -> None:
        """Change the state (written at once). Leaving training (sampling, exporting, ...) ends the step-time run, so
        a pause never counts into the ETA."""
        if state not in STATES:
            raise ValueError(f"unknown state {state!r}")
        self.data["state"] = state
        self.data.update(fields)
        if state != "training":
            self._last_step_time = None
        self.write(force=True)

    def update(self, force: bool = False, **fields: Any) -> None:
        self.data.update(fields)
        self.write(force=force)

    def encode_progress(self, done: int, total: int) -> None:
        self.data["encode"] = {"done": int(done), "total": int(total)}
        self.write(force=done >= total)

    def step(self, step: int, loss: float | None, lr: float | None) -> None:
        """One optimizer step finished (1-based). Updates loss, average, ETA and the thinned history; throttled.
        A non-finite (or missing) loss, such as a step the loop left out, advances step, lr and ETA only: `loss` is
        None for it and it stays out of the average and the history (JSON has no NaN). A non-finite lr is None."""
        now = self._step_clock()
        if self._last_step_time is not None:
            self._dts.append(max(0.0, now - self._last_step_time))
        self._last_step_time = now
        loss, lr = _finite(loss), _finite(lr)
        d = self.data
        d["step"], d["loss"], d["lr"] = int(step), loss, lr
        recent = list(self._dts)[-AVERAGE_OVER:]
        d["eta_seconds"] = round(sum(recent) / len(recent) * max(0, d["steps"] - step)) if recent else None
        if loss is None:
            self.write()
            return
        self._recent.append(loss)
        d["avg_loss"] = sum(self._recent) / len(self._recent)
        self._last_loss = [int(step), loss]
        if (step - 1) % self._stride == 0:
            self._committed.append(self._last_loss)
            if len(self._committed) >= MAX_LOSSES - 1:  # thin to every other point; later steps are kept 2x as rarely
                self._committed = self._committed[::2]
                self._stride *= 2
        self.write()

    def pause_steps(self) -> None:
        """Something that is no training step comes now: the time until the next step is not counted as one's."""
        self._last_step_time = None

    def _losses_out(self) -> list[list[float]]:
        last = self._last_loss
        if last is None:
            return []
        if self._committed and self._committed[-1][0] == last[0]:
            return list(self._committed)
        return [*self._committed, last]  # the last step is always present

    def timed(self, key: str, seconds: float, units: float = 1) -> None:
        """Keep one measurement for `timing`: `seconds` spent on `units` of `key` (render_unit, encode_song or
        held_out_check). It goes into the file with the next write; a value that says nothing (no units, no time) is
        dropped."""
        if units > 0 and seconds > 0:
            self._timed[key].append(seconds / units)

    def _timing_out(self) -> dict[str, float]:
        """The `timing` section as measured so far. Medians: one step with a save in it, or the first sample set (which
        loads the scoring models), does not move them."""
        out = {}
        if len(self._dts) >= MIN_TIMED_STEPS:
            out["micro_batch"] = statistics.median(self._dts) / max(1, self.micro_batches)
        if self._timed["render_unit"]:
            out["render_unit"] = statistics.median(self._timed["render_unit"])
        if self._timed["encode_song"]:
            out["encode_song"] = statistics.fmean(self._timed["encode_song"])
        if self._timed["held_out_check"]:
            out["held_out_check"] = statistics.median(self._timed["held_out_check"])
        return {k: float(f"{v:.4g}") for k, v in out.items() if v > 0}  # 0: too short for the clock, not measured

    def add_sample(self, sample: dict[str, Any]) -> None:
        self.data["samples"].append(sample)
        self.write(force=True)

    def add_samples(self, samples: list[dict[str, Any]]) -> None:
        """Add songs that may belong to an earlier step (a set rendered on another machine arrives late): the list
        stays in step order, songs of one step in the order they came."""
        self.data["samples"] = by_step([*self.data["samples"], *samples])
        self.write(force=True)

    def add_checkpoint(self, path: str | Path) -> None:
        rel = rel_path(self.job_dir, path)
        if rel not in self.data["checkpoints"]:
            self.data["checkpoints"].append(rel)
        self.write(force=True)

    def finish(self, state: str, error: str | None = None) -> None:
        """End the run: `done`, `stopped` or `failed` (with the exception's message)."""
        if state not in FINAL_STATES:
            raise ValueError(f"{state!r} is not a final state")
        self.data["error"] = error
        if state == "done":
            self.data["eta_seconds"] = 0
        else:
            self.data["eta_seconds"] = None
        self.set_state(state)
