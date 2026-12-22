"""Copied from RulZ Music Trainer 0.12.0 rulzmusic/status.py (states and logger adapted for the LLM trainer).

The run's status file: `<job dir>/status.json`, written by the trainer and read by the WebUI (version 1).

The file is replaced whole (temporary file, then os.replace), so a reader sees the old or the new status, never half.
During training it is written at most once a second; a state change and the end always write.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable

STATUS_NAME = "status.json"
STOP_NAME = "STOP"
VERSION = 1
STATES = ("starting", "preparing", "downloading", "loading", "calibrating", "training", "evaluating", "exporting",
          "done", "stopped", "failed")
FINAL_STATES = ("done", "stopped", "failed")
MAX_LOSSES = 2000  # the losses list stays under this many entries
AVERAGE_OVER = 20  # avg_loss and the ETA use the last 20 steps
MIN_INTERVAL = 1.0  # seconds between throttled writes
REPLACE_TRIES = 6  # on Windows a reader can briefly lock the file

log = logging.getLogger("rulzllm")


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


def stop_requested(job_dir: str | Path) -> bool:
    """True once the WebUI has put a `STOP` file into the run folder."""
    return (Path(job_dir) / STOP_NAME).exists()


def _peak_vram_gb() -> float | None:
    """Peak CUDA memory allocated by this process in GB on its fullest card (every card this process sees: a run on
    two cards reports the higher of the two; the trainer's status rows `cards` have each card's own), or None when
    CUDA is not in use. (These are the caching allocator's own counters: a card this process never used reads 0.)"""
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            peak = max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count()))
            return round(peak / 1024 ** 3, 2)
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
    `vram` can be replaced (tests).
    """

    def __init__(self, job_dir: str | Path, job: str, steps: int, *, clock: Callable[[], float] = time.time,
                 vram: Callable[[], float | None] = _peak_vram_gb, min_interval: float = MIN_INTERVAL) -> None:
        self.job_dir = Path(job_dir)
        self.job_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.job_dir / STATUS_NAME
        self._clock, self._vram, self._min_interval = clock, vram, min_interval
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
        self._dts: deque[float] = deque(maxlen=AVERAGE_OVER)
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
        payload = json.dumps(self.data, ensure_ascii=False).encode("utf-8")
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

    def step(self, step: int, loss: float, lr: float, seconds: float | None = None) -> None:
        """One optimizer step finished (1-based). Updates loss, average, ETA and the thinned history; throttled.
        `seconds` is the step's own measured time; without it the time since the step before counts, which a pause
        in between (held-out loss, probes) breaks: with one after every step there would never be an ETA."""
        now = self._clock()
        if seconds is not None:
            if seconds > 0:
                self._dts.append(float(seconds))
        elif self._last_step_time is not None:
            self._dts.append(max(0.0, now - self._last_step_time))
        self._last_step_time = now
        self._recent.append(float(loss))
        d = self.data
        d["step"], d["loss"], d["lr"] = int(step), float(loss), float(lr)
        d["avg_loss"] = sum(self._recent) / len(self._recent)
        d["eta_seconds"] = (round(sum(self._dts) / len(self._dts) * max(0, d["steps"] - step))
                            if self._dts else None)
        self._last_loss = [int(step), float(loss)]
        if (step - 1) % self._stride == 0:
            self._committed.append(self._last_loss)
            if len(self._committed) >= MAX_LOSSES - 1:  # thin to every other point; later steps are kept 2x as rarely
                self._committed = self._committed[::2]
                self._stride *= 2
        self.write()

    def set_history(self, losses: list, lr: float) -> None:
        """Replace the loss history with `losses` ([step, loss] rows), as a resume continues it. The replayed steps
        took no time: they must not count into the ETA."""
        self._committed, self._stride, self._last_loss = [], 1, None
        self._recent.clear()
        for s, loss in losses:
            self.step(int(s), float(loss), float(lr))
        self._dts.clear()
        self._last_step_time = None
        self.data["eta_seconds"] = None

    def _losses_out(self) -> list[list[float]]:
        last = self._last_loss
        if last is None:
            return []
        if self._committed and self._committed[-1][0] == last[0]:
            return list(self._committed)
        return [*self._committed, last]  # the last step is always present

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
