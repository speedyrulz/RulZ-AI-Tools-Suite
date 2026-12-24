"""The loss on held-out songs, measured a few times during a run (the Monitor's Held-out loss chart).

The training loss falls while a LoRA memorizes its songs, and it is noisy: every step draws other songs, crops, noise
and timesteps. This one is measured on up to MAX_SONGS songs the run does not train on, with the same crops, noise and
timesteps at every check (the seeds come from the song's path alone), so two points of the curve differ only by what was
learned in between. It is the training loss itself (the loop's micro-batch, without caption dropout), with every
family's own terms in it. Nothing here picks a step or stops a run.

A run trains to the same bits with and without it: every draw comes from generators made here, and the caller measures
inside core.loop.eval_mode, which puts the modes and the global random states back.
"""
from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import logging
import math
import statistics
import time
import traceback
from typing import Any, Callable, Iterable

import numpy as np
import torch

from .core.config import LoopConfig
from .core.loop import _micro_batch_fn

log = logging.getLogger("rulzmusic")

MAX_SONGS = 4
FLOW_DRAWS = 8  # crops, noises and timesteps per song; a next-token loss has no timesteps, so one is enough there
MIN_INTERVAL = 25  # steps between two checks at least, besides those at a save or a sample set
MAX_SHARE = 0.10  # of the run's time: above it every second check still to come is left out
VERSION = 1  # of how it is measured: raise it when a change moves the numbers
NOT_COMPARED = ("hf_cache_dir", "device", "license_accepted")  # model settings that cannot change the loss


def pick(held_out: list[str], earlier: Any) -> list[str]:
    """The songs to measure: those of the run being continued (its state's `held_loss`) while all of them are still held
    out, else the first MAX_SONGS."""
    try:
        before = sorted(earlier["basis"]["songs"])
    except (KeyError, TypeError):
        before = []
    return before if before and set(before) <= set(held_out) else sorted(held_out)[:MAX_SONGS]


def _feed(h: Any, value: Any) -> None:
    if isinstance(value, torch.Tensor):
        h.update(f"{value.dtype}{tuple(value.shape)}".encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(value, dict):
        for k in sorted(value, key=str):
            h.update(f"{k}=".encode())
            _feed(h, value[k])
    elif isinstance(value, (list, tuple)):
        h.update(f"[{len(value)}".encode())
        for v in value:
            _feed(h, v)
    else:
        h.update(repr(value).encode())


def content_hash(item: dict[str, Any]) -> str:
    """What a cached song holds. Not its item_key: that changes with the file's date and folder too."""
    h = hashlib.sha256()
    _feed(h, {k: v for k, v in item.items() if k != "item_key"})
    return h.hexdigest()[:16]


def song_losses(stage: Any, song: str, item: Any, draws: int, cfg: LoopConfig, nets: dict, device: Any) -> list[float]:
    """The loss of one song for each draw, the same draws at every call."""
    cfg = dataclasses.replace(cfg, batch_size=1, caption_dropout=0.0)
    out = []
    for k in range(draws):
        digest = hashlib.sha256(f"{song}\n{k}".encode("utf-8", "surrogatepass")).digest()
        seed = int.from_bytes(digest[:8], "big") >> 1
        micro_batch = _micro_batch_fn(stage, [item], cfg, nets, device, torch.Generator().manual_seed(seed),
                                      np.random.default_rng(seed))
        out.append(float(micro_batch().detach()))
    return out


class HeldOutLoss:
    """The curve of one run. `items`: {song: cached item}. `every`: the steps between saves, `sets_every`: between
    sample sets, where a check is made too (0: none). `earlier`: the `held_loss` of the state of the run being continued
    (`continued`), whose points are kept when they were measured the same way on the same songs."""

    def __init__(self, stage: Any, items: dict[str, Any], cfg: LoopConfig, nets: dict, device: Any, *, family: str,
                 model: dict | None, every: Iterable[int] = (), sets_every: int = 0, continued: bool = False,
                 earlier: Any = None, should_stop: Callable[[], bool] = lambda: False,
                 clock: Callable[[], float] = time.perf_counter):
        self.stage, self.items, self.cfg, self.nets, self.device = stage, items, cfg, nets, device
        self.should_stop, self.clock = should_stop, clock
        self.draws = FLOW_DRAWS if stage.objective == "flow" else 1
        basis = {"version": VERSION, "draws": self.draws, "family": family,
                 "model": {k: v for k, v in (model or {}).items() if v is not None and k not in NOT_COMPARED},
                 "timesteps": [cfg.timestep_mode, cfg.timestep_mean, cfg.timestep_std, cfg.timestep_shift],
                 "ema_decay": cfg.ema_decay,  # decides which weights are measured: the average or the raw ones
                 "songs": {song: content_hash(item) for song, item in items.items()}}
        self.basis = json.loads(json.dumps(basis, default=str))  # as the state file gives it back
        self.points: list[dict] = []  # {"step", "songs": {song: [loss of each draw]}}
        self.note = ""
        if continued:
            self._keep(earlier)
        self.every = sorted({n for n in (max(MIN_INTERVAL, cfg.steps // 20), *every, sets_every, cfg.steps)
                             if n > 0})
        steps = {0, *(s for n in self.every for s in range(n, cfg.steps + 1, n))}
        self.due = sorted(steps - {p["step"] for p in self.points})  # the steps still to be measured at
        self.planned = list(self.due)  # all of them, also those _limit leaves out
        self.sets = {*(range(sets_every, cfg.steps, sets_every) if sets_every > 0 else ()), cfg.steps}
        self.set_seconds = 0.0  # what the latest sample set took (0: none yet)
        self.seconds: list[float] = []  # of each check of this run
        self.begin(0)

    def _keep(self, earlier: Any) -> None:
        """Take over the points of the run being continued, or say why the curve starts again."""
        try:
            points = [{"step": int(p["step"]), "songs": dict(p["songs"])} for p in earlier["points"]]
            readable = bool(points) and all(math.isfinite(self.loss(p)) for p in points)
        except (AttributeError, KeyError, TypeError, ValueError):  # no curve there, or not one written by this app
            readable = False
        if not readable:
            self.note = "The run this one continues has no held-out loss, so the curve starts with this run."
        elif earlier.get("basis") != self.basis:
            self.note = ("The held-out songs, their content or the settings are not those of the run this one "
                         "continues, so the curve starts again with this run.")
        else:
            self.points = points
        if self.note:
            log.info("held-out loss: %s", self.note)

    def begin(self, step: int) -> None:
        """Training starts after `step`: what the checks take is compared with the time from here on. `step` itself can
        still be due: a Stop at a check's step ends the run before that check."""
        self.first, self.began, self.spent, self.in_sets = step, self.clock(), 0.0, 0.0
        self.due = [s for s in self.due if s >= step]

    def set_took(self, seconds: float) -> None:
        """A sample set took this long here: the sets still to come count toward the length of the run."""
        self.set_seconds = seconds
        self.in_sets += seconds

    def measure(self, step: int) -> float | None:
        """Measure at `step`, with the nets in eval mode under no_grad. Returns the seconds it took, None when there is
        no new point (a stop, a loss that is not finite, an error). An error turns the measurement off for good."""
        started = self.clock()
        songs, error = {}, None
        try:
            for song, item in self.items.items():
                if self.should_stop():
                    return None
                songs[song] = song_losses(self.stage, song, item, self.draws, self.cfg, self.nets, self.device)
        except Exception:  # noqa: BLE001 - out of memory included: the training goes on without the curve
            error = traceback.format_exc()
        if error is not None:  # outside the except block: the exception holds on to the forward's tensors
            self.due = []
            self.note = f"The measurement failed at step {step} and is off for the rest of the run (the log says why)."
            log.warning("held-out loss at step %d failed; it is off for the rest of the run:\n%s", step, error)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None
        self.due.remove(step)
        seconds = self.clock() - started
        self.seconds.append(seconds)
        self.spent += seconds
        point = {"step": step, "songs": songs}
        if math.isfinite(self.loss(point)):
            self.points = sorted([*self.points, point], key=lambda p: p["step"])
            log.info("held-out loss at step %d: %.4f (%d song(s), %.1f s)", step, self.loss(point), len(songs), seconds)
        else:
            log.warning("held-out loss at step %d is not finite: the curve has no point there", step)
        self._limit(step)
        return seconds

    def _limit(self, step: int) -> None:
        """Leave out every second check still to come when, at the present pace, the checks would take more than
        MAX_SHARE of the run; at a later check again. All of them come back when the run turns out to be long enough for
        the whole plan. The songs and draws stay, so the points still compare; the last step is always kept."""
        done = step - self.first
        if done <= 0 or not self.due:
            return
        training = (self.clock() - self.began - self.spent - self.in_sets) / done * (self.cfg.steps - self.first)
        others = training + self.in_sets + self.set_seconds * sum(s > step for s in self.sets)

        def share(checks: int, spent: float) -> float:
            seconds = spent + self.seconds[-1] * checks
            return seconds / max(seconds + others, 1e-9)

        left = [s for s in self.planned if s > step]
        now = share(len(self.due), self.spent)
        if now > MAX_SHARE and len(self.due) > 1:
            self.due = self.due[::-2][::-1]
            log.info("held-out loss: the checks would take %.0f%% of the run, so every second one is left out (%d still "
                     "to come)", 100 * now, len(self.due))
        elif len(self.due) < len(left) and max(share(len(left), self.spent), share(
                sum(s > self.first for s in self.planned), 0.0)) <= MAX_SHARE:
            self.due = left
            log.info("held-out loss: the run is long enough for all the checks after all (%d still to come)", len(left))

    @staticmethod
    def loss(point: dict) -> float:
        """One point's loss: every song counts the same."""
        return statistics.fmean(statistics.fmean(values) for values in point["songs"].values())

    def state(self) -> dict[str, Any]:
        """What probes_state.json keeps: every draw, so that a continued run can go on with the curve."""
        return {"basis": self.basis, "points": self.points}

    def shown(self) -> dict[str, Any]:
        """What status.json shows (`held_loss`)."""
        return {"songs": list(self.items), "points": [[p["step"], round(self.loss(p), 6)] for p in self.points],
                **({"note": self.note} if self.note else {})}
