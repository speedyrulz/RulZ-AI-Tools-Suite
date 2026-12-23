"""The late taper (automagic_taper, 4.169.0): over the last share of a run the learning rate of a self-tuning optimizer
(Automagic 3 and 5, every Keel) falls along a cosine to automagic_taper_to, so the weights settle. These optimizers
ignore the LR schedule, and their floor (automagic_min_lr) keeps a rate from settling on its own.

The optimizer goes on adapting its rate; the taper only caps it. With w the share left (1 where the taper starts, 0 at
the run's last step) and `end` the final rate, the rate after an update may be at most

    end + (rate before it - end) x w(next) / w(now)

a cosine from the rate the taper found down to `end`. It is taken from the rate at hand, so nothing is stored: a resume,
a run made longer, a race relay and a lookahead pull all go on from the rate they left. A rate the optimizer lowers on
its own stays lower, and one below `end` may rise to it, not past it. Each rate (a vote pool of Automagic 5's, a param
group of Automagic 3's) has its own curve.

`end` below Min lr is allowed: Min lr then comes down on the same curve while the taper lasts. As with the LR
schedules, the last update sits one step short of `end`."""
from __future__ import annotations

import dataclasses
import logging
import math

import torch

from .config import AUTOMAGIC, TrainConfig, effective_optimizer

log = logging.getLogger("rulztrainer")

AUTOMAGIC_MIN_LR_DEFAULT = next(f.default for f in dataclasses.fields(TrainConfig) if f.name == "automagic_min_lr")


def automagic_floor(cfg: TrainConfig, say: bool = True) -> float:
    """The adapted lr's floor for automagic3/5 and keel: automagic_min_lr, a hard floor. Only the default floor
    (2e-5) gives way to a start lr at or under it: it drops to a fifth of the start, so a low start rate (1e-5, the
    Ideogram 4 recipe) can still go down. A floor set to something else holds even at or above the start (the
    optimizer then starts on the floor; 4.164.0: before, it dropped to a fifth of the start too). say: log it."""
    floor = float(cfg.automagic_min_lr)
    if floor >= cfg.learning_rate:
        if floor == AUTOMAGIC_MIN_LR_DEFAULT:
            floor = cfg.learning_rate * 0.2
            if say:
                log.info("automagic_min_lr %g (the default) is not below learning_rate %g: the adapted lr's floor is "
                         "%g (set automagic_min_lr to hold a floor of your own)", cfg.automagic_min_lr,
                         cfg.learning_rate, floor)
        elif say:
            log.info("automagic_min_lr %g is not below learning_rate %g: the adapted lr starts on the floor %g and "
                     "never goes under it", cfg.automagic_min_lr, cfg.learning_rate, floor)
    return floor


def start_step(cfg) -> int | None:
    """The first update of the taper, counted from 0 (as many steps are done by then); None when it is off."""
    share = float(cfg.automagic_taper)
    if share <= 0 or effective_optimizer(cfg)[0] not in AUTOMAGIC:
        return None
    start = max(0, cfg.steps - int(round(min(1.0, share) * cfg.steps)))
    return start if start < cfg.steps else None


def weight(cfg, step: int) -> float:
    """The curve at `step`: 1 up to the taper's start, 0 at the end of the run."""
    start = start_step(cfg)
    if start is None or step <= start:
        return 1.0
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - start) / (cfg.steps - start))))


def due(cfg, step: int) -> bool:
    """Whether the update after `step` done steps belongs to the taper."""
    start = start_step(cfg)
    return start is not None and start <= step < cfg.steps


def end_rate(cfg) -> float:
    """The rate the taper ends on: automagic_taper_to, or Min lr when that is 0."""
    return float(cfg.automagic_taper_to) if cfg.automagic_taper_to > 0 else automagic_floor(cfg, say=False)


def rate_units(optimizer) -> list[tuple[dict, list]]:
    """(param group, its parameters) per adapted rate: Automagic 5's vote pools, the param groups otherwise."""
    pools = getattr(optimizer, "_pools", None)
    return [(g, ps) for g, ps, _, _ in pools] if pools else [(g, g["params"]) for g in optimizer.param_groups]


def rate_mirrors(optimizer, params) -> list[torch.Tensor]:
    """The tensors that hold a unit's rate (one per parameter that has stepped, all equal)."""
    states = (optimizer.state.get(p) for p in params)
    return [st["lr"] for st in states if st and "lr" in st]


def fill_mirrors(mirrors: list, value: torch.Tensor) -> None:
    """Write one rate into a unit's mirrors, in place and without a host sync."""
    by_dev: dict = {}
    for t in mirrors:
        by_dev.setdefault(t.device, []).append(t)
    for dev, ts in by_dev.items():
        torch._foreach_copy_(ts, [value if value.device == dev else value.to(dev)] * len(ts))


def set_floor(cfg, optimizer, step: int) -> None:
    """Min lr as it stands after `step` steps: the run's, or, once a taper that ends below it has begun, on its curve.
    Also in the optimizer's defaults, which a state's load clamps the saved rate to (call it before the load)."""
    floor, end = automagic_floor(cfg, say=False), end_rate(cfg)
    low = min(floor, end + (floor - end) * weight(cfg, step))
    for group in optimizer.param_groups:
        group["min_lr"] = low
    optimizer.defaults["min_lr"] = low


@torch.no_grad()
def before_step(cfg, optimizer, step: int, who: str = "") -> list | None:
    """Called before the update that follows `step` done steps: every rate as it is now (None for one that has no state
    yet), for after_step; None when the taper has not begun. who: a race's "[name] ", for the log."""
    if not due(cfg, step):
        return None
    if step == start_step(cfg):
        log.info("%sLate taper: the learning rate falls from here (step %d) to %.3g at step %d", who, step + 1,
                 end_rate(cfg), cfg.steps)
    set_floor(cfg, optimizer, step + 1)
    held = []
    for _, params in rate_units(optimizer):
        mirrors = rate_mirrors(optimizer, params)
        held.append(mirrors[0].clone() if mirrors else None)
    return held


@torch.no_grad()
def after_step(cfg, optimizer, step: int, held: list) -> None:
    """Called after that update (also when its gradients were not finite and nothing stepped: the curve goes by the run's
    steps): caps every rate for the next one. `step` as given to before_step, `held` what it returned."""
    end, keep = end_rate(cfg), weight(cfg, step + 1) / weight(cfg, step)
    for (group, params), was in zip(rate_units(optimizer), held):
        mirrors = rate_mirrors(optimizer, params)
        if not mirrors:
            continue
        now = mirrors[0]
        if was is None:  # its first step: it started at the group's own rate
            was = now.new_full((), min(max(float(group["lr"]), group["min_lr"]), group["max_lr"]))
        cap = end + (was - end).clamp_(min=0.0) * keep
        fill_mirrors(mirrors, torch.minimum(now, cap.to(now.device)))
