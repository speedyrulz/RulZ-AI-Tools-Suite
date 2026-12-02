"""Element boost (after Fizgig's "Element boost", families/launch.py FACE_BOOST and families/train.py `_loss_mask`):
the face and hair count `element_boost_weight` times as much in the loss, in boosted stretches that alternate with
normal ones, for the first part of the run only. Off by default.

What differs from Fizgig: it boosts the largest detected face's soft oval ("head" is that oval grown over the hair); this
boosts the parts parser's classes (face skin, hair, body skin: regionwatch.CHANNELS) of every person in the picture. The
weight map is Fizgig's too: 1 + (weight - 1) * area, scaled to mean 1 per picture (regionwatch.weight_maps), so a picture
counts the same however little of it is boosted. A regularisation picture, a picture without a detected face and a
side-by-side pair get no boost. The schedule is a pure function of the completed steps, so a resumed run continues it."""
from __future__ import annotations

from . import regionwatch

DEFAULT_WEIGHT = 9.0  # Fizgig FACE_BOOST
AREAS = ("face", "hair", "skin")  # what can be boosted (regionwatch.REGIONS that belong to the person)
DEFAULT_AREAS = "face,hair"  # Fizgig's default, "Face and hair"
MIN_MP = 0.75  # Fizgig BOOST_MIN_MP: under this a small face is a patch or two wide and boosting teaches pixelation
UNSET_EPOCHS = 12  # Fizgig: a window with no epoch limit still splits into 12 equal stretches

TOO_SMALL = (f"Element boost is on, but no training size reaches {MIN_MP:g} MP (the largest is {{mp:g}} MP): it only "
             "boosts pictures trained at that size or more, because below it a small face is a patch or two wide and "
             "boosting it teaches the LoRA pixelation. So it will never act in this run.")


def parse_areas(spec: str) -> tuple[str, ...]:
    """element_boost_areas ("face,hair") as names in a fixed order. Raises ValueError with what to change."""
    names = [n.strip().lower() for n in str(spec or "").replace(";", ",").split(",") if n.strip()]
    bad = [n for n in names if n not in AREAS]
    if not names or bad:
        raise ValueError(f"element_boost_areas must list one or more of {', '.join(AREAS)}, got {spec!r}")
    return tuple(a for a in AREAS if a in names)


def window_steps(steps_per_epoch: int, cfg) -> int | None:
    """The boost ends at this completed-step count: epoch `until_epochs` or step `until_steps`, whichever comes
    first (a limit of 0 is none); None when it has no end."""
    spe = max(1, int(steps_per_epoch))
    limits = [x for x in (int(cfg.element_boost_until_epochs) * spe, int(cfg.element_boost_until_steps)) if x > 0]
    return min(limits) if limits else None


def phase(step: int, steps_per_epoch: int, cfg, per_step: int = 1) -> str:
    """"off" (the setting is off), "ended" (past its window), "on" or "normal" (a normal stretch) for the step about
    to run. step: optimizer steps completed so far (0 for the first). Fizgig counts one step per batch (global_step,
    0-based while the batch's loss is made, `steps_per_epoch = len(loader)`, train.py:3377 / 1549), not per optimizer
    update, so the schedule runs in batches: per_step is the batches in one optimizer step here (gradient accumulation
    x model copies), and the step's first batch is the one counted. With 1 (the default) the two are the same."""
    if not cfg.element_boost:
        return "off"
    per_step = max(1, int(per_step))
    step, steps_per_epoch = step * per_step, steps_per_epoch * per_step
    spe = max(1, int(steps_per_epoch))
    win = window_steps(spe, cfg)
    if win is not None and step >= win:
        return "ended"
    on_n, off_n = max(1, int(cfg.element_boost_cycle_on)), max(0, int(cfg.element_boost_cycle_off))
    if off_n == 0:
        return "on"
    if win is not None:  # in a window the stretches are steps: the window cut into `until_epochs` (12 if none) blocks,
        unit = max(1, min(spe, win // (int(cfg.element_boost_until_epochs) or UNSET_EPOCHS)))  # an epoch at most
    else:  # no window: a stretch is an epoch
        unit = spe
    return "on" if (step // unit) % (on_n + off_n) < on_n else "normal"


def boost_factor(step: int, steps_per_epoch: int, cfg, per_step: int = 1) -> float:
    """The loss weight of the boosted area at this step: element_boost_weight in a boosted stretch, else 1."""
    return float(cfg.element_boost_weight) if phase(step, steps_per_epoch, cfg, per_step) == "on" else 1.0


def stretch_steps(steps_per_epoch: int, cfg, per_step: int = 1) -> int:
    """How many batches a stretch lasts (for the log; see phase for per_step)."""
    spe = max(1, int(steps_per_epoch)) * max(1, int(per_step))
    win = window_steps(spe, cfg)
    if win is None:
        return spe
    return max(1, min(spe, win // (int(cfg.element_boost_until_epochs) or UNSET_EPOCHS)))


def side_mp(side: int) -> float:
    """A training size (square-equivalent side) in megapixels as the settings give it (1 MP = 1024 x 1024)."""
    from .config import side_to_mp

    return side_to_mp(int(side))


def too_small_mp(cfg) -> float | None:
    """The largest training size in megapixels when even that is under MIN_MP (the boost then never acts: it only
    boosts pictures of a size of MIN_MP or more), else None."""
    sides = cfg.training_sides()
    top = side_mp(max(sides)) if sides else 0.0
    return top if 0 < top < MIN_MP else None


def item_big_enough(item) -> bool:
    """The picture trains at MIN_MP or more (its bucket's size: item.side, else its bucket's area). Fizgig boosts
    only the main-size bucket and not at all below MIN_MP."""
    side = int(getattr(item, "side", 0) or 0)
    if not side:
        side = round(((getattr(item, "width", 0) or 0) * (getattr(item, "height", 0) or 0)) ** 0.5)
    return side > 0 and side_mp(side) >= MIN_MP


def gains_for(item, rm, cfg, factor: float) -> dict | None:
    """One picture's {region: weight}, or None: not boosted now, a regularisation picture, a side-by-side pair, no parts
    map, or no face found in it."""
    if (factor == 1.0 or getattr(item, "reg", False) or getattr(item, "pair_side", "") or rm is None
            or rm.parts is None or rm.face_cells is None or not item_big_enough(item)):
        return None
    return {a: factor for a in parse_areas(cfg.element_boost_areas)}


def weight_map(batch, regions, cfg, factor: float, like):
    """The batch's boost weights [B, 1, h, w], mean 1 per picture and 1 where a picture gets no boost, on like's device
    and type; None when no picture of it is boosted (the loss is then left alone)."""
    if regions is None or factor == 1.0:
        return None
    gains = [gains_for(it, rm, cfg, factor) for it, rm in zip(batch, regions.meta)]
    if not any(gains):
        return None
    return regionwatch.weight_maps([rm.parts for rm in regions.meta], gains, like)


def apply(sq, batch, regions, cfg, step: int, steps_per_epoch: int, per_step: int = 1):
    """The trainer's loss branch: `sq` (the per-cell squared error [B, C, h, w]) times this step's boost map, or `sq`
    itself when there is none (off, a normal stretch or the end, no region maps, no picture to boost)."""
    if not cfg.element_boost or regions is None:
        return sq
    boost = weight_map(batch, regions, cfg, boost_factor(step, steps_per_epoch, cfg, per_step), sq)
    return sq if boost is None else sq * boost
