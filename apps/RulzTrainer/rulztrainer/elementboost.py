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

TOO_SMALL = (f"Element boost is on, but the run trains at {{mp:g}} MP: below {MIN_MP:g} MP a small face is only a patch "
             "or two wide, and boosting it teaches the LoRA pixelation.")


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


def phase(step: int, steps_per_epoch: int, cfg) -> str:
    """"off" (the setting is off), "ended" (past its window), "on" or "normal" (a normal stretch) for the step about
    to run. step: steps completed so far (0 for the first), so the epoch is step // steps_per_epoch."""
    if not cfg.element_boost:
        return "off"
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


def boost_factor(step: int, steps_per_epoch: int, cfg) -> float:
    """The loss weight of the boosted area at this step: element_boost_weight in a boosted stretch, else 1."""
    return float(cfg.element_boost_weight) if phase(step, steps_per_epoch, cfg) == "on" else 1.0


def stretch_steps(steps_per_epoch: int, cfg) -> int:
    """How many steps a stretch lasts (for the log)."""
    spe = max(1, int(steps_per_epoch))
    win = window_steps(spe, cfg)
    if win is None:
        return spe
    return max(1, min(spe, win // (int(cfg.element_boost_until_epochs) or UNSET_EPOCHS)))


def too_small_mp(cfg) -> float | None:
    """The lowest training size in megapixels when it is under MIN_MP (the boost runs early in the run, and a mixed or
    stepped-up run trains its smallest size first), else None."""
    from .config import side_to_mp

    sides = cfg.training_sides()
    low = side_to_mp(min(sides)) if sides else 0.0
    return low if 0 < low < MIN_MP else None


def gains_for(item, rm, cfg, factor: float) -> dict | None:
    """One picture's {region: weight}, or None: not boosted now, a regularisation picture, a side-by-side pair, no parts
    map, or no face found in it."""
    if (factor == 1.0 or getattr(item, "reg", False) or getattr(item, "pair_side", "") or rm is None
            or rm.parts is None or rm.face_cells is None):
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
