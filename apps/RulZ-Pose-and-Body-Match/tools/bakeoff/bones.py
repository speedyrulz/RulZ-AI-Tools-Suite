"""Stage d: bone-length check. A wrong depth scale shows as lengths that change with the turn."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np

from posematch.contract import CONF_THRESHOLD, JOINT_INDEX, Person

RATIO_LOW, RATIO_HIGH = 0.8, 1.25


def _length(person: Person, a: str, b: str) -> float:
    d = person.joints3d[JOINT_INDEX[a]].astype(np.float64) - person.joints3d[JOINT_INDEX[b]].astype(np.float64)
    return float(np.linalg.norm(d))


def _visible(person: Person, names: Iterable[str]) -> bool:
    return all(person.conf[JOINT_INDEX[n]] >= CONF_THRESHOLD for n in names)


def _ratio_stats(ratios: list[float]) -> dict[str, Any]:
    if not ratios:
        return {"n": 0, "median": None, "share_outside": None}
    arr = np.asarray(ratios)
    outside = float(np.mean((arr < RATIO_LOW) | (arr > RATIO_HIGH)))
    return {"n": len(ratios), "median": float(np.median(arr)), "share_outside": outside}


def bone_length_stats(poses: Iterable[Person]) -> dict[str, Any]:
    """Left/right ratios of upper arm and thigh, and upper arm / shoulder width percentiles.

    `poses` is the most prominent person of every "ok" image. A limb pair is measured only when
    all four of its joints are visible. Ratios far from 1, or an arm / shoulder-width ratio that
    spreads widely, point to a wrong depth scale.
    """
    people = list(poses)
    arm_ratios: list[float] = []
    thigh_ratios: list[float] = []
    arm_over_width: list[float] = []
    arm_joints = ("left_shoulder", "left_elbow", "right_shoulder", "right_elbow")
    leg_joints = ("left_hip", "left_knee", "right_hip", "right_knee")
    for p in people:
        if _visible(p, arm_joints):
            la = _length(p, "left_shoulder", "left_elbow")
            ra = _length(p, "right_shoulder", "right_elbow")
            if ra > 1e-9:
                arm_ratios.append(la / ra)
            width = _length(p, "left_shoulder", "right_shoulder")
            if width > 1e-9:
                arm_over_width.append((la + ra) / 2.0 / width)
        if _visible(p, leg_joints):
            lt = _length(p, "left_hip", "left_knee")
            rt = _length(p, "right_hip", "right_knee")
            if rt > 1e-9:
                thigh_ratios.append(lt / rt)
    if arm_over_width:
        p5, p50, p95 = (float(v) for v in np.percentile(arm_over_width, [5, 50, 95]))
    else:
        p5 = p50 = p95 = None  # type: ignore[assignment]
    return {
        "people": len(people),
        "upper_arm_lr_ratio": _ratio_stats(arm_ratios),
        "thigh_lr_ratio": _ratio_stats(thigh_ratios),
        "upper_arm_over_shoulder_width": {"n": len(arm_over_width), "p5": p5, "p50": p50, "p95": p95},
    }


def bone_table_stats(
    poses: Iterable[Person], table: Mapping[str, tuple[str, str, float]]
) -> dict[str, Any]:
    """3D length over the engine's own table length, per bone of `table` (its order is kept).

    For each bone: `n` people with both joints visible, and the median, 5th and 95th percentile
    of length / expected length. A bone with no such person has n = 0 and None values.
    """
    people = list(poses)
    out: dict[str, Any] = {}
    for name, (a, b, expected) in table.items():
        ratios = [
            _length(p, a, b) / float(expected)
            for p in people
            if _visible(p, (a, b)) and float(expected) > 0.0
        ]
        if ratios:
            p5, p50, p95 = (float(v) for v in np.percentile(ratios, [5, 50, 95]))
            out[name] = {"n": len(ratios), "median": p50, "p5": p5, "p95": p95}
        else:
            out[name] = {"n": 0, "median": None, "p5": None, "p95": None}
    return out
