"""Scoring of a query person against a reference person (docs/scoring.md sections 2 to 9, 11)."""

from __future__ import annotations

import dataclasses
import math
from typing import Callable

import numpy as np

from posematch.contract import (
    JOINT_INDEX,
    LIMB_NAMES,
    LimbScore,
    PairScore,
    Person,
    ScoreWeights,
    mirror_joints3d,
)

from . import params
from .params import MIN_SEGMENT
from .facing import front_back_fails
from .frame import FULL, UPPER, TorsoFrame, torso_frame, unit, visible_mask

_J = JOINT_INDEX
_SEGMENTS: dict[str, tuple[str, str]] = {
    "left_upper_arm": ("left_shoulder", "left_elbow"),
    "right_upper_arm": ("right_shoulder", "right_elbow"),
    "left_forearm": ("left_elbow", "left_wrist"),
    "right_forearm": ("right_elbow", "right_wrist"),
    "left_thigh": ("left_hip", "left_knee"),
    "right_thigh": ("right_hip", "right_knee"),
    "left_shin": ("left_knee", "left_ankle"),
    "right_shin": ("right_knee", "right_ankle"),
}
_SHOULDERS = ("left_shoulder", "right_shoulder")
_HIPS = ("left_hip", "right_hip")
_EARS = ("left_ear", "right_ear")

# angle_fn(limb, q_joints, r_joints, head_mode) -> degrees, or None when not comparable.
AngleFn = Callable[[str, np.ndarray, np.ndarray, str | None], "float | None"]


# --------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------


def _check_weights(w: ScoreWeights) -> None:
    """Raise ValueError for negative, non-finite or all-zero weights or an unknown combine."""
    if not math.isfinite(w.pose + w.facing):  # also when either is NaN or infinite
        raise ValueError("score weights must be finite numbers of a sensible size")
    if not (w.pose >= 0.0 and w.facing >= 0.0):
        raise ValueError("score weights must not be negative")
    if w.pose + w.facing <= 0.0:
        raise ValueError("score weights must not both be zero")
    if w.combine not in ("average", "product"):
        raise ValueError(f"unknown combine rule {w.combine!r}")


def _total(pose: float, facing: float, w: ScoreWeights) -> float:
    a = w.pose / (w.pose + w.facing)
    b = 1.0 - a
    if w.combine == "average":
        return a * pose + b * facing
    return 100.0 * (pose / 100.0) ** a * (facing / 100.0) ** b


def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Angle in degrees, 0 to 180, between two vectors."""
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))))


def _angle_between_2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(abs(a[0] * b[1] - a[1] * b[0]), np.dot(a, b))))


def _limb_score(angle: float) -> float:
    return 100.0 * max(0.0, 1.0 - angle / params.LIMB_CUTOFF_DEG)


def _not_enough_body() -> PairScore:
    limbs = tuple(LimbScore(n, False, None, None, 0.0) for n in LIMB_NAMES)
    return PairScore("not_enough_body", None, None, None, False, None, limbs, 0, False)


def _head_mode(vis_q: np.ndarray, vis_r: np.ndarray) -> str | None:
    """`ears` when both ears are visible in both people, else `nose`, else None."""
    if all(v[_J[n]] for v in (vis_q, vis_r) for n in _EARS):
        return "ears"
    if vis_q[_J["nose"]] and vis_r[_J["nose"]]:
        return "nose"
    return None


def _limb_joints(limb: str, head_mode: str | None, torso_mode: str | None) -> tuple[str, ...] | None:
    """Names of the joints a limb reads, or None when the limb cannot exist in this pair."""
    if limb in _SEGMENTS:
        return _SEGMENTS[limb]
    if limb == "head":
        if head_mode == "ears":
            return _SHOULDERS + _EARS
        if head_mode == "nose":
            return _SHOULDERS + ("nose",)
        return None
    if limb == "torso_twist":
        return _SHOULDERS + _HIPS if torso_mode == FULL else None
    raise ValueError(limb)


def _segment(joints: np.ndarray, limb: str, head_mode: str | None) -> tuple[np.ndarray, np.ndarray]:
    """Start and end point of a segment limb or the head."""
    if limb == "head":
        neck = (joints[_J["left_shoulder"]] + joints[_J["right_shoulder"]]) / 2.0
        if head_mode == "ears":
            top = (joints[_J["left_ear"]] + joints[_J["right_ear"]]) / 2.0
        else:
            top = joints[_J["nose"]]
        return neck, top
    a, b = _SEGMENTS[limb]
    return joints[_J[a]], joints[_J[b]]


def _compare_limbs(
    qj: np.ndarray,
    qc: np.ndarray,
    rj: np.ndarray,
    rc: np.ndarray,
    vis_q: np.ndarray,
    vis_r: np.ndarray,
    torso_mode: str | None,
    head_mode: str | None,
    angle_fn: AngleFn,
) -> tuple[LimbScore, ...]:
    """Compare all ten limbs of the pair and return their scores in LIMB_NAMES order."""
    out: list[LimbScore] = []
    for limb in LIMB_NAMES:
        names = _limb_joints(limb, head_mode, torso_mode)
        angle: float | None = None
        weight = 0.0
        if names is not None:
            idx = [_J[n] for n in names]
            if all(vis_q[i] and vis_r[i] for i in idx):
                angle = angle_fn(limb, qj, rj, head_mode)
                if angle is not None:
                    base = params.HEAD_WEIGHT if limb == "head" else 1.0
                    weight = base * float(min(qc[idx].min(), rc[idx].min()))
        if angle is None:
            out.append(LimbScore(limb, False, None, None, 0.0))
        else:
            out.append(LimbScore(limb, True, angle, _limb_score(angle), weight))
    return tuple(out)


def _pose_score(limbs: tuple[LimbScore, ...]) -> float | None:
    """Weighted mean of the compared limbs, or None when too few were compared."""
    used = [l for l in limbs if l.compared]
    if len(used) < params.MIN_LIMBS:
        return None
    wsum = sum(l.weight for l in used)
    return float(sum(l.weight * l.score for l in used) / wsum)  # type: ignore[operator]


# --------------------------------------------------------------------------------------------
# 3D scoring
# --------------------------------------------------------------------------------------------


def _twist_deg(frame: TorsoFrame) -> float | None:
    """Signed angle from the hip line to the shoulder line about `up`, or None if degenerate."""
    assert frame.h is not None
    s_p = unit(frame.s - np.dot(frame.s, frame.up) * frame.up)
    h_p = unit(frame.h - np.dot(frame.h, frame.up) * frame.up)
    if s_p is None or h_p is None:
        return None
    return float(np.degrees(np.arctan2(np.dot(np.cross(h_p, s_p), frame.up), np.dot(h_p, s_p))))


def _score_3d_once(
    qj: np.ndarray,
    qc: np.ndarray,
    rj: np.ndarray,
    rc: np.ndarray,
    w: ScoreWeights,
    has_joint_conf: bool = True,
) -> PairScore:
    """Score one query/reference pair of raw arrays, without mirroring."""
    vis_q, vis_r = visible_mask(qj, qc), visible_mask(rj, rc)
    sh = [_J[n] for n in _SHOULDERS]
    hp = [_J[n] for n in _HIPS]
    if not all(v[sh].all() for v in (vis_q, vis_r)):
        return _not_enough_body()
    mode = FULL if all(v[hp].all() for v in (vis_q, vis_r)) else UPPER
    fq, fr = torso_frame(qj, vis_q, mode), torso_frame(rj, vis_r, mode)
    if fq is None or fr is None:
        return _not_enough_body()

    def angle_fn(limb: str, a: np.ndarray, b: np.ndarray, head_mode: str | None) -> float | None:
        if limb == "torso_twist":
            ta, tb = _twist_deg(fq), _twist_deg(fr)
            if ta is None or tb is None:
                return None
            d = abs(ta - tb) % 360.0
            return 360.0 - d if d > 180.0 else d
        da = unit(np.subtract(*_segment(a, limb, head_mode)[::-1]), MIN_SEGMENT)
        db = unit(np.subtract(*_segment(b, limb, head_mode)[::-1]), MIN_SEGMENT)
        if da is None or db is None:
            return None
        return _angle_between(fq.matrix.T @ da, fr.matrix.T @ db)

    limbs = _compare_limbs(qj, qc, rj, rc, vis_q, vis_r, mode, _head_mode(vis_q, vis_r), angle_fn)
    pose = _pose_score(limbs)
    if pose is None:
        return _not_enough_body()
    r_rel = fq.matrix.T @ fr.matrix
    cos = np.clip((np.trace(r_rel) - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.degrees(np.arccos(cos)))
    facing = 100.0 * max(0.0, 1.0 - angle / params.FACING_CUTOFF_DEG)
    uncertain = front_back_fails(fq, qc, has_joint_conf) or front_back_fails(fr, rc, has_joint_conf)
    return PairScore(
        status="ok",
        total=_total(pose, facing, w),
        pose=pose,
        facing=facing,
        mirrored=False,
        facing_angle_deg=angle,
        limbs=limbs,
        limbs_compared=sum(l.compared for l in limbs),
        facing_uncertain=uncertain,
    )


def _with_mirror(
    once: Callable[[np.ndarray, np.ndarray], PairScore],
    ref: Person,
    allow_mirror: bool,
) -> PairScore:
    """Run `once` on the reference as given and, if allowed, mirrored; pick per section 7."""
    normal = once(np.asarray(ref.joints3d, dtype=np.float64), np.asarray(ref.conf))
    if not allow_mirror:
        return normal
    mj, mc = mirror_joints3d(np.asarray(ref.joints3d, dtype=np.float64), np.asarray(ref.conf))
    mirrored = once(mj, mc)
    if mirrored.status == "ok" and (
        normal.status != "ok" or mirrored.total > normal.total + params.MIRROR_MARGIN  # type: ignore[operator]
    ):
        return dataclasses.replace(mirrored, mirrored=True)
    return normal


def score_pair(
    query: Person,
    ref: Person,
    weights: ScoreWeights = ScoreWeights(),
    allow_mirror: bool = True,
    *,
    has_joint_conf: bool = True,
) -> PairScore:
    """Score how closely `ref` matches `query` in body pose and facing direction (3D).

    `has_joint_conf` is False for an engine without per-joint confidence; the front/back check
    is then not run. One flag for the pair: both come from the same engine.
    """
    _check_weights(weights)
    qj = np.asarray(query.joints3d, dtype=np.float64)
    qc = np.asarray(query.conf)
    return _with_mirror(
        lambda rj, rc: _score_3d_once(qj, qc, rj, rc, weights, has_joint_conf), ref, allow_mirror
    )


# --------------------------------------------------------------------------------------------
# 2D baseline
# --------------------------------------------------------------------------------------------


def _score_2d_once(qj: np.ndarray, qc: np.ndarray, rj: np.ndarray, rc: np.ndarray) -> PairScore:
    """The flat baseline for one pair of raw arrays, without mirroring."""
    vis_q, vis_r = visible_mask(qj, qc), visible_mask(rj, rc)
    sh = [_J[n] for n in _SHOULDERS]
    if not all(v[sh].all() for v in (vis_q, vis_r)):
        return _not_enough_body()

    def angle_fn(limb: str, a: np.ndarray, b: np.ndarray, head_mode: str | None) -> float | None:
        da = unit(np.subtract(*_segment(a, limb, head_mode)[::-1])[:2], MIN_SEGMENT)
        db = unit(np.subtract(*_segment(b, limb, head_mode)[::-1])[:2], MIN_SEGMENT)
        if da is None or db is None:
            return None
        return _angle_between_2d(da, db)

    limbs = _compare_limbs(qj, qc, rj, rc, vis_q, vis_r, None, _head_mode(vis_q, vis_r), angle_fn)
    pose = _pose_score(limbs)
    if pose is None:
        return _not_enough_body()
    return PairScore(
        status="ok",
        total=pose,
        pose=pose,
        facing=None,
        mirrored=False,
        facing_angle_deg=None,
        limbs=limbs,
        limbs_compared=sum(l.compared for l in limbs),
        facing_uncertain=False,
    )


def score_pair_2d(
    query: Person,
    ref: Person,
    weights: ScoreWeights = ScoreWeights(),
    allow_mirror: bool = True,
) -> PairScore:
    """The flat baseline: limb directions in the image plane only (x and y), no facing.

    `weights` is accepted for symmetry with `score_pair` and not used.
    """
    qj = np.asarray(query.joints3d, dtype=np.float64)
    qc = np.asarray(query.conf)
    return _with_mirror(lambda rj, rc: _score_2d_once(qj, qc, rj, rc), ref, allow_mirror)
