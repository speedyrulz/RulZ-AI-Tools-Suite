"""Scoring one query person against many references at once, on numpy arrays.

A second implementation of the rules of docs/scoring.md (sections 2 to 10) for many references
at once; the ranking uses it. `score_pair` and `facing_of` remain the reference implementation.
docs/scoring.md section 13 says how the two are kept equal: tests/test_scoring_batch.py.

How this module stays equal to the reference (within the equivalence test's tolerances):

* It follows pair.py, frame.py and facing.py step by step, with one (M,) array per vector
  component and one row per reference.
* The query's own values (its torso frame in each mode, its limb directions in that frame, its
  torso twist) are computed once, with the reference functions themselves.
* Every operation on the references is element-wise and written out component by component in
  the order numpy uses for the reference's 3-vectors: `np.dot`, `np.linalg.norm` and each row of
  `matrix @ vector` add the three products left to right, starting from 0.0, and `np.cross` is
  `a1*b2 - a2*b1` and so on. There is no `@`, `np.dot`, `einsum` or sum over the batch axis, so
  a reference's result does not depend on its place in the batch or on the other references.
* The facing angle's trace of `R_query.T @ R_ref` is the sum of three plain dot products of the
  frames' columns. score_pair hands that 3x3 product to BLAS, whose kernel may round each
  product and sum differently (for example with fused multiply-adds), so the facing angle can
  differ in its last bits; the equivalence test's tolerances allow that.
* Two places follow Python's own float semantics, which do not depend on the numpy or BLAS
  build:
  - The pose score: Python's built-in `sum` of floats is compensated (Neumaier) since Python
    3.12. `_py_sum` does the same on each row.
  - The `product` combine rule uses Python's `**` (numpy's `power` takes a square root for an
    exponent of 0.5, which can round differently).
* Confidences are compared with the thresholds in their own dtype, as score_pair does (float32
  for saved and engine people), and limb weights take the minimum of the original values.
* Python's `max(0.0, x)` in the limb and facing scores is `np.fmax`, which also gives 0.0 for a
  NaN `x` (`np.maximum` would give NaN).

The tuned numbers are read from `params` at call time, so patching `params` affects this module
as it affects score_pair.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from posematch.contract import (
    JOINT_INDEX,
    LIMB_NAMES,
    NUM_JOINTS,
    SWAP_INDEX,
    Facing,
    LimbScore,
    PairScore,
    Person,
    ScoreWeights,
)

from . import params
from .facing import facing_label
from .frame import FULL, UPPER, TorsoFrame, torso_frame, unit, visible_mask
from .pair import _SEGMENTS, _check_weights, _not_enough_body, _segment, _twist_deg
from .params import MIN_NORM, MIN_SEGMENT

_J = JOINT_INDEX
_LS, _RS = _J["left_shoulder"], _J["right_shoulder"]
_LH, _RH = _J["left_hip"], _J["right_hip"]
_LE, _RE = _J["left_ear"], _J["right_ear"]
_NOSE = _J["nose"]
_FACE = [_J[n] for n in ("nose", "left_eye", "right_eye")]
_SEGMENT_LIMBS = tuple(n for n in LIMB_NAMES if n in _SEGMENTS)  # the eight, in LIMB_NAMES order
_HEAD_K = LIMB_NAMES.index("head")
_TWIST_K = LIMB_NAMES.index("torso_twist")
# The joints each limb reads (pair._limb_joints), for the limb weights.
_LIMB_JOINTS: dict[str, list[int]] = {
    **{n: [_J[a], _J[b]] for n, (a, b) in _SEGMENTS.items()},
    "head:ears": [_LS, _RS, _LE, _RE],
    "head:nose": [_LS, _RS, _NOSE],
    "torso_twist": [_LS, _RS, _LH, _RH],
}
_LIMB_ROWS = ("limb_compared", "limb_angle", "limb_score", "limb_weight")  # one column per limb
_CHUNK = 8192  # references worked on at a time: the working arrays are many times their size
_NAN3 = (np.nan, np.nan, np.nan)

Vec = tuple  # (x, y, z): three (M,) float64 arrays, or three floats for a query value


# --------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BatchScores:
    """The scores of N references against one query, as arrays of length N.

    ok                 True where score_pair's status is "ok".
    total, pose,       float64; NaN where not ok.
    facing,
    facing_angle_deg
    mirrored           bool; True where the mirrored reference was chosen (section 7).
    limbs_compared     int; 0 where not ok.
    facing_uncertain   bool; False where not ok.
    limb_compared      (N, 10) bool, in LIMB_NAMES order.
    limb_angle,        (N, 10) float64; NaN where the limb was not compared.
    limb_score
    limb_weight        (N, 10) float64; 0.0 where the limb was not compared.

    The four limb arrays are None when the comparison was made with `limbs=False`.
    """

    ok: np.ndarray
    total: np.ndarray
    pose: np.ndarray
    facing: np.ndarray
    facing_angle_deg: np.ndarray
    mirrored: np.ndarray
    limbs_compared: np.ndarray
    facing_uncertain: np.ndarray
    limb_compared: np.ndarray | None = None
    limb_angle: np.ndarray | None = None
    limb_score: np.ndarray | None = None
    limb_weight: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.ok.shape[0])

    def pair_score(self, i: int) -> PairScore:
        """The `PairScore` that score_pair returns for reference `i`, in plain Python types.
        ValueError when the comparison left the limbs out."""
        if self.limb_compared is None:
            raise ValueError("these scores were made without the limbs")
        if not self.ok[i]:
            return _not_enough_body()
        limbs = []
        for k, name in enumerate(LIMB_NAMES):
            if self.limb_compared[i, k]:
                limbs.append(LimbScore(
                    name, True, float(self.limb_angle[i, k]), float(self.limb_score[i, k]),
                    float(self.limb_weight[i, k]),
                ))
            else:
                limbs.append(LimbScore(name, False, None, None, 0.0))
        return PairScore(
            status="ok",
            total=float(self.total[i]),
            pose=float(self.pose[i]),
            facing=float(self.facing[i]),
            mirrored=bool(self.mirrored[i]),
            facing_angle_deg=float(self.facing_angle_deg[i]),
            limbs=tuple(limbs),
            limbs_compared=int(self.limbs_compared[i]),
            facing_uncertain=bool(self.facing_uncertain[i]),
        )


@dataclass(frozen=True)
class FacingBatch:
    """Which way each of N people faces, as arrays of length N (docs/scoring.md section 10).

    valid      bool; False where facing_of returns None.
    yaw_deg,   float64; NaN where not valid.
    pitch_deg
    uncertain  bool; False where not valid.
    """

    valid: np.ndarray
    yaw_deg: np.ndarray
    pitch_deg: np.ndarray
    uncertain: np.ndarray

    def __len__(self) -> int:
        return int(self.valid.shape[0])

    def facing(self, i: int) -> Facing | None:
        """The `Facing` that facing_of returns for person `i`, in plain Python types."""
        if not self.valid[i]:
            return None
        yaw = float(self.yaw_deg[i])
        return Facing(
            yaw_deg=yaw,
            pitch_deg=float(self.pitch_deg[i]),
            label=facing_label(yaw),
            uncertain=bool(self.uncertain[i]),
        )


def _empty_scores() -> BatchScores:
    nan, no = np.empty(0, dtype=np.float64), np.empty(0, dtype=bool)
    return BatchScores(
        ok=no, total=nan, pose=nan.copy(), facing=nan.copy(), facing_angle_deg=nan.copy(),
        mirrored=no.copy(), limbs_compared=np.empty(0, dtype=np.int64),
        facing_uncertain=no.copy(), limb_compared=np.empty((0, len(LIMB_NAMES)), dtype=bool),
        limb_angle=np.empty((0, len(LIMB_NAMES))), limb_score=np.empty((0, len(LIMB_NAMES))),
        limb_weight=np.empty((0, len(LIMB_NAMES))),
    )


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------


def stack_people(people: Sequence[Person]) -> tuple[np.ndarray, np.ndarray]:
    """The joints (N, 17, 3) float64 and confidences (N, 17) of `people`, in order.

    The confidences keep their dtype (float32 for saved and engine people), because the
    visibility thresholds are compared in that dtype, as score_pair does. All people must have
    confidences of one dtype (ValueError otherwise; score_many groups mixed lists by dtype).
    """
    if len(people) == 0:
        return (
            np.empty((0, NUM_JOINTS, 3), dtype=np.float64),
            np.empty((0, NUM_JOINTS), dtype=np.float32),
        )
    confs = [np.asarray(p.conf) for p in people]
    dtypes = {c.dtype for c in confs}
    if len(dtypes) != 1:
        raise ValueError(
            "the people's confidences have different dtypes "
            f"({', '.join(sorted(str(d) for d in dtypes))}); stack each dtype separately"
        )
    joints = np.stack([np.asarray(p.joints3d, dtype=np.float64) for p in people])
    conf = np.stack(confs)
    _check_shapes(joints, conf)
    return joints, conf


def _check_shapes(joints: np.ndarray, conf: np.ndarray) -> None:
    if joints.ndim != 3 or joints.shape[1:] != (NUM_JOINTS, 3):
        raise ValueError(f"joints must have shape (N, {NUM_JOINTS}, 3), got {joints.shape}")
    if conf.shape != joints.shape[:2]:
        raise ValueError(
            f"confidences must have shape ({joints.shape[0]}, {NUM_JOINTS}), got {conf.shape}"
        )


def _as_arrays(joints, conf) -> tuple[np.ndarray, np.ndarray]:
    j = np.asarray(joints, dtype=np.float64)
    c = np.asarray(conf)
    _check_shapes(j, c)
    return j, c


# --------------------------------------------------------------------------------------------
# Arithmetic on rows, in the reference's order of operations
# --------------------------------------------------------------------------------------------


def _pt(J: np.ndarray, i: int) -> Vec:
    """Joint `i` of every row; J is (17, 3, M)."""
    return (J[i, 0], J[i, 1], J[i, 2])


def _sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mid(a: Vec, b: Vec) -> Vec:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0)


def _scale(k, v: Vec) -> Vec:
    return (k * v[0], k * v[1], k * v[2])


def _dot(a: Vec, b: Vec):
    """np.dot of two 3-vectors, and one row of matrix @ vector: added left to right from 0.0."""
    return ((0.0 + a[0] * b[0]) + a[1] * b[1]) + a[2] * b[2]


def _cross(a: Vec, b: Vec) -> Vec:
    """np.cross of two 3-vectors."""
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(v: Vec, min_norm: float) -> tuple[Vec, np.ndarray]:
    """frame.unit on each row: (v / |v|, ok). ok is False where the length is below `min_norm`
    or not a number, where frame.unit returns None."""
    n = np.sqrt(_dot(v, v))
    return (v[0] / n, v[1] / n, v[2] / n), n >= min_norm


def _where(mask: np.ndarray, a: Vec, b: Vec) -> Vec:
    return (np.where(mask, a[0], b[0]), np.where(mask, a[1], b[1]), np.where(mask, a[2], b[2]))


def _angle_deg(a: Vec, b: Vec) -> np.ndarray:
    """pair._angle_between on each row."""
    c = _cross(a, b)
    return np.degrees(np.arctan2(np.sqrt(_dot(c, c)), _dot(a, b)))


def _py_sum(terms: list[np.ndarray]) -> np.ndarray:
    """Python's built-in sum() of floats on each row (compensated, Neumaier, Python 3.12+).

    A term that does not count must be exactly 0.0: it changes neither the sum nor the
    compensation, as if it were left out.
    """
    total = np.zeros_like(terms[0])
    comp = np.zeros_like(terms[0])
    for x in terms:
        t = total + x
        comp = comp + np.where(np.abs(total) >= np.abs(x), (total - t) + x, (x - t) + total)
        total = t
    return np.where((comp != 0.0) & np.isfinite(comp), total + comp, total)


def _py_pow(base: np.ndarray, exponent: float) -> np.ndarray:
    """Python's float ** float on each element (base must be a finite number >= 0)."""
    return np.array([v ** exponent for v in base.tolist()], dtype=np.float64)


# --------------------------------------------------------------------------------------------
# Torso frames of many rows (frame.torso_frame)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Frames:
    right: Vec
    forward: Vec
    up: Vec
    s: Vec
    h: Vec  # meaningful in full rows only
    ok: np.ndarray


def _frames(J: np.ndarray, full: np.ndarray) -> _Frames:
    """frame.torso_frame for every row: full mode where `full`, else upper mode.

    `ok` is False where torso_frame returns None. Rows without the needed joints give
    meaningless values; the caller masks them.
    """
    ls, rs, lh, rh = _pt(J, _LS), _pt(J, _RS), _pt(J, _LH), _pt(J, _RH)
    s, s_ok = _unit(_sub(rs, ls), MIN_NORM)
    # full: right from the shoulder and hip lines, made perpendicular to the spine
    h, h_ok = _unit(_sub(rh, lh), MIN_NORM)
    up_f, up_f_ok = _unit(_sub(_mid(ls, rs), _mid(lh, rh)), MIN_NORM)
    r0, r0_ok = _unit(_add(s, h), MIN_NORM)
    r0 = _where(r0_ok, r0, s)
    right_f, right_f_ok = _unit(_sub(r0, _scale(_dot(r0, up_f), up_f)), MIN_NORM)
    # upper: right is the shoulder line, up is the image's up made perpendicular to it
    u0 = (0.0, -1.0, 0.0)
    up_u, up_u_ok = _unit(_sub(u0, _scale(_dot(u0, s), s)), MIN_NORM)
    right = _where(full, right_f, s)
    up = _where(full, up_f, up_u)
    ok = s_ok & np.where(full, h_ok & up_f_ok & right_f_ok, up_u_ok)
    return _Frames(right=right, forward=_cross(up, right), up=up, s=s, h=h, ok=ok)


# --------------------------------------------------------------------------------------------
# The query's own values, computed once with the reference functions
# --------------------------------------------------------------------------------------------


@dataclass
class _QueryMode:
    """The query in one torso mode. Values of an invalid frame or limb are NaN."""

    ok: bool = False
    right: Vec = _NAN3
    forward: Vec = _NAN3
    up: Vec = _NAN3
    local: dict[str, Vec] = field(default_factory=dict)  # limb (or "head:ears"/"head:nose")
    twist: float = float("nan")
    twist_ok: bool = False
    uncertain: bool = False

    def limb(self, key: str) -> tuple[Vec, bool]:
        v = self.local.get(key)
        return (_NAN3, False) if v is None else (v, True)


def _floats(v: np.ndarray) -> Vec:
    return (float(v[0]), float(v[1]), float(v[2]))


def _local(frame: TorsoFrame, joints: np.ndarray, limb: str, head_mode: str | None) -> Vec | None:
    """A limb's direction in the torso frame, exactly as pair._score_3d_once computes it."""
    d = unit(np.subtract(*_segment(joints, limb, head_mode)[::-1]), MIN_SEGMENT)
    return None if d is None else _floats(frame.matrix.T @ d)


def _query_mode(
    qj: np.ndarray, qc: np.ndarray, vis: np.ndarray, mode: str, has_joint_conf: bool
) -> _QueryMode:
    if not (vis[_LS] and vis[_RS]) or (mode == FULL and not (vis[_LH] and vis[_RH])):
        return _QueryMode()
    frame = torso_frame(qj, vis, mode)
    if frame is None:
        return _QueryMode()
    local: dict[str, Vec] = {}
    for limb in _SEGMENT_LIMBS:
        a, b = _SEGMENTS[limb]
        if vis[_J[a]] and vis[_J[b]]:
            v = _local(frame, qj, limb, None)
            if v is not None:
                local[limb] = v
    for head_mode, needed in (("ears", (_LE, _RE)), ("nose", (_NOSE,))):
        if all(vis[i] for i in needed):
            v = _local(frame, qj, "head", head_mode)
            if v is not None:
                local["head:" + head_mode] = v
    twist = _twist_deg(frame) if mode == FULL else None
    face_clear = bool(np.all(qc[_FACE] >= params.FACE_HIGH_CONF))
    return _QueryMode(
        ok=True,
        right=_floats(frame.right),
        forward=_floats(frame.forward),
        up=_floats(frame.up),
        local=local,
        twist=float("nan") if twist is None else twist,
        twist_ok=twist is not None,
        uncertain=has_joint_conf and bool(frame.forward[2] > params.AWAY_Z) and face_clear,
    )


# --------------------------------------------------------------------------------------------
# One scoring pass over many rows (pair._score_3d_once)
# --------------------------------------------------------------------------------------------


def _score_rows(
    qvis: np.ndarray,
    qmodes: dict[str, _QueryMode],
    qmin: dict[str, float],
    J: np.ndarray,
    C: np.ndarray,
    vis: np.ndarray,
    has_joint_conf: bool,
) -> dict[str, np.ndarray]:
    """Score every row (J: (17, 3, M) float64, C: (M, 17) confidences, vis: (M, 17)) against
    the query, without mirroring. All but the total, the one value the weights change."""
    m = C.shape[0]
    n_limbs = len(LIMB_NAMES)
    sh = vis[:, _LS] & vis[:, _RS] & bool(qvis[_LS] and qvis[_RS])
    full = sh & vis[:, _LH] & vis[:, _RH] & bool(qvis[_LH] and qvis[_RH])
    qf, qu = qmodes[FULL], qmodes[UPPER]
    fr = _frames(J, full)
    base = sh & fr.ok & np.where(full, qf.ok, qu.ok)
    q_right, q_forward, q_up = (
        _where(full, qf.right, qu.right), _where(full, qf.forward, qu.forward),
        _where(full, qf.up, qu.up),
    )

    def q_limb(key: str) -> tuple[Vec, np.ndarray]:
        (vf, okf), (vu, oku) = qf.limb(key), qu.limb(key)
        return _where(full, vf, vu), np.where(full, okf, oku)

    def ref_local(d: Vec) -> Vec:
        return (_dot(fr.right, d), _dot(fr.forward, d), _dot(fr.up, d))

    def ref_min(key: str) -> np.ndarray:
        return C[:, _LIMB_JOINTS[key]].min(axis=1).astype(np.float64)

    compared = np.zeros((m, n_limbs), dtype=bool)
    angle = np.full((m, n_limbs), np.nan)
    weight = np.zeros((m, n_limbs))

    # The eight segment limbs
    for limb in _SEGMENT_LIMBS:
        k = LIMB_NAMES.index(limb)
        ia, ib = _LIMB_JOINTS[limb]
        seen = vis[:, ia] & vis[:, ib] & bool(qvis[ia] and qvis[ib])
        d, d_ok = _unit(_sub(_pt(J, ib), _pt(J, ia)), MIN_SEGMENT)
        la, la_ok = q_limb(limb)
        compared[:, k] = base & seen & d_ok & la_ok
        angle[:, k] = _angle_deg(la, ref_local(d))
        weight[:, k] = 1.0 * np.minimum(qmin[limb], ref_min(limb))

    # The head: ears mode, else nose mode, chosen for the pair
    ears = vis[:, _LE] & vis[:, _RE] & bool(qvis[_LE] and qvis[_RE])
    nose = ~ears & vis[:, _NOSE] & bool(qvis[_NOSE])
    top = _where(ears, _mid(_pt(J, _LE), _pt(J, _RE)), _pt(J, _NOSE))
    d, d_ok = _unit(_sub(top, _mid(_pt(J, _LS), _pt(J, _RS))), MIN_SEGMENT)
    (le, le_ok), (ln, ln_ok) = q_limb("head:ears"), q_limb("head:nose")
    compared[:, _HEAD_K] = base & (ears | nose) & d_ok & np.where(ears, le_ok, ln_ok)
    angle[:, _HEAD_K] = _angle_deg(_where(ears, le, ln), ref_local(d))
    weight[:, _HEAD_K] = params.HEAD_WEIGHT * np.where(
        ears,
        np.minimum(qmin["head:ears"], ref_min("head:ears")),
        np.minimum(qmin["head:nose"], ref_min("head:nose")),
    )

    # The torso twist (full mode only)
    up = fr.up
    s_p, s_ok = _unit(_sub(fr.s, _scale(_dot(fr.s, up), up)), MIN_NORM)
    h_p, h_ok = _unit(_sub(fr.h, _scale(_dot(fr.h, up), up)), MIN_NORM)
    twist_r = np.degrees(np.arctan2(_dot(_cross(h_p, s_p), up), _dot(h_p, s_p)))
    diff = np.fmod(np.abs(qf.twist - twist_r), 360.0)
    compared[:, _TWIST_K] = base & full & qf.twist_ok & s_ok & h_ok
    angle[:, _TWIST_K] = np.where(diff > 180.0, 360.0 - diff, diff)
    weight[:, _TWIST_K] = 1.0 * np.minimum(qmin["torso_twist"], ref_min("torso_twist"))

    angle = np.where(compared, angle, np.nan)
    # fmax, not maximum: Python's max(0.0, nan) in pair._limb_score is 0.0, as fmax gives; a
    # compared limb whose direction overflowed to NaN then scores 0, as in score_pair.
    score = np.where(compared, 100.0 * np.fmax(0.0, 1.0 - angle / params.LIMB_CUTOFF_DEG), np.nan)
    weight = np.where(compared, weight, 0.0)
    count = compared.sum(axis=1)
    ok = base & (count >= params.MIN_LIMBS)

    # Pose: the weighted mean, with Python's sum over the compared limbs in LIMB_NAMES order
    wsum = _py_sum([weight[:, k] for k in range(n_limbs)])
    num = _py_sum(
        [np.where(compared[:, k], weight[:, k] * score[:, k], 0.0) for k in range(n_limbs)]
    )
    pose = num / wsum

    # Facing: the rotation angle of R_query.T @ R_ref
    trace = (
        _dot(q_right, fr.right) + _dot(q_forward, fr.forward)
    ) + _dot(q_up, fr.up)
    facing_angle = np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))
    facing = 100.0 * np.fmax(0.0, 1.0 - facing_angle / params.FACING_CUTOFF_DEG)  # as max()

    if has_joint_conf:
        face_clear = np.all(C[:, _FACE] >= params.FACE_HIGH_CONF, axis=1)
        uncertain = np.where(full, qf.uncertain, qu.uncertain) | (
            (fr.forward[2] > params.AWAY_Z) & face_clear
        )
    else:
        uncertain = np.zeros(m, dtype=bool)

    nan = np.nan
    return {
        "ok": ok,
        "pose": np.where(ok, pose, nan),
        "facing": np.where(ok, facing, nan),
        "facing_angle_deg": np.where(ok, facing_angle, nan),
        "limbs_compared": np.where(ok, count, 0).astype(np.int64),
        "facing_uncertain": ok & uncertain,
        "limb_compared": compared & ok[:, None],
        "limb_angle": np.where(ok[:, None], angle, nan),
        "limb_score": np.where(ok[:, None], score, nan),
        "limb_weight": np.where(ok[:, None], weight, 0.0),
    }


def _total(r: dict[str, np.ndarray], w: ScoreWeights) -> np.ndarray:
    """The rows' totals (pair._total); NaN where a row is not ok."""
    ok, pose, facing = r["ok"], r["pose"], r["facing"]
    a = w.pose / (w.pose + w.facing)
    b = 1.0 - a
    if w.combine == "average":
        total = a * pose + b * facing
    else:
        p = _py_pow(np.where(ok, pose, 100.0) / 100.0, a)
        f = _py_pow(np.where(ok, facing, 100.0) / 100.0, b)
        total = 100.0 * p * f
    return np.where(ok, total, np.nan)


# --------------------------------------------------------------------------------------------
# Public functions
# --------------------------------------------------------------------------------------------


def score_batch(
    query: Person,
    ref_joints: np.ndarray,
    ref_conf: np.ndarray,
    weights: ScoreWeights = ScoreWeights(),
    allow_mirror: bool = True,
    *,
    has_joint_conf: bool = True,
) -> BatchScores:
    """score_pair of `query` against each of N references at once.

    `ref_joints` is (N, 17, 3) and `ref_conf` (N, 17); see `stack_people`. Bad weights raise
    ValueError, also for N = 0. Each reference's result depends only on that reference and the
    query, not on its place in the batch.
    """
    _check_weights(weights)
    compared = compare_batch(
        query, ref_joints, ref_conf, allow_mirror, has_joint_conf=has_joint_conf
    )
    return weigh_batch(compared, weights)


@dataclass(frozen=True)
class BatchComparison:
    """Everything of `score_batch` that does not depend on the weights: what a caller that scores
    the same query again with other weights keeps. `rows` has the N references, followed by the N
    mirrored ones when `mirror` is True. Do not modify it."""

    n: int
    mirror: bool
    rows: dict[str, np.ndarray]


def compare_batch(
    query: Person,
    ref_joints: np.ndarray,
    ref_conf: np.ndarray,
    allow_mirror: bool = True,
    *,
    has_joint_conf: bool = True,
    limbs: bool = True,
) -> BatchComparison:
    """The first step of `score_batch`: nearly all of its work. `limbs=False` leaves out the four
    limb arrays, nearly nine tenths of the result, for a caller that needs the totals only.

    The references are worked on `_CHUNK` at a time. A reference's result does not depend on the
    others, so the chunks change nothing but the memory needed."""
    rj, rc = _as_arrays(ref_joints, ref_conf)
    n = rj.shape[0]
    if n == 0:
        return BatchComparison(0, allow_mirror, {})

    qj = np.asarray(query.joints3d, dtype=np.float64)
    qc = np.asarray(query.conf)

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        qvis = visible_mask(qj, qc)
        qmin = {key: float(qc[idx].min()) for key, idx in _LIMB_JOINTS.items()}
        qmodes = {mode: _query_mode(qj, qc, qvis, mode, has_joint_conf) for mode in (FULL, UPPER)}
        rows: dict[str, np.ndarray] = {}

        def keep(part: dict[str, np.ndarray], at: int) -> None:
            for key, values in part.items():
                if not limbs and key in _LIMB_ROWS:
                    continue
                if key not in rows:
                    shape = (2 * n if allow_mirror else n, *values.shape[1:])
                    rows[key] = np.empty(shape, dtype=values.dtype)
                rows[key][at:at + len(values)] = values

        for at in range(0, n, _CHUNK):
            j, c = rj[at:at + _CHUNK], rc[at:at + _CHUNK]
            vis = visible_mask(j.reshape(-1, 3), c.reshape(-1)).reshape(len(j), NUM_JOINTS)
            J = np.ascontiguousarray(j.transpose(1, 2, 0))
            keep(_score_rows(qvis, qmodes, qmin, J, c, vis, has_joint_conf), at)
            if allow_mirror:  # contract.mirror_joints3d on every row
                J = J[SWAP_INDEX]
                J[:, 0] = -J[:, 0]
                keep(_score_rows(
                    qvis, qmodes, qmin, J, c[:, SWAP_INDEX], vis[:, SWAP_INDEX], has_joint_conf
                ), n + at)
    return BatchComparison(n, allow_mirror, rows)


def weigh_batch(compared: BatchComparison, weights: ScoreWeights = ScoreWeights()) -> BatchScores:
    """The second step of `score_batch`: the totals, and for each reference the normal or the
    mirrored row. Never changes `compared`. Bad weights raise ValueError."""
    _check_weights(weights)
    n = compared.n
    if n == 0:
        return _empty_scores()
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        r = {**compared.rows, "total": _total(compared.rows, weights)}
    if not compared.mirror:
        return BatchScores(mirrored=np.zeros(n, dtype=bool), **r)

    normal = {k: v[:n] for k, v in r.items()}
    mirror = {k: v[n:] for k, v in r.items()}
    with np.errstate(invalid="ignore"):
        pick = mirror["ok"] & (
            ~normal["ok"] | (mirror["total"] > normal["total"] + params.MIRROR_MARGIN)
        )
    out = {
        k: np.where(pick[:, None] if normal[k].ndim == 2 else pick, mirror[k], normal[k])
        for k in r
    }
    return BatchScores(mirrored=pick, **out)


def facing_batch(
    joints: np.ndarray, conf: np.ndarray, *, has_joint_conf: bool = True
) -> FacingBatch:
    """facing_of for each of N people at once: `joints` (N, 17, 3), `conf` (N, 17)."""
    rj, rc = _as_arrays(joints, conf)
    parts = [
        _facing_rows(rj[at:at + _CHUNK], rc[at:at + _CHUNK], has_joint_conf)
        for at in range(0, max(1, len(rj)), _CHUNK)  # one empty part for no people
    ]
    if len(parts) == 1:
        return parts[0]
    return FacingBatch(*(
        np.concatenate([getattr(part, name) for part in parts])
        for name in ("valid", "yaw_deg", "pitch_deg", "uncertain")
    ))


def _facing_rows(rj: np.ndarray, rc: np.ndarray, has_joint_conf: bool) -> FacingBatch:
    n = rj.shape[0]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        vis = visible_mask(rj.reshape(-1, 3), rc.reshape(-1)).reshape(n, NUM_JOINTS)
        sh = vis[:, _LS] & vis[:, _RS]
        full = sh & vis[:, _LH] & vis[:, _RH]  # the person's own torso mode
        fr = _frames(np.ascontiguousarray(rj.transpose(1, 2, 0)), full)
        valid = sh & fr.ok
        fx, fy, fz = fr.forward
        yaw = np.degrees(np.arctan2(fx, -fz))
        pitch = np.degrees(np.arcsin(np.clip(-fy, -1.0, 1.0)))
        if has_joint_conf:
            face_clear = np.all(rc[:, _FACE] >= params.FACE_HIGH_CONF, axis=1)
            uncertain = valid & (fz > params.AWAY_Z) & face_clear
        else:
            uncertain = np.zeros(n, dtype=bool)
    return FacingBatch(
        valid=valid,
        yaw_deg=np.where(valid, yaw, np.nan),
        pitch_deg=np.where(valid, pitch, np.nan),
        uncertain=uncertain,
    )
