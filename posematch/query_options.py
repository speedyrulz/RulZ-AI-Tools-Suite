"""What the user may change about the input before a search: which way it faces and which body
parts do not count (docs/scoring.md section 14).

Nothing in scoring changes. The input person is turned or has joints marked as not seen, and the
result is scored like any other person.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from posematch.contract import JOINT_INDEX, Person
from posematch.scoring import facing_of, params
from posematch.scoring.frame import UPPER, own_torso_mode, torso_frame, visible_mask

PARTS: tuple[str, ...] = ("arms", "legs", "head")
# The joints that stop counting when a part is ignored. Shoulders and hips always stay: they
# give the torso frame, and with it the facing.
PART_JOINTS: dict[str, tuple[str, ...]] = {
    "arms": ("left_elbow", "right_elbow", "left_wrist", "right_wrist"),
    "legs": ("left_knee", "right_knee", "left_ankle", "right_ankle"),
    "head": ("nose", "left_eye", "right_eye", "left_ear", "right_ear"),
}
# The facings to choose from, as yaw in degrees the way facing_of measures it: 0 toward the
# camera, +90 toward the image's right.
FACINGS: dict[str, float] = {
    "front": 0.0,
    "three_quarter_left": -45.0,
    "three_quarter_right": 45.0,
    "profile_left": -90.0,
    "profile_right": 90.0,
    "back_three_quarter_left": -135.0,
    "back_three_quarter_right": 135.0,
    "back": 180.0,
}

_SEGMENTS = (
    ("left_shoulder", "left_elbow"), ("right_shoulder", "right_elbow"),
    ("left_elbow", "left_wrist"), ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"), ("right_hip", "right_knee"),
    ("left_knee", "left_ankle"), ("right_knee", "right_ankle"),
)
_EYES = [JOINT_INDEX["left_eye"], JOINT_INDEX["right_eye"]]
_SAME_YAW_DEG = 1e-4  # a turn smaller than this is no turn (float32 joints are not exacter)


def _check_parts(parts: frozenset[str]) -> None:
    unknown = sorted(set(parts) - set(PARTS))
    if unknown:
        raise ValueError(f"unknown body part {', '.join(map(repr, unknown))}; one of {PARTS}")


@dataclass(frozen=True)
class QueryOptions:
    """The user's changes to the input. `facing` is a key of FACINGS, or None to keep the
    input's own facing; `ignored` holds names from PARTS."""

    facing: str | None = None
    ignored: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.facing is not None and self.facing not in FACINGS:
            raise ValueError(f"unknown facing {self.facing!r}; one of {tuple(FACINGS)}")
        if isinstance(self.ignored, str):
            raise ValueError("ignored must be a set of body parts, not one string")
        object.__setattr__(self, "ignored", frozenset(self.ignored))
        _check_parts(self.ignored)

    @property
    def is_default(self) -> bool:
        return self.facing is None and not self.ignored


def _ignored_joints(ignored: frozenset[str]) -> list[int]:
    _check_parts(ignored)
    return [JOINT_INDEX[name] for part in PARTS if part in ignored for name in PART_JOINTS[part]]


def limbs_left(person: Person, ignored: frozenset[str] = frozenset()) -> int:
    """How many of the ten limbs this person alone can still offer with the parts `ignored`; 0
    when scoring cannot build a torso frame for them (both shoulders), as nothing is scored then."""
    hidden = _ignored_joints(ignored)
    joints = np.asarray(person.joints3d, dtype=np.float64)
    seen = visible_mask(joints, person.conf)
    if own_torso_mode(seen) is None or torso_frame(joints, seen, UPPER) is None:
        return 0
    seen[hidden] = False

    def has(*names: str) -> bool:
        return all(seen[JOINT_INDEX[n]] for n in names)

    shoulders = has("left_shoulder", "right_shoulder")
    head = shoulders and (has("left_ear", "right_ear") or has("nose"))
    twist = shoulders and has("left_hip", "right_hip")
    return sum(has(a, b) for a, b in _SEGMENTS) + int(head) + int(twist)


def effective_ignored(person: Person, ignored: frozenset[str]) -> frozenset[str]:
    """`ignored` when enough limbs are left to score, otherwise nothing: with a waist-up input it
    is better to ignore no part than to end with an empty list."""
    return frozenset(ignored) if limbs_left(person, ignored) >= params.MIN_LIMBS else frozenset()


def can_ignore(person: Person, ignored: frozenset[str], part: str) -> bool:
    """Whether ignoring `part` as well as `ignored` still leaves enough limbs to score."""
    return limbs_left(person, frozenset(ignored) | {part}) >= params.MIN_LIMBS


def _turned(person: Person, yaw_deg: float) -> np.ndarray | None:
    """The joints turned about the vertical axis so the chest has that yaw; None when the person
    has no usable torso frame or already faces that way. NaN coordinates stay NaN."""
    facing = facing_of(person)
    if facing is None:
        return None
    turn = (yaw_deg - facing.yaw_deg + 180.0) % 360.0 - 180.0
    if abs(turn) < _SAME_YAW_DEG:
        return None
    cos, sin = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    joints = np.asarray(person.joints3d, dtype=np.float64)
    out = joints.copy()
    with np.errstate(invalid="ignore"):
        out[:, 0] = cos * joints[:, 0] - sin * joints[:, 2]
        out[:, 2] = sin * joints[:, 0] + cos * joints[:, 2]
    return out.astype(np.float32)


def adjust_query(person: Person, options: QueryOptions) -> Person:
    """The person to search with: turned to `options.facing` and with the ignored parts marked as
    not seen. `person` is never modified, and is returned itself when nothing changes.

    The turn is about the vertical axis, so the pitch and every pose score stay as they were
    (up to float32 rounding). `joints2d`, `bbox` and `det_score` still describe the image.
    """
    joints = None if options.facing is None else _turned(person, FACINGS[options.facing])
    hidden = _ignored_joints(effective_ignored(person, options.ignored))
    conf = person.conf.copy()
    if joints is not None:
        # The front/back check doubts a body that faces away while the nose and both eyes are
        # clearly seen. An input turned away on purpose must not get that mark, so the eyes are
        # held just below "clearly seen". No limb reads the eyes, so no score changes.
        cap = np.nextafter(np.float32(params.FACE_HIGH_CONF), np.float32(0.0))
        conf[_EYES] = np.minimum(conf[_EYES], cap)
    conf[hidden] = 0.0
    if joints is None and np.array_equal(conf, person.conf):
        return person
    return Person(
        joints3d=person.joints3d.copy() if joints is None else joints,
        conf=conf,
        joints2d=person.joints2d,
        bbox=person.bbox,
        det_score=person.det_score,
    )
