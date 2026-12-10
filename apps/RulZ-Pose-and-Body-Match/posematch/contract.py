"""The shared joint format: the contract between pose engines, scoring and saved results.

Every pose engine adapter converts its own output into the `Person` record defined here, and
every other part of the app (scoring, the bake-off harness, the saved library, drawing) reads
only this record. docs/joint-format.md explains the rules in words; this file is the source of
truth.

Coordinate frame of `Person.joints3d` (right-handed, the OpenCV camera convention):

    +x  to the right of the image
    +y  down the image
    +z  away from the camera, along the line of sight to the person

"Left" and "right" in joint names always mean the person's own left and right. A person facing
the camera therefore has left_shoulder.x > right_shoulder.x.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

FORMAT_VERSION = 1

# --------------------------------------------------------------------------------------------
# Joints
# --------------------------------------------------------------------------------------------

JOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
NUM_JOINTS = len(JOINT_NAMES)
JOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(JOINT_NAMES)}

# The five face joints are optional: an engine that has none sets their confidence to 0.
FACE_JOINTS: tuple[str, ...] = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")


def _build_swap_index() -> np.ndarray:
    swap = np.arange(NUM_JOINTS)
    for name, i in JOINT_INDEX.items():
        if name.startswith("left_"):
            swap[i] = JOINT_INDEX["right_" + name[len("left_"):]]
        elif name.startswith("right_"):
            swap[i] = JOINT_INDEX["left_" + name[len("right_"):]]
    return swap


# SWAP_INDEX[i] is the index of joint i's opposite-side partner (itself for the nose).
SWAP_INDEX: np.ndarray = _build_swap_index()

# A joint counts as visible when its confidence is at or above this value. Each engine adapter
# maps its own confidence values so that this one threshold means the same thing for all
# engines. The value is a starting point and is tuned in the bake-off.
CONF_THRESHOLD = 0.3

# The parts of the body that scoring compares. "torso_twist" is the turn of the shoulder line
# against the hip line; the rest are limb directions.
LIMB_NAMES: tuple[str, ...] = (
    "left_upper_arm",
    "right_upper_arm",
    "left_forearm",
    "right_forearm",
    "left_thigh",
    "right_thigh",
    "left_shin",
    "right_shin",
    "head",
    "torso_twist",
)

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels


# --------------------------------------------------------------------------------------------
# The Person record
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Person:
    """One person found in one image, in the shared format.

    joints3d  (17, 3) float32. View-aligned camera frame, see the module docstring. x, y and z
              share ONE unit (the adapter rescales depth if its engine reports it on another
              scale). Which unit is free: scoring uses directions only. The origin is free too.
    conf      (17,) float32 in [0, 1]. Evidence that the joint is visible in the image.
              0 means "do not use". An engine with no per-joint confidence sets 1.0 for joints
              that project inside the image and 0.0 for joints outside it.
    joints2d  (17, 2) float32. Pixel position in the image as displayed (after EXIF rotation),
              x to the right, y down. For drawing only.
    bbox      x0, y0, x1, y1 in the same pixels.
    det_score Detector confidence for the whole person, in [0, 1].

    Coordinates of a joint with conf == 0 may be NaN. Code that reads joints must select by
    `conf` BEFORE doing arithmetic: 0 * NaN is NaN.
    """

    joints3d: np.ndarray
    conf: np.ndarray
    joints2d: np.ndarray
    bbox: Box
    det_score: float

    def visible(self, threshold: float = CONF_THRESHOLD) -> np.ndarray:
        """Boolean mask of the joints that may be used."""
        return self.conf >= threshold


def validate_person(person: Person) -> None:
    """Raise ValueError if `person` breaks the contract. Adapters call this on their output."""
    j3, cf, j2 = person.joints3d, person.conf, person.joints2d
    if j3.shape != (NUM_JOINTS, 3) or j3.dtype != np.float32:
        raise ValueError(f"joints3d must be float32 {(NUM_JOINTS, 3)}, got {j3.dtype} {j3.shape}")
    if cf.shape != (NUM_JOINTS,) or cf.dtype != np.float32:
        raise ValueError(f"conf must be float32 {(NUM_JOINTS,)}, got {cf.dtype} {cf.shape}")
    if j2.shape != (NUM_JOINTS, 2) or j2.dtype != np.float32:
        raise ValueError(f"joints2d must be float32 {(NUM_JOINTS, 2)}, got {j2.dtype} {j2.shape}")
    if not np.all(np.isfinite(cf)) or cf.min() < 0.0 or cf.max() > 1.0:
        raise ValueError("conf must be finite and within [0, 1]")
    used = cf > 0.0
    if not np.all(np.isfinite(j3[used])):
        raise ValueError("joints3d must be finite wherever conf > 0")
    if not np.all(np.isfinite(j2[used])):
        raise ValueError("joints2d must be finite wherever conf > 0")
    x0, y0, x1, y1 = person.bbox
    if not all(np.isfinite(v) for v in person.bbox) or x1 <= x0 or y1 <= y0:
        raise ValueError(f"bbox must be finite with x1 > x0 and y1 > y0, got {person.bbox}")
    if not (0.0 <= person.det_score <= 1.0):
        raise ValueError(f"det_score must be within [0, 1], got {person.det_score}")


def check_handedness(person: Person, threshold: float = CONF_THRESHOLD) -> bool:
    """Adapter self-check: do joints3d and joints2d agree on left/right and up/down?

    Among the visible joints, the centred 3D x values must rise and fall with the centred 2D x
    values, and the same for y. A mirrored or upside-down mapping gives a negative correlation.
    Returns True when both agree, or when there are too few visible joints to tell.
    """
    mask = person.visible(threshold)
    if int(mask.sum()) < 4:
        return True
    for axis in (0, 1):
        a = person.joints3d[mask, axis].astype(np.float64)
        b = person.joints2d[mask, axis].astype(np.float64)
        a = a - a.mean()
        b = b - b.mean()
        if np.abs(a).max() < 1e-9 or np.abs(b).max() < 1e-9:
            continue
        if float(np.dot(a, b)) <= 0.0:
            return False
    return True


# --------------------------------------------------------------------------------------------
# Mirroring
# --------------------------------------------------------------------------------------------


def mirror_joints3d(joints3d: np.ndarray, conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left-right mirror of a pose: negate x, then swap each left joint with its right partner.

    This is what the pose would be if the image were flipped horizontally. Returns new arrays.
    """
    flipped = joints3d.copy()
    flipped[:, 0] = -flipped[:, 0]
    return flipped[SWAP_INDEX], conf[SWAP_INDEX].copy()


def mirror_person(person: Person, image_width: int) -> Person:
    """The person as they would appear in the horizontally flipped image of that width."""
    j3, cf = mirror_joints3d(person.joints3d, person.conf)
    j2 = person.joints2d.copy()
    j2[:, 0] = (image_width - 1) - j2[:, 0]
    j2 = j2[SWAP_INDEX]
    x0, y0, x1, y1 = person.bbox
    bbox = ((image_width - 1) - x1, y0, (image_width - 1) - x0, y1)
    return Person(joints3d=j3, conf=cf, joints2d=j2, bbox=bbox, det_score=person.det_score)


# --------------------------------------------------------------------------------------------
# View alignment (for engines that return true camera-space joints)
# --------------------------------------------------------------------------------------------


def view_align_rotation(center_cam: Sequence[float] | np.ndarray) -> np.ndarray:
    """The shortest rotation that takes the line of sight to `center_cam` onto the +z axis.

    A person standing at the edge of a wide photo is seen at an angle. What matters for matching
    is how the body is turned relative to the line of sight to that person, not relative to the
    camera's centre axis. Adapters whose engine returns camera-space joints with a camera
    translation rotate the joints with this matrix. Crop-based engines are already in this
    frame.
    """
    d = np.asarray(center_cam, dtype=np.float64)
    norm = float(np.linalg.norm(d))
    if norm < 1e-12:
        raise ValueError("center_cam must not be the camera origin")
    d = d / norm
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(d, z))
    if c <= 0.0:
        raise ValueError("center_cam must be in front of the camera (positive z)")
    v = np.cross(d, z)
    s2 = float(np.dot(v, v))
    if s2 < 1e-24:
        return np.eye(3)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx * ((1.0 - c) / s2)


def view_align(joints3d_cam: np.ndarray, center_cam: Sequence[float] | np.ndarray) -> np.ndarray:
    """Rotate camera-space joints (N, 3) into the view-aligned frame. NaN rows stay NaN."""
    rot = view_align_rotation(center_cam)
    return (joints3d_cam.astype(np.float64) @ rot.T).astype(np.float32)


# --------------------------------------------------------------------------------------------
# Saving and loading
# --------------------------------------------------------------------------------------------


def _to_list(arr: np.ndarray) -> list[Any]:
    """Nested lists with None in place of NaN, so the result is valid JSON."""
    if arr.ndim == 1:
        return [None if not np.isfinite(v) else float(v) for v in arr]
    return [_to_list(row) for row in arr]


def _from_list(values: list[Any], shape: tuple[int, ...]) -> np.ndarray:
    arr = np.array(
        [[np.nan if v is None else v for v in row] for row in values]
        if len(shape) == 2
        else [np.nan if v is None else v for v in values],
        dtype=np.float32,
    )
    if arr.shape != shape:
        raise ValueError(f"expected shape {shape}, got {arr.shape}")
    return arr


def person_to_dict(person: Person) -> dict[str, Any]:
    return {
        "joints3d": _to_list(person.joints3d),
        "conf": _to_list(person.conf),
        "joints2d": _to_list(person.joints2d),
        "bbox": [float(v) for v in person.bbox],
        "det_score": float(person.det_score),
    }


def person_from_dict(data: dict[str, Any]) -> Person:
    bbox = tuple(float(v) for v in data["bbox"])
    if len(bbox) != 4:
        raise ValueError("bbox must have four values")
    return Person(
        joints3d=_from_list(data["joints3d"], (NUM_JOINTS, 3)),
        conf=_from_list(data["conf"], (NUM_JOINTS,)),
        joints2d=_from_list(data["joints2d"], (NUM_JOINTS, 2)),
        bbox=bbox,  # type: ignore[arg-type]
        det_score=float(data["det_score"]),
    )


# --------------------------------------------------------------------------------------------
# Engine interface
# --------------------------------------------------------------------------------------------


@runtime_checkable
class PoseEngine(Protocol):
    """What every pose engine adapter provides.

    engine_id       Name, model file hash, person detector and mapping version in one string.
                    Saved results carry it; results with a different id are never mixed.
    has_joint_conf  False when the engine gives no per-joint confidence and `conf` was filled
                    in from "inside the image or not". The front/back sanity check is not run
                    for such an engine.
    """

    engine_id: str
    has_joint_conf: bool

    def load(self, device: str) -> None:
        """Load the model onto the named device, for example a GPU's name or "cpu"."""
        ...

    def analyse(self, image_rgb: np.ndarray, boxes: Sequence[Box] | None = None) -> list[Person]:
        """Find the people in an RGB uint8 image (H, W, 3), already EXIF-rotated.

        With `boxes`, skip the engine's own person detector and analyse exactly those boxes, so
        the bake-off can give every engine the same people. Every returned Person passes
        validate_person. The order is not significant; callers sort by prominence.
        """
        ...

    def unload(self) -> None:
        """Release the model and its GPU memory."""
        ...


# --------------------------------------------------------------------------------------------
# Scoring results (the scoring module returns these; the harness and the app read them)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoreWeights:
    """How much pose and facing count toward the total. Only the ratio matters.

    combine  "average": weighted average of the two scores.
             "product": weighted geometric mean, which punishes one bad part harder.
    """

    pose: float = 0.5
    facing: float = 0.5
    combine: str = "average"


@dataclass(frozen=True)
class LimbScore:
    name: str  # one of LIMB_NAMES
    compared: bool  # False when the limb is not visible in both people
    angle_deg: float | None  # difference between the two people; None when not compared
    score: float | None  # 0..100; None when not compared
    weight: float  # the weight used in the pose score; 0.0 when not compared


@dataclass(frozen=True)
class PairScore:
    """The result of comparing a query person with a reference person.

    status            "ok" or "not_enough_body".
    total, pose,      0..100. All None when status is "not_enough_body". `facing` is also None
    facing            for the 2D baseline scorer, which cannot measure it.
    mirrored          True when the reference matched better flipped left to right.
    facing_angle_deg  Angle between the two bodies' facing directions, 0..180; None with facing.
    limbs             One entry per name in LIMB_NAMES, in that order.
    limbs_compared    How many of them were compared.
    facing_uncertain  True when the front/back sanity check failed for either person. Always
                      False when the scorer was told the engine gives no per-joint confidence.
    """

    status: str
    total: float | None
    pose: float | None
    facing: float | None
    mirrored: bool
    facing_angle_deg: float | None
    limbs: tuple[LimbScore, ...]
    limbs_compared: int
    facing_uncertain: bool


@dataclass(frozen=True)
class Facing:
    """Which way one person's body faces, for display.

    yaw_deg    0 = chest toward the camera; +90 = chest toward the image's right edge;
               -90 = toward the image's left edge; +-180 = facing away.
    pitch_deg  Positive = chest tipped up toward the top of the image.
    label      Plain words, for example "three-quarter, toward image right".
    uncertain  True when the front/back sanity check failed. Always False when the scorer was
               told the engine gives no per-joint confidence.
    """

    yaw_deg: float
    pitch_deg: float
    label: str
    uncertain: bool


# --------------------------------------------------------------------------------------------
# The reference skeleton that pins the handedness of the whole contract
# --------------------------------------------------------------------------------------------

FIXTURE_IMAGE_SIZE = (512, 768)  # width, height in pixels


def facing_camera_person() -> Person:
    """A person standing upright, facing the camera, arms down. All joints visible.

    Tests use it to pin the conventions: left_shoulder.x > right_shoulder.x, the head has a
    smaller y than the hips, the nose is nearer the camera (smaller z) than the ears, and the
    chest normal, up x right, points at the camera (negative z).
    """
    xyz = {
        "nose": (0.000, -0.680, -0.090),
        "left_eye": (0.030, -0.710, -0.070),
        "right_eye": (-0.030, -0.710, -0.070),
        "left_ear": (0.075, -0.690, 0.000),
        "right_ear": (-0.075, -0.690, 0.000),
        "left_shoulder": (0.200, -0.500, 0.000),
        "right_shoulder": (-0.200, -0.500, 0.000),
        "left_elbow": (0.250, -0.200, 0.000),
        "right_elbow": (-0.250, -0.200, 0.000),
        "left_wrist": (0.270, 0.050, -0.030),
        "right_wrist": (-0.270, 0.050, -0.030),
        "left_hip": (0.100, 0.000, 0.000),
        "right_hip": (-0.100, 0.000, 0.000),
        "left_knee": (0.110, 0.450, 0.000),
        "right_knee": (-0.110, 0.450, 0.000),
        "left_ankle": (0.110, 0.880, 0.020),
        "right_ankle": (-0.110, 0.880, 0.020),
    }
    joints3d = np.array([xyz[name] for name in JOINT_NAMES], dtype=np.float32)
    return person_from_joints3d(joints3d)


def person_from_joints3d(joints3d: np.ndarray, conf: np.ndarray | None = None) -> Person:
    """Build a valid Person from 3D joints by projecting them straight onto the fixture image.

    For tests and the fake engine: 400 pixels per unit, with the 3D origin at pixel (256, 330).
    """
    joints3d = np.asarray(joints3d, dtype=np.float32)
    if conf is None:
        conf = np.ones(NUM_JOINTS, dtype=np.float32)
    conf = np.asarray(conf, dtype=np.float32)
    joints2d = np.stack(
        [256.0 + 400.0 * joints3d[:, 0], 330.0 + 400.0 * joints3d[:, 1]], axis=1
    ).astype(np.float32)
    used = conf > 0.0
    if used.any():
        pts = joints2d[used]
        x0, y0 = pts.min(axis=0) - 20.0
        x1, y1 = pts.max(axis=0) + 20.0
    else:
        x0, y0, x1, y1 = 0.0, 0.0, 1.0, 1.0
    return Person(
        joints3d=joints3d,
        conf=conf,
        joints2d=joints2d,
        bbox=(float(x0), float(y0), float(x1), float(y1)),
        det_score=1.0,
    )
