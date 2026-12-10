"""A deterministic fake pose engine for tests and dry runs.

The pose is written into the image itself, in the colour of pixel (0, 0):

    R      yaw step: yaw_deg = R * 2 - 180 (R = 90 is 0 degrees, facing the camera)
    G      bit flags: 1 = left arm raised, 2 = hips, knees and ankles not visible,
           4 = no person, 8 = a second, smaller person off to one side,
           16 = right arm raised (the mirror image of flag 1; an addition for mirror tests)
    B      unused

Yaw follows docs/scoring.md section 10: 0 = chest toward the camera, +90 = toward the image's
right edge.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np

from posematch.contract import (
    JOINT_INDEX,
    NUM_JOINTS,
    Box,
    Person,
    facing_camera_person,
    person_from_joints3d,
    validate_person,
)

FLAG_RAISED_ARM = 1
FLAG_HIDE_LEGS = 2
FLAG_NO_PERSON = 4
FLAG_SECOND_PERSON = 8
FLAG_RAISED_RIGHT_ARM = 16

# Rows of the fixture frame (pixels) used to place a person in an image: the body is about 660
# pixels tall in the fixture frame, centred on (256, 364).
_FIXTURE_CENTER = (256.0, 364.0)
_FIXTURE_HEIGHT = 660.0

_BONES = (
    ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"), ("left_hip", "right_hip"), ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"), ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_ear", "right_ear"), ("nose", "left_eye"), ("nose", "right_eye"),
)


def fake_person(
    yaw_deg: float,
    *,
    raised_arm: bool = False,
    hide_legs: bool = False,
    raised_right_arm: bool = False,
    width: int = 96,
    height: int = 144,
    box: Box | None = None,
    scale: float = 1.0,
    center_x: float | None = None,
    det_score: float = 0.9,
) -> Person:
    """One fake person turned by `yaw_deg`, placed inside a width x height image or inside `box`.

    The fixture skeleton is rotated about the vertical axis through the pelvis so the chest
    points where docs/scoring.md section 10 says for that yaw.
    """
    joints = facing_camera_person().joints3d.astype(np.float64)
    if raised_arm:
        joints[JOINT_INDEX["left_elbow"]] = (0.32, -0.50, 0.0)
        joints[JOINT_INDEX["left_wrist"]] = (0.25, -0.78, 0.0)
    if raised_right_arm:
        joints[JOINT_INDEX["right_elbow"]] = (-0.32, -0.50, 0.0)
        joints[JOINT_INDEX["right_wrist"]] = (-0.25, -0.78, 0.0)
    theta = -math.radians(yaw_deg)
    c, s = math.cos(theta), math.sin(theta)
    x, z = joints[:, 0].copy(), joints[:, 2].copy()
    joints[:, 0] = x * c + z * s
    joints[:, 2] = -x * s + z * c
    conf = np.ones(NUM_JOINTS, dtype=np.float32)
    yaw_abs = abs(((yaw_deg + 180.0) % 360.0) - 180.0)
    hidden_face: list[int] = []
    if yaw_abs > 100.0:  # back view: the front of the face is not seen
        hidden_face += [JOINT_INDEX[n] for n in ("nose", "left_eye", "right_eye")]
    if 60.0 < yaw_abs < 120.0:  # profile: only the near ear shows (smaller z is nearer)
        l_ear, r_ear = JOINT_INDEX["left_ear"], JOINT_INDEX["right_ear"]
        hidden_face.append(l_ear if joints[l_ear, 2] > joints[r_ear, 2] else r_ear)
    if hidden_face:
        conf[hidden_face] = 0.0
        joints[hidden_face] = np.nan
    if hide_legs:
        legs = [JOINT_INDEX[n] for n in JOINT_INDEX if n.endswith(("_hip", "_knee", "_ankle"))]
        conf[legs] = 0.0
        joints[legs] = np.nan
    base = person_from_joints3d(joints.astype(np.float32), conf)

    if box is not None:
        bx0, by0, bx1, by1 = box
        px = 0.9 * (by1 - by0) / _FIXTURE_HEIGHT
        cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
    else:
        px = 0.85 * height / _FIXTURE_HEIGHT * scale
        cx = (0.5 if center_x is None else center_x) * width
        cy = height / 2.0
    j2 = np.empty_like(base.joints2d, dtype=np.float64)
    j2[:, 0] = (base.joints2d[:, 0] - _FIXTURE_CENTER[0]) * px + cx
    j2[:, 1] = (base.joints2d[:, 1] - _FIXTURE_CENTER[1]) * px + cy
    j2[:, 0] = np.clip(j2[:, 0], 0.0, width - 1.0)
    j2[:, 1] = np.clip(j2[:, 1], 0.0, height - 1.0)
    used = conf > 0.0
    if box is not None:
        bbox: Box = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    else:
        pad = 0.04 * height
        lo, hi = j2[used].min(axis=0), j2[used].max(axis=0)
        x0, y0 = max(lo[0] - pad, 0.0), max(lo[1] - pad, 0.0)
        x1, y1 = min(hi[0] + pad, float(width)), min(hi[1] + pad, float(height))
        bbox = (float(x0), float(y0), float(max(x1, x0 + 1.0)), float(max(y1, y0 + 1.0)))
    person = Person(
        joints3d=base.joints3d,
        conf=base.conf,
        joints2d=j2.astype(np.float32),
        bbox=bbox,
        det_score=det_score,
    )
    validate_person(person)
    return person


def _decode(image_rgb: np.ndarray) -> tuple[float, int]:
    r, g = int(image_rgb[0, 0, 0]), int(image_rgb[0, 0, 1])
    return r * 2.0 - 180.0, g


def _people(image_rgb: np.ndarray, boxes: Sequence[Box] | None) -> list[Person]:
    yaw, flags = _decode(image_rgb)
    h, w = image_rgb.shape[:2]
    raised = bool(flags & FLAG_RAISED_ARM)
    hidden = bool(flags & FLAG_HIDE_LEGS)
    raised_r = bool(flags & FLAG_RAISED_RIGHT_ARM)
    if boxes is not None:
        return [
            fake_person(
                yaw, raised_arm=raised, hide_legs=hidden, raised_right_arm=raised_r,
                width=w, height=h, box=b,
            )
            for b in boxes
        ]
    if flags & FLAG_NO_PERSON:
        return []
    people = [fake_person(
        yaw, raised_arm=raised, hide_legs=hidden, raised_right_arm=raised_r, width=w, height=h
    )]
    if flags & FLAG_SECOND_PERSON:
        people.append(
            fake_person(
                yaw, raised_arm=raised, hide_legs=hidden, raised_right_arm=raised_r,
                width=w, height=h, scale=0.5, center_x=0.8, det_score=0.8,
            )
        )
    return people


class FakeEngine:
    """Reads the pose from pixel (0, 0). Satisfies the PoseEngine protocol."""

    engine_id = "fake-v1"
    has_joint_conf = True

    def __init__(self) -> None:
        self.loaded = False
        self.device: str | None = None
        self.analyse_calls = 0

    def load(self, device: str) -> None:
        self.loaded = True
        self.device = device

    def analyse(self, image_rgb: np.ndarray, boxes: Sequence[Box] | None = None) -> list[Person]:
        if not self.loaded:
            raise RuntimeError("FakeEngine.analyse called before load()")
        self.analyse_calls += 1
        return _people(image_rgb, boxes)

    def unload(self) -> None:
        self.loaded = False


def make_fake_image(
    path: str | Path,
    yaw_deg: float,
    *,
    raised_arm: bool = False,
    hide_legs: bool = False,
    no_person: bool = False,
    second_person: bool = False,
    raised_right_arm: bool = False,
    size: tuple[int, int] = (96, 144),
) -> Path:
    """Write a small PNG that FakeEngine reads back as the given pose. Returns the path."""
    from PIL import Image, ImageDraw

    width, height = size
    yaw = ((yaw_deg + 180.0) % 360.0) - 180.0
    red = min(max(int(round((yaw + 180.0) / 2.0)), 0), 180)
    flags = (
        (FLAG_RAISED_ARM if raised_arm else 0)
        | (FLAG_HIDE_LEGS if hide_legs else 0)
        | (FLAG_NO_PERSON if no_person else 0)
        | (FLAG_SECOND_PERSON if second_person else 0)
        | (FLAG_RAISED_RIGHT_ARM if raised_right_arm else 0)
    )
    img = Image.new("RGB", (width, height), (235, 235, 235))
    img.putpixel((0, 0), (red, flags, 0))
    pixels = np.asarray(img)
    draw = ImageDraw.Draw(img)
    for person in _people(pixels, None):
        for a, b in _BONES:
            ia, ib = JOINT_INDEX[a], JOINT_INDEX[b]
            if person.conf[ia] > 0 and person.conf[ib] > 0:
                draw.line([tuple(person.joints2d[ia]), tuple(person.joints2d[ib])], fill=(40, 40, 40))
    img.putpixel((0, 0), (red, flags, 0))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, format="PNG")
    return out
