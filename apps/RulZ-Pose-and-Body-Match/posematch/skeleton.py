"""The "pose skeleton": a found person drawn as the OpenPose picture that ControlNet reads.

18 points (the body joints of the shared format plus a neck), 17 limbs and one colour each, on black.
The point order, limb pairs, colours and shapes are those of the published drawing code of ControlNet's
OpenPose annotator (Apache-2.0, see THIRD_PARTY_NOTICES.md); ControlNet was trained on that picture, so
none of them may change. docs/joint-format.md explains the conventions.
"""

from __future__ import annotations

import math

import numpy as np

from posematch.contract import CONF_THRESHOLD, JOINT_INDEX, Person, mirror_person

# The OpenPose points in their order. "neck" is not in the shared format: it is the middle of the
# two shoulders.
OPENPOSE_NAMES: tuple[str, ...] = (
    "nose", "neck", "right_shoulder", "right_elbow", "right_wrist", "left_shoulder", "left_elbow",
    "left_wrist", "right_hip", "right_knee", "right_ankle", "left_hip", "left_knee", "left_ankle",
    "right_eye", "left_eye", "right_ear", "left_ear",
)
# The limbs as pairs of indices into OPENPOSE_NAMES, in drawing order: limb i gets colour i.
LIMBS: tuple[tuple[int, int], ...] = (
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12),
    (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
)
# RGB. One for each point; the first 17 are also the limbs' colours.
COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0),
    (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
    (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85),
)
LIMB_SHADE = 0.6  # a limb has this much of its colour, a joint all of it

_BASE_RADIUS = 4  # a joint's radius and a limb's half-width in a picture whose shorter side is 512
_BASE_SIDE = 512
_MIN_RADIUS = 2


def openpose_points(person: Person, width: int, height: int) -> list[tuple[float, float] | None]:
    """The person's 18 OpenPose points as (x, y) pixels of the upright picture, None where unknown.

    A joint is left out when its confidence is below CONF_THRESHOLD, when a coordinate is not finite,
    or when it lies outside the width x height picture (whose pixel centres run from 0 to width - 1,
    so half a pixel beyond them is still inside). The neck needs both shoulders.
    """

    def point(name: str) -> tuple[float, float] | None:
        i = JOINT_INDEX[name]
        x, y = float(person.joints2d[i, 0]), float(person.joints2d[i, 1])
        # Both comparisons are False for NaN.
        if not person.conf[i] >= CONF_THRESHOLD:
            return None
        if not (-0.5 <= x <= width - 0.5 and -0.5 <= y <= height - 0.5):
            return None
        return x, y

    points = [None if name == "neck" else point(name) for name in OPENPOSE_NAMES]
    right, left = (points[OPENPOSE_NAMES.index(n)] for n in ("right_shoulder", "left_shoulder"))
    if right is not None and left is not None:
        points[OPENPOSE_NAMES.index("neck")] = ((right[0] + left[0]) / 2, (right[1] + left[1]) / 2)
    return points


def joint_radius(width: int, height: int) -> int:
    """A joint's radius, which is also a limb's half-width: 4 pixels at a shorter side of 512, scaled
    with that side so that the lines survive being scaled down again, and never under 2."""
    return max(_MIN_RADIUS, round(_BASE_RADIUS * min(width, height) / _BASE_SIDE))


def draw_skeleton(person: Person, width: int, height: int, flipped: bool = False) -> np.ndarray:
    """The pose skeleton as an RGB uint8 image (height, width, 3) on black.

    width and height are those of the upright (EXIF-turned) picture that the person was found in.
    `flipped` draws the person of the mirrored picture (contract.mirror_person): x becomes
    width - 1 - x, and left and right change places, so the person's own right side keeps the right
    side's colours. The shapes are painted as in the unmirrored picture and the finished canvas is then
    turned over, so it lines up to the pixel with a mirrored copy: OpenCV does not rasterise an ellipse
    and its mirror image exactly alike.
    """
    import cv2  # only here: the window does not load OpenCV until a skeleton is wanted

    if flipped:
        person = mirror_person(person, width)
    found = openpose_points(person, width, height)
    if flipped:  # back to the unmirrored x; each point keeps the mirrored person's name and colour
        found = [None if p is None else (width - 1 - p[0], p[1]) for p in found]
    points = [None if p is None else (math.floor(p[0] + 0.5), math.floor(p[1] + 0.5)) for p in found]
    radius = joint_radius(width, height)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)  # drawn into directly: no second copy
    # All limbs first, then all joints on top, as the published code does.
    for (a, b), color in zip(LIMBS, COLORS):
        start, end = points[a], points[b]
        if start is None or end is None:
            continue
        dx, dy = start[0] - end[0], start[1] - end[1]
        middle = (int((start[0] + end[0]) / 2), int((start[1] + end[1]) / 2))
        axes = (int(math.hypot(dx, dy) / 2), radius)
        polygon = cv2.ellipse2Poly(middle, axes, int(math.degrees(math.atan2(dy, dx))), 0, 360, 1)
        cv2.fillConvexPoly(canvas, polygon, [int(c * LIMB_SHADE) for c in color])
    for centre, color in zip(points, COLORS):
        if centre is not None:
            cv2.circle(canvas, centre, radius, color, thickness=-1)
    if flipped:
        cv2.flip(canvas, 1, dst=canvas)  # in place
    return canvas
