"""The pose skeleton picture: OpenPose order, colours and shapes, missing joints, flipping."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from posematch.contract import (
    CONF_THRESHOLD,
    JOINT_INDEX,
    SWAP_INDEX,
    Person,
    facing_camera_person,
    mirror_person,
)
from posematch.skeleton import COLORS, LIMBS, OPENPOSE_NAMES, draw_skeleton, joint_radius, openpose_points

W, H = 512, 768
BLACK = (0, 0, 0)

# Far enough apart that no joint touches another; the two arms differ. Facing the camera, so the
# person's right is on the image's left.
POSE = {
    "nose": (256, 100), "right_eye": (226, 70), "left_eye": (286, 70), "right_ear": (186, 90),
    "left_ear": (326, 90), "right_shoulder": (176, 200), "left_shoulder": (336, 200),
    "right_elbow": (90, 130), "right_wrist": (40, 40), "left_elbow": (380, 320),
    "left_wrist": (460, 420), "right_hip": (206, 430), "left_hip": (306, 430),
    "right_knee": (180, 580), "left_knee": (330, 580), "right_ankle": (160, 720),
    "left_ankle": (350, 720),
}


def _person(pose: dict = POSE, missing: tuple[str, ...] = ()) -> Person:
    joints2d = np.zeros((17, 2), dtype=np.float32)
    conf = np.ones(17, dtype=np.float32)
    for name, i in JOINT_INDEX.items():
        joints2d[i] = pose[name]
        if name in missing:
            conf[i] = 0.0
            joints2d[i] = np.nan
    return dataclasses.replace(facing_camera_person(), joints2d=joints2d, conf=conf)


def _at(image: np.ndarray, xy) -> tuple[int, ...]:
    return tuple(int(v) for v in image[int(xy[1]), int(xy[0])])


def _shade(color) -> tuple[int, ...]:
    return tuple(int(c * 0.6) for c in color)


def _points(person: Person) -> dict:
    return dict(zip(OPENPOSE_NAMES, openpose_points(person, W, H)))


def test_points_are_in_openpose_order():
    points = openpose_points(_person(), W, H)
    expected = {**POSE, "neck": (256, 200)}
    assert points == [expected[name] for name in OPENPOSE_NAMES]
    assert OPENPOSE_NAMES[:5] == ("nose", "neck", "right_shoulder", "right_elbow", "right_wrist")
    assert len(points) == len(COLORS) == 18 and len(LIMBS) == 17


def test_image_shape_and_joint_colors():
    person = _person()
    image = draw_skeleton(person, W, H)
    assert image.shape == (H, W, 3) and image.dtype == np.uint8 and image.flags.c_contiguous
    for point, color in zip(openpose_points(person, W, H), COLORS):
        assert _at(image, point) == color
    assert _at(image, (5, 700)) == BLACK


def test_limb_colors_at_the_middle():
    person = _person()
    image = draw_skeleton(person, W, H)
    points = openpose_points(person, W, H)
    for (a, b), color in zip(LIMBS, COLORS):
        middle = ((points[a][0] + points[b][0]) // 2, (points[a][1] + points[b][1]) // 2)
        assert _at(image, middle) == _shade(color), (OPENPOSE_NAMES[a], OPENPOSE_NAMES[b])


def test_radius_scales_with_the_shorter_side():
    assert joint_radius(512, 768) == 4
    assert joint_radius(2048, 1024) == 8
    assert joint_radius(100, 5000) == 2
    assert joint_radius(12000, 9000) == 70
    image = draw_skeleton(_person(), W, H)
    x, y = POSE["right_wrist"]
    assert _at(image, (x - 4, y)) == COLORS[4] and _at(image, (x - 6, y)) == BLACK


def test_a_missing_joint_takes_its_limbs_with_it():
    image = draw_skeleton(_person(missing=("right_elbow",)), W, H)
    assert _at(image, POSE["right_elbow"]) == BLACK
    assert _at(image, (133, 165)) == BLACK  # upper arm
    assert _at(image, (65, 85)) == BLACK  # forearm
    assert _at(image, POSE["right_wrist"]) == COLORS[4]


@pytest.mark.parametrize("shoulder", ["left_shoulder", "right_shoulder"])
def test_neck_needs_both_shoulders(shoulder):
    person = _person(missing=(shoulder,))
    assert _points(person)["neck"] is None
    image = draw_skeleton(person, W, H)
    assert _at(image, (256, 200)) == BLACK
    assert _at(image, (256, 150)) == BLACK  # neck to nose


def test_confidence_threshold():
    person = _person()
    person.conf[JOINT_INDEX["nose"]] = CONF_THRESHOLD
    person.conf[JOINT_INDEX["left_ear"]] = CONF_THRESHOLD - 0.01
    assert _points(person)["nose"] is not None
    assert _points(person)["left_ear"] is None


@pytest.mark.parametrize(
    "xy, inside",
    [((-0.5, 0), True), ((W - 0.5, H - 0.5), True), ((-1, 5), False), ((W, 5), False),
     ((5, -1), False), ((5, H), False), ((np.nan, 5), False), ((5, np.inf), False)],
)
def test_joints_outside_or_not_finite(xy, inside):
    person = _person({**POSE, "nose": xy})
    assert (_points(person)["nose"] is not None) == inside
    draw_skeleton(person, W, H)


def test_flipped_is_the_mirrored_picture_with_sides_swapped():
    person = _person()
    normal, flipped = draw_skeleton(person, W, H), draw_skeleton(person, W, H, flipped=True)
    # To the pixel: the normal skeleton with left and right names exchanged, turned over.
    exchanged = dataclasses.replace(person, joints2d=person.joints2d[SWAP_INDEX])
    assert np.array_equal(flipped, np.fliplr(draw_skeleton(exchanged, W, H)))
    # The person's right wrist was on the image's left; mirrored, that hand is on the image's right
    # and is now the person's left one, so it has the left wrist's colour, and the other way round.
    for before, after in (("right_wrist", "left_wrist"), ("left_wrist", "right_wrist"),
                          ("right_ankle", "left_ankle"), ("right_ear", "left_ear")):
        x, y = POSE[before]
        assert _at(normal, (x, y)) == COLORS[OPENPOSE_NAMES.index(before)]
        assert _at(flipped, (W - 1 - x, y)) == COLORS[OPENPOSE_NAMES.index(after)]
    # In both pictures the right arm's colour is on the person's right: for a person facing the
    # camera, the image's left.
    for image, image_points in ((normal, _points(person)), (flipped, _points(mirror_person(person, W)))):
        right, left = image_points["right_wrist"], image_points["left_wrist"]
        assert right[0] < left[0]
        assert _at(image, right) == COLORS[4] and _at(image, left) == COLORS[7]


def test_flipped_agrees_with_the_skeleton_of_the_mirrored_person():
    person = _person()
    flipped = draw_skeleton(person, W, H, flipped=True)
    mirrored = mirror_person(person, W)
    other = draw_skeleton(mirrored, W, H)
    for point, color in zip(openpose_points(mirrored, W, H), COLORS):
        assert _at(flipped, point) == color == _at(other, point)


def test_flipped_joint_on_a_half_pixel_stays_a_mirror():
    pose = {name: (100.5, 40.5) for name in JOINT_INDEX}
    person = _person(pose, missing=tuple(n for n in JOINT_INDEX if n != "nose"))
    normal = draw_skeleton(person, W, H)
    assert np.array_equal(draw_skeleton(person, W, H, flipped=True), np.fliplr(normal))


@pytest.mark.parametrize("flipped", [False, True])
def test_no_joints_is_plain_black(flipped):
    image = draw_skeleton(_person(missing=tuple(JOINT_INDEX)), 64, 48, flipped=flipped)
    assert image.shape == (48, 64, 3) and not image.any()


@pytest.mark.parametrize("width, height", [(1, 1), (1, 900), (900, 1)])
def test_tiny_pictures(width, height):
    person = _person({name: (0, 0) for name in JOINT_INDEX})
    image = draw_skeleton(person, width, height)
    assert image.shape == (height, width, 3) and image.dtype == np.uint8 and image.any()


def test_large_picture():
    scale = 8
    person = _person({name: (x * scale, y * scale) for name, (x, y) in POSE.items()})
    image = draw_skeleton(person, W * scale, H * scale)
    assert image.shape == (H * scale, W * scale, 3)
    for point, color in zip(openpose_points(person, W * scale, H * scale), COLORS):
        assert _at(image, point) == color
