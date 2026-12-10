"""Pins the conventions of the shared joint format. If one of these fails, left/right or
front/back is reversed somewhere and every score is wrong."""

import json

import numpy as np
import pytest

from posematch import contract as c


def _j(person, name):
    return person.joints3d[c.JOINT_INDEX[name]].astype(np.float64)


def test_joint_list_is_coco17():
    assert c.NUM_JOINTS == 17
    assert c.JOINT_NAMES[0] == "nose"
    assert c.JOINT_NAMES[5] == "left_shoulder"
    assert c.JOINT_NAMES[16] == "right_ankle"


def test_swap_index_pairs_left_with_right():
    for name, i in c.JOINT_INDEX.items():
        partner = c.JOINT_NAMES[c.SWAP_INDEX[i]]
        if name.startswith("left_"):
            assert partner == "right_" + name[5:]
        elif name.startswith("right_"):
            assert partner == "left_" + name[6:]
        else:
            assert partner == name
    assert np.array_equal(c.SWAP_INDEX[c.SWAP_INDEX], np.arange(c.NUM_JOINTS))


def test_fixture_is_valid_and_faces_the_camera():
    p = c.facing_camera_person()
    c.validate_person(p)
    # The person's own left appears on the image's right.
    assert _j(p, "left_shoulder")[0] > _j(p, "right_shoulder")[0]
    # y points down: the head is above the hips.
    assert _j(p, "nose")[1] < _j(p, "left_hip")[1]
    # z points away from the camera: the nose is nearer than the ears.
    mid_ear = (_j(p, "left_ear") + _j(p, "right_ear")) / 2
    assert _j(p, "nose")[2] < mid_ear[2]


def test_chest_normal_is_up_cross_right_and_points_at_camera():
    p = c.facing_camera_person()
    right = _j(p, "right_shoulder") - _j(p, "left_shoulder")
    pelvis = (_j(p, "left_hip") + _j(p, "right_hip")) / 2
    neck = (_j(p, "left_shoulder") + _j(p, "right_shoulder")) / 2
    up = neck - pelvis
    right /= np.linalg.norm(right)
    up /= np.linalg.norm(up)
    forward = np.cross(up, right)
    assert forward[2] < -0.99  # straight at the camera
    # (right, forward, up) as columns is a proper rotation, not a reflection.
    frame = np.stack([right, forward, up], axis=1)
    assert np.linalg.det(frame) == pytest.approx(1.0, abs=1e-6)


def test_fixture_passes_the_handedness_self_check():
    p = c.facing_camera_person()
    assert c.check_handedness(p)
    flipped_3d = p.joints3d.copy()
    flipped_3d[:, 0] *= -1
    wrong = c.Person(flipped_3d, p.conf, p.joints2d, p.bbox, p.det_score)
    assert not c.check_handedness(wrong)


def test_mirror_keeps_a_symmetric_pose_and_is_its_own_inverse():
    p = c.facing_camera_person()
    j3, _ = c.mirror_joints3d(p.joints3d, p.conf)
    assert np.allclose(j3, p.joints3d, atol=1e-6)  # the fixture is left-right symmetric
    # An asymmetric pose changes, and mirroring twice restores it.
    raised = p.joints3d.copy()
    raised[c.JOINT_INDEX["left_wrist"]] = (0.45, -0.75, -0.05)
    m3, mc = c.mirror_joints3d(raised, p.conf)
    assert np.allclose(m3[c.JOINT_INDEX["right_wrist"]], (-0.45, -0.75, -0.05), atol=1e-6)
    assert not np.allclose(m3, raised)
    back, _ = c.mirror_joints3d(m3, mc)
    assert np.allclose(back, raised, atol=1e-6)


def test_mirror_person_flips_pixels_and_stays_valid():
    width = c.FIXTURE_IMAGE_SIZE[0]
    p = c.facing_camera_person()
    m = c.mirror_person(p, width)
    c.validate_person(m)
    assert c.check_handedness(m)
    li, ri = c.JOINT_INDEX["left_wrist"], c.JOINT_INDEX["right_wrist"]
    assert m.joints2d[li, 0] == pytest.approx((width - 1) - p.joints2d[ri, 0])
    assert m.bbox[0] == pytest.approx((width - 1) - p.bbox[2])


def test_mirror_carries_confidence_with_the_joint():
    p = c.facing_camera_person()
    conf = p.conf.copy()
    conf[c.JOINT_INDEX["left_ankle"]] = 0.0
    _, mc = c.mirror_joints3d(p.joints3d, conf)
    assert mc[c.JOINT_INDEX["right_ankle"]] == 0.0
    assert mc[c.JOINT_INDEX["left_ankle"]] == 1.0


def test_validate_rejects_broken_records():
    p = c.facing_camera_person()
    with pytest.raises(ValueError):
        c.validate_person(c.Person(p.joints3d.astype(np.float64), p.conf, p.joints2d, p.bbox, 1.0))
    bad = p.joints3d.copy()
    bad[3] = np.nan
    with pytest.raises(ValueError):
        c.validate_person(c.Person(bad, p.conf, p.joints2d, p.bbox, 1.0))
    with pytest.raises(ValueError):
        c.validate_person(c.Person(p.joints3d, p.conf, p.joints2d, (10, 10, 5, 20), 1.0))
    # NaN is allowed where the confidence is 0.
    conf = p.conf.copy()
    conf[3] = 0.0
    c.validate_person(c.Person(bad, conf, p.joints2d, p.bbox, 1.0))


def test_json_round_trip_writes_null_for_missing_joints():
    p = c.facing_camera_person()
    j3 = p.joints3d.copy()
    j2 = p.joints2d.copy()
    conf = p.conf.copy()
    j3[7] = np.nan
    j2[7] = np.nan
    conf[7] = 0.0
    person = c.Person(j3, conf, j2, p.bbox, 0.9)
    text = json.dumps(c.person_to_dict(person), allow_nan=False)  # fails if NaN leaks through
    assert "null" in text
    back = c.person_from_dict(json.loads(text))
    c.validate_person(back)
    assert np.isnan(back.joints3d[7]).all()
    assert np.allclose(back.joints3d[conf > 0], person.joints3d[conf > 0])
    assert back.det_score == pytest.approx(0.9)


def test_view_align_rotation():
    assert np.allclose(c.view_align_rotation((0, 0, 5)), np.eye(3))
    center = np.array([1.0, -0.5, 3.0])
    rot = c.view_align_rotation(center)
    assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-9)
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-9)
    aligned = rot @ (center / np.linalg.norm(center))
    assert np.allclose(aligned, (0, 0, 1), atol=1e-9)
    with pytest.raises(ValueError):
        c.view_align_rotation((0, 0, -1))
    # Shortest rotation: its angle equals the angle between the line of sight and +z.
    angle = np.degrees(np.arccos((np.trace(rot) - 1) / 2))
    expected = np.degrees(np.arccos(center[2] / np.linalg.norm(center)))
    assert angle == pytest.approx(expected, abs=1e-6)


def test_view_align_keeps_missing_joints_missing():
    joints = np.full((c.NUM_JOINTS, 3), np.nan, dtype=np.float32)
    joints[0] = (1.0, 0.0, 3.0)
    out = c.view_align(joints, (1.0, 0.0, 3.0))
    assert out.dtype == np.float32
    assert np.allclose(out[0], (0.0, 0.0, np.sqrt(10.0)), atol=1e-5)
    assert np.isnan(out[1]).all()
