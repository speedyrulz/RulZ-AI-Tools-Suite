"""Proves the thirteen properties of docs/scoring.md section 12 on synthetic skeletons.

Expected values come from the definitions in the spec, not from the scorer's own output.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from posematch.contract import (
    JOINT_INDEX,
    LIMB_NAMES,
    PairScore,
    Person,
    ScoreWeights,
    facing_camera_person,
    mirror_joints3d,
    person_from_joints3d,
)
from posematch.scoring import facing_of, params, score_pair, score_pair_2d
from posematch.scoring.frame import FULL, UPPER, torso_frame, visible_mask

J = JOINT_INDEX
BASE = facing_camera_person()
TOL = 1e-3  # float32 joints: angles agree to about 1e-3 degrees


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def rot_x(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_y(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_z(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def rot_axis(axis, deg: float) -> np.ndarray:
    """Rodrigues rotation about an arbitrary axis."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = math.radians(deg)
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * (k @ k)


def pelvis_of(joints: np.ndarray) -> np.ndarray:
    return (joints[J["left_hip"]].astype(np.float64) + joints[J["right_hip"]]) / 2.0


def rotated(p: Person, rot: np.ndarray) -> Person:
    """The person turned by `rot` about their pelvis (confidences kept)."""
    j = p.joints3d.astype(np.float64)
    pel = pelvis_of(j)
    return person_from_joints3d(((j - pel) @ rot.T + pel).astype(np.float32), p.conf)


def moved_joint(p: Person, name: str, new_xyz) -> Person:
    j = p.joints3d.copy()
    j[J[name]] = new_xyz
    return person_from_joints3d(j, p.conf)


def hidden(p: Person, *names: str, nan: bool = True) -> Person:
    """Confidence 0 for the named joints, with NaN coordinates unless `nan` is False."""
    j, c = p.joints3d.copy(), p.conf.copy()
    for n in names:
        c[J[n]] = 0.0
        if nan:
            j[J[n]] = np.nan
    return person_from_joints3d(j, c)


def with_conf(p: Person, **conf: float) -> Person:
    c = p.conf.copy()
    for n, v in conf.items():
        c[J[n]] = v
    return person_from_joints3d(p.joints3d, c)


def mirrored_person(p: Person) -> Person:
    j, c = mirror_joints3d(p.joints3d, p.conf)
    return person_from_joints3d(j, c)


def asym(p: Person = BASE) -> Person:
    """An asymmetric pose: left arm raised and bent, right leg stepping out."""
    p = moved_joint(p, "left_elbow", (0.35, -0.60, -0.05))
    p = moved_joint(p, "left_wrist", (0.45, -0.85, -0.20))
    p = moved_joint(p, "right_knee", (-0.20, 0.40, -0.20))
    return moved_joint(p, "right_ankle", (-0.25, 0.80, 0.10))


def limb(ps: PairScore, name: str):
    return ps.limbs[LIMB_NAMES.index(name)]


def compared_names(ps: PairScore) -> set[str]:
    return {l.name for l in ps.limbs if l.compared}


def numbers_of(ps: PairScore) -> list[float]:
    out = [ps.total, ps.pose, ps.facing, ps.facing_angle_deg]
    for l in ps.limbs:
        out += [l.angle_deg, l.score, l.weight]
    return [v for v in out if v is not None]


def assert_no_nan(ps: PairScore) -> None:
    assert not any(math.isnan(v) for v in numbers_of(ps))


def assert_not_enough_body(ps: PairScore) -> None:
    assert ps.status == "not_enough_body"
    assert ps.total is None and ps.pose is None and ps.facing is None
    assert ps.facing_angle_deg is None
    assert ps.mirrored is False and ps.facing_uncertain is False
    assert ps.limbs_compared == 0
    assert [l.name for l in ps.limbs] == list(LIMB_NAMES)
    for l in ps.limbs:
        assert (l.compared, l.angle_deg, l.score, l.weight) == (False, None, None, 0.0)


def assert_same_scores(a: PairScore, b: PairScore, tol: float = TOL) -> None:
    assert a.status == b.status
    if a.status != "ok":
        return
    assert len(numbers_of(a)) == len(numbers_of(b))
    for x, y in zip(numbers_of(a), numbers_of(b)):
        assert x == pytest.approx(y, abs=tol)
    assert [l.compared for l in a.limbs] == [l.compared for l in b.limbs]
    assert a.limbs_compared == b.limbs_compared
    assert a.facing_uncertain == b.facing_uncertain


def random_pose(rng: np.random.Generator, sigma: float = 0.03) -> np.ndarray:
    """The facing-camera skeleton with random joint noise: a plausible, valid torso."""
    return (BASE.joints3d + rng.normal(0.0, sigma, BASE.joints3d.shape)).astype(np.float32)


def random_rotation(rng: np.random.Generator) -> tuple[np.ndarray, float]:
    axis = rng.normal(size=3)
    deg = float(rng.uniform(5.0, 175.0))
    return rot_axis(axis, deg), deg


# --------------------------------------------------------------------------------------------
# 1. A person against themselves
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("person", [BASE, asym()], ids=["plain", "asymmetric"])
def test_self_score_is_perfect(person):
    ps = score_pair(person, person)
    assert ps.status == "ok"
    assert ps.total == pytest.approx(100.0, abs=TOL)
    assert ps.pose == pytest.approx(100.0, abs=TOL)
    assert ps.facing == pytest.approx(100.0, abs=TOL)
    assert ps.facing_angle_deg == pytest.approx(0.0, abs=TOL)
    assert ps.mirrored is False
    assert ps.limbs_compared == 10
    assert [l.name for l in ps.limbs] == list(LIMB_NAMES)
    assert all(l.compared and l.score == pytest.approx(100.0, abs=TOL) for l in ps.limbs)
    assert ps.facing_uncertain is False


def test_limb_weights_are_base_weight_times_lowest_confidence():
    q = with_conf(BASE, left_elbow=0.8, nose=0.9)
    r = with_conf(BASE, left_elbow=0.5, left_ear=0.4)
    ps = score_pair(q, r, allow_mirror=False)
    assert limb(ps, "right_thigh").weight == pytest.approx(1.0)
    assert limb(ps, "left_upper_arm").weight == pytest.approx(0.5)  # min(0.8, 0.5, 1, 1)
    assert limb(ps, "left_forearm").weight == pytest.approx(0.5)
    assert limb(ps, "head").weight == pytest.approx(params.HEAD_WEIGHT * 0.4)  # ears mode


# --------------------------------------------------------------------------------------------
# 2. Turning the whole reference
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("axis", [(0, 1, 0), (1, 0, 0), (0, 0, 1), (1, 2, -0.5), (-1, 1, 1)])
@pytest.mark.parametrize("deg", [10.0, 35.0, 90.0, 140.0])
def test_turning_reference_gives_that_facing_angle_full_mode(axis, deg):
    ref = rotated(BASE, rot_axis(axis, deg))
    ps = score_pair(BASE, ref, allow_mirror=False)
    assert ps.pose == pytest.approx(100.0, abs=TOL)
    assert ps.facing_angle_deg == pytest.approx(deg, abs=TOL)
    assert ps.facing == pytest.approx(100.0 * max(0.0, 1.0 - deg / 120.0), abs=TOL)


@pytest.mark.parametrize("deg", [-120.0, -30.0, 25.0, 70.0, 170.0])
def test_turning_about_vertical_in_upper_mode(deg):
    q = hidden(BASE, "left_hip", "right_hip")
    ref = rotated(hidden(BASE, "left_hip", "right_hip", nan=False), rot_y(deg))
    ps = score_pair(q, ref, allow_mirror=False)
    assert limb(ps, "torso_twist").compared is False
    assert ps.pose == pytest.approx(100.0, abs=TOL)
    assert ps.facing_angle_deg == pytest.approx(abs(deg), abs=TOL)


def test_random_rotations_keep_pose_and_give_rotation_angle():
    rng = np.random.default_rng(12345)
    for _ in range(40):
        joints = random_pose(rng)
        rot, deg = random_rotation(rng)
        q = person_from_joints3d(joints)
        r = rotated(q, rot)
        ps = score_pair(q, r, allow_mirror=False)
        assert ps.status == "ok"
        assert ps.pose == pytest.approx(100.0, abs=1e-2)
        assert ps.facing_angle_deg == pytest.approx(deg, abs=1e-2)


def test_random_vertical_turns_in_upper_mode():
    rng = np.random.default_rng(777)
    for _ in range(25):
        joints = random_pose(rng)
        deg = float(rng.uniform(-175, 175))
        c = np.ones(17, dtype=np.float32)
        c[[J["left_hip"], J["right_hip"]]] = 0.0
        q = person_from_joints3d(joints, c)
        r = rotated(q, rot_y(deg))
        ps = score_pair(q, r, allow_mirror=False)
        assert ps.pose == pytest.approx(100.0, abs=1e-2)
        assert ps.facing_angle_deg == pytest.approx(abs(deg), abs=1e-2)


# --------------------------------------------------------------------------------------------
# 3. Scaling and moving
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [0.1, 1.0, 2.5, 40.0])
def test_scale_and_translation_change_nothing(scale):
    ref0 = rotated(asym(), rot_axis((1.0, 1.0, 0.0), 30))
    base = score_pair(asym(), ref0)
    # The shift grows with the scale so that float32 rounding stays proportionally the same.
    j = ref0.joints3d.astype(np.float64) * scale + scale * np.array([0.3, -0.7, 1.1])
    ref = person_from_joints3d(j.astype(np.float32), ref0.conf)
    assert_same_scores(base, score_pair(asym(), ref), tol=5e-3)
    assert_same_scores(score_pair_2d(asym(), ref0), score_pair_2d(asym(), ref), tol=5e-3)


# --------------------------------------------------------------------------------------------
# 4. Mirror image
# --------------------------------------------------------------------------------------------


def test_asymmetric_pose_against_its_mirror():
    q = asym()
    ref = mirrored_person(q)
    with_mirror = score_pair(q, ref, allow_mirror=True)
    without = score_pair(q, ref, allow_mirror=False)
    assert with_mirror.mirrored is True
    assert with_mirror.total == pytest.approx(100.0, abs=TOL)
    assert with_mirror.pose == pytest.approx(100.0, abs=TOL)
    assert without.mirrored is False
    assert without.total < 90.0


def test_symmetric_pose_is_never_mirrored():
    assert score_pair(BASE, BASE, allow_mirror=True).mirrored is False
    q = asym()
    ps = score_pair(q, q, allow_mirror=True)
    assert ps.mirrored is False and ps.total == pytest.approx(100.0, abs=TOL)


def test_2d_mirror():
    q = asym()
    ref = mirrored_person(q)
    on = score_pair_2d(q, ref, allow_mirror=True)
    off = score_pair_2d(q, ref, allow_mirror=False)
    assert on.mirrored is True and on.pose == pytest.approx(100.0, abs=TOL)
    assert off.mirrored is False and off.pose < 90.0


# --------------------------------------------------------------------------------------------
# 5. One limb moved by a known angle
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("deg", [15.0, 40.0, 75.0, 120.0])
def test_moving_one_limb_changes_only_that_limb(deg):
    elbow = BASE.joints3d[J["left_elbow"]].astype(np.float64)
    wrist = BASE.joints3d[J["left_wrist"]].astype(np.float64)
    seg = wrist - elbow
    axis = np.cross(seg, (0.0, 0.0, 1.0))  # perpendicular to the segment: turns it by exactly deg
    new_wrist = elbow + rot_axis(axis, deg) @ seg
    ref = moved_joint(BASE, "left_wrist", new_wrist.astype(np.float32))
    ps = score_pair(BASE, ref, allow_mirror=False)
    for l in ps.limbs:
        if l.name == "left_forearm":
            assert l.angle_deg == pytest.approx(deg, abs=TOL)
            assert l.score == pytest.approx(100.0 * max(0.0, 1.0 - deg / 90.0), abs=TOL)
        else:
            assert l.angle_deg == pytest.approx(0.0, abs=TOL)
            assert l.score == pytest.approx(100.0, abs=TOL)
    # Pose is the weighted mean: nine unit weights (seven other segments, torso twist, and
    # the moved forearm) and the head at 0.5, so the total weight is 9.5.
    expected = (9.5 * 100.0 - 100.0 * min(1.0, deg / 90.0)) / 9.5
    assert ps.pose == pytest.approx(expected, abs=TOL)
    assert ps.facing == pytest.approx(100.0, abs=TOL)


def test_moving_the_head_changes_only_the_head_limb():
    q = hidden(BASE, "left_ear", "right_ear", nan=False)
    neck = np.array([0.0, -0.5, 0.0])
    nose = BASE.joints3d[J["nose"]].astype(np.float64)
    seg = nose - neck
    new_nose = (neck + rot_axis(np.cross(seg, (0.0, 0.0, 1.0)), 45.0) @ seg).astype(np.float32)
    ref = moved_joint(q, "nose", new_nose)  # nose mode: neck to nose, turned 45 degrees
    ps = score_pair(q, ref, allow_mirror=False)
    assert limb(ps, "head").angle_deg == pytest.approx(45.0, abs=TOL)
    for l in ps.limbs:
        if l.name != "head":
            assert l.angle_deg == pytest.approx(0.0, abs=TOL)


# --------------------------------------------------------------------------------------------
# 6. Missing joints
# --------------------------------------------------------------------------------------------

# Limbs that disappear when the joint is missing. A missing ear leaves the nose, so the head
# stays compared (nose mode) and nothing disappears.
GONE = {
    "left_elbow": {"left_upper_arm", "left_forearm"},
    "right_wrist": {"right_forearm"},
    "left_knee": {"left_thigh", "left_shin"},
    "right_ankle": {"right_shin"},
    "right_hip": {"right_thigh", "torso_twist"},
    "left_ear": set(),
}


@pytest.mark.parametrize("name", sorted(GONE))
@pytest.mark.parametrize("who", ["query", "ref"])
def test_missing_joint_removes_exactly_the_limbs_that_read_it(name, who):
    q, r = asym(), asym()
    if who == "query":
        q = hidden(q, name)
    else:
        r = hidden(r, name)
    ps = score_pair(q, r, allow_mirror=False)
    assert_no_nan(ps)
    assert compared_names(ps) == set(LIMB_NAMES) - GONE[name]
    assert ps.limbs_compared == 10 - len(GONE[name])


def test_missing_nose_and_ears_removes_the_head():
    ps = score_pair(hidden(BASE, "nose", "left_ear"), BASE, allow_mirror=False)
    assert compared_names(ps) == set(LIMB_NAMES) - {"head"}


@pytest.mark.parametrize("name", ["left_wrist", "right_knee", "left_hip", "nose", "left_ear"])
def test_nan_missing_joint_equals_zero_confidence_with_ordinary_coordinates(name):
    q = asym()
    r = rotated(asym(), rot_axis((0.3, 1.0, 0.2), 25))
    assert_no_nan(score_pair(hidden(q, name, nan=True), r))
    assert score_pair(hidden(q, name, nan=True), r) == score_pair(hidden(q, name, nan=False), r)
    assert score_pair(q, hidden(r, name, nan=True)) == score_pair(q, hidden(r, name, nan=False))
    assert score_pair_2d(hidden(q, name, nan=True), r) == score_pair_2d(
        hidden(q, name, nan=False), r
    )


def test_visible_joint_with_nan_coordinates_is_not_used():
    j = BASE.joints3d.copy()
    j[J["left_wrist"]] = np.nan
    p = person_from_joints3d(j, BASE.conf)  # conf 1 but NaN: contract violation, must not leak
    ps = score_pair(BASE, p, allow_mirror=False)
    assert_no_nan(ps)
    assert "left_forearm" not in compared_names(ps)


def test_no_nan_anywhere_with_random_missing_joints():
    rng = np.random.default_rng(2024)
    for _ in range(300):
        people = []
        for _k in range(2):
            j = random_pose(rng, 0.05)
            c = rng.uniform(0.0, 1.0, 17).astype(np.float32)
            c[rng.random(17) < 0.35] = 0.0
            j[c == 0.0] = np.nan
            people.append(person_from_joints3d(j, c))
        q, r = people
        for fn in (score_pair, score_pair_2d):
            for mirror in (True, False):
                ps = fn(q, r, allow_mirror=mirror)
                assert_no_nan(ps)
                assert len(ps.limbs) == 10
                assert ps.limbs_compared == len(compared_names(ps))
                if ps.status == "ok":
                    assert ps.limbs_compared >= params.MIN_LIMBS
                    assert 0.0 <= ps.total <= 100.0 and 0.0 <= ps.pose <= 100.0
                else:
                    assert_not_enough_body(ps)
        f = facing_of(q)
        if f is not None:
            assert not any(math.isnan(v) for v in (f.yaw_deg, f.pitch_deg))


# --------------------------------------------------------------------------------------------
# 7. Head mode and torso mode are chosen for the pair
# --------------------------------------------------------------------------------------------


def test_head_uses_ears_when_both_people_have_both_ears():
    ref = moved_joint(BASE, "nose", (0.3, -0.62, -0.05))  # nose moved: ears mode must not care
    ps = score_pair(BASE, ref, allow_mirror=False)
    assert limb(ps, "head").compared and limb(ps, "head").angle_deg == pytest.approx(0, abs=TOL)


@pytest.mark.parametrize("who", ["query", "ref"])
def test_one_missing_ear_in_either_person_switches_the_pair_to_nose(who):
    moved = moved_joint(BASE, "nose", (0.3, -0.62, -0.05))
    q, r = BASE, moved
    if who == "query":
        q = hidden(q, "left_ear")
    else:
        r = hidden(r, "left_ear")
    ps = score_pair(q, r, allow_mirror=False)
    neck = np.array([0.0, -0.5, 0.0])
    a = np.array([0.0, -0.68, -0.09]) - neck
    b = np.array([0.3, -0.62, -0.05]) - neck
    expected = math.degrees(math.acos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
    assert limb(ps, "head").angle_deg == pytest.approx(expected, abs=TOL)


def test_head_not_compared_without_ears_and_nose_in_both():
    q = hidden(BASE, "left_ear", "nose")
    ps = score_pair(q, BASE, allow_mirror=False)
    assert not limb(ps, "head").compared and limb(ps, "head").weight == 0.0
    assert ps.limbs_compared == 9


def test_torso_mode_is_full_only_when_all_four_are_visible_in_both_people():
    ref = rotated(BASE, rot_x(30.0))
    full = score_pair(BASE, ref, allow_mirror=False)
    assert full.facing_angle_deg == pytest.approx(30.0, abs=TOL)
    assert limb(full, "torso_twist").compared
    # A hip missing in ONE person: the pair uses upper mode for both. In upper mode the image's
    # up stands in for the spine, so a turn about x (the shoulder line) is not seen at all.
    for q, r in ((hidden(BASE, "left_hip"), ref), (ref, hidden(BASE, "right_hip"))):
        ps = score_pair(q, r, allow_mirror=False)
        assert not limb(ps, "torso_twist").compared
        assert ps.facing_angle_deg == pytest.approx(0.0, abs=TOL)


def test_frames_in_each_mode():
    j = BASE.joints3d.astype(np.float64)
    vis = visible_mask(j, BASE.conf)
    for mode in (FULL, UPPER):
        fr = torso_frame(j, vis, mode)
        assert np.linalg.det(fr.matrix) == pytest.approx(1.0, abs=1e-9)
        assert np.allclose(fr.forward, (0, 0, -1), atol=1e-9)
        assert np.allclose(fr.right, (-1, 0, 0), atol=1e-9)
        assert np.allclose(fr.up, (0, -1, 0), atol=1e-9)


# --------------------------------------------------------------------------------------------
# 8. Not enough body
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["left_shoulder", "right_shoulder"])
@pytest.mark.parametrize("who", ["query", "ref"])
def test_missing_shoulder_gives_not_enough_body(name, who):
    p = hidden(BASE, name)
    q, r = (p, BASE) if who == "query" else (BASE, p)
    for mirror in (True, False):
        assert_not_enough_body(score_pair(q, r, allow_mirror=mirror))
        assert_not_enough_body(score_pair_2d(q, r, allow_mirror=mirror))


def test_too_few_limbs_gives_not_enough_body():
    keep = ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow"]
    c = np.zeros(17, dtype=np.float32)
    c[[J[n] for n in keep]] = 1.0
    p = person_from_joints3d(np.where(c[:, None] > 0, BASE.joints3d, np.nan), c)
    assert_not_enough_body(score_pair(p, p))  # two upper arms only: below MIN_LIMBS
    c[J["nose"]] = 1.0  # head in nose mode makes the third limb
    p3 = person_from_joints3d(np.where(c[:, None] > 0, BASE.joints3d, np.nan), c)
    ps = score_pair(p3, p3)
    assert ps.status == "ok" and ps.limbs_compared == 3


def test_degenerate_shoulders_give_not_enough_body():
    j = BASE.joints3d.copy()
    j[J["left_shoulder"]] = j[J["right_shoulder"]]
    assert_not_enough_body(score_pair(person_from_joints3d(j), BASE))


def test_inputs_are_not_modified():
    q = hidden(asym(), "left_wrist")
    r = rotated(asym(), rot_y(40))
    before = [a.copy() for a in (q.joints3d, q.conf, r.joints3d, r.conf)]
    score_pair(q, r)
    score_pair_2d(q, r)
    facing_of(q)
    after = (q.joints3d, q.conf, r.joints3d, r.conf)
    for b, a in zip(before, after):
        assert np.array_equal(a, b, equal_nan=True)


# --------------------------------------------------------------------------------------------
# 9. Symmetry in query and reference
# --------------------------------------------------------------------------------------------


def test_swapping_query_and_reference_gives_same_scores_without_mirroring():
    rng = np.random.default_rng(99)
    for _ in range(40):
        people = []
        for _k in range(2):
            rot, _deg = random_rotation(rng)
            p = rotated(person_from_joints3d(random_pose(rng, 0.06)), rot)
            c = rng.uniform(0.3, 1.0, 17).astype(np.float32)
            c[rng.random(17) < 0.15] = 0.0
            people.append(person_from_joints3d(np.where(c[:, None] > 0, p.joints3d, np.nan), c))
        a, b = people
        for fn in (score_pair, score_pair_2d):
            assert_same_scores(fn(a, b, allow_mirror=False), fn(b, a, allow_mirror=False))


def test_swap_symmetry_on_a_known_pair():
    a, b = asym(), rotated(BASE, rot_axis((0, 1, 1.0), 50))
    assert_same_scores(score_pair(a, b, allow_mirror=False), score_pair(b, a, allow_mirror=False))


# --------------------------------------------------------------------------------------------
# 10. Facing of one person
# --------------------------------------------------------------------------------------------


def test_facing_camera_skeleton_conventions():
    j = BASE.joints3d.astype(np.float64)
    fr = torso_frame(j, visible_mask(j, BASE.conf), FULL)
    assert np.allclose(fr.forward, (0, 0, -1), atol=1e-9)
    assert np.linalg.det(fr.matrix) == pytest.approx(1.0, abs=1e-9)
    f = facing_of(BASE)
    assert f.yaw_deg == pytest.approx(0.0, abs=1e-6)
    assert f.pitch_deg == pytest.approx(0.0, abs=1e-6)
    assert f.label == "facing camera"
    assert f.uncertain is False


def test_chest_toward_image_right_is_plus_90_profile():
    # Ry(theta) maps (0, 0, -1) to (-sin, 0, -cos): theta = -90 turns the chest to +x.
    rot = rot_y(-90.0)
    assert np.allclose(rot @ np.array([0.0, 0.0, -1.0]), (1.0, 0.0, 0.0), atol=1e-12)
    p = rotated(BASE, rot)
    j = p.joints3d.astype(np.float64)
    fr = torso_frame(j, visible_mask(j, p.conf), FULL)
    assert np.allclose(fr.forward, (1, 0, 0), atol=1e-6)
    f = facing_of(p)
    assert f.yaw_deg == pytest.approx(90.0, abs=1e-3)
    assert f.label == "profile, toward image right"
    left = facing_of(rotated(BASE, rot_y(90.0)))
    assert left.yaw_deg == pytest.approx(-90.0, abs=1e-3)
    assert left.label == "profile, toward image left"


@pytest.mark.parametrize(
    "yaw,label",
    [
        (0, "facing camera"),
        (20, "facing camera"),
        (-20, "facing camera"),
        (25, "three-quarter, toward image right"),
        (-45, "three-quarter, toward image left"),
        (65, "three-quarter, toward image right"),
        (70, "profile, toward image right"),
        (-110, "profile, toward image left"),
        (115, "back three-quarter, toward image right"),
        (-155, "back three-quarter, toward image left"),
        (160, "facing away"),
        (-175, "facing away"),
        (180, "facing away"),
    ],
)
def test_yaw_and_label_table(yaw, label):
    # The chest direction for yaw psi is (sin psi, 0, -cos psi): that is Ry(-psi) applied to
    # the facing-camera chest direction.
    f = facing_of(rotated(BASE, rot_y(-yaw)))
    if abs(yaw) == 180:
        assert abs(f.yaw_deg) == pytest.approx(180.0, abs=1e-3)
    else:
        assert f.yaw_deg == pytest.approx(yaw, abs=1e-3)
    assert f.label == label


def test_pitch_positive_when_chest_tips_up_toward_image_top():
    # Image y points down, so a chest normal tipped to the top has forward.y < 0.
    p = rotated(BASE, rot_x(-20.0))
    j = p.joints3d.astype(np.float64)
    assert torso_frame(j, visible_mask(j, p.conf), FULL).forward[1] < 0
    assert facing_of(p).pitch_deg == pytest.approx(20.0, abs=1e-3)
    assert facing_of(rotated(BASE, rot_x(20.0))).pitch_deg == pytest.approx(-20.0, abs=1e-3)


def test_facing_of_modes_and_none():
    assert facing_of(hidden(BASE, "left_hip", "right_hip")).yaw_deg == pytest.approx(0, abs=1e-6)
    assert facing_of(hidden(BASE, "left_shoulder")) is None
    assert facing_of(hidden(BASE, "right_shoulder", "left_hip")) is None
    j = BASE.joints3d.copy()
    j[J["left_shoulder"]] = j[J["right_shoulder"]]
    assert facing_of(person_from_joints3d(j)) is None


# --------------------------------------------------------------------------------------------
# 11. Front/back sanity check
# --------------------------------------------------------------------------------------------


def swapped_sides(p: Person) -> Person:
    """Left and right shoulders and hips exchanged, everything else left in place."""
    j = p.joints3d.copy()
    for a, b in (("left_shoulder", "right_shoulder"), ("left_hip", "right_hip")):
        j[[J[a], J[b]]] = j[[J[b], J[a]]]
    return person_from_joints3d(j, p.conf)


def test_front_back_check_fires_for_swapped_sides_with_visible_face():
    p = swapped_sides(BASE)
    f = facing_of(p)
    assert f.uncertain is True
    assert abs(f.yaw_deg) == pytest.approx(180.0, abs=1e-3)
    assert score_pair(p, BASE, allow_mirror=False).facing_uncertain is True
    assert score_pair(BASE, p, allow_mirror=False).facing_uncertain is True


def test_front_back_check_quiet_for_plain_and_true_back_views():
    assert facing_of(BASE).uncertain is False
    assert score_pair(BASE, BASE).facing_uncertain is False
    back = rotated(BASE, rot_y(180.0))
    for conf in (0.0, 0.5):  # no visible face: a true back view
        p = with_conf(back, nose=conf, left_eye=conf, right_eye=conf)
        assert facing_of(p).uncertain is False
        assert score_pair(BASE, p, allow_mirror=False).facing_uncertain is False


def test_front_back_check_needs_all_three_face_joints_clear():
    assert facing_of(swapped_sides(BASE)).uncertain is True
    assert facing_of(with_conf(swapped_sides(BASE), left_eye=0.5)).uncertain is False
    # Boundary: exactly FACE_HIGH_CONF counts as clearly visible ("at or above").
    p = with_conf(swapped_sides(BASE), nose=params.FACE_HIGH_CONF)
    assert facing_of(p).uncertain is True


def test_front_back_check_applies_to_the_reference_as_scored_when_mirrored():
    p = swapped_sides(asym())
    ps = score_pair(BASE, mirrored_person(p), allow_mirror=True)
    assert ps.facing_uncertain is True


def _chest_away_people():
    """Two people with the chest away from the camera and every confidence 1.0."""
    return {
        "true back view": rotated(BASE, rot_y(180.0)),
        "swapped sides": swapped_sides(BASE),
    }


@pytest.mark.parametrize("kind", ["true back view", "swapped sides"])
def test_front_back_check_is_not_run_without_joint_confidence(kind):
    p = _chest_away_people()[kind]
    assert (p.conf == 1.0).all()
    default = facing_of(p)
    assert default.uncertain is True
    with_flag = facing_of(p, has_joint_conf=True)
    assert with_flag.uncertain is True
    off = facing_of(p, has_joint_conf=False)
    assert off.uncertain is False
    for other in (with_flag, off):
        assert (other.yaw_deg, other.pitch_deg, other.label) == (
            default.yaw_deg, default.pitch_deg, default.label
        )


@pytest.mark.parametrize("kind", ["true back view", "swapped sides"])
def test_score_pair_without_joint_confidence_never_sets_the_mark(kind):
    p = _chest_away_people()[kind]
    for q, r in ((p, BASE), (BASE, p)):
        on = score_pair(q, r, allow_mirror=False)
        off = score_pair(q, r, allow_mirror=False, has_joint_conf=False)
        assert on.status == "ok" and on.facing_uncertain is True
        assert off.facing_uncertain is False
        assert dataclasses.replace(off, facing_uncertain=True) == on


def test_no_joint_confidence_also_applies_to_the_mirrored_pass():
    p = swapped_sides(asym())
    ref = mirrored_person(p)
    assert score_pair(BASE, ref, allow_mirror=True).facing_uncertain is True
    off = score_pair(BASE, ref, allow_mirror=True, has_joint_conf=False)
    assert off.facing_uncertain is False
    # A pair where the mirrored pass is the one that is returned.
    on = score_pair(p, ref, allow_mirror=True)
    off = score_pair(p, ref, allow_mirror=True, has_joint_conf=False)
    assert on.mirrored is True and on.facing_uncertain is True
    assert off.mirrored is True and off.facing_uncertain is False
    assert dataclasses.replace(off, facing_uncertain=True) == on


def test_has_joint_conf_is_keyword_only():
    with pytest.raises(TypeError):
        score_pair(BASE, BASE, ScoreWeights(), True, False)
    with pytest.raises(TypeError):
        facing_of(BASE, False)


# --------------------------------------------------------------------------------------------
# 12. Weights and combine rules
# --------------------------------------------------------------------------------------------


def _pair_with_known_scores():
    ref = rotated(BASE, rot_y(60.0))
    ref = moved_joint(ref, "left_wrist", ref.joints3d[J["left_elbow"]] + np.array([0.3, 0.0, 0.0]))
    return BASE, ref


@pytest.mark.parametrize(
    "wp,wf", [(0.5, 0.5), (3.0, 1.0), (1.0, 3.0), (1.0, 0.0), (0.0, 2.0), (7.0, 7.0)]
)
@pytest.mark.parametrize("combine", ["average", "product"])
def test_total_follows_section_6(wp, wf, combine):
    q, r = _pair_with_known_scores()
    ps = score_pair(q, r, ScoreWeights(wp, wf, combine), allow_mirror=False)
    assert 0 < ps.pose < 100 and ps.facing == pytest.approx(50.0, abs=TOL)
    a = wp / (wp + wf)
    b = 1 - a
    if combine == "average":
        expected = a * ps.pose + b * ps.facing
    else:
        expected = 100 * (ps.pose / 100) ** a * (ps.facing / 100) ** b
    assert ps.total == pytest.approx(expected, abs=1e-9)


def test_default_weights_are_equal_average_and_hand_values():
    ref = rotated(BASE, rot_y(60.0))
    ps = score_pair(BASE, ref, allow_mirror=False)
    assert ps.pose == pytest.approx(100.0, abs=TOL) and ps.facing == pytest.approx(50.0, abs=TOL)
    assert ps.total == pytest.approx(75.0, abs=TOL)
    prod = score_pair(BASE, ref, ScoreWeights(combine="product"), allow_mirror=False)
    assert prod.total == pytest.approx(100 * math.sqrt(0.5), abs=TOL)
    skew = score_pair(BASE, ref, ScoreWeights(3.0, 1.0, "average"), allow_mirror=False)
    assert skew.total == pytest.approx(0.75 * 100 + 0.25 * 50, abs=TOL)


@pytest.mark.parametrize(
    "w",
    [
        ScoreWeights(-1.0, 1.0),
        ScoreWeights(1.0, -0.1),
        ScoreWeights(0.0, 0.0),
        ScoreWeights(1.0, 1.0, "median"),
        ScoreWeights(1.0, 1.0, ""),
        ScoreWeights(float("inf"), 1.0),
        ScoreWeights(1.0, float("inf")),
        ScoreWeights(float("nan"), 1.0),
        ScoreWeights(1.0, float("nan")),
        ScoreWeights(float("inf"), float("inf")),
    ],
)
def test_bad_weights_raise(w):
    with pytest.raises(ValueError):
        score_pair(BASE, BASE, w)
    with pytest.raises(ValueError):  # also when the pair would be not_enough_body
        score_pair(hidden(BASE, "left_shoulder"), BASE, w)


# --------------------------------------------------------------------------------------------
# 13. The 2D baseline
# --------------------------------------------------------------------------------------------


def test_2d_self_score_and_shape():
    ps = score_pair_2d(asym(), asym())
    assert ps.status == "ok"
    assert ps.pose == pytest.approx(100.0, abs=TOL) and ps.total == ps.pose
    assert ps.facing is None and ps.facing_angle_deg is None
    assert ps.facing_uncertain is False and ps.mirrored is False
    assert not limb(ps, "torso_twist").compared
    assert ps.limbs_compared == 9
    assert [l.name for l in ps.limbs] == list(LIMB_NAMES)


@pytest.mark.parametrize("deg", [30.0, -30.0])
def test_2d_in_plane_turn_gives_that_angle_on_every_limb(deg):
    j = BASE.joints3d.astype(np.float64)
    ref = person_from_joints3d((j @ rot_z(deg).T).astype(np.float32), BASE.conf)
    ps = score_pair_2d(BASE, ref, allow_mirror=False)
    compared = [l for l in ps.limbs if l.compared]
    assert len(compared) == 9
    for l in compared:
        assert l.angle_deg == pytest.approx(30.0, abs=TOL)
        assert l.score == pytest.approx(100.0 * (1 - 30.0 / 90.0), abs=TOL)
    assert ps.pose == pytest.approx(100.0 * (1 - 30.0 / 90.0), abs=TOL)
    assert ps.total == ps.pose


def test_2d_reads_only_x_and_y():
    r2 = moved_joint(BASE, "left_wrist", BASE.joints3d[J["left_wrist"]] + np.array([0, 0, 0.5]))
    assert score_pair_2d(BASE, r2, allow_mirror=False).pose == pytest.approx(100.0, abs=TOL)


def test_2d_needs_shoulders_and_min_limbs():
    assert_not_enough_body(score_pair_2d(hidden(BASE, "right_shoulder"), BASE))
    keep = ["left_shoulder", "right_shoulder", "left_elbow"]
    c = np.zeros(17, dtype=np.float32)
    c[[J[n] for n in keep]] = 1.0
    p = person_from_joints3d(np.where(c[:, None] > 0, BASE.joints3d, np.nan), c)
    assert_not_enough_body(score_pair_2d(p, p))


# --------------------------------------------------------------------------------------------
# Follow-up: segment length limit, and a total worked out by hand
# --------------------------------------------------------------------------------------------


def _with_short_forearm(length: float) -> Person:
    """Left elbow at the origin and the wrist `length` below it (float32 can hold 1e-10 there)."""
    p = moved_joint(BASE, "left_elbow", (0.0, 0.0, 0.0))
    return moved_joint(p, "left_wrist", (0.0, length, 0.0))


@pytest.mark.parametrize("fn", [score_pair, score_pair_2d])
def test_segment_length_limit_is_1e_minus_9(fn):
    near = fn(_with_short_forearm(1e-7), _with_short_forearm(1e-7), allow_mirror=False)
    assert limb(near, "left_forearm").compared
    assert limb(near, "left_forearm").angle_deg == pytest.approx(0.0, abs=TOL)
    tiny = fn(_with_short_forearm(1e-10), _with_short_forearm(1e-10), allow_mirror=False)
    assert not limb(tiny, "left_forearm").compared
    assert tiny.status == "ok"
    # Too short in only one of the two people is also not compared.
    mixed = fn(_with_short_forearm(1e-7), _with_short_forearm(1e-10), allow_mirror=False)
    assert not limb(mixed, "left_forearm").compared


def test_total_worked_out_by_hand():
    # Query: the facing-camera skeleton. Reference: left forearm turned by exactly 40 degrees
    # about an axis perpendicular to it, then the whole body turned 60 degrees about the vertical.
    elbow = BASE.joints3d[J["left_elbow"]].astype(np.float64)
    seg = BASE.joints3d[J["left_wrist"]].astype(np.float64) - elbow
    wrist = elbow + rot_axis(np.cross(seg, (0.0, 0.0, 1.0)), 40.0) @ seg
    ref = rotated(moved_joint(BASE, "left_wrist", wrist.astype(np.float32)), rot_y(60.0))
    # Spec by hand: one forearm at 40 degrees scores 100 * (1 - 40 / 90) = 500 / 9; the other
    # seven segment limbs and the torso twist score 100 with weight 1; the head scores 100 with
    # weight 0.5. Weights add up to 9.5.
    pose = (8.5 * 100.0 + 500.0 / 9.0) / 9.5
    facing = 100.0 * (1.0 - 60.0 / 120.0)  # 50
    assert pose == pytest.approx(95.3216374, abs=1e-6)
    avg = score_pair(BASE, ref, ScoreWeights(), allow_mirror=False)
    assert avg.pose == pytest.approx(pose, abs=TOL)
    assert avg.facing == pytest.approx(50.0, abs=TOL)
    assert avg.total == pytest.approx(0.5 * pose + 0.5 * facing, abs=TOL)
    assert avg.total == pytest.approx(72.6608187, abs=TOL)
    prod = score_pair(BASE, ref, ScoreWeights(combine="product"), allow_mirror=False)
    assert prod.total == pytest.approx(100.0 * math.sqrt(pose / 100.0 * 0.5), abs=TOL)
    assert prod.total == pytest.approx(69.0368, abs=1e-3)
    skew = score_pair(BASE, ref, ScoreWeights(3.0, 1.0, "average"), allow_mirror=False)
    assert skew.total == pytest.approx(0.75 * pose + 0.25 * facing, abs=TOL)
