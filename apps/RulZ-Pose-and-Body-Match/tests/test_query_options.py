"""Choosing the facing of the input and ignoring body parts (docs/scoring.md section 14)."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scoring_equivalence import Diffs, compare_pair

from posematch.contract import (
    JOINT_INDEX,
    LIMB_NAMES,
    Person,
    facing_camera_person,
    person_from_joints3d,
    validate_person,
)
from posematch.query_options import (
    FACINGS,
    PART_JOINTS,
    PARTS,
    QueryOptions,
    adjust_query,
    can_ignore,
    effective_ignored,
    limbs_left,
)
from posematch.scoring import facing_of, params, score_batch, score_pair, stack_people

_LEGS = ("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")


def _rot(axis: int, deg: float) -> np.ndarray:
    a, b = [i for i in range(3) if i != axis]
    m = np.eye(3)
    r = np.radians(deg)
    m[a, a] = m[b, b] = np.cos(r)
    m[a, b], m[b, a] = -np.sin(r), np.sin(r)
    return m


def _person(turn=0.0, lean=0.0, tip=0.0, hidden=(), nan=False, bent=True) -> Person:
    joints = facing_camera_person().joints3d.astype(np.float64)
    if bent:  # an asymmetric pose, so mirroring and every limb matter
        joints[JOINT_INDEX["left_elbow"]] = (0.45, -0.55, -0.05)
        joints[JOINT_INDEX["left_wrist"]] = (0.45, -0.80, -0.10)
        joints[JOINT_INDEX["right_knee"]] = (-0.15, 0.30, -0.30)
    joints = joints @ (_rot(1, turn) @ _rot(2, lean) @ _rot(0, tip)).T
    conf = np.ones(17, dtype=np.float32)
    for name in hidden:
        conf[JOINT_INDEX[name]] = 0.0
    joints = joints.astype(np.float32)
    if nan:
        joints[conf == 0.0] = np.nan
    return person_from_joints3d(joints, conf)


PEOPLE = {
    "front": _person(),
    "turned": _person(turn=73.0),
    "leaning": _person(turn=-20.0, lean=25.0, tip=15.0),
    "upper_body": _person(turn=30.0, hidden=_LEGS),
    "nan_joints": _person(turn=-110.0, hidden=("left_wrist", "right_ankle", "nose"), nan=True),
}
REFS = [_person(), _person(turn=-60.0, lean=-10.0, bent=False), _person(turn=150.0, hidden=_LEGS)]


def _yaw_off(person: Person, want: float) -> float:
    return abs((facing_of(person).yaw_deg - want + 180.0) % 360.0 - 180.0)


def _copy(person: Person) -> tuple[bytes, ...]:
    return person.joints3d.tobytes(), person.conf.tobytes(), person.joints2d.tobytes()


@pytest.mark.parametrize("facing", FACINGS)
@pytest.mark.parametrize("name", PEOPLE)
def test_turning_gives_the_facing_and_keeps_the_pose(name, facing):
    person = PEOPLE[name]
    before = _copy(person)
    out = adjust_query(person, QueryOptions(facing=facing))
    validate_person(out)
    assert _copy(person) == before
    assert _yaw_off(out, FACINGS[facing]) < 1e-4
    assert facing_of(out).pitch_deg == pytest.approx(facing_of(person).pitch_deg, abs=1e-4)
    np.testing.assert_array_equal(np.isnan(out.joints3d).any(axis=1), np.isnan(person.joints3d).any(axis=1))
    np.testing.assert_array_equal(out.joints3d[:, 1], person.joints3d[:, 1])
    assert out.joints2d is person.joints2d and out.bbox == person.bbox and out.det_score == person.det_score
    for ref in REFS:
        old = score_pair(person, ref, allow_mirror=False)
        new = score_pair(out, ref, allow_mirror=False)
        # the turned joints are rounded to float32, as the contract asks
        assert new.pose == pytest.approx(old.pose, abs=1e-4)
        assert new.limbs_compared == old.limbs_compared


def test_the_sign_of_the_named_facings():
    """+ is toward the image's right: the chest normal's x has the sign of the yaw."""
    right = adjust_query(PEOPLE["front"], QueryOptions(facing="profile_right"))
    assert facing_of(right).label == "profile, toward image right"
    # the nose leads the way the chest points
    assert right.joints3d[JOINT_INDEX["nose"], 0] > right.joints3d[[3, 4], 0].mean()
    left = adjust_query(PEOPLE["front"], QueryOptions(facing="three_quarter_left"))
    assert facing_of(left).label == "three-quarter, toward image left"


def test_adjusted_query_scores_the_same_alone_and_in_a_batch():
    joints, conf = stack_people(REFS)
    diffs = Diffs()
    for name, person in PEOPLE.items():
        for options in (
            QueryOptions(facing="back"), QueryOptions(ignored={"arms"}),
            QueryOptions(facing="profile_left", ignored={"head", "legs"}),
        ):
            out = adjust_query(person, options)
            batch = score_batch(out, joints, conf)
            for i, ref in enumerate(REFS):
                compare_pair(batch.pair_score(i), score_pair(out, ref), "average", diffs, f"{name} {i}")
    diffs.check()


@pytest.mark.parametrize("part,limbs", [
    ("arms", {"left_upper_arm", "right_upper_arm", "left_forearm", "right_forearm"}),
    ("legs", {"left_thigh", "right_thigh", "left_shin", "right_shin"}),
    ("head", {"head"}),
])
def test_ignoring_a_part_removes_exactly_its_limbs(part, limbs):
    person = PEOPLE["leaning"]
    out = adjust_query(person, QueryOptions(ignored={part}))
    validate_person(out)
    zero = {JOINT_INDEX[n] for n in PART_JOINTS[part]}
    assert set(np.flatnonzero(out.conf == 0.0)) == zero
    np.testing.assert_array_equal(out.joints3d, person.joints3d)
    assert (person.conf == 1.0).all()
    for ref in REFS[:2]:
        old = score_pair(person, ref, allow_mirror=False)
        new = score_pair(out, ref, allow_mirror=False)
        compared = lambda s: {l.name for l in s.limbs if l.compared}  # noqa: E731
        assert compared(old) - compared(new) == limbs and compared(new) <= compared(old)
        assert new.facing == old.facing and new.facing_angle_deg == old.facing_angle_deg
    assert limbs_left(person, frozenset({part})) == len(LIMB_NAMES) - len(limbs)


def test_waist_up_input_ignores_nothing_rather_than_leaving_too_little():
    person = PEOPLE["upper_body"]
    assert limbs_left(person) == 5
    assert can_ignore(person, frozenset(), "legs")
    assert can_ignore(person, frozenset(), "head")
    assert not can_ignore(person, frozenset(), "arms")
    assert effective_ignored(person, frozenset({"legs"})) == {"legs"}
    for ignored in ({"arms"}, {"arms", "legs"}):
        assert effective_ignored(person, frozenset(ignored)) == frozenset()
        assert adjust_query(person, QueryOptions(ignored=ignored)) is person


def test_limbs_left_counts_the_head_and_the_twist_by_their_joints():
    assert limbs_left(PEOPLE["front"]) == 10
    assert limbs_left(_person(hidden=("left_ear",))) == 10  # the nose still gives a head
    assert limbs_left(_person(hidden=("left_ear", "nose"))) == 9
    assert limbs_left(_person(hidden=("left_hip",))) == 8  # one thigh and the twist
    assert limbs_left(PEOPLE["front"], frozenset(PARTS)) == 1
    assert params.MIN_LIMBS == 3


def test_a_query_turned_away_on_purpose_is_not_marked_uncertain():
    person = PEOPLE["front"]
    back = adjust_query(person, QueryOptions(facing="back"))
    ref = _person(turn=180.0, hidden=("nose", "left_eye", "right_eye"))
    scores = score_pair(back, ref, has_joint_conf=True)
    assert not scores.facing_uncertain
    assert not facing_of(back, has_joint_conf=True).uncertain
    eyes = [JOINT_INDEX["left_eye"], JOINT_INDEX["right_eye"]]
    assert (back.conf[eyes] < params.FACE_HIGH_CONF).all()
    assert (back.conf[eyes] < np.float32(params.FACE_HIGH_CONF)).all()
    assert back.conf[JOINT_INDEX["nose"]] == 1.0
    # never raised
    faint = dataclasses.replace(person, conf=person.conf * np.float32(0.4))
    np.testing.assert_array_equal(adjust_query(faint, QueryOptions(facing="back")).conf, faint.conf)


def test_the_same_object_comes_back_when_nothing_changes():
    person = PEOPLE["front"]
    assert adjust_query(person, QueryOptions()) is person
    assert adjust_query(person, QueryOptions(facing="front")) is person
    no_torso = _person(hidden=("left_shoulder",))
    assert adjust_query(no_torso, QueryOptions(facing="back")) is no_torso
    # nothing of them is scored, so nothing is left out either
    assert adjust_query(no_torso, QueryOptions(facing="back", ignored={"head"})) is no_torso


def test_options_reject_unknown_keys():
    assert QueryOptions().is_default
    assert not QueryOptions(facing="back").is_default
    assert not QueryOptions(ignored={"head"}).is_default
    assert QueryOptions(ignored=["head", "head"]).ignored == frozenset({"head"})
    for bad in ({"facing": "sideways"}, {"ignored": {"tail"}}, {"ignored": "arms"}):
        with pytest.raises(ValueError):
            QueryOptions(**bad)
    with pytest.raises(ValueError):
        can_ignore(PEOPLE["front"], frozenset(), "tail")


def test_without_both_shoulders_nothing_can_be_left_out():
    person = _person(hidden=("left_shoulder",))  # no torso frame: nothing of this person is scored
    assert limbs_left(person) == 0
    assert effective_ignored(person, frozenset({"head"})) == frozenset()
    assert not can_ignore(person, frozenset(), "head")
    assert adjust_query(person, QueryOptions(ignored=frozenset({"head"}))) is person


def test_the_settings_file_is_read_without_numpy():
    # The launcher reads the settings with a Python that has none of the app's packages.
    code = ("import sys; sys.modules['numpy'] = None; sys.modules['PySide6'] = None; "
            "from posematch.ui import settings; print(settings.Settings().facing_wanted)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).parents[1])
    assert done.returncode == 0, done.stderr
