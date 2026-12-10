import numpy as np
import pytest

from posematch.contract import JOINT_INDEX, Person, PoseEngine, check_handedness, validate_person
from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.engine.prominence import sort_by_prominence
from posematch.engine.registry import create_engine, engine_names
from posematch.imageio import load_image


def _person(bbox, det=0.9):
    base = FakeEngine()
    base.load("cpu")
    p = base.analyse(np.zeros((10, 10, 3), np.uint8) + np.array([90, 0, 0], np.uint8))[0]
    return Person(p.joints3d, p.conf, p.joints2d, bbox, det)


def _analyse(tmp_path, yaw=0.0, **flags):
    path = make_fake_image(tmp_path / "x.png", yaw, **flags)
    engine = FakeEngine()
    engine.load("cpu")
    return engine.analyse(load_image(path))


def test_protocol_and_load_state(tmp_path):
    engine = create_engine("fake")
    assert isinstance(engine, PoseEngine)
    assert engine.engine_id == "fake-v1" and engine.has_joint_conf
    img = load_image(make_fake_image(tmp_path / "a.png", 0))
    with pytest.raises(RuntimeError):
        engine.analyse(img)
    engine.load("cpu")
    assert len(engine.analyse(img)) == 1
    engine.unload()
    with pytest.raises(RuntimeError):
        engine.analyse(img)


def test_registry_unknown_name():
    assert "fake" in engine_names()
    with pytest.raises(ValueError, match="fake"):
        create_engine("nope")


def test_default_person_valid(tmp_path):
    (p,) = _analyse(tmp_path, 0.0)
    validate_person(p)
    assert check_handedness(p)
    assert p.conf.min() == 1.0
    assert p.joints3d[JOINT_INDEX["left_shoulder"], 0] > p.joints3d[JOINT_INDEX["right_shoulder"], 0]
    w, h = 96, 144
    assert (p.joints2d[:, 0] >= 0).all() and (p.joints2d[:, 0] <= w - 1).all()
    assert (p.joints2d[:, 1] >= 0).all() and (p.joints2d[:, 1] <= h - 1).all()


@pytest.mark.parametrize("yaw", [-150, -90, -30, 0, 30, 90, 150, 180])
def test_yaw_direction(tmp_path, yaw):
    (p,) = _analyse(tmp_path, yaw)
    validate_person(p)
    j = p.joints3d.astype(float)
    right = j[JOINT_INDEX["right_shoulder"]] - j[JOINT_INDEX["left_shoulder"]]
    up = np.array([0.0, -1.0, 0.0])
    forward = np.cross(up, right)  # chest normal, see contract: points at camera when yaw = 0
    forward /= np.linalg.norm(forward)
    got = np.degrees(np.arctan2(forward[0], -forward[2]))
    diff = (got - yaw + 180) % 360 - 180
    assert abs(diff) < 2.5  # R is stored in 2-degree steps


def test_yaw_90_points_to_image_right(tmp_path):
    (p,) = _analyse(tmp_path, 90.0)
    nose, ears = p.joints3d[JOINT_INDEX["nose"]], np.nanmean(p.joints3d[[3, 4]], axis=0)
    assert nose[0] > ears[0]  # nose toward +x, the image's right edge


def test_raised_arm(tmp_path):
    (p,) = _analyse(tmp_path, 0.0, raised_arm=True)
    validate_person(p)
    assert check_handedness(p)
    j = p.joints3d
    assert j[JOINT_INDEX["left_wrist"], 1] < j[JOINT_INDEX["left_shoulder"], 1]
    assert j[JOINT_INDEX["right_wrist"], 1] > j[JOINT_INDEX["right_shoulder"], 1]


def test_hide_legs(tmp_path):
    (p,) = _analyse(tmp_path, 40.0, hide_legs=True)
    validate_person(p)
    assert check_handedness(p)
    legs = [i for n, i in JOINT_INDEX.items() if n.endswith(("hip", "knee", "ankle"))]
    assert (p.conf[legs] == 0).all() and np.isnan(p.joints3d[legs]).all()
    assert p.visible().sum() == 11


def test_no_person_and_second_person(tmp_path):
    assert _analyse(tmp_path, 0.0, no_person=True) == []
    people = _analyse(tmp_path, 0.0, second_person=True)
    assert len(people) == 2
    for p in people:
        validate_person(p)
        assert check_handedness(p)
    areas = [(p.bbox[2] - p.bbox[0]) * (p.bbox[3] - p.bbox[1]) for p in people]
    assert areas[1] < areas[0]
    assert [p.bbox for p in sort_by_prominence(people, 96, 144)][0] == people[0].bbox


def test_boxes(tmp_path):
    path = make_fake_image(tmp_path / "a.png", 60.0, no_person=True)
    engine = FakeEngine()
    engine.load("cpu")
    boxes = [(5.0, 10.0, 45.0, 100.0), (50.0, 20.0, 90.0, 130.0)]
    people = engine.analyse(load_image(path), boxes)
    assert [p.bbox for p in people] == boxes
    for p in people:
        validate_person(p)


def test_prominence_bigger_and_central_wins():
    small = _person((10.0, 10.0, 30.0, 50.0))
    big = _person((30.0, 20.0, 70.0, 120.0))
    assert sort_by_prominence([small, big], 100, 150) == [big, small]
    same_size_edge = _person((0.0, 0.0, 40.0, 50.0))
    same_size_mid = _person((30.0, 50.0, 70.0, 100.0))
    assert sort_by_prominence([same_size_edge, same_size_mid], 100, 150)[0] is same_size_mid


def test_prominence_ties():
    a = _person((10.0, 10.0, 30.0, 30.0), det=0.5)
    b = _person((70.0, 10.0, 90.0, 30.0), det=0.9)  # mirror position: same area, same distance
    assert sort_by_prominence([a, b], 100, 100)[0] is b  # higher det_score first
    c = _person((70.0, 10.0, 90.0, 30.0), det=0.5)
    assert sort_by_prominence([c, a], 100, 100)[0] is a  # then smaller x0


def test_raised_right_arm_is_mirror_of_left(tmp_path):
    (p,) = _analyse(tmp_path, 0.0, raised_right_arm=True)
    validate_person(p)
    assert check_handedness(p)
    j = p.joints3d
    assert j[JOINT_INDEX["right_wrist"], 1] < j[JOINT_INDEX["right_shoulder"], 1]
    assert j[JOINT_INDEX["left_wrist"], 1] > j[JOINT_INDEX["left_shoulder"], 1]


def test_back_view_hides_face_and_profile_hides_far_ear(tmp_path):
    names = ("nose", "left_eye", "right_eye")
    (back,) = _analyse(tmp_path, 180.0)
    validate_person(back)
    assert check_handedness(back)
    assert all(back.conf[JOINT_INDEX[n]] == 0 and np.isnan(back.joints3d[JOINT_INDEX[n]]).all() for n in names)
    assert back.conf[JOINT_INDEX["left_ear"]] == 1 and back.conf[JOINT_INDEX["right_ear"]] == 1
    (front,) = _analyse(tmp_path, 100.0)  # exactly 100: face still shown
    assert front.conf[JOINT_INDEX["nose"]] == 1
    (prof,) = _analyse(tmp_path, 90.0)
    validate_person(prof)
    assert check_handedness(prof)
    ears = [prof.conf[JOINT_INDEX["left_ear"]], prof.conf[JOINT_INDEX["right_ear"]]]
    assert sorted(ears) == [0.0, 1.0]
    near = "right_ear" if prof.conf[JOINT_INDEX["right_ear"]] else "left_ear"
    far = "left_ear" if near == "right_ear" else "right_ear"
    assert prof.joints3d[JOINT_INDEX[near], 2] < 0.05 + 0 and np.isnan(prof.joints3d[JOINT_INDEX[far]]).all()
    (neg,) = _analyse(tmp_path, -90.0)
    assert sorted([neg.conf[JOINT_INDEX["left_ear"]], neg.conf[JOINT_INDEX["right_ear"]]]) == [0.0, 1.0]
    assert neg.conf[JOINT_INDEX["nose"]] == 1


def test_back_view_pair_not_flagged_uncertain(tmp_path):
    scoring = pytest.importorskip("posematch.scoring")
    for yaw in (180.0, 150.0, -170.0):
        (a,) = _analyse(tmp_path, yaw)
        (b,) = _analyse(tmp_path, 180.0)
        score = scoring.score_pair(a, b)
        assert score.status == "ok"
        assert score.facing_uncertain is False
        assert scoring.facing_of(a).uncertain is False


def test_fake_boxes_rule(tmp_path):
    path = make_fake_image(tmp_path / "b.png", 20.0, second_person=True)
    image = load_image(path)
    engine = FakeEngine()
    engine.load("cpu")
    assert engine.analyse(image, boxes=[]) == []
    two = [(40.0, 10.0, 90.0, 130.0), (2.0, 20.0, 30.0, 100.0)]
    people = engine.analyse(image, boxes=two)
    assert [p.bbox for p in people] == two
    # boxes=None still uses the own detector
    assert len(engine.analyse(image)) == 2
    empty = load_image(make_fake_image(tmp_path / "e.png", 0.0, no_person=True))
    assert engine.analyse(empty) == []
    assert len(engine.analyse(empty, boxes=[two[0]])) == 1
