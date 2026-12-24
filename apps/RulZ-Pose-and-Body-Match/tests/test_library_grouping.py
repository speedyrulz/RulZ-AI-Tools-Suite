"""Grouping similar poses (posematch/library/grouping.py, docs/library.md section 13)."""

from __future__ import annotations

import dataclasses
import random

import numpy as np
import pytest

from posematch.contract import (
    CONF_THRESHOLD,
    JOINT_INDEX,
    ScoreWeights,
    facing_camera_person,
    mirror_person,
    person_from_joints3d,
)
from posematch.library import grouping
from posematch.library.grouping import (
    GROUP_LIMIT,
    MAX_GROUPED,
    GroupingCache,
    ResultId,
    group_similar,
)
from posematch.scoring import score_pair

J = JOINT_INDEX
BASE = facing_camera_person()
SIDE_PARTS = ("elbow", "wrist")


class Token:
    """Stands for a loaded set of saved poses."""


def turned(person, degrees):
    """The person turned about the vertical axis."""
    a = np.radians(degrees)
    rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return person_from_joints3d((person.joints3d @ rot.T).astype(np.float32), person.conf)


def arm(person, degrees, side="left"):
    """The person with one whole arm raised sideways about its shoulder."""
    j = person.joints3d.copy()
    a = np.radians(degrees if side == "left" else -degrees)
    rot = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]], dtype=np.float32)
    s = j[J[f"{side}_shoulder"]].copy()
    for part in SIDE_PARTS:
        i = J[f"{side}_{part}"]
        j[i] = s + rot @ (j[i] - s)
    return person_from_joints3d(j, person.conf)


def noisy(person, rng, size, drop=0.0):
    """The person with every joint moved a little, and some joints unseen."""
    j = person.joints3d + rng.normal(0.0, size, person.joints3d.shape).astype(np.float32)
    conf = rng.uniform(0.5, 1.0, len(J)).astype(np.float32)
    conf[rng.random(len(J)) < drop] = 0.0
    j[conf == 0.0] = np.nan
    return person_from_joints3d(j, conf)


def unusable():
    """A person without a left shoulder: comparable with nobody."""
    conf = np.ones(len(J), dtype=np.float32)
    conf[J["left_shoulder"]] = 0.0
    return person_from_joints3d(BASE.joints3d, conf)


def arrays(people):
    if not people:
        return np.empty((0, 17, 3), np.float32), np.empty((0, 17), np.float32)
    return np.stack([p.joints3d for p in people]), np.stack([p.conf for p in people])


def ids_of(n, mirrored=()):
    return [ResultId(i, 0, i in mirrored) for i in range(n)]


def run(people, ids=None, **kw):
    return group_similar(ids_of(len(people)) if ids is None else ids, *arrays(people), **kw)


def groups(people, ids=None, **kw):
    return [list(g) for g in run(people, ids, **kw).groups]


def alike(a, b):
    """The highest limit at which two shown people are close, on the reference scorer."""
    body = [i for name, i in J.items()
            if name.split("_")[-1] in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")]
    if sum(bool(a.conf[i] >= CONF_THRESHOLD) != bool(b.conf[i] >= CONF_THRESHOLD) for i in body) > 1:
        return -1.0
    hips = [all(p.conf[J[f"{side}_hip"]] >= CONF_THRESHOLD for side in ("left", "right")) for p in (a, b)]
    if hips[0] != hips[1]:
        return -1.0
    s = score_pair(a, b, allow_mirror=False)
    if s.status != "ok" or s.facing is None:
        return -1.0
    worst = min(limb.score for limb in s.limbs if limb.compared)
    return min(s.pose, s.facing, 100 - (100 - worst) / 2.5)


def slow_groups(people, ids, limit):
    """The rule written as simply as it can be, on the reference scorer."""
    shown = [mirror_person(p, 512) if i[2] else p for p, i in zip(people, ids)]
    out: list[list[int]] = []
    for k in range(min(len(people), MAX_GROUPED)):
        for group in out:
            if alike(shown[group[0]], shown[k]) >= limit - 1e-5:
                group.append(k)
                break
        else:
            out.append([k])
    return out


def different(n):
    """People far apart in arms and facing."""
    return [turned(arm(BASE, 36 * (i % 6)), 30 * (i // 6)) for i in range(n)]


# ---- the rule -------------------------------------------------------------------------------


def test_bursts_fold_and_different_poses_do_not():
    rng = np.random.default_rng(1)
    poses = [BASE, arm(BASE, 90), turned(BASE, 90)]
    people = [noisy(p, rng, 0.01) for _ in range(4) for p in poses]
    assert groups(people) == [[0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11]]
    assert groups(different(12)) == [[i] for i in range(12)]


def test_only_the_best_of_a_group_is_compared():
    # b is close to the best, c only to b
    a, b, c = arm(BASE, 0), arm(BASE, 12), arm(BASE, 24)
    limit = alike(a, b) - 0.5
    assert alike(b, c) >= limit > alike(a, c)
    assert groups([a, b, c], limit=limit) == [[0, 1], [2]]


def test_a_result_joins_the_first_group_it_is_close_to():
    a, b, mid = arm(BASE, 0), arm(BASE, 24), arm(BASE, 13)
    limit = alike(a, mid) - 0.5
    assert alike(b, mid) > alike(a, mid)
    assert groups([a, b, mid], limit=limit) == [[0, 2], [1]]


def test_pose_and_facing_must_both_reach_the_limit():
    same_pose = [BASE, turned(BASE, 30)]
    s = score_pair(*same_pose, allow_mirror=False)
    assert s.pose >= GROUP_LIMIT > s.facing
    assert groups(same_pose) == [[0], [1]]
    same_facing = [BASE, arm(BASE, 90)]
    s = score_pair(*same_facing, allow_mirror=False)
    assert s.facing >= GROUP_LIMIT > s.pose
    assert groups(same_facing) == [[0], [1]]


def test_one_limb_far_off_keeps_two_poses_apart():
    j = BASE.joints3d.copy()
    elbow, wrist = j[J["left_elbow"]], j[J["left_wrist"]]
    a = np.radians(40)
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    j[J["left_wrist"]] = elbow + turn @ (wrist - elbow)
    forearm = person_from_joints3d(j.astype(np.float32), BASE.conf)
    assert score_pair(BASE, forearm, allow_mirror=False).pose > 95
    assert groups([BASE, forearm]) == [[0], [1]]
    assert groups([BASE, forearm], limit=80) == [[0, 1]]


@pytest.mark.parametrize("unseen, expected", [
    (("left_ankle",), [[0, 1]]),
    (("left_ankle", "right_ankle"), [[0], [1]]),
    (("left_wrist",), [[0, 1]]),
    (("left_hip",), [[0], [1]]),  # one hip is one joint only, yet it keeps them apart
    (("right_hip",), [[0], [1]]),
    (("left_ear", "right_ear", "nose"), [[0, 1]]),  # the head does not count
])
def test_two_pictures_must_show_nearly_the_same_joints(unseen, expected):
    conf = np.ones(len(J), dtype=np.float32)
    conf[[J[name] for name in unseen]] = 0.0
    whole = person_from_joints3d(BASE.joints3d, np.ones_like(conf))
    cut = person_from_joints3d(BASE.joints3d, conf)
    assert groups([whole, cut], limit=0) == expected
    assert groups([cut, whole], limit=0) == expected
    assert groups([cut, cut]) == [[0, 1]]


def bent(degrees, hide=()):
    """BASE bent forward at the hips, the head and the arms staying upright; ``hide`` unseen."""
    j = BASE.joints3d.astype(np.float64)
    hip = (j[J["left_hip"]] + j[J["right_hip"]]) / 2
    a = np.radians(degrees)
    rot = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    moved = []
    for side in ("left", "right"):
        shoulder = j[J[f"{side}_shoulder"]]
        moved.append((shoulder - hip) @ rot.T + hip - shoulder)
        for part in ("shoulder", "eye", "ear", *SIDE_PARTS):
            j[J[f"{side}_{part}"]] += moved[-1]
    j[J["nose"]] += (moved[0] + moved[1]) / 2
    conf = np.ones(len(J), dtype=np.float32)
    conf[[J[name] for name in hide]] = 0.0
    return person_from_joints3d(j.astype(np.float32), conf)


@pytest.mark.parametrize("degrees", [-70, -40, 40, 70])
def test_bent_over_with_a_hip_unseen_is_not_standing(degrees):
    people = [BASE, bent(degrees, hide=("left_hip",))]
    assert groups(people) == [[0], [1]]
    assert groups(people[::-1]) == [[0], [1]]
    assert groups([BASE, bent(degrees)]) == [[0], [1]]


def test_pictures_that_both_miss_a_hip_fold_and_the_cache_keeps_the_rule():
    cut = [bent(0, hide=("left_hip",)), bent(0, hide=("right_hip",)), bent(0, hide=("left_hip",))]
    assert groups(cut[::2]) == [[0, 1]]  # neither shows both
    assert groups(cut[:2]) == [[0], [1]]  # two joints are seen in one of them only
    cache, token, people = GroupingCache(), Token(), [BASE, cut[0], BASE, cut[2]]
    for _ in range(2):
        assert groups(people, cache=cache, token=token) == [[0, 2], [1, 3]]


def test_a_mirrored_result_is_compared_as_shown():
    pose = turned(arm(BASE, 70), 20)
    flipped = mirror_person(pose, 512)
    assert groups([pose, flipped]) == [[0], [1]]  # scoring tries no mirroring of its own
    assert groups([pose, flipped], ids_of(2, mirrored=(1,))) == [[0, 1]]
    assert groups([flipped, pose], ids_of(2, mirrored=(0,))) == [[0, 1]]
    assert groups([pose, pose], ids_of(2, mirrored=(0, 1))) == [[0, 1]]


def test_one_result_turning_mirrored_between_two_runs_with_one_cache():
    pose = turned(arm(BASE, 70), 20)
    people, cache, token = [pose, mirror_person(pose, 512)], GroupingCache(), Token()
    for mirrored, expected in (((), [[0], [1]]), ((1,), [[0, 1]]), ((), [[0], [1]]), ((1,), [[0, 1]])):
        got = groups(people, ids_of(2, mirrored), cache=cache, token=token)
        assert got == expected
    assert len(cache) == 3


def test_two_people_of_one_file():
    ids = [(7, 0, False), (7, 1, False), (7, 2, False)]  # plain tuples do as well
    people = [BASE, arm(BASE, 90), BASE]
    assert groups(people, ids, cache=GroupingCache(), token=Token()) == [[0, 2], [1]]


def test_not_comparable_is_close_to_nothing():
    people = [unusable(), unusable(), BASE, BASE]
    assert groups(people, limit=0) == [[0], [1], [2, 3]]


def test_no_facing_score_is_not_close(monkeypatch):
    real = grouping.weigh_batch

    def without_facing(*args):
        scores = real(*args)
        return dataclasses.replace(scores, facing=np.full_like(scores.facing, np.nan))

    monkeypatch.setattr(grouping, "weigh_batch", without_facing)
    assert groups([BASE, BASE], limit=0) == [[0], [1]]


def test_limits():
    people = [BASE, arm(BASE, 2), turned(arm(BASE, 120), 170), BASE]
    assert groups(people, limit=0) == [[0, 1, 2, 3]]
    assert groups(people, limit=95) == [[0, 1, 3], [2]]
    assert groups(people, limit=100) == [[0, 3], [1], [2]]
    rng = np.random.default_rng(3)
    for _ in range(50):  # identical pictures fold at 100 whatever the rounding
        p = noisy(turned(BASE, rng.uniform(-180, 180)), rng, 0.1)
        assert groups([p, p], limit=100) == [[0, 1]]
        assert groups([p, mirror_person(p, 512)], ids_of(2, mirrored=(1,)), limit=100) == [[0, 1]]


@pytest.mark.parametrize("limit", [-0.1, 100.1, float("nan")])
def test_a_limit_out_of_range_is_refused(limit):
    with pytest.raises(ValueError):
        run([BASE], limit=limit)


def test_arrays_of_another_length_are_refused():
    with pytest.raises(ValueError):
        group_similar(ids_of(2), *arrays([BASE]))


@pytest.mark.parametrize("n", [0, 1, 500, 501, 1000])
@pytest.mark.parametrize("limit", [0.0, 95.0])
def test_every_result_exactly_once(n, limit):
    rng = np.random.default_rng(n)
    shapes = different(36)
    people = [noisy(shapes[rng.integers(36)], rng, 0.002, drop=0.02) for _ in range(n)]
    outcome = run(people, limit=limit)
    assert sorted([i for g in outcome.groups for i in g] + list(outcome.singles)) == list(range(n))
    assert outcome.singles == tuple(range(MAX_GROUPED, n))
    assert outcome.not_checked == max(0, n - MAX_GROUPED)
    assert not outcome.cancelled
    assert all(list(g) == sorted(g) for g in outcome.groups)
    assert [g[0] for g in outcome.groups] == sorted(g[0] for g in outcome.groups)


# ---- cancel and cache -----------------------------------------------------------------------


@pytest.mark.parametrize("after", [0, 1, 5])
def test_cancel(after):
    asked = []

    def cancelled():
        asked.append(1)
        return len(asked) > after

    cache, token, people = GroupingCache(), Token(), different(12)
    outcome = run(people, cancelled=cancelled, cache=cache, token=token)
    assert outcome.cancelled and outcome.groups == () and outcome.singles == ()
    assert len(asked) == after + 1
    assert groups(people, cache=cache, token=token) == groups(people)


def counted(monkeypatch):
    """The number of pairs compared by each call from here on."""
    calls: list[int] = []
    real = grouping._compare

    def count(best, others, *args):
        calls.append(len(others))
        return real(best, others, *args)

    monkeypatch.setattr(grouping, "_compare", count)
    return calls


def test_one_call_per_group_and_none_again(monkeypatch):
    calls = counted(monkeypatch)
    people, cache, token = different(10), GroupingCache(), Token()
    run(people, cache=cache, token=token)
    assert calls == list(range(9, 0, -1))
    calls.clear()
    for limit in (99.0, 90.0, 95.0):
        run(people, limit=limit, cache=cache, token=token)
    assert calls == []


def test_another_token_empties_the_cache(monkeypatch):
    calls = counted(monkeypatch)
    cache, first, second = GroupingCache(), Token(), Token()
    assert groups([BASE, BASE], cache=cache, token=first) == [[0, 1]]
    # the same ids now stand for other saved poses
    assert groups([BASE, arm(BASE, 90)], cache=cache, token=second) == [[0], [1]]
    assert len(calls) == 2
    del first, second  # freeing a set touches nothing: it may happen during a run
    assert len(cache) == 2
    cache.clear()
    assert len(cache) == 0


def test_a_cache_needs_a_token():
    with pytest.raises(ValueError):
        run([BASE], cache=GroupingCache())


def test_the_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(grouping, "CACHE_SLOTS", 8)
    cache, token, people = GroupingCache(), Token(), different(6)
    for start in (0, 100, 200, 0, 3):  # 3: some ids are known, yet the rest does not fit
        ids = [(start + i, 0, False) for i in range(6)]
        assert groups(people, ids, cache=cache, token=token) == groups(people, ids)
        assert len(cache) <= 8 and len(cache._known) <= 8


def test_other_weights_change_no_score():
    """Grouping takes no weights: the scores it uses do not depend on them."""
    a, b = BASE, turned(arm(BASE, 30), 30)
    x = score_pair(a, b, ScoreWeights(1, 0), allow_mirror=False)
    y = score_pair(a, b, ScoreWeights(0, 1, "product"), allow_mirror=False)
    assert (x.pose, x.facing) == (y.pose, y.facing)


# ---- against the simple reference -----------------------------------------------------------


@pytest.mark.parametrize("seed", range(60))
def test_random_sets_match_the_simple_reference_with_and_without_a_cache(seed):
    pick = random.Random(seed)
    rng = np.random.default_rng(seed)
    shapes = [turned(arm(arm(BASE, pick.uniform(0, 120)), pick.uniform(0, 120), "right"),
                     pick.choice((0, 5, 40, -90, 180))) for _ in range(5)]
    size = pick.choice((0.0005, 0.005, 0.02))
    saved: dict[int, object] = {}
    for key in range(30):
        base = pick.choice(shapes)
        if pick.random() < 0.3:
            base = mirror_person(base, 512)
        saved[key] = unusable() if pick.random() < 0.05 else noisy(base, rng, size, drop=0.05)
    cache, token = GroupingCache(), Token()
    for _ in range(5):  # the order, the choice, the mirrored states and the limit all move
        keys = pick.sample(range(30), pick.randint(1, 30))
        ids = [ResultId(k, 0, pick.random() < 0.25) for k in keys]
        people = [saved[k] for k in keys]
        limit = pick.choice((0.0, 50.0, 80.0, 90.0, 95.0, 98.0, 100.0))
        expected = slow_groups(people, ids, limit)
        assert groups(people, ids, limit=limit) == expected
        assert groups(people, ids, limit=limit, cache=cache, token=token) == expected
