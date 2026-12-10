"""The batch scorer against the reference implementation (docs/scoring.md section 13).

`score_batch` and `facing_batch` must give, reference by reference, what `score_pair` and
`facing_of` give. The rules below are fixed: do not loosen them to make a change pass. They are
written out in tests/scoring_equivalence.py, which tests/test_library_rank.py uses too.

- Exactly equal: status, mirrored, limbs_compared, facing_uncertain, each limb's name and
  compared mark, and which values are None.
- Within 1e-9: limb angles, scores and weights, pose, total, facing and facing_angle_deg.
- Within 1e-5 only where the maths is ill-conditioned: facing_angle_deg, facing and total when
  the facing angle is below 0.01 or above 179.99 degrees; total for the product rule when pose
  or facing is below 0.01.
- NaN only where the reference has NaN too.
- facing_batch against facing_of: valid and uncertain exactly; yaw circularly (+180 and -180
  agree) and pitch within 1e-9, or 1e-5 within 0.01 degrees of +/-180 yaw or +/-90 pitch; the
  label equal unless the yaw is within 1e-6 degrees of a label boundary.
- Each reference's result is bit-identical wherever it is in the batch and whatever else is in
  it.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections import Counter

import numpy as np
import pytest
from scoring_equivalence import Diffs, compare_facing, compare_pair

from posematch.contract import (
    JOINT_INDEX,
    LIMB_NAMES,
    NUM_JOINTS,
    Person,
    ScoreWeights,
    facing_camera_person,
    mirror_joints3d,
)
from posematch.engine.fake import fake_person
from posematch.library.store import _blob, person_from_row
from posematch.scoring import (
    BatchScores,
    FacingBatch,
    facing_batch,
    facing_of,
    params,
    score_batch,
    score_many,
    score_pair,
    stack_people,
)
from posematch.scoring import frame as frame_module
from posematch.scoring.frame import FULL, torso_frame, visible_mask
from posematch.scoring.pair import _twist_deg

J = JOINT_INDEX
LS, RS, LH, RH = J["left_shoulder"], J["right_shoulder"], J["left_hip"], J["right_hip"]
LE, RE, NOSE = J["left_ear"], J["right_ear"], J["nose"]
FACE = [J["nose"], J["left_eye"], J["right_eye"]]
BASE = facing_camera_person()

WEIGHTS = (
    ScoreWeights(0.5, 0.5, "average"),
    ScoreWeights(0.5, 0.5, "product"),
    ScoreWeights(1.0, 0.0, "average"),
    ScoreWeights(0.0, 1.0, "average"),
    ScoreWeights(0.8, 0.2, "product"),
)
COMBOS = [(w, mirror, hjc) for w in WEIGHTS for mirror in (True, False) for hjc in (True, False)]
THRESHOLDS = (0.3, 0.6, 0.7)  # CONF_THRESHOLD, FACE_HIGH_CONF, and one that float32 rounds down


# --------------------------------------------------------------------------------------------
# People
# --------------------------------------------------------------------------------------------


def rot_axis(axis, deg: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = math.radians(deg)
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * (k @ k)


def rot_y(deg: float) -> np.ndarray:
    return rot_axis((0.0, 1.0, 0.0), deg)


def make_person(joints, conf, form: str = "f32") -> Person:
    """A Person in one of three forms: "f32" and "f64" (joints and confidences in that dtype),
    or "store" (float32 saved as <f4 bytes and read back by store.person_from_row, as
    rank_library reads references). joints2d and the box are not used by scoring."""
    dtype = np.float64 if form == "f64" else np.float32
    p = Person(
        np.asarray(joints, dtype=dtype), np.asarray(conf, dtype=dtype),
        np.zeros((NUM_JOINTS, 2), dtype=np.float32), (0.0, 0.0, 1.0, 1.0), 1.0,
    )
    if form != "store":
        return p
    row = {
        "joints3d": _blob(p.joints3d, (NUM_JOINTS, 3)), "conf": _blob(p.conf, (NUM_JOINTS,)),
        "joints2d": _blob(p.joints2d, (NUM_JOINTS, 2)),
        "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0, "det_score": 1.0,
    }
    return person_from_row(row)


def asym_joints() -> np.ndarray:
    """An asymmetric pose: left arm raised and bent, right leg stepping out."""
    j = BASE.joints3d.astype(np.float64)
    j[J["left_elbow"]] = (0.35, -0.60, -0.05)
    j[J["left_wrist"]] = (0.45, -0.85, -0.20)
    j[J["right_knee"]] = (-0.20, 0.40, -0.20)
    j[J["right_ankle"]] = (-0.25, 0.80, 0.10)
    return j


def swapped_joints(j: np.ndarray) -> np.ndarray:
    """Left and right shoulders and hips exchanged: the chest points away, the face stays."""
    j = j.copy()
    for a, b in ((LS, RS), (LH, RH)):
        j[[a, b]] = j[[b, a]]
    return j


def twisted_joints(deg: float) -> np.ndarray:
    """The facing-camera skeleton with the hips and legs turned by `deg` about the vertical
    through the pelvis: a torso twist of `deg` degrees. Two people twisted +110 and -110 degrees
    differ by 220 degrees before pair.py wraps the difference to 140."""
    j = BASE.joints3d.astype(np.float64)
    pelvis = (j[LH] + j[RH]) / 2.0
    legs = [J[n] for n in ("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
                           "right_ankle")]
    j[legs] = (j[legs] - pelvis) @ rot_y(deg).T + pelvis
    return j


SKELETONS = (
    BASE.joints3d.astype(np.float64),
    asym_joints(),
    fake_person(0.0, raised_arm=True).joints3d.astype(np.float64),
    swapped_joints(BASE.joints3d.astype(np.float64)),
    twisted_joints(110.0),
    twisted_joints(-110.0),
)


def random_person(rng: np.random.Generator, form: str, drop: float | None = None) -> Person:
    """A fixture skeleton with noise, a random turn (any axis, about the vertical, or none),
    confidences over [0, 1] with some exactly at the thresholds, and missing joints (confidence
    0, half of them with NaN coordinates)."""
    j = SKELETONS[int(rng.integers(len(SKELETONS)))].copy()
    j += rng.normal(0.0, float(rng.choice([0.0, 0.01, 0.05])), j.shape)
    r = rng.random()
    if r < 0.6:
        rot = rot_axis(rng.normal(size=3), rng.uniform(0.0, 360.0))
    elif r < 0.85:
        rot = rot_y(rng.uniform(-180.0, 180.0))
    else:
        rot = np.eye(3)
    pelvis = (j[LH] + j[RH]) / 2.0
    j = (j - pelvis) @ rot.T + pelvis
    c = rng.uniform(0.0, 1.0, NUM_JOINTS)
    c[rng.random(NUM_JOINTS) < 0.4] = 1.0
    u = rng.random(NUM_JOINTS)
    c[u < 0.06] = 0.3
    c[(u >= 0.06) & (u < 0.12)] = 0.6
    c[(u >= 0.12) & (u < 0.16)] = 0.7
    if rng.random() < 0.3:  # a clearly visible face
        c[FACE] = float(rng.choice([0.6, 0.7, 0.95]))
    p_drop = float(rng.choice([0.0, 0.05, 0.15, 0.35])) if drop is None else drop
    gone = rng.random(NUM_JOINTS) < p_drop
    if rng.random() < 0.12:
        gone[[LH, RH]] = True  # no hips: upper mode
    if rng.random() < 0.10:
        gone[[LE, RE]] = True  # no ears: nose mode
    if rng.random() < 0.05:
        gone[[LE, RE, NOSE]] = True  # no head limb
    c[gone] = 0.0
    j[gone & (rng.random(NUM_JOINTS) < 0.5)] = np.nan
    if rng.random() < 0.03:
        j[int(rng.integers(NUM_JOINTS))] = np.nan  # NaN coordinates on a confident joint
    return make_person(j, c, form)


def related_refs(q: Person, form: str, rng: np.random.Generator) -> list[Person]:
    """References made from the query: itself, its mirror image, and turns that put the facing
    angle near 0 and near 180 degrees (the ill-conditioned ends of arccos)."""
    j, c = q.joints3d.astype(np.float64), q.conf.astype(np.float64)
    mj, mc = mirror_joints3d(j, c)
    out = [(j, c), (mj, mc), (mj @ rot_y(4.0).T, mc)]
    for deg in (1e-4, 3e-3, 180.0, 179.997):
        axis = (0.0, 1.0, 0.0) if deg == 180.0 else rng.normal(size=3)
        out.append((j @ rot_axis(axis, deg).T, c))
    return [make_person(a, b, form) for a, b in out]


def hand_made() -> dict[str, Person]:
    """Degenerate frames and limbs, built on the facing-camera skeleton (float32)."""
    b = BASE.joints3d.astype(np.float64)
    ones = np.ones(NUM_JOINTS)
    cases: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def add(name, j=None, hide=(), nan=True):
        j = b.copy() if j is None else j
        c = ones.copy()
        for i in hide:
            c[i] = 0.0
            if nan:
                j[i] = np.nan
        cases[name] = (j, c)

    j = b.copy()
    j[LS] = j[RS]
    add("coincident shoulders", j)
    j = b.copy()
    j[LH] = j[RH]
    add("coincident hips", j)
    j = b.copy()
    j[LH], j[RH] = (0.1, -0.5, 0.0), (-0.1, -0.5, 0.0)
    add("neck equal to pelvis", j)
    j = b.copy()
    j[LH], j[RH] = (-0.1, 0.0, 0.0), (0.1, 0.0, 0.0)
    add("s + h of zero length", j)
    j = b.copy()
    j[LS], j[RS], j[LH], j[RH] = (0, -0.6, 0), (0, -0.4, 0), (0, -0.1, 0), (0, 0.1, 0)
    add("r0 parallel to up", j)
    j = b.copy()
    j[LH], j[RH] = (0.0, 0.1, 0.0), (0.0, -0.1, 0.0)
    add("hip line along the spine (twist not comparable)", j)
    j = b.copy()
    j[LS], j[RS] = (0.0, -0.6, 0.0), (0.0, -0.4, 0.0)
    add("vertical shoulder line in upper mode", j, hide=(LH, RH))
    j = b.copy()
    j[J["left_wrist"]] = j[J["left_elbow"]]
    j[J["right_knee"]] = j[J["right_hip"]]
    add("zero-length limb segments", j)
    j = b.copy()
    j[NOSE] = (j[LS] + j[RS]) / 2.0
    add("nose on the neck, no ears", j, hide=(LE, RE))
    add("no ears", hide=(LE, RE))
    add("no ears and no nose", hide=(LE, RE, NOSE))
    add("no hips", hide=(LH, RH))
    add("no hips, ordinary coordinates", hide=(LH, RH), nan=False)
    add("nothing visible", hide=range(NUM_JOINTS))
    add("chest away, face clear", swapped_joints(b))
    add("true back view, no face", b @ rot_y(180.0).T, hide=FACE)
    j = b.copy()
    j[J["right_wrist"]] = np.nan
    add("NaN coordinates on a confident joint", j)
    add("hips turned +110 degrees", twisted_joints(110.0))
    add("hips turned -110 degrees", twisted_joints(-110.0))
    # One side each: against each other only the mirrored match has enough limbs (the rescue).
    for side in ("left", "right"):
        keep = {LS, RS} | {J[f"{side}_{n}"] for n in ("elbow", "wrist", "hip", "knee")}
        add(f"{side} side only", hide=[i for i in range(NUM_JOINTS) if i not in keep])
    return {name: make_person(j, c) for name, (j, c) in cases.items()}


# --------------------------------------------------------------------------------------------
# Comparing
# --------------------------------------------------------------------------------------------


# The rule itself (Diffs, compare_pair, compare_facing) is in tests/scoring_equivalence.py,
# shared with tests/test_library_rank.py.


def pair_modes(q: Person, r: Person) -> tuple[str, str]:
    """The pair's torso mode and head mode (docs/scoring.md section 2), for counting."""
    vq = visible_mask(q.joints3d.astype(np.float64), q.conf)
    vr = visible_mask(r.joints3d.astype(np.float64), r.conf)
    both = vq & vr
    torso = "full" if both[[LS, RS, LH, RH]].all() else "upper"
    head = "ears" if both[[LE, RE]].all() else "nose" if both[NOSE] else "none"
    return torso, head


def at_threshold(p: Person) -> bool:
    c = np.asarray(p.conf)
    return bool(np.isin(c, np.array(THRESHOLDS, dtype=c.dtype)).any())


def raw_twist_diff(q: Person, r: Person, mirrored: bool) -> float:
    """|twist(query) - twist(reference)| mod 360 of a pair whose torso twist was compared, before
    pair.py wraps it to 0..180; the mirrored reference when the mirrored match was chosen."""
    qj, rj, rc = q.joints3d.astype(np.float64), r.joints3d.astype(np.float64), np.asarray(r.conf)
    if mirrored:
        rj, rc = mirror_joints3d(rj, rc)
    fq = torso_frame(qj, visible_mask(qj, q.conf), FULL)
    fr = torso_frame(rj, visible_mask(rj, rc), FULL)
    return abs(_twist_deg(fq) - _twist_deg(fr)) % 360.0


# --------------------------------------------------------------------------------------------
# The generated set, scored both ways once for the tests below
# --------------------------------------------------------------------------------------------


@dataclasses.dataclass
class Group:
    query: Person
    refs: list[Person]
    weights: ScoreWeights
    allow_mirror: bool
    has_joint_conf: bool
    want: list = dataclasses.field(default_factory=list)
    got: list = dataclasses.field(default_factory=list)


def build_groups() -> list[Group]:
    rng = np.random.default_rng(20261207)
    forms = ("f32", "f64", "store")
    made = list(hand_made().values())
    extra = [make_person(asym_joints(), np.ones(NUM_JOINTS)), BASE]
    groups = []
    for ci, (w, mirror, hjc) in enumerate(COMBOS):
        for gi in range(3):
            form = forms[(ci + gi) % 3]
            q_form = forms[(ci + 2 * gi + 1) % 3]
            query = random_person(rng, q_form, drop=float(rng.choice([0.0, 0.0, 0.1])))
            refs = [random_person(rng, form) for _ in range(60)]
            refs += related_refs(query, form, rng)
            groups.append(Group(query, refs, w, mirror, hjc))
        # The hand-made cases as references, and (for five combinations that cover both
        # values of allow_mirror and has_joint_conf) as queries
        for query in (BASE, make_person(asym_joints(), np.ones(NUM_JOINTS))):
            groups.append(Group(query, made, w, mirror, hjc))
        if ci % 5 == 0 or ci == len(COMBOS) - 1:
            for query in made:
                groups.append(Group(query, made + extra, w, mirror, hjc))
    return groups


@pytest.fixture(scope="module")
def scored_groups() -> list[Group]:
    groups = build_groups()
    for g in groups:
        g.want = [
            score_pair(g.query, r, g.weights, g.allow_mirror, has_joint_conf=g.has_joint_conf)
            for r in g.refs
        ]
        batch = score_batch(
            g.query, *stack_people(g.refs), g.weights, g.allow_mirror,
            has_joint_conf=g.has_joint_conf,
        )
        g.got = [batch.pair_score(i) for i in range(len(g.refs))]
    return groups


def test_score_batch_equals_score_pair(scored_groups):
    diffs = Diffs()
    n = 0
    for gi, g in enumerate(scored_groups):
        for i, (got, want) in enumerate(zip(g.got, g.want)):
            n += 1
            compare_pair(got, want, g.weights.combine, diffs, f"group {gi} ref {i}")
    print(f"\nscore_batch vs score_pair: {n} pairs; largest differences:")
    for name, d in sorted(diffs.max.items()):
        print(f"  {name}: {d:.3g}")
    assert n >= 4000
    diffs.check()


def test_the_generated_set_covers_every_branch(scored_groups):
    counts: Counter[str] = Counter()
    for g in scored_groups:
        for r, want in zip(g.refs, g.want):
            counts["status " + want.status] += 1
            if want.status == "ok":
                torso, head = pair_modes(g.query, r)
                counts[torso + " mode"] += 1
                counts["head mode " + head] += 1
                if want.mirrored:
                    counts["mirrored result chosen"] += 1
                    normal = score_pair(
                        g.query, r, g.weights, False, has_joint_conf=g.has_joint_conf
                    )
                    if normal.status != "ok":
                        counts["mirror rescue: normal not ok, mirrored ok"] += 1
                if not want.limbs[LIMB_NAMES.index("torso_twist")].compared:
                    counts["torso twist not compared"] += 1
                    if torso == "full":
                        counts["torso twist not compared in full mode"] += 1
                elif raw_twist_diff(g.query, r, want.mirrored) > 180.0:
                    counts["raw twist difference above 180"] += 1
                if want.facing_uncertain:
                    counts["facing_uncertain true"] += 1
                if want.facing_angle_deg < 0.01 or want.facing_angle_deg > 179.99:
                    counts["facing angle within 0.01 of 0 or 180"] += 1
            if not g.has_joint_conf and any(
                f is not None and f.uncertain for f in (facing_of(r), facing_of(g.query))
            ):
                counts["has_joint_conf False with a back view and a clear face"] += 1
            if at_threshold(r) or at_threshold(g.query):
                counts["a confidence exactly at a threshold"] += 1
    print("\nbranch counts:")
    for name, k in sorted(counts.items()):
        print(f"  {name}: {k}")
    needed = (
        "status ok", "status not_enough_body", "mirrored result chosen", "full mode",
        "upper mode", "head mode ears", "head mode nose", "head mode none",
        "torso twist not compared", "torso twist not compared in full mode",
        "facing_uncertain true", "has_joint_conf False with a back view and a clear face",
        "a confidence exactly at a threshold", "facing angle within 0.01 of 0 or 180",
        "mirror rescue: normal not ok, mirrored ok", "raw twist difference above 180",
    )
    for name in needed:
        assert counts[name] > 0, name


def test_facing_batch_equals_facing_of(scored_groups):
    people: dict[np.dtype, list[Person]] = {}
    for g in scored_groups[:24]:  # every form and every hand-made case
        for p in [g.query, *g.refs]:
            people.setdefault(np.asarray(p.conf).dtype, []).append(p)
    diffs = Diffs()
    n = 0
    for has_joint_conf in (True, False):
        for dtype, group in people.items():
            fb = facing_batch(*stack_people(group), has_joint_conf=has_joint_conf)
            for i, p in enumerate(group):
                n += 1
                compare_facing(
                    fb.facing(i), facing_of(p, has_joint_conf=has_joint_conf), diffs,
                    f"{dtype} person {i} has_joint_conf={has_joint_conf}",
                )
    print(f"\nfacing_batch vs facing_of: {n} people; largest differences:")
    for name, d in sorted(diffs.max.items()):
        print(f"  {name}: {d:.3g}")
    assert n >= 1000
    diffs.check()


# --------------------------------------------------------------------------------------------
# The tuned numbers are read at call time
# --------------------------------------------------------------------------------------------


def arm_out(deg: float) -> np.ndarray:
    """The facing-camera skeleton with the left arm turned by `deg` in the image plane."""
    j = BASE.joints3d.astype(np.float64)
    rot = rot_axis((0.0, 0.0, 1.0), deg)
    for n in ("left_elbow", "left_wrist"):
        j[J[n]] = j[LS] + rot @ (j[J[n]] - j[LS])
    return j


def between_default_and_patch() -> tuple[Person, list[Person]]:
    """A query and references whose results change between the default and the patched value
    of a tuned number (see test_batch_follows_patched_params), so that a batch which kept the
    default would fail."""
    query = make_person(arm_out(6.0), np.ones(NUM_JOINTS), "store")
    refs = [  # mirror images: the mirrored match gains a few points (MIRROR_MARGIN)
        make_person(*mirror_joints3d(arm_out(deg), np.ones(NUM_JOINTS)), "store")
        for deg in (1.0, 2.0, 3.0, 4.5, 6.0, 9.0, 13.0)
    ]
    base = BASE.joints3d.astype(np.float64)
    refs.append(make_person(base @ rot_y(100.0).T, np.ones(NUM_JOINTS), "store"))  # forward.z 0.17
    c = np.ones(NUM_JOINTS)
    c[FACE] = 0.65
    refs.append(make_person(swapped_joints(base), c, "store"))  # chest away, face at 0.65
    c = np.ones(NUM_JOINTS)
    legs_and_wrists = ("left_wrist", "right_wrist", "left_knee", "right_knee", "left_ankle",
                       "right_ankle")
    c[[J[n] for n in legs_and_wrists]] = 0.0
    refs.append(make_person(base, c, "store"))  # four limbs: upper arms, head, twist (MIN_LIMBS)
    return query, refs


def query_side_flips() -> tuple[Person, Person]:
    """Two queries whose own front/back check changes between the default and the patched
    value (see test_batch_follows_patched_params), so that a batch which kept a default on the
    query side would fail: a back view with float32 face confidences of 0.65 (clear at
    FACE_HIGH_CONF 0.6, not at 0.7), and a side view with forward.z 0.17 (away at AWAY_Z 0.1,
    not at 0.3)."""
    base = BASE.joints3d.astype(np.float64)
    c = np.ones(NUM_JOINTS)
    c[FACE] = 0.65
    back = make_person(swapped_joints(base), c, "store")
    side = make_person(base @ rot_y(100.0).T, np.ones(NUM_JOINTS), "store")
    return back, side


def test_batch_follows_patched_params(monkeypatch):
    rng = np.random.default_rng(4242)
    edge_query, edge_refs = between_default_and_patch()
    back_query, side_query = query_side_flips()
    random_queries = [random_person(rng, "f32", drop=0.0) for _ in range(4)]
    refs = [random_person(rng, "store") for _ in range(120)] + edge_refs
    refs += [p for q in random_queries for p in related_refs(q, "store", rng)]
    queries = [(q, COMBOS[(5 * qi) % len(COMBOS)]) for qi, q in enumerate(random_queries)]
    # The edge queries get the default weights and has_joint_conf
    EDGE, BACK, SIDE = 4, 5, 6
    queries += [(edge_query, COMBOS[0]), (back_query, COMBOS[0]), (side_query, COMBOS[2])]

    def run():
        out = []
        for q, (w, mirror, hjc) in queries:
            want = [score_pair(q, r, w, mirror, has_joint_conf=hjc) for r in refs]
            b = score_batch(q, *stack_people(refs), w, mirror, has_joint_conf=hjc)
            out.append((w, want, [b.pair_score(i) for i in range(len(refs))]))
        fb = facing_batch(*stack_people(refs))
        return out, [fb.facing(i) for i in range(len(refs))], [facing_of(r) for r in refs]

    before, _, faces_before = run()
    monkeypatch.setattr(params, "LIMB_CUTOFF_DEG", 60.0)
    monkeypatch.setattr(params, "FACING_CUTOFF_DEG", 150.0)
    monkeypatch.setattr(params, "MIN_LIMBS", 6)
    monkeypatch.setattr(params, "MIRROR_MARGIN", 4.0)
    monkeypatch.setattr(params, "HEAD_WEIGHT", 0.8)
    # Only `params` is patched: facing.py reads it at call time, like pair.py and batch.py.
    monkeypatch.setattr(params, "FACE_HIGH_CONF", 0.7)
    monkeypatch.setattr(params, "AWAY_Z", 0.1)
    after, faces_got, faces_want = run()

    diffs = Diffs()
    for (w, _, _), (_, want, got) in zip(before, after):
        for i, (g, wnt) in enumerate(zip(got, want)):
            compare_pair(g, wnt, w.combine, diffs, f"ref {i}")
    for i, (g, wnt) in enumerate(zip(faces_got, faces_want)):
        compare_facing(g, wnt, diffs, f"person {i}")
    diffs.check()

    # The patches change the reference's results where a batch that kept a default would differ:
    old, new = before[EDGE][1], after[EDGE][1]  # the edge query against every reference
    for f in ("status", "mirrored", "facing_uncertain"):  # MIN_LIMBS; MIRROR_MARGIN; AWAY_Z
        assert any(getattr(a, f) != getattr(b, f) for a, b in zip(old, new)), f
    # ... also on the query side: the query's own check flips against references whose own
    # check is false before and after, so the flip comes from the query.
    clear = [
        all(f is not None and not f.uncertain for f in (a, b))
        for a, b in zip(faces_before, faces_want)
    ]
    for k, flip in ((BACK, (True, False)), (SIDE, (False, True))):  # FACE_HIGH_CONF; AWAY_Z
        assert any(
            a.status == b.status == "ok" and (a.facing_uncertain, b.facing_uncertain) == flip
            for a, b, ref_clear in zip(before[k][1], after[k][1], clear) if ref_clear
        ), k
    assert any(  # AWAY_Z and FACE_HIGH_CONF in facing_of
        a is not None and b is not None and a.uncertain != b.uncertain
        for a, b in zip(faces_before, faces_want)
    )
    gains = [  # with the patches: a mirrored gain above the default margin, within the patched
        score_pair(edge_query, make_person(*mirror_joints3d(r.joints3d, r.conf)),
                   allow_mirror=False).total
        - score_pair(edge_query, r, allow_mirror=False).total
        for r in edge_refs[:7]
    ]
    assert any(0.5 < g <= 4.0 for g in gains), gains


def test_confidences_are_compared_in_their_own_dtype(monkeypatch):
    """A stored float32 0.7 is 0.69999999 as float64: at a threshold of 0.7 it counts in float32
    (as score_pair compares it) and not in float64."""
    monkeypatch.setattr(params, "FACE_HIGH_CONF", 0.7)
    c = np.ones(NUM_JOINTS)
    c[FACE] = 0.7
    back32 = make_person(swapped_joints(BASE.joints3d.astype(np.float64)), c, "store")
    back64 = make_person(back32.joints3d, back32.conf, "f64")  # the same values, as float64
    diffs = Diffs()
    for person, uncertain in ((back32, True), (back64, False)):
        for side, (q, r) in (("reference", (BASE, person)), ("query", (person, BASE))):
            want = score_pair(q, r, allow_mirror=False)
            assert want.facing_uncertain is uncertain, side
            got = score_batch(q, *stack_people([r]), allow_mirror=False).pair_score(0)
            compare_pair(got, want, "average", diffs, f"{side} uncertain={uncertain}")
        compare_facing(facing_batch(*stack_people([person])).facing(0), facing_of(person), diffs,
                       f"facing uncertain={uncertain}")
    # The same for the visibility threshold, which frame.visible_mask reads.
    monkeypatch.setattr(frame_module, "CONF_THRESHOLD", 0.7)
    c = np.ones(NUM_JOINTS)
    c[[J["left_elbow"], J["left_wrist"]]] = float(np.float32(0.7))  # 0.69999998807907...
    for form in ("store", "f64"):
        person = make_person(asym_joints(), c, form)
        for side, (q, r) in (("reference", (BASE, person)), ("query", (person, BASE))):
            want = score_pair(q, r, allow_mirror=False)
            assert want.limbs[LIMB_NAMES.index("left_forearm")].compared is (form == "store")
            got = score_batch(q, *stack_people([r]), allow_mirror=False).pair_score(0)
            compare_pair(got, want, "average", diffs, f"{side} visibility {form}")
    diffs.check()


def test_an_overflowing_limb_scores_zero_as_in_score_pair():
    """A float64 forearm from x = -1e308 to +1e308 has an infinite length, so its direction is
    NaN: score_pair's max(0.0, nan) scores that limb 0 and the pose and total stay numbers. The
    batch must do the same, with the odd person on either side of the pair."""
    j = BASE.joints3d.astype(np.float64)
    j[J["left_elbow"]] = (-1e308, 0.0, 0.0)
    j[J["left_wrist"]] = (1e308, 0.0, 0.0)
    odd = make_person(j, np.ones(NUM_JOINTS), "f64")
    plain = make_person(BASE.joints3d, np.ones(NUM_JOINTS), "f64")
    k = LIMB_NAMES.index("left_forearm")
    diffs = Diffs()
    with np.errstate(over="ignore", invalid="ignore"):  # the reference's own overflow
        for q, r in ((plain, odd), (odd, plain)):
            for w in (ScoreWeights(), ScoreWeights(0.5, 0.5, "product")):
                for mirror in (True, False):
                    want = score_pair(q, r, w, mirror)
                    limb = want.limbs[k]
                    assert want.status == "ok" and limb.compared and math.isnan(limb.angle_deg)
                    assert limb.score == 0.0 and math.isfinite(want.total), want
                    got = score_batch(q, *stack_people([r]), w, mirror).pair_score(0)
                    compare_pair(got, want, w.combine, diffs, f"{w} mirror={mirror}")
    diffs.check()


# --------------------------------------------------------------------------------------------
# Position independence
# --------------------------------------------------------------------------------------------

FIELDS = [f.name for f in dataclasses.fields(BatchScores)]
FACING_FIELDS = [f.name for f in dataclasses.fields(FacingBatch)]


def row_bytes(result, fields, i: int) -> list[bytes]:
    return [np.ascontiguousarray(getattr(result, f)[i]).tobytes() for f in fields]


@pytest.mark.parametrize(
    "weights,allow_mirror,has_joint_conf",
    [
        (ScoreWeights(), True, True),
        (ScoreWeights(0.8, 0.2, "product"), True, False),
        (ScoreWeights(1.0, 0.0, "average"), False, True),
    ],
)
def test_each_reference_scores_the_same_wherever_it_is(weights, allow_mirror, has_joint_conf):
    rng = np.random.default_rng(31)
    query = make_person(asym_joints(), np.ones(NUM_JOINTS), "store")
    refs = [random_person(rng, "store") for _ in range(50)]
    refs += related_refs(query, "store", rng) + list(hand_made().values())
    joints, conf = stack_people(refs)
    n = len(refs)
    kw = dict(weights=weights, allow_mirror=allow_mirror, has_joint_conf=has_joint_conf)
    whole = score_batch(query, joints, conf, **kw)
    faces = facing_batch(joints, conf, has_joint_conf=has_joint_conf)
    assert 10 < int(whole.ok.sum()) < n and int(faces.valid.sum()) < n

    perm = rng.permutation(n)
    dup = list(range(n))
    for i in rng.choice(n, 12):
        dup.insert(int(rng.integers(len(dup) + 1)), int(i))
    for order in (perm, np.array(dup)):
        other = score_batch(query, joints[order], conf[order], **kw)
        other_faces = facing_batch(joints[order], conf[order], has_joint_conf=has_joint_conf)
        for k, i in enumerate(order):
            assert row_bytes(other, FIELDS, k) == row_bytes(whole, FIELDS, i)
            assert row_bytes(other_faces, FACING_FIELDS, k) == row_bytes(faces, FACING_FIELDS, i)
    for i in range(n):
        alone = score_batch(query, joints[i:i + 1], conf[i:i + 1], **kw)
        alone_face = facing_batch(joints[i:i + 1], conf[i:i + 1], has_joint_conf=has_joint_conf)
        assert row_bytes(alone, FIELDS, 0) == row_bytes(whole, FIELDS, i)
        assert row_bytes(alone_face, FACING_FIELDS, 0) == row_bytes(faces, FACING_FIELDS, i)


# --------------------------------------------------------------------------------------------
# Edges, types and score_many
# --------------------------------------------------------------------------------------------


def test_no_references():
    joints, conf = stack_people([])
    assert joints.shape == (0, NUM_JOINTS, 3) and conf.shape == (0, NUM_JOINTS)
    s = score_batch(BASE, joints, conf)
    assert len(s) == 0
    for f in FIELDS:
        assert getattr(s, f).shape[0] == 0
    assert s.limb_compared.shape == s.limb_angle.shape == (0, len(LIMB_NAMES))
    fb = facing_batch(joints, conf)
    assert len(fb) == 0 and all(getattr(fb, f).shape == (0,) for f in FACING_FIELDS)
    assert score_many(BASE, []) == []


@pytest.mark.parametrize(
    "w",
    [
        ScoreWeights(-1.0, 1.0), ScoreWeights(0.0, 0.0), ScoreWeights(1.0, 1.0, "median"),
        ScoreWeights(float("inf"), 1.0), ScoreWeights(1.0, float("nan")),
    ],
)
def test_bad_weights_raise(w):
    for people in ([BASE], []):
        with pytest.raises(ValueError):
            score_batch(BASE, *stack_people(people), w)
        with pytest.raises(ValueError):
            score_many(BASE, people, w)


def test_bad_shapes_and_mixed_dtypes_raise():
    with pytest.raises(ValueError):
        score_batch(BASE, np.zeros((2, NUM_JOINTS, 2)), np.ones((2, NUM_JOINTS)))
    with pytest.raises(ValueError):
        facing_batch(np.zeros((2, NUM_JOINTS, 3)), np.ones((3, NUM_JOINTS)))
    with pytest.raises(ValueError, match="dtypes"):
        stack_people([BASE, make_person(BASE.joints3d, BASE.conf, "f64")])


def test_score_many_equals_score_pair_with_mixed_dtypes():
    rng = np.random.default_rng(5)
    query = random_person(rng, "f64", drop=0.0)
    refs = [random_person(rng, ("f32", "f64", "store")[i % 3]) for i in range(90)]
    refs += related_refs(query, "f64", rng)
    for w, mirror, hjc in COMBOS[::3]:
        got = score_many(query, refs, w, mirror, has_joint_conf=hjc)
        want = [score_pair(query, r, w, mirror, has_joint_conf=hjc) for r in refs]
        diffs = Diffs()
        for i, (g, wnt) in enumerate(zip(got, want)):
            compare_pair(g, wnt, w.combine, diffs, f"ref {i}")
        diffs.check()


def test_results_are_plain_python_types():
    rng = np.random.default_rng(8)
    refs = [random_person(rng, "store") for _ in range(40)]
    s = score_batch(BASE, *stack_people(refs))
    fb = facing_batch(*stack_people(refs))
    seen_ok = seen_face = False
    for i in range(len(refs)):
        ps = s.pair_score(i)
        seen_ok |= ps.status == "ok"
        assert type(ps.status) is str
        for f in ("total", "pose", "facing", "facing_angle_deg"):
            assert type(getattr(ps, f)) is (float if ps.status == "ok" else type(None))
        assert type(ps.mirrored) is bool and type(ps.facing_uncertain) is bool
        assert type(ps.limbs_compared) is int
        for limb in ps.limbs:
            assert type(limb.compared) is bool and type(limb.weight) is float
            want = float if limb.compared else type(None)
            assert type(limb.angle_deg) is want and type(limb.score) is want
        json.dumps(dataclasses.asdict(ps), allow_nan=False)
        face = fb.facing(i)
        if face is not None:
            seen_face = True
            assert type(face.yaw_deg) is float and type(face.pitch_deg) is float
            assert type(face.label) is str and type(face.uncertain) is bool
    assert seen_ok and seen_face
