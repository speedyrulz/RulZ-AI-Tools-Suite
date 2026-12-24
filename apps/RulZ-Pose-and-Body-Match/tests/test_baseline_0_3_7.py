"""The ranking of 0.3.7, recorded before 0.4.0 changed anything: later versions must still give it.

tests/data/baseline_0_3_7.json holds a made-up library (the joints of every reference, so no
random generator or numpy version can change them), the query, and what 0.3.7 ranked. It was
recorded once with the unchanged 0.3.7 code by `PYTHONPATH=. python tests/test_baseline_0_3_7.py`.
Do not record it again to make a failing test pass.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from posematch.contract import (
    JOINT_INDEX,
    NUM_JOINTS,
    Person,
    ScoreWeights,
    facing_camera_person,
    mirror_joints3d,
    person_from_dict,
    person_from_joints3d,
    person_to_dict,
    validate_person,
)
from posematch.library import add_sources, connect, rank_library
from posematch.library.scan import scan_library
from posematch.library.store import get_library_id, save_analysis

FIXTURE = Path(__file__).parent / "data" / "baseline_0_3_7.json"
ENGINE_ID = "baseline-engine"
WEIGHTS = {
    "even": ScoreWeights(),
    "pose_heavy": ScoreWeights(1.0, 0.25),
    "product": ScoreWeights(0.5, 0.5, "product"),
}
RUNS = [
    (name, mirror, joint_conf)
    for name in WEIGHTS for mirror in (True, False) for joint_conf in (True, False)
]


# --------------------------------------------------------------------------------------------
# Building the library (only the recording uses the generator)
# --------------------------------------------------------------------------------------------


class _Lcg:
    """A tiny linear congruential generator, the same everywhere."""

    def __init__(self, seed: int) -> None:
        self.state = seed

    def uniform(self, low: float, high: float) -> float:
        self.state = (self.state * 1664525 + 1013904223) % 2**32
        return low + (high - low) * self.state / 2**32


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])


def _made_up_person(rng: _Lcg, i: int) -> Person:
    joints = facing_camera_person().joints3d.astype(np.float64)
    for name, j in JOINT_INDEX.items():
        if name.endswith(("elbow", "wrist", "knee", "ankle")):
            joints[j] += [rng.uniform(-0.25, 0.25) for _ in range(3)]
        else:
            joints[j] += [rng.uniform(-0.01, 0.01) for _ in range(3)]
    if i % 3 != 0:
        joints = joints @ _rot_y(rng.uniform(-180, 180)).T
    conf = np.array([rng.uniform(0.35, 1.0) for _ in range(NUM_JOINTS)], dtype=np.float32)
    if i % 4 == 1:  # missing joints
        for _ in range(3):
            conf[int(rng.uniform(0, NUM_JOINTS))] = 0.0
    if i % 11 == 5:  # waist up
        for name in ("left_knee", "right_knee", "left_ankle", "right_ankle", "left_hip", "right_hip"):
            conf[JOINT_INDEX[name]] = 0.1
    if i % 13 == 7:  # too little body: no shoulder, or head and shoulders only
        if i % 2:
            conf[JOINT_INDEX["left_shoulder"]] = 0.0
        else:
            conf[JOINT_INDEX["left_elbow"]:] = 0.0
    if i % 6 == 2:
        joints, conf = mirror_joints3d(joints, conf)
    joints = joints.astype(np.float32)
    joints[conf == 0.0] = np.nan
    person = person_from_joints3d(joints, conf)
    validate_person(person)
    return person


def _build(tmp_path: Path, people: list[Person]) -> Path:
    """A data folder with a library "L": one dummy file per person, saved as analysed."""
    data, folder = tmp_path / "data", tmp_path / "refs"
    folder.mkdir()
    for i in range(len(people)):
        (folder / f"r{i:02d}.png").write_bytes(b"x")
    for name in ("none.png", "new.png"):
        (folder / name).write_bytes(b"x")
    add_sources(data, "L", [folder])
    conn = connect(data)
    try:
        scan_library(conn, get_library_id(conn, "L"))
        for file_id, path in [tuple(r) for r in conn.execute("SELECT id, path FROM files")]:
            name = os.path.basename(path)
            if name == "new.png":
                continue
            st = os.stat(path)
            found = [] if name == "none.png" else [people[int(name[1:3])]]
            save_analysis(
                conn, file_id, ENGINE_ID, True, size=st.st_size, mtime_ns=st.st_mtime_ns,
                status="ok" if found else "no_person", error=None, width=512, height=768,
                analyse_s=0.0, people=found,
            )
    finally:
        conn.close()
    return data


def _run(tmp_path: Path, data: Path, query: Person, name: str, mirror: bool, joint_conf: bool) -> dict:
    result = rank_library(
        data, "L", ENGINE_ID, joint_conf, query, weights=WEIGHTS[name], allow_mirror=mirror
    )
    out = result.to_dict()

    def rel(path: str) -> str:
        return Path(path).relative_to(tmp_path).as_posix()

    return {
        "order": [rel(e["path"]) for e in out["ranked"]],
        "totals": [round(e["total"], 9) for e in out["ranked"]],
        "mirrored": {rel(e["path"]): e["mirrored"] for e in out["ranked"]},
        "groups": {g: [rel(e["path"]) for e in entries] for g, entries in out["groups"].items()},
        "keys": {
            "result": sorted(out),
            "settings": sorted(out["settings"]),
            "ranked": sorted({k for e in out["ranked"] for k in e}),
            "group_entry": sorted({k for es in out["groups"].values() for e in es for k in e}),
        },
    }


def _record() -> None:
    import tempfile

    rng = _Lcg(3720)
    people = [_made_up_person(rng, i) for i in range(60)]
    query = _made_up_person(rng, 2 * 12)
    with tempfile.TemporaryDirectory() as tmp:
        data = _build(Path(tmp), people)
        runs = {
            f"{n}|{m}|{c}": _run(Path(tmp), data, query, n, m, c) for n, m, c in RUNS
        }
    FIXTURE.parent.mkdir(exist_ok=True)
    text = json.dumps(
        {"query": person_to_dict(query), "people": [person_to_dict(p) for p in people], "runs": runs},
        separators=(",", ":"), allow_nan=False,
    )
    FIXTURE.write_text(text + "\n", encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------------------------
# The test
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def baseline() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def library(tmp_path_factory, baseline):
    tmp = tmp_path_factory.mktemp("baseline")
    return tmp, _build(tmp, [person_from_dict(p) for p in baseline["people"]])


@pytest.mark.parametrize("name,mirror,joint_conf", RUNS)
def test_ranking_is_still_that_of_0_3_7(baseline, library, name, mirror, joint_conf):
    tmp, data = library
    old = baseline["runs"][f"{name}|{mirror}|{joint_conf}"]
    new = _run(tmp, data, person_from_dict(baseline["query"]), name, mirror, joint_conf)
    assert new["keys"] == old["keys"]
    assert new["groups"] == old["groups"]
    assert new["mirrored"] == old["mirrored"]
    assert sorted(new["order"]) == sorted(old["order"])
    was = dict(zip(old["order"], old["totals"]))
    for path, total in zip(new["order"], new["totals"]):
        assert total == pytest.approx(was[path], abs=1e-6), path
    # the same order, except that two totals closer than the tolerance may change places
    for place, (mine, theirs) in enumerate(zip(new["order"], old["order"])):
        if mine != theirs:
            assert abs(was[mine] - was[theirs]) < 1e-6, f"place {place}: {mine} instead of {theirs}"


def test_the_baseline_covers_what_it_claims(baseline):
    runs = baseline["runs"]
    even = runs["even|True|True"]
    assert len(baseline["people"]) == 60
    assert any(even["mirrored"].values()) and not all(even["mirrored"].values())
    assert even["groups"]["not_enough_body"] and even["groups"]["no_person"]
    assert even["groups"]["not_analysed"]
    assert any(None in p["joints3d"][j] for p in baseline["people"] for j in range(NUM_JOINTS))
    assert even["order"] != runs["pose_heavy|True|True"]["order"]


if __name__ == "__main__":
    _record()
