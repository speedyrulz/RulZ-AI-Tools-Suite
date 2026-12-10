"""Time the scoring of one query against many references: the score_pair loop plus facing_of,
against score_batch plus facing_batch (docs/scoring.md section 13). Not a test.

The references are synthetic: the fixture person with joint noise, a random turn about a random
axis and some missing joints, as float32 like saved data. No model is loaded and the data folder
is not touched. The results are checked with the equivalence rule of tests/scoring_equivalence.py.

    python tools/bench_scoring.py [--refs 2000] [--repeat 5] [--seed 1] [--no-mirror]
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))  # run as a file from the repo root
sys.path.insert(0, str(_ROOT / "tests"))  # the equivalence rule the tests use

import numpy as np  # noqa: E402
from scoring_equivalence import Diffs, compare_facing, compare_pair  # noqa: E402

from posematch.contract import (  # noqa: E402
    JOINT_INDEX,
    NUM_JOINTS,
    Person,
    ScoreWeights,
    facing_camera_person,
)
from posematch.scoring import (  # noqa: E402
    facing_batch,
    facing_of,
    score_batch,
    score_pair,
    stack_people,
)


def _rotation(axis: np.ndarray, deg: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = math.radians(deg)
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * (k @ k)


def _person(joints: np.ndarray, conf: np.ndarray) -> Person:
    return Person(
        joints.astype(np.float32), conf.astype(np.float32),
        np.zeros((NUM_JOINTS, 2), dtype=np.float32), (0.0, 0.0, 1.0, 1.0), 1.0,
    )


def references(n: int, seed: int) -> list[Person]:
    rng = np.random.default_rng(seed)
    base = facing_camera_person().joints3d.astype(np.float64)
    pelvis = (base[JOINT_INDEX["left_hip"]] + base[JOINT_INDEX["right_hip"]]) / 2.0
    out = []
    for _ in range(n):
        rot = _rotation(rng.normal(size=3), rng.uniform(0.0, 180.0))
        j = (base + rng.normal(0.0, 0.03, base.shape) - pelvis) @ rot.T + pelvis
        c = rng.uniform(0.4, 1.0, NUM_JOINTS)
        gone = rng.random(NUM_JOINTS) < 0.08
        c[gone] = 0.0
        j[gone] = np.nan
        out.append(_person(j, c))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refs", type=int, default=2000, help="number of references (2000)")
    ap.add_argument("--repeat", type=int, default=5, help="batch runs; the best is shown (5)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-mirror", action="store_true", help="score without mirroring")
    args = ap.parse_args(argv)
    mirror = not args.no_mirror

    refs = references(args.refs, args.seed)
    q = facing_camera_person().joints3d.astype(np.float64)
    q[JOINT_INDEX["left_elbow"]] = (0.35, -0.60, -0.05)
    q[JOINT_INDEX["left_wrist"]] = (0.45, -0.85, -0.20)
    query = _person(q @ _rotation(np.array([0.2, 1.0, 0.1]), 30.0).T, np.ones(NUM_JOINTS))

    t0 = time.perf_counter()
    pairs = [score_pair(query, r, allow_mirror=mirror) for r in refs]
    t1 = time.perf_counter()
    faces = [facing_of(r) for r in refs]
    t2 = time.perf_counter()

    t3 = time.perf_counter()
    joints, conf = stack_people(refs)
    stack_s = time.perf_counter() - t3
    best = math.inf
    for _ in range(max(1, args.repeat)):
        t4 = time.perf_counter()
        scores = score_batch(query, joints, conf, allow_mirror=mirror)
        fb = facing_batch(joints, conf)
        best = min(best, time.perf_counter() - t4)

    diffs = Diffs()
    combine = ScoreWeights().combine
    for i, p in enumerate(pairs):
        compare_pair(scores.pair_score(i), p, combine, diffs, f"reference {i}")
    for i, f in enumerate(faces):
        compare_facing(fb.facing(i), f, diffs, f"reference {i}")
    bit_equal = sum(scores.pair_score(i) == p for i, p in enumerate(pairs))
    largest = ", ".join(f"{k} {v:.2g}" for k, v in sorted(diffs.max.items()) if v) or "none"
    ok = int(scores.ok.sum())
    ref_s = t2 - t0
    print(f"{args.refs} references ({ok} scored ok), mirroring {'on' if mirror else 'off'}")
    print(f"score_pair loop:        {t1 - t0:8.3f} s  ({(t1 - t0) / args.refs * 1e3:.3f} ms each)")
    print(f"facing_of loop:         {t2 - t1:8.3f} s")
    print(f"  together:             {ref_s:8.3f} s")
    print(f"score_batch + facing_batch: {best:8.4f} s  (best of {max(1, args.repeat)})")
    print(f"stack_people:           {stack_s:8.4f} s  (not included above)")
    print(f"speed-up:               {ref_s / best:8.1f} x")
    verdict = "yes" if not diffs.failures else f"NO ({len(diffs.failures)} differences)"
    print(f"equal to score_pair and facing_of within the test tolerances: {verdict}")
    print(f"  bit-identical PairScores: {bit_equal} of {len(pairs)}; largest differences: {largest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
