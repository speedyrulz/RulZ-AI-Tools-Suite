"""The equivalence rule between the batch scorer and the reference (docs/scoring.md section 13).

Shared by tests/test_scoring_batch.py and tests/test_library_rank.py, so both compare with the
same rule. The rule is fixed: do not loosen it to make a change pass.

- Exactly equal: status, mirrored, limbs_compared, facing_uncertain, each limb's name and
  compared mark, and which values are None.
- Within 1e-9: limb angles, scores and weights, pose, total, facing and facing_angle_deg.
- Within 1e-5 only where the maths is ill-conditioned: facing_angle_deg, facing and total when
  the facing angle is below 0.01 or above 179.99 degrees; total for the product rule when pose
  or facing is below 0.01.
- Facing of one person: valid and uncertain exactly; yaw circularly (+180 and -180 agree) and
  pitch within 1e-9, or 1e-5 within 0.01 degrees of +/-180 yaw or +/-90 pitch; the label equal
  unless the yaw is within 1e-6 degrees of a label boundary.
- A number compared within a tolerance may be NaN only where the reference's is NaN too (a limb
  whose direction overflowed has a NaN angle in score_pair); NaN against a number fails.
"""

from __future__ import annotations

import math

LABEL_BOUNDS = (22.5, 67.5, 112.5, 157.5)
SCORE_FIELDS = ("pose", "facing_angle_deg", "facing", "total")


class Diffs:
    """Largest difference seen per field, and the failures."""

    def __init__(self) -> None:
        self.max: dict[str, float] = {}
        self.failures: list[str] = []

    def close(self, name: str, got: float, want: float, tol: float, where: str) -> None:
        if math.isnan(got) and math.isnan(want):
            d = 0.0  # the reference's own NaN (a limb direction that overflowed), matched
        else:
            d = abs(got - want)
            if math.isnan(d):  # NaN against a number
                d = math.inf
        self.max[name] = max(self.max.get(name, 0.0), d)
        if not d <= tol:
            self.failures.append(f"{where}: {name} {got!r} != {want!r} (tolerance {tol})")

    def equal(self, name: str, got, want, where: str) -> None:
        if got != want:
            self.failures.append(f"{where}: {name} {got!r} != {want!r}")

    def check(self) -> None:
        assert not self.failures, f"{len(self.failures)} differences:\n" + "\n".join(
            self.failures[:20]
        )


def tolerance(field: str, want, combine: str) -> float:
    """The allowed difference in one number of an ok result; `want` is score_pair's result."""
    ill_facing = want.facing_angle_deg < 0.01 or want.facing_angle_deg > 179.99
    if field in ("facing_angle_deg", "facing"):
        return 1e-5 if ill_facing else 1e-9
    if field == "total":
        ill_product = combine == "product" and (want.pose < 0.01 or want.facing < 0.01)
        return 1e-5 if ill_facing or ill_product else 1e-9
    return 1e-9


def compare_scores(
    got, want, combine: str, diffs: Diffs, where: str, fields=SCORE_FIELDS
) -> None:
    """The numbers of two ok results (a PairScore, or anything with the same fields such as a
    RankedEntry) against score_pair's `want`."""
    for f in fields:
        diffs.close(f, getattr(got, f), getattr(want, f), tolerance(f, want, combine), where)


def compare_pair(got, want, combine: str, diffs: Diffs, where: str) -> None:
    """Every field of a PairScore against score_pair's `want`."""
    for f in ("status", "mirrored", "limbs_compared", "facing_uncertain"):
        diffs.equal(f, getattr(got, f), getattr(want, f), where)
    for f in SCORE_FIELDS:
        diffs.equal(f + " is None", getattr(got, f) is None, getattr(want, f) is None, where)
    diffs.equal("limb count", len(got.limbs), len(want.limbs), where)
    for lg, lw in zip(got.limbs, want.limbs):
        diffs.equal("limb name", lg.name, lw.name, where)
        diffs.equal(lw.name + ".compared", lg.compared, lw.compared, where)
        for f in ("angle_deg", "score", "weight"):
            a, b = getattr(lg, f), getattr(lw, f)
            diffs.equal(f"{lw.name}.{f} is None", a is None, b is None, where)
            if a is not None and b is not None:
                diffs.close("limb " + f, a, b, 1e-9, f"{where} {lw.name}")
    if want.status == "ok" and got.status == "ok":
        compare_scores(got, want, combine, diffs, where)


def compare_facing(got, want, diffs: Diffs, where: str) -> None:
    """A Facing (or None) against facing_of's `want`."""
    diffs.equal("valid", got is not None, want is not None, where)
    if got is None or want is None:
        return
    diffs.equal("uncertain", got.uncertain, want.uncertain, where)
    near_back = abs(abs(want.yaw_deg) - 180.0) < 0.01
    d_yaw = abs((got.yaw_deg - want.yaw_deg + 180.0) % 360.0 - 180.0)  # +180 and -180 agree
    diffs.close("yaw_deg (circular)", d_yaw, 0.0, 1e-5 if near_back else 1e-9, where)
    diffs.close("pitch_deg", got.pitch_deg, want.pitch_deg,
                1e-5 if abs(want.pitch_deg) > 89.99 else 1e-9, where)
    if min(abs(abs(want.yaw_deg) - b) for b in LABEL_BOUNDS) >= 1e-6:
        diffs.equal("label", got.label, want.label, where)
