# Scoring rules

How two people are compared. This is the specification for `posematch/scoring/`. It reads the
`Person` record described in [joint-format.md](joint-format.md) and returns the result types
defined in [posematch/contract.py](../posematch/contract.py) (`PairScore`, `LimbScore`,
`Facing`, `ScoreWeights`).

All numbers named in CAPITALS are starting values that the bake-off tunes. They live in one
place, `posematch/scoring/params.py`.

| Name | Start value | Meaning |
| --- | --- | --- |
| `LIMB_CUTOFF_DEG` | 90 | A limb scores 100 at 0 degrees difference and 0 at this angle or more |
| `FACING_CUTOFF_DEG` | 120 | The facing score is 100 at 0 degrees and 0 at this angle or more |
| `MIN_LIMBS` | 3 | Fewer compared limbs than this gives "not enough body" |
| `MIRROR_MARGIN` | 0.5 | A mirrored match must beat the normal one by more than this many points |
| `HEAD_WEIGHT` | 0.5 | Base weight of the head limb; all other limbs have base weight 1.0 |
| `FACE_HIGH_CONF` | 0.6 | Confidence above which a face joint counts as clearly visible |
| `AWAY_Z` | 0.3 | The chest counts as pointing away from the camera when forward.z is above this |

A joint is visible when `conf >= CONF_THRESHOLD` (from the contract). Only visible joints are
ever read. Select by confidence before any arithmetic: a missing joint may hold NaN.

## 1. Public functions

```python
score_pair(query, ref, weights=ScoreWeights(), allow_mirror=True, *, has_joint_conf=True) -> PairScore
score_pair_2d(query, ref, weights=ScoreWeights(), allow_mirror=True) -> PairScore
facing_of(person, *, has_joint_conf=True) -> Facing | None
```

`has_joint_conf` is keyword-only. It is the flag of the engine that made the people (section 8).

All three are pure: no state, no files, inputs are not modified.

## 2. Pair modes

Fallbacks are chosen for the pair, from what both people have, so both are measured the same
way.

- **Torso mode.** `full` when both shoulders and both hips are visible in both people.
  Otherwise `upper` when both shoulders are visible in both people. Otherwise the result is
  `not_enough_body`.
- **Head mode.** `ears` when both ears are visible in both people. Otherwise `nose` when the nose
  is visible in both. Otherwise the head limb is not compared.

## 3. Torso frame

For one person, in the pair's torso mode. `unit(v)` is `v` divided by its length.

- `s = unit(right_shoulder - left_shoulder)`, the shoulder line toward the person's own right.
- **full:** `neck` is the midpoint of the shoulders, `pelvis` the midpoint of the hips,
  `h = unit(right_hip - left_hip)`. `up = unit(neck - pelvis)`. The right axis starts as
  `unit(s + h)` (as `s` if `s + h` is nearly zero) and is then made perpendicular to `up`:
  `right = unit(r0 - dot(r0, up) * up)`.
- **upper:** the hips are not available, so the image's up direction stands in for the spine.
  `right = s`. `up` starts as `(0, -1, 0)` and is made perpendicular to `right`:
  `up = unit(u0 - dot(u0, right) * right)`.
- `forward = cross(up, right)`, the chest normal, pointing out of the chest.
- The frame matrix is `R = [right, forward, up]` as columns. Its determinant is +1.

If any vector that is normalised has a length below `1e-6`, the frame is invalid and the result
is `not_enough_body`.

## 4. Facing

`R_rel = R_query.T @ R_ref`. The facing difference is the rotation angle of `R_rel`:
`angle = degrees(arccos(clip((trace(R_rel) - 1) / 2, -1, 1)))`, from 0 to 180.

`facing = 100 * max(0, 1 - angle / FACING_CUTOFF_DEG)`.

## 5. Pose

Ten limbs, in the order of `LIMB_NAMES`.

| Limb | From | To | Joints that must be visible in both people |
| --- | --- | --- | --- |
| left_upper_arm | left_shoulder | left_elbow | those two |
| right_upper_arm | right_shoulder | right_elbow | those two |
| left_forearm | left_elbow | left_wrist | those two |
| right_forearm | right_elbow | right_wrist | those two |
| left_thigh | left_hip | left_knee | those two |
| right_thigh | right_hip | right_knee | those two |
| left_shin | left_knee | left_ankle | those two |
| right_shin | right_knee | right_ankle | those two |
| head | neck | head point | both shoulders, plus both ears (`ears` mode) or the nose (`nose` mode) |
| torso_twist | n/a | n/a | both shoulders and both hips (`full` torso mode only) |

The head point is the midpoint of the ears in `ears` mode and the nose in `nose` mode.

**Segment limbs and the head.** For each person the limb direction is `d = unit(to - from)`,
expressed in that person's torso frame: `local = R.T @ d`. The limb's angle is the angle between
the two people's `local` vectors, 0 to 180 degrees. A segment shorter than `1e-9` is not
compared.

**Torso twist.** For each person, project `s` and `h` onto the plane perpendicular to `up`,
normalise them, and take the signed angle from the hip line to the shoulder line about `up`:
`twist = degrees(atan2(dot(cross(h_p, s_p), up), dot(h_p, s_p)))`. The limb's angle is the
absolute difference of the two people's twists, wrapped into 0 to 180. If a projection has a
length below `1e-6`, the limb is not compared.

**Limb score.** `score = 100 * max(0, 1 - angle / LIMB_CUTOFF_DEG)`.

**Limb weight.** Base weight times the lowest confidence among the joints the limb reads, across
both people.

**Pose score.** The weighted mean of the compared limbs' scores.

If fewer than `MIN_LIMBS` limbs are compared, the result is `not_enough_body`.

## 6. Total

With `a = weights.pose / (weights.pose + weights.facing)` and `b = 1 - a`:

- `combine == "average"`: `total = a * pose + b * facing`.
- `combine == "product"`: `total = 100 * (pose / 100) ** a * (facing / 100) ** b`.

Negative weights, weights that are not finite numbers (infinity or NaN), both weights zero, or
an unknown `combine` raise `ValueError`. The weights are checked before anything else, so bad
weights raise even when the pair would be `not_enough_body`.

## 7. Mirrored matches

With `allow_mirror`, the reference is scored a second time after
`mirror_joints3d(ref.joints3d, ref.conf)`. The mirrored result is returned, with
`mirrored = True`, when its status is `ok` and either the normal status is not `ok` or its total
exceeds the normal total by more than `MIRROR_MARGIN`. Otherwise the normal result is returned
with `mirrored = False`.

## 8. Front/back sanity check

For one person with a valid torso frame: the check fails when `forward.z > AWAY_Z` (the chest
points away from the camera) while the nose and both eyes all have confidence at or above
`FACE_HIGH_CONF`. A face that is clearly visible on a body that faces away usually means the
engine confused front and back, or swapped left and right.

`PairScore.facing_uncertain` is true when the check fails for the query or for the reference as
it was scored (mirrored or not).

The check compares the chest direction with independent evidence that the face is visible: the
per-joint confidence of the nose and eyes. An engine without per-joint confidence gives no such
evidence (its adapter sets 1.0 for every joint inside the image), so every back view would fail.
With `has_joint_conf=False` the check is not run: it never fails, and `facing_uncertain` and
`uncertain` are always `False`. One flag covers a pair, because query and reference come from
the same engine. The default, `True`, keeps the check as described above.

## 9. Not enough body

When the result is `not_enough_body`: `status = "not_enough_body"`, `total`, `pose`, `facing` and
`facing_angle_deg` are `None`, `mirrored` and `facing_uncertain` are `False`, and `limbs` still
has ten entries, each with `compared = False`, `angle_deg = None`, `score = None`, `weight = 0.0`.

Framing is not scored. A reference that shows less of the body is not marked down for it; the
result reports how many limbs were compared so the user can see it.

## 10. `facing_of`

Uses the person's own torso mode (`full` if shoulders and hips are visible, else `upper` if the
shoulders are, else returns `None`; also `None` for an invalid frame).

- `yaw_deg = degrees(atan2(forward.x, -forward.z))`: 0 when the chest points at the camera, +90
  when it points to the image's right edge, -90 to the left edge, 180 or -180 facing away.
- `pitch_deg = degrees(asin(clip(-forward.y, -1, 1)))`: positive when the chest tips up toward
  the top of the image.
- `label`, from the absolute yaw: below 22.5 "facing camera"; below 67.5 "three-quarter"; below
  112.5 "profile"; below 157.5 "back three-quarter"; otherwise "facing away". The three middle
  labels get ", toward image right" for a positive yaw and ", toward image left" for a negative
  one.
- `uncertain` is the result of the front/back sanity check, and `False` when
  `has_joint_conf=False`.

## 11. `score_pair_2d`: the flat baseline

The yardstick that shows what depth adds. It reads only x and y of `joints3d`.

- Needs both shoulders visible in both people, otherwise `not_enough_body`.
- The eight segment limbs and the head, with the same visibility rules, head modes, weights and
  cutoff. Limb directions are 2D unit vectors in the image plane, measured against the camera,
  not against the torso. The limb's angle is the angle between the two people's vectors.
- `torso_twist` is never compared.
- `facing` and `facing_angle_deg` are `None`, `facing_uncertain` is `False`, and `total = pose`.
- Mirroring and `MIN_LIMBS` work as in `score_pair`.

## 12. Properties the tests must prove

1. A person against themselves: total, pose and facing are 100, not mirrored, ten limbs compared.
2. Turning the whole reference by a known rotation leaves the pose score at 100 and gives a
   facing angle equal to the rotation angle: about any axis in `full` torso mode, and about the
   vertical (y) axis in `upper` torso mode.
3. Scaling and moving the reference changes nothing.
4. An asymmetric pose against its mirror image: 100 and `mirrored = True` with `allow_mirror`,
   lower and `mirrored = False` without. A symmetric pose against itself is never mirrored.
5. Moving one limb by a known angle changes only that limb's angle and score.
6. A missing joint (confidence 0, NaN coordinates) removes exactly the limbs that read it, never
   produces NaN anywhere, and gives the same result as the same joint with confidence 0 and
   ordinary coordinates.
7. Head mode and torso mode are chosen for the pair.
8. Too few limbs, or shoulders missing in either person, gives `not_enough_body` as in section 9.
9. Swapping query and reference gives the same scores when mirroring is off.
10. The contract's facing-camera skeleton has `forward` at (0, 0, -1), a frame determinant of
    +1, a yaw of 0 and the label "facing camera". A chest pointing to the image's right gives a
    yaw of +90 and "profile, toward image right".
11. The front/back check fires for a skeleton whose left and right shoulders and hips are
    swapped while the face stays visible, and does not fire for the plain skeleton or for a true
    back view without a visible face. With `has_joint_conf=False` it never fires, for the same
    skeletons, and yaw, pitch and label are unchanged.
12. The weights and both `combine` rules give the totals of section 6, and bad weights raise.
13. The 2D baseline: 100 against itself; an in-plane turn of the whole pose by 30 degrees gives
    30 degrees on every compared limb.

## 13. The batch scorer

```python
score_batch(query, ref_joints, ref_conf, weights=ScoreWeights(), allow_mirror=True, *, has_joint_conf=True) -> BatchScores
facing_batch(joints, conf, *, has_joint_conf=True) -> FacingBatch
stack_people(people) -> (joints, conf)
```

`posematch/scoring/batch.py` is a second implementation of sections 2 to 10 for many references
at once, on numpy arrays (`ref_joints` (N, 17, 3), `ref_conf` (N, 17)). The ranking uses it
(`rank_library`), and so does `score_many`. `score_pair` and `facing_of` remain the reference:
this document describes them, and the bake-off harness (and later the compare view) uses them.
`BatchScores.pair_score(i)` and `FacingBatch.facing(i)` build the `PairScore` and `Facing` of
one reference.

`score_batch` is two steps, which a caller that only changes the weights can use itself:
`compare_batch(query, ref_joints, ref_conf, allow_mirror, *, has_joint_conf, limbs=True)` does nearly
all of the work and does not depend on the weights, and `weigh_batch(compared, weights)` gives the
`BatchScores`. With `limbs=False`, as the ranking calls it, the four limb arrays are left out (they
are `None` in the `BatchScores`, and `pair_score` raises ValueError): nearly nine tenths of the
memory. The references are worked on 8,192 at a time, because the working arrays are many
times the size of the result; by the position independence below this changes no number.

The equivalence test, `tests/test_scoring_batch.py`, gates every change to either one:

- On several thousand random and hand-made pairs, and both values of `allow_mirror` and
  `has_joint_conf`, it compares every field with `score_pair` and `facing_of`. Exactly equal:
  status, `mirrored`, `limbs_compared`, `facing_uncertain`, each limb's name and `compared`
  mark, and which values are `None`. Within 1e-9: limb angles, scores and weights, `pose`,
  `total`, `facing` and `facing_angle_deg`. Within 1e-5 only where the maths is ill-conditioned:
  `facing_angle_deg`, `facing` and `total` when the facing angle is below 0.01 or above 179.99
  degrees, and `total` for `product` when pose or facing is below 0.01. A number may be NaN only
  where the reference's is NaN too (a compared limb whose direction overflowed has a NaN angle
  and scores 0, as Python's `max(0.0, nan)` gives); NaN against a number fails. It counts the
  branches the set reaches and fails if one is missing.
- `facing_batch` against `facing_of`: valid (a `Facing` or `None`) and `uncertain` exactly;
  `yaw_deg` circularly, so +180 and -180 agree, within 1e-9, or 1e-5 within 0.01 degrees of
  +/-180; `pitch_deg` within 1e-9, or 1e-5 when its size is above 89.99 degrees; `label` equal
  unless the yaw's size is within 1e-6 degrees of a label boundary (22.5, 67.5, 112.5 or 157.5).
- Position independence: a reference's result is bit-identical wherever it is in the batch and
  whatever else is in it, so two identical references always tie and are then ordered by key.
  The batch therefore does its vector maths element-wise, component by component; it never uses
  `@`, `np.dot`, `einsum` or a sum over the batch axis for a reference's values.
- Confidences are compared with the thresholds in their own dtype (float32 for saved and engine
  people), as `score_pair` does, and the tuned numbers are read from `params` at call time.

Any change to a scoring rule must be made in both implementations, and the equivalence test must
pass with these tolerances unchanged.

So the batch equals `score_pair` within these tolerances, not bit for bit: its numbers may differ
from the reference's in the last bits, most of all the facing angle near 0 or 180 degrees. What
is bit-identical is each reference's own result wherever it sits in the batch. The library tests
that compare a ranking or `score_many` with `score_pair` use the same rule, written once in
`tests/scoring_equivalence.py`.

## 14. Query options

`posematch/query_options.py` changes the input person before it is scored; no scoring rule
changes. `adjust_query(person, QueryOptions(facing, ignored))` returns the person to search with,
and `person` itself when nothing changes.

- **Facing.** `facing` is a key of `FACINGS`: `front` 0, `three_quarter_left` and `_right` -45 and
  45, `profile_left` and `_right` -90 and 90, `back_three_quarter_left` and `_right` -135 and 135,
  `back` 180 (yaw as in section 10; "right" is the image's right). `joints3d` is turned about the
  vertical axis until `facing_of` gives that yaw. Pitch and the pose scores stay the same, up to
  float32 rounding (below 0.0001 points). A person without a usable torso frame is not turned. With
  `allow_mirror` the other variant of a reference may now win on the total, and its pose score is
  then that variant's.
- **Eyes after a turn.** The confidence of both eyes is held just below `FACE_HIGH_CONF` (never
  raised), so the front/back check of section 8 does not mark an input that was turned away on
  purpose. No limb reads the eyes.
- **Ignored parts.** `ignored` holds `arms` (elbows, wrists), `legs` (knees, ankles) or `head`
  (nose, eyes, ears); their confidence is set to 0. Shoulders and hips stay, so the facing score
  is unchanged. When fewer than `MIN_LIMBS` limbs would be left for the input alone
  (`limbs_left`), nothing is ignored (`effective_ignored`); `can_ignore` says so in advance. A
  person without a torso frame (both shoulders) has no limbs left, as nothing is scored for them.
  With the head left out, the front/back check has nothing to go on for the input, so an input
  facing away is not marked uncertain.
