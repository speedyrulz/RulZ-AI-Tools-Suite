# The shared joint format

Every pose engine's output is converted into one record, `Person`, and everything else in the app
reads only that record. The code in [posematch/contract.py](../posematch/contract.py) is the
source of truth; this page explains it. [tests/test_contract.py](../tests/test_contract.py) pins
the conventions.

## The record

| Field | Shape | Meaning |
| --- | --- | --- |
| `joints3d` | 17 x 3, float32 | 3D position of each joint, in the frame below |
| `conf` | 17, float32, 0 to 1 | Evidence that the joint is visible in the image. 0 means "do not use" |
| `joints2d` | 17 x 2, float32 | Pixel position in the image as displayed, for drawing |
| `bbox` | x0, y0, x1, y1 | The person's box in pixels |
| `det_score` | 0 to 1 | The detector's confidence in the whole person |

The 17 joints are the COCO body joints in COCO order: nose, left eye, right eye, left ear, right
ear, then left and right shoulder, elbow, wrist, hip, knee and ankle. "Left" and "right" always
mean the person's own left and right. The five face joints are optional. Neck, pelvis and the
head point are worked out by the scoring code and are not stored.

## The 3D frame

- +x points to the right of the image, +y down, +z away from the camera.
- +z is the line of sight from the camera to the person, not the camera's centre axis. An engine
  that returns true camera-space joints is rotated into this frame by its adapter with
  `view_align`. An engine that works on a crop of the person is already in it.
- x, y and z share one unit. Which unit does not matter, because scoring uses only directions.
  An engine that reports depth on a different scale from x and y must be rescaled by its
  adapter. This is the easiest rule to break and the hardest to notice: the bake-off report
  checks it with bone lengths.

A person facing the camera has `left_shoulder.x > right_shoulder.x`, a head with a smaller y than
the hips, and a nose with a smaller z than the ears. The chest normal is `up x right` and points
at the camera (negative z). `facing_camera_person()` is that skeleton, and the tests assert all
of it.

## Rules for adapters

1. Call `validate_person` on every person returned.
2. Call `check_handedness` on real output: it catches a mirrored or upside-down mapping.
3. Map confidences so that `CONF_THRESHOLD` separates visible from not visible. An engine with
   no per-joint confidence sets 1.0 for joints that project inside the image and 0.0 for joints
   outside it, and declares `has_joint_conf = False`. The front/back sanity check is not run
   for such an engine ([scoring.md](scoring.md), section 8).
4. A joint with confidence 0 may have NaN coordinates. Saved files write `null` for them.
5. `analyse(image, boxes)` accepts person boxes from outside, so that all engines in the bake-off
   can be given the same people.
6. `engine_id` names the model, its file hash, the person detector and the mapping version.
   Saved results with a different id are never mixed.

## Rules for code that reads joints

- Select joints by `conf` before doing arithmetic. A weight of 0 times NaN is still NaN.
- When a fallback is needed (nose instead of ears, shoulders only instead of shoulders and hips),
  pick it for the pair, from what both people have. Never compare one person's ears-based head
  point with the other's nose-based one.
- Mirroring is defined once, in `mirror_joints3d`: negate x, then swap each left joint with its
  right partner.
- A `Person` does not say which engine made it. Code that scores people passes that engine's
  `has_joint_conf` to `score_pair` and `facing_of`. Left out, both assume the engine gives
  confidences, and every back view from an engine without them gets the "facing uncertain"
  mark.

## The pose skeleton picture

[posematch/skeleton.py](../posematch/skeleton.py) draws one person as the OpenPose picture that
ControlNet reads, from `joints2d` and `conf`:

- The picture is RGB on black, the size of the upright (EXIF-turned) picture that `joints2d` belongs
  to. The library saves that size as `width` and `height` with each analysis.
- 18 points in OpenPose order: nose, neck, right shoulder, elbow, wrist, left shoulder, elbow, wrist,
  right hip, knee, ankle, left hip, knee, ankle, right eye, left eye, right ear, left ear.
- The neck is not a stored joint. It is the middle of the two shoulders, drawn when both are there.
- A joint is left out, with its limbs, when its confidence is below `CONF_THRESHOLD`, a coordinate is
  not finite, or it is more than half a pixel outside the outer pixel centres.
- 17 limbs as filled ellipses at 60% of their colour, then the joints as filled circles in full
  colour. Order, colours and shapes are those of ControlNet's OpenPose annotator.
- Joint radius and limb half-width are 4 pixels at a shorter side of 512, scaled with that side and
  never under 2.
- The flipped skeleton is that of `mirror_person` (x becomes `width - 1 - x`, left and right change
  places), so the person's own right side keeps the same colours. It is painted unmirrored and then
  turned over, so it matches a mirrored copy of the picture to the pixel.
