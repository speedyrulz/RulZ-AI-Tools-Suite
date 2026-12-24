# Engine notes for the adapters

Facts behind the engine adapters (task 1.5b), collected from 2026-12-06 on. Each adapter
turns one engine's output into the `Person` record of [joint-format.md](joint-format.md).

How each fact was established is marked:

- **[source]** the orchestrator had the project's own source file or license text fetched and
  read the quoted lines, or read the installed code.
- **[Codex]** reported by Codex from the project's pages, not re-read.
- **[measured]** read from this PC, from the server's response, or from running the model on
  CPU.

RTMW3D-x runs on the CPU and NLF on an NVIDIA card. Both have adapters and have run on public test
photos ([test-photos.md](test-photos.md)). NLF is the app's default engine. SAM 3D Body has not
been downloaded or run.

## This PC

- Python 3.12.10 with numpy 2.4.0, onnxruntime-gpu 1.31.1 (lists the CUDA and TensorRT
  providers), opencv-python and opencv-python-headless 4.13.0.92, Pillow 12.2.0, pillow_heif
  1.8.0, pytest 9.0.3, tqdm 4.68.3, scikit-image 0.26.0. **[measured]**
- Two GPUs. `nvidia-smi` index 0 is the RTX 5060 Ti (it runs the user's ComfyUI server), index 1
  is the RTX 4060 Ti. CUDA's own default order is reported to be the reverse. Choose a card by
  name, never by a bare index, and set `CUDA_DEVICE_ORDER=PCI_BUS_ID` before the GPU runtime is
  imported so that device ids match `nvidia-smi`. **[measured]** for the `nvidia-smi` order; the
  CUDA default order comes from the user's notes and is not re-checked.
- Whether onnxruntime-gpu 1.31.1 runs on the RTX 5060 Ti is not confirmed by any documentation.
  **[Codex]**
- Any GPU run needs the user's yes first: which card, what runs, roughly how long.
- ONNX Runtime can fall back to the CPU without raising when a GPU provider fails to start. After
  loading on a GPU, check `session.get_providers()`, or the timings are CPU timings.

## RTMW3D-x through rtmlib

**Installed.** `install.bat` makes a private `.venv` and installs rtmlib 0.0.16 with
`pip install --no-deps -r requirements-rtmw3d.txt`. (The measurements below were made in an earlier
`.venv` with `--system-site-packages`.) rtmlib's declared requirements are
`numpy`, `onnxruntime`, `opencv-contrib-python`, `opencv-python` and `tqdm`.
**[source]** They were left out on purpose: the CPU-only `onnxruntime` beside the
`onnxruntime-gpu` from `requirements.txt` can hide the GPU providers. rtmlib 0.0.16 calls only OpenCV
functions that plain `opencv-python` has (`resize`, `warpAffine`, `getAffineTransform`, `dnn`,
drawing), so the contrib build is not needed. **[measured]**

**Files** (in the git-ignored `models/` folder, downloaded 2026-12-06). **[measured]**

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `models/rtmw3d-x/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx` | 369,330,857 | `4a289c0e99d47eb595e99679d9d4a2d1def1b4241f9adcbafba44b9ff585ebcd` |
| `models/yolox-m-humanart/yolox_m_8xb8-300e_humanart-c2c7a14a.zip` | 94,223,081 | `a000224fd8ba283202bc62d4a5fcdfe353adb9f468777dbac1ea2ada2093adde` |
| `end2end.onnx` inside that zip (the detector the adapter loads) | 101,400,344 | `3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23` |

The adapter (`posematch/engine/rtmw3d.py`) checks the size and the SHA-256 of both files it
loads and refuses any other file. Both checksums are part of its `engine_id`, so saved results
always name the exact model files that made them. Checking takes under a second.

- The pose model comes from `huggingface.co/Soykaf/RTMW3D-x` (a third party's conversion,
  labelled Apache 2.0, no login). **[Codex]** for the license label.
- The zip comes from `download.openmmlab.com`. It is unpacked to
  `models/yolox-m-humanart/extracted/`. The detector is
  `20230928/yolox_onnx/yolox_m_8xb8-300e_humanart-c2c7a14a/end2end.onnx` (101,400,344 bytes),
  beside `pipeline.json`, `deploy.json`, `detail.json` and two sample pictures. The terms of
  this file are not confirmed. **[Codex]**
- **rtmlib downloads a model whenever the path it is given does not exist** (`BaseTool.__init__`
  calls `download_checkpoint`), into `~/.cache/rtmlib/hub/checkpoints`. **[source]** An adapter
  must check both paths itself and raise before it hands them to rtmlib, and must never use
  `Wholebody3d` or a default path.

**The two models.** **[measured]**

- Detector: input `input`, float, shape (1, 3, 640, 640). Outputs `dets` (1, N, 5) with x0, y0,
  x1, y1 and a score, and `labels` (1, N). The overlap filter is inside the model. Its own
  `pipeline.json` says: resize keeping the aspect ratio to 640, pad with 114, `to_rgb: false`,
  mean 0, std 1. So it takes **BGR** pixels, 0 to 255. rtmlib's `YOLOX.preprocess` does the
  resize and pad (image in the top-left corner) and returns the ratio; boxes are divided by the
  ratio to get image pixels. rtmlib's `YOLOX.postprocess` keeps boxes with a score above 0.3 and
  **throws the scores away**. **[source]**
- Pose model: input `input`, float, shape (1, 3, 384, 288): a crop 288 wide and 384 high.
  Outputs three score tables for 133 keypoints: x with 576 bins, y with 768 bins, depth with
  576 bins. Two bins are one unit, so depth has **288 units**.
- Upstream's config for this model (`rtmw3d-x_8xb32_cocktail14-384x288.py` in mmpose's
  `projects/rtmpose3d`): codec `input_size=(288, 384, 288)`, `simcc_split_ratio=2.0`,
  `root_index=(11, 12)`, no `z_range` (so the default 2.1744869 applies); pre-processing mean
  `[123.675, 116.28, 103.53]`, std `[58.395, 57.12, 57.375]`, `bgr_to_rgb=True`;
  `test_cfg=dict(flip_test=False)`. **[source]** So the pose model takes **RGB** pixels with
  those means. rtmlib's documented use passes BGR to both models.
- The 133 keypoints follow COCO-WholeBody; the first 17 are the COCO body joints in the
  contract's order. On the sample photo of a person facing the camera, the left shoulder came
  out on the image's right side, as it must. **[measured]**

**Traps.**

1. **rtmlib 0.0.16 computes depth with the wrong number.** It divides by half of the crop
   *height* (384 / 2 = 192). Upstream divides by half of the *depth* size (288 / 2 = 144).
   rtmlib's depth is therefore shifted by about -0.54 and shrunk to 75 %. The right formula,
   from the raw output: `z = (z_bin / 2 / 144 - 1) * 2.1744869`. Zero is the middle of the two
   hips. Larger is farther from the camera. The code never names the unit; upstream reports its
   error on the H3WB test set as 0.057, which fits metres. **[source]** and **[measured]**. An
   adapter decodes the raw model output itself and does not use rtmlib's `keypoints`.
2. **Depth is on a different scale from x and y.** x and y come out in pixels of the crop, depth
   in metres relative to the hips. The contract needs one unit on all three axes, so the adapter
   has to find metres per image pixel for each person, from bone lengths. An arbitrary photo has
   no known focal length, so nothing better is available. The bone-length tables in the bake-off
   report are the check.
3. **Crop pixels to image pixels:** `xy_image = xy_crop / (288, 384) * scale + center -
   0.5 * scale`, with `center` and `scale` as returned by `RTMPose3d.preprocess`. **[source]**
4. **An empty box list means "the whole image"** in rtmlib's `RTMPose3d.__call__`. The adapter
   must return no people when the detector finds none, and when it is given an empty list.
   **[source]**
5. **The score ignores depth.** It is the lower of the x and y peak values and can go slightly
   above 1. On the sample photos, clearly visible joints scored 0.65 to 0.95, knees and ankles
   outside the photo 0.04 to 0.31, and joints at the photo's edge 0.27 to 0.55. **[measured]**
   The mapping to the contract's `CONF_THRESHOLD` has to be tuned on real images.
6. **Depth is noisy.** On the same photo and its mirror image, x and y of confident joints
   agreed within about 3 pixels, but the depth of one shoulder differed by 9.5 units (about
   14 cm), which turns the body's facing by roughly 20 degrees. One eye differed by 16 units.
   **[measured]** on one photo. Upstream runs without mirror-averaging by default.
7. **Speed on this PC's CPU:** detector 0.3 to 0.6 s, pose model 0.2 to 0.55 s per person.
   **[measured]**, a casual figure from a few runs.

**What the adapter measured** on the two scikit-image sample photos and their mirror images
(CPU, 2026-12-06). **[measured]**

- Detector: one box per photo with scores 0.92 to 0.96; a second box with score 0.15 to 0.24 on
  the astronaut photo, below the 0.3 cutoff; no box on a plain grey image. All labels are 0.
- Largest difference between a photo and its mirror image, over joints visible in both: plain
  engine 12.95 px and 0.287 m of depth; mirror-averaged engine 3.26 px and 0.083 m.
- Body facing (yaw) from the scoring module: astronaut +8.6° plain and -10.2° averaged; the coat
  photo -42.6° plain and +0.7° averaged, while the photo shows the man turned toward the right
  edge of the picture. On that photo the model put the far shoulder and hip nearer to the camera
  than the near ones.
- Scale: 0.0019 to 0.0024 metres per pixel from 6 to 10 bones. 3D bone length over the table
  value: medians 0.65 (right thigh) to 1.2 (left upper arm), single values up to 1.83. The
  table in `SCALE_BONES` is a starting point to calibrate on real images.
- Not covered by these photos: legs and feet, a back view, boxes that reach outside the image,
  and EXIF-rotated files.

**What the adapter measured on six public full-body photos** and their mirror images (CPU,
2026-12-06; the photos are listed in `docs/test-photos.md`). **[measured]**

- Detector: 1 to 6 people per photo above the 0.3 cutoff; the main person came first in the
  prominence order on all six.
- Joints visible: 17 of 17 on five photos; 15 of 17 on the long-jump side view.
- Facing (yaw) on the four photos where the person faces the camera: mirror-averaged engine
  -0.9° to +0.7°; plain engine -5.6° to +31.0°.
- Facing on the long-jump side view, photo and mirror image: plain +1.6° and -76.2°; averaged
  +44.2° and -21.7°. Pitch on the same photo: -40.3° to -59.1°.
- Facing on the side lunge, photo and mirror image: plain +6.5° and -1.6°; averaged +17.4° and
  -17.5°.
- A photo scored against its own mirror image: plain 59.7 to 95.5; averaged 76.6 to 99.1. The
  averaged engine matched all six mirror images as mirrored. The plain engine did not on two:
  the arms-overhead photo (a real miss) and the standing photo with hands on hips (a tie: the
  pose is nearly the same on both sides, 95.5 either way).
- 3D bone length over the `SCALE_BONES` value, over 18 analysed images per engine (the six
  photos, each as input, as reference and as mirror image): medians 0.91 to 1.03 for shoulder
  width, torso, upper arm, forearm and shin; hip width 0.80 to 0.85; thigh 0.82 to 0.99.
- Thigh by photo, averaged engine, 3D length over the table value and the depth difference
  between hip and knee: kneeling photo, forward thigh 0.29 (0.01 m) and kneeling-side shin 0.25
  (0.02 m); arms-overhead photo, forward thigh 0.48 (0.05 m); side lunge, forward thigh 0.65
  (0.04 m); thighs that lie across the picture 0.82 to 1.04. A thigh that points at the camera
  needs about 0.4 m of depth.
- Kneeling photo scored against the standing photo with the same arm position, averaged engine:
  total 87.5; forward thigh judged 10.9° from the standing thigh (limb score 87.8); kneeling-side
  shin 158.0° (limb score 0).

A reading of the last two points, not a measurement: the model gives a limb that points toward
or away from the camera almost no depth, so poses that differ mainly in depth look alike.
- Time per image: plain 0.74 s median with detection (0.42 to 0.45 s with one person in the
  photo, 1.54 to 2.15 s with six); averaged 1.06 s median for the pose step alone.
- Not covered: a back view, a plain standing side view, sitting.

**What the adapter measured on the seven photos of the second public group** and their mirror
images (CPU, 2026-12-06; `PLAN.md`, section 9, fifth run). **[measured]**

- Detector: one person on six photos and two on the 446th photo; the main person came first on
  all seven.
- Joints visible, plain variant: 17 of 17 on six photos, also where hands are hidden behind
  the back or in front of the body; 15 of 17 on the ranger in the water (far elbow and wrist
  under the cutoff). The averaged variant was not looked at for this.
- Hidden hands in depth, plain variant, against the middle of the hips in torso lengths:
  behind the back of the person facing the camera 0.37 and 0.44 farther from the camera; in
  front of the body in the back view 0.22 and 0.25 farther. Both are the correct side. The far
  wrist of the ranger in the water and of the tomb guard gets almost no depth: between 0.16
  nearer and 0.08 farther over both variants (NLF: 0.50 and 0.46 farther).
- Back view: +179.2° plain, -179.9° averaged, "facing away" both times.
- Bodies turned to the side, by eye about 60° to 90°: the 446th photo -9.3° plain and -2.2°
  averaged; the man on the bench +12.7° and +20.9°; the tomb guard +36.7° and -26.0° (he walks
  toward the right edge); the ranger in the water -111.8° and -82.8°. NLF on the same four:
  -60.6°, +82.4°, +84.1°, -86.6°.
- A photo scored against its own mirror image, all 13 public photos: plain 64.1 to 97.6;
  averaged 67.0 to 99.1. The tomb guard's mirror image came fifth (plain) and third (averaged)
  in its ranking. These figures come from the harness, which reads each mirror image from its
  JPEG file. The six-photo figures above (plain from 59.7, averaged from 76.6) were measured
  by a one-off script on the flipped picture in memory, so the two sets are not the same
  measurement; why the lowest plain value differs was not looked into.
- Left/right length check over 39 images: upper arms outside the limit in 6 of 37 (plain) and
  10 of 39 (averaged); thighs in 11 of 36 and 9 of 36.
- Time per image over 39 images: plain 1.04 s median with detection; averaged 0.81 s median for
  the pose step alone.

## SAM 3D Body (Meta)

- **License.** The SAM License grants use, copying, modification and distribution, with no
  research-only or non-commercial limit. Conditions: obey the law and export controls, no
  military or weapons use, no reverse engineering, keep the license with any copy. **[source]**
- **Weights.** Gated on Hugging Face: the user requests access and accepts the terms under their
  own account. `facebook/sam-3d-body-dinov3`: `model.ckpt` 2.11 GB plus `assets/mhr_model.pt`
  696 MB. `facebook/sam-3d-body-vith`: `model.ckpt` 1.69 GB plus the same 696 MB file. **[Codex]**
- **Runtime.** Official setup: Python 3.11, PyTorch (no version pinned), Detectron2. **[Codex]**
  The estimator moves its batch to `"cuda"` with a hard-coded string, so it needs an NVIDIA GPU
  and the card must be chosen with `CUDA_VISIBLE_DEVICES`. **[source]** It needs its own Python
  environment, separate from the app's.
- **Output per person:** `bbox`, `focal_length`, `pred_keypoints_3d`, `pred_keypoints_2d`,
  `pred_vertices`, `pred_cam_t`, `pred_joint_coords`, `global_rot`, pose and shape parameters.
  There is no per-joint confidence, so the adapter sets `has_joint_conf = False` and marks joints
  that project outside the image as not visible. **[source]**
- **Keypoints.** 70 keypoints ("mhr70"). The ones the contract needs:
  0 nose, 1 left_eye, 2 right_eye, 3 left_ear, 4 right_ear, 5 left_shoulder, 6 right_shoulder,
  7 left_elbow, 8 right_elbow, 9 left_hip, 10 right_hip, 11 left_knee, 12 right_knee,
  13 left_ankle, 14 right_ankle, **41 right_wrist, 62 left_wrist**. The wrists are not at 9 and
  10. The same file has a `body_keypoint_names` list in COCO-like order: do not index by it.
  **[source]**
- **Not established:** the axis directions and units of `pred_keypoints_3d`, and whether it
  already includes `pred_cam_t`. Read the model head before writing the adapter, then use
  `view_align` with the person's camera-space position.
- **Boxes.** The estimator accepts boxes from outside, or uses a detector (the demo uses ViTDet
  through Detectron2), or treats the whole image as one crop. **[Codex]**
- **Faster third-party build.** Embedl publishes an ONNX and TensorRT version and reports 43.4 ms
  per image and 1,718 MiB of GPU memory on an NVIDIA L4. It has its own license on top of the
  gate, and Windows support is not confirmed. **[Codex]**

## NLF (Neural Localizer Fields)

Facts marked **[source]** in this section were read from the project's GitHub repo
(`isarandi/nlf`), its releases and its issue reports on 2026-12-06.

**On this PC (2026-12-06).** `nlf_l_multi_0.3.2.patch6.torchscript` is downloaded to the
git-ignored `models/nlf/` folder: 549,527,206 bytes, SHA-256 equal to the one GitHub lists.
**[measured]** It cannot run on the CPU. It has run on the RTX 4060 Ti only, each time with
the owner's yes for that job, over the six public test photos and their mirror images: first
with a one-off script (numbers under "GPU run" below), then through its adapter,
`posematch/engine/nlf.py` (under "The adapter" below).

### GPU run on the RTX 4060 Ti (2026-12-06) **[measured]**

One process, 83.4 seconds on the card, no failed call. The saved output is in the git-ignored
file `_local/nlf-gpu/run1.json`, with the joints drawn on the photos in
`_local/nlf-gpu/overlays/`.

**How it was called. An adapter should do the same.**

- **Choosing the card.** `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=<the card's
  UUID>` (the `GPU-...` value from `nvidia-smi --query-gpu=name,uuid`), set before `torch` is
  imported. The process then sees one card, as `cuda:0`. This works on Windows. Check
  `torch.cuda.device_count() == 1` and the card's name before loading.
- **Loading.** `import torchvision`, then `torch.jit.load(path, map_location="cuda:0").eval()`:
  4.6 seconds, 538 MiB.
- **Asking for the app's joints.** The model's own list of body points is
  `model.crop_model.canonical_locs()`, 867 points. `model.per_skeleton_indices["coco_19"]` holds
  the 19 rows of that list that make up the `coco_19` set, in the order of
  `model.per_skeleton_joint_names["coco_19"]`: neck, nose, pelv, lsho, lelb, lwri, lhip, lkne,
  lank, rsho, relb, rwri, rhip, rkne, rank, leye, lear, reye, rear.
  `weights = model.get_weights_for_canonical_points(points)` turns those 19 points into what the
  pose calls need. This step is done once after loading, and it also runs on a CPU.
- **Pose from given boxes.** `model.estimate_poses_batched(images, [boxes], weights, num_aug=1)`.
  - `images`: uint8, shape (1, 3, height, width), RGB, on the card.
  - `boxes`: one float32 tensor per image with one row per person: x, y, width, height in
    pixels, x and y being the top-left corner. Not two corners.
  - Returns `poses3d` (people, 19, 3), `poses2d` (people, 19, 2) and `uncertainties`
    (people, 19), each as a list with one tensor per image.
  - `num_aug=5`, the call's own default, analyses five altered copies of each crop and averages
    them.
- **Pose with its own detector.** `model.detect_poses_batched(images, weights, num_aug=1)`
  returns the same three plus `boxes`: x, y, width, height, score, one row per person found.
- **Body-model fit.** `model.estimate_smpl_batched(images, [boxes])` takes boxes with a fifth
  column, the score (1.0 was used). Its `joints3d` are the 24 SMPL joints, which have no nose,
  eyes or ears.

**What comes back.**

- **Units and axes.** 3D joints are in millimetres in the camera's frame: +x to the image's
  right, +y down, +z away from the camera. That is the shared format's frame, and
  `check_handedness` passed on all 12 images. `trans` from the body-model call is in metres.
- **Not view-aligned.** The joints are relative to the camera's centre axis, not to the line of
  sight to the person, so the adapter has to apply `view_align` with the pelvis as the centre.
  With no camera given the model assumes a 55° field of view. On the one photo where the person
  stands near the edge (the Murph photo), aligning changed the facing angle from +12.2° to
  +21.6°. A wrong field-of-view guess would change that correction.
- **2D joints.** In pixels of the full image. They sit on the body in all six photos (checked by
  eye on the drawn joints). Against RTMW3D-x's 2D joints they differ by 0.9% to 1.8% of the
  box height on average in ten images, and by 4.0% and 4.3% on the long-jump pair, where
  RTMW3D-x marks the far leg as hidden.
- **Uncertainty.** One value per joint, between 0.018 and 0.173 over the 12 images, with a
  median per image of 0.039 to 0.079. The highest values were on ankles, wrists, knees and one
  elbow. Its
  unit is not established. Every body in this set is fully visible, so the set cannot show
  which value means "hidden": the confidence mapping is still open.
- **Repeatable.** The same call twice on the same image changed no 3D joint by more than
  0.88 mm.

**Time and memory.**

| What | Measured |
| --- | --- |
| Loading onto the card | 4.6 s |
| First two calls of a kind (pose with boxes, body-model fit, own detector) | 5.4 to 14.9 s each (the file optimises itself on first use) |
| `estimate_poses_batched`, 19 joints, 1 pass, one person | median 66 ms, 59 to 87 ms |
| `estimate_smpl_batched`, one person | median 124 ms, 118 to 135 ms |
| `estimate_poses_batched`, 5 passes | 70 to 90 ms once warm (first pass only, not repeated) |
| `detect_poses_batched` | not measured warm: 0.08 to 4.5 s in its first pass, after the first two calls |
| Memory after loading | 538 MiB allocated |
| Largest memory PyTorch held | 1,256 MiB, including a 4480 x 6720 image (86 MiB) |
| Card memory, all programs | 3,321 MiB before, 4,237 MiB at the end |

- The times are for the model call alone, with the image already on the card. Reading and
  decoding the 12 files took 1.7 s on the CPU.
- Other programs use this card too (40% load shortly before the run), so the times are from a
  shared card and the last row is only a cross-check. That row rose by less than PyTorch's own
  1,256 MiB, so other programs freed memory during the run.
- "Largest memory PyTorch held" is what PyTorch reserved. The driver's own share for the
  process comes on top and was not measured.
- **Very large images are untested territory.** The model shrinks each person to 384 x 384
  with `antialias_factor=1`. On the 4480 x 6720 photo, where the person is about 6,700 pixels
  tall, one pass and five passes differed most (a joint by 40 mm, and by 87 mm in the mirror
  image; 11 to 39 mm in the other photos). An adapter may have to shrink large images first or
  raise `antialias_factor`; neither was tried.

**Which output to use.** The 19 `coco_19` joints, straight from `estimate_poses_batched`. They
hold all 17 joints of the shared format, so all ten body parts are compared. A photo and its
mirror image got facing angles that add up to between 0.1° and 2.7°. The body-model fit has no
face joints (nine body parts), is about twice as slow, and its photo and mirror angles add up
to between 3.3° and 7.0°. One pass or five is not decided: five moved a joint by up to 87 mm
and put each photo's own mirror image first, as one pass did.

**Its own detector against given boxes.** It found the main person in all 12 images (score
0.87 to 0.96, overlap with RTMW3D-x's box 0.74 to 0.99). The pose from its own box differed
from the pose from the given box by up to 121 mm in one joint, and the facing angle by up to
2.6°.

### The adapter (2026-12-06) **[measured]**

`posematch/engine/nlf.py`, with the card helper `posematch/gpu.py`. Engine names in the
registry: `nlf-l` (one pass) and `nlf-l-aug5` (five averaged passes). `engine_id` is
`nlf-l-2f9e3778[-aug5]/builtin-detector/map-<8 hex>`; the last part changes with every constant
that changes the joints (today `map-44d11d3f`).

**Device.** `load(device)` takes a card name, a unique part of one ("RTX 4060 Ti") or a
`GPU-...` UUID as `nvidia-smi` prints it. `cpu` is an error. In the harness each engine can
have its own device: `--engine-device nlf-l="RTX 4060 Ti"`; engines without one get `--device`.

**How the card is chosen and proven** (`posematch.gpu.use_only`). The model's detector is
fixed to `cuda:0`, so the process must see exactly one card.

- The CUDA driver reads `CUDA_VISIBLE_DEVICES` once per process, the first time anything
  initialises it. Setting the variable after `import torch` still works as long as nothing has
  initialised CUDA: the driver then listed exactly the wanted card, torch's real device count
  was 1 and `torch.cuda.is_initialized()` stayed false.
- Once the driver has listed the cards, a later change of the variable is ignored by the
  driver and by torch alike: listed first with the variable unset, both kept seeing 2 cards.
  So the driver's list and torch's list are one process-wide state.
- `use_only(card)`: if the variable is set and is not the card's UUID, it raises before any
  CUDA call. If it is unset, it sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` and the variable to the
  UUID. Then the driver's own list must be exactly that UUID; if not, it puts the variables
  back and raises. It never creates a CUDA context: the first one is created by
  `torch.jit.load(..., map_location="cuda:0")` on the proven card.
- The driver's list comes from `nvcuda.dll` through `ctypes` (`cuInit`, `cuDeviceGetCount`,
  `cuDeviceGet`, `cuDeviceGetUuid_v2`), which creates no context and allocates nothing. With
  the variable at `-1`, `cuInit` returns 100 (no device), read as zero cards.
- Do not use `torch.cuda.device_count()` for this check. Before CUDA is initialised it answers
  from NVML and the variable's text, so it cannot tell that the variable was set too late.
- One process is tied to one card. Asking for another card later in the same process is an
  error; it needs a new process.

**Loading.** Order: unload what was loaded; file exists; size; card lookup; at least
3,072 MiB free on the card; SHA-256; `use_only`; `torch.jit.load`; the model's `coco_19` joint
names must be the expected 19; weights; the unused parts of the model are freed; two warm-up calls with one box on a 480 x 640 noise
image. After any failed load the engine is unloaded. Measured: 23.2 s and 26.0 s for the whole
`load()`, and 42.9 s in a third run. The cause of the longer load was not looked into; other
programs were at work on both cards at the time.

**Unused parts.** 164 of the model's 523 MiB are read only by the parametric and SMPL calls, or to make
the weights of the points asked for: the body models, their fitters, the `parametric_*` tensors and
`crop_model.heatmap_head.weight_field`. `_free_unused` empties them once our weights are made, so
those calls no longer work on the loaded model (the adapter makes none). Checked on the real file on
a CPU in float32 (which needs a stand-in for `batch_norm_elemt`, and leaves out the detector, which
only runs on CUDA): poses and uncertainties are bit-identical, for one and three passes.
`test_freeing_the_unused_parts_saves_memory_and_changes_no_number` in `tests/test_nlf_gpu.py` checks it
on a card, the detector included.

**Memory given back.** After the warm-up and after each image the adapter calls
`torch.cuda.empty_cache()`: PyTorch otherwise keeps what the largest image needed for as long as the
model is loaded.

Measured on an RTX 5060 Ti (torch 2.9.1, CUDA 12.8), with one small photo of three people and noise
pictures of 12 and 30 MP; all results byte-identical with and without the two changes. The memory
figures above are from before them.

| MiB on the card, as PyTorch counts it | Before | Unused parts freed | Memory given back too |
| --- | --- | --- | --- |
| Model loaded, in use | 537 | 373 | 373 |
| Most in use | 1,012 | 848 | 848 |
| Most reserved | 1,104 | 970 to 1,114 | 928 |
| Kept between images | 1,104 | 970 to 1,114 | 446 |

Giving it back costs 1 to 4 ms per image (27 to 28 ms became 30 to 31 ms at 12 MP, with the picture
already in memory).

**Call times with the adapter.** One box, warm: 0.07 to 0.17 s. The first call of the own
detector: 4.6 s. In the harness, with every box of the image in one call (1 to 6 people):
median 0.138 s per image, but five of the 18 calls took 1.3 to 6.5 s. Each was the first or
second call with a new number of boxes (2, 3 and 6). That fits a re-optimisation per batch
size, which the one-box warm-up would not cover; the cause was not tested. Another program
loaded about 5 GB onto the same card during that run, so these are times from a busy card.
A later harness run over 21 images of 10 to 24 megapixels, with one or two boxes each: median
0.122 s per image. Its two slow calls, 1.98 and 3.51 s, were the first two images with two
boxes.

**Confidence.** NLF has none. Per rule 3 of `docs/joint-format.md` the adapter sets 1.0 for a
joint whose values are finite and whose 2D position is inside the image, else 0.0, and
declares `has_joint_conf = False`. Two consequences until the uncertainty is calibrated: a
hidden limb is compared as if it were seen, and the front/back sanity check cannot be used. A
body facing away always has a "high-confidence" nose and eyes, so the check marked every back
view as "facing uncertain". Since 2026-12-06 the scorer does not run the check when it is told
`has_joint_conf=False` (`docs/scoring.md`, section 8), and the harness passes each engine's
own value, so NLF results never carry the mark. The raw
uncertainty of the 17 joints of each returned person is kept in `engine.last_uncertainties`
after every `analyse` call; the harness does not save it yet.

**What the uncertainty looked like on real photos.** **[measured]** Recorded on 2026-12-06 by a
wrapper outside the repo, for the main person of 21 images (the second public group and its
mirror images). Which joints are hidden was noted by eye before the run. The wrapper and the
values are kept on this PC in the git-ignored folder `_local/nlf-gpu/`
(`scripts/run_bakeoff_recording.py`, `group2-uncertainties.jsonl`).

- All 357 values lie between 0.03 and 0.15.
- 114 joints noted as hidden: median 0.05, highest 0.15. 243 joints noted as seen: median
  0.05, highest 0.08.
- The 12 values above 0.10 are all far-side wrists or elbows of three people in side view.
- Hands hidden behind the back of a person facing the camera: 0.07 and 0.08. The visible
  ankles of the same person: 0.07.
- So one limit on this value does not separate hidden joints from seen ones. The by-eye list
  includes joints that are covered but whose place is obvious, such as the face seen from
  behind.
- The one back view of the set got the "facing uncertain" mark in all three of its images.
  Its facing was right (+172.2°). That was before the check was switched off for engines
  without confidence (see "Confidence" above). Ranked again afterwards from the saved joints,
  no NLF result carries the mark (50 of 338 result lines before, 0 after), and no score, rank
  or pass-bar result changed.
- In depth, hidden hands came out on the correct side of the body: behind the back 0.30 and
  0.31 torso lengths farther from the camera than the hips, in front of the body in the back
  view 0.19 and 0.23 farther, the far wrist of three upright side views 0.45 to 0.50 farther.

**Other behaviour.**

- Given boxes: one call for all boxes of the image, one person per box in the same order,
  `bbox` is the given box, `det_score` 1.0. A box that is not four finite numbers with
  `x1 > x0` and `y1 > y0` raises `ValueError`.
- Own detector: `detector_threshold=0.3`; boxes are clipped to the image and a person whose
  clipped box is under 2 pixels wide or tall is dropped. No detections gives an empty list.
- A person whose pelvis is not finite or not in front of the camera raises `ValueError`, which
  the harness counts as an engine error for that image.
- The engine has no `bone_table`, so the harness's table of bone lengths against normal
  lengths is left out for NLF. The left/right ratio check still runs.
- Photos are passed to the model at full size. The 4480 x 6720 photo worked, and so did the
  seven photos of the second public group (up to 4000 x 6000). PyTorch's peak on those seven
  and their mirror images: 917 MiB allocated, 1,114 MiB reserved.

**Tests.** The CPU tests use a stand-in model and replay the saved output of the first GPU
run (`_local/nlf-gpu/run1.json`, skipped when absent). `tests/conftest.py` hides all GPUs in
every test run and blocks the helper's calls that reach `nvidia-smi` or the CUDA driver.
The nine tests in `tests/test_nlf_gpu.py` need a card and run only when switched on. The first
seven passed in 37.1 s from start to end, before the review fixes to `posematch/gpu.py` and
`load()`, and were not run again after them; the harness run that followed loaded and used
the model through the fixed code:

```
POSEMATCH_GPU_TESTS=1 POSEMATCH_GPU_DEVICE="RTX 4060 Ti" python -m pytest tests/test_nlf_gpu.py -q -s
```

They load a model onto a GPU, so they need the owner's yes each time.

### Earlier facts

- **It loads** on the CPU in PyTorch 2.9.1 in about 2 seconds. Its weights are 207,914,286
  float16 values and 33,011,369 float32 values. **[measured]**
- **It cannot run on a CPU.** **[measured]**
  - `detect_smpl_batched` fails inside the built-in person detector with "No CUDA GPUs are
    available".
  - `estimate_smpl_batched`, which takes person boxes and skips the detector, fails in the pose
    network's own batch-norm layer (`nlfx/exact_bn.py`): "Could not run
    'aten::batch_norm_elemt' with arguments from the 'CPU' backend". That operation exists only
    for CUDA.
  - Converting the weights to float32 does not help: the model casts its input to float16
    itself ("expected scalar type Half but found Float").
- **Calls it offers** (26 in all). **[measured]** The ones an adapter would use:
  - `detect_smpl_batched(images, ..., detector_threshold=0.3, num_aug=1, model_name="smpl")`:
    finds the people itself.
  - `estimate_smpl_batched(images, boxes, ..., num_aug=1, model_name="smpl")`: `boxes` is a list
    with one tensor per image.
  - `estimate_poses_batched(images, boxes, weights, ..., num_aug=5)` and
    `detect_poses_batched(images, weights, ...)`: need a `weights` dictionary from
    `get_weights_for_canonical_points(canonical_points)`.
  - All of them take optional camera values and `default_fov_degrees=55`.
  - The box format and how to build `weights` are under "GPU run" above.
- **Joint sets it knows by name** (`per_skeleton_joint_names`, 23 sets). **[measured]**
  `coco_19` is neck, nose, pelvis, both shoulders, elbows, wrists, hips, knees, ankles, eyes and
  ears, so it holds all 17 joints of the shared format. `smpl_24` has no nose, eyes or ears.
  `smpl+head_30` is the SMPL joints plus nose, eyes, ears and head top.

- **License.** The code is MIT. **[source]** The README's only sentence on the models is: "Models
  for PyTorch and TensorFlow are available for noncommercial research use under Releases".
  **[source]** In issue 51 (2026-09-27) a user asked about using NLF for hobby 3D animation, and
  the author answered that what matters is the noncommercial part, meaning not a sold product
  or service, and that "research" is meant broadly. **[source]** The owner decided on 2026-12-06
  to test NLF under these terms. Look at this again before the app is given to anyone else.
- **Files.** Release `v0.3.2` holds five versions of the multi-person model, each one
  self-contained TorchScript file. **[source]**

  | File | Bytes | Uploaded |
  | --- | --- | --- |
  | `nlf_l_multi_0.3.2.torchscript` | 493,117,974 | 2025-05-22 |
  | `nlf_l_multi_0.3.2.patch1.torchscript` | 493,135,316 | 2026-09-04 |
  | `nlf_l_multi_0.3.2.patch4.torchscript` | 546,935,788 | 2026-09-04 |
  | `nlf_l_multi_0.3.2.patch5.torchscript` | 546,876,126 | 2026-10-16 |
  | `nlf_l_multi_0.3.2.patch6.torchscript` | 549,527,206 | 2026-10-21 |

  What each patch changes is not written in the release notes or the issues. **[source]** Codex
  reported a fix for a wrong translation offset in `detect_smpl_batched`; where that is stated
  was not found. **[Codex]** The plan is to use `patch6`, the newest. GitHub gives its SHA-256 as
  `2f9e377817acdd47e35224aeb70299b3f53ab574e0829372a094920515352a65`. **[source]**
- **The pose-only model** `nlf_l_crop_0.3.2.patch4.pt` (496,279,052 bytes) is in the same
  release. It is not self-contained: building a usable model from it needs the project's Python
  code and data files (`nlf_data_files.zip`, 939,515,409 bytes, in release `v0.2.0`).
  **[source]** Not the first choice.
- **Runtime.** PyTorch, with `import torchvision` before `torch.jit.load`, or the file does not
  load. **[source]** The first 0.3.2 file was exported with PyTorch 2.6.0 and did not load in an
  older PyTorch (issue 33). **[source]** Which PyTorch the patch files were exported with is not
  stated. This PC has torch 2.9.1+cu130 and torchvision 0.24.1+cu130. **[measured]** No ONNX
  export found. **[Codex]**
- **Device.** The person detector inside the file (Ultralytics YOLOv8) is fixed to `cuda:0` and
  cannot be moved. The author's advice is to choose the card with `CUDA_VISIBLE_DEVICES`
  (issue 19). **[source]** Three open reports say the file does not run on a CPU, with the error
  "Expected all tensors to be on the same device ... cuda:0 and cpu"; the author has not
  answered them (issues 43, 44, 45). **[source]** Confirmed on this PC, also for the calls that
  take boxes and skip the detector: see "Earlier facts" above.
- **Input.** A uint8 image tensor, channels first. Versions 0.2.2 and 0.3.2 return nothing for
  a float32 image (issue 37). **[source]**
- **Output.** `detect_smpl_batched(frame_batch)` returns `pose`, `betas`, `trans`, `joints3d`,
  `vertices3d`, `joints2d`, `vertices2d`, the same four with `_nonparam`, `joint_uncertainties`
  and `vertex_uncertainties`. **[source]** The joint set, axis directions and units are under
  "GPU run" above. **[measured]** There is no recommended way to turn an uncertainty into a
  confidence: the question is open and unanswered in issue 38. **[source]**
- **VRAM.** The author used a 24 GB RTX 3090 and says a smaller card is enough, depending on
  batch size (issue 13). **[source]** One image at a time on this PC: PyTorch held 1,256 MiB at
  most. **[measured]** The driver's own share for the process comes on top and was not
  measured.
- **Speed.** The paper reports 41 images per second unbatched for the large model on an RTX 3090.
  **[Codex]** The author says that figure is for the core model on ready-made crops, not for the
  whole file with detection (issue 22). **[source]** On the RTX 4060 Ti with given boxes: 66 ms
  per person, about 15 per second. **[measured]**

## For every adapter

- Accept `boxes` and use them: one person per box, in the same order, with `bbox` set to the
  given box. `None` means "use your own detector"; an empty list means "no people". The harness
  passes the first engine's boxes to the others, so the bake-off compares pose engines on the
  same people.
- `engine_id` must be readable before `load()` (a resumed run never loads), and it must change
  whenever anything that changes the joints changes: the model file, the decoding, a scale
  table, the confidence mapping, the detector threshold.
- A missing model file is an error. An adapter never downloads.
- Call `validate_person` and `check_handedness` on the output.
- Prove the adapter on CPU first where the engine allows it. A GPU run is needed only for timing
  and VRAM, and needs the user's yes.
