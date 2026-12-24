# RulZ Pose and Body Match: build plan

Status: historical build plan, written 2026-12-06. Phases 1 to 4 were built and the app has been
released since 0.1.0; the bake-off on your own test set is still open. The current behaviour is in
[README.md](README.md) and `docs/`.

Earlier status, from the start of phase 2: phase 1 in progress. The scoring rules and the
bake-off harness are built. The first
real engine, RTMW3D-x, is installed and has run on this PC's CPU on fifteen public photos: it
places the joints well, but its depth, and so the body facing, is unreliable when the body is
turned. The second engine, NLF, has run on the RTX 4060 Ti on thirteen of those photos and
their mirror images: it gives real depth and consistent facing, at 66 ms per person, with
PyTorch holding 1,256 MiB on the card at most. It has an adapter and has gone through the
bake-off harness on those thirteen photos, which include one back view, side views, sitting
poses and hidden hands. On them it meets all three parts of the pass bar and both RTMW3D-x
variants fail two, mainly because RTMW3D-x reads bodies turned to the side as facing the
camera. That result is weaker than it sounds: the bar is set on your own test set, the picks
part means little on these photos, and the front-against-back part rests on one back view and
a margin of under 2 points. The only GPU use so far is NLF on the RTX 4060 Ti: four short
runs, 243.4 seconds together. No photo of yours has been analysed, and SAM 3D Body is not
installed.
Phase 2 has started on the parts that do not depend on which engine wins: a library of
reference folders, saved results, a ranking command (`python -m posematch`), a batch scorer,
and the background engine worker (task 2.1), which `index` and `rank` now use.
See "Phase 1 progress" and "Phase 2 progress" in section 9. Plan written 2026-12-06.

## 1. What the app is

A standalone Windows desktop app that takes one input image and a set of reference images, finds
the person in each, and ranks the reference images by how closely the person's body pose and the
direction their body faces line up with the person in the input image. Each reference gets a score
from 0 to 100 and the list is shown best match first.

The main use is picking a pose reference for image generation: you have an image with the pose
you want, and you need the reference image that fits it best to feed into ComfyUI.

### Goals

1. A ranking you agree with: the references you would have picked by eye are at the top.
2. Front, three-quarter, profile and back views are told apart reliably. A person facing away
   never ranks high for an input facing the camera.
3. A mirrored (left-right flipped) pose counts as a match, is marked as mirrored, and can be
   exported already flipped.
4. Fast repeat searches: a reference library is analysed once and remembered, so a new search
   against it takes a few seconds.
5. The top pick gets into ComfyUI with one action (drag, copy or save to a folder).
6. Reference files are only ever read. The app never changes, moves or deletes them.

### Out of scope (version 1)

- Head direction as its own score part, hands and fingers, framing and crop, and body build
  (shape and proportions). You chose to leave these out. The word "body" in the app name means
  the direction the body faces.
- Video files, animals, drawings of non-human figures.
- Matching groups of people. One person per image is compared.
- A CPU-only mode, other PCs, an installer, Mac or Linux builds.
- Queueing ComfyUI workflows or talking to the ComfyUI server. The app only hands over files.
- Editing images, apart from saving a flipped copy of a match.
- Accounts, cloud services, uploads. Nothing leaves the PC.

## 2. Decisions you have made

| Question | Your answer | What it means for the plan |
| --- | --- | --- |
| What the matches are for | Pose reference for generation | The results screen is built around getting the top pick into ComfyUI quickly |
| What counts toward the score | Body pose and body facing direction, plus mirrored poses count as a match | Two score parts with one slider each, and a mirrored check on every reference |
| Reference library size | Hundreds to a few thousand images | Analyse once, save the results, re-use them; show progress and allow stop and resume |
| Where it runs | This PC only, GPU required | The most accurate pose models are allowed; no CPU fallback is built |

## 3. Key facts that shape the design

- **Facing direction needs 3D.** The usual pose models (the DWPose and OpenPose skeletons used
  in ComfyUI) give flat 2D points. From flat points, a person seen from the front and from the
  back can look almost the same. The app therefore uses a model that returns joint positions in
  3D, so the turn of the shoulders and hips relative to the camera can be measured directly.
- **Match quality is the whole product, and it depends on the pose model.** No model is picked
  from reputation. The first build step is a bake-off: two or three models run on your own
  images, and the one whose ranking you agree with wins. No screen is built before that.
- **Comparing is cheap, analysing is not.** Finding the 3D joints of one image takes from a few
  hundredths of a second to a few seconds on a GPU, depending on the model. Comparing two sets
  of joints is plain arithmetic, so ranking a few thousand saved references takes well under a
  second. This is why the library is analysed once and saved.
- **This PC has two 16 GB cards and both are often busy.** The RTX 5060 Ti runs your live
  ComfyUI server. The RTX 4060 Ti often holds your local LLM tools. The app must let you pick the
  card, use little VRAM (target 4 GB or less), and release it when idle.
- **Your other desktop apps set the pattern.** Person Sorter and the RulZ ComfyUI Launcher are
  Python apps with PySide6 windows, shipped as a portable folder built with PyInstaller. This app
  uses the same setup, so the build, tests and release work the same way.

## 4. How matching works

For every image the app does the following.

1. **Find the people.** If there are several, it uses the most prominent one (largest and
   closest to the centre). You can click another person to use them instead.
2. **Get the 3D joints** of that person: shoulders, elbows, wrists, hips, knees, ankles, neck
   and head, each with a confidence value that says how sure the model is.
3. **Work out the body's facing direction.** The shoulder line and hip line together define
   which way the chest points relative to the camera: toward it, away from it, to either side,
   and any lean or tilt.
4. **Work out the pose separately from the facing.** The direction of each limb (upper arms,
   forearms, thighs, shins, the neck and head line, and the twist between hips and shoulders)
   is measured relative to the person's own torso, not relative to the camera.

Step 4 is what keeps the two score parts independent. If limb directions were measured relative
to the camera, turning the whole body would change every limb reading, and the pose score would
quietly include the facing direction. Measured relative to the torso, the same pose scores the
same from any angle, and the facing score alone tells you how far the body is turned.

### The score

- **Pose score (0 to 100):** how closely the limb directions agree, limb by limb. Limbs the
  model is unsure about count less.
- **Facing score (0 to 100):** how small the angle is between the two bodies' facing directions.
- **Total score (0 to 100):** the two combined. Two sliders, Pose and Facing, set how much each
  counts. The starting balance is set during the bake-off.

### Mirrored poses

Every reference is also compared as if it were flipped left to right. This is done on the saved
numbers, so it costs no extra analysis time. The better of the two results is used, and a
mirrored match carries a "Mirrored" mark. A switch turns mirrored matching off.

### Head, hands and feet

- The line from the neck to the head counts lightly as part of the pose (a head leaning to one
  side). Which way the face is turned does not count, because you left head direction out.
- Arms are compared down to the wrist and legs down to the ankle. Fingers and foot direction do
  not count.

### Cropped and hidden body parts

- Only limbs that are visible in both images are compared. The result shows the coverage, for
  example "8 of 10 limbs compared".
- A reference where too little is visible to compare (for example a face close-up against a
  full-body input) goes into a "Not enough body visible" group instead of getting a misleading
  score.
- A reference where no person is found goes into a "No person found" group. It is not given a
  score of 0.
- Framing itself is not scored: a waist-up reference is not marked down for being waist-up.

## 5. The pose engine: shortlist and bake-off

"Engine" here means the pose model plus the code that runs it. The app keeps the engine behind
one narrow interface (image in, people with 3D joints out), so the choice can change later
without touching the scoring or the screens.

### Shortlist

Facts marked "to verify" come from a web search on 2026-12-06 and are checked against the
original license texts and on this PC before anything is decided.

| Engine | What it gives | Why it is on the list | To verify |
| --- | --- | --- | --- |
| **RTMW3D-x** (through rtmlib) | 133 body, hand and face points in 3D | Light and fast. Runs through ONNX Runtime with only numpy and OpenCV beside it, so it packs into the portable folder easily | License (expected Apache 2.0), how reliable its depth is on back views, speed on both cards |
| **SAM 3D Body** (Meta) | A full 3D body with joint rotations and the body's orientation to the camera | Reported as the most accurate current model for single images | SAM License terms for local use; weights are gated on Hugging Face, so you would accept the license yourself; about 2.1 GB model file plus about 0.7 GB body model; several seconds per image as released, with faster variants reported (about 45 to 145 ms); needs PyTorch unless a working ONNX or TensorRT build is found |
| **NLF** (Neural Localizer Fields) | 3D joints, robust on hard poses | Strong published accuracy on in-the-wild photos | License (released for research). Settled on this PC on 2026-12-06: the model file loads and runs on Windows, on an NVIDIA card only |
| **Flat 2D baseline** | The same engine's joints with the depth thrown away | Not a candidate to ship. It shows how much the 3D depth adds. It replaces the separate DWPose download first planned here, so no extra model is needed | Nothing; it is a yardstick |

Reserve, looked at only if all three fail: PEAR (January 2026) and MediaPipe Pose.

### What task 1.2 found (2026-12-06)

Codex read the projects' own pages. The orchestrator then had these fetched and read them
itself: the rtmlib code for depth, confidence, the empty-box case and its install requirements,
the SAM License, the SAM 3D Body keypoint list and its hard-coded GPU requirement, and the
sentence in NLF's README about its models. The rest rests on Codex's report alone and is not
re-checked: the model file sizes (except the YOLOX detector), rtmlib's own license, the Embedl
figures, NLF's code license and NLF's speed. [docs/engine-notes.md](docs/engine-notes.md) lists
every fact with how it was established, for whoever writes the adapters. These replace the
"to verify" notes above where they differ.

**RTMW3D-x**
- rtmlib's code is Apache 2.0. The ONNX model file is 369 MB, a conversion published by a third
  party on Hugging Face and labelled Apache 2.0, with no login needed. rtmlib also downloads a
  person detector (YOLOX-m), a 94,223,081-byte file (about 94 MB); the terms of that file are
  not confirmed.
- It needs ONNX Runtime, numpy, OpenCV and tqdm, which are all on this PC already. No PyTorch.
  rtmlib's install list also names `opencv-contrib-python` and the CPU-only `onnxruntime`; the
  plan is to install rtmlib without them (open item 7). Whether rtmlib uses anything that only
  the contrib build of OpenCV has is not checked; if it does, that is one more install to ask
  for.
- **Its depth is on a different scale from its width and height.** x and y come out in pixels of
  the cropped person, z as a separate value scaled by a fixed constant. The adapter has to put
  the three on one scale, estimated from normal body proportions. This is the main accuracy risk
  for this engine, and the bone-length check in the report is there to catch it.
- Its confidence value is based on x and y only, and when its detector finds nobody it analyses
  the whole image as if it were one person. The adapter has to handle both.
- No published speed or VRAM figures with named hardware were found.

**SAM 3D Body**
- The SAM License does not limit use to research or non-commercial purposes. Its conditions are
  about obeying the law, export controls and not reverse engineering.
- The weights are gated on Hugging Face: you request access and accept the terms under your own
  account. Two versions: 2.11 GB or 1.69 GB, each plus a 696 MB body model file.
- The official setup is Python 3.11 with PyTorch and Detectron2, and the code requires an NVIDIA
  GPU. It would run from its own Python environment, separate from the app.
- It returns 70 keypoints that include every joint the app needs, plus the camera position. It
  gives no per-joint confidence, so "is this joint in the picture" is all the app would know.
- A third party (Embedl) publishes an ONNX and TensorRT version and reports 43.4 ms per image and
  1,718 MiB of GPU memory on an NVIDIA L4 card. Whether it works on Windows is not confirmed.

**NLF**
- The code is MIT, but the author releases the model files "for noncommercial research use".
  You decided on 2026-12-06 to test it under those terms (item 6 in section 11).
- Model file 549,527,206 bytes (the newest version), needs PyTorch and torchvision and an
  NVIDIA GPU: it does not run on a CPU (tried on this PC). The paper reports 41 images per
  second on an RTX 3090 for the large model. Measured on this PC's RTX 4060 Ti: 66 ms per
  person with given boxes, with PyTorch holding 1,256 MiB on the card at most (section 9,
  third run).

**ONNX Runtime on this PC.** Version 1.31.1 is installed and lists the CUDA and TensorRT
providers. Whether that build runs on the RTX 5060 Ti could not be confirmed from documentation.
It has to be tried, which needs your yes for a GPU run.

No separate "body orientation" model is planned. The search found none newer or better than
MEBOW from 2020, and the 3D torso gives the facing direction directly.

### What every engine must pass before the bake-off

- Its license allows running it in this app on this PC, and its notice goes into a
  `THIRD_PARTY_NOTICES.md`, as in Person Sorter.
- It runs on Windows on at least the RTX 4060 Ti, and ideally on both cards. Older ONNX Runtime
  GPU builds were reported to fail on RTX 50-series cards such as the 5060 Ti, so this is tested,
  not assumed.
- It uses 4 GB of VRAM or less, or the reason it needs more is worth it.

### The test set (yours)

About 10 input images and 100 to 200 reference images of the kind you really use. It must
include the cases that decide the result:

- back views and profiles, not only front views;
- pairs that are mirror images of each other;
- sitting, standing, crouching and lying poses;
- cropped images (waist-up, close-up);
- a few images with more than one person.

Before seeing any engine's output, you mark your own best 5 references for each input. That is
the yardstick, so it must not be swayed by what the engines say.

### The pass bar (set now, before any results)

An engine passes when, on your test set:

1. for each input, at least 4 of your 5 picks are in its top 10;
2. no input facing the camera has a back-view reference in its top 10, and the other way round;
3. every mirrored pair is found and marked as mirrored.

Speed is not a pass or fail item. You chose "GPU required" so that the heaviest models stay
allowed, and a library is analysed only once. The report gives each engine's time per image and
what that means for a first analysis of 2,000 images, and you weigh it against accuracy.

If more than one engine passes, the lighter and faster one wins unless you prefer the other's
ranking. If none passes, the reserve engines are tried and the scoring is re-examined before any
screen is built.

### What you get from the bake-off

A report page on this PC that shows, for each input, each engine's top 10 side by side with
scores, the time each engine took and how much VRAM it used. You decide the engine from that
page.

## 6. The app: screens and behaviour

### Main window

- **Input panel (left).** Drop an image, browse for one, or paste one from the clipboard. The
  detected person is outlined and the skeleton is drawn over them. With several people in the
  image, click the one to match.
- **Library panel.** A library is a named set of reference folders and single files, with a
  switch for including subfolders. Libraries are saved, so you pick one from a list next time.
  A progress bar shows analysis, with Stop and Resume.
- **Controls.** Pose slider, Facing slider, a "Match mirrored poses" switch, a minimum-score
  filter and a "show top N" setting. Moving a slider re-sorts at once, because it only re-does
  the arithmetic.
- **Results grid (main area).** Thumbnails sorted best first, each with its total score, a
  "Mirrored" mark where it applies and the coverage. Separate groups at the end for "Not enough
  body visible", "No person found" and "Could not read file".

### Compare view

Click a result to see the input and the reference side by side, each with its skeleton drawn
on. It shows the pose score, the facing score, a per-limb breakdown (which limbs agree and which
do not) and each body's facing direction in words and degrees, for example "three-quarter left,
40°". A mirrored match can be shown flipped. If the wrong person was used in the reference,
click the right one and the score updates.

### Getting the pick into ComfyUI

- Drag a result out of the app and drop it on ComfyUI in the browser.
- Copy the image, or copy its file path.
- Open the folder that contains it.
- "Save copy to folder" with a remembered destination, for example ComfyUI's input folder.
- For a mirrored match, each of these can hand over a flipped copy instead of the original.

The app does not contact the ComfyUI server, and the original reference files are never altered.

### File types

JPG, PNG, WebP, BMP and HEIC. Other files are skipped.

## 7. Speed, GPU and storage

- **Targets, to confirm in the bake-off:** a new search against an analysed library in 3 seconds
  or less with the model already loaded (almost all of it is analysing the input image);
  re-sorting after a slider move with no visible delay. After an idle unload, the first search
  also waits for the model to load again; that time is measured in the bake-off.
- **First analysis of a library** has no fixed target. It ranges from a few minutes to more than
  an hour for 2,000 images depending on the engine, runs once, and can be stopped and resumed.
- **Saved results.** For each reference the app saves the 3D joints of every person found, plus
  a thumbnail. A file is analysed again only when its size or modified time changes. Saved
  results are tied to the engine and its version, so changing the engine re-analyses the
  library instead of mixing old and new numbers.
- **Where it is saved.** In the app's own data folder under your Windows user profile, not in
  your reference folders. Nothing is written next to your images.
- **GPU choice.** A setting lists the cards by name. The default is the RTX 4060 Ti, because
  the RTX 5060 Ti runs your ComfyUI server. Cards are chosen by name because different tools
  number the two cards in opposite order.
- **VRAM manners.** The model is loaded when needed and released after 5 minutes idle (the time
  is a setting), with an "Unload now" button. If the chosen card has too little free VRAM, the
  app says so clearly and offers the other card. It does not crash or fall back silently.

## 8. Privacy and safety rules

- Everything runs on this PC. The only network use is downloading the pose model once during
  setup.
- Your photos stay out of the GitHub repo and out of any brief sent to Codex, Antigravity or
  Grok. The bake-off scripts run locally and produce numbers and a local report page.
- Claude sessions do not open your test images either, unless you say they may (open item 5 in
  section 11). A Claude session that opens an image sends it to Anthropic as part of the
  conversation. Without your yes, the build works from file counts, the numbers the scripts
  print and what you report from the local report page.
- Automated tests and all screenshots use a small set of openly licensed, non-personal images,
  with their source and license recorded beside them.
- During the build, each of these is asked for separately: any GPU run (which card, what runs,
  roughly how long), any model download (name, source, size), and accepting a model's license
  terms, which only you can do.
- The saved joint data describes real people's poses in your images. It stays in the app's data
  folder and can be cleared from the settings.

## 9. Build plan

### Team level

Level 2 (complex): several modules, non-obvious scoring logic and a real design choice (the
engine). Sonnet builds, each on its own files; Codex reviews each phase's diff; the orchestrator
plans, checks every result and makes every commit. Two principal-engineer questions go to the
advisor: the shared joint format and engine interface before any phase 1 building starts (task
1.0), and the engine choice if the bake-off results conflict. The scoring module moves up to
level 3 (Opus builds, two reviewers from two providers) if a left/right or sign mistake survives
one fix attempt.

### Phase 0: setup

| Task | Owner | Done when | Check |
| --- | --- | --- | --- |
| Private GitHub repo with this plan, a short README and a `.gitignore` | Orchestrator | Repo exists and the plan is merged into `main` | `gh repo view`, `git log` |

### Phase 1: engine bake-off (no screens)

| Task | Owner | Done when | Check |
| --- | --- | --- | --- |
| 1.0 Shared joint format and engine interface | Orchestrator, with a principal-engineer question to the advisor | The format in section 14 is fixed in writing: joint names, coordinate directions, units, confidence range, what a missing joint looks like | Advisor's answer checked against the shortlisted engines' real outputs |
| 1.1 Test set and your best-5 picks | You | A folder outside the repo holds the inputs, the references and a list of your picks | Orchestrator counts the files; you confirm the hard cases are present (or the orchestrator looks, if you allow it) |
| 1.2 Engine facts | Codex (read-only web reading); Sonnet if Codex cannot reach the pages | For each shortlisted engine: license text quoted, model files and sizes, how it runs on Windows, known problems on RTX 50-series cards | Orchestrator reads the license files and download pages itself |
| 1.3 Scoring module | Sonnet | Torso frame, pose score, facing score, mirrored compare, coverage rule; unit tests on hand-made skeletons pass | Orchestrator runs the tests |
| 1.4 Bake-off harness | Sonnet | One command runs each engine over a folder, saves the joints and timings, and writes the report page | Dry run on the non-personal test images |
| 1.5 Review | Codex | Findings reported on the diff of 1.3 and 1.4 | Orchestrator verifies each finding and assigns fixes |
| 1.6 Run on your test set | Orchestrator, after your yes for the GPU and the downloads | Report page exists; pass bar evaluated for each engine | You read the report and name the engine |
| 1.7 Tune and record | Orchestrator | Slider defaults and score curves tuned on about 6 of your inputs; the engine decision and its reasons written into this plan | Pass bar met on the other inputs, which were not used for tuning |

Task 1.0 comes first, and its result goes word for word into the briefs for 1.3 and 1.4, so
both are built against the same format. Tasks 1.2, 1.3 and 1.4 touch different files and then
run in parallel. Task 1.1 can happen at any time before 1.6.

#### Phase 1 progress (2026-12-06)

| Task | State |
| --- | --- |
| 1.0 Joint format | Done. `posematch/contract.py`, `docs/joint-format.md`, 12 tests. The advisor's changes were adopted: one unit on all three axes, confidence defined as "visible", a fixture that pins left/right and front/back, fallbacks chosen for the pair |
| 1.1 Your test set | Waiting for you |
| 1.2 Engine facts | Done by Codex. The orchestrator re-read part of it; the rest rests on Codex alone. Results in section 5, and fact by fact in `docs/engine-notes.md` |
| 1.3 Scoring module | Done by Sonnet. `posematch/scoring/`, rules in `docs/scoring.md` |
| 1.4 Bake-off harness | Done by Sonnet, with a fake engine only. `tools/bakeoff/`, run with `python -m tools.bakeoff` |
| 1.5 Review | Done by Codex. Seven findings, all confirmed and fixed; none was in the scoring maths. The advisor then found one more: a model that fails to load was recorded as five failed images before the run stopped. Fixed: the run now stops at once with the real error. 209 tests pass |
| 1.5b Engine adapters | RTMW3D-x: built by Sonnet and run on CPU (`posematch/engine/rtmw3d.py`, engine names `rtmw3d-x` and `rtmw3d-x-flip`). NLF: built by Sonnet and run on the RTX 4060 Ti (`posematch/engine/nlf.py`, engine names `nlf-l` and `nlf-l-aug5`; fourth run below), together with a card helper (`posematch/gpu.py`) that makes the chosen card the only one the process can see, and a device per engine in the harness (`--engine-device`). SAM 3D Body: not started. Each needs its own approvals (section 11). The harness now passes the first engine's person boxes to the other engines, so all engines are compared on the same people. Facts for the adapters are in `docs/engine-notes.md`. Codex reviewed the adapter and the harness change: five findings, four confirmed and fixed (a saved result could be reused after the box source changed its answer for that image; a model file swapped for another of the same size was not noticed; an unreadable image was read again on every resume; the mirror test checked nothing about depth). One was turned down: a failed pose call is counted as an engine error and left out of the timing, the same as when an engine finds the people itself. Codex also reviewed the NLF adapter and the card helper: seven findings, six confirmed and fixed (the card check could, in one narrow case, have opened the wrong card for a moment, so it now asks the NVIDIA driver which cards the process sees and opens none itself; a failed second load left the old model usable; memory was not fully released after a failed load; one test could not catch a left/right swap), one turned down. Its re-check of the fixes raised three smaller points: one fixed, two turned down (fourth run below). 379 tests pass on the CPU (366 before the front/back check was changed on 2026-12-06, see the fifth run) with the model files and the saved output of the first NLF run present; the 7 tests that need a card run only when switched on, and passed on the RTX 4060 Ti before the review fixes (not run again after them) |
| 1.6 Run on your test set | Waiting for 1.1 and your yes for that GPU run. RTMW3D-x and NLF are ready for it |
| 1.7 Tune and record | After 1.6 |

A dry run on synthetic images (made by the fake engine, no photos) gave the expected order: the
same pose facing the same way scores 100, the same pose turned 30° scores 87.5, a back view comes
last, and a mirrored pair is found and marked. The report page from that run was opened once in
a browser and shows everything it should: the summary, pass bar and bone-length tables and all
33 thumbnails. The report gives the model's load time on its own line, and its estimate for 2,000
images counts both reading each image file and analysing it.

One thing the dry run showed that you should decide during the real run: a reference that shows
only part of the body can score 100 on the few limbs it has, and so rank beside a full-body
match. The result shows the coverage ("5/10 limbs"), but it does not lower the score, because
framing was left out of the score.

#### First run of a real engine (RTMW3D-x on CPU, 2026-12-06)

Run on the two sample photos that come with the scikit-image package (a NASA portrait of an
astronaut facing the camera, visible from the hips up, and a man in a dark coat bent over a
camera on a tripod, turned toward the right edge of the picture), plus their mirror images.
Two photos are far too few to judge the engine. What they showed:

- **The 2D joints are right.** In both photos the joints sit on the right body parts, and left
  and right are the person's own left and right. Checked by eye on the drawn joints.
- **rtmlib 0.0.16 has a depth bug.** It converts depth with the wrong number, so its own depth
  values are shifted and shrunk. The adapter does the conversion itself from the model's raw
  output. Upstream's config confirms the right numbers.
- **The depth itself is noisy.** The plain engine gave a different body facing for a photo and
  for its mirror image: -42.6° and +9.0° on the coat photo, where a consistent engine would
  give -42.6° and +42.6°. Matching each photo against its own mirror image, which should score
  close to 100, scored 59.6 and 80.7.
- **Averaging with the mirror image helps consistency.** The second engine variant,
  `rtmw3d-x-flip`, runs the pose model on the crop and on its mirror image and averages the two.
  It scored 98.7 and 92.4 on the same two pairs, at twice the pose time. Upstream does not use
  this by default.
- **On the coat photo both variants got the facing wrong.** The man is turned toward the right
  edge of the picture. The plain variant said "three-quarter, toward image left", the averaged
  variant said "facing camera". The model put his far shoulder and hip nearer to the camera than
  the near ones. One hard photo (dark coat, bent over, grey-scale), but it is the exact thing
  this app depends on, so it is a warning sign for this engine.
- **The body scale needs calibrating.** Depth comes out in metres and x and y in pixels, so the
  adapter works out metres per pixel for each person from a table of normal bone lengths. On
  these photos the 3D bone lengths were 0.65 to 1.8 times the table values. The report now has a
  table for this, to tune in task 1.7.
- **Speed on CPU:** 1.1 to 1.5 s per image with person detection, which would be 40 to 58
  minutes for 2,000 images. GPU speed is not measured.
- **Not shown by these photos:** legs and feet, a full-body scale, a back view, and how face
  joints score from behind, which the front/back check relies on.

#### Second run: six public full-body photos (RTMW3D-x on CPU, 2026-12-06)

Six public-domain photos from Wikimedia Commons, downloaded with your yes and listed in
`docs/test-photos.md`. Each was used as an input, and each plus its mirror image as a reference:
6 inputs, 12 references. Still a small set, and it has no back view.

- **The 2D joints are right on all six.** Checked by eye on the drawn joints: standing, kneeling
  on one knee, arms overhead, a deep side lunge and a long jumper in the air. In photos with
  several people, the main person was picked every time.
- **Facing is right when the person faces the camera.** Four of the six do. The mirror-averaged
  variant gave between -0.9° and +0.7° on all four. The plain variant gave +31.0° on one of them
  and +10.1° on its mirror image.
- **Facing is unreliable when the body is turned.** A consistent engine gives a photo and its
  mirror image the same angle with the opposite sign.
  - The long jumper is seen from the side, heading toward the right edge. Plain variant: +1.6°
    ("facing camera") on the photo and -76.2° on its mirror image. Averaged variant: +44.2° and
    -21.7°.
  - The man in the side lunge is turned toward the right edge. Averaged variant: +17.4° and
    -17.5°. That is consistent and the direction is right, but both are labelled "facing
    camera". How far he is really turned was not measured.
- **A limb that points toward the camera gets almost no depth.** In the kneeling photo the
  forward thigh points at the camera. The model put that hip and knee 0.01 m apart in depth,
  where a thigh needs about 0.4 m, so the thigh came out at 0.29 of its normal length. The
  forward thighs in the other two photos with a leg forward came out at 0.48 and 0.65. Thighs
  that lie across the picture came out at 0.82 to 1.04. (Averaged variant; the plain variant
  is the same within 0.15.)
- **That changes scores.** The kneeling photo against the standing photo, both with hands on
  hips, scored 87.5. The engine judged the forward thigh to be 10.9° away from the standing
  thigh; by eye the real difference is far larger. For comparison, the two standing photos,
  which differ in arm position, scored 85.5 against each other.
- **The mirror-averaged variant is the better of the two.** A photo against its own mirror
  image scored 76.6 to 99.1 (plain: 59.7 to 95.5). It found the mirror image as a mirrored
  match on all six photos. The plain variant missed one (the arms-overhead photo, where one
  knee is down) and tied on one standing pose that is nearly the same on both sides, where
  mirrored and not mirrored score alike.
- **The scale estimate is steady on whole bodies.** Shoulder, torso, arm and shin lengths have
  medians of 0.91 to 1.03 of the table values, and hip width 0.80 to 0.85. The scale is fitted
  to that same table, so this shows the estimate is steady, not that it is accurate. These
  medians are over 18 analysed images per variant, which are the six photos counted three times
  (as input, as reference and as mirror image).
- **Speed on CPU**, over the same 18 images. Plain variant: 0.74 s per image (median) with
  person detection, about 30 minutes for 2,000 images. Averaged variant: 1.06 s (median) for
  the pose step alone, because every person in a photo is analysed twice.

What this means for the engine choice (the orchestrator's reading, not a decision): RTMW3D-x is
good at where the joints are in the picture and weak at depth. Depth is what the facing score
and "the same pose seen from the same side" rest on. Mirror-averaging hides part of the
weakness. The engine is not ruled out, but the other two engines now matter more, and the
bake-off needs turned and back-view photos to decide.

#### Third run: NLF on the RTX 4060 Ti (2026-12-06)

The first GPU use in this project, with your yes for this one job: NLF on the same six public
photos and their six mirror images, on the RTX 4060 Ti only. One run of the three you allowed
was used: 83.4 seconds on the card, no failed call. NLF had no adapter at that time, so this
was a one-off script outside the bake-off harness. Its numbers were scored with the app's own
scoring code. The RTMW3D-x figures below are the mirror-averaged variant, recomputed from the
saved bake-off results on the same 12 files, so a few differ slightly from the section above.

What was run, per image: the 17 joints the app uses with the person boxes from the RTMW3D-x
run (analysed once, and again as five averaged passes), the same joints with NLF's own person
detector, and NLF's body-model fit with the given boxes. That is two more variants than the two
named when the run was asked for, on the same card and images and inside the same time limit.

- **The 2D joints are right on all six photos.** Checked by eye on the drawn joints.
- **Limbs that point at the camera get real depth.** In the kneeling photo NLF put the knee of
  the forward thigh 0.40 m nearer to the camera than its hip and made the thigh 0.42 m long.
  RTMW3D-x: 0.01 m and 0.13 m. Over all 12 images NLF's thighs measure 0.38 to 0.45 m and its
  shins 0.38 to 0.46 m, and a person's two thighs never differ by more than 0.03 m. RTMW3D-x's
  thighs measure 0.12 to 0.47 m.
- **Facing is consistent between a photo and its mirror image.** The two angles should be
  equal with opposite signs. With NLF they add up to between 0.1° and 2.7°. With RTMW3D-x they
  add up to between 0.5° and 22.5°.
  - Long jumper seen from the side: NLF +84.0° and -81.3° ("profile, toward image right" and
    its mirror). RTMW3D-x: +44.2° and -21.7°.
  - Side lunge: NLF +37.4° and -37.0°. RTMW3D-x: +17.4° and -18.3°. By eye he is turned clearly
    toward the right edge; the true angle was not measured.
- **On two camera-facing photos the engines disagree, and which is right is not measured.**
  - The Murph photo: NLF +21.6°, RTMW3D-x 0.0°. He stands near the right edge of the frame. Of
    NLF's 21.6°, 9.4° comes from measuring against the line of sight to him instead of the
    camera's centre axis, which rests on an assumed 55° field of view. By eye his body is
    turned somewhat toward the right edge.
  - The arms-overhead photo: NLF -11.4°, RTMW3D-x -0.9°.
  - The other two camera-facing photos: NLF -1.6° and -3.4°, RTMW3D-x +0.7° and +0.6°.
- **A photo against its own mirror image** scored 96.7 to 99.2 with NLF (RTMW3D-x: 76.3 to
  96.9). Both found the mirror image as a mirrored match on all six.
- **The right answer stands out more.** For each photo, the gap between its own mirror image
  and the next best of the other ten images is 17.9 to 45.2 points with NLF, and 6.6 to 33.1
  with RTMW3D-x.
- **Scores between different poses moved both ways.** Four pairs were compared, and which
  engine's numbers are closer to what you would pick is not known until your own picks exist.
  - Kneeling against standing, both with hands on hips: 78.4 (RTMW3D-x 87.5).
  - The two standing photos: 76.6 (RTMW3D-x 85.5). About half of that drop is the facing
    difference NLF sees in the Murph photo, the rest a lower pose score.
  - Kneeling with hands on hips against kneeling with arms overhead: 68.2 (RTMW3D-x 54.2).
  - Side lunge against the long jumper, both turned toward the right edge: 52.0 (RTMW3D-x
    44.7).
- **Speed and VRAM.** 66 ms per person (median) for the pose with a given box, once warm. The
  first two calls of a kind (pose with boxes, body-model fit, own detector) took 5.4 to 14.9
  seconds each, because the model file optimises itself on first use: the app has to warm it
  up once after loading. Loading took 4.6 s. PyTorch held 1,256 MiB at most, with a
  4480 x 6720 photo on the card. What the graphics driver adds for the process comes on top
  and was not measured, so the total VRAM is somewhat higher. At 66 ms, 2,000 single-person
  images take about 2 minutes 12 seconds for the pose step alone; reading the files and
  finding the people come on top and were not measured warm. Other programs were using the
  same card during the run (40% load shortly before it), so 66 ms was measured on a shared
  card.
- **Five averaged passes or one:** no clear difference on this set. Own mirror image first on
  all six either way, self-mirror scores 97.2 to 99.6, a joint moved by up to 87 mm. Left for
  the bake-off.
- **NLF's own person detector** found the main person in all 12 images. The facing angle from
  its own box differed from the one with the given box by at most 2.6°. Its warm speed was not
  measured.
- **The body-model fit is not needed.** It has no nose, eyes or ears, so the head is not
  compared, it is about twice as slow (124 ms), and its photo and mirror angles add up to
  between 3.3° and 7.0°.

Not covered by this run:

- **No hidden or cut-off body parts.** NLF reports an uncertainty per joint, not a confidence,
  and all six bodies are fully visible, so the set cannot show which value means "hidden".
- **No back view, no plain standing side view, no sitting**, and no photo with a known facing
  angle. The two disagreements above need one. The fifth run below adds those views; a photo
  with a known angle is still missing.
- **Not in the harness.** The pass bar, the bone-length table and the 2,000-image estimate of
  the bake-off report did not exist for NLF in this run. Done since: fourth run below.
- **Very large photos.** The arms-overhead photo is 4480 x 6720 pixels, and the model shrinks
  the person from about 6,700 pixels tall to 384 with its plain setting (`antialias_factor=1`).
  That photo also changed most between one pass and five (a joint moved by 40 mm, and by 87 mm
  in its mirror image; 11 to 39 mm in the others). Whether its -11.4° comes from that was not
  tested. The adapter may have to shrink large photos first or raise that setting.

What this means for the engine choice (the orchestrator's reading, not a decision): on these
six photos NLF does what RTMW3D-x could not, real depth and consistent facing on turned bodies,
at a speed and VRAM use that fit this PC easily. It is the stronger candidate so far. It still
has to prove itself on back views, hidden limbs and your own picks, and it runs only on an
NVIDIA card and under "noncommercial research use" terms.

#### Fourth run: NLF's adapter in the bake-off harness (2026-12-06)

With your yes for this job (build NLF's adapter, with up to 6 runs of under 1 minute each on
the RTX 4060 Ti, under 6 minutes together). Two runs were used, 86.7 seconds together, counted
from the start of each program to its end. Four of the six runs were not needed.

What was built:

- **The adapter** (`posematch/engine/nlf.py`, engine names `nlf-l` for one pass and
  `nlf-l-aug5` for five averaged passes). It checks the model file, loads it, warms it up, and
  turns NLF's output into the app's joint format.
- **A card helper** (`posematch/gpu.py`). You name the card ("RTX 4060 Ti"). The helper makes
  it the only card the program can see, and proves that by asking the NVIDIA driver which
  cards the program sees. Asking loads nothing onto any card. If the answer is not exactly the
  named card, nothing is loaded and the program stops with an error. Once a program has been
  tied to one card it cannot switch to another without a restart.
- **A device per engine in the harness** (`--engine-device`), so one bake-off can have
  RTMW3D-x on the CPU and NLF on a card.
- **A guard in the tests.** Every normal test run hides all GPUs first, and the helper's two
  calls that reach a real card are blocked in every test. The seven tests that need a card run
  only when switched on by hand.

Run 1, the adapter's own tests on the card (37.1 seconds, all 7 passed). It ran before the
review fixes below, and these tests were not run again after them:

- NLF's own person detector found the kneeling person; with that person's box given instead,
  every joint came out within the test's limit of 5% of the box height from where the
  detector's run put it.
- The photo flipped left to right gave the opposite facing angle and scored at least 90 as a
  mirrored match.
- The side-view long jumper came out at +84.0°, the same as in the third run.
- Loading took 23.2 seconds. That includes checking the 549 MB file and two warm-up calls,
  which is where the slow first calls of the third run now happen. After it, a call with a
  given box took 0.07 to 0.17 seconds. The first call of the own detector took 4.6 seconds.

Run 2, the bake-off harness (49.6 seconds): the six photos as inputs and the twelve reference
images (each photo and its mirror image). The saved RTMW3D-x results were reused and its
person boxes were given to NLF, so both engines were compared on the same people. NLF analysed
all 18 images with no error.

- **Same results as the one-off script of the third run.** The facing angles are within 0.1°
  of the third run's, and the mirror scores (96.7 to 99.2) and the gaps to the next best photo
  (17.9 to 45.2 points) cover the same ranges. So the adapter reproduces what the one-off
  script measured.
- **Pass bar: one of its three parts could really be checked.** The bar in section 5 is set
  on your own test set, which does not exist yet. On these photos:
  - Part 3, every mirrored pair is found and marked as mirrored: holds for NLF and for the
    mirror-averaged RTMW3D-x, and fails for plain RTMW3D-x, as before.
  - Part 1, your picks: means little here. Each photo's "picks" are its own copy and its
    mirror image, and all three engines rank those first and second.
  - Part 2, front against back: not checked. The set has no back view.
- **Left and right limbs have the same length.** The harness checks whether a person's left
  and right upper arms, and left and right thighs, differ by more than a set limit (one side
  under 0.8 or over 1.25 times the other). The 18 images show six people, three images each
  (the photo, its copy and its mirror image). NLF: 0 of 18 images for the arms and 0 of 18
  for the thighs. RTMW3D-x: 4 of 18 for the arms (8 of 18 mirror-averaged) and 9 of the 15
  images in which it could measure the thighs.
- **Speed.** 0.138 seconds per image (median), with 1 to 6 people per image because every
  person box is analysed. Five of the 18 calls took 1.3 to 6.5 seconds: each was the first or
  second call with a new number of people in the photo (2, 3 or 6). That fits the model
  optimising itself again for a new number of people, but the cause was not tested, and the
  card was busy at the time (below). The other 13 took 0.06 to 0.22 seconds. Loading took
  26.0 seconds, warm-up included.
  - The harness's estimate for 2,000 images is 33.1 minutes. It is too high: it uses the
    average, which those five slow calls pull up to 0.871 seconds. With the median it comes
    to 8.6 minutes, including reading the files. A long run was not measured.
  - While this run was going, another program on this PC (`llama-server`) restarted and loaded
    about 4.8 GB onto the RTX 5060 Ti and about 5 GB onto the RTX 4060 Ti. So these times come
    from a busy card. The NLF program itself could see only the RTX 4060 Ti.
- **VRAM** was not measured in these two runs. The figure from the third run stands: PyTorch
  held 1,256 MiB at most.

How the program was tied to the card: run 1 was started already limited to the RTX 4060 Ti
and used the first version of the card check, which the review then replaced. Run 2 used the
final card check, with the adapter limiting itself. The RTX 5060 Ti was not visible to
either. The final check was also tried in a few short checks that only list the cards, which
loads nothing: it accepts a program that is already limited to the card, and it refuses a
program that can already see both cards. Run 2 loaded and used the model through the fixed
code.

Not done, and still open:

- **The five-pass variant was not run through the harness.** Run 2 took 49.6 of the 58
  seconds I allowed a run, and five passes would probably have gone over. The third run found
  no clear difference between one pass and five on this set.
- **NLF's own person detector was not run through the harness.** It ran once in run 1.
- **Hidden limbs and back views.** NLF gives no confidence, so the adapter counts every joint
  that lies inside the picture as visible. Until NLF's uncertainty value is turned into a
  confidence, a hidden limb is compared as if it were seen, and every back view will carry the
  "facing uncertain" mark in the results. That needs photos with hidden limbs and back views,
  which this set does not have. The adapter keeps the uncertainty values for that work. Seven
  such photos were downloaded afterwards (the second group in `docs/test-photos.md`), and both
  engines have run on them: fifth run below. Since 2026-12-06 the front/back check is not run
  for an engine without confidence, so NLF's back views no longer carry the mark (the
  follow-up note in the fifth run).
- **Very large photos** are passed to the model at full size, as in the third run.

The review: Codex read the adapter and the card helper and reported seven findings. Six were
confirmed and fixed. The serious one is described in the task table above; the advisor agreed
with replacing the card check instead of documenting the limit. One was turned down (a
clean-up step that runs before the card check cannot open a card). Codex then re-checked the
fixes and raised three smaller points. One was fixed: the hand-written left/right test now
checks every joint's full position. Two were turned down: after a failed warm-up, the error
keeps a 0.9 MB test image alive until it is dropped, and one undo step can be skipped only for
a card ID that the NVIDIA tools cannot produce.

#### Fifth run: seven more public photos, both engines (2026-12-06)

With your yes for this job: both engines on the seven photos of the second group and their
mirror images, RTMW3D-x on the CPU and NLF on the RTX 4060 Ti in one harness run over 21
images, stopped after 3 minutes at the latest. One GPU run was used: 73.3 seconds from the
start of the program to its end, with no failed image. The set is now 13 inputs and 26
references (each photo and its mirror image).

Fixed before any engine ran on the new photos:

- In the git-ignored file `_local/public-group2-expectations.json`: what each photo shows by
  eye, which joints are hidden in it, and that three of the new poses are nearly the same on
  both sides (the back view, the standing pose with the hands behind the back, the sitting
  pose facing the camera), so "mirrored" and "not mirrored" are both right answers for them.
- In the git-ignored file `testdata/public-labels.json`: which photo counts as a back view
  (only the ranger seen straight from behind) and which six count as facing the camera, so
  that part 2 of the pass bar could be checked for the first time.
- Noted in the working session only, not in a file: the front/back rule is a hard test on
  this set. It looks at the top 10 of only 26 references, so the back view's top 10 has to
  hold eight references that are neither its own copies nor front views.

**Facing on the seven new photos**

| Photo | By eye | NLF | RTMW3D-x | RTMW3D-x, mirror-averaged |
| --- | --- | --- | --- | --- |
| Ranger at the tracks | Straight from behind | +172.2°, facing away | +179.2°, facing away | -179.9°, facing away |
| Ranger in the water | Close to a side view facing the left edge, camera at or slightly behind the side, head turned further away | -86.6°, profile toward the left | -111.8°, profile toward the left | -82.8°, profile toward the left |
| 446th | Turned strongly toward the left edge, chest still partly visible | -60.6°, three-quarter toward the left | -9.3°, facing camera | -2.2°, facing camera |
| Tomb guard | Side view, walking toward the right edge | +84.1°, profile toward the right | +36.7°, three-quarter toward the right | -26.0°, three-quarter toward the left |
| Space Delta 7 | Facing the camera | -1.7°, facing camera | +11.5°, facing camera | +1.3°, facing camera |
| Physical fitness | Sitting, facing the camera | +5.2°, facing camera | -12.6°, facing camera | 0.0°, facing camera |
| Man on the bench | Sitting in side view, facing the right edge | +82.4°, profile toward the right | +12.7°, facing camera | +20.9°, facing camera |

- **NLF agrees with the eye on all seven, as far as the eye can tell.** For the ranger in the
  water the note says "at or slightly behind the side", which means -90° or a little beyond.
  NLF gives -86.6° and plain RTMW3D-x -111.8°; the eye cannot choose between them.
- **RTMW3D-x is far off on three of the four photos with the body turned to the side.** Both
  variants read the 446th photo and the man on the bench as facing the camera. The tomb guard
  comes out as +36.7° with the plain variant, and as -26.0°, turned the wrong way, with the
  mirror-averaged one.
- **All three see the back view as a back view.**
- **A photo and its mirror image** give angles that add up to between 0.3° and 2.8° with NLF,
  about as on the first six photos (0.1° to 2.7°).
- The true angles were not measured. "By eye" is the orchestrator's reading of each photo.

**The three parts of the pass bar on this set** (the bar itself is set on your own test set,
which does not exist yet)

- **Part 1, the picks:** means little, as before, because each photo's picks are its own copy
  and its mirror image. All three engines put the copy first. NLF puts the mirror image second
  for all 13. RTMW3D-x puts the tomb guard's mirror image fifth (third when mirror-averaged),
  behind photos of other people.
- **Part 2, front against back: NLF passes, both RTMW3D-x variants fail.**
  - The back view as input: with NLF its top 10 are its two copies and eight side views, and
    the best front view comes eleventh. The margin is small: place 10 scored 43, place 11
    scored 41.6. With both RTMW3D-x variants, six front views are in its top 10, from place 4
    on. That follows from the facing errors above: a side view that is read as facing the
    camera scores no better against a back view than a real front view does.
  - The six front views as inputs: with all three engines the back view's two copies come no
    higher than 21st of 26.
- **Part 3, mirrored pairs: NLF finds and marks all 13.** Mirror-averaged RTMW3D-x marks 12 and
  misses the tomb guard. Plain RTMW3D-x marks 6. Of the 7 it does not mark, 4 are poses that
  are nearly the same on both sides, where either answer is right (the three named above and
  the standing photo with hands on hips from the first group), and 3 are real misses.

**Scores with NLF**

- A photo against its own mirror image: 96.7 to 99.2 over all 13, and 97.7 to 99.1 on the
  seven new ones.
- The gap between a photo's mirror image and the best photo of anyone else: 9.9 to 45.2
  points. The two smallest gaps belong to the ranger in the water and the tomb guard, which
  score 88.7 against each other: two upright bodies in side view, one standing and one
  walking. Whether that is a match you would pick is for your own test set to say.
- A front view in a similar standing pose scores 41.6 against the back view (pose 83.2,
  facing 0). That is nearly as much as the side views in other poses get there (43 to 56).
  The score is the average of pose and facing, so a photo in the same pose that faces the
  opposite way keeps about half its points. Whether that is what you want is a question for
  the tuning in task 1.7.

**Hidden joints with NLF**

- **Hidden hands come out on the correct side of the body.** Hands behind the back of the
  person facing the camera: 0.30 and 0.31 torso lengths farther from the camera than the hips.
  Hands in front of the body in the back view: 0.19 and 0.23 farther. The far wrist of the
  three upright side views: 0.45 to 0.50 farther. Whether the exact positions are right cannot
  be checked on a photo.
  - RTMW3D-x also puts the hands on the correct side in the two photos where both are hidden
    (plain variant: 0.37 and 0.44 farther behind the back, 0.22 and 0.25 farther in the back
    view). The difference is the far arm in side views: for the ranger in the water and the
    tomb guard, its two variants put the far wrist between 0.16 nearer and 0.08 farther than
    the hips, where NLF has 0.50 and 0.46 farther.
- **The 2D joints sit on the body in all seven photos,** the hidden ones at plausible places.
  Checked by eye on the drawn joints.
- **NLF's uncertainty value does not tell hidden joints from seen ones on this set.** It was
  recorded for the first time, for the main person of the 21 new images. All values lie
  between 0.03 and 0.15. The 114 joints noted as hidden have a median of 0.05. The 243 joints
  noted as seen also have a median of 0.05, and their highest value is 0.08. The 12 values
  above 0.10 are all far-side wrists or elbows of three people in side view. The hands behind
  the back get 0.07 and 0.08, the same as that person's visible ankles (0.07). So a single
  limit on this value cannot stand in for a confidence.
  - "Hidden" is the by-eye list written before the run. It includes joints that are covered
    but whose place is obvious, such as the face seen from behind.
- **The back view carries the "facing uncertain" mark with NLF,** in all three of its images
  and on every line of its ranking, as the fourth run expected. The mark means "the chest
  points away while nose and eyes are clearly visible", and with NLF every joint inside the
  picture counts as visible. The facing itself is right. The mark needs another rule for an
  engine that gives no confidence.
  - **Changed afterwards (2026-12-06).** The front/back check is no longer run for an engine
    that gives no confidence per joint, so NLF results never carry the mark. The saved results
    of this run were ranked again with the new rule, with no model loaded and the graphics
    cards hidden. NLF: the mark went from 50 of 338 result lines to 0. RTMW3D-x kept its 38
    lines (all from the ranger in the water, which it reads as -111.8° where NLF reads -86.6°
    and the eye says close to a side view) and the mirror-averaged variant its 0. No total,
    rank or pass-bar result changed. The report page now says under the pass-bar table that
    the check was not run for NLF. Built by Sonnet and reviewed by Codex: two findings, both
    in the harness and both fixed (the new report line followed the engine's setting and not
    what the run had done, so it could have been wrong for a run with its own scorer; and such
    a scorer could in one odd case have been swapped for the standard one). The tests: 379
    passed, 1 skipped.
  - **What this costs.** NLF now has no automatic front/back warning at all. A check from
    geometry alone (chest away while the nose is nearer the camera than the ears) was
    considered and not built. In every chest-away image of this set, with all three engine
    variants, the nose is 0.17 to 0.24 torso lengths farther away than the ears, so no photo
    here would set it off, rightly or wrongly, and its limit could not be tested. A person
    looking back over the shoulder would set it off without anything being wrong.
- **Left and right limbs have the same length.** NLF: 0 of 39 images outside the limit for the
  upper arms and 0 of 39 for the thighs. RTMW3D-x: 6 of 37 and 11 of 36 (mirror-averaged: 10
  of 39 and 9 of 36).

**Speed and VRAM**

- NLF: 0.122 seconds per image (median over the 21 new images, with one or two people each).
  Two calls took 1.98 and 3.51 seconds. They were the first two images with two people, which
  fits what the fourth run saw for a new number of people.
- Loading NLF took 42.9 seconds, against 23.2 and 26.0 in the fourth run. The cause was not
  looked into; other programs were at work on both cards at the time.
- The harness's estimate for 2,000 images with NLF is 26.5 minutes with the average and 10.5
  minutes with the median, reading the files included. These photos have 10 to 24 megapixels.
  A long run was still not measured.
- PyTorch held 917 MiB at most (1,114 MiB reserved) with these photos at full size. What the
  graphics driver adds was not measured.
- RTMW3D-x on the CPU: 1.04 seconds per image (median), and 0.81 for the mirror-averaged
  variant with the boxes given.

How the program was tied to the card: it was started already limited to the RTX 4060 Ti, and
the adapter's own check of the NVIDIA driver's card list ran on top, so the RTX 5060 Ti was
not visible to it. During the run the memory in use on the RTX 5060 Ti rose from 7,428 to
15,172 MiB. That came from other programs on this PC; the NLF program could not see that
card. On the RTX 4060 Ti, 3,276 MiB were in use before the run and 2,974 MiB after it.

Two things were done around the run without changing the app's code. A check that loads no
model confirmed beforehand that NLF would analyse exactly the 21 new images and RTMW3D-x
none. And the harness was started through a small wrapper outside the repo that saves the
results after every image, so a stop at the time limit would have lost at most one image,
and that writes down NLF's uncertainty values and PyTorch's peak memory. Both scripts, and the
recorded values, are kept in the git-ignored folder `_local/nlf-gpu/`.

Not done, and still open:

- **No photo of yours, and no picks of yours.** Everything above is on 13 public photos, and
  "right" is judged by eye or against a photo's own mirror image.
- **Still missing from the public set:** crossed arms with the whole body in the frame, a
  second back view, a sitting pose seen from behind, a lying pose, and a photo with a known
  facing angle.
- **The five-pass variant and NLF's own person detector** were not run through the harness.
- **Very large photos** went to the model at full size again. Nothing odd showed up on the
  seven new ones (main person 2,039 to 4,824 pixels tall), but the one photo that differed
  most between one pass and five in the third run was not tested again.
- **The "facing uncertain" mark for NLF** needed its own rule (above). Done on 2026-12-06:
  the check is not run for an engine without confidence.
- **The tests were not run again.** No code in the repo changed.

What this means for the engine choice (the orchestrator's reading, not a decision): on these
public photos NLF reads bodies turned to the side correctly where RTMW3D-x does not. Both
read the one back view correctly, and both put hands that are hidden behind or in front of
the body on the correct side. PyTorch held at most 1,256 MiB in the two runs where that was
measured (the third and this one). All of this is judged by eye on a handful of photos with
a single back view. What is left is your own test set and picks, and the open points above.

### Phase 2: the core, usable from a command line

| Task | Owner | Done when | Check |
| --- | --- | --- | --- |
| 2.1 Engine worker | Sonnet | The winning engine runs in a background process behind the one interface; card chosen by name; loads, unloads and reports "not enough VRAM" cleanly | Tests with a fake engine; one real run after your yes |
| 2.2 Library and saved results | Sonnet | Folders are scanned; new, changed and removed files are detected; analysis can stop and resume; results and thumbnails are saved and re-used | Tests on a temporary folder: change one file, only that file is analysed again |
| 2.3 Ranking | Sonnet | One command takes an input image and a library and prints the sorted list with the groups | Fixed expected output on the non-personal test images |
| 2.4 Review | Codex | Findings reported on the phase diff | Orchestrator verifies each finding and assigns fixes |

2.1 and 2.2 run in parallel. 2.3 starts when both are checked.

#### Phase 2 progress (2026-12-07)

Started before the bake-off on your test set is done, on the parts that are the same whichever
engine wins. 2.1, 2.2 and 2.3 are built. 2.3 was built before 2.1 and ran the engine inside the
command until 2.1 was done.

- **2.2 Library and saved results: built.** `python -m posematch library add NAME FOLDER...`
  makes a named library of folders; `index NAME --engine E` analyses the images that are new
  or changed for that engine and saves the people found, a thumbnail and the outcome (no
  person, unreadable, engine error) of every file. A scan never deletes anything: a folder
  that is missing or only partly readable keeps its old list of files. Saved results are only
  deleted by `library remove` and `prune`. Ctrl+C stops after the current image. Only one
  command that changes the data can run at a time. Data lives in
  `%LOCALAPPDATA%\RulZ Pose and Body Match\` (or the folder given with `--data-dir`). The
  details are in `docs/library.md`.
- **2.3 Ranking: built.** `python -m posematch rank IMAGE --library NAME --engine E` analyses
  the input image, scores every analysed reference from the saved numbers and prints them best
  first, then the groups that cannot be ranked (file not found, not analysed yet, engine error,
  could not read, no person, not enough body visible). `--json FILE` writes everything. It
  only reads the saved data and does not look through the folders.
- **Check on this PC's CPU, with RTMW3D-x and the 26 public reference photos:** the first
  `index` analysed all 26 in 24.8 seconds (model load 1.63 s); a second `index` analysed none
  and did not load the model. Ranking all 13 public inputs gave exactly the same order, scores
  and mirrored marks as the bake-off harness's own RTMW3D-x rankings, before and again after
  the review fixes below. Scoring the 26 references took 0.05 to 0.16 seconds per input. No
  GPU was used, and no photo of yours. NLF has gone through `index` and `rank` only in tests
  with a stand-in engine, not with the real model.
- **2.4 Review: done.** Codex reviewed the phase diff and found 9 points. 5 were real and are
  fixed, each with a test that fails without the fix: `rank --json` could overwrite any file
  (now it must end in `.json` and must not be the input image), a database of another version
  had its journal mode switched before it was refused, five engine errors in a row ended
  `index` with a traceback, `rank` read its data in several separate reads that a concurrent
  `index` could change in between, and a path with characters outside the console's code page
  could crash redirected output. 4 were turned down: two came from wrong wording in the review
  brief (`library add` is documented to work without the lock, and the option is called
  `--no-subfolders`), unreadable files are documented not to count toward the five engine
  errors, and a file that vanishes during a scan has really gone. A second Codex review of the
  fixes found nothing that needed a code change.
- **Batch scorer: built (2026-12-07).** Ranking first scored one reference at a time: about
  1.9 ms per reference with mirrored matches on, 3.79 s for 2,000, plus 0.17 s to work out
  each reference's own facing. A second implementation of the scoring rules now scores all
  references at once (`posematch/scoring/batch.py`). On this PC's CPU, scoring and facing for
  2,000 references take about 0.01 to 0.03 s, and a whole `rank` of a 2,000-reference library,
  apart from analysing the input image, took 0.34 to 0.43 s instead of 4.2 to 4.3 s. The old
  scorer (`score_pair`) stays as the reference the rules are written against: a test compares
  the two on 7,275 pairs and allows differences of at most 0.000000001, or 0.00001 where the
  maths is unstable (a facing angle within 0.01 degrees of 0 or 180). On the 13 public inputs
  the rankings came out in exactly the bake-off's order with the same mirrored marks; the
  largest difference was 0.0000005 points on a total. Two references whose totals differ by
  less than that tolerance can swap places compared with the old scorer. Built by Opus,
  reviewed by Codex and Antigravity; their real findings are fixed (see `docs/scoring.md`
  section 13 for the rules both scorers must follow).
- **2.1 Engine worker: built (2026-12-07).** The pose engine runs in its own background process
  (`posematch/engine/worker.py`), started by `EngineWorker` (`posematch/engine/worker_client.py`)
  on first need. The caller sends image file paths and gets back the people found and the
  thumbnail; the worker reads the image itself. A model crash only ends the worker, and the next
  image starts a fresh one; ending the worker frees all of the card's memory. The card is chosen
  by name and resolved to its UUID before the worker starts, so the worker can only see that
  card. "Not enough VRAM" is its own error (`NotEnoughVramError`), with the card, its free and
  needed memory and every card's free memory, so the window can offer the other card; `index`
  stops on it and records nothing. Unload at any time, and unload after a set idle time, are
  built in for the window. `index` and `rank` use the worker; `--in-process` runs the engine
  inside the command for debugging. The protocol is in `docs/worker.md`. Checks:
  - Tests with fake engines (crashes, hangs, broken messages, a killed parent, Ctrl+C, out of
    memory, printing into the message stream, unload or close while a worker starts): 546
    passed, 1 skipped on the CPU, and no worker process left behind.
  - RTMW3D-x on the CPU through the worker: the 13 public inputs ranked in exactly the
    bake-off's order with the same mirrored marks, and the saved results and thumbnails of the 26
    references are byte-identical to an index run inside the command. Indexing took 26.3 s
    through the worker and 26.4 s inside the command.
  - NLF through the worker on the RTX 4060 Ti, with your yes, one run on the public photos: model
    load 28.2 s; the 26 references analysed in 51.6 s; each of the 13 searches with the model
    loaded took 0.16 to 0.62 s from sending the image to the sorted list (26 references; ranking
    2,000 adds about 0.4 s), well inside the 3 s target. The card held 614 MiB more after the
    load and at most 1,334 MiB more during the searches; after the worker ended its memory was
    back to where it started. Only the RTX 4060 Ti gained a process. With NLF finding the people
    itself (the bake-off gave it the boxes), the first pick matched the bake-off's for all 13
    inputs and 4.5 of the top 5 on average; totals differed by up to 2.9 points. The first-pick
    match says little, because each input's own photo is among the references.
  - Built by Sonnet in two checked steps; the advisor read the plan first and its four changes
    were made (one worker kept across runs, the like-for-like CPU check, Ctrl+C, out-of-memory
    errors that arrive as plain errors).
  - Reviewed by Codex: four real bugs found and fixed (an unload or close while a worker was
    starting was lost; a failed reload inside the command looked loaded; a repeated load failure
    inside the command lost its one-line error; running out of memory while making a thumbnail
    stopped the whole index). A re-check found three follow-ups, also fixed.

### Phase 3: the screens

Gate: the RulZ AI Tools design guide must be readable first (see section 11; met with the local
copy you chose on 2026-12-07). Colours, type, spacing, components, icons and logos come from the
guide's tokens, not from the sibling apps.

| Task | Owner | Done when | Check |
| --- | --- | --- | --- |
| 3.1 Main window: input panel, library panel, controls, results grid, groups | Sonnet | A search can be run end to end from the window | Automated window test without a display; orchestrator runs the app and takes screenshots |
| 3.2 Compare view: skeletons, breakdown, facing readout, person re-pick, flipped view | Sonnet | Clicking a result opens it and re-picking a person updates the score | Same |
| 3.3 Hand-over actions: drag out, copy image, copy path, open folder, save copy, flipped copy | Sonnet | Each action works with ComfyUI in a browser | You try the drag and the paste into your ComfyUI |
| 3.4 Review | Codex | Findings reported on the phase diff | Orchestrator verifies each finding |

3.1 comes first; 3.2 and 3.3 follow in parallel on their own files.

#### Phase 3 progress (2026-12-07)

The design guide link still answers "not found", so on 2026-12-07 you chose the local copy in
the suite repo's `_research\trainer-ui-mocks\guide\`. Its
`tokens.json` is copied byte for byte into `posematch/ui/design/`, with its source and date in
`SOURCE.md`. Six Lucide icons the copy lacked (folder-plus, image-plus, clipboard-paste, power,
flip-horizontal-2, folder) were taken unchanged from lucide-react 0.544.0, the version the guide
names, from the LLM Suite's installed packages. Your other decisions that day: NLF on the RTX
4060 Ti is the default engine and RTMW3D-x (CPU) can be picked in Settings; the top bar says
"Pose and Body Match"; the person being matched is drawn in the accent red and the others in
grey; pasted images are deleted when the app closes (and leftovers of a crash at the next
start).

Later the same day, for 3.2 and 3.3, you decided: the five places where the guide has no rule
keep the closest rule used in 3.1 (listed under 3.1 below); the groups that cannot be ranked stay
as chips above the grid; a flipped copy that a drag or a copy needs is written to the app's own
data folder (`handover`), deleted when the app closes and, after a crash, at the next start;
"Save copy to folder" never overwrites: when the name is taken it adds a number
(`name-2.png`, `name-3.png`).

- **3.1 Main window: built.** `python -m posematch.ui` opens it (options in the README).
  - Input: drop, browse or paste one image; every person found is outlined with their skeleton;
    with several people, a click picks the one to match and the list is scored again at once.
  - Library: pick a saved library or make one from folders and files (with or without
    subfolders); add or remove a source; remove a library (after a question that says your
    images are not touched, only forgotten with their saved results). Analyse shows a progress
    bar with the count, the percentage and the current file, and Stop; Analyse again carries on
    where it stopped. A note says when the library was analysed for another engine only.
  - Controls: Pose and Facing sliders, "Match mirrored poses", minimum score and "Show top N",
    all remembered. Moving a slider re-sorts in about 16 ms with 26 references.
  - Results: a grid of thumbnails best first with the total score, pose and facing, a
    "Mirrored" mark and the number of limbs compared. The groups that cannot be ranked (no
    person, not enough body, could not read, and so on) are chips above the grid with their
    counts; a chip shows that group's files. This is how "separate groups at the end" is met.
  - Top bar: the engine, card and state ("not loaded", loading, "loaded"), Unload now (also
    during a load or an analysis), the theme switch and Settings (engine, card by name with its
    free memory, idle minutes, theme). Not enough VRAM opens a dialog with each card's free
    memory and a "Use <other card>" button that repeats what failed.
  - Built by Sonnet in three checked steps (the core additions and the look; the engine thread;
    the panels); the advisor read the plan first and its nine points went into the briefs.
  - Reviewed by Codex: seven real problems, all fixed with a test each (pasted-image clean-up
    could delete files that were not the app's; an old ranking or reference set could be shown
    after a new input or a removed library; Unload now was off during a load; references changed
    outside the app kept their old poses until a restart; a failed model load could not be
    retried without a restart; a large input froze the window while its preview was decoded).
    The orchestrator found four more, also fixed: Settings started from the saved engine, so
    Apply could switch a CPU session to NLF on the card; RTMW3D-x without `--device cpu` failed;
    the input preview used a third of its box; and one test left data on the clipboard, which
    made Python crash when the test run exited.
  - Codex then re-checked the fixes and found four more, all fixed with a test each: Unload now
    could start the model again for a search that was waiting; a failed model load in a search
    could close the engine an analysis run was using; the bake-off variant `rtmw3d-x-flip` missed
    the CPU-only rule; and picking several large images quickly decoded them all at once. One
    finding was turned down: a file the user made with exactly the name of a pasted image inside
    the app's own `inputs` folder would be deleted, which needs a hand-made file in the app's
    data folder.
  - 760 tests pass and 1 is skipped, and the run exits cleanly. The window tests run without a
    display and with a fake engine.
  - On the real display the window opens and closes cleanly, and the Windows title bar is dark
    in the dark theme and light in the light theme.
  - A run of the real window with RTMW3D-x on the CPU on the public photos, without a display:
    in two runs the 26 references were analysed in 32.0 s and 26.7 s (model load 2.0 s each);
    a 4480x6720 photo with three people gave the sorted list 1.83 s and 1.91 s after it was
    dropped; its own photo came first at 100; Unload now and closing left no worker process.
  - Where the guide has no rule, the closest one was used: the window icon is the mark; the
    accent button's glow is drawn without its spread; the ok and warn badge fills are their
    colours at 10%; chip counts do not use tabular figures; a disabled checkbox is at 50%.
  - Not yet checked: dropping a file from Explorer and pasting from the real clipboard by hand,
    and NLF inside the window (that needs your yes for the GPU). "Clear saved results" from
    section 8 was built afterwards (see below).
- **For 3.3:** leaving data on the clipboard made Python crash on exit in the tests (PySide6
  6.12, without a display). The hand-over actions put images and paths on the clipboard, so 3.3
  must check, on the real Windows display, that the app still exits with code 0 after a copy.
  **Checked 2026-12-07:** it does (see 3.3 below).
- **3.2 Compare view: built.** A double-click (or Enter) on a result opens it beside the main
  window: the input and the reference with their skeletons, the total, pose and facing, a
  "Mirrored" badge, each body's facing in words and degrees and the difference, and one row per
  limb with its angle difference, its score and a word: "agrees" at 75 or more, "partly" from 50
  to 75, "differs" below 50, "not compared" when the limb is not visible in both. The 75 and 50
  are the orchestrator's choice for the labels only (the scoring has no such limits). A mirrored
  match is shown flipped by default ("Show flipped"). A click on another person in the reference
  scores that person at once; this pick is for the compare view only (a later idea in section 13
  would keep it). A slider, the mirror switch or another input person scores it again; a new
  input, library or engine clears it. The scores are the grid's own (a test compares every entry
  of a multi-person library within the batch-versus-pair tolerances). Built by Sonnet, 25 tests.
- **3.3 Hand-over: built.** Drag a result out of the grid (the original file), or the reference
  out of the compare view (the flipped picture when the flipped view is on); right-click either
  for Copy image (the picture and its file), Copy path, Open folder (Explorer with the file
  selected), Save copy to the remembered folder or another one, and for a mirrored match Copy
  flipped image (the picture only) and Save flipped copy (`<name>-flipped`). Flipped pictures are
  a JPEG at quality 95 for a JPEG and a PNG otherwise, made in the background; the one a drag
  needs is kept under `handover\` and deleted at close (and after a crash, at the next start).
  Saving never overwrites. Results and errors show as a short note in the top bar or under the
  compare view's scores. Built by Sonnet, 38 tests.
- **Joined and checked by the orchestrator.** 832 tests pass and 1 is skipped, exit code 0. Fixed
  while joining: a double-click opened the compare view twice; right-click menus were never
  deleted; Open folder passed a path without quotes, which Explorer splits at a comma; the token
  copy test failed on this PC after the PR 16 merge because git checks text files out with
  Windows line endings.
- **Real display, RTMW3D-x on the CPU, public photos (2026-12-07):** the compare view's images
  of the 4480x6720 photo appeared in 0.77 s; Copy image 0.38 s, Copy flipped image 0.55 s, three
  saves 0.75 s, the flipped copy for a drag 0.62 s (7.8 MB); the app then exited with code 0,
  left no `handover` folder and no worker process. The mirrored copy of that photo, 74.5 and not
  marked mirrored in 3.1, is explained by the compare view: the right person is scored, but
  RTMW3D-x reads the kneeling legs differently in the flipped photo (both shins "differs", 84° and
  78°) and the body as facing the camera at 11° instead of three-quarter at 31°.
- **3.4 Review: done.** Codex found six problems, five fixed with a test each that fails without
  its fix (by Sonnet):
  - a name clash for a new flipped copy deleted the existing file of that name;
  - closing during a save could cut it off and leave a half-written file in the chosen folder
    (close now waits up to 60 s);
  - Save flipped copy could save the flip of an older version of the reference;
  - a slow image copy started first could replace a later copy on the clipboard;
  - a note about one result could show on the next one.

  One was turned down: when a flip takes over 15 s, closing stops waiting for it, which leaves at
  most an unfinished file in the app's own `handover` folder that the next start deletes (a flip
  of a 30 MP photo takes about 3 s). Codex's re-check found two more, fixed with a test each: the
  ready flipped file and its reference's date were read in two steps, and a slow save or copy from
  the compare view could report under the next result (it now reports in the top bar). Two were
  turned down: a save to a folder that takes over 60 s can still be cut off at close (a local save
  takes under 1 s, a flipped 30 MP PNG about 3 s); and something copied in another app during the
  0.4 to 0.8 s of an image copy is replaced by the image.
- 3.2 and 3.3 went into one pull request with a commit each, instead of one each: they share the
  main window and the right-click menu, so they were joined and tested together.
- **Clear saved results and a limit on flipped copies: built (2026-12-07).** Your decisions: the
  clear deletes the analyses only, and the app keeps the 10 newest flipped copies.
  - Settings has "Clear saved results…" (disabled while an analysis runs). After a question it
    deletes every saved analysis, the people of every engine, and every thumbnail. Libraries,
    their folders and the file list stay, so Analyse builds the results again; no image file is
    touched. It takes the data folder lock, so it never runs during an analysis (the window or
    the command line): it then says so and changes nothing. Afterwards the database file is
    compacted (`VACUUM`), so the deleted poses cannot be read back from it; if another program
    is reading the database at that moment, the deletion still stands and only the compaction is
    skipped. A thumbnails folder that is a link or junction is not followed.
  - While the app runs, `handover\` keeps the 10 newest flipped copies: when an 11th is made, the
    oldest is deleted, and it is made again if it is dragged again.
  - Built by Sonnet (15 tests, each part shown to fail without its code). Changed while joining:
    a refused clear no longer empties the compare view, and the note says "1 saved analysis" and
    "1 thumbnail" in the singular.
  - Codex review: five findings, three fixed by Sonnet with a test each that fails without its fix:
    - a thumbnail that could not be deleted (Windows has it open) made the clear report an error
      after the analyses were already deleted, so the window kept showing results that were gone.
      The clear now always finishes, the window refreshes, and the note says how many thumbnails
      are left (analysing again replaces them);
    - a "database is locked" error from another program showed as a traceback, not a note;
    - Save flipped copy failed if the ready flipped copy was deleted (by the limit of 10) between
      finding it and opening it; it now flips the original instead.

    Turned down: the thumbnails folder swapped for a link in the instant between the check and the
    deletion (only another program with write access to the app's own folder could do that, and it
    could delete those files itself); a dragged flipped copy deleted by the limit during the drag
    (10 other flips would have to finish during one drag); and the clear not taking the lock when
    there is no database (then there is nothing to clear, and no analysis can run without one).
    Codex's re-check found that the new save test deleted the copy before the save started, which
    the old code already handled; it now deletes it in the instant before it is opened, and fails
    on the old code. Full suite: 864 passed, 1 skipped, exit code 0.

### Phase 4: package and release

| Task | Owner | Done when | Check |
| --- | --- | --- | --- |
| 4.1 Portable build | Sonnet | `build.ps1` produces a folder that starts by double-click | Orchestrator starts the built app and runs one search, after your yes for the GPU |
| 4.2 Setup step for the model | Sonnet | A setup script downloads the model once and checks the file is complete | Run on a clean copy |
| 4.3 README and notices | Antigravity | README explains setup and use with screenshots; `THIRD_PARTY_NOTICES.md` lists every model and library | Orchestrator reads both |
| 4.4 Review | Codex | Findings reported on the diff of 4.1 and 4.2 | Orchestrator verifies each finding |
| 4.5 Release | Orchestrator | PR merged, `main` pulled | CI green if any; repo state |

**Your decisions for phase 4 (2026-12-07):**

- **Packaging:** one PyInstaller folder with everything, PyTorch included, built from the packages
  already installed on this PC, so the build downloads nothing. This replaces the separate PyTorch
  environment sketched in section 14.
- **Layout:** `build.ps1` builds to `dist\RulZ Pose and Body Match\` in the repo (git-ignored).
  The model files live in a `models\` folder inside it, and a rebuild never deletes that folder.
- **Engines:** both. NLF on the RTX 4060 Ti is the default; RTMW3D-x on the CPU can be chosen in
  Settings.
- **Setup step:** a separate `Setup models.cmd` in the folder, run once. It lists each missing
  file with its source and size and asks before downloading, checks size and SHA-256, and unpacks
  the person detector. It can copy from an existing models folder instead (the repo's `models\`
  on this PC). The window names it when a model file is missing.

**Phase 4 progress (2026-12-07):**

- **4.1 and 4.2 built** by two Sonnet agents in parallel. The folder has two exes sharing one
  `_internal\`: `RulZ Pose and Body Match.exe` (the window) and `posematch.exe` (console: the engine
  worker, `setup-models`, `self-check`, and the command line). When frozen, the worker starts as
  `posematch.exe worker` and the models folder is the `models\` next to the exes; from the repo
  both stay as before. The engine ids are unchanged. The final build took 6.3 minutes; the folder
  is 3.07 GB without models (PyTorch's CUDA libraries are 2.5 GB of it). The setup step is
  `posematch\modelfiles.py`; the window's "engine could not be loaded" message names it.
- **4.4 review by Codex: 4 findings, 2 fixed, 1 partly, 1 turned down.**
  - Fixed: `build.ps1` left `CUDA_VISIBLE_DEVICES=-1` in the PowerShell window that ran it, so a
    later GPU program from that window saw no cards. It now puts the variable back, also on failure.
  - Fixed: the setup step overwrote and then deleted a detector zip that was already in the models
    folder. A correct zip there is now unpacked and kept; a download goes to a temporary file only.
  - Partly: redirects. Downloads now follow only https redirects. No host list: GitHub and Hugging
    Face redirect to CDN hosts that change, and every file is checked by size and SHA-256 anyway.
  - Turned down: links (junctions) inside the models folder pointing elsewhere. Planting one needs
    write access to the user's own folder, which already allows anything.
- **Found by the orchestrator:** the build ran from Git Bash and collected `libcrypto-3-x64.dll`
  and `libssl-3-x64.dll` from Git for Windows' folder on PATH, for Qt's OpenSSL TLS plugin, which
  the app never uses. The spec now drops anything from a `Program Files\Git` folder and that plugin.
  Also, `Setup models.cmd` now passes the setup's exit code through its closing `pause`.
- **4.3 README and notices** by Antigravity, with three screenshots made by the orchestrator with
  the test engine and drawn figures (`docs\images\`). Corrected after reading: two UI labels, and
  OpenSSL, which Python's license file does not cover.
- **Re-check before the merge (advisor and Codex):**
  - The windowed app started `nvidia-smi` without the no-window flag, so a double-clicked app would
    have flashed a console window when it listed the cards. Fixed, with a test.
  - The README showed options typed after `.\Setup models.cmd`, which fails in PowerShell because
    of the space in the name. It now shows `.\posematch.exe setup-models`.
  - Codex re-checked the fixes above and found them correct. It found two small setup issues:
    - Fixed: answering "no" said "Nothing was changed" even when a detector had just been unpacked
      from a zip already in the folder. It now says "Nothing was downloaded".
    - Kept on purpose, now written in the code: a leftover `.part` file from an interrupted
      earlier run is removed, because those files are never resumed.
- **Checks on the final build** (rebuilt with `build.ps1 -Test`):
  - The suite passed first (906 passed, 1 skipped); the build took 10.8 minutes.
  - The model files already in the folder were kept, and `CUDA_VISIBLE_DEVICES` was put back.
  - The self-check passed with all GPUs hidden: the libraries load, and a worker round trip goes
    through `posematch.exe worker`.
  - RTMW3D-x on the CPU through the built command line, on the files the setup step installed (no
    override): 13 of 13 public photos analysed in 15.3 s, and one search exited 0 with the
    query photo itself at 100.0.
  - Declining the download writes nothing and exits 1.
  - Earlier builds:
    - The window exe stayed running offscreen.
    - Setup on the clean folder with `--from` the repo's `models\`: three files copied and
      verified, source unchanged. `--check` exits 0, and 1 on an empty folder.
    - **Real download, with your yes:** all three files from their three hosts through the built
      `posematch.exe`, 1.01 GB in 41 s, each verified, with no `.part` or zip left. The scratch
      copy was deleted.
- **NLF on the RTX 4060 Ti, with your yes for that one job:** through the built `posematch.exe`
  with a scratch data folder, the 13 public photos were analysed in 60.8 s (model load 22.7 s) and
  one search took 29 s including its own model load. Two of the three allowed model loads were
  used.
- **Search in the window, with your yes (the third model load):**
  - The rebuilt `RulZ Pose and Body Match.exe` was started on the same scratch data, with NLF on
    the RTX 4060 Ti, and given `airman-performing-lunge.jpg` through Paste (a copied file path,
    so no file dialog opened).
  - The model loaded in about half a minute, and the badge showed "NLF · RTX 4060 Ti · loaded".
    The window found 2 people and matched the main one.
  - All 13 library photos were scored. First was the photo itself at 100, then physical-fitness
    61, 2cr-dragoon 61 and airman-murph 60. This is the same top order as the command line.
  - The engine worker ran only on the RTX 4060 Ti (bus 04:00.0), and nothing of the app ran on
    the RTX 5060 Ti.
  - Closing the window also ended the worker, and the card's memory went back down.
- **Still open:**
  - A true double-click start, which uses your real data folder, is yours to try.
  - Before the folder is given to anyone else:
    - NLF's noncommercial terms;
    - the person detector's terms;
    - the LGPL-3.0 and OpenSSL license texts, which are not in the folder's `licenses\` yet.

## 10. What "done" means for version 1

1. The chosen engine meets the pass bar in section 5 on your test set.
2. You drop an input image, pick an analysed library of about 2,000 references, and the sorted
   results appear in about 3 seconds when the model is already loaded.
3. First-time analysis shows progress, can be stopped and resumed, and skips unchanged files on
   later runs.
4. Mirrored matches are marked, can be switched off, and can be exported flipped.
5. The top pick reaches ComfyUI by drag, copy or save-to-folder.
6. Images with no person, too little visible body or read errors are listed in their own
   groups.
7. No reference file is changed, moved or deleted by the app.
8. The portable folder starts by double-click on this PC and the app uses the card you chose.

## 11. Open items that need you

1. **Test images for the bake-off.** About 10 inputs and 100 to 200 references as described in
   section 5, in a folder of your choice outside the repo, plus your best 5 per input.
2. **The design guide.** The link in your global instructions
   (`https://claude.ai/artifact/NTYLmthB61GWXEprzMB3md`) answered "not found" to the artifact
   tools in the planning session. It is needed before phase 3, not before. Either a link that
   opens, or a check that the guide still exists under that address. **Settled 2026-12-07:** the
   link still answers "not found"; you chose the local copy (see the phase 3 progress notes).
3. **App name.** The plan uses "RulZ Pose and Body Match", taken from the folder name. Say so if
   you want another.
4. **Approvals that will come up in phase 1:** the model downloads, the GPU runs, and, if SAM 3D
   Body is tested, accepting Meta's license on Hugging Face under your own account.
5. **May Claude sessions open your test images?** Opening one sends it to Anthropic as part of
   the conversation. If yes, the orchestrator can check the test set and look at wrong matches
   itself. If no, it works from file counts and numbers, and you describe what the report page
   shows.
6. **NLF's license: decided 2026-12-06.** Its model files are released "for noncommercial
   research use", and you said yes to testing NLF under those terms. The author has written (issue
   51 in the NLF repo) that what matters is that the use is not commercial, meaning not a sold
   product or service. This has to be looked at again before the app is given to anyone else.
   - **Downloaded 2026-12-06, with your yes:** one model file,
     `nlf_l_multi_0.3.2.patch6.torchscript`, 549,527,206 bytes, from the project's GitHub
     releases, into the git-ignored `models/nlf/` folder. Its checksum equals the one GitHub
     lists. Nothing was installed: PyTorch and torchvision were already on this PC.
   - **It cannot run on the CPU.** Tried on 2026-12-06 with the GPUs hidden. The person
     detector inside the file needs an NVIDIA card, and the pose network uses an operation that
     exists only for NVIDIA cards. Details in `docs/engine-notes.md`.
   - **Run once on the RTX 4060 Ti on 2026-12-06, with your yes for that one job.** One run of
     the three allowed, 83.4 seconds on the card, on the six public photos and their mirror
     images. Results in section 9, third run.
   - **Adapter built and run through the bake-off on 2026-12-06, with your yes for that job**
     (up to 6 runs of under 1 minute each on the RTX 4060 Ti, under 6 minutes together). Two
     runs were used, 86.7 seconds together. Results in section 9, fourth run.
   - **Run on the seven photos of the second public group on 2026-12-06, with your yes for that
     job** (one harness run over 21 images on the RTX 4060 Ti, stopped after 3 minutes at the
     latest). One run was used, 73.3 seconds. Results in section 9, fifth run.
   - **Still open, each needing a new yes:** a run of the five-pass variant, and any NLF run
     on your own photos. No yes so far covers them.
7. **The first real engine (RTMW3D-x): installed, three things still open.** With your yes of
   2026-12-06, `rtmlib` 0.0.16 went into the project's `.venv` (git-ignored, reuses the packages
   already on this PC) and the two model files went into the git-ignored `models/` folder: the
   pose model, 369,330,857 bytes, from `huggingface.co/Soykaf/RTMW3D-x`, and the person
   detector zip, 94,223,081 bytes, from `download.openmmlab.com`. Checksums are in
   `docs/engine-notes.md`. Still open:
   - **A GPU run on the RTX 4060 Ti**, to measure speed and VRAM and to run your test set. The
     adapter accepts only the CPU until you say yes to that run.
   - **Public full-body test photos: downloaded, and both engines have run on all thirteen.**
     With your yes of 2026-12-06, six public-domain photos from Wikimedia Commons (18,849,402
     bytes together) are in the git-ignored folder `testdata/public/`. They have no back view,
     no plain standing side view and no sitting pose. With a second yes the same day, seven
     more (49,720,937 bytes together) went into the same folder: a back view, a standing side
     view with a backpack, a standing view turned strongly to one side, a walking side view, a
     standing pose with both hands hidden behind the back, and two sitting poses. The results
     are in section 9, second to fifth run. Names, sources and checksums of all thirteen are in
     `docs/test-photos.md`. Still not covered: crossed arms with the whole body in the frame, a
     second back view, a sitting pose seen from behind, a lying pose and a photo with a known
     facing angle. Those have to come from your own test set or a later search.
   - **The terms of the person detector file** are still not confirmed. That has to be settled
     before the app is given to anyone else.

## 12. Risks

- **Front and back get confused.** This is the best-known failure of 3D pose models. The pass
  bar tests for it directly, and the app cross-checks with the face points: if both eyes and
  the nose are clearly visible, the person is not facing away.
- **The most accurate engine may be heavy.** SAM 3D Body needs PyTorch as released, which adds
  several GB and does not pack neatly into a portable folder. If it wins, it runs from its own
  Python environment beside the app. That is acceptable because the app is for this PC only,
  but the build is less tidy than a pure ONNX one.
- **GPU software on the RTX 5060 Ti.** Some GPU runtimes lagged behind the RTX 50-series. The
  default card is the RTX 4060 Ti, and support for both is tested in phase 1.
- **VRAM competition.** ComfyUI and your LLM tools can fill both cards. The app loads late,
  unloads early and reports a clear message when there is no room.
- **Your ranking and the arithmetic may disagree.** "Close pose" is a judgement. The sliders,
  the per-limb breakdown and the tuning step in phase 1 exist to bring the two together, and the
  pass bar is your own picks.
- **Unusual images.** Heavy occlusion, loose clothing, extreme crops and stylised or generated
  figures can defeat any model. Those images land in the "not enough body" group or score low
  with a low coverage figure, so they are visible, not silently wrong.

## 13. Later ideas (not in version 1)

- Head direction, hands and framing as optional score parts with their own sliders.
- Export the matched pose as an OpenPose-style skeleton image for ControlNet.
- Use the best-matching person in a multi-person reference instead of the most prominent one.
- Remember a person picked by hand in the compare view and use it in the list. In version 1 the
  pick is for the compare view only.
- Search with a pose taken from a saved skeleton instead of an image.
- A ComfyUI node that runs the same ranking inside a workflow.

## 14. Technical details (for the agents)

Optional reading. Everything needed to decide is in the sections above.

### Stack and layout

- Python 3.12, PySide6, numpy, OpenCV (headless), Pillow with pillow-heif, SQLite from the
  standard library, pytest and pytest-qt. GPU runtime depends on the engine: ONNX Runtime GPU
  for an ONNX engine, or a separate PyTorch environment for a PyTorch engine.
- Package `posematch/` with `engine/` (interface and the chosen engine), `scoring/`,
  `library/` (scan, cache, thumbnails), `ui/`, and `__main__.py` with `rank` and `index`
  commands. `tools/bakeoff/` holds the harness and report. `tests/` holds unit tests and the
  non-personal image set with a license note. `models/`, `dist/`, `build/` and `_local/` are
  git-ignored.
- Test command: `python -m pytest`. No test in the default run needs a GPU or a model file;
  engine tests that do are marked and skipped unless asked for.

### Engine interface and joint format

Fixed in task 1.0. The code in `posematch/contract.py` is the source of truth and
`docs/joint-format.md` explains it.

- `analyse(image, boxes=None) -> list[Person]`. A `Person` has 17 body joints in COCO order,
  each with a 3D position, a confidence and a 2D pixel position, plus a box and a detection
  score. Each engine's adapter maps its own output onto this record.
- 3D frame: +x image right, +y down, +z along the line of sight to the person. x, y and z share
  one unit; an adapter rescales depth when its engine reports it on another scale.
- Confidence means "evidence the joint is visible". An engine without per-joint confidence marks
  joints outside the image as not visible and declares that it has none.
- Passing `boxes` gives every engine the same people, so the bake-off compares pose engines, not
  person detectors.
- The engine reports an `engine_id` made of its name, model file hash, detector and mapping
  version.
- In the app, the engine runs in a worker process. The UI sends file paths and receives results,
  so the window never freezes, a model crash cannot take the window down, and VRAM is freed when
  the worker exits. Built in 2.1; the protocol and what the window must do are in
  `docs/worker.md`.

### Scoring

The full rules are in `docs/scoring.md`. In short:

- **Torso frame.** Up axis from mid-hip to mid-shoulder. Right axis from the shoulder line
  blended with the hip line, made perpendicular to up. Forward axis is the chest normal. When the
  hips are not visible in both people, the image's up direction stands in for the spine.
- **Facing.** The angle of the rotation that takes one torso frame to the other. The score falls
  from 100 at 0° to 0 at a cut-off angle (start at 120°, tune in 1.7).
- **Pose.** Ten limbs: upper arms, forearms, thighs, shins, neck-to-head, and the twist between
  the hip line and the shoulder line. Each limb's direction is expressed in the torso frame and
  scored from the angle between the two people (start: 100 at 0°, 0 at 90°). The pose score is
  the mean, weighted by the lowest confidence involved and a per-limb weight (head at half).
- **Total.** A weighted average of pose and facing, with a product rule also built in and
  evaluated in 1.7, because a product punishes a wrong facing harder.
- **Mirrored.** Negate x, swap left and right, score again. The mirrored result wins only when
  it is better by more than half a point.
- **Fallbacks are chosen for the pair.** Nose instead of ears, or shoulders only instead of
  shoulders and hips, is decided from what both people have, so both are measured the same way.
- **Coverage.** A limb counts when its joints are visible in both people. With fewer than 3
  limbs, or without both shoulders in both people, the pair goes to "Not enough body visible".
  A reference that shows less of the body is not marked down for it.
- **Front/back sanity check.** If the chest normal points away from the camera while nose and
  both eyes are clearly visible, the facing is marked uncertain and the result shows a warning.
  Swapped left and right joints show up as the same symptom. The check needs a confidence per
  joint. For an engine that gives none (NLF) it is not run, and that engine's results never
  carry the mark.
- **Unit tests on synthetic skeletons.** The thirteen properties listed at the end of
  `docs/scoring.md`.

### Library and cache

- Built in phase 2; `docs/library.md` is the specification. SQLite file `library.sqlite` in
  `%LOCALAPPDATA%\RulZ Pose and Body Match\` (WAL, foreign keys on, `meta` table with the schema
  version and the joint format version). Tables for libraries, sources, files, membership,
  engines, analyses (one per file and `engine_id`, with size, modified time and status) and
  people (joints as `<f4` blobs). Thumbnails as 320 px JPEG files in a sibling `thumbs` folder,
  named by a SHA-256 of file key, size and modified time.
- A file is re-analysed when size or modified time changes, when its last analysis was an
  engine error, or when there is no analysis for that `engine_id`.
- Writes are committed per image so a stop or crash loses at most the image in progress.
- Ranking reads the saved people read-only, stacks them into numpy arrays and scores them in
  one pass with `score_batch` and `facing_batch`, a second implementation of the scoring rules
  that the equivalence test keeps equal to `score_pair` and `facing_of` (`docs/scoring.md`
  section 13).

### GPU

- Cards are listed and chosen by name and PCI bus id. On this PC `nvidia-smi` index 0 is the
  RTX 5060 Ti and index 1 the RTX 4060 Ti, while torch's default order is the reverse.
- Default card: RTX 4060 Ti. Free VRAM is read before loading the model.
- Built for NLF in `posematch/gpu.py`: `find_card` takes a name, part of a name or a UUID;
  `use_only` sets `CUDA_VISIBLE_DEVICES` to the card's UUID when it is unset, refuses when it
  is set to anything else, and then requires the CUDA driver's own device list (read through
  `ctypes`, no context created) to be exactly that card. One process is tied to one card; a
  change of card needs a new process.

### Packaging

- PyInstaller one-folder build through `build.ps1` and a `.spec` file, like Person Sorter.
- Models are not committed. A setup script downloads them with a checksum check.
- ~~If the engine needs PyTorch, it lives in a separate environment folder created by the setup
  script, and only the worker process uses it.~~ Replaced on 2026-12-07 (phase 4 decisions):
  PyTorch is in the one PyInstaller folder. Two exes share it: the windowed app and a console
  `posematch.exe` that runs the engine worker, the setup step, a self-check and the command line.

## 15. Web search results from 2026-12-06 (not yet read in full)

These are the pages the search returned. The facts in section 5 come from the search summaries,
and the labels below follow those summaries. Task 1.2 reads each page and the license texts
before anything is decided.

- SAM 3D Body model card: https://huggingface.co/facebook/sam-3d-body-dinov3/blob/main/README.md
- SAM 3D Body paper: https://arxiv.org/abs/2602.15989
- Fast SAM 3D Body paper: https://arxiv.org/abs/2603.15603
- TensorRT build of SAM 3D Body (third party): https://huggingface.co/embedl/sam-3d-body
- rtmlib (RTMW3D through ONNX Runtime): https://github.com/Tau-J/rtmlib
- RTMW paper: https://arxiv.org/abs/2407.08634
- NLF paper: https://arxiv.org/abs/2407.07532
- PEAR paper: https://arxiv.org/abs/2601.22693
- MEBOW (body orientation, 2020): https://arxiv.org/abs/2011.13688
- ONNX Runtime install notes: https://onnxruntime.ai/docs/install/
- ONNX Runtime CUDA 13 build issue: https://github.com/microsoft/onnxruntime/issues/27944
