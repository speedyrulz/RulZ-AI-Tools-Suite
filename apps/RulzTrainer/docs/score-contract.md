# Scoring command contract v1: `python -m rulztrainer.scorecli`

RulZ Render starts this command to score the pictures of a LoRA test. A change that RulZ Render would notice raises
`contract` (CONTRACT in `rulztrainer/scorecli.py`, SCORE_CONTRACT in RulZ Render's `src/shared/likeness.ts`).

Run with cwd = the Trainer's folder, its own venv python. CPU only: the module sets CUDA_VISIBLE_DEVICES=-1 before
any import that could load torch/onnxruntime, and lowers its own priority (psutil BELOW_NORMAL / nice 10).

    python -m rulztrainer.scorecli check [--watch-stdin]
    python -m rulztrainer.scorecli download [--watch-stdin]
    python -m rulztrainer.scorecli score --request REQ.json --out RESULT.json [--watch-stdin]

Optional for all: `--models-dir DIR` (default <trainer folder>/models).

**Output.** At start the module keeps a private copy of the original stdout and points fd 1 at stderr, so library
prints cannot mix in. Its own lines go to the private copy, UTF-8, one JSON object per line, each with the prefix
`@rulz-score `. Event types:

    {"event":"check","contract":1,"version":"4.117.0","models":{"face":{"present":true,"mb":300},"secondFace":{"present":false,"mb":460},"body":{"present":true,"mb":N}}}
    {"event":"progress","step":"Reading the reference photos","done":3,"total":8}   (done/total optional)
    {"event":"error","code":"bad-request|missing-models|no-references|download|failed","message":"one plain sentence"}
    {"event":"done"}

Exit 0 = done, 2 = an error event was printed, 3 = stdin closed. `--watch-stdin`: a daemon thread ends the process
with exit code 3 when stdin closes, so the command dies with the app that started it. On Windows it polls the pipe and
never waits in a read: a blocked read would stall every library load while the app holds the pipe open.

`check` must be quick (no torch, no model load). Model files it looks for: face = ~/.insightface/models/buffalo_l/*.onnx;
secondFace = <models-dir>/adaface/<adaface.LOCAL_NAME>; body = <models-dir> pose .task
AND facebook/dinov2-base in the Hugging Face cache (honours HF_HOME / HF_HUB_CACHE), checked with local_files_only.

`score` NEVER downloads anything. HF_HUB_OFFLINE=1 is not enough: ensure_insightface_pack, adaface.ensure_weights and
ensure_mediapipe_pose fetch by plain URL. So it checks the same files itself BEFORE building any scorer: face or body
missing is `missing-models`; second face missing means gold="off", secondFace false and a note, not an error. A file
that vanishes after that check is `missing-models` too.

A reference photo that cannot be opened is left out, with a note. `download` fetches whatever `check` reports missing,
with the Trainer's own ensure_* functions and their hashes.

**Request**

    {"contract":1,
     "faceReferences":["C:\\...file or folder"], "bodyReferences":["..."], "maxReferences":24, "secondFace":true,
     "images":[{"id":"0","path":"C:\\...png","group":"0","baseline":false}]}

Folders are expanded with facesim.expand_refs; more than maxReferences are sampled evenly over the list (first and
last included). images 1..400. `group` = any string.

**Result** (written to a temp file beside --out, then os.replace)

    {"contract":1,"version":"4.117.0","secondFace":true,"zeroPoint":"baseline"|"default",
     "references":{"faceFound":62,"faceGiven":24,"faceUsed":23,"bodyFound":62,"bodyGiven":24,"bodyUsed":11},
     "weights":{"face":0.7,"body":0.3},
     "scale":{"face":[lo,hi],"secondFace":[lo,hi]|null,"body":[lo,hi]|null},
     "signature":"sha1 hex","notes":["..."],
     "images":[{"id":"0","face":71.2,"secondFace":66.0,"body":80.1,"overall":73.9,"overallSecond":70.2,"faces":1,"faceNote":""}],
     "groups":[{"group":"0","pictures":6,"face":..,"secondFace":..,"body":..,"overall":..,"overallSecond":..,"min":..,"max":..,"withFace":5}]}

Scores are 0..100 on the normalized scale, null when not measurable. Everything that decides a score is
comfyui/rulztrainer_likeness/core.py (build_references, score_rows, build_scale, apply_scale, summarize) with the
appearance body score on "cpu", gold "adaface", default weights.

Baseline images are the scale's baseline_rows. zeroPoint is "baseline" only when baseline images gave the face floor
(or the body floor when there are no usable face references). `groups` = core.summarize over the group's images that
are not baseline, or over all of them when the whole group is baseline.

`signature` = sha1 over contract, trainer scorer identity (face pack, gold name or none, body model id), the scale
numbers, and the (resolved path, size, mtime_ns) of the references used.

**Combined score: made here, nowhere else.** overall / overallSecond are core's combined scores (core.FACE_WEIGHT /
BODY_WEIGHT; overallSecond with the gold face in charge), with ONE deliberate difference from core.combine: when the
request gave usable face references and a picture (or a group's average) has no face score, its overall is null, never
the body score alone. A LoRA that breaks the face must not win on its body. overallSecond likewise follows the gold
face, null when secondFace is false. min / max = the group's lowest and highest non-null image overall.
faceNote: "" | "no face" | the scorer's own reason (row["face_skipped"]).
