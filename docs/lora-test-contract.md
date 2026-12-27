# LoRA tests: the contract

How a LoRA test is described, run, saved and reached from another computer. `rulztrainer/loratest.py` (the run),
`rulztrainer/loratest_export.py` (the files a test exports), the WebUI's Test LoRAs tab and `scripts/vast/rulz_agent.py`
(the instance side) all follow it. Scope and reasons: `lora-tester-scope.md`.

## 1. Words

- **test**: one comparison, kept in `output/_tests/<test_id>/`. `test_id` = `t` + UTC `YYYYMMDD-HHMMSS` + `-` + 4
  lowercase hex characters (e.g. `t20261122-153012-a3f9`). Only `[a-z0-9-]`, at most 64
  characters, the first a letter or a digit; anything else is refused.
- **contestant**: one LoRA file from one run (or a soup made in this test). Each has an `id` (`c1`, `c2`, ...; a soup
  `s1`, `s2`, ...), a `label` shown in the grid, and the run's config.
- **cell**: one picture: (prompt index, seed, contestant id, strength).
- **strength**: the LoRA's multiplier while rendering (`lora.set_multiplier` on the Renderer's own `injected` dict only,
  never the sampling LoRAs). 1.0 is exactly the probes' render. Files are never rewritten.

## 2. The spec: `output/_tests/<test_id>/spec.json`

Written once by whoever starts the test (the tab, or `rulz_agent.py test-start`), never changed afterwards. UTF-8,
keys as below; unknown keys are kept and ignored.

```json
{
  "version": 1,
  "test_id": "t20261122-153012-a3f9",
  "name": "Elena: best vs final",
  "created": "2026-11-22T15:30:12Z",
  "contestants": [
    {"id": "c1", "label": "elena_v3 best", "lora": "output/elena_v3/elena_v3_best.safetensors",
     "config": "output/elena_v3/config.yaml", "run_id": "elena_v3-20261120-101500"},
    {"id": "c2", "label": "elena_v3 final", "lora": "output/elena_v3/elena_v3.safetensors",
     "config": "output/elena_v3/config.yaml", "run_id": "elena_v3-20261120-101500"}
  ],
  "soups": [
    {"id": "s1", "label": "soup c1+c2", "of": ["c1", "c2"], "weights": null}
  ],
  "prompts": ["a photo of elena, headshot, ...", "a photo of elena, full body, ..."],
  "prompt_kinds": ["face", "body"],
  "seeds": [1, 2],
  "strengths": [0.8, 1.0, 1.2],
  "render": {"width": null, "height": null, "steps": null, "cfg": null, "negative": null},
  "scoring": {"face_refs": null, "body_refs": null, "from_contestant": "c1"},
  "devices": ["cuda:0"]
}
```

- `lora` and `config` paths: relative to the install folder (the folder holding `webui.py`), or absolute. A relative
  path must not climb out of it (`..`).
- `run_id`: the Previous Runs record it came from, or `null`.
- `contestants[].scale_dir` (optional): the run folder whose `likeness.jsonl` is the scale, when the config file is not
  in it (a race configuration's settings, written beside the tests). Left out: the config's own folder.
- `soups[].weights`: `null` = equal weights; else one number per `of` entry. A soup's `of` names only file contestants
  (no soup of soups) of the same base model.
- `prompt_kinds[i]`: `"face"`, `"body"` or `"both"`: which likeness score the picture gets (as `score_folders.py`'s
  kinds). Same length as `prompts`.
- `render`: `null` fields take the first contestant's sample settings (its config's sample size, steps, guidance,
  negative). One set for the whole test, never per contestant.
- `scoring`: `face_refs` / `body_refs` lists override; `null` takes them from `from_contestant`'s config
  (`face_refs`, `body_refs`). No references at all: the test still renders and the scores are `null`.
- `devices`: the GPUs to render on (`cuda:N`); two or more use `renderpool.RenderPool`.
- `without_once` (optional, `true`): strength 0 is the base model without any LoRA, the same picture for every
  contestant, so only the first contestant renders it (the cell count and `status.json`'s `total` drop to match). A
  workflow's `lora-test` step writes it (`rulztrainer/jobs_test.py`), and so does the tab's **Also render without the
  LoRA** (ticked for a new test), which also adds strength 0 to `strengths` when it is not listed.
- `auto` (optional, `true`): the WebUI's automatic test of a run that ended wrote this spec (`rulztrainer/autotest.py`).
  A marker only: the engine keeps it and does nothing with it, and no Pick is recorded for such a test. Which tests wait
  and which are watched is in `output/_autotests.json` (`{"pending", "watching", "last", "seen"}`), not here: an entry
  gets its `test_id` before the test folder is made, so a WebUI that dies in between finds the test again. While an entry
  is pending the training queue waits, as it does for a live test.
- `companions` (optional, the form's **Also load**): `[{"path", "strength"}]`, at most 4, other LoRAs on at a fixed
  strength in every picture, strength 0 included. `path` as `lora` above, `strength` 0..2. Refused before any GPU work:
  a missing or unreadable file, not `.safetensors`, a file listed twice or also a contestant, an OFT / BOFT / combined /
  DoRA or GLoRA file (the loader of extras would leave out their rotation or scale), and two or more `devices` (the
  pool's workers only take the tested LoRA's state). This PC only: the tab and the routes (`lt_remote_precheck`) and
  `rulz_remote.py test-start` refuse it for an instance, where the files would not be found.

**Refusals before any GPU work** (the run writes `status.json` with `state: "refused"` and a `reason`, exit status 1):

- a missing LoRA or config file (named);
- contestants whose configs differ in base model (`model_arch`, `model_source`, `model_path`, `transformer_file`,
  `transformer_quant`, `model_file_quant`, `sample_model_path`, `sample_model_quant`, `network_type`, `dora`; a
  DeLoRA, PSOFT or HRA run's file counts as a plain LoRA);
- contestants with different `merge_loras`, or a merged LoRA whose file is not on this machine;
- a soup of different base models;
- empty `prompts`, `seeds` or `strengths`;
- a strength outside 0..2;
- more than 2000 cells;
- a bad `test_id`.

## 3. Running: `python -m rulztrainer.loratest run <test_dir>`

- Runs from the install folder. One process per test; it owns the GPUs in `devices` until it ends.
- Order: refusals → cook soups (`soup.make_soup`, saved as `<test_dir>/soups/<id>.safetensors`) → cache the prompts'
  text embeds (`prepare_prompts`: the Renderer has no text encoder and reads each prompt and the negative from the
  text cache; missing ones are encoded with the first contestant's config, then the encoder is unloaded) → load the
  Renderer (`renderhelper.load_renderer` with the first contestant's config) → for each contestant: put its file in
  the Renderer's slots (plain LoRA / LoKr files and soups as a state built from the file, which `mirror_lora` copies
  in and resizes where the rank differs; OFT / DoRA through `lora.load_lora_weights`; layers a file lacks are zeroed),
  then for each strength: `set_multiplier`, render every prompt x seed → score every picture → measure framing, clarity
  and copies of training photos (section 4) → write `results.json` → `state: "done"`.
  - The slots come from the first config's `lora_targets` / `lora_blocks`, and a file can hold more: a fine-tune continued
    with fewer of them (`finetune_resume`) keeps the first run's layers. A layer without a slot gets one
    (`Renderer.add_layers`), in this process and in the pool workers. Layers the model does not have are left out, and
    `status.json`'s `notes` says how many of how many; a pool worker refuses such a state, so the test fails with that
    sentence.
  - With two or more devices the strength is folded into each layer's scale in the state sent to the pool workers
    (plain LoRA, LoKr and LoHa only), and a STOP waits for the round (one contestant at one strength) in hand.
- Companions: right after the Renderer is loaded, each file is checked (`arch.check_lora_file`) and attached with
  `lora.attach_extra_lora` (with the architecture's key rename and converter), as turbo and sample LoRAs are, then
  `set_extras_enabled(True)`. `set_multiplier` and the contestants' files never touch them. A file the model refuses,
  or one that matches no layer, ends the test `refused` with the file's name; nothing is rendered. A file that matches
  only part, has entries of a kind the loader cannot apply, or is also the run's turbo or sample LoRA warns: the text is
  in the log, `status.json`'s `notes` and `results.json`. The attach is a method of the one-GPU runner; a runner without
  it refuses the test, so companions are never dropped silently.
- More refusals (before any GPU work), beyond section 2's:
  - contestants whose configs differ in LoRA layout (`lora_targets`, `lora_blocks`, `lora_rank`, `lokr_factor`,
    `oft_block_size`, `boft_stages`);
  - a duplicate seed, or two strengths equal at two decimals (their pictures would overwrite each other);
  - a soup with a kohya (`lora_unet_*`), GLoRA, OFT, BOFT, combined-kind or DoRA ingredient, or of runs whose config
    has `dora`;
  - two or more devices with a kohya file (kohya files load on one device only, through `lora.load_lora_weights` after
    the slots are restored to the config's rank);
  - a config with `probe_frames` above 1 (clip models: a test renders single pictures only);
  - two or more devices with a GLoRA, OFT, BOFT, combined-kind or DoRA config.
- A note, not a refusal: a file that records other merged LoRAs than the ones this test renders on is named in the notes.
- The `"run"` scale (section 4) also needs the `likeness.jsonl` of `from_contestant`'s run next to that contestant's
  config (or in its `scale_dir`), readable (`core.job_scale`), with its recorded face model, body score and gold recognizer matching the
  config (`face_gold: auto` follows the recorded one); otherwise the scale is `"references"` with a note, never a failure.
- Two or more devices also need every contestant and soup to cover the same layers (the workers keep their previous
  weights in a layer a state lacks), else the test is refused (`state: "refused"`, found after the soups are cooked,
  before any GPU work).
  - `dora` is one of the base-model keys compared. A STOP that arrives during the last batch still ends the test as
    stopped. Scores are aggregated and ranked at full precision; only the written numbers are rounded (two decimals).
- Pictures: `<test_dir>/images/<contestant_id>/s<strength>_p<prompt_index>_seed<seed>.png`, strength written with two
  decimals (`s1.00`).
- Stop: a file named `STOP` in `<test_dir>`; the run finishes the picture in hand, scores what it has, writes
  `results.json` with `"complete": false` and ends `state: "stopped"`.
- `run <test_dir> --keep-done` (a workflow's Resume): every picture is also listed in `<test_dir>/done_cells.json`
  (`{"version", "cells": [{"contestant", "strength", "prompt", "seed", "image", "sha256"}]}`, `sha256` the
  contestant's file) as soon as it is made, and a second run of the same folder renders only what is missing: a
  picture of an earlier run counts when it is listed there or in `results.json`, its image is still there and its
  contestant's file has the same SHA-256, and the companions of that run (their SHA-256 and strengths, listed in both
  files) are the same as now. Both files say `"model_files_fetched": true` since 5.30.1: when the settings leave a
  model file or a sampling LoRA to a download, pictures of a file without it do not count (they were made without the
  run's `turbo_lora: auto`).
  - A run that renders removes first (keep or not) a `results.json` or `done_cells.json` made with other companions, so
    that pictures it overwrites are never taken for that run's.
  - Every picture is scored again. Nothing left to render: no model is loaded. A leftover `STOP` must be removed
    before the second run. Without the flag a run renders everything, as before.
- Other commands: `python -m rulztrainer.loratest new --spec <file>` (validates, creates the folder, prints the
  `test_id`; `spec.json`'s `test_id` is filled when missing) and `python -m rulztrainer.loratest list` (one JSON line per
  test folder: id, name, state, created).

### `status.json` (rewritten atomically, `atomic.py`, at least every 5 s while running)

```json
{"state": "rendering", "test_id": "...", "pid": 1234, "started": "...", "updated": "...",
 "done": 37, "total": 96, "current": "c2 at 1.20, prompt 1, seed 2", "eta_s": 410,
 "reason": null, "error": null}
```

`state`: `queued` (folder made, not started) → `refused` | `loading` → `rendering` → `scoring` → `done` | `stopped` |
`failed` (`error`: the last lines of the traceback). A `pid` that no longer runs while the state is not final means it
died: readers show it as failed.

## 4. Results: `<test_dir>/results.json`

```json
{
  "version": 1, "test_id": "...", "complete": true, "scale": "run" ,
  "scale_note": null,
  "contestants": [{"id": "c1", "label": "...", "lora": "...", "sha256": "...", "kind": "file"},
                  {"id": "s1", "label": "...", "lora": "soups/s1.safetensors", "sha256": "...", "kind": "soup",
                   "of": ["c1", "c2"], "weights": [0.5, 0.5]}],
  "cells": [{"contestant": "c1", "strength": 1.0, "prompt": 0, "seed": 1,
             "image": "images/c1/s1.00_p0_seed1.png",
             "face": 61.2, "body": 55.0, "gold": 58.4, "combined": 59.3}],
  "columns": [{"contestant": "c1", "strength": 1.0, "face": 60.1, "body": 54.2, "gold": 57.9, "combined": 58.3,
               "n": 4}],
  "best_strength": {"c1": 1.0, "s1": 0.8},
  "winner": {"contestant": "c1", "strength": 1.0, "combined": 58.3},
  "render": {"width": 1024, "height": 1024, "steps": 25, "cfg": 3.5, "seconds": 812.4, "gpus": ["RTX 5060 Ti"]}
}
```

- Scores are the trainer's normalized likeness numbers (0-100, `null` when not scored). `combined` = the trainer's
  face / body weighting (`likeness.combine`).
- `scale`: `"run"` when every contestant's run shares `face_model`, `body_score` and gold face and the references come
  from that run's config (the run's own scale); else `"references"` (the references' own scale) and `scale_note` says
  why. Scores on the two scales are not comparable.
- `columns`: means over a column's scored cells; `n` = how many. `best_strength`: per contestant, the strength with the
  highest column `combined`; `winner`: the highest column `combined` overall. Ties: the lower strength, then the earlier
  contestant.

A test with companions also has `companions`, in the spec's order; without them the key is absent:

```json
"companions": [{"name": "detail.safetensors", "sha256": "...", "strength": 0.6,
                "matched": 190, "missed": 4, "unread": 0, "warning": "Partial match: ..."}]
```

`matched`: modules of the model the file was added to; `missed`: entries of the file no module took; `unread`: keys of
kinds the loader cannot apply; `warning`: `null` when there is nothing to say. The file's name only, never its folder.

### The extra measures and the suggestion (`rulztrainer/testmeasures.py`)

Added keys; `version` stays 1, and `winner` and `best_strength` keep their meaning. A test of an older Trainer has none
of them: readers show and export it as before. Each measure runs on its own after the scoring and never fails a test.

```json
{
  "cells":   [{"clarity": 41.3, "frame": "upper", "kept": true, "copy": 0.31, "copy_of": "photo_07.jpg"}],
  "columns": [{"clarity": 40.1, "soft": false, "framing": {"kept": 7, "counted": 8, "base_miss": 0},
               "copy": 0.42, "copied": 0, "copy_limit": 0.5}],
  "measures": {"clarity": {"ok": true, "note": null}, "framing": {"ok": true, "note": null},
               "copy": {"ok": true, "note": null, "limit": 0.5, "baseline": 0.31}},
  "suggested": {"contestant": "c1", "strength": 0.8, "why": "Framing kept 7 of 8, not soft, no copies.",
                "not_checked": []}
}
```

(Each cell and column keeps the keys shown above it in this section.) A value that was not measured is `null`; a
measure that did not run has `ok: false` and says why in `note`.

- **Framing** (`promptcheck.py`): only prompts that name a framing count. `frame` is `headshot`, `upper`, `full` or
  `null`, read from the scorer's face boxes and body pose inside the scoring loop, while the face model is loaded; no
  face reference, no framing. With a strength 0 column it is the reference, as step 0 is for the training probes: a
  picture counts only when the same prompt and seed kept its framing without the LoRA (`base_miss` counts those it did
  not). Without one, pictures are judged against the prompt alone and `note` says so. `kept` is `null` for a picture
  left out.
- **Clarity** (`clarity.py`): `soft` compares the complete columns above strength 0 only (below 0.7 of the crispest);
  `null` for strength 0, a part-rendered column and a column with nothing to compare with.
- **Copies** (`copycheck.py`, SSCD, a 99 MB download to `models/sscd/` the first time): `copy` is each picture's closest
  training photo of its own run's dataset folders (a soup: its ingredients'). The limit is
  `copy_limit(copy_max, baseline)`, `baseline` being how alike the training photos are among themselves, as in
  training. `limit` / `baseline` in `measures.copy` are `null` when LoRAs have different ones (`copy_limit` on each
  column). Not run when the run's `copy_check` is `off`, or when its dataset folders are not on the machine (a test of
  copied LoRA files on an instance).
- **`suggested`** (advice; the thresholds are not yet checked against many real tests): among the complete, scored
  columns above strength 0 that beat the best strength 0 column (when there is one), keep at least 75% of the counted
  framings, are not `soft` and have no `copied` picture, the highest `combined`; of those within 2.0 points of it, the
  lowest strength. A measure that did not run holds nothing back and is listed in `not_checked`. With nothing to
  suggest, `contestant` and `strength` are `null` and `why` says so ("No save made the pictures more alike than the
  model without a LoRA."; a stopped test says so instead, naming only the finished columns).

### Picks: `output/_tests/picks.json` (this PC)

The strength a column was picked at, for the ComfyUI info card (`rulztrainer/comfycard.py`). Written when the tested
file is downloaded or copied to ComfyUI after a Pick (the new UI's `POST /tests/{where}/{id}/pick/{cid}`, the classic
tab's Pick button). One object keyed by the tested file's SHA-256 from `results.json`:

```json
{"<sha256>": {"strength": 0.8, "companions": [{"name": "...", "strength": 0.5}], "folder": "<the test's folder>",
              "contestant": "c1", "preview": "images/c1/...png", "test_id": "...", "at": 1760000000.0,
              "sampling": {"steps": 20, "cfg": 3.5, "turbo_lora": "..."}}}
```

`preview` is the column's highest `combined` picture. `sampling` is there for a test of this PC only: what the test
rendered with. An instance's test (or one whose first config cannot be read) has `"render": {"steps", "cfg"}` instead,
which replace the picked run's own steps and CFG in the card. Strength 0 is never stored. Written atomically; the newest 5000 are kept. An instance's test is picked
into this PC's file.

## 5. Exports (`rulztrainer/loratest_export.py`, into `<test_dir>/export/`)

Read only `spec.json`, `results.json` and the pictures; need no GPU and no model.

- `grid.jpg`: rows = prompt x seed, columns = contestant x strength, a header row with labels and strengths, each
  cell's combined score under it, the winner's column outlined, a left gutter naming each row
  (`p<index> <kind>, seed <seed>`).
  - Pictures scaled to a cell size (default 256 px).
  - A grid larger than 8 x 8 cells is split into pages of at most 8 columns and 8 rows, each with its own header and
    gutter, written as `grid_01.jpg`, `grid_02.jpg`, ... instead (earlier `grid*.jpg` files are removed first). A
    cell's `image` must resolve inside the test folder, else it is drawn as missing.
- `scores.xlsx`: sheet `Cells` (one row per cell), sheet `Columns` (one row per column, winner bold), sheet `Test`
  (the spec's settings).
- With the extra measures (section 4): `grid.jpg` headers add the framing count, `soft` and `copy`, and cells their
  marks; `Cells` adds Clarity, Framing, Framing kept, Copy score and Closest photo; `Columns` adds Framing kept,
  Clarity, Soft, Copy score, Copies and Suggested; `Test` adds the suggestion and the measures' notes; the PDF table
  adds Framing, Clarity and Copy and the first page the suggestion; strength 0 is labelled "No LoRA". A test without
  them exports as before.
- A winner at strength 0 is named "no LoRA (strength 0)" in the `Test` sheet and on the PDF's first page, never as a
  LoRA; "No save scored higher." is added only when the test is complete.
- With companions: `grid.jpg` adds a band under the grid listing them, `Test` adds `also_load.N` rows and a note, the
  PDF's first page lists them with the note, and strength 0 is named "No tested LoRA" (a winner there: "no tested LoRA
  (strength 0)").
- `report.pdf`: first page the winner and the column table, then the grid, in `runreport.py`'s style.

## 6. On a vast.ai instance (`scripts/vast/rulz_agent.py`)

The PC never starts processes on the instance directly; it pipes `rulz_agent.py` over ssh as for every other call.

| Command | Does | Prints (JSON) |
| --- | --- | --- |
| `test-start` (spec JSON on stdin) | refuses when any training job is running (its GPU use cannot be known safely) or another test is running; the same test again answers its state; else writes the folder (via `loratest new`) and starts `loratest run` detached (`nohup`, own process group), logs to `<test_dir>/run.log` | `{"test_id": ..., "state": "queued"}` |
| `test-status [<test_id>]` | `status.json` of one test, or of all (newest first) | the status, or `{"tests": [...]}` |
| `test-stop <test_id>` | writes `STOP` | `{"test_id": ..., "stopping": true}` |
| `files --tests <test_id>` | lists `output/_tests/<test_id>/` for `rulz_remote.py pull`, as the existing `files` listing does | as `files` |

Paths in a spec sent to an instance are relative to the instance's install; the PC builds them from the instance's own
job folders (`rulz_agent.py jobs` / `files`), never from the PC's download copies. `rulz_remote.py` gets matching
`test-start --spec <file>`, `test-status`, `test-stop` and `pull --tests <test_id>` (downloads into the Fleet download
folder under `<instance id>/_tests/<test_id>/`).
