# Contracts between the engine and the dashboard

Version: `mqo/1`. Every JSON file below carries `"schema": "mqo/1"` and a `"kind"`.
The engine (Python) writes `report.json` and `verify.json` and reads `job.json` and
`recipe.json`. The dashboard (claude.ai Artifact) reads `report.json` and `verify.json`
and writes `job.json` and `recipe.json`. Both sides must accept unknown extra fields.

Format names used everywhere: `"bf16"`, `"int8_convrot"`, `"w6a8"`, `"nvfp4"`.
`bf16` means "leave at the model's original precision" (bf16/fp16/fp32 as stored).

`w6a8` stores 6-bit weights that run through ComfyUI's int8 multiply (about 0.78 bytes per weight; int8 about 1.0,
nvfp4 about 0.56). Like int8 it runs on RTX 20-series (compute capability 7.5) and newer. A layer allows it when
`in_features % 256 == 0`, `in_features <= 17408` and it has at least 64 rows. In a built file such a layer is
`weight` (int8, `[out, 3·in/4]`), `weight_s_rel` (fp8, `[out, in/32]`), `weight_s_channel` (fp32, `[out]`) and the
`comfy_quant` tag `{"format": "w6a8_int8", "group_size": 32, "convrot": true, "convrot_groupsize": 256}`.

## job.json (`kind: "job"`)

```json
{
  "schema": "mqo/1",
  "kind": "job",
  "name": "flux2-klein-9b-mix",
  "target": "local",                    // "local" | "vast" | "instance" (your own vast.ai instance, below)
  "model": { "source": "hf:black-forest-labs/FLUX.2-klein-9B/flux-2-klein-9b.safetensors" },
  "workflow": "workflows/flux2klein_calib.json",   // ComfyUI API-format workflow, path relative to job file
  "extra_files": [                      // other model files the workflow loads (text encoders, VAE, LoRAs)
    { "comfy_folder": "text_encoders", "name": "qwen3_8b.safetensors",
      "source": "hf:Comfy-Org/flux2-klein/split_files/text_encoders/qwen3_8b.safetensors" },
    { "comfy_folder": "vae", "name": "flux2-vae.safetensors", "source": "local" }
  ],
  "model_node": null,                   // optional: id of the workflow node that loads the diffusion model; null = auto-detect UNETLoader/CheckpointLoaderSimple
  "calibration": { "prompts": ["a red fox in snow", "..."], "seeds": [1, 2], "steps": 8,
                   "max_tokens_per_layer": 512, "timestep_samples": 4 },
  "measure": { "formats": ["int8_convrot", "w6a8", "nvfp4"], "benchmark": true, "bench_iters": 20 },
                                        // formats absent = int8_convrot and nvfp4 only
  "verify": { "enabled": true, "seeds": [11, 12, 13], "lpips": true,
              "references": ["int8_convrot"] },                    // optional, default []: see below
  "output": { "dir": "runs/flux2-klein-9b-mix",                       // results folder on this PC
              "model_dir": "C:/ai/ComfyUI/models/diffusion_models" },
  "local": { "comfy_root": "C:/ai/ComfyUI", "cuda_device": 1,       // torch index; 1 = RTX 5060 Ti here
             "max_ram_gb": 40, "min_free_ram_gb": 8 },           // optional RAM guard limits (GB): stop the run (exit 86)
                                                                  // above max_ram_gb used by mqo, or below min_free_ram_gb free.
                                                                  // Defaults: 70% of total RAM (90% of a cgroup cap); 8 GB or 10% of total, the smaller.
                                                                  // On Windows, a Linux path ("/home/...") in comfy_root, output.dir or
                                                                  // output.model_dir is an error.
  "vast": {
    "gpu_names": ["RTX 5090"], "min_vram_gb": 32, "max_dph": 1.20,  // $/hour cap for offer search
    "max_total_usd": 6.00,                                           // stop + destroy at this spend
    "min_ram_gb": 48, "exclude_countries": ["CN"],                   // host RAM; countries not to rent in
    "min_inet_down_mbps": 1000,                                      // slowest host download speed to accept
    "max_inet_per_gb": 0.01,                                         // traffic price limit; traffic is NOT in max_total_usd
    "disk_gb": 150, "image": null,                                   // null = engine default image
    "comfy_repo": "https://github.com/speedyrulz/ComfyUI", "comfy_ref": "master",
    "max_hours": 4,
    "label": "mqo-my-run-3f9c21d0"                                   // optional: the instance's exact label (mqo- and 1 to 80
                                                                     // letters, digits, . _ -); use each one once. Default:
                                                                     // mqo-<job name>-<random>
  }
}
```

`verify.references` lists formats (`"int8_convrot"`, `"w6a8"`, `"nvfp4"`; duplicates are dropped, anything else is
an error before any model loads). For each one `verify` also builds a reference model, in which every
quantizable layer that allows the format gets it and the others stay bf16, and renders it with the same
prompts and seeds. The file is `<model stem>_mqo_all_<format>.safetensors`, in the same folder as the mixed
model; it is reused while its `mqo_recipe_sha256` and `mqo_model_sha256` metadata match, and the run refuses
(before building or rendering) when that path is the mixed model or the source model, or when a file there was
not written by mqo. The extra disk is about the size of that model; the extra time is one more render set.
A vast.ai job with a `recipe` uploads that file and runs the same steps on the rental (since 0.5.1).

`verify.seed_floor` (bool, absent = `false`) and `verify.floor_seed_offset` (non-zero int, default `1000`): the
**different-seed floor**. The original model's render set also renders each verify prompt at
`seed + floor_seed_offset`, in the same loaded session (no extra model load), to `verify/<seed>_floor.png`
(a repeated seed follows the same naming rule as the other images), and scores it against the original image
of `seed`. That is what SSIM / LPIPS give for a completely different but valid image, so a mix's scores can be
read against it: close to 1.0 = the same picture; at or below the floor = as different as a new seed, which
says nothing about quality by itself. A floor seed equal to any verify seed, or an offset that is not a
non-zero int, is a `ValueError` before any model is built or loaded (`mqo.verify.validate_floor(job)`). The
original set's step time and VRAM then include the floor renders (same model, so the numbers do not move).

`measure.sensitivity`: the **model-output test** (optional; absent or `enabled: false` = off, old jobs unchanged):

```json
"measure": { "formats": ["int8_convrot", "w6a8", "nvfp4"], "benchmark": true, "bench_iters": 20,
             "sensitivity": { "enabled": true, "granularity": "group", "steps": 4, "runs": 1 } }
```

- `granularity`: `"group"` (default), `"linear"` or `"block"`. The *targets* it measures:
  - `group`: the layer's `block` plus the first module name after it, e.g. `blocks.5.attn` (= `attn.qkv_proj` +
    `attn.out_proj`), `blocks.5.mlp`, `double_blocks.0.img_attn`, `double_blocks.0.txt_mlp`,
    `single_blocks.3.linear1`. Image and text streams of flux-style blocks stay separate. A layer whose name
    does not start with `<block>.` is a target of its own.
  - `linear`: every layer alone. `block`: every layer of a `block` together.
- `steps`: sampled steps per run (int, 1..`calibration.steps`, default `min(4, calibration.steps)`), spread evenly
  over the run including the first and the last (step `round(i * (total - 1) / (steps - 1))`; 1 = the first step
  only; 4 of 8 = `[0, 2, 5, 7]`). `runs`: how many of the calibration (prompt, seed) runs, in order (int,
  1..number of calibration runs, default 1). The formats are the quantized ones of `measure.formats`. A block
  without `enabled` is on; `null` or `false` instead of the block is off. An unknown key or any invalid value is a
  `ValueError` before any download or model load. With `group` and `block`, a layer whose name does not start
  with `<block>.` (such as a `condition_proj` in block `other`) is a target of its own.
- Limits: the quantized weights are read from the model file, so a workflow that changes the weights (a LoRA, a
  model patch) has that difference counted too. Only the first sampling pass of the workflow is measured. A
  model whose Linear calls bypass the modules (ComfyUI's combined linears, a compiled model) shows those layers
  as `not_called`.
- It runs inside `calibrate`, after the capture runs and the optional timing run, with the models still loaded.
  At each sampled step, on the conditional pass only (when ComfyUI batches the conditional and unconditional
  passes into one call, only the conditional rows are compared), the reference is the raw `diffusion_model` output of the
  normal call (the `apply_model` output when that cannot be read, with a note); then, per target and format,
  the model is evaluated again on the same inputs with only that target's layers quantized (ComfyUI's real
  kernel when the GPU has it, else the emulation `measure` also uses). `rel_l2 = ||out - ref|| / ||ref||`,
  computed per output part (a model that packs several latents into one output, such as MiniMax H3's video and
  audio, is split with its `latent_shapes`) and averaged over the parts. The sampler always continues with the
  normal output, so the run itself is unchanged.
- Cost: `targets x formats x steps x runs` extra model evaluations (the dry-run shows the count), plus one
  noise-floor evaluation per sampled step and run.
- It can never lose a finished calibration: any failure (including the guard below) is caught, recorded as a
  note, and the report is written without model scores. A target whose layers were never called during the
  evaluation (for example layers ComfyUI runs once per sampling run, outside the steps) gets status
  `not_called` and no score, never 0. One target that changes the output by exactly 0 is a valid score of 0;
  if every target measured at the first sampled step changes it by exactly 0 in every format, the test stops
  (the quantized weights are not being used). An evaluation that gives a non-finite `rel_l2` (NaN, inf) counts
  as an error of that group and is not recorded. Every extra evaluation restores the torch random-number state
  (CPU, and CUDA of the input's device) afterwards, so a model that draws random numbers continues as without
  the test.
- Noise floor: at each sampled step the normal call is also repeated once with nothing quantized; its `rel_l2`
  against the reference is the run-to-run nondeterminism (`noise_floor`). It is not counted in `evaluations`.
- Output: `calibration/sensitivity.json` (`kind: "sensitivity"`, `complete: true | false`, plus the fields of
  the report's `sensitivity` block below, plus per-group `raw` values; a group not reached yet has status
  `pending`), rewritten after each sampled step. Every calibration first deletes an old file. `measure` merges only
  a complete file into `report.json`, and only when the job has `measure.sensitivity` on with the same
  settings (granularity, formats, sampled steps, runs); an incomplete, unreadable or malformed file, one the job
  does not ask for, or one made with other settings gives `sensitivity: null` and a note.

Model / file `source` grammar:
- `local` or an absolute/relative path: a file on this PC (`local` = look up `name` in the ComfyUI models folder).
- `hf:<owner>/<repo>/<path/in/repo>` with optional `@<revision>` after the repo: `hf:owner/repo@rev/path`.
- `hf-bucket:<owner>/<bucket>/<path/in/bucket>`: a file in a Hugging Face bucket (no revision). It is downloaded under
  a temporary name and renamed when complete; an existing file of another size is refused, not replaced. Needs `huggingface_hub` 1.5 or newer (the vast bootstrap upgrades it).
- `civitai:<modelVersionId>` or a `https://civitai.com/...` URL (`/models/<id>?modelVersionId=<v>` or `/api/download/models/<v>`).
  Its checksum is checked once and noted in `.cache/mqo` beside the file; it is read again when its size or date changes.

### Optional job keys: input images, builds, uploads

`custom_node_packs`: optional vast-only list of `{ "name": "PackName", "source":
"/absolute/path/PackName" }` objects. The source is a folder named `name` or a `.py`
file with that stem; names are unique ignoring case and use letters, digits, dots,
underscores and hyphens. Local jobs ignore this key and use `local.load_custom_nodes`.
Git-tracked files or registry `.tracking` entries are allowlisted, checked for secrets,
and limited to 400 MiB per pack and 800 MiB total. The secret check examines credential-named keys
with non-placeholder string values in nested JSON and configuration lines, and credential-shaped literals in Python and text files.
The remote job replaces source paths with archive paths. All vast jobs enable custom nodes,
matching the node availability check before downloads, even when no packs are sent.

`python -m mqo node-packs --comfy-root DIR --workflow FILE [--check]` loads ComfyUI nodes
on CPU and emits only this JSON object on stdout:

```json
{"schema":"mqo/1", "kind":"node-packs", "packs":[{"name":"PackName", "path":"/absolute/path/PackName", "method":"git", "files":1, "bytes":123, "classes":["NodeClass"], "problem":null, "modified":[]}], "missing":["MissingClass"], "builtin":17}
```

`method` is `git`, `tracking`, `file`, or null; `problem` is null or a sentence.
`modified` lists allowlisted Git files changed from HEAD; it is empty for other methods or if Git cannot determine the changes.
Packs and classes are sorted. `builtin` counts distinct built-in classes. Exit is 0,
or with `--check` 1 when a node type is missing (pack problems do not fail `--check`: they are about sending a
pack, and the rental checks its installed copies); invalid input exits 2.

`input_files`: `[{ "source": "refs/ref.png", "name": "ref.png" }]`. `source` is a path (relative to the job file or
absolute), `hf:` or `hf-bucket:`; `name` is a plain file name, unique in the list. The files are placed in
`<run dir>/comfy_input/` and ComfyUI's input directory is pointed there (only when the list is not empty), so a
`LoadImage` node finds them by `name`; the user's own `ComfyUI/input` is never written. A missing file fails before
any model is fetched. On vast, local files are uploaded with the other inputs.

`build`: after `measure`, build models from the measured report on the machine that runs the job:

```json
"build": { "targets": [ { "kind": "all", "format": "int8_convrot" },
                        { "kind": "vram_target", "target_gb": 18.5, "speed_weight": 0.25, "tag": "18p5gb" } ],
           "upload": "hf-bucket:owner/bucket[/prefix]" }
```

- `all` builds every quantizable layer in `format` (`<stem>_mqo_all_<format>.safetensors`); `vram_target` builds
  the mix from `mqo/optimize.py` for `target_gb` decimal GB (`<stem>_mqo_<tag>_mix.safetensors`, `tag` defaults to
  18.5 -> `18p5gb`; `speed_weight` 0..1, default 0.25). A mix that cannot reach its size is still built and marked
  `target_missed: true`. A `vram_target` may also set `metric` (`"auto"` default, `"layer"` or `"model"`, see the
  report's optimizer rules) and `allow_synthetic_nvfp4` (bool, default `false`). A bad kind, format, size, weight, duplicate output name or upload target is a `ValueError`
  before any model loads.
- Recipes are written to `<run dir>/recipes/`, models to `output.build_dir` (default `<run dir>/build`; on vast
  `/root/mqo-work/build`, deliberately outside `models/`, which `retrieve()` copies to the PC).
- With `upload`, each model is uploaded, its remote size is compared with the local size, and only then the local
  file is deleted. Nothing in the bucket is ever overwritten or deleted: an existing name stops the run before the
  calibration (and is checked again before each upload). The only delete is a `.mqo-write-check-<uuid>` file the run
  wrote itself, before the calibration, so a token without write access fails early. Each upload is tried 3 times;
  one failure does not lose the others, and the run fails at the end if any failed.
- `<run dir>/uploads.json`: `{"schema","kind":"uploads","bucket","prefix","files":[{"name","remote_path","bytes",
  "sha256","recipe","estimate","status"}]}` with `status` `built`, `uploaded` or `failed` (plus `error`,
  `target_missed`). It never holds a token.
- On vast, `build` requires `upload`, because built models are not copied back; a model whose upload fails is lost
  with the instance and must be rebuilt from `report.json`. The bucket checks above also run on this PC before
  anything is rented.
- A bucket may be public: check the bucket's visibility before uploading. Uploading sends `HF_TOKEN` to the rented
  host (it is in the instance's environment), so use a token limited to that bucket.

A failed or capped build or upload does not lose the measured report on vast: as soon as `results/report.json`
exists on the instance it is copied to the run folder (best effort, once; the final copy overwrites it). When the
remote job ends `failed`, one bounded best-effort copy (about 60 s each) fetches `report.json` (if not yet there),
`uploads.json` and the instance's `progress.log` (saved as `remote_progress.log`) before the instance is destroyed;
the destroy happens even if these copies fail. Cap, signal and API-error paths copy nothing.

`vast.fetch_calibration` (default `true`): when `false`, the instance's `results/calibration` folder is deleted just
before the results are copied, so the large capture files are not transferred (best effort).

Secrets never appear in any JSON file. They come from the environment, then a git-ignored `.env` in the project
root, then the files RulZ AI Tools Suite's launcher saves (`mqo/config.py` lists them): `VAST_API_KEY`, `HF_TOKEN`,
`CIVITAI_TOKEN`. A key set at one place wins, even when it is empty. A rental gets `HF_TOKEN` and `CIVITAI_TOKEN`
(with `vast.send_tokens`, default true) only when they come from the environment or `.env`: a token only the launcher
holds stays on this PC, the source check before renting runs without it, and `build.upload` is refused before renting
when that is the only Hugging Face token.

## Your own vast.ai instance: target `instance`

The job runs on an instance you already rent. Nothing on this path rents, stops or destroys a machine, and it only
reads from the vast.ai account. An unknown target is refused; it never falls back to `local`.

`job.vast.instance_id` (positive int, not a bool) names the instance. Also used from `job.vast`: `max_total_usd` and
`max_hours` (they stop the job, not the machine; both count from the job's start at the instance's price per hour),
`send_tokens`, `comfy_repo` and `comfy_ref`. The offer keys (`gpu_names`, `max_dph`, `disk_gb`, `image`, `label`, ...)
are ignored. `--force-local` works as for `vast`; `depth` and the other commands run on this PC.

Set by the app for the run:

- `MQO_NO_RENT=1`: nothing may rent. A run on your own instance still starts.
- `MQO_EXPECT_INSTANCE=<id>`: only a run on this instance may start; another target or id is refused.
- `MQO_OWN_STATE=<file>`: where the run records itself, written before the first write on the machine and updated
  after. Without it the file is `.mqo-<run_id>.own.json` in the run folder.

```json
{ "schema": "mqo/1", "kind": "own_run", "instance_id": 12345, "host": "ssh5.vast.ai", "port": 12345,
  "run_id": "0123abcd", "state": "active" }   // "ended" only once the job on the instance is known to have stopped
```

`python -m mqo own-stop --state <file>` makes one ssh attempt (90 s at most) to stop that run on the machine. Exit 0:
stopped, or already ended; exit 1: could not be confirmed. It never uses the vast.ai API or key. The run prints this
command once, when its folder on the machine is made (`To stop this job later, also when this program is gone: ...`): a
line for people, which nothing reads.

Log lines the app reads:

```
Your instance <id>: <gpu>, $<rate>/hour; estimate <hours> hours, $<cost> (limit $<limit>)
Run folder on your instance: /root/mqo-own/<run_id>
Remote run reached its time or spend limit
Your instance <id> was left running; it keeps costing money until you stop it on vast.ai
Could not confirm that the job on your instance <id> has stopped
```

On the machine everything is in `/root/mqo-own/<run_id>`; the instance's own `/root/ComfyUI`, `/root/mqo-venv` and
`/root/mqo-work` are not touched. One run at a time per instance; a supervisor there ends the job at its time limit
even when this PC is off. The run's folder is deleted only after all results are on this PC; after a failure it stays
and its path is printed.

Ctrl+Break and a closed console window stop the job like Ctrl+C. Once the job is complete on the machine, also when that
is only seen at the limit, copying its results is no longer bound by the job's limits: it ends after 24 hours, or when
nothing new arrived for 10 minutes (each folder is tried 3 times). An instance whose label starts with `mqo-` is a rental
of an optimizer job and is refused, by the engine and by the app, before anything is written or recorded.
`remote_run.json` holds the `run_id`, so that a run's cost is not taken from another run on the same instance.

In the app, such a job starts at once (it uses no local GPU) and there is one active job per instance. When the runner
ended without `"ended"` in the state file (**End at once**, or a crash), the app runs `own-stop` up to 3 times and
shows the answer on the job. The app's own destroy step refuses every instance a job has named as your own.
**Destroy** on the vast.ai page stays yours, and says when you picked that instance for a job.

After **End at once** on a rental, the app looks for that job's instance on the account and destroys it. It takes the id
only from the first `Vast instance <id> created (<label>)` line of the job's log, which comes before anything the machine
prints, and only while the account shows that id with that label and the label is one this job gives (`vast.label`, or
`mqo-<name>-` and 8 hex digits). Otherwise the instance is left alone and named in `cleanup.left` of the job's record.
Instances whose id is not in the log are found by such a label; one without a start time counts as started with the job.

## What a job is doing: `[mqo] step:` lines

Lines that start with `[mqo] step: ` say what a job is doing now. They are for people and for the app; no result depends
on them, and they may be missing. Every other line keeps its form (Model Merger reads several of those). Text from
outside in them (file names, what vast.ai says) has no control characters and never holds `[mqo`.

```
[mqo] step: to upload: <n> file(s), <bytes> bytes, about <hours> hours at 20 Mbit/s (a guess)
[mqo] step: waiting for the machine            rentals; again with ": <what vast.ai says>" when that changes
[mqo] step: connecting
[mqo] step: upload <n>/<m> <name> <done>/<size> bytes
[mqo] step: installing
[mqo] step: downloading model files            printed by the engine where the job runs, also on this PC
[mqo] step: testing                            the same
[mqo] step: testing <done>/<total> evaluations
[mqo] step: the machine answers; nothing new from the job for <n> minutes
[mqo] step: copying results
[mqo] step: copy <results|models> <done>/<size or ?> bytes
[mqo] step: deleting the machine               rentals
[mqo] step: the machine is deleted             rentals, once vast.ai confirmed it
```

- `upload` and `copy` come at most every 10 seconds per file or folder; an `upload` also at its start and end. On a
  rental the size so far is asked over an ssh connection of its own, which only reads and ends with the copy. For your
  own instance nothing is asked: what `scp` has read on this PC says how far it is.
- The end of the machine's log is read every 10 seconds; only lines that are new are printed, and the status word
  (`starting`, `running`, `complete`, `failed`) only when it changes. Of a progress bar only the last state is printed.
- The estimate in the `Offer` and `Your instance` lines goes by the size of the model when it is known before the start
  (a file on this PC, or the size Hugging Face or Civitai gives) and the workflow makes images: about twice what a run
  with a 26.28 GB model on an RTX 5090 took, scaled with the size, for a quarter of that size at least. For video
  workflows, unknown sizes and compare jobs it is the older, higher guess; a `recipe` or `build` keeps one hour for the
  setup. The upload time is never part of it, and never a reason to refuse a job: a `[mqo] warning:` line says when
  both together may not fit in the job's limits.

## Compare jobs: `compare` block, `compare.json`, `result.json`

A job with a `compare` block renders the same scenes with several diffusion models and compares them with the
first. It does no calibration or measuring and writes no `report.json`; `build` or `recipe` together with
`compare` is a `ValueError`. `job.model` is not needed (when present it must have the same source as `models[0]`).
The engine entry is `mqo/compare.py` (`validate_compare(job)` -> plan, `clip_count(plan)`; importable without torch).

```json
"compare": {
  "steps": 50, "seed": 11,
  "trial_steps": 2,                       // 0 or absent: no trial
  "repeat_baseline_scene": "fox",         // optional scene id: the baseline renders it a second time (noise floor)
  "floor_scene": "fox",                   // optional scene id: the baseline also renders it at floor_seed (different-seed floor)
  "floor_seed": 12,                       // optional int, default seed + 1, must differ from seed
  "lpips_every": 4,                       // LPIPS on every n-th frame (default 4); needs verify.lpips not false
  "models": [ { "tag": "bf16", "label": "Stock bf16", "source": "hf-bucket:owner/bucket/x.safetensors",
                "name": null, "sha256": "<64 hex, optional>", "required": true,
                "set": { "20": { "lora_name": "x.safetensors" } } } ],   // first = baseline, at least 2; set is optional
  "scenes": [ { "id": "fox", "prompt": "...", "set": { "4": { "image": "reference.png" } } } ]
}
```

- `floor_scene` / `floor_seed`: the **different-seed floor** for video. After its scenes and its repeat, the baseline
  renders `floor_scene` once more at `floor_seed`, in the same loaded session, as tag `<baseline tag>_floor`
  (folder `compare/<baseline tag>_floor/`), and that clip is measured against the baseline's clip of the same
  scene: what a completely different but valid take scores. `clip_count` counts it; the trial does not render it.
  An unknown scene id, a non-int seed or `floor_seed == seed` is a `ValueError` before anything downloads.
- `tag` and scene `id`: `[A-Za-z0-9_-]{1,40}`, unique ignoring case; `<baseline tag>_repeat` and `<baseline tag>_floor` are reserved. `required`
  defaults to `true`; the baseline is always required. `set` maps a node id to `{input: value}` and is applied to a
  copy of the workflow before the prompt, seed and steps are patched in; an unknown node id is an error before
  anything downloads. A model can have a `set` too: it applies to that model's renders only and wins over the scene's, so
  a model without some of its blocks can load the LoRA fitted to it (add that file to `extra_files`). Neither `set` can
  change the prompt, seed, step count or model file: those come from the job and are the same for every model. The
  workflow needs a `SaveVideo`, a `PreviewImage` (every frame, as PNG) and an audio save node; the files are found by
  extension. `examples/minimax-h3-ref2va/compare_workflow_api.json` is one.
- Run: validate; download every model and extra file (4 at a time); check every given `sha256` (a mismatch of a
  required model stops the run before rendering, an optional one is recorded as `failed` and skipped); trial (render
  scene 1 with `trial_steps` per model, full output and metric path, checks: frames exist, one size, not constant,
  audio non-empty and finite; a silent audio is only a note; the baseline failing stops at once, other required
  failures are reported together after every model was tried, an optional failure skips that model; trial clips
  are deleted, the `trial` section stays); then per model all scenes with `steps` (the baseline last renders the
  repeat scene, in the same loaded session). A model is released before the next loads. A candidate that fails is
  recorded and the rest continue; a baseline failure stops the run (`compare.json` status `failed`).
- Metrics of a clip against the baseline's clip of the same scene (frame count or size mismatch is recorded as
  `error`, not raised): `ssim` (`mean`, `min`, per-frame `frames` rounded to 4), `psnr.mean` (100 for identical),
  `lpips.mean`, `motion` and `sharpness` (`baseline`, `candidate`, `ratio`; motion = mean absolute difference of
  consecutive frames, sharpness = variance of a Laplacian), `audio` (`lsd_db` = log-spectral distance over
  512/1024/2048 STFTs on the mono mix with a -80 dB floor, `rms_ratio_db`, `duration_s`; or `error`).
- `<run dir>/compare.json` (`kind: "compare"`), rewritten atomically after each model:
  `{schema, kind, created, updated, comfy_commit, torch, gpu, settings: {steps, seed, trial_steps, lpips_every, scenes:
  [{id, prompt}]}, status: "running" | "complete" | "failed", error, models: [{tag, label, source, required, bytes,
  sha256_ok (true | false | null), status: "pending" | "done" | "failed", error, step_ms, peak_vram_bytes,
  sampling_vram, scenes: {<id>: {files: {video, audio, stills: [...]}, wall_s, metrics}}, mean: {ssim, lpips,
  psnr, lsd_db, rms_ratio_db, motion_ratio, sharpness_ratio}}], repeat: <the same shape for tag
  "<baseline>_repeat", or null>, floor: <the same shape for tag "<baseline>_floor", with its "seed", or null>, trial: {steps, scene, status, models: {<tag>: {status, error, seconds, step_ms,
  peak_vram_bytes, sampling_vram, notes}}} | null, notes: []}`. The baseline's `metrics` only hold its own
  `motion` and `sharpness`, and its `mean` is `{}`. File paths are relative to the run folder. `null` metric parts
  mean "not available" (LPIPS without the package, with a note). Errors read `<ExceptionType>: <message>`; no token
  is ever written.
- `<run dir>/compare/<tag>/` holds `<scene>.mp4`, `<scene>.flac`, `<scene>_f000.png` stills (first, middle and last
  frame) and `result.json` (`{schema, kind: "compare_result", ...}` the model's entry above), written last and
  atomically: a folder with `result.json` is complete (a failed model has one too, with its `error`). The baseline
  repeat has its own folder `compare/<baseline>_repeat/`. The full frames never go there: they live in a work
  folder (`output.work_dir` if given, an absolute path on the remote, else `<run dir>/comfy_tmp_compare`) that is
  removed when the run ends (only a folder the run created; inside an existing one only its own subfolder).
- On vast, `compare.json` and the result folders are copied back one model at a time; the large input and frame
  files stay on the instance.

## Block-removal test: `depth` block, `depth.json`

`python -m mqo depth job.json` measures how much a model's output changes when transformer blocks are skipped. The
entry is `mqo/depth.py` (`validate_config`, `run_depth`; importable without torch). `run` does not start it, and it
always runs on this PC, whatever `target` says. The job's `depth` block is optional: without one the defaults apply.

```json
"depth": {
  "steps": 4,                            // sampled steps per run, spread as for measure.sensitivity (default min(4, calibration.steps))
  "runs": 1,                             // calibration (prompt, seed) runs for the single blocks (default 1)
  "set_runs": 1,                         // runs for the sets; 0 = single blocks only (default 1)
  "max_drop": 16,                        // largest automatic set (default 16)
  "stacks": null,                        // null = every stack of the model, or a list such as ["single_blocks"]
  "protect": { "blocks": [0] },          // blocks no automatic set may contain (this is the default)
  "sets": [ { "name": "my-set", "drop": { "blocks": [6, 7, 8] } } ]   // extra sets to measure (default none)
}
```

- `enabled: false` turns the block off (the command then refuses). An unknown key or an invalid value is a
  `ValueError` before any download. Block numbers are checked against the model once it is loaded.
- A *stack* is a list of blocks directly in the diffusion model with one of the names in `mqo.blocks.STACK_NAMES`
  (`blocks`, `layers`, `double_blocks`, `single_blocks`, ...). Nested ones, such as H3's `token_refiner.blocks`, are
  not tested and not removed.
- Skipping a block means that it returns its input. At each sampled step, on the conditional pass, the model runs
  once more unchanged (the noise floor) and once per block or set; the sampler always continues with the normal
  output. ComfyUI's compiler, its CUDA graphs and Qwen-Image 2.1's prefix cache are off for these extra evaluations
  only.
- Phase 1 skips each block alone. Phase 2 skips the 2, 4, 6 ... `max_drop` lowest blocks of each ranking, then the
  named sets. It uses the calibration runs after those of phase 1; when there are too few it reuses the first ones,
  with a note. No automatic set empties a stack or takes a protected block; a named set may take a protected one.
- Rankings: per output part (`video` and `audio` for MiniMax H3) a block's `rel_l2` is divided by the mean over all
  blocks. `balanced` is the average of those numbers, `careful` the largest. With one output part only `balanced`
  sets are made.
- Only the job's model file is tested. A second diffusion model in the workflow is skipped, with a note.

`<run dir>/depth.json`, rewritten after each sampled step:

```json
{
  "schema": "mqo/1", "kind": "depth", "complete": true, "created": "...",
  "model": { "name": "...", "source": "..." },
  "stacks": { "blocks": 50 }, "parts": ["video", "audio"],
  "steps": [0, 2, 5, 7], "total_steps": 8,
  "runs": [ { "run": 0, "seed": 1, "prompt": "...", "phase": "singles" } ],
  "noise_floor": { "rel_l2": 0.001, "by_step": [], "by_part": [] },   // null when none was finite
  "eval_ms": 700.0,                       // median time of the unchanged extra evaluation
  "blocks": [ { "stack": "blocks", "index": 0, "rel_l2": 0.5, "by_step": [], "by_part": [],
                "balanced": 3.1, "careful": 3.4 } ],                  // null scores: never called, or every try failed
  "sets": [ { "names": ["balanced-2"], "size": 2, "drop": { "blocks": [7, 9] }, "rel_l2": 0.05,
              "by_step": [], "by_part": [], "eval_ms": 670.0, "speedup": 1.04 } ],
  "protected": { "blocks": [0] }, "evaluations": 850, "duration_s": 900.0, "notes": []
}
```

(The numbers only show the form.) `rel_l2` is as in `measure.sensitivity`. `speedup` is the unchanged model's time
divided by the set's, for one model evaluation, not for a whole render. After a failure the file has
`complete: false`, what was measured so far, and the error in `notes`.

## Pruned models and LoRAs: `mqo blocks`

`blocks prune` writes these safetensors metadata keys, next to the ones the source file had:

- `mqo_version`, `mqo_pruned_from_sha256` (SHA-256 of the source file).
- `mqo_block_map`: `{"<stack>": {"original": 50, "kept": [0, 1, 2, ...]}}`. `kept[i]` is the number the block now
  called `i` had in the original model. Pruning a pruned file composes the maps, so it always refers to the original.

`blocks prune` and `depth` refuse models that cannot lose blocks (`mqo.blocks.UNPRUNABLE`): those for which ComfyUI
expects a fixed number of blocks (Stable Diffusion 3, Mochi, ACE-Step, SeedVR2, HiDream, OmniGen2, ...) and those that
tie other layers to block numbers (Chroma, Fibo 2, Hunyuan-DiT, Wan VACE, S2V, Animate). The list follows ComfyUI's code
of 2026-12-28; a newer model of that kind would not be noticed, so load the smaller file and render with it before you
rely on it. The output is written as `<name>.<random>.partial`, checked, then renamed; an existing file is never
replaced. A run that is killed can leave the `.partial` file behind.

`blocks lora` reads `mqo_block_map` from the model given with `--model` and renumbers the LoRA's block keys. The LoRA
must be made for the original, unpruned model.

## report.json (`kind: "report"`)

```json
{
  "schema": "mqo/1", "kind": "report",
  "created": "2026-11-23T18:00:00Z",
  "job_name": "flux2-klein-9b-mix",
  "model": { "name": "flux-2-klein-9b.safetensors", "source": "hf:...", "sha256": "...",
             "arch": "flux2", "total_params": 9100000000, "orig_dtype": "bf16" },
  "run": { "target": "vast", "gpu": "NVIDIA GeForce RTX 5090", "compute_capability": "12.0",
           "torch": "2.15.0+cu132", "comfy_version": "0.45.0", "comfy_kitchen": "0.2.41",
           "duration_s": 1834, "cost_usd": 0.61 },
  "formats": ["bf16", "int8_convrot", "w6a8", "nvfp4"],
  "non_quantizable_bytes": 412000000,     // params that stay at original precision in every mix (norms, embeds, ...)
  "baseline_step_ms": 812.0,              // measured bf16 time per denoise step (null if not benchmarked)
  "baseline_offloaded_bytes": 0,          // bytes of the model that were NOT resident on the GPU while baseline_step_ms was timed
                                          // (max over the timed groups); null if unknown, or if baseline_step_ms is null
  "layers": [
    {
      "name": "double_blocks.0.img_attn.qkv",   // state-dict key prefix, without ".weight"
      "block": "double_blocks.0",               // grouping for the heatmap
      "kind": "attn_qkv",                       // attn_qkv | attn_out | mlp_in | mlp_out | mod | embed | other
      "shape": [9216, 3072],                    // [out_features, in_features]
      "params": 28311552,
      "calls_per_step": 1,
      "allowed": ["bf16", "int8_convrot", "w6a8", "nvfp4"],   // formats valid for this layer (shape limits etc.)
      "bytes": { "bf16": 56623104, "int8_convrot": 28320768, "w6a8": 22155264, "nvfp4": 15925248 },
      "error": {                                 // measured on captured activations; bf16 is 0
        "int8_convrot": { "rel_mse": 0.00041, "cosine": 0.99979 },
        "w6a8":         { "rel_mse": 0.0031,  "cosine": 0.99845 },
        "nvfp4":        { "rel_mse": 0.0123,  "cosine": 0.99381 }
      },
      "time_ms": { "bf16": 0.91, "int8_convrot": 0.55, "w6a8": 0.56, "nvfp4": 0.33 },  // per call at captured token count; null if not benchmarked
      "error_source": "captured",               // "captured" | "synthetic" (no captured input: measured on N(0,1) rows)
      "model_group": "double_blocks.0.img_attn", // only when the model-output test ran: this layer's target
      "model_status": "measured"                // "measured" | "not_called" | "failed"; only when the test ran
      // with the test, error[fmt] also holds "model_mse" for each tested format (bf16: 0), see below
    }
  ],
  "sensitivity": null,                      // the model-output test, or null / absent when it did not run
  "notes": ["..."]
}
```

`sensitivity` (from `measure.sensitivity`; null or absent when it did not run or did not complete):

```json
"sensitivity": {
  "granularity": "group", "formats": ["int8_convrot", "w6a8", "nvfp4"],
  "steps": [0, 2, 5, 7], "total_steps": 8,          // sampled step indices (0-based) and steps per run
  "runs": [ { "seed": 1, "prompt": "a red fox in snow" } ],
  "parts": ["output"],                              // or e.g. ["video", "audio"] for a packed output
  "output": "diffusion_model",                      // or "apply_model" (fallback, see notes)
  "real_kernel": { "int8_convrot": true, "w6a8": true, "nvfp4": true },
  "evaluations": 640, "duration_s": 912.4,
  "quantize_s": 41.2, "eval_s": 850.7,              // time spent quantizing weights / evaluating the model
  "noise_floor": { "rel_l2": 0.0004, "by_step": [0.0003, 0.0005, 0.0004, 0.0002] },  // unquantized repeat; null if never measured
  "groups": [
    { "name": "double_blocks.0.img_attn", "layers": ["double_blocks.0.img_attn.qkv", "double_blocks.0.img_attn.proj"],
      "status": "measured",                         // "measured" | "not_called" | "failed"
      "not_called_layers": [],                      // optional: layers of a measured group whose modules never ran
      "nvfp4": { "rel_l2": 0.041, "by_step": [0.052, 0.061, 0.033, 0.009], "by_part": [0.041] },
      "int8_convrot": { "rel_l2": 0.012, "by_step": [0.014, 0.016, 0.011, 0.003], "by_part": [0.012] } }
  ],
  "notes": []
}
```

- A group's `<fmt>.rel_l2` is the root mean square over all sampled (step, run) pairs of the per-evaluation
  `rel_l2` (itself the mean over `parts`); `by_step` is the mean over runs per sampled step; `by_part` the root
  mean square over (step, run) per part. A group that is not `measured` has no format entries.
- Per layer, `error[fmt].model_mse = group rel_l2[fmt]² x share`, where `share` is the layer's `error[fmt].rel_mse`
  divided by the sum over its group's layers that ran (equal shares when that sum is 0). So the `model_mse` of a
  group's layers add up to its `rel_l2²`. `error.bf16.model_mse` is 0 for every layer of a measured group. Layers
  of a group that is not `measured`, and layers in a measured group's `not_called_layers` (they get `model_status:
  "not_called"`), have no `model_mse`. Scores keep 6 significant digits. No field holds NaN or Infinity: a
  non-finite value is dropped or written as null. `noise_floor.rel_l2` uses the same root mean square; a group
  score near it is within the model's own run-to-run variation.
- A group is `failed` when its evaluation raised (one failing target never stops the others; a note says why) or
  when no format is allowed by all its layers. A layer ComfyUI recognises the model by (see the optimizer rules) does
  not count here: its group is tested in nvfp4 with that layer left as it is, and the nvfp4 score is shared by the
  other layers. w6a8 is tested with the layers of a group that allow it; the others are left as they are and get no
  w6a8 score (when none allows it, the group has no w6a8 entry). `report.json` always has the `sensitivity` key (null when the test
  did not run or did not complete).

Optimizer rules (the dashboard and `mqo/optimize.py` follow the same ones; RulZ Model Merger's
`quantOptimizer.ts` is a third port with `w6a8` since Merger 0.38.0; its error budget always ranks by `rel_mse`, and it
has no switch for made-up inputs):
- **Score** (`metric`): `"layer"` uses `error[fmt].rel_mse`, `"model"` uses `error[fmt].model_mse`; `"auto"` means
  `model` when any layer has a `model_mse`, else `layer`. Under `model`, a layer is only moved to `w6a8` or `nvfp4`
  when that format and its starting format have a `model_mse` (else it keeps its starting format; pins still work).
  The two scores have different units, so an error budget and the int8 protection threshold belong to one score.
- **Made-up inputs**: a layer with `error_source: "synthetic"` is never moved to `w6a8` or `nvfp4` by the optimizer
  unless `allow_synthetic_nvfp4` is true (the name is from before `w6a8`); a pin still can.
- **Layers ComfyUI recognises the model by** are never `w6a8` or `nvfp4`, not even with a pin. ComfyUI reads the width
  of a few layers to tell which model a file is, and `nvfp4` stores the width halved, `w6a8` at three quarters: SD /
  SDXL `label_emb.0.0` and `input_blocks.N.1.transformer_blocks.0.attn2.to_k` (diffusers names:
  `down_blocks.N.attentions.N.transformer_blocks.0.attn2.to_k`), where ComfyUI refuses the whole file, and CogVideoX
  `blocks.0.norm1.linear`, where it sets the model up wrong. Names may have a prefix such as
  `model.diffusion_model.`. `allowed` leaves both formats out for them (int8 keeps the width and stays), and they are
  taken out of a report that lists them when it is read; a list that would become empty stays as it is. The names are in
  `mqo/width_layers.py`; the dashboard's `WIDTH_LAYERS` and RulZ Model Merger's `quantOptimizer.ts` hold the same list.

**The mix search.** All numbers are IEEE doubles; sums start at 0 and run in report layer order.

- *Start* format `S` of a layer: `int8_convrot` if allowed, else `bf16`, else the first allowed. In error-budget mode a
  layer whose int8 error is above the protection threshold starts at `bf16` and does not move.
- *Targets*: `w6a8`, then `nvfp4`, each when allowed, not `S`, and `saved(f) = bytes(S) − bytes(f) > 0` (missing bytes
  count as 0). `w6a8` also needs a finite `bytes.w6a8` and a finite value of the active score: missing data must not
  make it look free. The made-up-input and model-score rules above then apply.
- Per target, `err(f) = max(0, E(f) − E(S))` and `time(f) = calls · (t[S] − t[f])`. A layer is *missing* timing when
  `t[S]` or `t[f]` of any of its targets is not a finite number; its `time(f)` are then all 0.
- *Totals* over the layers with a target add each layer's largest `saved`, `err` and (when not missing) `|time|`.
  `w` is `speed_weight` clamped to 0..0.9, and 0 when any layer is missing or the time total is 0.
- **VRAM target.** `cost(f) = err(f)` when `w = 0`, else `(1−w)·err(f)/errTotal − w·time(f)/timeTotal`. A layer's
  *path* is one step `S → f`, or two, `S → w6a8 → nvfp4`, when both are targets, `saved(w6a8) < saved(nvfp4)` and
  `cost(w6a8)/saved(w6a8) < (cost(nvfp4) − cost(w6a8)) / (bytes(w6a8) − bytes(nvfp4))` (the lower convex hull).
  Off the hull it is `S → nvfp4`; when `w6a8` is not larger than `nvfp4`, the cheaper one (tie: nvfp4). A second
  step saves and costs the difference. Steps sort by `cost/saved` (with `w > 0`: cost ≤ 0 first, by cost), stably from
  (layer order, step order). While the size is above the target, the first step in that list whose earlier step is
  taken is taken. With `w > 0`, then, repeatedly, the most costly (`cost > 0`) last step of a layer that can be undone
  with the size still within the target is undone.
- If a path holds `w6a8`, the search also runs with one step `S → nvfp4` per layer that has `nvfp4` as a target (same
  `w`, totals and costs). Its result is used when it reaches the target and either the first does not, or the sum of
  the costs of the final formats is no larger. So a `w6a8` mix never scores worse than the nvfp4-only search under the same costs.
- **Error budget** (dashboard only). The benefit `ben(f)` is `saved(f)` when `w = 0`, else
  `(1−w)·saved(f)/savedTotal + w·time(f)/timeTotal`; targets with `ben ≤ 0` are dropped. The path is `S → w6a8 → nvfp4`
  when `err(w6a8) < err(nvfp4)`, `ben(w6a8) < ben(nvfp4)` and the first step's `ben/err` is higher than the second's;
  else the one of the two with the higher `ben/err` (tie: nvfp4). Steps sort by `ben/err` descending and each is taken,
  in that order and after its earlier step, if the total error stays within the budget; a step that does not fit is
  dropped with the one after it. The same check without `w6a8` is made, and wins when its summed benefit is at least as large.

A report without `w6a8` gives the same mix as before the format existed.

Rules the dashboard relies on:
- `layers` holds every Linear the engine can quantize, in model order.
- `bytes`, `error` and `time_ms` have an entry for every format in `allowed` (bf16 error = 0).
- No number is NaN or infinite. A format that gave such values for a layer is left out of that layer's `allowed`; a layer
  whose captured inputs or weights hold them has `allowed: ["bf16"]`. `notes` names these layers.
- `baseline_offloaded_bytes` above zero means part of the model was not resident on the GPU when it was read
  after each timed model call, so `baseline_step_ms` probably includes moving weights between RAM and VRAM. A
  mix that fits in VRAM then probably runs faster than the step-time formula below says (the estimate is
  probably pessimistic). It is null if any timed group could not be read. The engine adds a note to `notes` when the
  offloaded part is more than 1% of the model. Older reports and calibration files lack the field: treat a
  missing value as null.
- When every calibration group is a capture group (`timestep_samples >= steps`), the engine takes
  `baseline_step_ms` from one extra timing run without activation capture (only with `measure.benchmark`).
  If that run fails, `baseline_step_ms` is null and a note says so.
- Estimated mix totals: size = `non_quantizable_bytes + Σ bytes[fmt]`;
  step time = `baseline_step_ms − Σ calls_per_step·(time_ms.bf16 − time_ms[fmt])`;
  quality estimate = `Σ rel_mse[fmt]` (lower is better; a ranking aid, verify is the truth); with the model
  score, `Σ model_mse[fmt]`, whose square root is a rough relative change of the model output (it assumes the
  layers' errors are independent; again a ranking aid).

## recipe.json (`kind: "recipe"`)

```json
{
  "schema": "mqo/1", "kind": "recipe",
  "report_sha256": "...",                 // sha256 of the report.json bytes it was made from (optional)
  "model": { "name": "flux-2-klein-9b.safetensors", "sha256": "..." },
  "mode": "error_budget",                 // "error_budget" | "vram_target" | "manual"
  "params": { "budget": 0.08 },           // or { "target_bytes": 6500000000 }; may also carry "speed_weight"
                                          // (0..1, how much the dashboard's ranking favoured layer time over the
                                          // size/error ranking; informational, the engine ignores it),
                                          // "metric" ("layer" | "model"; absent = "layer"; "budget" is in its units)
                                          // and "allow_synthetic_nvfp4" (bool; absent = false). Informational too.
  "default_format": "int8_convrot",       // for any quantizable layer not listed below
  "layers": { "double_blocks.0.img_attn.qkv": "nvfp4", "final_layer.linear": "bf16" },
  "output_name": "flux-2-klein-9b_mqo_mix.safetensors",
  "estimate": { "bytes": 6420000000, "step_ms": 498.0, "sum_rel_mse": 0.079 }   // plus "sum_model_mse" when
}                                                                                // params.metric is "model"
```

The engine refuses a recipe whose `model.sha256` differs from the model it is building from
(or is missing, unless `build --allow-unverified`), and refuses a format not in that layer's
`allowed` list. A recipe that names `w6a8` or `nvfp4` for layers ComfyUI recognises the model by (as ones made before
0.4.1 can) is refused with a message that lists them: make it again from its report. The dashboard always writes `default_format: "bf16"` and lists every layer it
quantizes, so layers that are not in `report.layers` stay at original precision, as its size
estimate assumes.

For that check the whole model is read. `build --sha-cache FILE` keeps its checksum in a small JSON file, so the next
build of the same, unchanged model does not read it again; with `--report` and without this option the
`model.sha256.json` beside the report is used when it is there.

## verify.json (`kind: "verify"`)

```json
{
  "schema": "mqo/1", "kind": "verify",
  "recipe": { "output_name": "...", "mode": "error_budget" },
  "model_bytes": 6420000000,                // the mixed model file
  "original_bytes": 18200000000,            // the original model file (absent in old files)
  "speed": {
    "baseline_step_ms": 812.0, "mixed_step_ms": 505.0,
    "peak_vram_bytes": { "bf16": 22800000000, "mixed": 14900000000 },   // whole workflow, text encoder included
    "sampling_vram": { "bf16": { "peak_bytes": 22800000000, "working_bytes": 2300000000, "weights_bytes": 17100000000,
                                 "diffusion_bytes": 19400000000, "model_bytes": 18200000000, "offloaded_bytes": 0 },
                       "mixed": null }                              // null per side on the CPU / when nothing was measured
  },
  "samples": [
    { "seed": 11, "prompt": "...", "baseline": "verify/11_bf16.png", "mixed": "verify/11_mix.png",
      "ssim": 0.962, "lpips": 0.041 }
  ],
  "mean": { "ssim": 0.958, "lpips": 0.046 },
  "references": [                           // [] when job.verify.references is empty; absent in old files
    { "format": "int8_convrot", "output_name": "flux-2-klein-9b_mqo_all_int8_convrot.safetensors",
      "model_bytes": 9480000000, "layers": { "int8_convrot": 224, "bf16": 8 },
      "step_ms": 560.0, "peak_vram_bytes": 17600000000, "sampling_vram": { "...": "as above" },
      "samples": [ { "seed": 11, "prompt": "...", "image": "verify/11_int8_convrot.png", "ssim": 0.981, "lpips": 0.021 } ],
      "mean": { "ssim": 0.977, "lpips": 0.026 } }          // ssim / lpips are against the original image
  ],
  "floor": {                                // null (or absent in old files) when verify.seed_floor is off
    "seed_offset": 1000,
    "samples": [ { "seed": 11, "floor_seed": 1011, "prompt": "...", "image": "verify/11_floor.png",
                   "ssim": 0.712, "lpips": 0.431 } ],        // the original at floor_seed vs the original at seed
    "mean": { "ssim": 0.712, "lpips": 0.431 }
  },
  "notes": []
}
```

`peak_vram_bytes` is the true whole-workflow peak (`torch.cuda.max_memory_allocated`, `null` on the CPU), so a
large text encoder can hide the diffusion model saving. `sampling_vram` measures only the model evaluations
(`apply_model`), with everything on the GPU at that moment included: per evaluation, `peak_bytes` is the
allocation peak inside it, `working_bytes` is that peak minus what was allocated when it started (activations
and temporaries, without whatever else stayed resident), `weights_bytes` is the diffusion model patcher
`loaded_size()`, and `diffusion_bytes = loaded_size + working_bytes` is the headline figure; each number is the
maximum over the evaluations. `model_bytes` is the patcher `model_size()` and `offloaded_bytes` is
`model_size - loaded_size` (never negative). If any evaluation patcher reading failed, `weights_bytes`,
`diffusion_bytes`, `model_bytes` and `offloaded_bytes` are `null` for that set (a known zero must not hide an
unknown); `peak_bytes` and `working_bytes` stay. The sizes count the weights as ComfyUI loaded them: quantized
layers at their stored size, unquantized layers in the compute dtype (bf16 on a bf16-capable card, fp32 on the
CPU), so they follow the file size on a GPU but not on the CPU. When `offloaded_bytes` is above 1 % of
`model_bytes` a note says that part of that model streamed from RAM, so its sampling VRAM is not what holding
it fully would need and its step time includes the streaming.

`lpips` may be `null` when the `lpips` package is not installed. Image paths are relative to
the run folder; the dashboard loads them as files the user picks alongside `verify.json`.
