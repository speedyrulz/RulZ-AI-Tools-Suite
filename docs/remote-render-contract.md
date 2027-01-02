# Remote render: the contract

Feature: while a RulZ AI Trainer run trains on a vast.ai instance (Linux), the user's Windows PC renders that run's
samples and likeness probes on a local GPU with the trainer's own render code. Probe pictures go back to the instance,
which scores them and acts (best saves, stop, lr_ratio, face_bias, Keel on_probe) up to one probe interval late, the
same contract as the existing `probe_async` (rulztrainer/probeworker.py).

Training on the instance must NEVER stall on or lose a round because of the PC; best saves must write exactly the
weights that were scored.

App root: `apps/RulzTrainer/` (paths below relative to it). Protocol version constant: `PROTOCOL = 1`.

## 1. Shared module `rulztrainer/remoterender.py` (the instance's round bookkeeping; the PC imports its helpers)
It holds these shared pieces (used by both sides, so their names and behaviour are fixed here):
- `PROTOCOL = 1`
- `RENDER_SOURCES`: a list of package-relative source files that determine render output (at least `probeworker.py`,
  `remoterender.py`, `lora.py`, `quant.py`, `attention.py`, `int8_attention.py`, the sampling functions' modules, and
  the files of the family's own folder, `rulztrainer/<folder>/`, looked up at call time in `FAMILY_DIRS` and
  `FAMILY_EXTRA_DIRS`).
  - `render_hash(family) -> str`: sha256 over those files' bytes with `\r\n` normalised to `\n` (Windows checkouts are
    CRLF), first 16 hex chars.
- `recipe_hash(cfg_dict, files) -> str`: sha256 over the render-relevant cfg fields (sampling model, quant, turbo /
  sample LoRA identity and strengths, lora shape: rank, alpha, targets, blocks, network_type, factor, oft, dora,
  attention backend, `sample_int8_attention` (H3 Image), int8/nvfp4 matmul flags, sample/probe sizes, steps, cfg, shift) plus each file's (name, size).
- `job_to_dict(RenderJob, job_dir) -> dict` / `job_from_dict(d, base_dir) -> RenderJob`: out_path stored as a path
  relative to job_dir with forward slashes; on the PC it is rebased under the helper's own work folder.
- Path layout helpers (below) and `atomic_rename(src, dst) -> bool` (False when src is gone / dst exists).

## 2. Folder layout on the instance: `<job_dir>/remote_render/`
- `run.json`: written by the trainer at run start after clearing the whole `remote_render/` folder (a resume or a
  crashed run leaves nothing a helper could render into a dead run): `{protocol, run_token (uuid4 hex), job,
  family, render_hash, recipe_hash, created}`.
- `prepare/prepare.json`: written once at run start: `{protocol, run_token, recipe_hash, render_hash, family, cfg
  (resolved TrainConfig.to_dict()), files: {cfg_field: {path, name, size, repo, file}} (repo/file = the Comfy-Org/HF
  provenance from comfy_files.planned_downloads when the file was downloaded, else null), negatives: {"sample": text,
  "probe": text, ...}, embeds: {prompt_text: "embeds/<sha1>.safetensors"}}`.
  - `prepare/embeds/*.safetensors`: copies of the text-embed cache file of every sample prompt, probe prompt and
    negative (`text_cache_path(cfg, prompt)`), so the PC needs no text encoder. Sent once per run, not per round.
  - A kind without a key in `negatives` has no texts there and is never handed out (samples when `sample_every` is 0:
    the rounds that *Sample now* asks for then render on the instance).
- `prepare/ready.json` (written by the PC via the bridge): `{run_token, recipe_hash, render_hash, host, gpu, vram_gb,
  load_seconds, kinds: ["sample","probe"] or ["sample"], time}`; or `prepare/not_ready.json`:
  `{run_token, reason, time}`.
  - The PC answers not_ready for a `cfg` whose `max_token_length` is not a whole number of 1 or more (it is part of the
    embeds' file names here), and writes no embed outside its own work folder.
  - The trainer delegates nothing until ready.json matches its run_token, recipe_hash and render_hash.
  - A ready.json that matches wins over a stale not_ready.json left by an earlier attempt (the helper retries a failed
    preparation, and the trainer ignores not_ready.json once a matching ready.json exists).
  - `kinds` is ["sample"] when the user set a local sampling-model override (probes must render the run's own recipe
    on both sides, so an override applies to samples only).
- `helper.json`: heartbeat, rewritten only when a helper frame arrives (not by a bridge timer, so a sleeping PC
  goes stale): `{run_token, host, gpu, time}`. Fresh = `time` within 30 s of the instance clock (the bridge writes
  the instance's own `time.time()`, never the PC's clock).
- Rounds: the trainer writes `rounds/.tmp-<seq>/` then renames it to `rounds/<seq:06d>_<kind>_<step>/`.
  - Contents: `round.json` `{protocol, run_token, seq, kind ("probe"|"sample"), step, negative_kind, jobs: [job
    dicts], deadline_s}` and `lora.safetensors` (the exact state rendered: for probes the EMA-averaged
    `lora_mod.lora_state(injected)` taken inside `_averaged()`, same as `_probe_async_start`).
  - Despite its name the file holds `torch.save` bytes of that state dict, not the safetensors format (it is the
    payload `Renderer.render` takes; read it with `remoterender.state_from_bytes`). The name is kept for the
    contract's sake.
- State moves are atomic renames between sibling folders (same filesystem), and **whichever rename succeeds wins**:
  - PC claims: `rounds/X` -> `claimed/X` (fails = trainer took it back: skip).
  - PC finishes: uploads images into `claimed/X/out/` (out names = the jobs' out_path relative names; a clip's
    extra files keep their names), writes `claimed/X/done.json` `{seconds, files:[relative names], host, gpu}`,
    then renames `claimed/X` -> `done/X`.
  - PC fails: writes `claimed/X/error.json` `{error, traceback}` then renames `claimed/X` -> `failed/X`.
  - Trainer takes back (deadline or stale heartbeat): renames `rounds/X` or `claimed/X` -> `abandoned/X`, then
    renders that round itself. If that rename fails because the PC's `done/X` rename won, take `done/X` instead.
  - Trainer takes a finished round: reads `done/X`, moves `out/*` to the jobs' real out_paths itself (clip files
    before the still, as `_render_round` in trainer.py does), then deletes `done/X`. The bridge never
    writes to out_paths.

## 3. Trainer behaviour (instance)
- Config: `remote_render: auto|off` (default auto; without a helper it does nothing).
  - Same exclusions as probe_async: race, fine-tune, multi_gpu != off. Also not with `merge_loras` (a helper has no
    copy of the merged LoRAs), and not when neither samples nor probes are due while training.
  - Per-person likeness probes always render on the instance; samples of such a run may still go to the helper.
  - ProbeProcess (probe_async) and remote are exclusive for probes at any moment: one pending probe slot across
    backends (controller.update needs step order).
- Step 0 always renders on the instance (deterministic floors, body strangers; gives the per-kind render time used
  for deadlines).
- Delegation is allowed only while ready.json matches and helper.json is fresh.
  - Deadline per round: `max(90, 3 x instance's own measured render seconds per picture of that kind x the round's
    picture count)`, so a round with more pictures gets proportionally longer; first round after ready gets 2x that.
  - Probe rounds (delegated and shadow) get until about the next probe instead (3.39.1,
    `RemoteRenderer.probe_deadline`): the larger of that rule (doubling included) and 1.5 x the wall seconds between
    the two most recent probe steps (`note_probe_step`, called at every probe step from step 0).
  - At the next probe step a delegated probe still out is not waited for: it is taken back at once and rendered on the
    instance from the same weights, a counted miss. The end-of-training take waits at most the old rule's seconds.
  - Sample rounds keep the old rule. (A PC GPU ~4x slower than the instance behind a slow link needed ~4 min for a
    round the old rule gave 117 s.)
  - A round that waits while the helper renders another one gets its time from its claim, at most 2x its deadline from
    when it was handed out (`RemoteRenderer.check`). Taken back before a claim, it is not counted as a miss.
  - 2 consecutive deadline misses or errors -> stop delegating for the rest of the run (log it).
- A kind is delegated only after the instance has timed one render of it (`note_own`): until then there is no
  deadline to give, so that round renders on the instance. In practice step 0 supplies the timing.
- Remote render is off on a Windows-hosted trainer (`supported_host()` is false on win32): such a run is the user's
  own PC, with no helper to find.
- MiniMax H3 sample clips on a first / last frame (`sample_start_images`, `RenderJob.start_image` / `end_image`) are
  never delegated: the pictures are files on the instance. Their sample rounds render on the instance; probes may still
  go to the helper (probes never carry the pictures).
- MiniMax H3 Ref2VA sample clips on reference pictures (`sample_reference_images`, `RenderJob.ref_images` and the
  reference prompt cache in `text_path`) are never delegated either, for the same reason.
- An image-to-video family (Wan 2.2 I2V-A14B) is never delegated, samples and probes alike: its start pictures are files
  on the instance.
- Samples of an edit run (`control_dir`, `RenderJob.text_path` / `context_path`) are never delegated: the control
  pictures' caches are files on the instance. Its probes may still go to the helper.
- Shadow round: the first probe round after the helper becomes ready is rendered on BOTH: the helper's copy is taken
  when in, the instance renders its own inline (training pauses as today); the instance's scores drive the decisions;
  the helper's pictures go to `remote_render/shadow/`, not the real out_paths.
  - Compare face scores, and if the mean difference exceeds `likeness_noise_band` (scores in percent points; 2 points
    when it is 0) log a warning and stop delegating probes (samples continue). Log both numbers either way.
- Probe fallback path (own path, not run_probe/sample_images, to avoid re-averaging): mirror `Pending.state` into
  injected, `frozen_adapters`, `_sampling_slots`, `_render_round`, restore live weights in `finally`, then
  `_probe_finish` with the mirrored scored state (as `_probe_async_take` does) and `_keel_probe(scored=p.state)`.
- Samples: non-blocking; at most 2 outstanding sample rounds: a sample due with 2 outstanding renders inline as
  today. At take, on the trainer thread, do what `_sample_with` does after rendering (score_samples, face_scores,
  `_save_history`, status samples list). Before the final samples, drain outstanding sample rounds (wait while the
  helper is fresh, up to their deadlines, else take back and render). Final probe renders on the instance as today.
- Each ProbeRecord gets `rendered_on` ("instance" or "<host> <gpu>"); log a line when the renderer changes mid-run.
- Log lines say plainly what rendered where and how long training waited.

## 4. The bridge `scripts/vast/rulz_render_bridge.py` (runs on the instance, piped over ssh, nothing installed remotely)
- Started by the PC as one long-lived ssh process. Because `python -` reads the script to EOF, start it with a
  `python3 -c` bootstrap that reads a 4-byte big-endian length then that many bytes of script from stdin and
  `exec`s it, after which stdin carries frames.
- Frame (both directions): `b"RZRB"` magic + 4-byte BE header length + header JSON (UTF-8) + 8-byte BE body
  length + body bytes. Bad magic -> exit. Exit on stdin EOF.
- Ops (header `op`, reply `{ok, ...}` or `{ok:false, error}`): `hello {protocol}` -> `{protocol, output_root, time}`;
  `runs` -> running jobs that have `remote_render/run.json` with run.json, prepare status, open round names;
  `get {path}` -> body = file bytes, or with `{offset, length}` (non-negative ints, inside the file) that byte range;
  `size {path}` -> `{size}`; `put {path}` + body; `write_json {path, data}`; `rename {src, dst}` ->
  `{ok, renamed: bool}`; `list {path}`; `heartbeat {job, run_token, host, gpu}` (writes helper.json with the instance
  clock).
  - Every path is relative to the output root and must resolve inside `<output_root>/<job>/remote_render/` (reject
    `..`, absolute paths, symlinks out).
- Output root discovery: the same way `rulz_agent.py` finds the WebUI's output folder.

- Transfer speed (3.39.1): one ssh stream from a vast host fell to ~0.8 MB/s (84 MB in 100 s); the worker fetches a
  LoRA of 8 MiB or more in `LORA_STREAMS` (4) byte ranges over its own connection plus 3 more it keeps for the run
  (8-19 s for 84 MB, measured), falling back to one get when a range fails. The helper's ssh prefers
  `aes128-gcm@openssh.com` (`-c ^...`, the default list stays behind it).

## 5. The PC helper `rulztrainer/renderhelper.py` (runs on the user's PC)
- CLI: `python -m rulztrainer.renderhelper --instance <id> --device cuda:N [--sample-model PATH] [--sample-model-quant
  Q] [--models-dir DIR] [--status-file PATH] [--key PATH] [--ignore-stdin]`; `--list-gpus` prints JSON
  `[{index, name, total_gb, free_gb}]`.
  - Connection: reuse scripts/vast/rulz_remote.py's instance lookup and ssh routes (direct, then proxy); reconnect
    with backoff when ssh drops.
  - The helper opens **two** ssh connections on purpose, each used from one thread only: one for the main loop (runs,
    heartbeat), one for the worker (preparing and rounds: the large transfers).
  - With a single connection a 300 MB LoRA download would hold the heartbeat back until the trainer called the helper
    gone. (Windows OpenSSH has no ControlMaster, so each is its own ssh process.)
- Loop: hello; heartbeat every ~5 s from the main thread (render runs in a worker thread, so heartbeats keep going
  while it renders; if the PC sleeps both stop); find the running job with run.json; if no ready.json for its
  run_token: fetch prepare.json + embeds into a helper-private work folder (never the user's real cache), check
  protocol and `render_hash(family)` against its own (mismatch -> not_ready "versions differ: update RulzTrainer on
  the instance or this PC"), resolve each file: with repo/file provenance resolve/download locally like comfy_files
  does; without it, find a local file with the same name and size under the models dir; missing -> not_ready listing
  them.
  - Load a `probeworker.Renderer` with a local cfg (device, local file paths, local cache dir where the embeds sit at
    `text_cache_path(local_cfg, prompt)`, sample override if given).
  - Load failure / OOM -> not_ready with the reason (16 GB cards: no block swap in Renderer; do not add it). Then
    write ready.json.
  - The settings come from the instance, so a network path in them (UNC, `//host/share`, `\\??\`) is never opened: the
    run is `not_ready`. Free text (prompts, captions, trigger words) is not judged; the user's own `--models-dir` may be
    a network folder.
- A round whose jobs name files of their own (`start_image`, `end_image`, `ref_images`, `text_path`, `context_path`)
  goes to `failed/` before anything is opened: on this PC those paths would be the user's own files.
- Rounds: claim the oldest open round it may render (probes first; only kinds in its ready.json), fetch round.json
  + lora.safetensors, render with the round's `negative_kind` (Renderer.render's argument of that name, "probe" by
  default), upload, done; on exception -> failed.
- Status file (default `<RULZ_VAST_HOME or ~/.rulz_vast>/render_helper/<instance>.json`: the status folder honours
  `RULZ_VAST_HOME`, as `rulz_remote.py` does), rewritten on each change: `{state:
  "connecting"|"preparing"|"ready"|"rendering"|"not_ready"|"idle"|"stopped"|"error", instance, job, gpu,
  message, rounds_done, last_round, last_seconds, behind, time, pid}`.
- Stops cleanly on SIGTERM / Ctrl+Break / stdin close; the WebUI kills it with terminate().
- **Several GPUs** (`--device cuda:1,cuda:3`; one value is unchanged and renders in the helper's own process; the hidden
  `--workers process` forces the pool even for one GPU) - `rulztrainer/renderpool.py`:
  - One worker process per GPU (the trainer's probeworker, so the pictures are the same code's), each loading the
    model once, **one after another**.
    - A GPU that fails to load is named in the status and left out; `ready.json` is written when at least one loaded
      (`gpu` = the loaded GPUs' names joined with " + ", `vram_gb` = the smallest, plus
      `gpus: [{device, name, vram_gb}]`; the instance reads `ready.json` field by field and ignores unknown ones);
      `not_ready` only when none loaded.
  - A round's LoRA is fetched once.
    - **Sample rounds**: contiguous chunks of the job list, sized by each GPU's measured seconds per unit cost (steps
      x width x height x frames; EWMA per kind; a worker's first render is a warm-up and not timed; an unmeasured GPU
      is taken as the mean of the measured ones; equal split until any is measured; with fewer pictures than GPUs the
      fastest take one each).
    - **Probe rounds** use a fixed map: equal contiguous chunks over the live GPUs in device order, because pictures
      differ slightly between card kinds. The LoRA bytes go to the workers one after another.
    - Pictures are uploaded in job order; `done.json` `seconds` is the round's wall render time.
  - A worker that errors, exits, or does not answer within its cap (about 3x the expected seconds, at least 120 s, at
    most the round's `deadline_s`; unmeasured: `deadline_s`; never later than the round's end) is killed and dropped
    for the rest of the run.
    - The deadline runs **from the claim** (the LoRA fetch counts).
    - Its chunk is dealt again, **once**, over the others after they answered their own, only if it can be shown to
      fit: time left > 0, and either every re-dealt chunk's predicted seconds fit in it, or (a prediction missing) at
      least 120 s are left.
    - Otherwise, or when a re-dealt chunk fails again (at once; the other re-dealt chunks are not waited for and their
      workers are killed), the round fails (`error.json`, `failed/`).
    - Every worker has answered or been killed before the round's folder is removed. With at least as many pictures as
      GPUs every GPU gets at least one, so its speed stays measured.
    - A worker process that does not connect back within 120 s is killed (it is in the Job Object from the start). A
      stop during a round leaves the claimed round to the instance's deadline (no `error.json`).
  - Never run for real (no GPU here): the LoRA is sent with a blocking `Connection.send` (the worker always has a
    reader thread, and a dead process makes the send fail), and the pool has only been run against fake workers.
  - When every GPU is dropped the round fails, the helper loads all its GPUs again at once (dropped ones included) and
    sends **no heartbeat** until a GPU is back, so the instance sees a stale helper and stops delegating instead of
    counting misses.
  - Workers are processes in a kill-on-close Job Object on Windows (none outlives the helper); stopping closes them with
    a 5 s deadline, then kills.
  - Status file: `gpus: [{device, name, state, sec_per_unit}]` (`state`: loading, ready, rendering, dropped,
    load_failed; `[]` for one GPU in-process), and `message` names a GPU that did not load or was dropped and why.

## 6. WebUI Fleet tab (webui.py)
- Per instance card: "Render on this PC" switch, GPU multi-select (from `--list-gpus`; the pictures of each round are
  split between the chosen GPUs; none picked: "Pick the GPU(s) to render on first"; the saved choice moved from `gpu`
  to a `gpus` list), optional sampling model path + quant ("samples only" stated), a status line from the status file
  (state, job, rounds done, last render seconds, behind, message).
  - The switch starts/stops the helper subprocess (one per instance; refuse any GPU another helper uses, by set
    intersection); turning it on is the user's consent to use that GPU. Helpers stop when the WebUI exits.
- RulZ design rules: Quasar theme is already set up; sentence case, short status words, no emoji, one primary
  button per view (the switch is not a primary button), status carries a word + icon.

## 7. Tests (no GPU, no network, no ssh)
- Instance: fake renderer / fake helper writing into a tmp job dir: claim/done/failed/abandon races (late done after
  abandon is ignored; done winning over abandon is taken), deadline fallback renders from the retained state and
  a best save writes the scored weights, stale heartbeat, ready mismatch, sample queue bound and drain, shadow round
  comparison, run start clears the folder.
- PC: bridge framing and every op over a local subprocess pipe against a tmp output root, path escape rejection,
  bootstrap; helper state machine with a fake bridge and fake Renderer; render_hash CRLF/LF equality.
