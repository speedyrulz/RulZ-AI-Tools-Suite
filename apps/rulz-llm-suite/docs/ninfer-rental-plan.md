# Plan: NInfer as a second engine on vast.ai rentals

Status: **built.** Steps 0 to 6 are done (LLM Suite 0.91.0 and 0.92.0), for Qwen4-35B-A3B only. The extras followed in
0.93.0 and 0.95.0. Upstream was checked again on 2026-12-21 and the pin is still current (section 7).

| Step | Result | Section |
| --- | --- | --- |
| 0 Benchmark by hand | Measured on 2026-12-21: go, with a quality caveat | 2.1 |
| 1 CI build | `.github/workflows/ninfer-engine.yml` | 5.1 |
| 2 Model definitions, dialogs, offer filter | In the app | 5.2 |
| 3 Install, start, stop | In the app; ran on a rented RTX 5090 | 5.3, 5.4 |
| 4 Endpoints, preflight | In the app; ran on a rented RTX 5090 | 5.5, 5.6 |
| 5 Tests | Listed per step | 5.2, 5.3, 5.5 |
| 6 Docs | The wiki's vast.ai and Model Library pages, and the README | |
| Extras of 3.7 | 0.93.0: draft and cache figures, request log. 0.95.0: quality check, plus the load stages and the room for context left over from steps 3 and 4 | 5.7, 5.8 |

Sections 1 to 4 are the plan as written before building, read against NInfer commit `06013e6` (2026-12-16) and LLM Suite's
remote code as described in [vast-design.md](vast-design.md). Where they differ from section 5, section 5 is what the
code does.

## 1. Goal

Some models could run on a rented RTX 5090 with [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0, native
C++/CUDA) instead of llama-server. Everything else stays as it is: the app still rents and stops the instance, the
watchdog and money rules stay the same, and chats, the API server and the phone talk to the model over the same ssh
tunnel.

NInfer only runs on rentals because it is Linux only (liburing, hwloc, a Linux CUDA build) and has no Windows build. It
runs a handful of models in its own `.ninfer` format, on RTX 5090 (`sm_120a`) or DGX Spark only:

| Model | Why it may be worth it |
| --- | --- |
| Inkling-2-Mini | Native NVFP4/MXFP8 weights, DSpark speculative decoding. llama.cpp needs the loop-model split workaround (0.39.0) and its memory estimate is about 7 GB too high for it (vram-calibration-plan.md). |
| Qwen4-35B-A3B | Calibrated NVFP4/FP8, DFlash2 K=7, all experts resident on one 5090 |
| Qwen3.6-27B / Qwen3.8-27B | NVFP4 or groupwise-int weights, MTP3 / DFlash2 |
| Qwen3.6-35B-A3B | MTP3 or DFlash |

Out of scope: running NInfer on this PC (WSL included), DGX Spark, two-node deployments, GLM-5.3-Flash and
Qwen3.8-Flash-Next (100+ GB, CPU expert offload or two Sparks).

## 2. Phase 0: prove it is faster before building anything

NInfer publishes RTX 5090 numbers (`docs/performance.md`), but on its own workloads. Before any code:

1. Rent one RTX 5090 by hand, build NInfer from its `Dockerfile` (or `cmake --preset rtx5090-release`), download
   `inkling2_mini.ninfer` and `qwen4_35b_a3b.ninfer`.
2. On the same instance, run llama-server (the rental's usual build) with the nearest GGUF quants.
3. Measure, for each pair: prefill tokens/s at 8K and 64K, decode tokens/s at 1 and 4 requests, time to first token,
   peak VRAM, the longest context that fits. Use the timings both servers return (NInfer's `timings` object is the
   llama.cpp shape) so one script reads both.
4. Check quality too: the weights differ (NVFP4 against an IQ/Q GGUF). Run the same perplexity text through
   `ninfer-perplexity` and `llama-perplexity`, and a few RE practice tasks.

**Go** if decode or long-context prefill is at least 1.5× llama.cpp's for at least two models we would use, with no
clear quality loss. Otherwise stop here and keep the measurements in this file.

This needs a rented GPU and the owner's go-ahead (standing preference: ask before using any GPU).

### 2.1 Phase 0 results (2026-12-21)

One rented RTX 5090 (vast.ai, North Carolina, driver 615.71, CUDA 13.1.2 devel image). NInfer at `06013e6`, built on
the instance in 14 minutes; llama.cpp b13571 (prebuilt Ubuntu CUDA 12.8 package). One server at a time, nothing else on
the GPU. Settings, as close as the engines allow:

- NInfer: `--max-context 131072 --max-concurrency 4 --kv-dtype fp8 --prefill-chunk 4096`, Inkling with
  `--spec dspark --draft-tokens 7 --proposal-head full`, Qwen4 with `--spec dflash2 --draft-tokens 7 --proposal-head full`
  (PLE in host RAM, automatic).
- llama.cpp: unsloth `UD-Q4_K_XL` GGUFs, `-c 147456 -np 4 --kv-unified -ctk q8_0 -ctv q8_0 -fa on`, automatic fit,
  `--spec-type draft-dspark` / `draft-dflash` with unsloth's Q8_0 draft files, `--spec-draft-n-max 7`. The Qwen4 GGUF
  (33.8 GB with its PLE part) is larger than the card, so automatic fit put part of it in system RAM, as it would for a user.
- Requests: Chat Completions, temperature 0, model defaults otherwise. Prefill = a fresh slice of PG-19 text (no cache
  hit) with 32 output tokens; decode = three different writing/coding prompts, 768 tokens each; C=4 = four different
  prompts at once, 512 tokens each. Speeds are the servers' own `timings`.

| | Inkling NInfer | Inkling llama.cpp | ratio | Qwen4 NInfer | Qwen4 llama.cpp | ratio |
| --- | --- | --- | --- | --- | --- | --- |
| Prefill, 8K prompt (tokens/s) | 25,424 | 4,103 | 6.2× | 39,008 | 2,804 | 13.9× |
| Prefill, 64K prompt (tokens/s) | 19,651 | 3,002 | 6.5× | 36,044 | 7,047 | 5.1× |
| Time for a 64K prompt | 3.7 s | 23.9 s | | 1.8 s | 9.4 s | |
| Decode, 1 request (median of 3, tokens/s) | 147 | 121 | 1.2× | 290 | 148 | 2.0× |
| Decode, 1 request (range) | 129–201 | 103–153 | | 277–322 | 136–181 | |
| Decode, 4 at once (total tokens/s) | 361 | failed* | | 670 | 255 | 2.6× |
| Draft tokens accepted / drafted | 32% | 23% | | 34% | 16% | |
| Perplexity, PG-19 500 KB (streams 00 and 01), 4K window | 7.007 | 6.854 | +2.2% | 9.123 | 8.784 | +3.9% |
| Start to first answer, from log times (warm-up included) | under 18 s | about 21 s | | about 22 s | about 12 s | |

\* llama.cpp's four Inkling requests at once all returned at once without tokens (0.4 s); the error text was in a
summary line that vast.ai's log API cut off. Not looked into further.

Caveats:

- Perplexity protocols differ slightly: `ninfer-perplexity --context 4096 --stride 2048` scores every token with at least
  2,048 tokens before it; `llama-perplexity -c 4096` scores the second half of each 4,096-token chunk. Same text, same
  tokenizer (same base models). The direction (NInfer's NVFP4 a little worse than the Q4_K_XL GGUFs) is likely real; the
  size is roughly 2 to 4%.
- Peak VRAM and NInfer's startup context-capacity report were lost with the cut-off summary line.
- Single runs, three decode samples each; acceptance and decode speed depend on the text.
- RE practice tasks were not run (they need the app).

**Verdict: go.** Prefill is 5 to 14 times faster on both models and decode is 2 to 2.6 times faster on Qwen4, which is past the
1.5× bar on two models. Inkling's decode gain is small (1.2×). The quality cost is small but measurable, so the app should
name the engine and weight format on these models (section 6), and the owner should decide if 2 to 4% higher perplexity is
acceptable for the speed. Cost of the whole Phase 0, three rentals included: about $1.75.

## 3. How it fits the existing pieces

### 3.1 Which engine a remote model uses

`RemoteModelDef` gets `engine: 'llama' | 'ninfer'` (absent = `'llama'`, so `remote-models.json` needs no
migration). A Hugging Face source whose file ends in `.ninfer` is NInfer; the add dialog sets it and offers only the
repositories NInfer publishes (`neroued/*-NInfer`) plus any repo with a `.ninfer` entry file. Local GGUF models never
get this engine.

`LoadedInstance` gets `engine` too, so code that needs a llama-only endpoint can ask (3.5). (As built:
`LoadedInstance.remoteEngine`, section 5.5.)

### 3.2 The engine on the instance

NInfer publishes no Linux binaries that the README mentions. It must be built, and on the instance that takes a
CUDA 13 devel toolchain plus seven `-dev` packages, which a vast image normally lacks. Options:

| Option | For | Against |
| --- | --- | --- |
| **A. This repo's CI builds a pinned tarball** (recommended) | Same shape as the llama.cpp install: a tag, a download, a sha256 checked on the instance. Build needs no GPU (NInfer's Dockerfile links the CUDA stub). | We maintain a build job and pick when to move the pin. |
| B. Build on the instance at setup | No CI work | Minutes of setup per rental, paid by the hour; needs apt and CUDA 13 devel there |
| C. A docker image from NInfer's Dockerfile | Self-contained | A rental has one image (`settings.image`), shared with llama models; the watchdog and onstart flow assume our image |

With A: a workflow job in this repo builds NInfer at a pinned commit in `nvidia/cuda:13.1.2-devel-ubuntu24.04`
(`-DNINFER_TARGET=rtx5090`, apps `ninfer-serve` and `ninfer-perplexity`), packs `apps/` and `lib/` with the
needed shared libraries (ffmpeg, hwloc, liburing, libcurl, libjpeg) and publishes `ninfer-<commit>-linux-x64-sm120.tar.gz`
(as built: `ninfer-<12 hex>-linux-x64-rtx5090.tar.gz`, 5.3) with its sha256 as a release asset. `installEngine` gets a NInfer branch: engine folder `engine/ninfer-<commit>/`, a
`run-env` with `LD_LIBRARY_PATH`, then `ninfer-serve --help` must run and `nvidia-smi` must show a GPU it can use.
Bundling the libraries keeps it working on any Ubuntu 22.04/24.04 image; if that proves fragile, fall back to an
apt install of the runtime packages listed in NInfer's Dockerfile.

Offer filter for a NInfer model: `gpu_name` RTX 5090 (other `sm_120` cards such as RTX PRO 6000 Blackwell are
untested and stay out until someone tries one), and `cuda_max_good` at least 13.1 instead of 12.8. Rent dialog says
why the list is shorter.

### 3.3 Model files

`.ninfer` files come from Hugging Face like GGUFs and use `hfDownloadScript` unchanged (16 connections, resume,
sha256). Two differences:

- A model can be an entry file plus parts (the files named `<entry>.ninfer*`). The source keeps a file list; every part goes
  into `models/<slug>/` beside the entry, and only the entry path is passed to the server. (The first models in scope
  are single files, so this can come second.)
- No GGUF header, so `hfArch.ts` reads nothing. Size, name and capabilities come from the model card table in this
  plan (a small built-in list per known artifact: vision yes/no, speculative backends, default max context), and
  later from `/monitor/info` after the first load.

### 3.4 Starting and stopping

`remoteServer.ts` keeps everything it does now (detached start, run folder, pid check, tunnel, reuse by hash, unload
by pid after checking `/proc/<pid>/exe`). Changes:

- A `buildNinferArgs(model, config, port, alias, paths)` beside `buildRemoteArgs`:

  | LoadConfig | NInfer |
  | --- | --- |
  | context length | `--max-context` |
  | parallel slots | `--max-concurrency` |
  | KV cache type | `--kv-dtype`: f16/bf16 → `bf16`, q8_0 → `fp8` (NInfer's default choice in its examples), others refused |
  | vision projector on | `--vision` |
  | draft on, draft length | `--spec` with `mtp`, `dflash`, `dflash2` or `dspark` (from the artifact's known backend), `--draft-tokens`, `--proposal-head optimized` (`full` for DSpark) |
  | always | `--host 127.0.0.1 --port <p> --model-id <alias>` |

  Refused with a sentence when set: GPU layers, tensor split, CPU MoE offload, override tensors, LoRA adapters, mmap/mlock,
  flash attention, batch sizes, chat template file. Extra arguments pass through with the same refused-flag check
  (`--host`, `--port`, `--model-id`, `--config`, paths on this PC).
- The supervisor that ends llama-server when `keepalive` is 6 hours old wraps `ninfer-serve` the same way; stop sends
  SIGTERM (NInfer's `STOPSIGNAL`).
- `serverHash` includes the engine and NInfer commit, so a llama-server is never reused for a NInfer load or back.
- Load progress: NInfer prints startup milestones to stderr (`YYYY-MM-DD HH:MM:SS.mmm  LEVEL  message`). A small parser
  turns them into stages (loading weights, planning context, calibrating speculation, ready). Its startup report of
  context pool size and token capacity goes into the instance's stage text and log.
- If NInfer refuses the configuration at startup (it checks resources and fails on a capacity that does not fit), the
  load fails with its last log lines, as with llama-server today.

### 3.5 Endpoints the app uses that NInfer does not have

NInfer serves `/health`, `/metrics`, `/v1/models`, `/v1/chat/completions`, `/v1/responses` (+ `input_tokens`),
`/v1/messages` (+ `count_tokens`) and `/monitor/*`. The app also calls llama-only endpoints:

| Used by | llama-server endpoint | For a NInfer instance |
| --- | --- | --- |
| Ready check (`instances.ts`) | `GET /props`: context size, vision, effort levels | `GET /v1/models` (`max_model_len`) and `GET /monitor/info` (vision, speculative backend). Effort levels from the built-in model list (Inkling: none..max; Qwen: thinking on/off). |
| Adapter strengths, MoE cache | `/lora-adapters`, `/v1/moe-cache` | Skipped (no adapters; refused at load) |
| Chat token counting (`chat/service.ts` `contextApi`) | `/apply-template` + `/tokenize` | `POST /v1/messages/count_tokens` for a whole conversation; single texts as a one-message request minus the measured template overhead (measured once per instance). Falls back to the existing chars/3 estimate. |
| Tool template probe (`templateOverridesTools`) | `/apply-template` | Answer `false` without asking |
| Load benchmark (`bench/runner.ts`) | `/apply-template`, `/tokenize` | Not offered for NInfer (it is local only today anyway) |
| API server pass-through (`apiServer.ts`) | `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/completion`, `/infill`, `/lora-adapters` | 404 with "This model runs on NInfer, which has no /props." (the generation and count endpoints pass through unchanged) |
| Cloud gateway (`cloud/gateway.ts`) | `/props`, `/tokenize`, `/apply-template` | Same answers as the ready check and counting above |

Request fixes (`requestFixes.ts`): room for the answer and thinking-budget limits still apply (they only change the
request). The effort mapping needs `chat_template_caps` from `/props`; for NInfer it uses the built-in list. The
llama.cpp `timings` object is present in NInfer's Chat Completions responses, so tokens/s in the chat footer works as
is; check that the Anthropic and Responses paths report usage the app reads.

### 3.6 Memory estimate and preflight

`estimateMemory()` reads GGUF metadata and has nothing to read here. For NInfer:

- Before load: weights = sum of the artifact's files (+ 512 MiB headroom, NInfer's default) against the rental GPU's
  free VRAM; KV is shown as "decided by NInfer at start" instead of a number.
- After load: the token-capacity estimate from NInfer's log (or `/monitor/info` resources) is shown, and kept per
  model and GPU for the next load's "fits" verdict.
- The watchdog's "foreign compute process" check (`scripts.ts`) must count `ninfer-serve` as ours, or idle stop never
  fires while a NInfer model is loaded.

### 3.7 Nice to have after it works

- Rental card shows speculative acceptance (`ninfer_spec_decode_accepted_tokens_total / draft_tokens_total`) and cache
  hit share from `/metrics`.
- Request log reads `x-request-id` and the `timings` / `draft_n_accepted` fields.
- `ninfer-perplexity` as a "check quality" button for NInfer models on a rental.

## 4. Order of work

| Step | What | Rough size |
| --- | --- | --- |
| 0 | Benchmark by hand (section 2). Go / no go. | Half a day, one rental |
| 1 | CI job and release asset for the pinned NInfer build | 1 day |
| 2 | `engine` on `RemoteModelDef` and `LoadedInstance`; add-model dialog; offer filter | 1 day |
| 3 | `installEngine`, `buildNinferArgs`, supervisor and watchdog changes, log parser | 2 days |
| 4 | Endpoint substitutes (3.5), preflight (3.6) | 2 days |
| 5 | Tests: args mapping, refused settings, endpoint fallbacks, hash; one real run on a rental (with the owner's go-ahead) | 1 day |
| 6 | Wiki: a section on the vast.ai page and in LLM-Suite-Model-Library; README features list | Half a day |

Multi-part artifacts and the 3.7 items come after.

## 5. Decisions (owner, 2026-12-21)

1. Phase 0: run, and go (section 2.1).
2. Models: **Qwen4-35B-A3B first** (2× decode, 5 to 14× prefill). Inkling-2-Mini later, if at all (1.2× decode).
3. Engine install: A, a tarball built by this repo's CI (`ninfer-engine.yml`). Not answered by the owner; the plan's
   recommendation stands until they say otherwise.
4. The pin (`apps/rulz-llm-suite/resources/ninfer-engine.json`) moves only on purpose, with Phase 0 run again. Same
   status as 3.
5. RTX 5090 offers only. Same status as 3.

### 5.1 Step 1 as built

- `resources/ninfer-engine.json` pins the full NInfer commit and target. A change to it, to the workflow or to
  `.github/scripts/pack_ninfer.sh` runs `ninfer-engine.yml`.
- The build runs in `nvidia/cuda:13.1.2-devel-ubuntu24.04` against CUDA's stub driver library, so no GPU is needed.
- `pack_ninfer.sh` packs `bin/` (ninfer, ninfer-serve, ninfer-perplexity), NInfer's own libraries and every shared library
  they need except glibc's and the NVIDIA driver's, then writes `manifest.json` (commit, target, the newest glibc symbol
  version needed, sha256 of every file) and the tarball's `.sha256`.
- A second job unpacks it on a plain `ubuntu:24.04` and runs each program's `--help` with only the package's libraries
  (and the stub driver, which the package never carries).
- On main, the release `ninfer-engine-<first 12 of the commit>` is published once per commit as a prerelease (never
  latest), with the tarball and its `.sha256`. It is not tied to an LLM Suite version.
- First CI build (2026-12-21): 33 minutes on a hosted runner, a 581 MB package with 150 libraries, needing glibc 2.38 or
  newer; all three programs start on a plain Ubuntu 24.04.
- **For step 3:** the build needs glibc 2.38 or newer (Ubuntu 24.04 has 2.39; 22.04 has 2.35). The app's default rental image,
  `vastai/base-image:@vastai-automatic-tag`, may be older; the install step must compare `ldd --version` with
  `glibc_min` and either refuse with a sentence or rent NInfer models with a 24.04 image.

### 5.2 Step 2 as built

- `RemoteModelDef.engine` is `'ninfer'` when the source is a Hugging Face `.ninfer` file; it follows from the source and is
  never taken from the caller. `ModelEntry.remoteEngine` carries it to the lists and the load path.
- `NINFER_ARTIFACTS` (`src/shared/remote.ts`) lists the NInfer models the app accepts, now only Qwen4-35B-A3B: repo, file,
  size, sha256, GPU, driver, VRAM and RAM needs, speculative backend. Any other `.ninfer` file, a projector beside one, or a
  revision other than main is refused with a sentence (window and main process alike).
- A NInfer model has no architecture read (not a GGUF), lists with the table's size, and needs one file whose size and
  sha256 are known up front, so the download is checked without asking Hugging Face first.
- Rent dialog: choosing a NInfer model sets the search to one RTX 5090, a CUDA 13.1 driver, 30 GB VRAM and 28 GB RAM
  (`OfferFilter.ninfer`), and shows those fields as set. VRAM is not worked out from the 34 GB file, whose PLE table stays
  in system RAM. The same filter is used for the price check at rent time.
- Add-model dialog: a third source, "A NInfer model", with the supported models and what to expect (speed, quality, GPU).
- Loading one is refused with a sentence before any ssh, and `buildRemoteArgs` refuses it too, so llama-server is never
  handed a `.ninfer` file. Step 3 replaces that refusal.
- Tests: `tests/remote-ninfer.test.ts`.

### 5.3 Step 3 as built

- **The pin in code.** `NINFER_ENGINE` (`src/shared/remote.ts`) holds the commit and target of
  `resources/ninfer-engine.json`; a test keeps the two equal. The engine folder on the instance is `engine/n<12 hex>`
  (`NINFER_TAG`, `n06013e643f84`) beside llama.cpp's `engine/b<number>`; the scripts accept both forms of tag, the
  settings' "llama.cpp build" field still only `b<number>`.
- **Install.** `installEngine` with a NInfer tag asks GitHub for the release `ninfer-engine-<12 hex>` of this repository
  and the sha256 digest of `ninfer-<12 hex>-linux-x64-rtx5090.tar.gz`, then runs `ninferInstallScript`: download (the same
  resumed, retried, checked fetch as llama.cpp's), unpack, check that the image's glibc (`getconf GNU_LIBC_VERSION`) is at
  least the manifest's `glibc_min` (exit 25 with a sentence that says to use an Ubuntu 24.04 image), move to
  `engine/<tag>`, write `run-env` (`RZ_SERVER` = `bin/ninfer-serve`, `LD_LIBRARY_PATH` = the package's `lib`), run
  `ninfer-serve --help`, log the GPU name and driver, write `.ok`. A tag of another NInfer commit is refused: one app
  version installs one build. A release that is not published yet says so.
- **Setup.** Setting up a NInfer model on a rental installs the NInfer build when the probe does not list it, with the
  progress on the model's line; the rental's engine line stays about llama.cpp, which is not installed for it.
- **Start.** `startRemote` uses the NInfer tag (not the rental's llama.cpp tag) for a NInfer model, so the engine check, the
  run folder, `serverHash` and the start script all name the NInfer build. `buildNinferArgs`
  (`src/main/remote/remoteArgs.ts`):

  | Load setting | ninfer-serve |
  | --- | --- |
  | (always) | the model path first, `--host 127.0.0.1 --port <p> --model-id <alias> --prefill-chunk 4096` |
  | context length | `--max-context`; empty = 131072 (Phase 0), never above the model's 262144 |
  | parallel | `--max-concurrency` (at least 1) |
  | KV cache K/V | f16/bf16/f32 both → `bf16`; q8_0 both → `fp8`; anything else is refused with a sentence |
  | vision on | `--vision`, else `--no-vision` |
  | draft on | `--spec <model's backend> --draft-tokens <model's, 7> --proposal-head <model's>`; off → `--spec none`. The draft length of the load settings is llama.cpp's (2 by default) and is not used (section 5.4) |
  | thinking on/off, budget | `--thinking` / `--no-thinking`, `--thinking-budget` (not with thinking off) |
  | seed | `--seed` when 0 or more |
  | extra arguments | appended last; `--host`, `--port`, `--model-id`, `--api-key`, `--config`, `--chat-template`, `--request-log-jsonl` and paths on this PC are refused |

  Refused with a sentence: LoRA adapters, a chat template file, tensor placement rules. Ignored without a word (no NInfer
  counterpart; NInfer always runs the whole model on the one GPU and plans its own memory): GPU layers, split mode and
  tensor split, CPU MoE, the MoE cache, flash attention, batch sizes, mmap/mlock, threads. The plan's `--memory-headroom 1GiB`
  was left out: Phase 0 ran with NInfer's default.
- **No GGUF estimate.** A NInfer load has no memory estimate (the estimator reads GGUF metadata): no preflight memory warning,
  and the run's `expect` is unknown, so the watchdog skips its memory test for it. Its other foreign-process test needs no
  change: `ninfer-serve` runs from `engine/<tag>/bin/`, under the engine folder, which is what "ours" means there, and the
  supervisor and stop script end it with SIGTERM as they do llama-server (NInfer stops on SIGTERM once it serves; before
  that, SIGTERM's default ends it).
- **Ready and log.** NInfer binds its port first and listens only after the model is loaded and warmed up, so the
  app's `/health` wait works unchanged (a 503 or no answer until then). The handle counts the load as done at
  NInfer's `listening on http://...` line, never reads NInfer's log as llama.cpp's (no "this llama.cpp build does not support
  the model type" message), and says `ninfer-serve` in its messages. `/props` does not exist there, so the context size and
  vision flag stay unknown after a load until step 4.
- **Not done in step 3:** a startup log parser for load stages (the log is shown as it is; done in 0.95.0, section 5.8), and everything of section 3.5.
- Tests: `tests/remote-ninfer.test.ts` (arguments, the pin), `tests/remote-scripts.test.ts` (the install script in real bash:
  install, glibc too old, no ninfer-serve, wrong digest), `tests/remote-server.test.ts` (start through the launcher, the
  release lookup), `tests/remote-rentals.test.ts` (setup installs the NInfer build).

### 5.4 Step 3 on a real rental (2026-12-21)

One rented RTX 5090 (vast.ai, California, driver 610.57.04, CUDA 13.3), the app's default image
`vastai/base-image:@vastai-automatic-tag` (it picked `cuda-13.3.1-auto`: Ubuntu 24.04.5, glibc 2.39). Outbound ssh is
closed where the test was driven from, so the app's ssh layer was not used: the scripts the app sends were generated from
the merged code (`probeScript`, `armScript`, `ninferInstallScript`, `hfDownloadScript`, `modelStateScript`,
`markCompleteScript`, `launchCheckScript`, `serverStartScript` with `buildNinferArgs`, `serverStatusScript`,
`serverLogScript`, `serverStopScript`) and run on the instance in the app's order, framed as ssh sends them, by an onstart
command. Model paths came from the check's `ROOT`, as the app does (`/root/rulz-llm`: this image has no `/workspace`).

| Step | Result |
| --- | --- |
| Install NInfer (609 MB) | 6 s; glibc check passed (2.39 against 2.38); `--help` ran |
| Download `qwen4_35b_a3b.ninfer` (34.2 GB, 16 connections) | 172 s (about 1.6 Gbit/s), sha256 checked, recorded complete |
| Load 1: the app's default load settings (8K context, 1 request, KV q8_0 → fp8) | `/health` 200 after 31 s; NInfer: weights 20.2 GiB on the GPU, PLE 10.7 GiB in host RAM, KV room ~508K tokens |
| Load 2: context empty (→ 131072), 4 parallel | `/health` 200 after 23 s; KV room ~824K tokens (6.3 full 131K contexts) |
| GPU memory while loaded | 31.6 of 32.6 GB (NInfer takes the card; the run's `expect` is unknown, so the watchdog skips its memory test) |
| Watchdog while loaded | `FOREIGN=0`: ninfer-serve counts as ours |
| Requests (each load) | Chat Completions plain and streamed, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models` (`max_model_len` = the context set) all answered; `/props` 404 as expected |
| Speed, short requests | decode 375–862 tokens/s, dflash2 acceptance 20–57% (higher on code); time to first token 12–15 ms |
| Stop | SIGTERM, gone in about 1 s; `STOPPED=1`, no run left in the check |

Found and fixed with this run: the app's default load settings have a draft length of 2 (llama.cpp's MTP default), so
NInfer got `--draft-tokens 2` instead of the model's 7. NInfer loads now always use the model's own draft length; extra
arguments can still set `--draft-tokens` (NInfer takes the last value).

Other notes for step 4: Qwen4 thinks by default, and a 300-token answer limit can be all thinking (one Anthropic request
was), so the existing "room for the answer" request fix matters here too. The vast.ai base image ignores a container's
arguments (it runs its own entrypoint); the app does not use them (it uses onstart), Phase 0 did with a plain CUDA image.
Cost: three short rentals (two restarted while getting the test driver right), about $0.15.

### 5.5 Step 4 as built

Read against NInfer's source at the pinned commit, then run on a rental (5.6).

- **Where:** `src/main/remote/ninferApi.ts`. `InstanceManager.fetch` sends every request for an instance with
  `remoteEngine: 'ninfer'` through it, so the chat window, the local API server and anything else that asks a model
  server get the same answers. `LoadedInstance.remoteEngine` is set when the model is loaded.
- **Ready check:** `GET /v1/models` (`max_model_len`) for the context size and `GET /monitor/info`
  (`configuration["model.vision"]`) for vision, in place of `/props`. A context size that cannot be read stays unknown
  and the log says so. No effort caps: NInfer takes every level (`none`..`max`) and maps it per model itself.
- **Answered by the app, not the rental:** `GET /props` (built from the ready check: `n_ctx`, `modalities.vision`, an
  empty `chat_template`, `engine: "ninfer"`); `POST /tokenize` (NInfer's `count_tokens` with the text as one user
  message, less the template's share measured once per instance with a one-token text; the token ids are zeros, as for
  an OpenRouter model); and a 404 "This model runs on NInfer, which has no ..." for `/slots`, `/lora-adapters`,
  `/moe-cache`, `/detokenize`, `/apply-template`, `/completion(s)`, `/infill`, `/embedding(s)`, `/rerank(ing)` and
  `/v1/chat/completions/input_tokens`. The rest goes to ninfer-serve.
- **Chat counting:** a conversation is counted with one `POST /v1/messages/count_tokens` (system messages as the
  top-level `system`; NInfer merges consecutive same-role messages itself), plus the usual image and tool allowances.
  The tool-template probe and the JSON-arguments check answer `false` without asking.
- **Request fixes:** NInfer reads a per-request thinking budget only from an Anthropic `thinking` block of at least
  1024 tokens (below that, or not under `max_tokens`, it answers 400), and none from Chat Completions or Responses.
  So room for the answer is made only in `/v1/messages`, and only when it leaves 1024 or more to think; otherwise the
  request goes as sent.
- **Sampling ranges** (found on the rental, 5.6): NInfer answers 400 to a sampling value outside its ranges, and the
  app's default top_k of 40 failed every chat. `fitNinferRequest` moves values to the nearest NInfer takes (top_k
  0..20, temperature 0..2 or 0..1 for Anthropic requests, top_p and min_p 0..1, penalties -2..2) and leaves out what
  it has no sampler for (a non-zero `logit_bias`, so avoided words; token probabilities; stop strings past four). It
  runs in `NinferApi` for every generation request; the API server also puts its changes into the request log.
- **Preflight (3.6):** each NInfer model carries the GPU share of its weights from the start log (`gpuWeightsBytes`,
  20.2 GiB for Qwen4); with 512 MiB headroom it is checked against the free memory of GPU 0 (NInfer uses one GPU).
  Refused on an attached instance, a warning on an app rental, as for llama-server models.
- **Not done:** the cloud gateway row of 3.5 (it serves OpenRouter models only, never a rental); the token capacity
  from NInfer's log is shown in the log as it is, not kept per model and GPU (done in 0.95.0, section 5.8); the 3.7 items (section 5.7).
- Tests: `tests/remote-ninfer-api.test.ts`, the NInfer parts of `tests/instances-remote.test.ts`,
  `tests/request-fixes.test.ts` and `tests/remote-server.test.ts`.

### 5.6 Step 4 on a real rental (2026-12-21)

One rented RTX 5090 (vast.ai, Nevada, driver 595.71.05), the default image (no `/workspace`, so the root was
`/root/rulz-llm`). Set up as in 5.4 with the app's scripts (install 21 s, download 127 s). The app's own
`InstanceManager`, `NinferApi`, `ChatService` and `fixRequest` were built on the instance with esbuild from this
branch's source and run against ninfer-serve through a stand-in for the ssh tunnel. Two loads:

| | Load 1: 131072 context, 4 parallel, vision on | Load 2: 8192 context, 1 request, vision off |
| --- | --- | --- |
| `/health` 200 after | 30 s | 31 s |
| Ready check: context / vision | 131072 / true | 8192 / false |
| `/props` from the app | n_ctx 131072, vision true | n_ctx 8192, vision false |
| `/tokenize` ("x", "hello world", 50-char sentence, 63-char code, 1200 chars) | 1, 2, 13, 28, 201 tokens | same |
| Conversation count (system + 3 turns) | 56, NInfer's own `prompt_tokens` for it: 56 | same |
| `/slots`, `/apply-template` | 404, "This model runs on NInfer" | same |
| `/v1/messages`, 4096 limit, budget 3072 added | 200; 205 of 3072 thinking tokens, then the answer | 200; 91 thinking tokens |
| `/v1/messages`, 300 limit, left as sent | 200; 206 thinking, then the answer | 200 |
| A 150-token budget (the llama rule) | 400 "at least 1024", as read in the source | same |
| Chat window request | **400 "top_k must be in [0,20]"** (default top_k 40) | same |

The last row is fixed (sampling ranges in 5.5). A second rental (New Jersey, the merged 0.92.0 code, the 131072 load)
ran the chat window's path through `ChatService.start`:

| Chat request | Result |
| --- | --- |
| Default sampling (top_k 40 sent as 20), thinking on | Streamed; 523 characters of reasoning, then the answer; 163 tokens at 562 tokens/s, first token 45 ms |
| Default sampling, thinking off (`enable_thinking: false`, `reasoning_effort: "none"`) | Streamed; no reasoning, "Red, blue, yellow."; 7 tokens |
| top_k -1, temperature 2.5, top_p 1.5, min_p -0.2, presence 3, an avoided word, 5 stop strings, token probabilities | Accepted after fitting; the answer streamed, without token probabilities, and the avoided word was not avoided (as documented) |

Everything else in the table above gave the same answers. Cost: two rentals of about 6 minutes each, about $0.16.

### 5.7 The 3.7 extras (0.93.0)

- **Rental card:** a loaded NInfer model's row reads `/metrics` every 5 s while the card is shown
  (`instances:ninferStats`, `NinferApi.stats`, `parseNinferMetrics`) and shows the share of drafted tokens accepted
  (`ninfer_spec_decode_accepted_tokens_total / ninfer_spec_decode_draft_tokens_total`) and of prompt tokens reused
  from the prefix cache (`ninfer_prompt_tokens_cached_total / ninfer_prompt_tokens_total`), since the model loaded.
  NInfer always serves `/metrics`; no flag is needed.
- **Request log:** NInfer's `timings` use llama-server's names, so prompt and completion tokens and speed were already
  read. Now `cache_n`, `draft_n` and `draft_n_accepted` are kept too (for llama-server models that draft as well), and
  the `x-request-id` NInfer sends on OpenAI paths is shown as the server's id.
- **Not done in 0.93.0:** the `ninfer-perplexity` button; it is in 0.95.0 (section 5.8).

On a rented RTX 5090 (vast.ai, California, driver 610.57.04, 2026-12-21), the 131072-context load with the draft
(`--spec dflash2 --draft-tokens 7`) and the app's `InstanceManager`, `UsageReader`, `requestIdOf` and
`ninferStatsLine` built from this branch:

| Request | What the request log read |
| --- | --- |
| Chat, stream, 2,457-token prompt (cold) | 2,457 prompt, 0 cached, 86 out, 346 tok/s, draft 34 of 167, NInfer's request id |
| The same again | 2,457 prompt, 2,450 cached, 117 out, 397 tok/s, draft 56 of 202 |
| Same system prompt, another question, plain | 2,453 prompt, 2,436 cached, draft 31 of 42 |
| Chat, stream, no `include_usage` (counting) | 35 prompt, draft 95 of 98, 1,430 tok/s (`timings` come anyway) |
| Responses, plain | 35 prompt, 70 out, request id; no `timings`, so no cache or draft counts |
| Anthropic, plain and stream | 34 prompt, 91 out; no request id (NInfer sends it on OpenAI paths only) |

The Anthropic stream first read 6 prompt tokens: NInfer, like Anthropic, leaves the 28 cached ones out of
`input_tokens` and sends them as `cache_read_input_tokens`; the log now adds them and keeps them as cached tokens.
`ninferStats` read nothing before the first request (no line on the card), then 434 of 761 drafted tokens accepted and
4,914 of 7,505 prompt tokens cached, equal to the raw `/metrics`: "Draft: 57% of 761 drafted tokens accepted · prompt
cache: 65% of 7,505 prompt tokens reused (since it loaded)". The draft pays off on counting (97%) and much less on
free writing (20% on the poem). Cost: one rental of about 6 minutes, about $0.08.

### 5.8 Load stages, room for context and the quality check (0.95.0)

- **Load stages** (left out of step 3): `nextProgress` (`src/main/engine/progress.ts`) also reads ninfer-serve's start
  log, the phases of `src/product/logging/startup_log.cpp` at the pin: starting engine, loading weights (and its
  periodic `loading weights NN.N%` lines, which a non-interactive log gets for longer loads), weights ready, the CUDA
  graph phases, initializing runtime, pinning host context, runtime initialized, calibrating speculative execution,
  engine ready, listening. The values follow the times of the 5.4 rental: weights 0.05 to 0.30, the silent GPU setup
  after them (about 20 s) up to 0.82, the rest to 0.98. A `[rank r/node n]` or `[attempt n]` prefix still counts. Before
  this the bar did not move from the start note to ready.
- **Room for context** (left out of step 4): ninfer-serve's `/monitor/info` has
  `model.context_token_capacity_estimate` (the `KV ~507,904 tokens` of the start log) and `model.kv_cache`, so
  `readNinferProps` reads them at ready instead of parsing the log. The instance gets `tokenCapacity`, the rental card
  shows "Room for about 507,904 tokens of context (3.9 × its 131,072-token context)", and `onNinferCapacity` keeps a
  record on the model (`RemoteModelDef.ninferCapacity`, by `RemoteModelStore.addCapacity`): GPU (the rental's vast.ai
  name), KV type, vision, draft and parallel requests are the key, the newest record per key, at most 12. A save of the
  model keeps them while the file is the same, and never takes them from the window. The load settings form shows the
  record that matches its settings under **Context length**, and warns when context × parallel is more than the room.
- **Quality check**: **Check quality** on the rental card (a set-up NInfer model, nothing loaded on that rental) calls
  `remote:ninferQuality`. `ninferQualityScript` downloads PG-19 streams 00 and 01 of NInfer's own corpus at the pinned
  commit from raw.githubusercontent.com once (502,369 bytes, checked against its sha256, kept in `$R/quality`), refuses
  while one of our servers is alive, runs `ninfer-perplexity <model> --text ... --context 4096 --stride 2048
  --kv-dtype fp8` under a 20-minute limit and reads the `overall` row of its summary. That is exactly Phase 0's text
  and settings, so the card compares the score with 9.123 (and the GGUF's 8.784): within 2% reads as expected, more
  than 2% higher as "the file or the NInfer build may not be the one measured". The last check per GPU is kept on the
  model (`ninferQuality`). The rental counts as in use while it runs, and no load starts there meanwhile.
- Correction: Phase 0's text was PG-19 streams 00 and 01 whole (`head -c 500000` of a 253,868-byte file), 502 KB, not
  800 KB; the table in 2.1 now says so.
- Tests: `tests/engine.test.ts` (the stages, on the 5.4 log), `tests/remote-ninfer-api.test.ts` (`/monitor/info`),
  `tests/instances-remote.test.ts` (the report at ready), `tests/remote-models.test.ts` (records kept, cleaned and
  ordered), `tests/remote-scripts.test.ts` (the check in real bash: download once, digest, busy GPU, a failing run),
  `tests/renderer-remote.test.ts` (the words and the 2% rule).
- **Rental test (2026-12-21, one RTX 5090, about 7 minutes, about $0.09)**: the app's own scripts and code from
  this pull request on a real instance, then destroyed.
  - Quality check: the text came from GitHub and matched its digest. `ninfer-perplexity` scored 130,872 tokens in 39 s
    (8,519 tok/s) with perplexity **9.1215**. A second run with the text cached took 30 s and gave 9.1307, so runs vary
    by about 0.1%. Phase 0's figure was 9.1234. All three are well inside the 2% rule, and the card reads "as
    expected". The real summary has one `custom` domain row and the `overall` row the script reads. With a model
    loaded, the check refused with exit 64 as planned.
  - Load stages, on the real start log through `nextProgress`: starting engine 0.03 at 0 s, loading weights 0.05 at
    1.1 s, weights ready 0.30 at 7.6 s, CUDA graph memory calibrated 0.82 at 29.0 s, runtime and host memory 0.85 to
    0.87, runtime initialized 0.92 at 34.2 s, draft calibration 0.94, engine ready 0.97 and listening 0.98 at 34.5 s.
    This short load printed no `loading weights NN%` lines, so the bar held at 0.05 for the 6.5 s of weights and at
    0.30 for the 21 s of silent GPU setup.
  - Fixed after the test: on those silent stages the bar now creeps (`creepProgress` in `progress.ts`, a 500 ms timer
    in `InstanceManager` while the model loads). It eases toward 0.28 from 0.05 (weights, 4 s scale), toward 0.80 from
    0.30 (GPU setup, 12 s scale, about 0.72 after the measured 21 s) and toward 0.91 from 0.87 (host memory, 3 s
    scale). It never reaches the next stage's value, so the next log line still moves it forward. Stages that a
    percentage line or llama.cpp set do not creep.
  - Room for context, through `InstanceManager`: `/monitor/info` gave 510,634 tokens (fp8, vision, draft, 1
    conversation, `--max-context 8192`). The report reached `onNinferCapacity`, and the card line read "Room for about
    510,634 tokens of context (62.3 × its 8,192-token context)". The 5.4 rental, at 131,072, had 507,904, so the
    figure moves a little with the maximum context. The record keeps `maxContext` for that reason, and the form's note
    stays approximate ("about").

## 6. Risks

- **A young project with one main author.** Flags, the artifact format and the HTTP surface may change. Mitigation: the
  pin, and an args/endpoint check in the install step that fails loudly with the NInfer version. Section 7 lists what
  the coming `refactor/architecture-v2` branch would break.
- **Driver availability.** CUDA 13.1 needs a recent driver; fewer vast hosts qualify. The rent dialog shows the count.
- **Quality differs from the GGUF** because the quantization differs. Phase 0 checks it; the model's name in the app
  says NInfer and the weight format so results are not mixed up with the GGUF.
- **Fewer controls.** No layer offload, no LoRA, no custom tensor overrides. A model that does not fit on one 5090
  simply cannot load; the dialog says so instead of offering partial offload.

## 7. Upstream check (2026-12-21)

**`master` is unchanged since the pin.** It is still `06013e6` (2026-12-16). The Qwen4-35B-A3B artifact on Hugging Face
is unchanged too (same size and sha256, container v3), and it is still the file the model card recommends. Nothing to
update.

Rechecked the same evening, after 0.95.0: `master` still `06013e6`, `refactor/architecture-v2` still at `aad07b9`
(422 commits ahead). Nothing changed.

**A breaking rewrite is in progress on `refactor/architecture-v2`.** It is 422 commits ahead of `master` (about 5,100
files changed), worked on daily, and not merged. If it lands, almost every place the app touches NInfer changes:

| What the app uses | Pinned build (`06013e6`) | `refactor/architecture-v2` |
| --- | --- | --- |
| Start flags | `--max-concurrency`, `--kv-dtype`, `--model-id`, `--spec dflash2`, `--no-vision`, model path as a plain argument | `--max-batch`, `--kv-quant`, `--model`, `--speculative none\|mtp\|dflash` (plus `--proposal-head`, `--spec-adaptive`), `--vision 0\|1`, `--artifact` |
| Vision and settings check (3.4, 5.3) | `/monitor/info`, `configuration["model.vision"]` | `/v1/system/info` |
| Token counting (3.5) | `/v1/messages/count_tokens` | no such route found; only `/v1/responses/input_tokens` |
| Rental-card counters (5.7) | `ninfer_spec_decode_draft_tokens_total`, `..._accepted_tokens_total`, `ninfer_prompt_tokens_cached_total` | `ninfer_speculative_drafts_proposed_total`, `..._accepted_total`, `ninfer_prompt_tokens_computed_total`, `..._reused_total` |
| Request-log draft counts (5.7) | `timings.draft_n` / `draft_n_accepted` | `draft_n_accepted` no longer appears |

The pin keeps the app safe: the app installs its own build of the pinned commit (step 1), never upstream's latest. Moving to v2 once it
reaches `master` is a real step of its own: a new flag builder, a new readiness/vision check, the new metric names,
another way to count tokens, then the Phase 0 benchmark again on a rental. Until then, leave the pin where it is.

**Smaller findings from the model cards:**

- **Optional n-gram override tables** (Q8 20.35 GiB, BF16 38.15 GiB more download) improve perplexity by under 0.1% by
  the card's own figures. Not worth offering.
- **The 28 GB RAM minimum for a rental is enough.** NInfer keeps a 10.7 GiB table in system RAM plus an 8 GiB reserve;
  both test rentals had over 100 GB.
- **The draft length already adapts** to low acceptance in the pinned build, so a "turn the draft off" hint for
  low-acceptance work would help less than it looked in 3.7.
- **The author's figures agree with ours:** about 1,290 tok/s for one request on structured output and 55-57% draft
  acceptance on code edits (section 5.7 saw 57% over a mixed set).

**A possible second model.** The `neroued` account has nine NInfer models. Phase 0 measured only Qwen4-35B-A3B and
Inkling-2-Mini. The next candidate is Qwen3.8-27B NVFP4 (22.09 GiB, `Qwen3_5ForCausalLM`, MTP3 / DFlash2): the author
reports about 74 tok/s for one request without a draft and 160-230 tok/s with MTP3. llama.cpp can also draft for this
model, so only a Phase 0-style rental comparing the two (about 20 minutes on an RTX 5090, about $0.25) can show whether
it is worth adding. GLM-5.3-Flash and Qwen3.8-Flash-Next need more than one RTX 5090 and stay out of scope.

### 7.1 Qwen3.8-27B measured (2026-12-21, one RTX 5090, about 11 minutes, about $0.13)

Phase 0's bench on one rental: the app's own NInfer package (the pin, `06013e6`; the artifact needs at least
`98dada0`, an ancestor of it) and llama.cpp `b13571`. NInfer: `qwen3_8_27b_nvfp4.ninfer` (23,719,715,844 bytes,
sha256 checked), `--max-context 131072 --max-concurrency 4 --kv-dtype fp8 --prefill-chunk 4096`. llama.cpp:
`Qwen3.8-27B-UD-Q4_K_XL.gguf` with unsloth's `mtp-Qwen3.8-27B-Q4_0.gguf` (`--spec-type draft-mtp
--spec-draft-n-max 3`), `-c 147456 -np 4 --kv-unified`, q8_0 cache. Thinking on, temperature 0.

| | NInfer MTP3 | NInfer DFlash2 K=7 | llama.cpp MTP3 | best NInfer / llama.cpp |
| --- | --- | --- | --- | --- |
| Prefill, 8k prompt (tok/s) | 12,813 | 12,708 | 2,995 | 4.3× |
| Prefill, 64k prompt (tok/s) | 8,102 | 8,164 | 2,552 | 3.2× |
| Decode, one request, median of 3 (tok/s) | 88.6 (85.7–121.3) | 108.7 (104.3–134.1) | 101.0 (96.2–118.0) | 1.08× |
| Draft acceptance | 35–64% | 23–34% (of 7) | 43–61% | |
| Decode, 4 requests at once (tok/s, total) | 319.9 | 351.8 | 246.0 | 1.43× |
| Ready after start (s, with warm-up) | about 22 | about 22 | about 14 | |
| Perplexity, the quality-check text | 7.7107 | | 7.4904 | +2.9% |

**Verdict: not worth adding now.** Single-request decode, what chat mostly feels, is a tie: DFlash2 is 8% faster
than llama.cpp's MTP draft, and NInfer's own MTP3 is 12% slower. That misses Phase 0's 1.5× bar, which Qwen4-35B-A3B
cleared with 2× decode. NInfer wins on long prompts (3 to 4× prefill: a 64k-token prompt takes 8 s instead of 26 s)
and with several requests at once (1.4×). Its file scores 2.9% worse perplexity than the GGUF (Qwen4: 3.9%). Revisit
if long-document work on rentals becomes the main use, or after NInfer's v2 rewrite lands and is benchmarked anyway.
If it is added then, the default should be DFlash2 K=7 with the optimized proposal head (the model card's
recommendation, and the faster of the two here), and the quality check's reference would be 7.7107.
