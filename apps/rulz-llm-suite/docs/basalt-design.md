# Basalt: a second engine for models on this PC

[Basalt](https://github.com/jesdga95/basalt) (MIT) runs a fixed list of models from its own `.basalt` packs on RTX
50-series cards, with a native Windows build. LLM Suite uses it beside llama.cpp: a `.gguf` model runs on llama.cpp, a
`.basalt` pack on Basalt. Everything above the engine (chats, writing, the API server, practice runs, judges) works the
same way for both.

Written against Basalt v0.11.0. Its source may already have more; what a version can do is read from that version's own
files, never assumed.

## 1. What decides the design

- Basalt is a program with a Python HTTP server: `basalt.exe serve` starts `python -m serve.server`, which starts the
  engine (`basalt.exe` again). Ending the first process ends the other two (kill-on-close job objects).
- The main card must be an RTX 50-series (compute capability 12.0). A release build does not use a 40-series card at all;
  a build with `PEER_ADA=ON` can use one as a helper for some models.
- Its HTTP API is close to llama-server's: `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/props`, `/slots`,
  `/tokenize`, `/apply-template` and `timings` have the same shape. So the app keeps its llama-server path and only
  translates request fields (section 6). NInfer needed much more.
- `/health` answers 200 while the weights still load. The app starts it with `--health-loading 503` and also requires
  `"loaded": true`.
- The options differ between versions (v0.11.0 has no `--adapter`). The app reads `data/flags.toml` of the installed
  version and leaves out what it does not know, with a line in the model's log.

## 2. Parts

| File | What it does |
| --- | --- |
| `src/shared/basalt.ts` | Status and channels, facts about models (KV formats, samplers), `isBasalt`, `isLlamaModel` |
| `src/main/basalt/runtime.ts` | The types between the parts: `BasaltLaunch`, `BasaltPlan`, `BasaltRuntime` |
| `src/main/basalt/service.ts` | Finds, installs, updates and checks Basalt |
| `src/main/basalt/install.ts`, `minisign.ts`, `run.ts` | The release and its signature, the pinned downloads, the environments; running the programs |
| `src/main/basalt/doctor.ts`, `flags.ts` | What `basalt doctor --json` and `data/flags.toml` say |
| `src/main/basalt/planner.ts` | Runs `--gpu-plan` and remembers the answers |
| `src/main/basalt/estimate.ts` | Reads the plan and makes the memory estimate from it (pure functions) |
| `src/main/basalt/launch.ts` | Turns load settings into arguments; reads its errors |
| `src/main/basalt/api.ts` | Fits requests written for llama-server |
| `src/main/basalt/pack.ts` | Reads `.basalt` headers for the library and Discover |
| `src/main/bench/basalt.ts` | Measures a Basalt model through chat requests |

`InstanceManager` (`src/main/engine/instances.ts`) starts, watches and stops both engines: one queue, one list of loaded
models, one auto-unload.

`ModelEntry.engine` and `LoadedInstance.engine` are `'basalt'` or absent. A Basalt model is a model on this PC
(`isLocalModel`), so what only llama.cpp can do asks `isLlamaModel` instead: quantizing, quality measurements, refusal
maps, LoRA conversion, embeddings, uploads to a rental, llama.cpp build choice, fast resume.

## 3. Installing

Under `<userData>\basalt`, one folder per build (`<version>-<start of the zip's sha256>`), so an update never touches the files of a loaded model:

1. `release.json` of the newest release (`schema` 1). For `jesdga95/basalt` its minisign signature is checked with the
   key built into the app; another repository (a fork) has no known key, so its file is taken as GitHub serves it.
2. The `windows-x64` zip, checked by size and sha256, unpacked with Windows' `tar.exe` into a temporary folder, then renamed.
3. `uv` 0.12.19 (pinned sha256) and `uv sync --locked` in that folder. uv's cache and the Python it downloads stay inside
   `<userData>\basalt`; nothing is installed for the whole PC.
4. cuBLAS 13 from NVIDIA's own download server (pinned sha256, 404 MB), only when `basalt doctor` does not find one. It
   goes to a shared folder that is put on the PATH of Basalt's processes.
5. `basalt doctor --json` decides whether it is ready.

`state.json` names the build in use. When it is damaged and exactly one complete build is there, that build is taken over;
otherwise no build is deleted until one is installed again. What a first install downloaded before it stopped or failed
stays for the next try, and Settings offers to remove it (`BasaltStatus.leftovers`).

The answer of `basalt doctor` is remembered until the program, the order of the GPUs or cuBLAS changes. After a failed
check a load asks once more (`launch(again)`); an estimate does not, because a check can take two minutes.

Settings can name a folder of your own instead (a self-built Basalt), and another repository for releases. The app never
updates or deletes your own folder; "Set up" only adds the Python environment (`.venv`) there.

## 4. Loading

`InstanceManager.startLoad` does the shared part (queue, unloads, waiting for memory), then `startBasalt`:

- One card unless more are chosen. No card chosen: the first one Basalt can use as its main card, never simply GPU 0. The
  app's GPU number is Basalt's `--gpu`, because both count inside the `CUDA_VISIBLE_DEVICES` that `engineEnv()` sets.
  `--vision N` counts the cards as nvidia-smi does instead; that number is the `index` in the answer of `basalt doctor`.
- A context length left empty becomes the longest one that starts, from the plan, less what an image encoder on the GPU
  takes, at most the model's own maximum.
- The model is listed as loading ("Checking memory", no port and no process yet) before Basalt is asked for its plan, so an
  unload can cancel it and Basalt cannot be removed meanwhile.
- `--image-remote-only` is always passed and cannot be changed: without it a request through the app's API server could read
  files and web pages of this PC. Pictures, videos and files come as `data:` URLs.
- KV format "auto" is the 8-bit one Basalt recommends for the model (int8, or fp8).
- Faster repeated text is Basalt's prompt lookup (`--suffix-draft`, on by default). Only turning it off is passed
  (`--suffix-draft 0`), and only to the architectures that take the option (`BASALT_LOOKUP_ARCHS`, from `data/flags.toml`;
  any other refuses it and the start fails). With `--spec 0` (drafter off) nothing drafts, so nothing is passed either. The
  setting is `basalt.suffixDraft`; llama.cpp's `ngramSuffix` is never read for a Basalt model, and the API's `ngramSuffix`
  is mapped onto `basalt.suffixDraft` (helpers.ts).
- `--more-samplers on`, `--gbnf-grammar on` and `--fit-max-tokens` make it accept what llama-server accepts.
- Progress comes from `/health`. A failed start is explained from Basalt's own `error:` lines.
- Unloading kills the process tree: there is no shutdown request, and nothing has to be saved.
- When the engine behind a ready server has ended, asking for the model again (Load, or a request that needs it loaded)
  replaces the server with one that has the same settings.
- In a practice batch with several tasks at once a Basalt model is loaded with the context of one task, because every
  request can use all of it.

## 5. Memory

Basalt has a planner: `--gpu-plan` prints what a load needs without loading weights. The app asks it when the load form
is open and again right before a load. Of a mixture-of-experts model it keeps as many experts on the GPU as fit and the
rest in RAM, so the estimate says: base (weights, whole KV, work space) plus the experts that fit. It is

- "fits" when all experts are on the GPU and stay there with the whole context in use,
- "partly in RAM" when some lie in RAM, from the start or once the KV cache has grown into their room,
- "likely out of memory" when the base does not fit.

When Basalt refuses for another reason than GPU memory (such as RAM for the experts), the estimate shows Basalt's reason and
the real need, and names no longest context. With the layers divided between two cards the plan is the one for empty cards:
Basalt divides them anew when it loads, so with little memory free on one card the estimate is too careful, and says so.

Without a plan (Basalt not installed, a model it has no plan for) the verdict is "unknown". The app does not guess from
the file size: a pack also holds tables that are read from the disk.

## 6. Requests

`fitBasaltRequest` changes a request only where Basalt differs:

| Sent for llama-server | To Basalt |
| --- | --- |
| `repeat_penalty`, `repeat_last_n` | `repetition_penalty`, `penalty_last_n` (0 to 4096) |
| `seed: -1`, empty `grammar`, `reasoning_effort: "auto"` | left out |
| `top_p: 0` | 0.000001: only the likeliest token, as in llama-server |
| a token limit of 0 | 1: Basalt reads 0 as no limit |
| effort `minimal` | `low` |
| `logit_bias` with words | token ids, through `/tokenize`; several biases of one token add up, as in llama-server |
| XTC with `top_k` 0 or over 64 | `top_k` 64: Basalt's XTC looks at 64 tokens |
| `thinking_budget_tokens: 0` | thinking off |
| a trailing assistant message (Continue) | thinking off for that request |
| more than 4 stop strings | `stop_sequences`, which has no limit; on `/v1/completions` the first 4 |
| `n` above 1 | one reply |
| DRY, Mirostat, `top_n_sigma`, `adaptive_target`, adapter strengths per request, `reasoning_budget_message` | left out, said in the log |

What Basalt has no answer for (`/completion`, `/infill`, `/v1/embeddings`) gets a sentence that names the engine and the
path to use instead.

## 7. Benchmarks

Basalt has no `/completion` and no `ignore_eos`, so the load-settings benchmark measures it through streamed
`/v1/chat/completions` with thinking off. The prompt is cut to the wanted length by counting tokens, each request starts
with another number so that nothing comes from the prompt cache, and a reply counts from 64 tokens on. Its four
settings are KV format, draft window, faster repeated text (where the model has prompt lookup) and context length. Its runs never feed the llama.cpp memory corrections.

## 8. Not done

- Nothing here was measured by the app's own tests on a GPU: they use a fake server, and Basalt's `--mock-engine` server.
- Custom chat templates, tensor rules and GPU layer counts are llama.cpp features and have no counterpart.
- The decensor works from a map file only. A refusal map is a llama.cpp control vector, and Basalt applies one as
  `--adapter FILE,mode=project` at the residual stream, which is the same operation; the app passes the map as an adapter
  without a name, so it is always on, and the strength is the adapter's `scale`. Working a map out needs the model's
  hidden states, which Basalt's API does not hand out, so the map has to be made by a llama.cpp build of the fork for the
  same model. Only the architectures in `BASALT_ADAPTER_ARCHS` declare the residual place a control vector needs, and
  the setting is offered for `BASALT_DECENSOR_ARCHS`, the narrower set llama.cpp can also extract a map from: Basalt
  steers `mistral5`, but llama.cpp has no `mistral5` architecture, so no map can exist for it.
