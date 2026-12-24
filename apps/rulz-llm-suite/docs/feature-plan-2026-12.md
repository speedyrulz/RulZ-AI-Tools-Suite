# LLM Suite: plan for nine new features (December 2026)

Status: **all nine features shipped, in 0.62.0 to 0.81.0** (table below). Written 2026-12-13 against LLM Suite 0.61.0
(`origin/main` at `cdfc21e9`), before anything was built, and reviewed by the advisor. The sections further down are the
plan as it was then; where the shipped feature differs, the table says so.

| Feature | Shipped in | Code | Differs from the plan |
| --- | --- | --- | --- |
| 1 Discover and download | 0.65.0 | `src/main/discover/`, `pages/DiscoverPage.tsx` | |
| 2 llama.cpp updater | 0.66.0 | `src/main/engine/updater.ts` | Builds the newest `b<N>` release tag, not upstream master |
| 3 Side-by-side compare | 0.67.0 | `src/main/compare/store.ts`, `src/shared/compare.ts` | |
| 4 Chat export | 0.63.0 | `src/main/chat/export.ts` | |
| 5 Fast resume | 0.68.0 | `src/main/engine/promptCache.ts` | llama-server's own disk prompt cache, not slot files; no `slotCache.ts` |
| 6 Document folders (RAG) | 0.80.0 | `src/main/rag/` | Folders attach to chats only, not to Writing projects |
| 7 Command-line tool | 0.62.0 | `cli/` | |
| 8 VRAM-aware auto-unload | 0.64.0 | `src/main/engine/instances.ts` | |
| 9 Voice | 0.81.0 | `src/main/voice/` | Read-aloud uses llama.cpp's `llama-tts` with an OuteTTS model |

The nine features come from the feature review of the same day. This plan says, for each one, what it does, where it
goes in the code, what has to be decided first, who builds and reviews it, how it is tested, and when it counts as
done. The order and the open questions for the owner are at the top; the features follow.

## 1. Order of work

Features ship one at a time, each in its own pull request with its own minor version, released and written into the wiki as
`.claude/ship.json` says. **Each feature gets its own git worktree and branch cut from `origin/main`** (the main
checkout sits on another branch, `ccr-82a403da-200yjk`), so features built at the same time never share a working
tree. The version number is set when a feature is about to merge (the next free minor after whatever merged before
it), not in advance.

| Phase | Features | Why this order |
| --- | --- | --- |
| A | 4 Chat export, 7 Command-line tool, 8 VRAM-aware auto-unload | Small. 4 runs alongside the others; 7 and 8 both touch `main/server/apiServer.ts`, so 8 merges first and 7 is rebased on it. 8 also makes 6 (RAG) and 3 (Compare) safer, because both load a second model. |
| B | 1 Discover and download, 2 llama.cpp updater | The two "keep the app supplied" features. Different files; can run side by side. |
| C | 3 Side-by-side compare, then 5 Fast resume | Both change the chat store (`stores/chat.ts`) and chat service, so one after the other. |
| D | 6 Document folders (RAG), then 9 Voice | The two largest. 6 uses 8's auto-unload for its embedding model; 9 reuses 2's engine download code for whisper.cpp. |

At most four agents run at once. Files shared by several features (`SettingsPage.tsx`, `shared/types.ts` settings,
`main/index.ts` IPC wiring, `App.tsx` navigation) are joined by the orchestrator in small edits, or the features that
touch them are run one after the other, so no two agents edit the same file.

## 2. Decisions needed from the owner before building

**Decided 2026-12-13:**

1. llama.cpp updater: rebuild from source.
2. RAG: a small embedding model on the CPU.
3. Voice: dictation, and neural read-aloud on the GPU, in the first voice release.
4. Auto-unload: ask first in the app; the API server refuses unless an opt-in setting allows unloading.

**Changed while building:**

- **Fast resume** uses llama-server's own disk prompt cache (`--cache-disk`, from b13375) and a normal close of the
  server, not the slot files planned below.
  - Slot files needed a model with one slot and no LoRA, draft model or vision, and the app had to save, check and
    restore them itself.
  - The engine's cache covers every slot and checks the model files on its own.
- **The updater** builds the newest `b<N>` release tag rather than upstream master. GitHub's "latest" release is now a
  separate `v1.x` series, and rentals need a `b<N>` release with the local build number.

The questions as they were asked:

1. **llama.cpp updater (feature 2): rebuild or download?** Your engine is built from your fork
   (`speedyrulz/llama.cpp`, branch `master`, currently matching upstream) with CUDA for sm_89 and sm_120 (RTX 4060 Ti
   and 5060 Ti). Options:
   - **Rebuild from source** (recommended): fetch `ggml-org/llama.cpp` (the checkout has only `origin`, your fork, so
     the updater adds an `upstream` remote once, after asking), fast-forward, run the same `cmake` build into a new
     folder, switch to it, keep the old one. About 10 to 30 minutes per update, keeps your exact CUDA targets.
     Needs Visual Studio Build Tools and the CUDA toolkit, which you have. The **PEFT adapter converter** keeps
     working, because it looks for `convert_lora_to_gguf.py` in the checkout the engine was built from.
   - **Download the official Windows CUDA build**: a few minutes, checked against GitHub's sha256. Loses any fork-only
     changes, the official package may not be built for sm_120 with your CUDA version, and the PEFT converter would
     not find its script next to a downloaded build (it would need its own setting).
   - Either way: vast.ai rentals install the same build number as this PC's, so updating here also changes what the
     next rental setup installs.
2. **RAG embedding model (feature 6):** which GGUF embedding model to use by default (for example a small
   nomic-embed or bge model, a few hundred MB), and whether it may run on the CPU to leave both GPUs for the chat model.
3. **Voice (feature 9):** speech-to-text with whisper.cpp is clear. For read-aloud, pick an engine: Piper (CPU, small,
   robotic-ish) or a neural TTS model on the GPU (better voice, more VRAM). Or ship dictation only first.
4. **Auto-unload (feature 8):** when a load won't fit, should the app ask first (recommended default) or unload the
   least recently used models by itself?

## 3. The features

Each entry lists: what it does · where it goes · design · decisions · team (level per `helper-agents.md`) · tests ·
GPU use · done when.

### Feature 1. Discover and download

- **What it does:** a Discover page that searches Hugging Face for GGUF models, lists each repository's quantizations
  with size and a fits / partial / likely-OOM verdict for your GPUs, and downloads the chosen files into the models
  folder (`C:\LLM` by default) with resume and checks. My Models picks the new files up by itself (it already watches
  the folder). Replaces the "Planned for a later version" page (`App.tsx` line 97).
- **Where:** new `src/main/discover/` (search, file listing, download manager, IPC), new
  `src/renderer/src/pages/DiscoverPage.tsx` and a store. Reuses `hfUrl` and `expandShards` from `main/remote/models.ts`
  (move the shared parts to `src/shared/` or `main/models/` without changing their behaviour), `estimateMemory` from
  `main/models/estimate.ts`, and the GGUF reader in `main/models/gguf.ts`.
- **Design:**
  - Search uses the Hub API (`/api/models?filter=gguf&search=…`, sorted by downloads or recent) and the repo tree for
    file sizes. Split shards are grouped as one choice; `mmproj` and MTP draft files are offered next to the model.
  - **Fit verdict before download:** read only the GGUF header with an HTTP range request (the first few MB) to get
    architecture, layers, context and tensor sizes, build a `ModelEntry` from it, and run the existing
    `estimateMemory` with the user's default load settings. Without the header the verdict falls back to file size.
  - **Download:** several parallel range connections per file, a `.part` file beside the target, resume after a
    break or restart, sha256 check against the Hub's LFS hash, rename into place only when complete. Pause, cancel
    (deletes the `.part` to the Recycle Bin), and a queue. Disk space checked before starting.
  - Gated repos use the Hugging Face token already stored for the vast.ai page (same encrypted store); say so in the UI.
- **Decisions:** none beyond the defaults above.
- **Team:** level 2. Sonnet builds the main side (search, header read, download manager); Antigravity builds the page
  from a clear spec, after the main-side IPC shapes are fixed. Codex reviews. UI follows the RulZ AI Tools design guide
  (read fresh before briefing; tokens go into the brief).
- **Tests (vitest, no network):** Hub search and tree parsing from recorded replies; shard grouping; GGUF header parse
  from a truncated file; resume from a half-written `.part`; checksum mismatch keeps the file out; cancel cleans up;
  out-of-disk refusal.
- **GPU use:** none. An optional "load the downloaded model once" check needs your OK.
- **Done when:** a real small GGUF (under 1 GB) is found, rated, downloaded with one forced interruption and resumed,
  checked, and appears in My Models.

### Feature 2. llama.cpp updater

- **What it does:** Settings shows the installed `llama-server` build number (already read by
  `main/engine/engine.ts`, `parseVersion`) and the newest upstream build. **Update** produces a new build in a new
  folder, tests it, switches the app to it, and keeps the previous build so **Switch back** is one click.
- **Where:** new `src/main/engine/updater.ts` and IPC; `engine.ts` (configured folder, candidate folders); Settings
  page section. If the owner picks download: reuse `releaseDigests` from `main/remote/ops.ts` (move the GitHub lookup to
  a shared module) with the Windows asset names.
- **Design:**
  - Never touch the build in use. The new build goes to e.g. `C:\coding\llama.cpp\build-cuda-b<N>`, the old folder is
    kept, and the app's configured engine folder changes only after the new build passes a smoke test
    (`--version` and `--list-devices` both show the two GPUs). The switch always sets the engine folder in Settings
    explicitly: auto-detect (`engine.ts`, `candidateDirs`) would otherwise keep finding the old `build-cuda` folder.
  - Rebuild path: fetch `ggml-org/llama.cpp` (adding an `upstream` remote once), fast-forward only (stop and tell the user if the fork has diverged; never merge
    or force-push), `cmake` configure and build with the same flags as the README, live log, cancel. Runs from a
    PowerShell child process because MSVC detection fails from Git Bash.
  - Refuse to switch while a model is loaded or a job runs (use the app-wide model lock, `main/modelGate.ts`); offer
    to unload first.
  - Keep the last 2 builds; older ones go to the Recycle Bin only after you confirm.
- **Decisions:** question 1 above.
- **Team:** level 3 (a bad switch stops every model loading, and it runs a build or a downloaded program). The advisor
  reads this section and the update flow before building. Opus builds. Reviews: Codex and Antigravity, plus Grok in the
  background.
- **Tests:** version compare; folder naming; switch refused while loaded; smoke test failure keeps the old build;
  diverged fork stops the update; (download path) checksum mismatch refused. Build runs are faked in tests.
- **GPU use:** the real end-to-end check (build, switch, load a model) needs your OK for the load step. The build
  itself uses the CPU and the CUDA compiler, not GPU compute.
- **Done when:** one real update runs from the app, the new build loads a model (with your OK), and **Switch back**
  returns to the old build.

### Feature 3. Side-by-side chat compare

- **What it does:** a Compare mode in Chat: one prompt goes to two candidates (two models, or one model with different
  sampling, system prompt or LoRA strengths), replies shown in two columns with tok/s. Optional blind mode (A/B,
  revealed after you vote) with an Elo score across sessions, like the Writing benchmark. **Continue with A** turns the
  winning side into a normal chat.
- **Where:** `src/renderer/src/stores/chat.ts` and new compare components; `src/main/chat/service.ts` for running two
  requests; Elo code shared with `src/main/wbench/` / `shared/writingBench.ts` (reuse, don't copy).
- **Design:**
  - The app-wide model lock (`main/modelGate.ts`) allows one model *job* at a time on the computer. A compare is one
    job: it takes the lock once (a new `compare:` holder) and runs both candidates inside it. Nothing else (a chat, a
    batch run, a phone job) runs meanwhile, and a compare waits for them.
  - Candidates on the same model with different sampling or adapter strengths run without reloading (per-request
    sampling and `lora` already exist). Two different models: both answer at the same time if both are loaded (for
    example one per GPU), otherwise one after the other, with a note that the second waits for its load.
  - Each compare session is saved like a chat, with both columns and the votes.
- **Team:** level 2. Sonnet builds; Codex reviews.
- **Tests:** two-candidate run ordering under the model lock; blind label shuffle and reveal; Elo update reuse;
  "continue with A" produces a valid chat file.
- **GPU use:** a real run with two models needs your OK.
- **Done when:** a compare of a base model against the same model with a LoRA, and of two different models, works,
  and votes show up in the scoreboard.

### Feature 4. Chat export and chats as training data

- **What it does:** export a chat (or a folder of chats) as Markdown or JSON. Mark replies as good (thumbs up) and
  export marked replies as `train.jsonl` (SFT) and `pairs.jsonl` (DPO: the reply you kept over the ones you
  regenerated away, and your edited version over the model's), with a `manifest.json`, in the formats Writing mode and
  RE mode already export, so RulZ LLM Trainer reads them as they are.
- **Where:** new `src/main/chat/export.ts`; small additions to the chat file format (`main/chat/conversations.ts`,
  `shared/types.ts`: a rating per message; older chats read as unrated); export menu in the chat list and header.
  Reuse the JSONL writers from `main/novel/store.ts` / RE export instead of new ones.
- **Design:** branches and regenerations already exist in a chat; a regenerated-away reply becomes the rejected side
  of a pair. Thinking goes into `reasoning_content`, like RE export. Email addresses are replaced, like RE export.
  Export goes to a new folder you pick, never inside app data.
- **Team:** level 1. Sonnet builds; Codex reviews (Sonnet's builds always get a review).
- **Tests:** Markdown and JSON round trip; SFT and DPO rows from a chat with branches, edits and regenerations; old
  chat files without ratings still load; email scrub.
- **GPU use:** none.
- **Done when:** an exported file loads in RulZ LLM Trainer's data reader without errors.

### Feature 5. Fast resume of long chats (saved prompt cache)

> Built differently: with llama-server's `--cache-disk` in `src/main/engine/promptCache.ts` (section 2). The slot-file
> design below was not used.

- **What it does:** when you leave a long chat or Writing project, the model's processed context is saved to disk;
  when you come back on the same model and settings, it is restored instead of processing the whole context again.
- **Where:** `src/main/engine/args.ts` (start `llama-server` with `--slot-save-path` in an app folder; your build
  has the flag); `src/main/chat/service.ts` and the Writing request path; a cache index and cleanup in a new
  `src/main/engine/slotCache.ts`; Settings for size limit. Save and restore are `POST /slots/{id}?action=save|restore`
  calls the app makes to its own `llama-server` directly. They are not in the API server's proxy list and stay out of
  it, so other programs cannot read or overwrite cache files.
- **What it does not help:** while a model stays loaded, llama-server already reuses the processed context
  (`--cache-reuse 256` is passed today). The gain is only after an unload, an app restart or a model switch.
- **Spike first (before any build):** by hand, on one long chat (about 30k tokens), measure save time, restore time
  and file size against simply reprocessing. Needs the owner's GPU OK. If restoring is not clearly faster, or the
  files are too large, drop the feature and say so.
- **Design:**
  - **When to save:** right before the app unloads the model (manual unload, idle unload, "unload previous", auto-unload
    from feature 8, app quit), not "when you leave a chat": by then another chat or an API request may have used the
    slot. Before saving, the app reads the slot's state (`GET /slots`) and saves it only if its prompt still starts with
    the chat's own text, and records which chat it belongs to. With several parallel slots each is checked on its own.
  - A saved cache is only valid for the exact same model file, load settings (context, KV cache types, adapters,
    draft) and llama.cpp build. The index records all of these plus a hash of the prompt it covers; any difference means
    it is not used. A wrong match must never be possible, because it would give wrong replies silently.
  - Files are large (often several GB for long contexts). A size cap (default e.g. 20 GB) evicts the oldest; deleting a
    chat deletes its cache; a cache older than its llama.cpp build is dropped.
  - Only for chats above a length threshold (e.g. 8k tokens), and only on this PC, not rentals or OpenRouter.
- **Team:** level 3 (wrong-cache risk and file deletion). The advisor reads the validity rules before building. Opus
  builds. Reviews: Codex and Antigravity, plus Grok in the background.
- **Tests:** validity key changes with every listed setting; mismatch never restores; cap eviction; chat delete
  removes cache; build change drops caches. Server calls faked.
- **GPU use:** the real measurement (time to resume a 30k-token chat with and without the cache) needs your OK.
- **Done when:** a long chat resumes measurably faster, and a changed setting correctly skips the cache.

### Feature 6. Document folders (RAG)

- **What it does:** attach a folder (notes, PDFs, code, Markdown) to a chat or a Writing project. The app splits the
  files into chunks, indexes them with an embedding model, and for each message adds the most relevant chunks to the
  request, with the source file and place shown under the reply. The index updates when files change.
- **Where:** new `src/main/rag/` (chunking, index store, retrieval, folder watch); the PDF text reader in
  `src/main/pdf/`; the embeddings route already in `apiServer.ts` / llama-server's `--embedding`; chat request
  assembly in `main/chat/context.ts`; a side-panel section to attach folders and show what was used.
- **Design:**
  - An embedding model runs as its own small `llama-server` instance (`--embedding`), on the CPU by default (owner's
    choice), so it does not take VRAM from the chat model. Feature 8 handles the case where it must go on a GPU.
  - Index stored per folder in app data (vectors in a flat binary file plus a JSON chunk list); a few thousand files
    need no vector database. Changed files re-indexed by modification time and hash.
  - Retrieved chunks get a token budget inside the existing context fitting, so they never push the chat out of the
    context; the Context view lists them.
  - Read-only on your files; never sends anything off the PC (OpenRouter chats get the chunks only if you allow it).
- **Decisions:** question 2 above. Principal-engineer question for the advisor before building: the index file format
  and how it is versioned and rebuilt.
- **Team:** level 2. Sonnet builds the indexing and retrieval; a second Sonnet instance (separate files) builds the
  UI. Codex reviews; Antigravity second review because of size.
- **Tests:** chunking of Markdown, code and PDF text; re-index on change; retrieval order on a small fixed set with a
  fake embedder; token budget respected; index rebuild on format version change.
- **GPU use:** none if the embedder runs on the CPU. Real end-to-end with a chat model needs your OK.
- **Done when:** questions about a folder of your own notes get answers that cite the right files.

### Feature 7. Command-line tool

- **What it does:** `rulz-llm` in a terminal: `list`, `status`, `load <model> [--mode coding]`, `unload`, `chat`
  (interactive or one prompt from a pipe), `bench`, `export`. It talks to the running app's API server, so scripts,
  scheduled tasks and agents can drive models without the window.
- **Where:** new `apps/rulz-llm-suite/cli/` (a small Node script bundled with the app, plus a `rulz-llm.cmd` shim the
  installer can put on PATH as an option). Uses only existing API routes (`/v1/models`, `load-config`, `unload`,
  `/v1/chat/completions`, RE batch routes). If a route is missing for `list` with load state, add one read-only route.
- **Design:** reads the port and API key from the app's settings file, or from flags; clear errors when the app is not
  running; `--json` output for scripts.
- **Team:** level 1. Codex builds (self-contained Windows build, interfaces named in the brief); Sonnet reviews.
- **Tests:** argument parsing; each command against a fake API server; app-not-running message.
- **GPU use:** none in tests. A real `load` needs your OK.
- **Done when:** `rulz-llm load`, a piped `rulz-llm chat` and `rulz-llm unload` work against the running app.

### Feature 8. VRAM-aware auto-unload

- **What exists today (checked in code):** the **unload previous model** setting unloads every other model on the same
  host, all or nothing (`instances.ts`, around line 400, with a `keep` list for batch runs); a load is refused when that
  would unload a model in use (`index.ts`, around line 1062); and the memory estimate already knows how much would be
  free if given models were unloaded (`freeMemory(cfg, kept)` in `index.ts`). With the setting off, a load goes next to
  the other models even when the estimate says it won't fit.
- **What it does:** New behaviour: when the estimate says a load won't fit, the app picks the
  least recently used idle models whose memory would make it fit and asks "Unload X and Y to load Z?" (or does it by
  itself, if you choose). Models in use by a chat, a batch run, the API server or a phone job are never picked.
- **Where:** `src/main/engine/instances.ts` (the load path around lines 387 to 408, which already decides what to
  unload); `main/models/estimate.ts` for per-model memory; last-used time per instance; a prompt in the load dialog and
  a reply code for the API server (so other apps get a clear refusal or the unload happens per the setting).
- **Design:**
  - Fit is decided **per GPU**, not on the total: unloading a model on GPU 0 does not help a load pinned to GPU 1. Only
    models that free memory on the GPUs the new load needs are candidates.
  - Runs inside the same per-host load queue, so two loads can't both decide on the same free memory. After the
    unloads, free VRAM is read again (nvidia-smi) before the load starts; if it still won't fit, the load stops with a
    clear message instead of going ahead.
  - Uses measured VRAM where the benchmark has it; `keep` lists stay respected; the existing in-use counter decides
    "idle".
  - **The API server never unloads by itself by default:** with no one to ask, a request whose model won't fit is
    refused with a clear reply code, in line with the app's rule that it never changes what is loaded without you. An
    opt-in setting can allow it.
- **Decisions:** question 4 above.
- **Team:** level 3 (core loading logic other apps depend on). The advisor reads this design before building. Opus
  builds. Reviews: Codex and Antigravity, plus Grok in the background.
- **Tests:** picks least recently used first; never picks an in-use or kept model; refuses cleanly when nothing can
  make it fit; two overlapping loads; API reply codes.
- **GPU use:** a real check with two models on one GPU needs your OK.
- **Done when:** loading a model that doesn't fit offers the right models to unload and then loads without an
  out-of-memory crash.

### Feature 9. Voice in and out

- **What it does:** push-to-talk dictation (a mic button and a hotkey) in Chat, Writing and Adventure, transcribed on
  this PC with whisper.cpp; and, if chosen, read-aloud of replies and Adventure passages.
- **Where:** new `src/main/voice/` (whisper.cpp server process, model files, optional TTS process); mic capture in the
  renderer; settings for model, language, device and hotkey.
- **Design:** whisper.cpp runs as its own server process like `llama-server` (a small model such as `base.en` or
  `small` runs fine on the CPU; a GPU is optional). Getting the whisper.cpp build reuses feature 2's
  download-and-check code. Audio stays on the PC.
- **Decisions:** question 3 above.
- **Team:** level 2. Sonnet builds; Codex reviews.
- **Tests:** process start and stop; transcription request and reply handling with a fake server; hotkey and mic
  permission errors.
- **GPU use:** none if on the CPU; GPU use only with your OK.
- **Done when:** dictating a paragraph into Chat and Writing works, and (if chosen) a reply is read aloud.

## 4. Checks for every feature

- `npm test` and `npm run typecheck` in `apps/rulz-llm-suite` pass; new code has unit tests as listed.
- The orchestrator reads every diff and runs the tests itself; agent reports are not taken as proof.
- UI changes follow the RulZ AI Tools design guide (tokens and components by name).
- README feature list and the wiki's LLM Suite pages updated in the same ship (the README is also behind on Guided
  writing, 0.52.0 to 0.61.0; fold that in with the first ship).
- Nothing runs on a GPU without the owner's yes for that job.

## 5. Rough size

| Feature | Effort | Level |
| --- | --- | --- |
| 1 Discover and download | Medium | 2 |
| 2 llama.cpp updater | Medium | 3 |
| 3 Side-by-side compare | Medium | 2 |
| 4 Chat export / training data | Small | 1 |
| 5 Fast resume | Medium | 3 |
| 6 Document folders (RAG) | Large | 2 |
| 7 Command-line tool | Small to medium | 1 |
| 8 VRAM-aware auto-unload | Small to medium | 3 |
| 9 Voice | Medium to large | 2 |
