# RulZ LLM Suite

A Windows desktop app for running local LLMs, modelled on LM Studio's feature set. Models run in your own
llama.cpp build (`llama-server.exe`), one process per loaded model, bound to `127.0.0.1`.

**Documentation:** setup, guides and troubleshooting are in the [wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/LLM-Suite).
The next features are planned in [docs/feature-plan-2-2026-12.md](docs/feature-plan-2-2026-12.md).

| Dark (default) | Light |
| --- | --- |
| ![Chat in the dark theme](docs/screenshots/chat-dark.png) | ![Chat in the light theme](docs/screenshots/chat-light.png) |

![Loading a model: context length, GPU offload and a memory estimate](docs/screenshots/load-model.png)

![My Models: the GGUF files in your models folder](docs/screenshots/my-models.png)

![First launch: Choose your look](docs/screenshots/choose-your-look.png)

<sub>Screenshots use demo content: made-up chats and header-only model files.</sub>

## Features

- **My Models** — scans a folder (default `C:\LLM`) for `.gguf` files, reads GGUF metadata (architecture,
  parameters, quantization, trained context, layers), pairs vision projectors (`mmproj`) and MTP draft files with
  their model, joins split shards, and watches the folder for changes.
- **Discover** — searches Hugging Face for GGUF models, lists each repository's quantizations (split shards as one
  choice, projectors and MTP draft files as extras) with a fits / partly on CPU / won't fit verdict for your GPUs,
  read from the GGUF header before anything is downloaded, and downloads into the models folder
  (`<models folder>\<owner>\<repo>\`): several connections per large file, pause, resume (also after a restart),
  a free-space check, and a sha256 check against the Hub before the file is added; a file is never overwritten, and a
  partial or bad file goes to the Recycle Bin. Gated repositories use the Hugging Face token set on the vast.ai page.
- **Model update notices** (0.71.0) — **Check for updates** on My Models compares your models with the Hugging Face
  repositories they came from and marks the ones with a newer version there (**Update**: a re-uploaded quant, a fixed chat
  template) or whose files were taken down (**Removed upstream**; yours keep working). A model's details show the
  repository, what changed and **Download update**: the new files download beside the old ones, are checked against the
  Hub's sha256, and only then do the old files go to the Recycle Bin (unload the model first; if Windows still refuses,
  the checked download waits until you resume it). Files that Discover downloaded are compared by their sha256, kept
  when the download finished; a model from elsewhere counts when it sits in `<models folder>\<owner>\<repo>\`, and is
  compared by size only. Projectors and draft files are checked when Discover downloaded them. **Settings ▸ Check for
  model updates once a day** (off at first, because it tells Hugging Face which repositories you have) runs the check
  in the background. The last result is kept in `%APPDATA%\RulZ LLM Suite\model-updates.json`.
- **Model loading** (`Ctrl+L`) — context length, GPU offload (auto-fit / all / N layers), MoE expert offload
  (`--cpu-moe` / `--n-cpu-moe`: keep all experts, or those of the first N layers, in system RAM while attention stays
  on the GPU) and custom tensor overrides (`--override-tensor`), single-GPU, split across GPUs, or one GPU filled first up to an optional limit in GB (the rest on the other GPUs, then system RAM), flash attention, KV cache quantization, threads, batch sizes, mmap/mlock, chat template override and
  extra arguments; per-model saved defaults; memory estimate with a fits/partial/likely-OOM verdict; load progress;
  live server log; several models loaded at once. The window opens on the last model used, and its filters stay set across restarts.
  - **A llama.cpp build per model** (0.73.0): **llama.cpp build** in a model's advanced load settings (My Models or the
    load dialog, also per mode) pins it to one build: the app's engine (the default), a build the llama.cpp updater made,
    the build used before the last switch, or any folder with `llama-server.exe`. A pinned model keeps loading with its
    build when the app's engine is updated or switched, and **Clean up** never offers a pinned build. If the pinned folder
    stops working, the load says so and names the folder instead of falling back. The engine options (automatic GPU
    cache, faster repeated text) are asked of the pinned build. Rentals always use the build that matches the app's
    engine, and the API server's load settings never show or change the folder.
  - **Make room by unloading idle models** (0.64.0): with **Unload the previous model** off, **Load** and **Reload**
    check whether the model fits in GPU memory, GPU by GPU (with benchmark measurements where there are some). If it
    won't, and unloading idle models on this PC would make room, the app asks "Unload X and Y to load Z?" (least recently
    used first): **Unload and load**, **Load anyway** (as before) or **Cancel**. Models in use by a chat, a batch run, an
    API request or lease, or a phone job are never offered, and the choice is checked again just before anything is
    unloaded. Free memory is read again after the unload; if the model still won't fit, it is not loaded. CPU-only loads
    and rentals are never asked about; when nvidia-smi can't be read, the load goes as before. Opening a chat or a
    writing job with a model that is not loaded yet loads it as before, without asking.
  - **Inkling 2 Mini (loop model) GPU split** (0.39.0): llama.cpp divides this model's cache slots, not its weights, over the GPUs, so a plain `--tensor-split 55,45` puts every layer on the first GPU. LLM Suite converts your split (or, with two or more GPUs and an automatic split, the free memory of each GPU) so the weights land as the percentages say, and shows the value it passes under **GPUs**. Inkling models also need a large prompt scratch buffer that grows with context length and micro-batch size; the memory estimate counts it and, when it does not fit, says which micro-batch (512 down to 32) would. Your settings are never changed for you.
  - **Settings per mode** (0.33.0): each model can have its own load settings, sampling and system prompt for Chat,
    Coding (0.35.0, used by RulZ Coding Agent), Reverse engineering, Adventure and Writing (**My Models**, pick a model, **Settings for**). Anything a mode leaves
    out stays as it is without it. The load dialog has **Settings for** (called Load for before 0.70.0) and, for a mode, its **Own sampling** (0.34.1).
    **API server sampling** is only for other programs and is set for all modes. When a model is loaded with other settings than the
    mode wants, a bar offers to reload it; it never reloads by itself. Existing chats, sessions and Writing projects keep
    their settings.
  - **Speculative decoding**: a draft-head sidecar next to the model (`mtp-*.gguf`, or eagle3/dflash/dspark) is
    detected and used automatically (`--spec-type draft-<kind>`), with a per-model switch and draft length.
    MTP layers built into the model file (Qwen3.5+ "MTP" GGUFs) are detected too and preferred. A **Draft model**
    picker can choose built-in layers or any draft file in the models folder instead.
  - **LoRA adapters**: adapter GGUFs anywhere in the models folder are offered for every model with the same
    architecture, with a warning when an adapter names a different base model. Tick one or more in the load form, each
    with a default strength (`--lora`; the strengths are set right after loading). Their size counts toward the memory
    estimate. A path containing a comma can't be passed to llama.cpp; rename it.
- **My Models ▸ Adapters** — lists the adapter files with architecture, size, LoRA alpha and base model, and which
  models they go with. **Convert PEFT adapter** turns a Hugging Face PEFT folder (`adapter_config.json` +
  `adapter_model.safetensors`) into a GGUF in the models folder with llama.cpp's `convert_lora_to_gguf.py`, found next to
  the llama.cpp build the app uses. Python with `torch`, `safetensors` and `transformers` is needed. Give a base model
  folder (only its `config.json` is read) or a Hugging Face model id; with neither, the converter reads the base named in
  `adapter_config.json` from the Hub.
- **Quantize** (0.79.0) — **Quantize** on My Models (or **Quantize…** in a model's menu) makes smaller GGUF files with
  llama.cpp's `llama-quantize`, found next to the `llama-server` the app uses: pick a model of the library (F16, BF16,
  F32 or Q8_0 is best) or a Hugging Face folder (converted first with `convert_hf_to_gguf.py`; Python with llama.cpp's
  requirements is needed), and tick any number of types (Q8_0 down to IQ1_M), each with a rough size. An importance
  matrix can be a file you have, or made with `llama-imatrix` from a text file you choose (this runs the model, on the
  GPUs unless you set GPU layers to 0); the smallest IQ types need one. Files are named `<name>-<TYPE>.gguf` and written
  next to the source (or a folder you pick); each is built in a hidden folder and moved into place when done, so a
  stopped or failed run leaves nothing half-written in the library, and an existing file is never replaced.
  **Measure quality** (0.87.0, off at first) then measures what each new file lost, with llama.cpp's `llama-perplexity` (build
  that target too; without it the option is greyed out): the source is run once over a text you choose, and each new
  file is run over the same text and compared with what the source predicted. Per file, next to its size, the dialog
  shows the mean KL divergence with its uncertainty (0 is identical, lower is closer to the source), how often the file
  picks the same most likely next token as the source, the perplexity ratio (file / source) and the 99.9th-percentile
  KLD; the numbers are saved and shown in the model's details, and the app gives no verdict on them. Measuring runs the
  models (the GPU memory and loading time of the source and of each new file, on the GPUs unless GPU layers is 0) on 8,
  16 or 32 chunks of 512 tokens, and writes a temporary file next to the outputs that is always deleted: about 0.25 GB
  for 16 chunks of a 32,000-token vocabulary, 2 GB for 262,000 tokens; that much free space is needed. Choose ordinary
  prose of a few tens of thousands of words that was not used for the importance matrix (the wikitext-2 test file is
  the usual choice). A failed or stopped measurement leaves the finished files as they are.
- **Load-settings benchmark** — **Benchmark** on My Models runs the same prompts over every combination of the settings
  you pick (GPU layers, GPU split, MoE offload and the automatic GPU cache, KV cache type, draft tokens, faster repeated
  text, llama.cpp build, context length, batch and micro-batch sizes; at most
  48 combinations), starting from the model's saved settings. Since 0.87.0 each combination is timed on up to three kinds of text
  the model writes: **conversation** (a chat answer to a practical question, in the model's own chat template, or as
  plain "User: … Assistant:" lines when the template cannot be applied), **structured** (more records of a JSON list)
  and **prose** (the next part of a short story). Each prompt is 512, 2048 or 8192 tokens: made-up notes in which no
  passage repeats, cut with the model's own tokenizer, then a tail of a few hundred tokens that sets up what to write.
  A prompt made of one repeated sentence, as older runs used, is the best case for draft tokens and faster repeated
  text and overstates both. Conversation and prose are sampled at temperature 0.6 with a fixed seed, structured text at
  temperature 0; end-of-text is ignored. For each combination it loads the model, sends an untimed warm-up and then the
  timed requests (the repeats for each kind), and tables load time, time to first token, prompt tok/s, generation
  tok/s per kind (median of the repeats) and as the mean of the kinds, draft acceptance and peak VRAM (nvidia-smi
  sampled every ~0.5 s, minus what was in use before the load) next to the memory estimate. Combinations the
  estimate calls likely out of memory can be skipped. The row with the best mean is marked fastest; a row whose mean
  lies within the spread of the fastest row's repeats is marked about as fast, and a row whose repeats differ by more
  than 10% of their median is marked noisy. **Save as defaults** stores a row's settings as the model's defaults. A run
  unloads every loaded model first and leaves nothing loaded; runs are kept in
  `%APPDATA%\RulZ LLM Suite\benchmarks.json` (newest 100), and runs saved before the kinds of text still open, marked
  as measured with the old repeated-sentence prompt. **Several models** (0.101.0): tick up to eight local models and one
  Start benchmarks them one after another, each from its own saved settings, then shows them in one table (speed per
  kind of text, prompt speed, time to first token, peak VRAM, context, load time). A failed model does not stop the rest,
  and Stop ends the whole queue. The table compares speed and memory, not answer quality.

  Measured VRAM corrects the load estimate for this PC. The note under **Estimated memory** tells you whether the
  number was measured or corrected from benchmark results. The verdict follows the measurement in both directions.
  A measurement may read low for prompts longer than the benchmark's prompt. Removing a benchmark run removes its
  measurements from the estimate.
- **Chat** — streaming replies, collapsible reasoning ("thinking") blocks, Markdown with tables, LaTeX and
  highlighted code, image, PDF, Word, Excel, PowerPoint (0.96.0) and text-file attachments (drag-drop / paste), copy, edit, regenerate, continue, branch,
  delete (with undo); per-chat adapter strengths (on/off and 0–2 in the side panel, applied per request without
  reloading; a change makes the model process the chat again from the start); a note typed while the model replies is sent now (stopping the reply, keeping its thinking) or
  after it; tok/s, time-to-first-token and token stats; context usage meter with "truncate middle" or "stop" overflow
  policy; folders, pinning, search by title and inside every chat, and **Ctrl+F** in the open one (0.99.0); **project settings** on a folder (0.104.0): instructions, a preset, document folders and a preferred model that every new chat made with the folder's **+** starts with; a **Draw** button on Mermaid code blocks that shows the diagram (0.105.0, works offline); per-chat system prompt, sampling and thinking settings (on/off, reasoning effort,
  thinking budget); presets; JSON-schema structured output. A message sent while its model is still loading waits for
  that load. Samplers for fiction: DRY (stops the model repeating earlier passages, with sequence breakers such as
  character names), XTC (now and then skips the likeliest tokens for fresher wording) and an avoid-words list (sent as
  logit bias, so use distinctive words); DRY and XTC can also be set as a model's API defaults.
- **Prompt library** (0.72.0) — save prompts you use often and call them up by typing `/` in the chat box (`/sum`
  lists those whose title starts with or contains "sum"; arrow keys and Enter or Tab pick one). A prompt can have fields,
  written `{{name}}` or `{{name|default}}`: picking it asks for them, then puts the finished text in the box, where you
  can still change it before sending. `{{date}}`, `{{time}}` and `{{clipboard}}` fill themselves. The library (the book
  button by the chat box, or **Save as prompt** on any message you wrote) adds, edits and deletes prompts, and imports or
  exports them as JSON. The most used prompts come first. Kept in `%APPDATA%\RulZ LLM Suite\prompts.json`.
- **Document folders** (0.80.0) — add folders of notes, Markdown, text, code, PDFs or Word, Excel and PowerPoint files (0.96.0) in **Settings ▸ Document folders**
  and tick them in a chat's settings panel: each message then gets the parts of those files most related to it (6 by
  default, within a token budget), and the reply lists the files and lines they came from. The folders are indexed
  with a small GGUF embedding model you choose (nomic-embed-text, bge-small, multilingual-e5...), run in its own
  `llama-server` on the CPU by default so the chat model keeps the GPUs; the index lives in the app's data (your
  files are only read) and is updated when files change. A **Try a search** box shows what a message would get. Chats
  with OpenRouter models get no parts unless you allow it.
- **Voice** (0.81.0) — dictate with the microphone button (or **Ctrl+Shift+Space**) in the chat box, the scene editor,
  Adventure and the character interview: it records until you click again, and whisper.cpp's `whisper-server` writes
  the words in, on this PC (CPU by default). The speaker button under a reply reads it aloud with llama.cpp's
  `llama-tts` (build that target too) and OuteTTS + WavTokenizer, on the GPU by default; **Read new replies aloud**
  does it for every reply. **Settings ▸ Voice** downloads the whisper.cpp build (CPU or CUDA, from its GitHub
  release, checked against GitHub's sha256), a speech model and the read-aloud models (from Hugging Face, checked
  against their sha256), or uses files you choose.
- **Token probabilities** (0.75.0) — turn on **Token probabilities** in a chat's settings panel and each reply keeps how
  likely every token was, with the model's five likeliest other picks. The **%** button under a reply shows it token by
  token, shaded by how unsure the model was; click a token to see the other picks and their odds, and the fast-forward
  button by one of them opens a branch of the chat where the model took that token instead and writes on from there.
  Models on this PC and rentals (llama-server); not OpenRouter, and not in a reply that offers the model tools.
- **Chat export and training data** (0.63.0) — **Export** in the chat header, a chat's menu or a folder's menu saves
  chats as Markdown (thinking in a collapsed block, attachments named, tool calls summarised) or JSON into a folder you
  pick, never over an existing file. Thumbs up or down rate a reply. **Export training data…** writes `train.jsonl` (SFT:
  replies you rated up, kept after regenerating others, or edited, with your text), `pairs.jsonl` (DPO: the kept or
  rated-up reply over the ones you regenerated away or rated down, and your edit over the model's text) and a
  `manifest.json` into a new folder, in the format RulZ LLM Trainer reads. A training row keeps the earlier replies of
  its conversation, because the Trainer learns from every assistant turn in a row, so a reply that follows one you
  rated down, stopped, or that ended on an error or the token limit is left out of `train.jsonl` (its pairs are still
  exported). Cut-off, stopped, errored and empty replies are never training targets; prompts with images and email
  addresses are left out. Regenerated and edited replies are only recorded from this version on.
  A regenerated reply shows "2 of 3" with arrows to read the earlier versions (0.98.0). On the last reply, **Use this
  reply** makes the version you are reading the chat's reply: the model sees it next, and the export treats it as kept.
- **Easier screens** (0.70.0) — an audit of the loading screens, Settings, Developer, Writing and Adventure against the
  RulZ AI Tools design guide. The model picker shows **Fits in VRAM** (or the other verdicts) next to **Load model**, and
  its switch says what it does: **Save as this model's default settings**. Settings has **On this page** links, the
  default load settings sit under **Models** and save as you change them (no **Save load defaults** button any more).
  The Writing status bar reads "12 words in this scene · 340 in the chapter · 5,120 in the book", and the writing
  actions are grouped as Write, Change the selected text and Review; a greyed-out button says why when you point at it.
  The Developer page says where RulZ Coding Agent's **Coding** settings are. Keyboard: every setting is named by its
  label for screen readers, tabs and option rows move with the arrow keys, Esc also stops a Writing action or an
  adventure passage, 1 to 4 pick an adventure choice (now written under the choices), the page buttons show their
  Ctrl+number, and rows on **My Models** open with Enter.
- **Engine options of the llama.cpp fork** (0.69.0) — three additions of the fork (b13411 or newer) now have their own settings
  instead of needing **Extra arguments**. Good to know:
  - **Automatic GPU cache**: a choice in **MoE expert offload** for models with experts. When the whole model fits in VRAM nothing
    changes. Otherwise the experts stay in RAM and the free VRAM holds the ones used most, which can be a lot faster than
    **All experts on CPU**. It takes almost all free VRAM, so it works best with a set context length, batch and micro-batch left
    on default and GPU offload on Auto. The estimate counts the experts as being in RAM and the rest of the free VRAM as the cache.
  - **Remember the cached experts** (0.88.0): a switch under **Automatic GPU cache**, on by default. A new cache is empty, so the
    first replies after a load are slower while it fills. With the switch on, the cache starts with the experts it held when the
    model was last unloaded or the app was closed. Loading takes a little longer, because those experts are read first. Which
    experts they were is kept per model in `%APPDATA%\RulZ LLM Suite\expert-cache` (small files without weights): the app asks
    the server to write the file before it unloads the model, and the server only uses a file of the same model. It needs a build
    of the fork that has `--moe-cache-file`; with another build the load log says so and the cache starts empty as before.
    Benchmark runs never read or write the file.
  - **Free VRAM** / **Take VRAM back**: a button on the loaded model's chip in the top bar gives the cache back to the GPU (for a game or
    another model) and takes it again later. Replies are slower while it is given back (with a fork build older than b13413 also for a while after: its cache starts empty and fills as the model writes), and a model that is running keeps running. If the
    VRAM is taken by another program meanwhile, taking it back is refused and the model works without the cache until you try again.
  - **Faster repeated text**: a switch (off by default) next to the speculative decoding settings. It copies longer passages that
    already appeared in the chat, so repeating long text or code is faster; new writing gains nothing, short edits can be a little
    slower, and the output quality is unchanged.
    It also works together with a draft head (MTP and others).
  - Rentals never use these options. With a llama.cpp build that does not have them, or when an extra argument (`--cpu-moe`,
    `--n-cpu-moe`, `--moe-cache-*`, `--spec-type`) or the matching `LLAMA_ARG_*` environment variable already decides, the option
    is left out, the form says so and the load log has a line for it. A load never fails because of them.
- **Decensor** (0.94.0) — a load setting next to **Faster repeated text**, off by default. It removes the model's refusals at run time by
  projecting out its refusal direction, using a small "refusal map" (200 KiB to 1.3 MiB) per model. **On** lets the build work the
  map out from the loaded model on its first load (about 3 seconds for a 7B model, up to about 25 seconds for a 27B; nothing is
  downloaded) and keep it in `%LOCALAPPDATA%\llama-decensor`; **Use a map file** takes a `.gguf` map you pick. **Strength** (0.1 to
  2.0, 1 by default) says how much is removed. It needs next to no VRAM, and it is skipped for embedding models. Like the other
  options of the fork it is left out, with a note in the load log, when the build does not have it, when the map file is missing
  or not a `.gguf`, or when an extra argument (`--decensor`, `--auto-decensor`, `--decensor-strength`, `--control-vector`,
  `--control-vector-scaled`) or `LLAMA_ARG_DECENSOR` already decides; rentals never use it. **Settings ▸ Engine** shows the map
  folder with **Open folder**. A load never fails because of it.
- **Fast resume** (0.68.0) — when a model on this PC is unloaded or the app closes, llama.cpp writes the long prompts it has
  processed (8,000 tokens or more) to disk. After the next load with the same model and settings, a long chat or Writing
  project continues without being read all over again. It is on by default, with a limit of 50 GB (the files used longest ago go
  first, and 10 GB of the drive stay free): **Settings ▸ Fast resume** has the switch, the limit, the space used and
  **Clear saved chats**. Good to know:
  - It needs llama.cpp build b13375 or newer; with an older build models load as before and the settings say so.
  - The files are in `%APPDATA%\RulZ LLM Suite\prompt-cache` and hold the text of the chats, unencrypted. Prompts that other
    programs send through the API server are saved too.
  - Deleting a chat, compare, adventure, Writing project or writing benchmark also deletes every saved file that may hold its
    text. Other chats that used the model in the same session can lose their files with it; they are only processed again.
  - Each loaded model can add at most 16 GB, which is set aside for it inside the limit. When too little is left for another
    model, that one saves nothing.
  - Unloading can take longer (the model shows **Saving long chats**), at most about a minute; closing the app waits about 20
    seconds at most. Nothing is saved at a Windows logoff, after a crash of the app or when a model is ended by force.
  - Chats with LoRA adapters are saved only when every adapter runs at strength 1.
  - It is off for a load whose extra arguments or `LLAMA_ARG_*` variables set `--cache-ram` or `--cache-disk` options, for
    embedding and reranking loads, benchmarks, rentals and OpenRouter models.
- **Compare** (0.67.0) — **Chat ▸ Compare** sends one prompt to two candidates and shows the replies side by side, each
  with its tokens per second. A candidate is a local model with its own sampling (temperature, top-p, reply length), system
  prompt and adapter strengths, so it can be two models, or one model against itself with a different temperature, prompt
  or LoRA strength (the model loads once; an adapter you do not tick runs at strength 0). A compare is one model job: it
  takes the app-wide model lock once, so chats, batch runs and Writing wait. Two models that are both loaded (say one per
  GPU) answer at the same time; otherwise B answers after A, and the column says it waits for its model to load. **Blind
  mode** shuffles the sides each turn as A and B and shows the names after you vote (A, B, tie or skip). Each new prompt
  goes to both sides, each keeping its own history. Votes feed an Elo **Scoreboard** across all your compares (the same rating
  as the writing benchmark's). **Continue with A / B** turns that side into a normal chat with its model, settings and
  replies. Compares are saved like chats (both columns and the votes), and can be reopened and deleted.
- **Judge model** (0.76.0) — **Judge…** in a compare or a writing benchmark run lets a model of your choice (on this PC,
  a rental or OpenRouter) read both answers to each prompt and say which is better, with a one-line reason. It can ask
  in both orders (on by default): a judge that changes its mind when the answers are swapped gives a tie. You can say
  what to judge on. Verdicts are kept beside your votes, never in place of them: a blind turn or pair shows the judge's
  verdict after you vote, the run shows how often the judge agreed with you, and the scoreboards switch between **Your
  votes** and **Judge's verdicts**. Judging runs in the background, one pair at a time, so chats get the model between pairs.
- **Datasets** (0.74.0) — a dataset generator on its own page (the database icon). Give it inputs (one per line, or a
  `.jsonl`, `.csv` or `.txt` file whose columns become fields), a prompt with `{{fields}}`, an optional system prompt, one to
  four models (each with its temperature and reply length) and one to four outputs per input. The run writes them one at a
  time in the background (model by model, so each loads once), and between outputs a chat or another job can use the
  model; when something else holds it the run waits. Keep, reject or edit each output; filters show the undecided, kept,
  rejected and failed or cut-off ones, and those can be written again. **Export training data…** writes `train.jsonl`
  (kept outputs, your edited text where you edited), `pairs.jsonl` (each kept output over each rejected one for the same
  input, and your edits over the model's text) and `manifest.json` into a new folder, in the format RulZ LLM Trainer reads;
  the undecided outputs can be included as training rows. Cut-off outputs are left out on both sides of a pair (0.97.0), the same text for
  one input is at most one training row, and email addresses are replaced. Outputs that repeat another of the same input, open like a
  refusal or were cut off are flagged (0.97.0), and the refusals can be rejected together, with Undo.
  **Judge…** (0.102.0) lets a model read the undecided outputs and suggest Keep or Reject with a reason. A suggestion is
  never a verdict: you accept them one by one or all at once, with Undo. An OpenRouter judge first shows how many outputs
  would be sent.
  Runs are kept in `%APPDATA%\RulZ LLM Suite\datasets\`, and a run stopped (or cut short by closing the app) continues
  where it left off.
- **Chat handoff** — at 85% context (or any time via the header button) the model writes a handoff summary and
  a new chat with the same settings continues from it.
- **MCP tools** — configure servers in `mcp.json` (same format as LM Studio / Cursor; stdio `command` or remote
  `url`) on the MCP Tools page. Enabled tools are offered to the model; each call asks for approval unless the
  tool is marked "always allow", and calls and results show inline in the chat.
  - **On-demand tool loading** for large servers (e.g. REA's 207 tools): the model gets a name catalog plus
    `rulz_search_tools` / `rulz_load_tools` / `rulz_unload_tools`, and only loaded tools' full descriptions are
    sent, within a token budget (least recently used are unloaded first). "Auto" switches to this once the
    enabled tools exceed the budget.
  - **Built-in file tools**: read-only `list_directory` and `find_files`, so the model can find exact paths (such as a
    program's `.exe`) before handing them to other tools, `grep`, which searches the text inside files (skipping
    binaries; it asks before searching outside the target's folder and runs in a worker thread, so a slow
    regular expression is stopped after 20 s), and `read_pdf`, which reads or searches the text of a PDF
    (no OCR) in a separate thread.
  - **Web tools** (0.77.0): `web_search` and `fetch_url`, off until you switch them on in **Settings ▸ Web tools**.
    Search goes through DuckDuckGo (no key), the Brave Search API (your key, saved encrypted) or your own SearXNG;
    `fetch_url` reads a page as text, in parts for long pages. It refuses addresses on this PC or the local network
    (also when a name resolves to one, or a page redirects there) unless you allow them. Like every tool, each call asks
    first unless you marked the tool "always allow"; RE auto-approve never covers them, and practice runs never get them.
  - **Python tool** (0.78.0): `run_python`, off until you switch it on in **Settings ▸ Python tool**. The model's code
    runs in Pyodide (Python compiled to WebAssembly, standard library only) inside a separate, locked-down process: it
    sees no files of this PC (only its own in-memory ones, gone after the call), cannot start programs and has no
    network. Each call starts fresh and is stopped at the time limit you set (30 s by default). It asks first like any
    tool; RE auto-approve never covers it, and practice runs never get it.
  - **Tool-result compaction**: once you send a new message, tool results from earlier turns are sent to the
    model as their beginning and end only (the chat still shows them in full); the latest results of the turn in
    progress stay complete.
- **Developer tab: local API server** — OpenAI-compatible (`/v1/models`, `/v1/chat/completions`, `/v1/completions`,
  `/v1/embeddings`, `/v1/responses`) and Anthropic-compatible (`/v1/messages`) endpoints in front of your models.
  A request for a model that isn't loaded loads it with its saved settings; models the server loaded are unloaded
  after an idle timeout. Optional API key, CORS, localhost-only or LAN, and a live request log with token counts.
  **Documents in requests** (0.85.0): a PDF, Word, PowerPoint, Excel or text file sent in a request (an Anthropic
  `document` block, a Chat Completions `file` part or a Responses `input_file` part) is turned into its text before the
  model gets it, page by page for a PDF, and a scanned page goes as a picture to a model that reads images. llama-server
  alone drops or refuses these. A file that cannot be read is answered with `400` and the reason, and the request log
  shows what was read.
  **Request fixes** (0.86.0): the line at the start of Claude Code's system prompt that changes with every conversation
  is pinned and tools keep the order they were first sent in, so the model server does not read the whole system
  prompt and tool list again for each new conversation; an effort level the model's chat template refuses (llama-server
  answers `400`) is sent as the nearest level the model has, in the app's own chat too; and **Leave room for the
  answer** (on by default) stops thinking while part of the reply's token limit is left, so a reply no longer ends
  without an answer. The request log shows each change.
  `GET /v1/models/{id}/load-config` returns a model's saved load settings, and `POST` with
  `{ "config": { … }, "reload": true }` changes them (other apps, like RulZ Coding Agent, use this). `POST` accepts only
  context length, GPU layers, MoE expert offload (`cpuMoe`: `"off"`, `"all"` or a layer count; a change of `cpuMoe` alone turns
  `moeCache`, the automatic GPU cache, off), `moeCacheKeep` (remember the cached experts, 0.88.0), flash attention,
  `ngramSuffix` (faster repeated text),
  KV cache types, parallel slots, the GPU split (mode, main GPU,
  per-GPU proportions, and `fillLimitGb` for mode `"fill"`), whether the vision projector runs on the CPU (`mmprojOnCpu`), the model's sampling
  defaults (`sampling`: any subset, merged value by value; `null` clears one), LoRA adapters (`adapters`: a list of
  `{ "id", "scale" }` with ids from `adapter_choices`; `[]` removes them) and the draft (MTP) settings, including which draft (`draftFile`: `null` for automatic,
  `"builtin"`, or the id of one of `draft_choices`). File paths and extra arguments stay app-only. A loaded model
  restarts with the new settings unless `"reload": false`; `"dry_run": true` only returns the memory estimate for the
  changed settings. Replies include the GPUs, `moe_layers` (layers with experts; `null` for dense models), whether the model has a draft head, what automatic uses
  (`default_draft`), the drafts that can be picked (`draft_choices`, by path relative to the models folder), the
  adapters that can be picked (`adapter_choices`: id, name, size, base model, alpha and whether the base matches), and
  the memory estimate. A chat-completions request may also carry llama.cpp's own `lora` field (`[{ "id", "scale" }]`,
  ids in load order) to set adapter strengths for that request. `POST /v1/models/{id}/unload` unloads every running instance of a model (replying with how many it
  `unloaded`), so a client can free the memory when it is done with a model.
  `GET /v1/moe-cache` lists the loaded models that have an automatic GPU cache (`state` `active` or `released`, `configured_mib`,
  `reclaimed_mib`), and `POST /v1/moe-cache` with `{ "action": "release" }` gives their VRAM back, `"restore"` takes it again; add
  `"model": "<id>"` for one model. The reply is 200 with `ok` true only when every change worked (`ok` and `error` are also per model),
  for example:
  `{"object":"moe_cache","ok":true,"models":[{"id":"qwen-moe","state":"released","configured_mib":7661,"reclaimed_mib":7661,"ok":true}]}`.
  A model on a rental or at OpenRouter gets 409, as does a model without a cache; like an unload it is refused with 503 while a job holds the model.
  Settings per mode for other apps (0.35.0, Coding and Reverse engineering only): `GET /v1/models/{id}/modes` returns
  each mode's sampling, system prompt and whether the loaded model matches its load settings;
  `GET` / `POST /v1/models/{id}/modes/{coding|re}/load-config` reads and changes a mode's load settings (a reload only
  with `"reload": true`); `POST /v1/models/{id}/reload` with `{ "mode": "coding" }` loads the model again with them. A
  reload is refused while anything uses the model and for a model on a rental, and web pages can't use these routes. A
  request with `X-RulZ-Mode: coding` (or `re`) loads a model that isn't loaded with that mode's settings, and one with
  `X-RulZ-Rental: deny` is refused instead of being answered on a rented computer. Replies name the model that answered
  (`X-RulZ-Model`) and say when it ran on a rental (`X-RulZ-Rental: 1`).
  OpenRouter models ticked **Allow other apps** are listed as `openrouter/…` with `cloud: {provider, free}` (0.36.0); only
  chat completions, token counting and `/props` work with them, and their answers carry `x-rulz-cloud: 1`. Naming one that
  is not ticked answers 403 with code `cloud_not_allowed`; a used-up limit answers 402 with `cloud_limit`.
  **Model rules** (0.100.0, Developer page) send names other programs ask for to a local model you choose, for example
  `claude-haiku*` to a small one, with optional Coding or Reverse engineering load settings and **Only if already loaded**.
  A model's exact name always wins, rules are tried from top to bottom, and no rule can reach OpenRouter or a rental.
  A skipped rule (its model is not loaded or is gone) leaves the name to the usual matching, which
  can pick a model loaded on a rental; send `X-RulZ-Rental: deny` to prevent that. A
  load a rule asks for never unloads a model that is in use or reserved; the request gets 503 instead.
  Default port 1234 (pick another if LM Studio is running).
- **Writing mode** (`Ctrl+7`) — write a novel with a local model. A project is a plain folder of Markdown files
  (default `Documents\RulZ Novels`, set in **Settings → Writing**), so Obsidian, VS Code or a sync client can open it
  too.
  - **Outline**: chapters and scenes, each scene with beats, POV, characters present, a target word count, a status
    and a summary. **Plan chapters** and **Plan scenes** ask the model for a plan; **Summarize** writes a scene or
    chapter summary. Every proposal is a card you accept, edit or reject.
  - **Story bible**: characters, places and other entries as Markdown files with front matter (aliases, keyword
    triggers, priority, always-include). An entry goes into a request when its name, an alias or a trigger appears in
    the beats or the text near the cursor, when it is the scene's POV or present, or when it was used earlier in the
    scene. The **Context** tab shows each part's tokens against its cap, every included entry and why, and what was
    cut to fit.
  - **Editor**: CodeMirror with Markdown, search and soft wrap. **Continue**, **Draft scene**, **Rewrite** (tighter,
    more vivid, another tone, show don't tell, or your own note), **Expand**, **Condense** and **Dialogue**, with up to
    four alternatives. AI text is a pending change with **Accept** / **Reject** per change; nothing is written until
    you accept it.
  - **Requests** are assembled to fit the model's context: system and style, fixed bible entries, the story so far
    (summaries), the scene, triggered entries, then the latest prose in steps, so llama-server can reuse its prompt
    cache between requests. Each project has its own model, sampling (including DRY, XTC and avoid words) and adapters.
  - **Your text is kept safe**: atomic saves; an unsaved-text journal every few hundred milliseconds that is offered
    back after a crash; a conflict banner when another program changed the file; snapshots in **History**; deleted
    scenes, chapters and entries in **Trash**; a project whose `project.json` or `outline.json` can't be read is
    opened read-only instead of being reset. Closing the window first saves or journals open text.
  - **Check** (scene toolbar) and **Check chapter** (chapter menu) ask the model to read a scene against the bible,
    the story so far and the tracked state, and list problems: continuity, character, timeline, POV, tense. Each
    problem quotes the scene and is marked in the margin; **Jump**, **Fix** (a Rewrite you accept or reject) or
    **Dismiss** (remembered per scene in `.rulz\checks.json`) in the **Checks** tab.
  - **Tracked state** (`state.json`): facts per character or thing (location, what they know or carry, condition,
    relationships), each true from one scene until another in reading order. **Update state** asks the model what
    changed in a scene; you accept or reject each change before anything is written. The **State** tab shows the state
    before or after the current scene and lets you add, edit, end or remove facts; facts whose scene or entry was
    deleted, or that end before they start after a scene move, are listed for repair. The state before the scene goes
    into every request.
  - **Interview** tab: chat with a character, in their voice, who knows only what they know by the current scene
    (their entry, their state and summaries of the scenes they were in). **Add to voice notes** appends an answer to a
    `## Voice` section in the character's entry. For **Dialogue**, or a selection that names a character, that
    character's voice notes come first in the request.
  - **Recording** (Project panel, on by default): every AI action is recorded with what you did with it (accepted,
    mixed, rejected, edited) and, once you stop editing, the final text, in `.rulz\records\<day>.jsonl`. Nothing about
    your writing waits for it. **Export training data…** writes `train.jsonl` (SFT), `pairs.jsonl` (DPO: the
    alternative you accepted over the ones you looked at, and optionally your edits over the model's text) and a
    manifest into a new folder outside the project. Cut-off, rejected and abandoned outputs are left out.
    **Delete records…** moves them to the Recycle Bin.
  - **Adapters**: the Project panel shows which base model an adapter was trained on and warns on a mismatch; the
    PEFT converter says where to use a converted adapter.
  - **Writing benchmark** (Benchmark on the Writing start page): 2 to 6 candidates (model, adapters, sampling) write
    the same prompts with the same seeds; you vote blind on pairs (A / B / Tie / Skip, keys 1/2/3/S) and an Elo
    scoreboard ranks them. **Adjust settings** on a candidate changes its sampling and its load settings (context,
    GPU layers, KV cache…) for that run only; presets and the model's saved settings are not touched. **Settings for
    all candidates** sets the same values for every candidate; a setting a candidate changed itself wins for that
    candidate. Every output's generation and prompt speed is saved, and the scoreboard shows each candidate's average
    tokens/s (weighted by tokens). Bundled prompts or your own; each run is one file you can resume. While a benchmark runs,
    chat, batch runs, the hardware benchmark and model loading wait for it.
  - **Phone access** (0.26.0): write from an Android phone with
    [RulZ Writer for Android](../rulz-writer-android). Turn on **Settings → Phone access → Let my phone connect** and
    scan the QR code with the phone. It needs [Tailscale](https://tailscale.com) on the computer and the phone (same
    account): the app listens only on the computer's Tailscale address (port 7421 by default) and every phone must
    show the pairing code; **New pairing code** signs out all paired phones. The phone opens projects from the
    Writing folder, edits scenes and the story bible with the same save rules (a changed file is a conflict, never
    overwritten), and runs the AI actions, summaries, outline proposals, checks, Update state and interviews; they
    run here on the computer as jobs, so a result is kept while the phone sleeps. The phone can't start a job
    while the computer is generating, and phone jobs are not recorded as training data. LLM Suite has to be running (the tray is enough).
  - Not yet tried with a real model.
- **Adventure mode** (`Ctrl+8`, 0.28.0) — choose-your-own-adventure stories played with the loaded model.
  - **New adventure**: your own idea (title, genre, premise, your character, tone, passage length, 2 to 4 choices,
    model, temperature; eight starter ideas fill the form) or **From a Writing project**, which copies the project's
    characters, places and chapter summaries into the adventure as its world.
  - **Playing**: the model writes a passage in the second person and offers choices; pick one (keys 1 to 4) or type
    what you do. Every step is kept as a tree: **Go back here** on any passage, take another path, and switch between
    paths with **Other paths** or the **Map**. A choice you already took shows as visited and goes to that path;
    Shift+click writes it again. **Try again** writes the latest passage again as another path, **New choices**
    replaces its choices, **Edit** changes the text, choices or state by hand, **Delete branch** removes a passage
    and everything after it.
  - **Tracked state**: inventory, stats and facts that the model updates after each passage and must stay
    consistent with. Each passage keeps its own state, so going back also goes back to what you carried then.
  - **Export** saves the path you are on as one Markdown story. Adventures are saved in the app's data folder
    (`adventures\`); **Delete** sends one to the Recycle Bin.
  - Only one model job runs at a time on the computer: an adventure turn, a phone Writing run or a desktop chat
    waits for the other to finish. Also playable from [RulZ Writer for Android](../rulz-writer-android) (no deletes
    on the phone). Design: [docs/adventure-mode-design.md](docs/adventure-mode-design.md).
  - Not yet tried with a real model.
- **vast.ai** (`Ctrl+9`, 0.29.0) — run a model on a rented GPU and control everything from here. Only the model server
  (`llama-server`) runs on the rental; chats, REA, the targets, recordings, grading and the scoreboard stay on this PC.
  - **Rent, start, stop, destroy** from the app: search on-demand offers (GPU memory, price, reliability, download
    speed), sort them by price, DLPerf/$/hr and more (0.30.0; the last used settings are kept), see the price, disk and traffic costs and your balance, and confirm. Nothing is rented or started without
    that click; loading a model, a batch run, an API request or a phone never does it. A rent request whose answer is
    lost is never repeated: the app looks for the instance by its label first. **Attach** uses an instance rented
    elsewhere; the app never destroys it and leaves it alone while something else uses its GPU.
  - **Auto-stop**: an app rental stops after 30 idle minutes and at the latest after 12 hours (both can be changed, and
    **Extend cap** adds hours), after a 60-second countdown with **Keep running**. A small watchdog on the instance
    enforces the same limits when the app or the PC is off. Stopping keeps the disk, which is still billed. The top bar
    shows what the rentals cost; quitting asks what to do with running ones.
  - **Models**: pick a model from this PC (its files are uploaded, with resume and checksums) or from Hugging Face
    (downloaded on the instance over 16 connections, with the speed shown, 0.31.0; gated repositories need a token).
    **Set up** installs the llama.cpp Linux CUDA build
    with the same build number as this PC's, checked against GitHub's checksums, and the model's files.
  - A loaded remote model works everywhere a local one does: chat, Reverse Engineering, Writing, Adventure and the API
    server. The API server and the phone only use one that is already loaded. The connection is an ssh tunnel that
    reconnects by itself; the server is reachable from this PC only.
  - **Favorite and ignored machines** (0.46.0): the star on an offer marks its machine as a favorite (listed first),
    and **Ignore** hides the machine from every later search, each with an optional note. "N ignored · Show" brings
    hidden ones back with **Un-ignore**; a rental's card has **Favorite** and **Ignore this machine** (the rental keeps
    running); Settings, **vast.ai machines**, lists both. A machine ignored after you searched is refused when you
    rent. The lists mark the machine, not the offer, and are shared with every RulZ app that rents on vast.ai
    (`%APPDATA%\RulZ AI Tools Suite\vast-machines.json`).
  - **NInfer models** (0.91.0): Qwen4-35B-A3B in NInfer's format runs on a rented RTX 5090 with NInfer instead of
    llama.cpp, reading prompts 5 to 14 times faster and writing about twice as fast, at 2 to 4% higher perplexity.
    **Set up** installs a NInfer build this repository publishes (checked with its sha256). After a load the context
    size and vision come from NInfer and Chat counts tokens with NInfer's own counter (0.92.0). The rental card shows
    the share of drafted tokens accepted and of the prompt reused from cache (0.93.0). Loads show NInfer's own stages,
    the card shows its room for context (kept per GPU and memory settings and shown in the load settings), and
    **Check quality** runs NInfer's perplexity test against the score measured for the file (0.95.0). Plan and measurements:
    [docs/ninfer-rental-plan.md](docs/ninfer-rental-plan.md).
  - Needs a vast.ai API key (typed in the app and kept encrypted, or taken from `VAST_API_KEY` or the `vastai` CLI) and
    an ssh key in `~/.ssh` that is on the vast.ai account (the app can add it).
  - Design: [docs/vast-design.md](docs/vast-design.md). Not yet tried on a real rental.
- **OpenRouter** (`Ctrl+0`, 0.36.0) — use models that run at [OpenRouter](https://openrouter.ai) in Chat, MCP tools,
  Writing, Adventure, Reverse Engineering and batch practice. Their text goes to OpenRouter and to the provider that
  answers; models on this PC and on rentals never send anything there.
  - **Your key** is typed on the page, checked with OpenRouter and kept encrypted. No environment variable or other file
    is read. **Privacy**: requests only go to providers that do not keep or train on prompts, unless you allow it.
  - **Spending**: a daily limit ($1.00 to start with; change it or switch it off). Before each request the app books the
    most it could cost and refuses the request if that would pass the limit; it is settled with what OpenRouter charged.
    Cost per reply, per model and per day are shown. The estimate is rough, so one request can end slightly above it. Set
    a credit limit on the key at OpenRouter as well.
  - **Models**: pick them from OpenRouter's list (search, free, images, tools, prices per million tokens). Each has a
    context limit (32,768 tokens at first, because Chat and Writing fill what they are given) and a reply limit. Router,
    batch and image-output models are left out. Settings a model does not take are greyed out; load settings, adapters and
    benchmarks do not apply.
  - **Allow other apps** (off at first, per model) lets the API server, RulZ Coding Agent and the phone apps use a model.
    It is only used when a request names it exactly (`openrouter/…`); no fallback or default ever picks one. Web pages
    cannot use them, and on a network address the API key must be set.
  - Practice runs take 1 to 4 tasks at once, with the same tool limits as rentals. A run stops when the limit, the key or
    the credits refuse a request, and the tasks not done can be resumed.
  - Design: [docs/cloud-design.md](docs/cloud-design.md). Tried with a stand-in for OpenRouter, not yet with a real key.
- **Reverse Engineering mode** (`Ctrl+6`) — runs a local model as a reverse engineer with the REA MCP tools, and
  collects fine-tuning data while it works. Tuned first for Ornith 1.5 35B-A3B (Heretic MTP APEX I-Mini).
  - **Sessions**: pick a program, library, package or folder and a goal (overview, license check, network, config,
    crypto, hidden strings, or your own). The chat gets an RE system prompt, thinking sampling for Qwen3.5-family models
    (temperature 0.6, top-k 20, no repeat penalty), REA's core tools preloaded, up to 80 tool rounds per reply, and the
    model's thinking sent back within a tool loop (interleaved thinking, as the template expects). Tools are on even if
    chats have them off. Static-analysis tools (decompile, search, list, annotate) run without asking; tools that run the
    target, attach debuggers or reach devices still ask.
  - **calc**: the RE training kit's sandboxed calculator runs as a built-in MCP server (`calc__calc`) when Python 3 is
    on PATH, so the model computes hash rounds and XOR decoding instead of doing 32-bit math in its head.
  - **Recording**: every finished round is saved as llama-server received it (system prompt with the tool catalog,
    tool definitions, every turn) in `%APPDATA%\RulZ LLM Suite\re-data\<chat id>\`. A chat's data goes to the Recycle
    Bin with the chat.
  - **Grading**: Solved / Partial / Failed in the chat's RE strip or on the Reverse Engineering page.
  - **Practice tasks**: reads `build/tasks.jsonl` from the RE training kit (`C:\coding\Trainers\re-training-kit`),
    copies a task's binary to a fresh work folder, and checks the final `ANSWER:` line automatically (a port of the
    kit's `verify.py`). The check types are `run`, `config`, `exact`, `keyword`, `env` (the answer is `NAME=value`; the
    program runs with a minimal environment plus that variable) and `file` (the answer is hex bytes, written to a file
    the program is run on).
  - **Task sets**: a set is a folder of generated tasks with a label. The kit's `build/` folder is the set
    `original`; every finished folder under `<kit>/sets/<id>/` (one with `set.json` and `tasks.jsonl`) is another.
    The **Set** dropdown on the practice card picks the set that the family tiles, the task list, **Start next task**
    and batch runs use; the choice is remembered. If two sets hold the same task id the first set's copy is used and
    the card shows a warning. The API (`/v1/re/overview`, `/v1/re/practice/{id}/prepare|grade`) finds a task in any
    set; the overview adds `sets` and a `set` on each task.
  - **Generate a new set**: **New set...** asks for a label, tasks per family (1 to 50), the families to include
    (read from `python -m kit.generate --list-families`) and a seed, then runs the kit's generator
    (`python -m kit.generate --out <kit>/sets/<id> ...`) with progress and a Cancel button. The id is the label's slug
    plus four random characters. It needs Python 3 and Visual Studio Build Tools (the C compiler); a failed or
    cancelled run removes its partial folder. **Remove set** moves a generated set to the Recycle Bin (never the
    original); results recorded for its tasks stay.
  - **Results per model** (0.34.0): the practice tiles show what the model chosen under New session has solved and
    failed; click a family to see each task. **Start next task** and a batch run's **Only unsolved** go by that model
    too, so a new model gets every task. A model on this PC and its copy on a rental count as one (same name), and
    batch results count even when their chats were deleted.
  - **Batch runs**: **Start batch run** under the practice tasks runs them without you and keeps a
    score, so two models (or one model before and after fine-tuning) can be compared on the same tasks. Options: at
    most N tasks (taken family by family in turn, so a short run still covers every family), tries per task, a time
    limit per task (counted from the task's first reply, so loading the model is not counted), only tasks this model has
    not solved, and a label. A run records the adapters the model had loaded and their strengths, shown next to
    the model name, so a base model and its fine-tune can be told apart. Each task is a normal recorded practice session in its own chat. A tool call that
    would ask for approval is refused instead of waiting (the model is told why and carries on); the form warns when a
    tool every session starts with, such as `rea__open_binary`, still asks, with an **Always allow** button. A task
    still calling tools at the round limit or the time limit is graded as failed, and so is one whose reply with a tool
    call was cut off at the token limit (the context was full, or the reply limit was reached; shown as **Cut off**; it counts in the score like the other two). **Stop after this task** and
    **Stop now** end a run; the play button on its row runs the tasks not run yet. **Batch runs** lists every run:
    solved tries out of the tries that ran to an end (errors and tasks you stopped are not counted), median tool rounds
    and time of the solved ones, a score per task family, and each task's result, rounds, time and largest prompt, with
    a button to open its chat. Runs are kept in `%APPDATA%\RulZ LLM Suite\re-batches.json`; removing a run keeps its
    chats. A chat that belongs to a run can be watched but
    not changed while its task runs; other chats can be used meanwhile.
    **Several tasks at once** (0.29.0): choose how many run side by side on each host and which hosts (this PC, or one
    or more vast.ai rentals with the model set up). Each task has its own REA process on this PC (about 1.3 GB of RAM
    each) and stays on one model server. Rows show the hosts and, for rentals, the cost and the cost per solved task.
    **Context per session** starts from the context saved in the model's Reverse engineering load settings, shared out over
    the tasks at once (0.34.1). **Stop the rentals when the run ends** is an option. A task cut off by a lost connection goes back to the queue
    instead of counting as failed.
  - **Export**: writes `train.jsonl` in the kit's format (OpenAI / Hugging Face chat: `messages`, `tools`, `meta`;
    thinking in `reasoning_content`) plus `manifest.json`, from solved sessions by default, at most N per practice task
    (fewest tool rounds first), leaving out sessions whose context was trimmed. Email addresses are replaced. When
    several models practised, **Models** picks whose sessions go in (0.34.0).
  - **Clone**: the New session card switches between **Analyse** and **Clone**. A clone session rebuilds either
    **specific pieces** of the target (presets for a file format, network protocol, algorithm, license logic, config and
    command line, or one function, or your own description) or **the whole program**, as new readable source code in
    the language you pick (or the original's). It writes only into the **output folder** you choose, with two built-in
    tools that exist only in clone sessions: `write_file` (inside the output folder, never over the target) and
    `read_file` (the output folder and the target's folder). The model keeps `NOTES.md` (so it can pick up after the
    context is trimmed) and a `README.md` saying how to build it and what is and isn't reproduced. Clone sessions may
    run up to **400** tool rounds (an option), are recorded and graded like other sessions, and exported samples carry
    `meta.kind` (`clone-pieces` or `clone-full`).
  - **Sessions from other apps**: a `/v1/chat/completions` request with an `x-rulz-re-session: <id>` header (letters,
    digits, `_` and `-`, up to 56) is recorded as part of that RE session, with its reply. `POST /v1/re/sessions/{id}`
    with `client`, `title`, `target`, `goal` describes the session, and with `outcome` (`unrated`, `solved`, `partial`,
    `failed`) grades it; `GET` reads it back, and the reply's `recording` says whether recording is on. Such sessions are
    listed, graded, deleted and exported on the Reverse Engineering page like chats, labelled with the app's name.
    RulZ Coding Agent 0.16.0 sends these when its **Record tasks for reverse-engineering training** setting is on. Since
    the other app fits its own context, a request with fewer messages than the one before marks the session as
    trimmed. Turn it off with **Record sessions from other apps** in the page's options.
    `GET /v1/re/overview` lists every RE session (chats here and other apps' sessions, newest first, with kind, grade
    and tool rounds), the practice tasks with how often each was tried and solved (never their answers), and the
    question, clone-piece and language templates. `POST /v1/re/practice/{task}/prepare` copies a task's program into a
    fresh work folder and returns its path and prompt; `POST /v1/re/practice/{task}/grade` with `target` and `text`
    checks the reply's `ANSWER:` line and returns `answer`, `passed` and `expected`. Session descriptions also take
    `kind` and `practice`. RulZ Coding Agent 0.18.0 and its phone app use these to show and start RE tasks.
  - **Task sets and batch runs over the API** (0.49.0): other apps, such as RulZ LLM Trainer, can score a model with and
    without a LoRA adapter on the same practice tasks. `GET /v1/re/sets` lists the kit's task sets (id, label, number of
    tasks, families, seed, created). `POST /v1/re/sets` with `label`, `perFamily` and optionally `families` and `seed`
    starts generating a new set and returns an id; `GET /v1/re/sets/{id}` shows its progress, and the new set's id when
    it is done. `POST /v1/re/batches` with `label`, `setId`, `modelId`, `adapters` (a list of `{name, scale}`) and
    `options` (`family`, `maxTasks`, `attempts`, `minutesPerTask`, `skills`) starts a batch run of a model on this PC
    and returns its id; it waits while the model loads, and a caller that gives up before the run starts leaves no run
    behind. `GET /v1/re/batches` lists recent runs and `GET /v1/re/batches/{id}` returns one run with its status, the
    adapters, model, context length, tool-round limit, set, options, a summary (solved, scored, rate, per family) and
    every try's result, so two runs can be paired task by task. `POST /v1/re/batches/{id}/stop` with `mode` `after`
    (the default: after the task under way) or `now` stops a run.
    The `adapters` are a per-run override: they are used for that run only and are never saved in the model's
    settings. Names must be one of the model's own adapter choices (`adapter_choices`), never a path, at most 4, each
    with a strength within the allowed range. If the model is loaded with other adapters it is reloaded with these
    (`[]` means none), and when the run ends the model is unloaded if what is loaded differs from its saved settings.
    One batch run at a time; a second start is refused until the first ends. "Only tasks this model has not solved" is
    always off for API runs, so a base-model run and an adapter run on one model see the same tasks. The routes are
    refused for a request with an `Origin` header or a foreign `Host`, so a web page cannot start them, and a POST is
    refused with a 403 when the server listens on the network (LAN bind) without an API key. Bodies must be JSON.
- **API: a model that won't fit** (0.64.0) — a request for a model that only fits after unloading idle models gets
  **409** with error code `model_wont_fit`, naming those models (unload one with `POST /v1/models/{id}/unload`). This
  includes a model on automatic GPU layers that used to load partly on the CPU. Turn on **Let the API server unload idle
  models to make room** (Developer tab) to have the server unload them itself.
- **Command-line tool `rulz-llm`** (0.62.0) — drive the running app from a terminal, a script or a scheduled task:
  `rulz-llm list`, `status`, `load <model> [--mode chat|coding|re] [--ctx N] [--gpu-layers N]`, `unload <model>|--all`
  and `chat <model>` (a piped prompt gets one streamed reply; without a pipe it is an interactive chat with `/clear` and
  `/exit`). It talks only to the app's API server (turn it on in the Developer tab), reading its port and key from the
  app's settings; `--json` gives machine-readable output, and the exit code says what went wrong (1 usage, 2 the app is
  not reachable, 3 an API error). `--ctx` and `--gpu-layers` save the model's load settings. Needs Node.js 20 or newer;
  the installer puts `rulz-llm.cmd` in the app's `resources\cli` folder, which you add to PATH yourself. Details:
  [cli/README.md](cli/README.md).
- **Dark and light themes** — dark is the default; the first launch asks which look you want ("Choose your look").
  Switch any time with the sun/moon button in the top bar or in Settings ▸ Appearance (Dark, Light or System).
- **System tray** — optional minimize-to-tray and close-to-tray (Settings ▸ Appearance), so loaded models and the API
  server keep running with the window hidden.
- **Notifications** — a Windows notification when a benchmark, dataset, judge or practice run, Quantize, a download or a
  llama.cpp build ends while you are in another app; a click opens it (0.103.0, Settings ▸ Appearance).
- GPU/RAM meters (nvidia-smi), keyboard shortcuts (see Settings).

## Engine

The engine options of 0.69.0 (automatic GPU cache, faster repeated text) need the llama.cpp fork at b13411 or newer; the app asks the build
once (`llama-server --help`) and leaves an option out when the build does not list it. Remembering the cached experts (0.88.0)
needs a build of the fork that lists `--moe-cache-file`. The Decensor setting needs a build of the fork that lists `--decensor`
and `--decensor-strength`; stock ggml-org builds and rentals do not have it.

Build `llama-server` with CUDA in a separate folder (sm_89 = RTX 40xx, sm_120 = RTX 50xx):

```
cmake -S C:\coding\llama.cpp -B C:\coding\llama.cpp\build-cuda -G "Visual Studio 17 2022" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="89;120" -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
cmake --build C:\coding\llama.cpp\build-cuda --config Release --target llama-server -j
```

The app auto-detects `llama-server.exe` in `C:\coding\llama.cpp\build-cuda\bin\Release`, `build-cuda\bin`,
`build\bin\Release` or `build\bin`; any other folder containing `llama-server.exe` can be set in Settings. Child processes get `CUDA_DEVICE_ORDER=PCI_BUS_ID`, and the app remembers your cards (`gpu-order.json`), so a GPU number stays with its card when nvidia-smi lists the cards in another order after a restart (0.84.1).

**Updating the engine (0.66.0).** Settings → Engine shows the installed build, the build your checkout is at, and the
newest `b<N>` release of ggml-org/llama.cpp. **Update** fast-forwards your checkout to that release (it adds an
`upstream` remote once, after asking; it never merges, rebases, resets or pushes, and stops if your fork has its own
commits or uncommitted changes), builds `llama-server` into a new folder `build-cuda-b<N>` with the same CMake options
as the build in use (shown before you confirm), and tests the new `llama-server.exe` (`--version`, `--list-devices`).
**Switch now** moves the app to the new build (models must be unloaded first; the dialog offers to do it), and
**Switch back** returns to the previous build in one click. The build in use is never touched; **Clean up old builds**
sends older updater builds to the Recycle Bin after you confirm. A build takes about 10 to 30 minutes, uses the CPU
and the CUDA compiler, and needs Visual Studio Build Tools and the CUDA toolkit. Rentals on vast.ai install the release
with the same build number as this PC's engine, so an update here also changes what the next rental installs.

## Development

The source lives in `apps/rulz-llm-suite` of the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite)
repository:

```
git clone https://github.com/speedyrulz/RulZ-AI-Tools-Suite.git
cd RulZ-AI-Tools-Suite\apps\rulz-llm-suite
npm install
node node_modules/electron/install.js   # first time only: Electron downloads its binary lazily
npm run dev          # run with hot reload
npm test             # unit tests (GGUF reader, model grouping, args, estimates, SSE, context fitting, batch runs)
npm run typecheck
npm run build:win    # installer → dist/RulZ-LLM-Suite-Setup-<version>.exe
```

App data (settings, chats, presets, metadata cache) lives in `%APPDATA%\RulZ LLM Suite`.

## License

Open source under the [MIT License](LICENSE).

The RulZ name and logo are excluded from the MIT License; all rights reserved. If you fork or redistribute this
project, remove or replace the RulZ branding. See [LOGO-NOTICE.md](LOGO-NOTICE.md).
