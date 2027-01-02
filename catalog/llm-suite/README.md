# RulZ LLM Suite

A Windows desktop app for running local LLMs, modelled on LM Studio's feature set. Models run in your own
llama.cpp build (`llama-server.exe`), one process per loaded model, bound to `127.0.0.1`. On RTX 50-series cards it can
also run models with a second engine, [Basalt](#basalt).

**Documentation:** setup, guides and troubleshooting are in the [wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/LLM-Suite).
The plan behind the December 2026 features, document folders (RAG) and voice among them, is in [docs/feature-plan-2026-12.md](docs/feature-plan-2026-12.md); all nine have shipped.
The next features are planned in [docs/feature-plan-2-2026-12.md](docs/feature-plan-2-2026-12.md).

| Dark (default) | Light |
| --- | --- |
| ![Chat in the dark theme](docs/screenshots/chat-dark.png) | ![Chat in the light theme](docs/screenshots/chat-light.png) |

![Loading a model: context length, GPU offload and whether it fits in memory](docs/screenshots/load-model.png)

![My Models: the GGUF files in your models folder](docs/screenshots/my-models.png)

![First launch: Choose your look](docs/screenshots/choose-your-look.png)

<sub>Screenshots use demo content: made-up chats and header-only model files.</sub>

## Features

### Models

- **My Models** — scans a folder (default `C:\LLM`) for `.gguf` files (and [Basalt](#basalt)'s `.basalt` files) and watches it
  for changes. It reads the GGUF metadata (architecture, parameters, quantization, trained context, layers), pairs vision
  projectors (`mmproj`) and MTP draft files with their model, and joins split shards.
- **Discover** — searches Hugging Face for GGUF models, says whether each quantization fits your GPUs before you
  download it, and downloads into the models folder.

  <details><summary>Verdicts, downloads and gated repositories</summary>

  - Each repository's quantizations are listed with split shards as one choice, and projectors and MTP draft files as
    extras.
  - The verdict (fits / partly on CPU / won't fit) is read from the GGUF header before anything is downloaded.
  - Files go to `<models folder>\<owner>\<repo>\`. Large files use several connections; you can pause and resume, also
    after a restart.
  - Free space is checked first, and the sha256 is checked against the Hub before the file is added.
  - A file is never overwritten, and a partial or bad file goes to the Recycle Bin.
  - Gated repositories use the Hugging Face token set on the vast.ai page.

  </details>
- **Model update notices** (0.71.0) — **Check for updates** on My Models compares your models with the Hugging Face
  repositories they came from and marks the ones that changed. **Download update** in a model's details fetches the new
  files; unload the model first.

  <details><summary>What is compared, and how an update is installed</summary>

  - **Update** marks a newer version in the repository (a re-uploaded quant, a fixed chat template). **Removed
    upstream** marks files that were taken down; yours keep working.
  - A model's details show the repository and what changed.
  - New files download beside the old ones and are checked against the Hub's sha256. Only then do the old files go to
    the Recycle Bin.
  - If Windows refuses to move an old file although the model is unloaded, the checked download waits until you resume it.
  - Files that Discover downloaded are compared by their sha256, kept when the download finished.
  - A model from elsewhere counts when it sits in `<models folder>\<owner>\<repo>\`, and is compared by size only.
  - Projectors and draft files are checked when Discover downloaded them.
  - **Settings ▸ Check for model updates once a day** runs the check in the background. It is off at first, because it
    tells Hugging Face which repositories you have.
  - The last result is kept in `%APPDATA%\RulZ LLM Suite\model-updates.json`.

  </details>

### Loading and performance

- **Model loading** (`Ctrl+L`) — choose the context length, GPU offload and other settings, with a memory estimate
  (fits / partial / likely out of memory) before you load. Several models can be loaded at once, and each model keeps its
  own saved defaults.

  <details><summary>All load settings</summary>

  - **GPU offload:** auto-fit, all layers or N layers.
  - **MoE expert offload** (`--cpu-moe` / `--n-cpu-moe`): keeps all experts, or those of the first N layers, in system
    RAM while attention stays on the GPU. Custom tensor overrides use `--override-tensor`.
  - **GPUs:** a single GPU, a split across GPUs, or one GPU filled first up to an optional limit in GB (the rest on the
    other GPUs, then system RAM).
  - Flash attention, KV cache quantization, threads, batch sizes, mmap/mlock, chat template override and extra arguments.
  - Load progress and a live server log.
  - The window opens on the last model used, and its filters stay set across restarts.

  </details>
- **A llama.cpp build per model** (0.73.0) — **llama.cpp build** in a model's advanced load settings pins the model to
  one build, so it keeps loading with that build when the app's engine is updated or switched.

  <details><summary>Which builds, and what a pin changes</summary>

  - The setting is in My Models and the load dialog, also per mode.
  - Choices: the app's engine (the default), a build the llama.cpp updater made, the build used before the last switch,
    or any folder with `llama-server.exe`.
  - **Clean up** never offers a pinned build.
  - If the pinned folder stops working, the load says so and names the folder instead of falling back.
  - The engine options (automatic GPU cache, faster repeated text) are asked of the pinned build.
  - Rentals always use the build that matches the app's engine.
  - The API server's load settings never show or change the folder.

  </details>
- **Make room by unloading idle models** (0.64.0) — with **Unload the previous model** off, the app asks "Unload X and
  Y to load Z?" when a model only fits in GPU memory after unloading idle ones.

  <details><summary>When it asks and what it checks</summary>

  - **Load** and **Reload** check the fit GPU by GPU, with benchmark measurements where there are some.
  - The question lists idle models on this PC, least recently used first: **Unload and load**, **Load anyway** (as
    before) or **Cancel**.
  - Models in use by a chat, a batch run, an API request or lease, or a phone job are never offered. The choice is
    checked again just before anything is unloaded.
  - Free memory is read again after the unload; if the model still won't fit, it is not loaded.
  - CPU-only loads and rentals are never asked about. When nvidia-smi can't be read, the load goes as before.
  - Opening a chat or a writing job with a model that is not loaded yet loads it as before, without asking.

  </details>
- **Inkling 2 Mini (loop model) GPU split** (0.39.0) — converts your GPU split so this model's weights land as the
  percentages say.

  <details><summary>Why it is needed, and the scratch buffer</summary>

  - llama.cpp divides this model's cache slots, not its weights, over the GPUs, so a plain `--tensor-split 55,45` puts
    every layer on the first GPU.
  - LLM Suite converts your split or, with two or more GPUs and an automatic split, the free memory of each GPU. The
    value it passes is shown under **GPUs**.
  - Inkling models also need a large prompt scratch buffer that grows with context length and micro-batch size. The
    memory estimate counts it and, when it does not fit, says which micro-batch (512 down to 32) would.
  - Your settings are never changed for you.

  </details>
- **Settings per mode** (0.33.0) — each model can have its own load settings, sampling and system prompt for Chat,
  Coding, Reverse engineering, Adventure and Writing (**My Models**, pick a model, **Settings for**).

  <details><summary>How the modes work</summary>

  - Coding (0.35.0) is used by RulZ Coding Agent.
  - Anything a mode leaves out stays as it is without it.
  - The load dialog has **Settings for** (called Load for before 0.70.0) and, for a mode, its **Own sampling** (0.34.1).
  - **API server sampling** is only for other programs and is set for all modes.
  - When a model is loaded with other settings than the mode wants, a bar offers to reload it; it never reloads by
    itself.
  - Existing chats, sessions and Writing projects keep their settings.

  </details>
- **Speculative decoding** — a draft head that comes with the model is found and used automatically, with a per-model
  switch and draft length.

  <details><summary>Which draft is used</summary>

  - A draft file next to the model (`mtp-*.gguf`, or eagle3/dflash/dspark) is passed as `--spec-type draft-<kind>`. DFlash2
    files run as `dflash`; llama.cpp picks the right driver from the head in the file. A file whose GGUF architecture is a
    draft head's own is recognised whatever its name.
  - MTP layers built into the model file (Qwen3.5+ "MTP" GGUFs) are detected too and preferred.
  - A **Draft model** picker can choose built-in layers or any draft file in the models folder instead.
  - The draft length is automatic by default: 7 tokens per step for a DFlash head, 2 for the others. The 2 was measured with
    an MTP head; the 7 is how DFlash heads are commonly run and has not been measured with this app. A number you set is kept.

  </details>
- **LoRA adapters** — tick one or more adapter GGUFs in the load form, each with a default strength.

  <details><summary>Which adapters are offered</summary>

  - Adapters anywhere in the models folder are offered for every model with the same architecture, with a warning when
    an adapter names a different base model.
  - They are passed with `--lora`; the strengths are set right after loading.
  - Their size counts toward the memory estimate.
  - A path containing a comma can't be passed to llama.cpp; rename it.

  </details>

### Adapters, quantizing and benchmarks

- **My Models ▸ Adapters** — lists the adapter files with architecture, size, LoRA alpha and base model, and flags the
  ones no model matches. Each model's row names the adapters that fit it.
- **Convert PEFT adapter** — turns a Hugging Face PEFT folder into a GGUF adapter in the models folder. Python with
  `torch`, `safetensors` and `transformers` is needed.

  <details><summary>Files and base model</summary>

  - The folder holds `adapter_config.json` and `adapter_model.safetensors`.
  - The conversion uses llama.cpp's `convert_lora_to_gguf.py`, found next to the llama.cpp build the app uses.
  - Give a base model folder (only its `config.json` is read) or a Hugging Face model id. With neither, the base
    named in `adapter_config.json` is used: read from the Hub, or from the folder when it names one on a local drive.

  </details>
- **Quantize** (0.79.0) — **Quantize** on My Models (or **Quantize…** in a model's menu) makes smaller GGUF files from a
  model in your library or a Hugging Face folder. A Hugging Face folder needs Python with llama.cpp's requirements, and
  making an importance matrix runs the model, on the GPUs unless you set GPU layers to 0.

  <details><summary>Sources, types, importance matrix and output files</summary>

  - It uses llama.cpp's `llama-quantize`, found next to the `llama-server` the app uses.
  - From the library, F16, BF16, F32 or Q8_0 is best. A Hugging Face folder is converted first with
    `convert_hf_to_gguf.py`.
  - Tick any number of types (Q8_0 down to IQ1_M), each with a rough size.
  - An importance matrix can be a file you have, or made with `llama-imatrix` from a text file you choose. The
    smallest IQ types need one.
  - Files are named `<name>-<TYPE>.gguf` and written next to the source (or a folder you pick).
  - Each file is built in a hidden folder and moved into place when done, so a stopped or failed run leaves nothing
    half-written in the library. An existing file is never replaced.
  - Free disk space is checked for all the ticked types together before the job starts (0.115.0).
  - An importance matrix it made, and a converted file you chose to keep, are moved next to the outputs as soon as they
    are ready. They stay when a later type fails or you stop the job (0.115.0).

  </details>
- **Measure quality** in Quantize (0.87.0, off at first) — measures how far each new file is from its source on a text
  you choose. It needs llama.cpp's `llama-perplexity`: build that target too; without it the option is greyed out. It
  runs the source and every new file, on the GPUs unless GPU layers is 0, and needs up to about 2 GB of free space at the
  default 16 chunks (up to twice that at 32).

  <details><summary>What it shows, what it needs and which text to use</summary>

  - The source is run once over the text, then each new file is run over the same text and compared with what the source
    predicted.
  - Per file, next to its size, the dialog shows:
    - the mean KL divergence with its uncertainty (0 is identical, lower is closer to the source);
    - how often the file picks the same most likely next token as the source;
    - the perplexity ratio (file / source);
    - the 99.9th-percentile KLD.
  - The numbers are saved and shown in the model's details; the app gives no verdict on them.
  - Measuring takes the GPU memory and loading time of the source and of each new file, on 8, 16 or 32 chunks of 512
    tokens.
  - A temporary file next to the outputs is always deleted afterwards: about 0.25 GB for 16 chunks of a 32,000-token
    vocabulary, 2 GB for 262,000 tokens. That much free space is needed.
  - Choose ordinary prose of a few tens of thousands of words that was not used for the importance matrix (the
    wikitext-2 test file is the usual choice).
  - A failed or stopped measurement leaves the finished files as they are.

  </details>
- **Load-settings benchmark** — **Benchmark** on My Models times every combination of the settings you pick (at most 48),
  starting from the model's saved settings, and shows speed and VRAM for each. A run unloads every loaded model first and
  leaves nothing loaded.

  <details><summary>Settings you can vary and what is written</summary>

  - **Settings:** GPU layers, GPU split, MoE offload and the automatic GPU cache, KV cache type, draft tokens, minimum
    draft confidence, faster repeated text, llama.cpp build, context length, batch and micro-batch sizes.
  - Since 0.87.0 each combination is timed on up to four kinds of text the model writes:
    - **conversation:** a chat answer to a practical question, in the model's own chat template, or as plain
      "User: … Assistant:" lines when the template cannot be applied;
    - **structured:** more records of a JSON list;
    - **prose:** the next part of a short story;
    - **copying** (0.108.0, not ticked to start with): the notes in the prompt again, word for word. The best case for draft
      tokens and faster repeated text.
  - Each prompt is 512, 2048 or 8192 tokens: made-up notes in which no passage repeats, cut with the model's own
    tokenizer, then a tail of a few hundred tokens that sets up what to write.
  - A prompt made of one repeated sentence, as older runs used, is the best case for draft tokens and faster repeated
    text and overstates both.
  - Conversation and prose are sampled at temperature 0.6 with a fixed seed, structured text and copying at
    temperature 0; end-of-text is ignored.

  </details>

  <details><summary>Measurements and results</summary>

  - For each combination it loads the model, sends an untimed warm-up and then the timed requests (the repeats for each
    kind).
  - The table shows load time, time to first token, prompt tok/s, generation tok/s per kind (median of the repeats) and
    as the mean of the kinds, and draft acceptance.
  - It also shows peak VRAM (nvidia-smi sampled every ~0.5 s, minus what was in use before the load) next to the memory
    estimate.
  - Combinations the estimate calls likely out of memory can be skipped.
  - The row with the best mean is marked fastest. A row whose mean lies within the spread of the fastest row's repeats
    is marked about as fast.
  - A row whose repeats differ by more than 10% of their median is marked noisy.
  - **Save as default** stores a row's settings as the model's defaults.
  - Runs are kept in `%APPDATA%\RulZ LLM Suite\benchmarks.json` (newest 100). Runs saved before the kinds of text still
    open, marked as measured with the old repeated-sentence prompt.

  </details>

  <details><summary>Several models in one queue (0.101.0)</summary>

  - Tick up to eight local models and one Start benchmarks them one after another, each from its own saved settings.
  - One table then shows them together: speed per kind of text, prompt speed, time to first token, peak VRAM, context and
    load time. It compares speed and memory, not answer quality.
  - A failed model does not stop the rest, and Stop ends the whole queue.

  </details>

  <details><summary>How measurements correct the memory estimate</summary>

  - Measured VRAM corrects the load estimate for this PC. The note under **Estimated memory** tells you whether the
    number was measured or corrected from benchmark results.
  - The verdict follows the measurement in both directions.
  - A measurement may read low for prompts longer than the benchmark's prompt.
  - Removing a benchmark run removes its measurements from the estimate.

  </details>

### Chat

- **Chat** — streaming replies with collapsible reasoning ("thinking") blocks, Markdown with tables, LaTeX and
  highlighted code, and image, PDF, Word, Excel, PowerPoint (0.96.0) and text-file attachments (drag-drop / paste).
  Chats can be put in folders, pinned and searched.

  <details><summary>Messages, settings per chat and samplers for fiction</summary>

  - **Messages:** copy, edit, regenerate, continue, branch and delete (with undo).
  - **Saving:** a reply is saved about every 2 seconds while it is written, so after a crash the part up to then is still
    there. A chat that could not be saved is tried again by itself, and closing the app asks first while something is
    unsaved (0.115.0).
  - **Text files** are read as UTF-8, UTF-16 or Windows-1252.
  - **Versions of a reply** (0.98.0): a regenerated reply shows "2 of 3" with arrows to read the earlier versions. On the
    last reply, **Use this reply** makes the version you are reading the chat's reply: the model sees it next, and the
    export treats it as kept.
  - **Diagrams** (0.105.0): a **Draw** button on Mermaid code blocks shows the diagram, without internet.
  - **Previews** (0.106.0): **Open preview** on an HTML or SVG code block opens the page in a window of its own. It runs in a
    separate process that can reach neither the network, your files nor the app. Forms, saved data and drag and drop
    don't work there.
  - **Notes while the model replies:** sent now (stopping the reply, keeping its thinking) or after it. A message sent
    while its model is still loading waits for that load.
  - **Numbers:** tok/s, time-to-first-token and token stats, and a context usage meter with a "truncate middle" or "stop"
    overflow policy.
  - **Per chat:** system prompt, sampling, thinking settings (on/off, reasoning effort, thinking budget), presets and
    JSON-schema structured output.
  - **Search** (0.99.0): by title and inside every chat from the box above the list, and with **Ctrl+F** in the open chat.
  - **Project settings** on a folder (0.104.0): instructions, a preset, document folders and a preferred model that every new
    chat made with the folder's **+** starts with.
  - **Adapter strengths per chat:** on/off and a 0–2 slider in the side panel (type a number for −4 to 4), applied per
    request without reloading. A change makes the model process the chat again from the start.
  - **DRY** stops the model repeating earlier passages, with sequence breakers such as character names.
  - **XTC** now and then skips the likeliest tokens for fresher wording. DRY and XTC can also be set as a model's API
    defaults.
  - **Avoid words** is a list sent as logit bias, so use distinctive words.

  </details>
- **Prompt library** (0.72.0) — save prompts you use often and call them up by typing `/` in the chat box. Prompts can
  have fields to fill in.

  <details><summary>Picking, fields and managing prompts</summary>

  - `/sum` lists the prompts whose title starts with "sum" first, then those with "sum" in the title or text; in each
    group the most used come first. Arrow keys and Enter or Tab pick one.
  - Fields are written `{{name}}` or `{{name|default}}`. Picking a prompt asks for them, then puts the finished text in
    the box, where you can still change it before sending.
  - `{{date}}`, `{{time}}` and `{{clipboard}}` fill themselves.
  - The library (the book button by the chat box, or **Save as prompt** on any message you wrote) adds, edits and deletes
    prompts, and imports or exports them as JSON. It asks before it deletes a prompt for good or drops text you changed
    and did not save.
  - Kept in `%APPDATA%\RulZ LLM Suite\prompts.json`.

  </details>
- **Document folders** (0.80.0) — add folders of notes, Markdown, text, code, PDFs or Word, Excel and PowerPoint files
  (0.96.0) in **Settings ▸ Document folders** and tick them in a chat's settings panel. Each message then gets the parts of those files most related to it, and the
  reply lists where they came from.

  <details><summary>Indexing and what is sent</summary>

  - A message gets 6 parts by default, within a token budget. The reply lists the files and lines (or PDF pages and slides).
    For a web page (`.html`, `.htm`) it shows only the file name.
  - When a folder could not be searched, a note under the reply says why, for example that it is not indexed yet
    (0.115.0).
  - The folders are indexed with a small GGUF embedding model you choose (nomic-embed-text, bge-small,
    multilingual-e5...). It runs in its own `llama-server`, on the CPU by default so the chat model keeps the GPUs.
  - The index lives in the app's data and is updated when files change. Your files are only read.
  - A **Try a search** box shows what a message would get.
  - Chats with OpenRouter models get no parts unless you allow it.

  </details>
- **Voice** (0.81.0) — dictate with the microphone button (or **Ctrl+Shift+Space**), and have replies read aloud with the
  speaker button under them. Both run on this PC. Reading aloud needs llama.cpp's `llama-tts`: build that target too.

  <details><summary>Dictation, read-aloud and downloads</summary>

  - **Dictation** works in the chat box, the scene editor, Adventure and the character interview. It records until you
    click again, and whisper.cpp's `whisper-server` writes the words in (on the CPU by default).
  - **Read-aloud** uses `llama-tts` with OuteTTS + WavTokenizer, on the GPU by default. **Read new replies aloud** does
    it for every reply.
  - **Settings ▸ Voice** downloads what is needed, or uses files you choose: the whisper.cpp build (CPU or CUDA, from
    its GitHub release, checked against GitHub's sha256), and a speech model and the read-aloud models (from Hugging
    Face, checked against their sha256).

  </details>
- **Token probabilities** (0.75.0) — turn on **Token probabilities** in a chat's settings panel and each reply keeps how
  likely every token was, with the model's five likeliest other picks.

  <details><summary>Reading them, and where they work</summary>

  - The **%** button under a reply shows it token by token, shaded by how unsure the model was.
  - Click a token to see the other picks and their odds. The fast-forward button by one of them opens a branch of the
    chat where the model took that token instead and writes on from there.
  - It works with models on this PC and rentals (llama-server), not with OpenRouter, and not in a reply that offers the
    model tools.

  </details>
- **Chat handoff** — at 85% context (or any time via the header button) the model writes a handoff summary and
  a new chat with the same settings continues from it.

### Comparing models and training data

- **Chat export and training data** (0.63.0) — **Export** saves chats as Markdown or JSON, and **Export training data…**
  turns replies you rated, regenerated or edited into files RulZ LLM Trainer reads.

  <details><summary>What is exported and what is left out</summary>

  - **Export** is in the chat header, a chat's menu and a folder's menu. It writes into a folder you pick, never over an
    existing file. Markdown has thinking in a collapsed block, attachments named and tool calls summarised.
  - Thumbs up or down rate a reply.
  - **Export training data…** writes three files into a new folder:

    | File | Holds |
    | --- | --- |
    | `train.jsonl` (SFT) | Replies you rated up, kept after regenerating others, or edited (with your text) |
    | `pairs.jsonl` (DPO) | The kept or rated-up reply over the ones you regenerated away or rated down, and your edit over the model's text |
    | `manifest.json` | What the export covers |

  - A training row keeps the earlier replies of its conversation, because the Trainer learns from every assistant turn in
    a row. So a reply that follows one you rated down, stopped, or that ended on an error or the token limit is left out
    of `train.jsonl` (its pairs are still exported).
  - Cut-off, stopped, errored and empty replies are never training targets.
  - Replies in a chat that has an image anywhere before them are left out, because the rows cannot hold the image.
  - Email addresses are replaced.
  - Regenerated and edited replies are only recorded from 0.63.0 on.

  </details>
- **Compare** (0.67.0) — **Chat ▸ Compare** sends one prompt to two candidates and shows the replies side by side, each
  with its tokens per second. Vote on them, blind if you like, and a scoreboard ranks the candidates.

  <details><summary>Candidates, blind mode and votes</summary>

  - A candidate is a local model with its own sampling (temperature, top-p, reply length), system prompt and adapter
    strengths. So you can compare two models, or one model against itself with a different temperature, prompt or LoRA
    strength (the model loads once; an adapter you do not tick runs at strength 0).
  - A compare is one model job: it takes the app-wide model lock once, so chats, batch runs and Writing wait.
  - Two models that are both loaded (say one per GPU) answer at the same time. Otherwise B answers after A, and the
    column says it waits for its model to load.
  - **Blind mode** shuffles the sides each turn as A and B and shows the names after you vote (A, B, tie or skip).
  - Each new prompt goes to both sides, each keeping its own history.
  - Votes feed an Elo **Scoreboard** across all your compares (the same rating as the writing benchmark's).
  - **Continue with A / B** turns that side into a normal chat with its model, settings and replies.
  - Compares are saved like chats (both columns and the votes), and can be reopened and deleted.

  </details>
- **Judge model** (0.76.0) — **Judge…** in a compare or a writing benchmark run lets a model of your choice read both
  answers to each prompt and say which is better, with a one-line reason.

  <details><summary>How judging works</summary>

  - The judge can be a model on this PC, a rental or OpenRouter. You can say what to judge on.
  - It can ask in both orders (on by default): a judge that changes its mind when the answers are swapped gives a tie.
  - Verdicts are kept beside your votes, never in place of them. A blind turn or pair shows the judge's verdict after you
    vote, and the run shows how often the judge agreed with you.
  - The scoreboards switch between **Your votes** and **Judge's verdicts**.
  - Judging runs in the background, one pair at a time, so chats get the model between pairs.

  </details>
- **Datasets** (0.74.0) — a dataset generator on its own page (the database icon). Models write outputs for a list of
  inputs in the background; you keep, reject or edit them and export training data for RulZ LLM Trainer.

  <details><summary>Inputs, runs and export</summary>

  - **Inputs**: one per line, or a `.jsonl`, `.csv` or `.txt` file whose columns become fields.
  - **Setup**: a prompt with `{{fields}}`, an optional system prompt, one to four models (each with its temperature and
    reply length) and one to four outputs per input.
  - **Running**: outputs are written one at a time (model by model, so each loads once). Between outputs a chat or
    another job can use the model; when something else holds it the run waits.
  - **Reviewing**: filters show the undecided, kept, rejected and failed or cut-off outputs. Failed or cut-off ones can
    be written again.
  - **Flags** (0.97.0): outputs that repeat another of the same input, open like a refusal or were cut off are flagged. The
    refusals can be rejected together, with Undo.
  - **Judge…** (0.102.0) lets a model read the undecided outputs and suggest Keep or Reject with a reason. A suggestion is
    never a verdict: you accept them one by one or all at once, with Undo. An OpenRouter judge first shows how many
    outputs would be sent.
  - **Export training data…** writes three files into a new folder:

    | File | Holds |
    | --- | --- |
    | `train.jsonl` | Kept outputs, your edited text where you edited. The undecided outputs can be included |
    | `pairs.jsonl` | Each kept output over each rejected one for the same input, and your edits over the model's text |
    | `manifest.json` | What the export covers |

  - Cut-off outputs are left out, on both sides of a pair (0.97.0), and email addresses are replaced.
  - The same text for one input is at most one training row (0.97.0).
  - Runs are kept in `%APPDATA%\RulZ LLM Suite\datasets\`. A run stopped (or cut short by closing the app) continues
    where it left off.

  </details>

### Engine options

- **Engine options of the llama.cpp fork** (0.69.0) — three additions of the fork (b13411 or newer) have their own
  settings instead of needing **Extra arguments**: an automatic GPU cache for MoE models, a button that frees its VRAM,
  and faster repeated text. Rentals never use them.

  <details><summary>Automatic GPU cache</summary>

  - It is a choice in **MoE expert offload** for models with experts. When the whole model fits in VRAM nothing changes.
  - Otherwise the experts stay in RAM and the free VRAM holds the ones used most, which can be a lot faster than
    **All experts on CPU**.
  - It takes almost all free VRAM, so it works best with a set context length, batch and micro-batch left on default and
    GPU offload on Auto.
  - The estimate counts the experts as being in RAM and the rest of the free VRAM as the cache.

  </details>

  <details><summary>Remember the cached experts (0.88.0)</summary>

  - A switch under **Automatic GPU cache**, on by default. A new cache is empty, so the first replies after a load are
    slower while it fills.
  - With the switch on, the cache starts with the experts it held when the model was last unloaded or the app was closed.
    Loading takes a little longer, because those experts are read first.
  - Which experts they were is kept per model in `%APPDATA%\RulZ LLM Suite\expert-cache` (small files without weights).
    The app asks the server to write the file before it unloads the model, and the server only uses a file of the same
    model.
  - It needs a build of the fork that has `--moe-cache-file`. With another build the load log says so and the cache
    starts empty.
  - Benchmark runs never read or write the file.

  </details>

  <details><summary>Free VRAM / Take VRAM back</summary>

  - A button on the loaded model's chip in the top bar gives the cache back to the GPU (for a game or another model) and
    takes it again later. A model that is running keeps running.
  - Replies are slower while it is given back. With a fork build older than b13413 they are also slower for a while
    after: its cache starts empty and fills as the model writes.
  - If the VRAM is taken by another program meanwhile, taking it back is refused and the model works without the cache
    until you try again.

  </details>

  <details><summary>Faster repeated text</summary>

  - A switch (off by default) next to the speculative decoding settings. It copies longer passages that already appeared
    in the chat, so repeating long text or code is faster.
  - New writing gains nothing, short edits can be a little slower, and the output quality is unchanged.
  - It also works together with a draft head (MTP and others).

  </details>

  <details><summary>When an option is left out</summary>

  - An option is left out with a llama.cpp build that does not have it, or when an extra argument (`--cpu-moe`,
    `--n-cpu-moe`, `--moe-cache-*`, `--spec-type`) or the matching `LLAMA_ARG_*` environment variable already decides.
  - The form then says so and the load log has a line for it. A load never fails because of these options.

  </details>
- **Decensor** (0.94.0) — a load setting next to **Faster repeated text**, off by default. It removes the model's refusals
  at run time and needs a build of the llama.cpp fork that has it. Rentals never use it.

  <details><summary>Refusal maps, strength and when it is skipped</summary>

  - It projects out the model's refusal direction, using a small "refusal map" (200 KiB to 1.3 MiB) per model.
  - **On** lets the build work the map out from the loaded model on its first load (about 3 seconds for a 7B model, up to
    about 25 seconds for a 27B; nothing is downloaded) and keep it in `%LOCALAPPDATA%\llama-decensor`.
  - **Use a map file** takes a `.gguf` map you pick.
  - **Strength** (0.1 to 2.0, 1 by default) says how much is removed.
  - It needs next to no VRAM, and it is skipped for embedding models.
  - It is left out, with a note in the load log, when the build does not have it, or when the map file is missing or not
    a `.gguf`.
  - It is also left out when an extra argument (`--decensor`, `--auto-decensor`, `--decensor-strength`,
    `--control-vector`, `--control-vector-scaled`) or `LLAMA_ARG_DECENSOR` already decides.
  - **Settings ▸ Engine** shows the map folder with **Open folder**. A load never fails because of the setting.

  </details>
- **Fast resume** (0.68.0) — llama.cpp writes long processed prompts (8,000 tokens or more) to disk when a model on this PC
  is unloaded or the app closes. After the next load with the same model and settings, a long chat or Writing project
  continues without being read all over again.

  **Privacy:** it is on by default, and the files hold the text of the chats, unencrypted. Prompts that other programs
  send through the API server are saved too. Switch it off or use **Clear saved chats** in **Settings ▸ Fast resume**.

  It needs llama.cpp build b13375 or newer.

  <details><summary>Limits, deleting and exceptions</summary>

  - The files are in `%APPDATA%\RulZ LLM Suite\prompt-cache`, up to 50 GB by default. The files used longest ago go
    first, and 10 GB of the drive stay free. **Settings ▸ Fast resume** has the switch, the limit and the space used.
  - With an older llama.cpp build models load as before and the settings say so.
  - Deleting a chat, compare, adventure, Writing project or writing benchmark also deletes every saved file that may hold
    its text. Other chats that used the model in the same session can lose their files with it; they are only processed
    again.
  - Each loaded model can add at most 16 GB, which is set aside for it inside the limit. When too little is left for
    another model, that one saves nothing.
  - Unloading can take longer (the model shows **Saving long chats**), at most about a minute. Closing the app waits
    about 20 seconds at most.
  - Nothing is saved at a Windows logoff, after a crash of the app or when a model is ended by force.
  - Chats with LoRA adapters are saved only when every adapter runs at strength 1.
  - It is off for a load whose extra arguments or `LLAMA_ARG_*` variables set `--cache-ram` or `--cache-disk` options.
  - It is also off for embedding and reranking loads, benchmarks, rentals and OpenRouter models.

  </details>

### Tools

- **MCP tools** — configure servers in `mcp.json` on the MCP Tools page. Enabled tools are offered to the model; each call
  asks for approval unless the tool is marked "always allow", and calls and results show inline in the chat.

  <details><summary>Servers, loading on demand and shorter results</summary>

  - `mcp.json` has the same format as LM Studio and Cursor: stdio `command` or remote `url`.
  - **On-demand tool loading** is for large servers (e.g. REA's 207 tools). The model gets a name catalog plus
    `rulz_search_tools` / `rulz_load_tools` / `rulz_unload_tools`, and only loaded tools' full descriptions are sent.
  - Loaded tools stay within a token budget (least recently used are unloaded first). "Auto" switches to on-demand
    loading once the enabled tools exceed the budget.
  - **Tool-result compaction**: once you send a new message, tool results from earlier turns are sent to the model as
    their beginning and end only (the chat still shows them in full). The latest results of the turn in progress stay
    complete.

  </details>
- **Built-in file tools** — read-only tools that let the model find files and read or search their text.

  <details><summary>The four tools</summary>

  | Tool | What it does |
  | --- | --- |
  | `list_directory`, `find_files` | Find exact paths (such as a program's `.exe`) before handing them to other tools |
  | `grep` | Searches the text inside files, skipping binaries. A slow regular expression is stopped after 20 s |
  | `read_pdf` | Reads or searches the text of a PDF (no OCR) |

  - `grep` and `read_pdf` each run in a separate thread.
  - In a Reverse Engineering session `grep` asks before searching outside the session's own files (the target's folder,
    and the output folder of a clone).

  </details>
- **Web tools** (0.77.0) — `web_search` and `fetch_url`, off until you switch them on in **Settings ▸ Web tools**. They send
  text to the internet, so each call asks first unless you marked the tool "always allow".

  <details><summary>Search providers and limits</summary>

  - Search goes through DuckDuckGo (no key), the Brave Search API (your key, saved encrypted) or your own SearXNG.
  - `fetch_url` reads a page as text, in parts for long pages.
    Of a page larger than 3 MB it reads the first 3 MB and says that the rest was cut off.
  - It refuses addresses on this PC or the local network (also when a name resolves to one, or a page redirects there)
    unless you allow them.
  - RE auto-approve never covers these tools, and practice runs never get them.

  </details>
- **Python tool** (0.78.0) — `run_python` runs the model's code in a sandbox, off until you switch it on in
  **Settings ▸ Python tool**. It asks first like any tool.

  <details><summary>What the sandbox allows</summary>

  - The code runs in Pyodide (Python compiled to WebAssembly, standard library only) inside a separate, locked-down
    process.
  - It sees no files of this PC (only its own in-memory ones, gone after the call), cannot start programs and has no
    network.
  - Each call starts fresh and is stopped at the time limit you set (30 s by default).
  - After a call the app keeps the next such process ready for 5 minutes (about 170 MB of memory), so the next call
    does not wait for Python to load. A process is never used for two calls.
  - RE auto-approve never covers it, and practice runs never get it.

  </details>

### API server and command line

- **Developer tab: local API server** — OpenAI-compatible and Anthropic-compatible endpoints in front of your models, on
  port 1234 by default (pick another if LM Studio is running). A request for a model that isn't loaded loads it with its
  saved settings.

  <details><summary>Endpoints and options</summary>

  - OpenAI-compatible: `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`.
  - Anthropic-compatible: `/v1/messages`.
  - Models the server loaded are unloaded after an idle timeout (10 minutes by default).
  - Optional API key, CORS, localhost-only or LAN, and a live request log with token counts.
  - Web pages can chat, but can't change load settings, unload models or read reverse-engineering data (0.95.11).
  - A web page or another computer can name a picture, video or sound only at a public web address. For one on this PC or
    the local network it gets a `403` and has to send the file itself as a `data:` URL or base64 (0.115.0).

  </details>

  <details><summary>Documents in requests (0.85.0)</summary>

  - A PDF, Word, PowerPoint, Excel or text file sent in a request is turned into its text before the model gets it, page
    by page for a PDF. llama-server alone drops or refuses these.
  - It can be an Anthropic `document` block, a Chat Completions `file` part or a Responses `input_file` part.
  - A scanned page goes as a picture to a model that reads images.
  - A file that cannot be read is answered with `400` and the reason. The request log shows what was read.

  </details>

  <details><summary>Request fixes (0.86.0)</summary>

  - The line at the start of Claude Code's system prompt that changes with every conversation is pinned, and tools keep
    the order they were first sent in. So the model server does not read the whole system prompt and tool list again for
    each new conversation.
  - An effort level the model's chat template refuses (llama-server answers `400`) is sent as the nearest level the model
    has, in the app's own chat too.
  - **Leave room for the answer** (on by default) stops thinking while part of the reply's token limit is left, so a
    reply no longer ends without an answer.
  - The request log shows each change.

  </details>

  <details><summary>Load settings over the API</summary>

  `GET /v1/models/{id}/load-config` returns a model's saved load settings, and `POST` with
  `{ "config": { … }, "reload": true }` changes them (other apps, like RulZ Coding Agent, use this).

  - A loaded model restarts with the new settings unless `"reload": false`.
  - `"dry_run": true` only returns the memory estimate for the changed settings.
  - File paths and extra arguments stay app-only.

  `POST` accepts only these settings:

  | Setting | Notes |
  | --- | --- |
  | Context length, GPU layers, flash attention, KV cache types, parallel slots | |
  | `cpuMoe` | MoE expert offload: `"off"`, `"all"` or a layer count. A change of `cpuMoe` alone turns `moeCache` off |
  | `moeCache` | The automatic GPU cache |
  | `moeCacheKeep` | Remember the cached experts (0.88.0) |
  | `ngramSuffix` | Faster repeated text |
  | `decensor`, `decensorStrength` | `"off"`, `"auto"` or `"file"` (the map file chosen in the app), and 0.1 to 2 |
  | `thinking`, `reasoningEffort`, `thinkingBudget` | The model's thinking defaults |
  | GPU split | Mode, main GPU, per-GPU proportions, and `fillLimitGb` for mode `"fill"` |
  | `mmprojOnCpu` | Whether the vision projector runs on the CPU |
  | `sampling` | The model's sampling defaults: any subset, merged value by value; `null` clears one |
  | `adapters` | LoRA adapters: a list of `{ "id", "scale" }` with ids from `adapter_choices`; `[]` removes them |
  | Draft (MTP) settings | Including which draft (`draftFile`: `null` for automatic, `"builtin"`, or the id of one of `draft_choices`) |

  Replies include:

  - the GPUs and the memory estimate;
  - `moe_layers` (layers with experts; `null` for dense models);
  - whether the model has a draft head, and what automatic uses (`default_draft`);
  - the drafts that can be picked (`draft_choices`, by path relative to the models folder);
  - the adapters that can be picked (`adapter_choices`: id, name, size, base model, alpha and whether the base matches).

  </details>

  <details><summary>Adapter strengths, unloading and the GPU cache</summary>

  - A chat-completions request may carry llama.cpp's own `lora` field (`[{ "id", "scale" }]`, ids in load order) to set
    adapter strengths for that request.
  - `POST /v1/models/{id}/unload` unloads every running instance of a model (replying with how many it `unloaded`), so a
    client can free the memory when it is done with a model.
  - `GET /v1/moe-cache` lists the loaded models that have an automatic GPU cache (`state` `active` or `released`,
    `configured_mib`, `reclaimed_mib`).
  - `POST /v1/moe-cache` with `{ "action": "release" }` gives their VRAM back, `"restore"` takes it again. Add
    `"model": "<id>"` for one model.
  - That reply is 200, with `ok` true only when every change worked (`ok` and `error` are also per model), for example:
    `{"object":"moe_cache","ok":true,"models":[{"id":"qwen-moe","state":"released","configured_mib":7661,"reclaimed_mib":7661,"ok":true}]}`.
  - A model on a rental or at OpenRouter gets 409, as does a model without a cache. Like an unload it is refused with 503
    while a job holds the model.

  </details>

  <details><summary>Settings per mode for other apps (0.35.0)</summary>

  These are for Coding and Reverse engineering only, and web pages can't use these routes.

  | Route | What it does |
  | --- | --- |
  | `GET /v1/models/{id}/modes` | Each mode's sampling, system prompt and whether the loaded model matches its load settings |
  | `GET` / `POST /v1/models/{id}/modes/{coding\|re}/load-config` | Reads and changes a mode's load settings (a reload only with `"reload": true`) |
  | `POST /v1/models/{id}/reload` with `{ "mode": "coding" }` | Loads the model again with that mode's settings |

  - A reload is refused while anything uses the model and for a model on a rental.
  - A request with `X-RulZ-Mode: coding` (or `re`) loads a model that isn't loaded with that mode's settings.
  - A request with `X-RulZ-Rental: deny` is refused instead of being answered on a rented computer.
  - Replies name the model that answered (`X-RulZ-Model`) and say when it ran on a rental (`X-RulZ-Rental: 1`).

  </details>

  <details><summary>OpenRouter models over the API (0.36.0)</summary>

  - OpenRouter models ticked **Allow other apps** are listed as `openrouter/…` with `cloud: {provider, free}`.
  - Only chat completions, token counting and `/props` work with them, and their answers carry `x-rulz-cloud: 1`.
  - Naming one that is not ticked answers 403 with code `cloud_not_allowed`; a used-up limit answers 402 with
    `cloud_limit`.

  </details>
- **Model rules** (0.100.0) — send names other programs ask for to a local model you choose, for example `claude-haiku*` to
  a small one. Set them on the Developer page.

  <details><summary>Order and limits</summary>

  - A rule can load its model with the Coding or Reverse engineering load settings, or answer **Only if already loaded**.
  - A model's exact name always wins, rules are tried from top to bottom, and no rule can reach OpenRouter or a rental.
  - A skipped rule (its model is not loaded or is gone) leaves the name to the usual matching, which can pick a model
    loaded on a rental; send `X-RulZ-Rental: deny` to prevent that.
  - A load a rule asks for never unloads a model that is in use or reserved; the request gets 503 instead.

  </details>
- **A model that won't fit** (0.64.0) — a request for a model that only fits after unloading idle models gets **409** with
  error code `model_wont_fit`, naming those models. This includes a model on automatic GPU layers that used to load
  partly on the CPU.

  <details><summary>Making room</summary>

  - Unload one of the named models with `POST /v1/models/{id}/unload`.
  - Or turn on **Let the API server unload idle models to make room** (Developer tab) to have the server unload them
    itself.

  </details>
- **Command-line tool `rulz-llm`** (0.62.0) — drive the running app from a terminal, a script or a scheduled task: list,
  load and unload models, and chat. It needs Node.js 20 or newer and the API server turned on in the Developer tab.

  <details><summary>Commands and setup</summary>

  | Command | What it does |
  | --- | --- |
  | `rulz-llm list`, `rulz-llm status` | Show the models and what is running |
  | `rulz-llm load <model> [--mode chat\|coding\|re] [--ctx N] [--gpu-layers N]` | Loads a model |
  | `rulz-llm unload <model>`, `rulz-llm unload --all` | Unloads one or all |
  | `rulz-llm chat <model>` | A piped prompt gets one streamed reply; without a pipe it is an interactive chat with `/clear` and `/exit` |

  - The installer puts `rulz-llm.cmd` in the app's `resources\cli` folder, which you add to PATH yourself.
  - It talks only to the app's API server, reading its port and key from the app's settings.
  - `--ctx` and `--gpu-layers` save the model's load settings; they can't be combined with `--mode coding` or `re`.
  - `--json` gives machine-readable output (not for `chat`). The exit code says what went wrong: 1 usage, 2 the app is
    not reachable, 3 an API error.
  - Details: [cli/README.md](cli/README.md).

  </details>

### Writing and stories

- **Writing mode** (`Ctrl+7`) — write a novel with a local model. A project is a plain folder of Markdown files
  (default `Documents\RulZ Novels`, set in **Settings → Writing**), so Obsidian, VS Code or a sync client can open it
  too. Not yet tried with a real model.

  A new project can be a **Guided story** (0.52.0), which takes you through the story bible, the plan and each scene step
  by step, or a blank project for the editor described here. See the
  [Writing Mode wiki page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/LLM-Suite-Writing-Mode#guided-stories).

  <details><summary>Outline, story bible and editor</summary>

  - **Outline**: chapters and scenes, each scene with beats, POV, characters present, a target word count, a status
    and a summary. **Plan chapters** and **Plan scenes** ask the model for a plan; **Summarize** writes a scene or
    chapter summary. Every proposal is a card you accept, edit or reject.
  - **Story bible**: characters, places and other entries as Markdown files with front matter (aliases, keyword
    triggers, priority, always-include).
    - An entry goes into a request when its name, an alias or a trigger appears in the beats or the text near the
      cursor, when it is the scene's POV or present, or when it was used earlier in the scene.
    - The **Context** tab shows each part's tokens against its cap, every included entry and why, and what was cut to fit.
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
    opened read-only instead of being reset. Closing the window first saves or journals open text, and asks before it
    closes when something could not be saved.

  </details>

  <details><summary>Checks, tracked state and interviews</summary>

  - **Check** (scene toolbar) and **Check chapter** (chapter menu) ask the model to read a scene against the bible,
    the story so far and the tracked state, and list problems: continuity, character, timeline, POV, tense. Each
    problem quotes the scene and is marked in the margin; **Jump**, **Fix** (a Rewrite you accept or reject) or
    **Dismiss** (remembered per scene in `.rulz\checks.json`) in the **Checks** tab.
  - **Tracked state** (`state.json`): facts per character or thing (location, what they know or carry, condition,
    relationships), each true from one scene until another in reading order.
    - **Update state** asks the model what changed in a scene; you accept or reject each change before anything is
      written.
    - The **State** tab shows the state before or after the current scene and lets you add, edit, end or remove facts.
      Facts whose scene or entry was deleted, or that end before they start after a scene move, are listed for repair.
    - The state before the scene goes into every request.
  - **Interview** tab: chat with a character, in their voice, who knows only what they know by the current scene
    (their entry, their state and summaries of the scenes they were in). **Add to voice notes** appends an answer to a
    `## Voice` section in the character's entry. For **Dialogue**, or a selection that names a character, that
    character's voice notes come first in the request.

  </details>

  <details><summary>Recording, training data and adapters</summary>

  - **Recording** (Project panel, on by default): every AI action is recorded with what you did with it (accepted,
    mixed, rejected, edited) and, once you stop editing, the final text, in `.rulz\records\<day>.jsonl`. Nothing about
    your writing waits for it.
  - **Export training data…** writes `train.jsonl` (SFT), `pairs.jsonl` (DPO: the alternative you accepted over the ones
    you looked at, and optionally your edits over the model's text) and a manifest into a new folder outside the project.
    Cut-off, rejected and abandoned outputs are left out.
  - **Delete records…** moves them to the Recycle Bin.
  - **Adapters**: the Project panel shows which base model an adapter was trained on and warns on a mismatch; the
    PEFT converter says where to use a converted adapter.

  </details>
- **Writing benchmark** — **Benchmark** on the Writing start page lets 2 to 6 candidates (model, adapters, sampling) write
  the same prompts with the same seeds. You vote blind on pairs and an Elo scoreboard ranks them.

  <details><summary>Voting, settings and speed</summary>

  - Vote A / B / Tie / Skip with the buttons or the keys 1/2/3/S. Use the bundled prompts or your own.
  - **Adjust settings** on a candidate changes its sampling and its load settings (context, GPU layers, KV cache…) for
    that run only; presets and the model's saved settings are not touched.
  - **Settings for all candidates** sets the same values for every candidate. A setting a candidate changed itself wins
    for that candidate.
  - Every output's generation and prompt speed is saved, and the scoreboard shows each candidate's average tokens/s
    (weighted by tokens).
  - Each run is one file you can resume. While a benchmark runs, chat, batch runs, the hardware benchmark and model
    loading wait for it.

  </details>
- **Phone access** (0.26.0) — write from an Android phone with [RulZ Writer for Android](../rulz-writer-android). It needs
  [Tailscale](https://tailscale.com) on the computer and the phone (same account), and LLM Suite has to be running (the
  tray is enough). Turn on **Settings → Phone access → Let my phone connect** and scan the QR code with the phone.

  <details><summary>Pairing, and what the phone can do</summary>

  - The app listens only on the computer's Tailscale address (port 7421 by default), and every phone must show the
    pairing code. **New pairing code** signs out all paired phones.
  - The phone opens projects from the Writing folder and edits scenes and the story bible with the same save rules (a
    changed file is a conflict, never overwritten).
  - It runs the AI actions, summaries, outline proposals, checks, Update state and interviews. They run here on the
    computer as jobs, so a result is kept while the phone sleeps.
  - The phone can't start a job while the computer is generating, and phone jobs are not recorded as training data.

  </details>
- **Adventure mode** (`Ctrl+8`, 0.28.0) — choose-your-own-adventure stories played with the loaded model. The model writes a
  passage and offers choices, and every step is kept so you can go back and take another path. Not yet tried with a real
  model.

  <details><summary>Playing, tracked state and export</summary>

  - **New adventure**: your own idea (title, genre, premise, your character, tone, passage length, 2 to 4 choices,
    model, temperature; eight starter ideas fill the form) or **From a Writing project**, which copies the project's
    characters, places and chapter summaries into the adventure as its world.
  - **Playing**: the model writes a passage in the second person and offers choices; pick one (keys 1 to 4) or type
    what you do.
  - **Paths**: every step is kept as a tree. **Go back here** on any passage, take another path, and switch between paths
    with **Other paths** or the **Map**. A choice you already took shows as visited and goes to that path; Shift+click,
    or Shift with the number key, writes it again.
  - **Changing a passage**: **Try again** writes the latest passage again as another path, **New choices** replaces its
    choices, **Edit** changes the text, choices or state by hand, **Delete branch** removes a passage and everything
    after it.
  - **Tracked state**: inventory, stats and facts that the model updates after each passage and must stay
    consistent with. Each passage keeps its own state, so going back also goes back to what you carried then.
  - **Export** saves the path you are on as one Markdown story. Adventures are saved in the app's data folder
    (`adventures\`); **Delete** sends one to the Recycle Bin.
  - Only one model job runs at a time on the computer: an adventure turn, a phone Writing run or a desktop chat
    waits for the other to finish. Also playable from [RulZ Writer for Android](../rulz-writer-android) (no deletes
    on the phone). Design: [docs/adventure-mode-design.md](docs/adventure-mode-design.md).

  </details>

### Rented GPUs and cloud

- **vast.ai** (`Ctrl+9`, 0.29.0) — run a model on a rented GPU and control everything from here. Only the model server
  runs on the rental; chats, REA, the targets, recordings, grading and the scoreboard stay on this PC.

  **You need** a vast.ai API key (typed in the app and kept encrypted, or taken from `VAST_API_KEY` or the `vastai` CLI)
  and an ssh key in `~/.ssh` that is on the vast.ai account (the app can add it).
  While a saved key cannot be read, the app says so and does not use the other two in its place: paste the key again or
  press **Forget saved**.

  **Costs:** nothing is rented or started without your click. An app rental stops by itself after 30 idle minutes and at
  the latest after 12 hours (both can be changed), but a stopped rental keeps its disk, which is still billed. The app has
  not yet been tried on a real rental; only the scripts for [NInfer models](docs/ninfer-rental-plan.md) have run on one.

  <details><summary>Renting, attaching and auto-stop</summary>

  - **Rent, start, stop, destroy** from the app. Search on-demand offers (GPU memory, price, reliability, download
    speed) and sort them by price, DLPerf/$/hr and more (0.30.0; the last used settings are kept).
  - You see the price, disk and traffic costs and your balance, and confirm. Loading a model, a batch run, an API
    request or a phone never rents or starts anything.
  - A rent request whose answer is lost is never repeated: the app looks for the instance by its label first.
    If you attach that instance yourself, it becomes the app's own rental with the limits you chose when renting.
  - **Attach** uses an instance rented elsewhere. The app never destroys it and leaves it alone while something else
    uses its GPU.
  - **Auto-stop** comes after a 60-second countdown with **Keep running**; **Extend cap** adds hours. A small watchdog on
    the instance enforces the same limits when the app or the PC is off.
  - The hard cap also stops a rental made in the app that never gets past starting (0.115.0).
  - The top bar shows what the rentals cost. Quitting asks what to do with running ones.

  </details>

  <details><summary>Models on a rental</summary>

  - **Models**: pick a model from this PC (its files are uploaded, with resume and checksums) or from Hugging Face
    (downloaded on the instance over 16 connections, with the speed shown, 0.31.0; gated repositories need a token).
    **Set up** installs the llama.cpp Linux CUDA build
    with the same build number as this PC's, checked against GitHub's checksums, and the model's files.
  - A loaded remote model works everywhere a local one does: chat, Reverse Engineering, Writing, Adventure and the API
    server. The API server and the phone only use one that is already loaded. The connection is an ssh tunnel that
    reconnects by itself; the server is reachable from this PC only.
  - Design: [docs/vast-design.md](docs/vast-design.md).

  </details>

  <details><summary>Favorite and ignored machines (0.46.0)</summary>

  - The star on an offer marks its machine as a favorite (listed first), and **Ignore** hides the machine from every
    later search, each with an optional note. "N ignored · Show" brings hidden ones back with **Un-ignore**.
  - A rental's card has **Favorite** and **Ignore this machine** (the rental keeps running). **Settings ▸ vast.ai
    machines** lists both.
  - A machine ignored after you searched is refused when you rent.
  - The lists mark the machine, not the offer, and are shared with every RulZ app that rents on vast.ai
    (`%APPDATA%\RulZ AI Tools Suite\vast-machines.json`).

  </details>

  <details><summary>NInfer models (0.91.0)</summary>

  - Qwen4-35B-A3B in NInfer's format runs on a rented RTX 5090 with NInfer instead of llama.cpp. It reads prompts 5 to 14
    times faster and writes about twice as fast, at 2 to 4% higher perplexity.
  - **Set up** installs a NInfer build this repository publishes (checked with its sha256).
  - After a load the context size and vision come from NInfer, and Chat counts tokens with NInfer's own counter (0.92.0).
  - The rental card shows the share of drafted tokens accepted and of the prompt reused from cache (0.93.0).
  - Loads show NInfer's own stages, and the card shows its room for context (kept per GPU and memory settings and shown in
    the load settings) (0.95.0).
  - **Check quality** runs NInfer's perplexity test against the score measured for the file (0.95.0).
  - Plan and measurements: [docs/ninfer-rental-plan.md](docs/ninfer-rental-plan.md).

  </details>
- **OpenRouter** (`Ctrl+0`, 0.36.0) — use models that run at [OpenRouter](https://openrouter.ai) in Chat, MCP tools,
  Writing, Adventure, Reverse Engineering and batch practice. Their text goes to OpenRouter and to the provider that
  answers; models on this PC and on rentals never send anything there.

  **Costs:** paid models are billed by OpenRouter. The app has a daily limit ($1.00 to start with), but its estimate is
  rough, so one request can end slightly above it. Set a credit limit on the key at OpenRouter as well. Tried with a
  stand-in for OpenRouter, not yet with a real key.

  <details><summary>Key, spending, models and other apps</summary>

  - **Your key** is typed on the page, checked with OpenRouter and kept encrypted. No environment variable or other file
    is read. **Privacy**: requests only go to providers that do not keep or train on prompts, unless you allow it.
  - **Spending**: you can change the daily limit or switch it off. Before each request the app books the most it could
    cost and refuses the request if that would pass the limit; it is settled with what OpenRouter charged. Cost per
    reply, per model and per day are shown.
  - **Models**: pick them from OpenRouter's list (search, free, images, tools, prices per million tokens). Each has a
    context limit (32,768 tokens at first, because Chat and Writing fill what they are given) and a reply limit. Router,
    batch and image-output models are left out. Settings a model does not take are greyed out; load settings, adapters and
    benchmarks do not apply.
  - **Allow other apps** (off at first, per model) lets the API server, RulZ Coding Agent and the phone apps use a model.
    It is only used when a request names it exactly (`openrouter/…`); no fallback or default ever picks one. Web pages
    cannot use them, and on a network address the API key must be set.
  - Practice runs take 1 to 4 tasks at once, with the same tool limits as rentals. A run stops when the limit, the key or
    the credits refuse a request, and the tasks not done can be resumed.
  - Design: [docs/cloud-design.md](docs/cloud-design.md).

  </details>

### Reverse engineering

- **Reverse Engineering mode** (`Ctrl+6`) — runs a local model as a reverse engineer with the REA MCP tools, and
  collects fine-tuning data while it works. Pick a program, library, package or folder and a goal. Static-analysis tools
  run without asking; tools that run the target, attach debuggers or reach devices still ask.

  <details><summary>Sessions, recording and grading</summary>

  - **Goals**: overview, license check, network, config, crypto, hidden strings, or your own.
  - Tuned first for Ornith 1.5 35B-A3B (Heretic MTP APEX I-Mini). The chat gets an RE system prompt and thinking sampling
    for Qwen3.5-family models (temperature 0.6, top-k 20, no repeat penalty).
  - REA's core tools are preloaded, with up to 80 tool rounds per reply (an option). Tools are on even if chats have
    them off.
  - The model's thinking is sent back within a tool loop (interleaved thinking, as the template expects).
  - The tools that run without asking decompile, search, list and annotate. **Run static-analysis tools without asking**
    in the page's options switches this off.
  - **calc**: the RE training kit's sandboxed calculator runs as a built-in MCP server (`calc__calc`) when Python 3 is
    on PATH, so the model computes hash rounds and XOR decoding instead of doing 32-bit math in its head.
    - Since 0.107.0 it also has `sorted`, `pow` (with a modulus of up to 4096 bits), `any`, `all` and generators such as
      `sum(ord(c) for c in s)`. `**` and `**=` are refused.
    - It stops after 60 seconds, refuses single steps that would take minutes, and uses at most 1 GB of memory.
  - **Function triage** (0.111.0): the built-in `rulz__rank_functions` tool ranks the open program's functions for
    the model's goal, so it reads the ones that matter first.
    - The first call has REA decompile every function once (`decompile_all`, kept per program in
      `%APPDATA%\RulZ LLM Suite\re-triage\`); later calls answer at once. A call that takes longer than 4 minutes
      ranks what is done and goes on at the next call. It needs REA 6.8.0 or newer, the first with `decompile_all`;
      an older REA gets a message that says so.
    - When an REA call times out or the connection is lost, the tool ranks the functions it already has, and the next
      call goes on from there. Programs not ranked for 30 days are removed from the folder at start (0.115.0).
    - Strings that Ghidra shows only as an address (`FUN_140004770(0x140017368)`, common when the C runtime is
      linked in) are looked up once in REA's `list_strings` (0.112.0+), page by page for a long list (0.113.0+: REA 7.2
      answers a list over 32 KB in another form, which 0.112.0 read as empty).
    - Rules by topic (licence, crypto, network, config, files, processes, anti-debugging, hidden strings): API calls,
      strings and the constants of known algorithms (MD5, SHA, CRC-32, TEA, FNV, ChaCha and others). Library and
      runtime code (C runtime, thunks, exception handlers, names with two leading underscores, import stubs such as
      `VCRUNTIME140.DLL::__current_exception`, and functions Ghidra's function ID marked "Library Function") is ranked
      last. A function that calls a high-ranked one gets a share of its score.
    - With a document-folder embedding model chosen, each function's summary (calls, strings, constants) is also
      compared with the goal. The vectors are kept per program and model.
    - On for new RE and clone sessions (**Function triage** in the page's options). Batch runs have their own switch,
      off by default, so runs with and without it can be compared.
  - **Recording**: every finished round is saved as llama-server received it (system prompt with the tool catalog,
    tool definitions, every turn) in `%APPDATA%\RulZ LLM Suite\re-data\<chat id>\`. A chat's data goes to the Recycle
    Bin with the chat. The trash button under **Sessions and training data** asks first, then moves only the recorded
    data there (or deletes it for good when Windows can't); a chat of this app stays.
  - **Grading**: Solved / Partial / Failed in the chat's RE strip or on the Reverse Engineering page.

  </details>
- **Practice tasks** — targets from the RE training kit with known answers, checked automatically. Generating new sets
  needs Python 3 and Visual Studio Build Tools (the C compiler).

  <details><summary>Tasks, sets and results per model</summary>

  - **Practice tasks**: reads `build/tasks.jsonl` from the RE training kit (`C:\coding\Trainers\re-training-kit`),
    copies a task's binary to a fresh work folder, and checks the final `ANSWER:` line automatically (a port of the
    kit's `verify.py`).
  - The check types are `run`, `config`, `exact`, `keyword`, `env` (the answer is `NAME=value`; the
    program runs with a minimal environment plus that variable) and `file` (the answer is hex bytes, written to a file
    the program is run on).
  - **What counts as a right answer** (0.107.0, the same rules as the kit):
    - The last `ANSWER:` line counts. Quotes, backticks and bold around the label, the line or the value are ignored.
    - `config` and `env`: each part may have its own quotes, backticks or bold, such as `` `a.ini`; `mode=on` ``.
    - `keyword`: the answer must have one of the task's names and none of the names of other algorithms. Short names
      such as RLE count only as a whole word.
    - Sessions graded before keep their grade.
  - **Task sets**: a set is a folder of generated tasks with a label. The kit's `build/` folder is the set
    `original`; every finished folder under `<kit>/sets/<id>/` (one with `set.json` and `tasks.jsonl`) is another.
    - The **Set** dropdown on the practice card picks the set that the family tiles, the task list, **Start next task**
      and batch runs use; the choice is remembered.
    - If two sets hold the same task id the first set's copy is used and the card shows a warning.
    - The API (`/v1/re/overview`, `/v1/re/practice/{id}/prepare|grade`) finds a task in any set; the overview adds
      `sets` and a `set` on each task.
  - **Generate a new set**: **New set…** asks for a label, tasks per family (1 to 50), the families to include and a
    seed, then runs the kit's generator with progress and a Cancel button.
    - The commands are `python -m kit.generate --list-families` and `python -m kit.generate --out <kit>/sets/<id> ...`.
    - **Seeds changed with the kit version of December 25, 2026**: the same seed gives other tasks than in older versions.
      Sets you already have keep working.
    - A set whose programs are missing is repaired from its own sources, not by running its seed again: run
      `python -m kit.generate --rebuild <set folder>` in the kit folder. The error message has the full command.
    - The id is the label's slug plus four random characters. A failed or cancelled run removes its partial folder.
    - The progress and **Cancel** stay when you leave the page and come back, and also show for a set that another app
      started over the API (0.115.0).
  - **Remove set** moves a generated set to the Recycle Bin (never the original); results recorded for its tasks stay.
    It is greyed out while a batch run is going.
  - **Results per model** (0.34.0): the practice tiles show what the model chosen under New session has solved and
    failed; click a family to see each task. **Start next task** and a batch run's **Only unsolved** go by that model
    too, so a new model gets every task. A model on this PC and its copy on a rental count as one (same name), and
    batch results count even when their chats were deleted.

  </details>
- **Batch runs** — **Start batch run** under the practice tasks runs them without you and keeps a score, so two models (or
  one model before and after fine-tuning) can be compared on the same tasks.

  <details><summary>Options and how tasks are graded</summary>

  - **Options**: at most N tasks (taken family by family in turn, so a short run still covers every family), tries per
    task, a time limit per task (counted from the task's first reply, so loading the model is not counted), **Only
    unsolved**, and a label.
  - Each task is a normal recorded practice session in its own chat. The chat can be watched but not changed while its
    task runs; other chats can be used meanwhile.
  - A tool call that would ask for approval is refused instead of waiting (the model is told why and carries on). The form
    warns when a tool every session starts with, such as `rea__open_binary`, still asks, with an **Always allow** button.
  - A task still calling tools at the round limit or the time limit is graded as failed.
  - So is one whose reply with a tool call was cut off at the token limit (the context was full, or the reply limit was
    reached). It is shown as **Cut off** and counts in the score like the other two.
  - **Stop after these tasks** and **Stop now** end a run; the play button on its row runs the tasks not run yet.
  - A run stops by itself when the kit folder cannot be read (a drive that was unplugged, say). Carry on with the play
    button once the folder is back (0.115.0).
  - Every task gets the tool round limit the run started with, also when you change the setting or carry on later.

  </details>

  <details><summary>The list of runs</summary>

  - **Batch runs** lists every run: solved tries out of the tries that ran to an end (errors and tasks you stopped are not
    counted), median tool rounds and time of the solved ones, and a score per task family.
  - It also shows each task's result, rounds, time and largest prompt, with a button to open its chat.
  - A run records the adapters the model had loaded and their strengths, shown next to the model name, so a base model and
    its fine-tune can be told apart.
  - Runs are kept in `%APPDATA%\RulZ LLM Suite\re-batches.json`; removing a run keeps its chats.

  </details>

  <details><summary>Several tasks at once (0.29.0)</summary>

  - Choose how many run side by side on each host and which hosts (this PC, or one or more vast.ai rentals with the model
    set up). On this PC a run can also use up to 4 models at once (0.42.0).
  - Each task has its own REA process on this PC (about 1.3 GB of RAM each) and stays on one model server.
  - Rows show the hosts and, for rentals, the cost and the cost per solved task.
  - **Context per session** starts from the context saved in the model's Reverse engineering load settings, shared out
    over the tasks at once (0.34.1). With a [Basalt](#basalt) model each task gets the whole context.
  - **Stop the rentals when the run ends** is an option.
  - A task cut off by a lost connection goes back to the queue instead of counting as failed.

  </details>
- **Export of RE sessions** — writes `train.jsonl` in the kit's format plus `manifest.json`, from solved sessions by default.

  <details><summary>Format and filters</summary>

  - The format is OpenAI / Hugging Face chat: `messages`, `tools`, `meta`; thinking in `reasoning_content`.
  - At most N sessions per practice task go in (fewest tool rounds first). Sessions whose context was trimmed are left
    out.
  - Email addresses are replaced.
  - When several models practised, **Models** picks whose sessions go in (0.34.0).

  </details>

  <details><summary>Which program a sample is from, and mixing with the kit's own data</summary>

  - Samples of practice tasks have `meta.task`, `meta.family` and `meta.tier`. Since 0.107.1 they also have:
    - `meta.set`: the set's folder name, `original` for `build/`. In the kit's own data `set` is a content id instead, so
      the two never match.
    - `meta.fingerprint`: the program, taken from the kit's `tasks.jsonl` when the session started. It is the same in both
      apps and whatever the task id.
  - The kit's trainers hold out whole programs. They group samples by `fingerprint`, else by `set` and `task`, else by
    `task`, else by `conversation`.
  - Mixing Suite and kit data is safe for that when both have the `fingerprint`: a program is then never on both sides.
  - **A sample has no `fingerprint` if it was recorded before 0.107.1, or on a set made before the kit had them.** The kit
    works it out for its own data, so the same program can then be trained and held out. Use only one of the two sources
    for such tasks, or don't rely on the held-out loss. The same goes for Suite sessions of one task from before and
    after the update.

  </details>
- **Clone** — a clone session rebuilds pieces of the target, or the whole program, as new readable source code. Only clone
  software you have the right to.

  <details><summary>Scope, output folder and limits</summary>

  - The New session card switches between **Analyse** and **Clone**.
  - **Specific pieces** has presets for a file format, network protocol, algorithm, license logic, config and command
    line, or one function, or takes your own description. **The whole program** rebuilds everything.
  - The code is in the language you pick (or the original's).
  - The session writes only into the **output folder** you choose, with two built-in tools that exist only in clone
    sessions: `write_file` (inside the output folder, never over the target) and `read_file` (the output folder and the
    target's folder).
  - The model keeps `NOTES.md` (so it can pick up after the context is trimmed) and a `README.md` saying how to build it
    and what is and isn't reproduced.
  - Clone sessions may run up to **400** tool rounds (an option) and are recorded and graded like other sessions. Exported
    samples carry `meta.kind` (`clone-pieces` or `clone-full`).

  </details>
- **Reverse engineering over the API** — other apps, such as RulZ Coding Agent and RulZ LLM Trainer, can record RE
  sessions here, use the practice tasks and start batch runs.

  <details><summary>Sessions from other apps</summary>

  - A `/v1/chat/completions` request with an `x-rulz-re-session: <id>` header (letters, digits, `_` and `-`, up to 56) is
    recorded as part of that RE session, with its reply.
  - Such sessions are listed, graded, deleted and exported on the Reverse Engineering page like chats, labelled with the
    app's name. Turn it off with **Record sessions from other apps** in the page's options.
  - RulZ Coding Agent 0.16.0 sends these when its **Record tasks for reverse-engineering training** setting is on.
  - Since the other app fits its own context, a request with fewer messages than the one before marks the session as
    trimmed.
  - RulZ Coding Agent 0.18.0 and its phone app use the overview and practice routes to show and start RE tasks.

  | Route | What it does |
  | --- | --- |
  | `POST /v1/re/sessions/{id}` | `client`, `title`, `target`, `goal`, `kind` and `practice` describe the session; `outcome` (`unrated`, `solved`, `partial`, `failed`) grades it |
  | `GET /v1/re/sessions/{id}` | Reads it back; `recording` says whether recording is on |
  | `GET /v1/re/overview` | Every RE session (chats here and other apps' sessions, newest first, with kind, grade and tool rounds), the practice tasks with how often each was tried and solved (never their answers), and the question, clone-piece and language templates |
  | `POST /v1/re/practice/{task}/prepare` | Copies a task's program into a fresh work folder and returns its path and prompt |
  | `POST /v1/re/practice/{task}/grade` | With `target` and `text`: checks the reply's `ANSWER:` line and returns `answer`, `passed` and `expected` |

  </details>

  <details><summary>Task sets and batch runs over the API (0.49.0)</summary>

  Other apps, such as RulZ LLM Trainer, can score a model with and without a LoRA adapter on the same practice tasks.

  | Route | What it does |
  | --- | --- |
  | `GET /v1/re/sets` | Lists the kit's task sets (id, label, number of tasks, families, seed, created) |
  | `POST /v1/re/sets` | With `label`, `perFamily` and optionally `families` and `seed`: starts generating a new set and returns an id |
  | `GET /v1/re/sets/{id}` | Shows its progress, and the new set's id when it is done |
  | `POST /v1/re/batches` | Starts a batch run of a model on this PC and returns its id |
  | `GET /v1/re/batches` | Lists recent runs |
  | `GET /v1/re/batches/{id}` | One run: status, adapters, model, context length, tool-round limit, set, options, a summary (solved, scored, rate, per family) and every try's result, so two runs can be paired task by task |
  | `POST /v1/re/batches/{id}/stop` | With `mode` `after` (the default: after the tasks under way) or `now`: stops a run |

  Starting a run:

  - The body has `label`, `setId`, `modelId`, `adapters` (a list of `{name, scale}`) and `options` (`family`, `maxTasks`,
    `attempts`, `minutesPerTask`, `skills`, `triage`).
  - It waits while the model loads. A caller that gives up before the run starts leaves no run behind.
  - One batch run at a time; a second start is refused until the first ends.
  - **Only unsolved** is always off for API runs, so a base-model run and an adapter run on one model see the same tasks.

  Adapters are a per-run override:

  - They are used for that run only and are never saved in the model's settings.
  - Names must be one of the model's own adapter choices (`adapter_choices`), never a path, at most 4, each with a
    strength within the allowed range.
  - If the model is loaded with other adapters it is reloaded with these (`[]` means none). When the run ends the model
    is unloaded if what is loaded differs from its saved settings.

  Who may call:

  - The routes are refused for a request with an `Origin` header or a foreign `Host`, so a web page cannot start them.
  - A POST is refused with a 403 when the server listens on the network (LAN bind) without an API key.
    The other RE POST calls (kit folder, practice tasks, sessions) are then refused only from another computer (0.115.0).
  - Bodies must be JSON.

  </details>

### App

- **Dark and light themes** — dark is the default; the first launch asks which look you want ("Choose your look").
  Switch any time with the sun/moon button in the top bar or in Settings ▸ Appearance (Dark, Light or System).
- **Easier screens** (0.70.0) — an audit of the loading screens, Settings, Developer, Writing and Adventure against the
  RulZ AI Tools design guide made labels clearer and the keyboard more useful.

  <details><summary>What changed</summary>

  - **Model picker**: shows **Fits in VRAM** (or the other verdicts) next to **Load model**. Its switch says what it
    does: **Save as this model's default settings**.
  - **Settings**: has **On this page** links. The default load settings sit under **Models** and save as you change them
    (no **Save load defaults** button any more).
  - **Writing**: the status bar reads "12 words in this scene · 340 in the chapter · 5,120 in the book". The actions are
    grouped as Write, Change the selected text and Review; a greyed-out button says why when you point at it.
  - **Developer**: says where RulZ Coding Agent's **Coding** settings are.
  - **Keyboard**: tabs and option rows move with the arrow keys, rows on **My Models** open with Enter, and the page
    buttons show their Ctrl+number.
  - **Stories**: Esc also stops a Writing action or an adventure passage. 1 to 4 pick an adventure choice (written under
    the choices).
  - **Screen readers**: every setting is named by its label.

  </details>
- **Fixes from an audit** (0.115.0) — rentals, saving chats, memory estimates, function triage, speed and the API server.

  <details><summary>What changed</summary>

  - **[Rentals](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/LLM-Suite-vast-ai#auto-stop)**: the hard cap also stops a rental stuck in starting. The app says when vast.ai
    ignored a stop, and when its list of rentals or the saved key cannot be read.
  - **[Chats](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/LLM-Suite-Chat#chats)**: a reply is saved about every 2 seconds while it is written. Closing the app saves chats
    and the reply being written, and asks first when something could not be saved.
  - **[Memory estimates](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/LLM-Suite-Loading-Models#memory-estimate)**: right for sliding-window models with
    several parallel requests, and a projector or draft model on the CPU counts as RAM.
  - **[Function triage](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/LLM-Suite-Reverse-Engineering#function-triage)**: a call that fails part way keeps what is done and the
    next one goes on from there. Programs not ranked for 30 days are removed.
  - **Speed**: the chat list, **[My Models](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/LLM-Suite-Model-Library)** and the sessions on the Reverse Engineering page build
    their rows as you scroll, and the window opens a little sooner from the second start on.
  - **[API server](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/LLM-Suite-Local-API-Server#access-and-security)**: with no API key, other computers can no longer change RE
    settings or sessions. Web pages and other computers cannot make it open addresses on this PC or the local network.

  </details>
- **System tray** — optional minimize-to-tray and close-to-tray (Settings ▸ Appearance), so loaded models and the API
  server keep running with the window hidden.
- **Notifications** (0.103.0) — a Windows notification when a benchmark, dataset, judge or practice run, Quantize, a
  download or a llama.cpp build ends while you are in another app; a click opens it (Settings ▸ Appearance).
- GPU/RAM meters (nvidia-smi), keyboard shortcuts (see Settings).

## Engine

Some options need the llama.cpp fork; stock ggml-org builds and rentals do not have the Decensor setting. The app asks the
build once (`llama-server --help`) and leaves an option out when the build does not list it.

| Option | Needs |
| --- | --- |
| Automatic GPU cache, faster repeated text (0.69.0) | The fork at b13411 or newer |
| Remember the cached experts (0.88.0) | A build of the fork that lists `--moe-cache-file` |
| Decensor (0.94.0) | A build of the fork that lists `--decensor` and `--decensor-strength` |

### Build it

Build `llama-server` with CUDA in a separate folder (sm_89 = RTX 40xx, sm_120 = RTX 50xx):

```
cmake -S C:\coding\llama.cpp -B C:\coding\llama.cpp\build-cuda -G "Visual Studio 17 2022" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="89;120" -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
cmake --build C:\coding\llama.cpp\build-cuda --config Release --target llama-server -j
```

The app auto-detects `llama-server.exe` in `C:\coding\llama.cpp\build-cuda\bin\Release`, `build-cuda\bin`,
`build\bin\Release` or `build\bin`. Any other folder containing `llama-server.exe` can be set in Settings.

Child processes get `CUDA_DEVICE_ORDER=PCI_BUS_ID`, and the app remembers your cards (`gpu-order.json`). So a GPU number
stays with its card when nvidia-smi lists the cards in another order after a restart (0.84.1).

### Update it (0.66.0)

**Settings → Engine** can update your llama.cpp checkout to the newest ggml-org release and build it into a new folder. The
build in use is never touched. It needs Visual Studio Build Tools and the CUDA toolkit, and takes about 10 to 30 minutes.

Rentals on vast.ai install the release with the same build number as this PC's engine, so an update here also changes what
the next rental installs.

<details><summary>What each button does</summary>

- **Check** shows the installed build, the build your checkout is at, and the newest `b<N>` release of
  ggml-org/llama.cpp.
- **Update** fast-forwards your checkout to that release. It adds an `upstream` remote once, after asking. It never merges,
  rebases, resets or pushes, and stops if your fork has its own commits or uncommitted changes.
- It then builds `llama-server` into a new folder `build-cuda-b<N>` with the same CMake options as the build in use (shown
  before you confirm), and tests the new `llama-server.exe` (`--version`, `--list-devices`). The build uses the CPU and
  the CUDA compiler.
- It also builds `llama-quantize`, `llama-imatrix` and `llama-perplexity` when they are next to the `llama-server` in use
  (0.115.0). If one of these fails, you get a warning and the new build can still be used.
- **Switch now** moves the app to the new build. Models must be unloaded first; the dialog offers to do it.
- **Switch back** returns to the previous build in one click.
- **Clean up old builds** sends older updater builds to the Recycle Bin after you confirm.

</details>

## Basalt

[Basalt](https://github.com/jesdga95/basalt) (MIT) is a second engine for models on this PC (0.109.0). It runs a fixed list of
models, Qwen4-35B-A3B among them, from its own `.basalt` files on RTX 50-series cards with driver 580 or newer. A `.gguf` model
runs on llama.cpp and a `.basalt` model on Basalt; both can be loaded at once.

- **Settings ▸ Basalt** installs it into the app's data folder (about 0.6 GB: Basalt, a Python of its own and NVIDIA's cuBLAS),
  updates it when you ask, and removes it. Or point it at a build of your own.
- **Discover** has a switch between **GGUF** and **Basalt**.
- Chats, tools, Writing, Reverse Engineering, judges, the API server and the load-settings benchmark work with both engines.

<details><summary>Load settings, memory and what is not available</summary>

- A Basalt model has its own load settings: context length, GPU, KV cache format, drafter and draft window, faster repeated
  text, reading images, parallel requests, thinking, sampling defaults, the VRAM and RAM to leave free, and extra arguments.
- **Faster repeated text** (0.110.0) is Basalt's own prompt lookup (`--suffix-draft`), which it has on by default: it copies
  longer passages that already appeared in the chat when it expects more from them than from the drafter. The switch can
  turn it off, the load-settings benchmark can compare it, and the API's `ngramSuffix` sets it. GLM, Mistral 5 Nano and
  Muse Glimmer 1.5 do not have it, and nothing drafts while speculative decoding is off.
- The memory estimate comes from Basalt's own planner. **Partly in RAM** is normal for mixture-of-experts models: the experts
  that do not fit on the card stay in RAM, and more of them move there as a long chat takes their room.
- Releases of `jesdga95/basalt` are checked against a signature key built into the app, and every download against its sha256.
  Another repository (a fork) can be named under **Advanced**; its releases have the checksums only.
- Requests written for llama-server are translated. The request log says what was left out, such as DRY. Pictures and files
  must be in the request itself: Basalt is started so that it opens no files or web addresses named in one.
- **Decensor** works for the models Basalt can apply a control vector to (Qwen4, Muse Glimmer 1.5, Mistral 5 Nano and
  DeepSeek 4.1), from a **map file**: Basalt cannot work one out itself, so make the map once by loading the same model's
  GGUF with **Decensor ▸ On**, then choose that file here. It needs a newer Basalt than 0.11.0, and it is left out, with a
  line in the load log, with the `k8v4` KV format or while the GPUs share the work as tensors.
- Not available for Basalt models: embeddings, quantizing, quality measurements, custom chat templates, Fast
  resume and rentals. LoRA adapters need a newer Basalt than 0.11.0.
- Going back to 0.108.0: if you run or delete a benchmark there, it deletes the saved Basalt runs that compare KV formats.
- How it is built: [docs/basalt-design.md](docs/basalt-design.md). The guide is in the
  [wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/LLM-Suite-Basalt).

</details>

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
