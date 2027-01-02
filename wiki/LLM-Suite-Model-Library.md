# Model Library

The **My Models** page (Ctrl+2) lists every GGUF model in your models folder, and every `.basalt` model with a **Basalt** badge (0.109.0+, see [Basalt](LLM-Suite-Basalt)).

![My Models page](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-llm-suite/docs/screenshots/my-models.png)

## How the folder is scanned

The app reads every `.gguf` in your models folder (`C:\LLM` by default) and its subfolders, reading only the file headers.

<details>
<summary>More details</summary>

- The default folder is `C:\LLM`. Change it with **Change folder** on the page or in **Settings → Models**.
- The scan is recursive, down to about eight folders deep. Folders and files whose names start with a dot are skipped.
- RulZ reads only the header of each file, so a scan of hundreds of gigabytes takes seconds. The results are cached in `gguf-cache.json` and re-read only when a file's size or date changes.
- The folder is watched. New, removed or changed `.gguf` files show up a couple of seconds later; **Rescan** forces it.
- A folder whose *name* ends in `.gguf` is handled correctly; only real files count as models.

**The list**

- Each row shows the model's name (its file name without `.gguf`), architecture, parameter count, quantization, trained context length and size. A small eye icon marks models that have a vision projector.
- Type in the search box (**Search names, labels and tags**) to narrow the list, and use **Sort** to order it by name, size or date modified.
- The line under the title shows how many models there are, their total size and the models folder. **Open folder** opens that folder in Explorer.
- A file the app cannot read shows an **Unreadable** badge.

**Models that are not on this PC**

- Models on [vast.ai](LLM-Suite-vast-ai) rentals and at [OpenRouter](LLM-Suite-OpenRouter) are listed here too, with a **vast.ai** or **OpenRouter** badge.
- OpenRouter models come last under their own heading, show their price instead of a file size, and have **Use** instead of **Load**.
- They are not files on this PC, so they are not counted in the size, have no **Benchmark** or **Move to Recycle Bin**, and are edited on their own pages.

</details>

## Sidecar files

Vision projectors and draft models in the same folder are paired with their model automatically.

<details>
<summary>More details</summary>

Some models come with extra files. RulZ pairs them with the model automatically **when they are in the same folder**:

| Sidecar | How it is recognised | What it enables |
| --- | --- | --- |
| **Vision projector** | The file's architecture is `clip`, or its name contains `mmproj` | Image input. See [Chat](LLM-Suite-Chat#attachments). |
| **Draft head** | The file name starts with `mtp`, `eagle3`, `dflash`, `dflash2` or `dspark`, or has one of these words in it and its architecture ends in `-assistant`. A file whose architecture is itself `eagle3`, `dflash`, `dflash2` or `dspark` is one whatever its name (0.108.0+) | [Speculative decoding](LLM-Suite-Loading-Models#speculative-decoding) |
| **Per-layer embedding table** | The file holds only the tensor `per_layer_token_embd.weight`, and the model has the same architecture and no such table of its own | Loaded with the model and kept in system RAM, as some Qwen4 GGUFs need (0.90.0+) |
| **Extra shards** | `name-00002-of-00005.gguf` and so on | Joined into one model; only the first shard is listed |

Keeping each model, with its own projector and draft head, **in its own folder** is simplest. In a folder with several models:

- Each sidecar goes to the model whose name it matches (quantization tags and words like `mmproj` aside), so `mmproj-Qwen3.5-9B-F16.gguf` goes to `Qwen3.5-9B-Q4_K_M.gguf`.
- A sidecar with a generic name such as `mmproj-F16.gguf` is only used when the model name stored inside it matches, or when the folder holds one model or several quantizations of one model.

A model whose name merely contains "MTP" (for example `Some-Model-MTP-Q4_K_M.gguf`) is still treated as a model; draft heads are the small files that *start* with `mtp`. A DFlash or DFlash2 head can have the word anywhere in its name (`Some-Model-DFlash2-Q8_0.gguf`), because the file itself says what it is.

</details>

## Adapters

Since **0.18.0**, LoRA adapter GGUFs (files whose type is `adapter`) are listed in their own **Adapters** section instead of as models. How to load them is on [Loading Models](LLM-Suite-Loading-Models#lora-adapters).

- Each row shows the adapter's name, architecture, size, LoRA alpha and the base model it was trained on, when the file records one.
- A model's row lists the adapters that go with it: every adapter with the same architecture, anywhere in the models folder.

**Move to Recycle Bin** works as for models, but is refused while a loaded model is using the adapter.

### Converting a PEFT adapter

Turns a fine-tuning tool's PEFT adapter folder into a GGUF adapter the app can load. It needs Python 3.8 or newer with `torch`, `safetensors` and `transformers` installed.

<details>
<summary>More details</summary>

Fine-tuning tools usually save adapters in Hugging Face's PEFT format: a folder with `adapter_config.json` and `adapter_model.safetensors`. **Convert PEFT adapter** turns one into a GGUF in your models folder. It uses llama.cpp's `convert_lora_to_gguf.py`, which RulZ looks for in the folder of the llama.cpp build it uses and the folders above it.

**Base model.** Give the base model's folder (only its `config.json` is read) or its Hugging Face model id. With neither, the base named in `adapter_config.json` is used:

- Only when it is a Hugging Face model id (`owner/name`) or a folder on a local drive (0.41.0+).
- A network path or anything else stops the conversion and asks you to choose the base, so a downloaded adapter can never make the app open a network share.

**Inkling 2 adapters** (0.41.0+). Adapters for Inkling 2 models trained with Hugging Face Transformers are handled automatically:

- Without a base folder, the app fetches only the base model's `config.json` from Hugging Face and passes it as the base folder, so an older `transformers` that doesn't know Inkling 2 is no problem.
- The adapter's attention weights carry Transformers' names, so the app writes a copy with the names llama.cpp expects into a temporary folder and converts that. The weights themselves are copied unchanged and your adapter folder is never changed.
- An adapter with weights the app can't rename (for example on the MLP or experts) stops with a message naming one of them.

**Output**

- Pick the type (`f16`, `bf16`, `q8_0`, `f32` or `auto`) and a file name. Commas and characters Windows doesn't allow are removed from the name.
- The converter's output is shown as it runs, and **Cancel** stops it.
- An existing file is never overwritten: if the name is taken, the conversion fails and says so.

</details>

## Labels and filters (0.48.0)

File names like `Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL` are hard to read, so you can give any model a **label**: a friendly name, tags and a colour.

**Adding a label**

1. Click a row to open the details panel and find **Label** at the top, or choose **Add a label…** in the row's **⋯** menu.
2. Type a name and tags separated by commas (for example `coding, favourite`), and pick a colour.
3. Press **Save label** (or Enter). **Remove** takes the label away.

**Where it shows**

- The label's name replaces the file name in My Models and in the model picker (Ctrl+L), with the colour dot and the tags next to it and the file name underneath.
- Sorting by name uses the label, and the search box also finds label names and tags.
- The file is not renamed and its load settings stay as they are.

**Filters**

Under the table header is a row of filters, one per column: **Architecture**, **Params**, **Quant**, **Context** and **Size** (in ranges). The Model column has **Source** (this PC, vast.ai, OpenRouter), **Tag** and **Vision**, when your models differ there. Each choice shows how many models have it.

<details>
<summary>More about filters and labels</summary>

- **Clearing.** The **Clear filter** button at the right of the search row (it says **Clear 2 filters** when two are set, and so on), or the filter icon at the right end of the filter row, resets them. A count shows how many models are left.
- **In the model picker** the same filters are behind the filter button next to the search; the number on it says how many are set. Opening the picker with a model's **Load** button always shows that model, even when the filters would hide it.
- **Kept.** Filters stay set until you change them, also after a restart (0.83.0+). My Models and the model picker each keep their own.
- **Where labels are saved.** In `model-labels.json` in the app's data folder. A label is removed with a model you move to the Recycle Bin.

</details>

## Model details and defaults

Click a row to open the details panel: architecture, layers, attention heads, experts, sliding window, whether a chat template is included, the sidecar files, and the file path.

At the bottom of the panel you can edit the model's **default load settings** and press **Save as default**. These are used whenever the model is loaded without opening the load panel, for example by a chat or by the [API server](LLM-Suite-Local-API-Server). **Reset** goes back to the app defaults from **Settings → Default load settings**.

Changes you have not saved are marked **Changes not saved**, with **Discard changes** to drop them. They are kept while you look at other models, until you leave the page (0.115.0).

**Settings for** above them switches to one mode (Chat, Reverse engineering, Adventure, Writing or Coding), which can have its own load settings, sampling and system prompt. See [Settings per mode](LLM-Suite-Loading-Models#settings-per-mode).

## Benchmarking load settings

Loads a model with each combination of settings you choose, sends the same prompts each time, and shows which is fastest on your hardware.

Open it with **Benchmark** in the details panel, or **Benchmark load settings…** in the row's **⋯** menu.

> **Every loaded model is unloaded first**, and nothing is left loaded when the run ends, however it ends. Don't use the app for other chats during a run, or the numbers will be off. **Stop** cancels the current load or request.

<details>
<summary>Setting up a run</summary>

It starts from the model's saved default load settings. (For models on Basalt, see [below](#models-on-basalt).) For each setting you want to vary, tick **Vary** and choose the values to try. Every combination is run, up to 48.

| Setting to vary | Shown when |
| --- | --- |
| GPU layers, KV cache type, context length, batch size, micro-batch size, faster repeated text | Always |
| GPUs: split, one card, or [fill one card first](LLM-Suite-Loading-Models#fill-one-gpu-first-0830) with limits to compare | You have two or more GPUs |
| MoE offload and the automatic GPU cache | The model is a mixture-of-experts model |
| Draft tokens, minimum draft confidence (0.108.0) | The model has a draft model |
| llama.cpp build | More than one is installed |

**Minimum draft confidence** stops a draft early once the draft head is less sure than the value, so fewer wrong guesses are checked. It matters most with many draft tokens, so vary the two together. Combinations with a confidence run with the draft on; **off** under draft tokens is run once, not once per confidence.

Then pick:

- the prompt length (512, 2048 or 8192 tokens), how many tokens to generate and how many timed repeats to run
- the **Text to write** (0.87.0), see the next box
- an optional **Label**, which names the run in the list of runs
- **Skip combinations the estimate says won't fit**, which leaves out the combinations the [memory estimate](LLM-Suite-Loading-Models#memory-estimate) says won't fit

</details>

<details>
<summary>Several models in one queue (0.101.0)</summary>

Tick up to eight local models on the benchmark page and press Start once. They are benchmarked one after another with the same prompts and the same varied settings, each starting from its own saved load settings. A setting that a model can't use is left out for that model and listed before you start.

One table then compares the models' best results: speed for each kind of text, prompt speed, time to first token, peak VRAM, context and load time. It says nothing about how good the answers are, and the context can differ between models.

- **While several models run**, chat and other jobs wait until the last one is done.
- A model that fails is marked and the next one starts. **Stop** ends the whole queue.
- **Run the models that did not finish** fills the gaps with the settings the queue started with, as long as the app stays open.
- Each model uses one of the 100 saved runs.

</details>

<details>
<summary>Text to write and the prompts</summary>

How fast a model writes depends on what it writes. Draft tokens and faster repeated text gain the most on text that is easy to predict, and little on text that is not. So each combination is timed on up to four kinds of text. The first three are ticked to start with, and at least one stays ticked:

| Kind | What the model writes | Temperature |
| --- | --- | --- |
| **Conversation** | The answer to a practical question, in the model's own chat format | 0.6, fixed seed |
| **Structured** | More records of a JSON list that already holds a few, which is very predictable | 0 |
| **Prose** | The next part of a short story | 0.6, fixed seed |
| **Copying** (0.108.0) | The notes in the prompt again, word for word | 0 |

**Copying** is the best case for draft tokens and faster repeated text. Tick it to see what they do when a model hands back a long text or file it was given, such as code with a small change. It counts in the mean speed like the other kinds, so compare it with runs that also had it ticked. Pick a prompt longer than the text to generate, or the notes run out before the end.

- With the fixed seed, every repeat and every combination draws the same random numbers.
- If the model's chat template can't be applied, the conversation is laid out as plain "User:" and "Assistant:" lines, and the results say so.
- Each prompt is filled up to the chosen length with made-up notes in which no passage repeats, and ends with a few hundred tokens that set up what the model writes. Only the notes are cut to make the length fit.
- The prompts are the same on every run.
- End-of-text is ignored, so every request writes the number of tokens you chose.

</details>

<details>
<summary>What is measured and how to read the results</summary>

For each combination, the model is loaded, one untimed warm-up request is sent, and then the timed requests: the repeats for each kind of text. Three kinds take about three times as long as one.

| Column | What it shows |
| --- | --- |
| **Load** | The load time |
| **First token**, **Prompt t/s** | Time to first token and prompt speed (tokens per second), the middle value of all timed requests |
| **Gen t/s** | Generation speed: the mean of the kinds, so no kind counts for more than another |
| **Conversation**, **Structured**, **Prose**, **Copying** | The generation speed of each kind, the middle value of its repeats. Hover a value to see the slowest and fastest repeat and the kind's draft acceptance |
| **Draft hit** | Draft acceptance: the mean of the kinds that drafted |
| **VRAM**, **Estimate**, **Diff** | Peak VRAM summed over the GPUs, next to the estimate. Read with `nvidia-smi` about every half second, minus what was already in use before loading |

Marks and buttons on a row:

- **Fastest** is the row with the highest **Gen t/s**.
- **Noisy** marks a row in which the repeats of a kind differ by more than 10% of their middle value: a small difference between that row and another may be chance. Run it again with more repeats and nothing else using the GPUs.
- **About as fast** marks a row whose **Gen t/s** lies inside the spread of the fastest row, so this run can't tell the two apart; pick between them by VRAM or load time.
- The save button on a finished row (after a confirmation, **Save as default**) saves that combination as the model's default load settings.
- Failed and skipped rows say why. A row is also skipped when the llama.cpp build left out an option it was meant to use.

The repeats of one kind never give exactly the same speed; the distance between the slowest and the fastest is the spread. With one repeat there is no spread to judge by, so run at least two repeats to use the **Noisy** and **About as fast** marks.

</details>

<details>
<summary>Past runs</summary>

- Past runs for the model are listed below the setup, and can be deleted. They are saved in `benchmarks.json` in the app's data folder (the newest 100).
- **The memory estimate learns from them** (since 0.45.0): settings that were benchmarked show the measured VRAM, and other settings of the model are corrected by what the benchmarks found. See [Corrected by benchmarks](LLM-Suite-Loading-Models#corrected-by-benchmarks-0450).
- **Runs from before 0.87.0** were measured with one prompt: a single sentence repeated up to the prompt length, at temperature 0. A model tends to repeat such a prompt back, which is the best case for draft tokens and faster repeated text, so both look faster in those runs than they are in real use.
- These older runs are kept as they are and marked **old repeated-sentence prompt**; they have no columns for the kinds and no spread.

</details>

Not yet tried on a real GPU.

### Models on Basalt

Since 0.109.0 the benchmark also measures models that run on [Basalt](LLM-Suite-Basalt). They have three settings to vary: **KV format**, **Draft window** and **Context length**. llama.cpp and Basalt models can be in one queue; a setting one of them does not have is left out for it.

<details>
<summary>How Basalt is measured, and how to compare the engines</summary>

- Basalt is asked with streamed chat requests, with thinking off. The kinds of text, the temperature and the seed are the same as for llama.cpp. The prompts are cut to within a few tokens of the chosen length, and each begins with another number, so nothing comes from the prompt cache.
- Basalt cannot be told to ignore the end of a text, so a reply may stop before the chosen number of tokens. It counts from 64 tokens on, or from the chosen number when that is smaller. A shorter one is asked for once more; if it is short again, the row is marked failed and says what to do.
- Hover a value under **Gen t/s** to see how many tokens the prompts and replies really had.
- **Comparing the engines:** llama.cpp continues the text itself and always writes all the tokens, while Basalt is asked for the text in a chat. With drafting on, most Basalt models also copy passages that repeat earlier text, which llama.cpp does only with **Faster repeated text** on. Treat a small difference as a tie.
- Basalt runs do not change the memory estimates of llama.cpp models.

</details>

## Update notices (0.71.0)

**Check for updates** at the top of My Models compares each model with the Hugging Face repository it came from. A model with a newer version there gets an **Update** badge (for example a re-uploaded quant or a fixed chat template); one whose files were taken down gets **Removed upstream** (your copy keeps working). The count shows next to the folder line.

The model's details show the repository, what changed (old and new size) and **Download update**:

- **Unload the model first**: Windows does not let a file in use be replaced.
- The new files download beside the old ones and are checked against the Hub's sha256. Only then do the old files go to the Recycle Bin.
- If the Recycle Bin still refuses, the checked download waits on the Discover page until you resume it.

<details>
<summary>More details</summary>

- Files that [Discover](#discover-and-download) downloaded are compared by the sha256 recorded when the download finished, so even a change that keeps the size is found.
- A model from elsewhere counts when it sits in `<models folder>\<owner>\<repo>\` (the layout Discover uses), and is compared by size only.
- Vision projectors and draft files are checked when Discover downloaded them (their names on disk can differ from the repository's).
- **Settings → Models → Check for model updates once a day** runs the check in the background. It is off at first, because it tells Hugging Face which repositories you have.
- The last result is kept in `model-updates.json` and the download records in `model-sources.json`, both in the app's data folder.

</details>

## Quantize (0.79.0)

**Quantize** at the top of My Models (or **Quantize…** in a model's **⋯** menu) makes smaller GGUF files with llama.cpp's `llama-quantize`. It runs on the CPU and keeps going if you close the window.

**Needs** `llama-quantize` next to the `llama-server.exe` the app uses (build the `llama-quantize` target too). A Hugging Face folder also needs Python 3.8 or newer with llama.cpp's requirements.

1. **Start from** a model of your library or a **Hugging Face model folder**. Quantizing an already small quant again loses more.
2. Tick the **types** to make, Q8_0 down to IQ1_M, each with a rough size. One file each.
3. Choose an **importance matrix**: it makes 4-bit and smaller types noticeably better, and the smallest types (IQ2 and IQ1) need one. Making one runs the model, on the GPUs unless you set GPU layers to 0.
4. **Measure quality** (off at first) measures afterwards how far each new file is from the source; see [Measure quality](#measure-quality) below.
5. **More options**: file name, folder, output and token-embedding tensor types, CPU threads.

<details>
<summary>More details</summary>

**The source**

- A library model is best as F16, BF16, F32 or Q8_0.
- A Hugging Face folder has `config.json` and `.safetensors` files. It is first converted to BF16, F16 or F32 with `convert_hf_to_gguf.py` from your llama.cpp checkout. You can keep the converted file.

**The importance matrix**

Use a file you have, or make one with `llama-imatrix` from a text file of the kind of writing you will use the model for.

One it makes is put next to the new files as soon as it is ready, so it stays when a later type fails or you stop the job. The same goes for a converted file you chose to keep (0.115.0).

**The files**

- They are named `<name>-<TYPE>.gguf` and go next to the source (or the models folder, or a folder you pick).
- Each is built in a hidden folder and moved into place when done, so a stopped or failed run leaves nothing half-written in the library. An existing file is never replaced.
- Free disk space is checked for all the ticked types together before the job starts (0.115.0).
- A hidden `.rulz-quantize-…` folder left by a crash is deleted when the next job writes to the same folder, once nothing in it changed for 24 hours (0.95.11).
- If another program (often antivirus) holds the finished file open, the app waits up to 30 seconds. After that the job fails, says so, and the finished file is lost.

</details>

### Measure quality

Quantizing alone gives no number for what a smaller file loses. Since 0.87.0, with **Measure quality** set to **Yes**, the app measures it after the files are written, with llama.cpp's `llama-perplexity`:

1. The source is run once over a text file you choose, and what it predicts at every position is saved in a temporary file.
2. Each new file is run over the same text and its predictions are compared with the saved ones.

The results appear under the progress bar, one row per file next to its size:

| Number | How to read it |
| --- | --- |
| **KLD** | The mean KL divergence from the source's predictions, with its uncertainty. 0 means identical; lower is closer to the source. |
| **Same top token** | How often the file picks the same most likely next token as the source, in percent. |
| **Perplexity ratio** | The file's perplexity on this text divided by the source's. 1 means the same; above 1, the file predicts the text worse. |
| **99.9% KLD** | How far off the file is at its worst positions: 999 of 1000 are closer to the source than this. |

The app shows the numbers and gives no verdict.

Before you start:

- **It needs `llama-perplexity`** next to the `llama-server.exe` the app uses (build the `llama-perplexity` target too). Without it the option is greyed out and Quantize works as before.
- **It runs the models.** The source and then each new file are loaded one after the other, on the GPUs unless you set **GPU layers** to 0. It takes about the memory and the loading time of each of them, and the full-precision source is the largest. Eject loaded models first if there is not enough GPU memory free beside them.
- **It needs disk space** for a large temporary file, in the folder the files go to and on top of the files: up to about 4 GB, depending on the model's vocabulary and how much text you choose.

<details>
<summary>More details</summary>

**The temporary file** holds one value per vocabulary entry for every position that is scored:

| Vocabulary | 16 chunks | 32 chunks |
| --- | --- | --- |
| 32,000 tokens | about 0.25 GB | about 0.5 GB |
| 128,000 tokens | about 1 GB | about 2 GB |
| 262,000 tokens | about 2 GB | about 4 GB |

The dialog shows the size when the model states its vocabulary size. The file is always deleted at the end, also when the measurement fails or you stop it.

**The text**

- **How much**: 8, 16 or 32 chunks of 512 tokens (16 at first, about 6,000 words). More is slower and more exact. A shorter text uses the chunks it has; with fewer than 1,024 tokens nothing can be measured.
- **Which**: ordinary prose of a few tens of thousands of words that was not used for the importance matrix. Measuring on the calibration text flatters the result, and the dialog warns when both are the same file.
- The wikitext-2 test file (`wiki.test.raw`, which llama.cpp's `scripts/get-wikitext-2.sh` downloads) is the usual choice.

**The source** is what the files are compared with: the library model you chose, or the GGUF converted from the Hugging Face folder. When the source is itself a small quant (below Q8_0), the numbers compare with that file and not with the original model, and the dialog says so.

**Where the numbers are kept**

- They are saved in `quality-measurements.json` in the app's data folder.
- A measured model shows a **Measured quality** line in its details panel, for example `KLD 0.012 · same top token 96.1% · measured against Llama-8B-BF16.gguf`.
- The line stays for as long as the file is the one that was measured: when its size or modified time changes, it is gone.

**A measurement that fails or is stopped** changes nothing about the files: they were complete before it began. The dialog reports it as a failed or stopped measurement, not as a failed job, and when one file cannot be measured the others still are.

</details>

## NInfer models (0.91.0)

A model that runs on [NInfer](LLM-Suite-vast-ai#ninfer-models-0910) on a rented RTX 5090 is listed here like other vast.ai models, with the **vast.ai** badge. You add it on the [vast.ai](LLM-Suite-vast-ai) page (**Remote models**, **Add**, **A NInfer model**); for now the only one is **Qwen4-35B-A3B (NInfer)**.

<details><summary>More details</summary>

- Its row shows its size (34 GB, one `.ninfer` file), but no architecture, parameter count, quantization or context length, and no eye icon: those come from a GGUF file's header, and a `.ninfer` file has none.
- The context size and whether it takes images are read from NInfer after it loads. Qwen4-35B-A3B (NInfer) takes images.
- **Load** opens the load settings, as for other vast.ai models. NInfer uses only some of them (context length, parallel requests, KV cache, vision, its own draft, thinking and seed); llama.cpp's GPU settings are ignored and LoRA adapters are refused. The full list, and how sampling and token counts work on NInfer, are on the [vast.ai page](LLM-Suite-vast-ai#ninfer-models-0910).
- It is not a file on this PC, so it has no **Benchmark**, **Quantize** or **Move to Recycle Bin**, and is not counted in the folder size.

</details>

## Other actions

- **Load** opens the load panel with that model selected.
- The row's **⋯** menu has **Add a label…** / **Edit label…** (see [Labels and filters](#labels-and-filters-0480)), **Benchmark load settings…** and **Quantize…** (see above), **Show in Explorer**, which reveals the file, and **Move to Recycle Bin**.
- **Move to Recycle Bin** removes the model's files after a confirmation, and they can be restored from the Recycle Bin. A model that is currently loaded must be ejected first.

## Discover and download

Since 0.65.0 the **Discover** page finds GGUF models on Hugging Face and downloads them into your models folder. Since 0.109.0 the switch at the top also shows [Basalt models](LLM-Suite-Basalt#get-a-model).

1. **Search** by name, sorted by most downloaded, recently updated or most liked. Gated and private repositories are marked.
2. **Open a repository** to see one row per quantization, smallest first, with its size. **On disk** marks one you already have.
3. **Check whether it fits.** Each row is rated **Fits**, **Partly on CPU**, **Won't fit** or **Unknown**.
4. **Download** saves the files to `<models folder>\<owner>\<repository>\`.

Good to know:

- **Split files** (`-00001-of-00003.gguf`) are one row. A row whose split files are incomplete on Hugging Face can't be downloaded.
- **Extras.** Vision projectors (`mmproj`) and MTP draft files are offered under the model and are ticked when they belong to it.
- **The rating** uses the same memory estimate as the load panel with your default load settings and the GPU memory free now. Only the start of the file (the GGUF header) is read for this, not the model. When the header can't be read, the rating is estimated from the file size and says so.
- **Large files** are fetched over several connections. The downloads list shows progress and speed, with **Pause**, **Resume** and **Cancel**. Downloads that were running when the app closed come back paused, and **Resume** continues where they stopped.
- **Checks.** Free disk space is checked first. What the running and queued downloads on that drive still need counts as used (0.115.0). When the download ends, the file is checked against Hugging Face's sha256 before it is added; a file that doesn't match goes to the Recycle Bin and is not added.
- **Your files.** An existing file is never overwritten. **Cancel** sends the partial file to the Recycle Bin.
- The new model appears in **My Models** by itself.
- **Gated repositories** use the Hugging Face token set on the [vast.ai page](LLM-Suite-vast-ai). Accept the repository's terms on huggingface.co first. The token is sent only to huggingface.co.

Not yet tried with a real download in the app.
