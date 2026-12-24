# Model Library

The **My Models** page (Ctrl+2) lists every GGUF model in your models folder.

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

Each row shows the model's name (its file name without `.gguf`), architecture, parameter count, quantization, trained context length and size. A small eye icon marks models that have a vision projector.

Type in the search box (**Search names, labels and tags**) to narrow the list, and use **Sort** to order it by name, size or date modified. **Open folder** opens the models folder in Explorer. The line under the title shows how many models there are, their total size and the models folder.

Models on [vast.ai](LLM-Suite-vast-ai) rentals and at [OpenRouter](LLM-Suite-OpenRouter) are listed here too, with a **vast.ai** or **OpenRouter** badge. OpenRouter models come last under their own heading, show their price instead of a file size, and have **Use** instead of **Load**. They are not files on this PC, so they are not counted in the size, have no **Benchmark** or **Move to Recycle Bin**, and are edited on their own pages. A file the app cannot read shows an **Unreadable** badge.

</details>

## Sidecar files

Vision projectors and draft models in the same folder are paired with their model automatically.

<details>
<summary>More details</summary>

Some models come with extra files. RulZ pairs them with the model automatically **when they are in the same folder**:

| Sidecar | How it is recognised | What it enables |
| --- | --- | --- |
| **Vision projector** | The file's architecture is `clip`, or its name contains `mmproj` | Image input. See [Chat](LLM-Suite-Chat#attachments). |
| **Draft head** | The file name starts with `mtp`, `eagle3`, `dflash` or `dspark` (or its architecture ends in `-assistant`) | [Speculative decoding](LLM-Suite-Loading-Models#speculative-decoding) |
| **Extra shards** | `name-00002-of-00005.gguf` and so on | Joined into one model; only the first shard is listed |

Keeping each model, with its own projector and draft head, **in its own folder** is simplest. In a folder with several models, each sidecar goes to the model whose name it matches (quantization tags and words like `mmproj` aside), so `mmproj-Qwen3.5-9B-F16.gguf` goes to `Qwen3.5-9B-Q4_K_M.gguf`. A sidecar with a generic name such as `mmproj-F16.gguf` is only used when the model name stored inside it matches, or when the folder holds one model or several quantizations of one model.

A model whose name merely contains "MTP" (for example `Some-Model-MTP-Q4_K_M.gguf`) is still treated as a model; draft heads are the small files that *start* with `mtp`.

</details>

## Adapters

Since **0.18.0**, LoRA adapter GGUFs (files whose type is `adapter`) are listed in their own **Adapters** section instead of as models. Each row shows the adapter's name, architecture, size, LoRA alpha and the base model it was trained on, when the file records one. Each model's details list the adapters that go with it: every adapter with the same architecture, anywhere in the models folder. How to load them is on [Loading Models](LLM-Suite-Loading-Models#lora-adapters).

**Move to Recycle Bin** works as for models, but is refused while a loaded model is using the adapter.

### Converting a PEFT adapter

Turns a fine-tuning tool's PEFT adapter folder into a GGUF adapter the app can load.

<details>
<summary>More details</summary>

Fine-tuning tools usually save adapters in Hugging Face's PEFT format: a folder with `adapter_config.json` and `adapter_model.safetensors`. **Convert PEFT adapter** turns one into a GGUF in your models folder, using llama.cpp's `convert_lora_to_gguf.py`, which RulZ looks for next to the llama.cpp build it uses.

- **Needs** Python with `torch`, `safetensors` and `transformers` installed.
- **Base model.** Give the base model's folder (only its `config.json` is read) or its Hugging Face model id. With neither, the base named in `adapter_config.json` is used, but only when it is a Hugging Face model id (`owner/name`) or a folder on a local drive (0.41.0+); a network path or anything else stops the conversion and asks you to choose the base, so a downloaded adapter can never make the app open a network share.
- **Inkling 2 adapters** (0.41.0+). Adapters for Inkling 2 models trained with Hugging Face Transformers are handled automatically. Without a base folder, the app fetches only the base model's `config.json` from Hugging Face and passes it as the base folder, so an older `transformers` that doesn't know Inkling 2 is no problem. The adapter's attention weights carry Transformers' names, so the app writes a copy with the names llama.cpp expects into a temporary folder and converts that; the weights themselves are copied unchanged and your adapter folder is never changed. An adapter with weights the app can't rename (for example on the MLP or experts) stops with a message naming one of them.
- **Output.** Pick the type (`f16`, `bf16`, `q8_0`, `f32` or `auto`) and a file name. The converter's output is shown as it runs, and **Cancel** stops it. An existing file is never overwritten: if the name is taken, the conversion fails and says so. Commas and characters Windows doesn't allow are removed from the name.

</details>

## Labels and filters (0.48.0)

File names like `Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL` are hard to read, so you can give any model a **label**: a friendly name, tags and a colour.

- **Adding a label.** Click a row to open the details panel and fill in **Label** at the top, or choose **Add a label…** in the row's **⋯** menu. Type a name, tags separated by commas (for example `coding, favourite`), pick a colour and press **Save label** (or Enter). **Remove** takes the label away.
- **Where it shows.** The label's name replaces the file name in My Models and in the model picker (Ctrl+L), with the colour dot and the tags next to it and the file name underneath. Sorting by name uses the label. The file is not renamed and its load settings stay as they are.
- **Filters.** Under the table header is a row of filters, one per column: **Architecture**, **Params**, **Quant**, **Context** and **Size** (in ranges), and in the Model column **Source** (this PC, vast.ai, OpenRouter), **Tag** and **Vision**, when your models differ there. Each choice shows how many models have it. The **Clear filter** button next to the search (it says **Clear 2 filters** when two are set, and so on), or the filter icon at the right end of the filter row, resets them, and a count shows how many models are left. The search box also finds label names and tags.
- **In the model picker** the same filters are behind the filter button next to the search; the number on it says how many are set. Opening the picker with a model's **Load** button always shows that model, even when the filters would hide it.
- Filters stay set until you change them, also after a restart (0.83.0+). My Models and the model picker each keep their own. Labels are saved in `model-labels.json` in the app's data folder, and are removed with a model you move to the Recycle Bin.

## Model details and defaults

Click a row to open the details panel: architecture, layers, attention heads, experts, sliding window, whether a chat template is included, the sidecar files, and the file path.

At the bottom of the panel you can edit the model's **default load settings** and press **Save as default**. These are used whenever the model is loaded without opening the load panel, for example by a chat or by the [API server](LLM-Suite-Local-API-Server). **Reset** goes back to the app defaults from **Settings → Default load settings**.

**Settings for** above them switches to one mode (Chat, Reverse engineering, Adventure or Writing), which can have its own load settings, sampling and system prompt. See [Settings per mode](LLM-Suite-Loading-Models#settings-per-mode).

## Benchmarking load settings

Loads a model with each combination of settings you choose and shows which is fastest on your hardware.

<details>
<summary>More details</summary>

**Benchmark** in the details panel, or **Benchmark load settings…** in the row's **⋯** menu, opens a benchmark page for that model. It loads the model once for each combination of the settings you choose, sends the same prompts each time, and shows which combination is fastest on your hardware.

- **Setup.** It starts from the model's saved default load settings. For each setting you want to vary, enter the values to try: GPU layers, GPUs (split, one card, or [fill one card first](LLM-Suite-Loading-Models#fill-one-gpu-first-0830) with limits to compare; two or more GPUs), MoE offload and the automatic GPU cache (mixture-of-experts models only), KV cache type, draft tokens (models with a draft model only), faster repeated text, llama.cpp build (when more than one is installed), context length, batch size and micro-batch size. Every combination is run, up to 48. Pick the prompt length (512, 2048 or 8192 tokens), how many tokens to generate, how many timed repeats to run, and the text to write. An optional **Label** names the run in the list of runs. **Skip combinations the estimate says won't fit** leaves out the combinations the [memory estimate](LLM-Suite-Loading-Models) says won't fit.
- **Text to write** (0.87.0). How fast a model writes depends on what it writes. Draft tokens and faster repeated text gain the most on text that is easy to predict, and little on text that is not. So each combination is timed on up to three kinds of text, all ticked to start with (at least one stays ticked): **Conversation**, the answer to a practical question in the model's own chat format; **Structured**, more records of a JSON list that already holds a few, which is very predictable; and **Prose**, the next part of a short story. If the model's chat template can't be applied, the conversation is laid out as plain "User:" and "Assistant:" lines, and the results say so.
- **The prompts.** Each prompt is filled up to the chosen length with made-up notes in which no passage repeats, and ends with a few hundred tokens that set up what the model writes. Only the notes are cut to make the length fit. The prompts are the same on every run. Conversation and prose are written at temperature 0.6 with a fixed seed, so every repeat and every combination draws the same random numbers; structured text is written at temperature 0. End-of-text is ignored, so every request writes the number of tokens you chose.
- **For each combination**, the model is loaded, one untimed warm-up request is sent, and then the timed requests: the repeats for each kind of text, so three kinds take about three times as long as one. The table shows the load time, time to first token and prompt speed (tokens per second, middle value of all timed requests), generation speed, draft acceptance, and peak VRAM per GPU next to the estimate. VRAM is read with `nvidia-smi` about every half second, minus what was already in use before loading.
- **Results.** Each kind of text has its own column with its generation speed, the middle value of its repeats. Hover a value to see the slowest and fastest repeat and the kind's draft acceptance. **Gen t/s** is the mean of the kinds, so no kind counts for more than another, and **Draft hit** is the mean of the kinds that drafted. The row with the highest **Gen t/s** is marked **Fastest**. The save button on a finished row (after a confirmation, **Save as default**) saves that combination as the model's default load settings. Failed and skipped rows say why. Past runs for the model are listed below, and can be deleted.
- **Spread.** The repeats of one kind never give exactly the same speed; the distance between the slowest and the fastest is the spread. **Noisy** marks a row in which the repeats of a kind differ by more than 10% of their middle value: a small difference between that row and another may be chance. Run it again with more repeats and nothing else using the GPUs. **About as fast** marks a row whose **Gen t/s** lies inside the spread of the fastest row, so this run can't tell the two apart; pick between them by VRAM or load time. With one repeat there is no spread to judge by, so run at least two repeats to use these marks.
- **Older runs** were measured with one prompt: a single sentence repeated up to the prompt length, at temperature 0. A model tends to repeat such a prompt back, which is the best case for draft tokens and faster repeated text, so both look faster in those runs than they are in real use. These runs are kept as they are and marked **old repeated-sentence prompt**; they have no columns for the kinds and no spread.
- **While it runs**, every loaded model is unloaded first, and nothing is left loaded when the run ends, however it ends. **Stop** cancels the current load or request. Don't use the app for other chats during a run, or the numbers will be off.
- **Several models** (0.101.0). Tick up to eight local models on the benchmark page and press Start once. They are benchmarked one after another with the same prompts and the same varied settings, each starting from its own saved load settings. A setting that a model can't use is left out for that model and listed before you start. One table then compares the models' best results: speed for each kind of text, prompt speed, time to first token, peak VRAM, context and load time. It says nothing about how good the answers are, and the context can differ between models.
- **While several models run**, chat and other jobs wait until the last one is done. A model that fails is marked and the next one starts. **Stop** ends the whole queue. **Run the models that did not finish** fills the gaps with the settings the queue started with, as long as the app stays open. Each model uses one of the 100 saved runs.
- Runs are saved in `benchmarks.json` in the app's data folder (the newest 100).
- **The memory estimate learns from them** (since 0.45.0): settings that were benchmarked show the measured VRAM, and other settings of the model are corrected by what the benchmarks found. See [Corrected by benchmarks](LLM-Suite-Loading-Models#corrected-by-benchmarks-0450).

Not yet tried on a real GPU.

</details>

## Update notices (0.71.0)

**Check for updates** at the top of My Models compares each model with the Hugging Face repository it came from. A model with a newer version there gets an **Update** badge (for example a re-uploaded quant or a fixed chat template); one whose files were taken down gets **Removed upstream** (your copy keeps working). The count shows next to the folder line.

The model's details show the repository, what changed (old and new size) and **Download update**. The new files download beside the old ones, are checked against the Hub's sha256, and only then do the old files go to the Recycle Bin. Unload the model first: Windows does not let a file in use be replaced. If the Recycle Bin still refuses, the checked download waits on the Discover page until you resume it.

<details>
<summary>More details</summary>

- Files that [Discover](#discover-and-download) downloaded are compared by the sha256 recorded when the download finished, so even a change that keeps the size is found.
- A model from elsewhere counts when it sits in `<models folder>\<owner>\<repo>\` (the layout Discover uses), and is compared by size only.
- Vision projectors and draft files are checked when Discover downloaded them (their names on disk can differ from the repository's).
- **Settings → Models → Check for model updates once a day** runs the check in the background. It is off at first, because it tells Hugging Face which repositories you have.
- The last result is kept in `model-updates.json` and the download records in `model-sources.json`, both in the app's data folder.

</details>

## Quantize (0.79.0)

**Quantize** at the top of My Models (or **Quantize…** in a model's **⋯** menu) makes smaller GGUF files with llama.cpp's `llama-quantize`, which must be next to the `llama-server.exe` the app uses (build the `llama-quantize` target too).

1. **Start from** a model of your library (F16, BF16, F32 or Q8_0 is best; quantizing an already small quant again loses more) or a **Hugging Face model folder** with `config.json` and `.safetensors` files. A folder is first converted to BF16, F16 or F32 with `convert_hf_to_gguf.py` from your llama.cpp checkout; Python with llama.cpp's requirements is needed. You can keep the converted file.
2. Tick the **types** to make, Q8_0 down to IQ1_M, each with a rough size. One file each.
3. An **importance matrix** makes 4-bit and smaller types noticeably better: use a file you have, or make one with `llama-imatrix` from a text file of the kind of writing you will use the model for. Making one runs the model, on the GPUs unless you set GPU layers to 0. The smallest IQ types need one.
4. **Measure quality** (off at first) measures afterwards how far each new file is from the source; see [Measure quality](#measure-quality) below.
5. **More options**: file name, folder, output and token-embedding tensor types, CPU threads.

Files are named `<name>-<TYPE>.gguf` and go next to the source (or the models folder, or a folder you pick). Each is built in a hidden folder and moved into place when done, so a stopped or failed run leaves nothing half-written in the library, and an existing file is never replaced. It runs on the CPU and keeps going if you close the window.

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

The app shows the numbers and gives no verdict. They are saved in `quality-measurements.json` in the app's data folder, and a measured model shows a **Measured quality** line in its details panel (for example `KLD 0.012 · same top token 96.1% · measured against Llama-8B-BF16.gguf`) for as long as the file is the one that was measured: when its size or modified time changes, the line is gone.

- **It needs `llama-perplexity`** next to the `llama-server.exe` the app uses (build the `llama-perplexity` target too). Without it the option is greyed out and Quantize works as before.
- **It runs the models.** The source and then each new file are loaded one after the other, on the GPUs unless you set **GPU layers** to 0, so it takes about the memory and the loading time of each of them, and the full-precision source is the largest. Eject loaded models first if there is not enough GPU memory free beside them.
- **How much text**: 8, 16 or 32 chunks of 512 tokens (16 at first, about 6,000 words). More is slower and more exact. A shorter text uses the chunks it has; with fewer than 1,024 tokens nothing can be measured.
- **The temporary file** holds one value per vocabulary entry for every position that is scored, so it is large: for 16 chunks about 0.25 GB with a 32,000-token vocabulary, 1 GB with 128,000 tokens and 2 GB with 262,000 tokens, and twice that for 32 chunks. The dialog shows the size when the model states its vocabulary size. That much free space is needed in the folder the files go to, on top of the files. The file is always deleted at the end, also when the measurement fails or you stop it.
- **Choosing a text**: ordinary prose of a few tens of thousands of words that was not used for the importance matrix. Measuring on the calibration text flatters the result, and the dialog warns when both are the same file. The wikitext-2 test file (`wiki.test.raw`, which llama.cpp's `scripts/get-wikitext-2.sh` downloads) is the usual choice.
- **The source is what the files are compared with**: the library model you chose, or the GGUF converted from the Hugging Face folder. When the source is itself a small quant (below Q8_0), the numbers compare with that file and not with the original model, and the dialog says so.
- **A measurement that fails or is stopped** changes nothing about the files: they were complete before it began. The dialog reports it as a failed or stopped measurement, not as a failed job, and when one file cannot be measured the others still are.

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
- The row's **⋯** menu has **Add a label…** / **Edit label…** (see [Labels and filters](#labels-and-filters-0480)), **Benchmark load settings…** (see above), **Show in Explorer**, which reveals the file, and **Move to Recycle Bin**.
- **Move to Recycle Bin** removes the model's files after a confirmation, and they can be restored from the Recycle Bin. A model that is currently loaded must be ejected first.

## Discover and download

Since 0.65.0 the **Discover** page finds GGUF models on Hugging Face and downloads them into your models folder.

- **Search** by name, sorted by most downloaded, recently updated or most liked. Gated and private repositories are marked.
- **Open a repository** to see one row per quantization, smallest first, with its size. Split files (`-00001-of-00003.gguf`) are one row; vision projectors (`mmproj`) and MTP draft files are offered as extras under the model and are ticked when they belong to it. A row whose split files are incomplete on Hugging Face can't be downloaded. **On disk** marks one you already have.
- **Fits your GPUs?** Each row is rated **Fits**, **Partly on CPU**, **Won't fit** or **Unknown**, using the same memory estimate as the load panel with your default load settings and the GPU memory free now. Only the start of the file (the GGUF header) is read for this, not the model. When the header can't be read, the rating is estimated from the file size and says so.
- **Download** saves the files to `<models folder>\<owner>\<repository>\`. Large files are fetched over several connections. The downloads list shows progress and speed, with **Pause**, **Resume** and **Cancel**. Downloads that were running when the app closed come back paused, and **Resume** continues where they stopped.
- **Checks:** free disk space is checked first. When the download ends, the file is checked against Hugging Face's sha256 before it is added; a file that doesn't match goes to the Recycle Bin and is not added. An existing file is never overwritten. **Cancel** sends the partial file to the Recycle Bin.
- The new model appears in **My Models** by itself.
- **Gated repositories** use the Hugging Face token set on the [vast.ai page](LLM-Suite-vast-ai). Accept the repository's terms on huggingface.co first. The token is sent only to huggingface.co.

Not yet tried with a real download in the app.
