# Loading Models

Press **Ctrl+L** to open the model picker. Choose a model on the left, adjust its settings on the right, and click **Load model**.

![The load panel](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-llm-suite/docs/screenshots/load-model.png)

Good to know about the list:

- Models show their [labels](LLM-Suite-Model-Library#labels-and-filters-0480) here.
- The filter button next to the search filters the list by architecture, parameters, quantization, context, size, source, tag or vision. Filters stay set until you change them, also after a restart.
- The window opens on the model selected in the top bar, or else the one you used last (0.83.0+). When the filters hide that model, the first one in the list is picked.

- Models with a **Basalt** badge run on [Basalt](LLM-Suite-Basalt#load-it) and have their own settings. This page is about llama.cpp models.

The same settings appear in **My Models** (as that model's saved defaults) and in **Settings → Default load settings** (for models without their own).

## Settings

The main load settings: context length (how much text the model sees at once), GPU offload, flash attention and the KV-cache type. The defaults work for most models.

<details>
<summary>More details</summary>

| Setting | What it does |
| --- | --- |
| **Context length** | How many tokens the model can see at once. The slider goes up to the model's trained maximum. **Auto (fit)** lets llama.cpp choose what fits in memory. Default: 8K. Longer contexts need more memory for the KV cache. |
| **GPU offload** | **Auto (fit to VRAM)** fits as many layers as possible into free VRAM; **All layers on GPU** forces everything onto the GPU; **Custom layer count** sets an exact number. Layers that don't fit run on the CPU, which is slower. |
| **MoE expert offload** | Shown for mixture-of-experts models. Keeps the experts in system RAM so a big model runs on a smaller card. **Off** by default. See [MoE expert offload](#moe-expert-offload). (0.14.0+) |
| **GPUs** | **Split across all GPUs (by free memory)**, **Only GPU *n*** (to keep a model on one card), **Fill GPU *n* first** (0.83.0+: as much as fits on one card, the rest on the others), or **Custom split**, which gives each GPU a slider. See [Splitting a model across GPUs](#splitting-a-model-across-gpus). |
| **Flash attention** | Auto, On or Off. Auto is right for almost everyone. |
| **K cache / V cache** | The numeric type of the KV cache. `Q8_0` is the default for new models and roughly halves its memory with little quality loss (`F16` is full precision). Lower types save more at a cost. |
| **Vision projector** | Shown when the model has an `mmproj` file. On by default; turn it off to save its memory when you don't need images. **Keep vision projector on CPU** keeps it loaded but in system memory, saving 0.5–1.5 GB of VRAM at the cost of slower image reading. |
| **Speculative decoding** | Shown when the model has built-in MTP layers or a draft head, or when any draft file is in your models folder, with its own settings. See [Speculative decoding](#speculative-decoding). |
| **Faster repeated text** | Copies longer passages that already appeared in the chat. Off by default. See [Faster repeated text](#faster-repeated-text-0690). (0.69.0+) |
| **Decensor** | Takes the model's refusals out while it runs. Off by default. See [Decensor](#decensor-0940). (0.94.0+; a Basalt model from 0.114.0, map file only) |

About the KV cache:

- The **Save VRAM (Q8_0, about half the size)** and **Full precision (F16)** buttons set the K and V cache at once, and the draft head's cache too.
- A quantized V cache needs flash attention: with **Flash attention** set to **Off**, the V cache uses `F16`.

</details>

### Thinking

New in 0.57.0. The model's thinking default, set when it loads, for every request that leaves thinking on **Auto** (chats set to Auto, and programs using the [local API server](LLM-Suite-Local-API-Server)). A chat's own [Thinking setting](LLM-Suite-Chat#thinking-mode) wins over it.

| Setting | What it does |
| --- | --- |
| **Thinking** | **Auto** (the model's template decides), **On** or **Off**. Passed as `--reasoning on` / `--reasoning off`; Auto adds nothing. |
| **Reasoning effort** | **Default** (nothing sent) or a level, passed as `--reasoning-effort`. Hidden when Thinking is Off. |
| **Thinking budget** | The most tokens it may think before the answer is forced (`--reasoning-budget`, 0 to 1,000,000); empty = unlimited. Hidden when Thinking is Off. |

> **The model's template must accept the effort level, or every request fails.** Qwen4, for example, takes low, high and xhigh. A level in a single request is different: since 0.86.0, one the template does not have is sent as the nearest one it has.

Writing and Adventure always send their requests with thinking off. A note on those modes' load screens says these settings only affect other programs that use the model. Since 0.57.0 those requests also work when the model was loaded with a reasoning effort (here or as `--reasoning-effort` in **Extra llama-server arguments**).

### Advanced

CPU threads, batch sizes, parallel slots, seed and other rarely needed llama.cpp options.

<details>
<summary>More details</summary>

| Setting | What it does |
| --- | --- |
| **CPU threads** | Empty means automatic. |
| **Batch size / Micro-batch size** | How many prompt tokens are processed at once. Larger values read long prompts faster and use more memory. |
| **Parallel slots** | How many requests share the context at once (default 1). |
| **Seed** | Empty means random. |
| **Memory-map the model file (mmap)** | On by default; loads weights lazily from disk. Off reads the whole file at load. Works with old and recent llama.cpp builds (0.107.3+). |
| **Keep model in RAM (mlock)** | Prevents Windows from paging the model out. Works with old and recent llama.cpp builds (0.107.3+). |
| **llama.cpp build** | Pins the model to one build. See [A llama.cpp build per model](#a-llamacpp-build-per-model-0730). (0.73.0+) |
| **Chat template override** | Path to a Jinja chat template, for models whose built-in one is missing or wrong. |
| **Tensor overrides** | Custom tensor placement for llama-server's `--override-tensor`: one `pattern=buffer` rule per line, such as `blk\.(3[0-9])\.ffn_.*_exps=CPU` to keep the experts of layers 30–39 on the CPU. (0.14.0+) What CPU rules keep in RAM is left out of the [memory estimate](#tensor-overrides-in-the-estimate-0470)'s VRAM (0.47.0+). |
| **Extra llama-server arguments** | Anything else, appended last, such as `--no-warmup`. |

RulZ always starts `llama-server` with `--jinja` (use the model's own chat template), `--reasoning-format deepseek` (so reasoning arrives separately from the answer), `--no-webui` and a localhost-only host.

For a model on a [vast.ai](LLM-Suite-vast-ai) rental, the settings that only work on this PC are left out:

- **GPUs**, **CPU threads** and **Keep model in RAM (mlock)**
- **llama.cpp build** and **Chat template override**
- the **Automatic GPU cache** choice, **Faster repeated text** and **Decensor**

A model at [OpenRouter](LLM-Suite-OpenRouter) has no load settings at all.

</details>

### API server sampling

How the model picks its words when other programs use it through the Local API Server: temperature, top-k, top-p and so on.

<details>
<summary>More details</summary>

The **API server sampling** section is next to **Advanced** (since **0.9.0**; called **Sampling defaults** before 0.34.1). It applies when **other programs** use the model through the [Local API Server](LLM-Suite-Local-API-Server).

| Group | Settings |
| --- | --- |
| Basic | **Temperature**, **Top K**, **Top P**, **Min P**, **Repeat penalty**, **Presence penalty** |
| [DRY](LLM-Suite-Chat#repetition-and-variety) (0.20.0+) | **DRY multiplier**, **DRY base**, **DRY allowed length**, **DRY look-back**, **DRY sequence breakers** |
| [XTC](LLM-Suite-Chat#repetition-and-variety) (0.20.0+) | **XTC probability**, **XTC threshold** |

Model makers often publish recommended values; this is where they go. Leave a box empty to keep llama.cpp's default.

- The values are passed to `llama-server` when the model loads (`--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--presence-penalty`), so a request that leaves a value out gets yours. Reload the model after changing them.
- **Override what programs send** also replaces the values a request sets. Turn it on for programs that always send their own, such as Claude Code with its temperature. Boxes you leave empty still keep the request's value.
- **Save as default** so models the API server loads on its own use them too.
- Chats and the app's modes are not affected: they use their own [sampling settings](LLM-Suite-Chat), see **Own sampling** under [Settings per mode](#settings-per-mode).
- Since **0.34.1** it is set under **All modes** only. It is the same whichever mode the model is loaded for.

</details>

## Memory estimate

Before you load, the app shows how much memory the model will need and whether it fits on your GPU.

<details>
<summary>More details</summary>

Below the settings, an estimate shows what the load is expected to need: the **weights**, the **KV cache** for the chosen context and cache types, a small overhead, and the amount that goes on the GPU.

It compares that with the VRAM currently free (from `nvidia-smi`) and shows one of:

- **Fits in VRAM**
- **Partly on CPU (slower)** — it fits overall, but some layers will run on the CPU
- **Likely out of memory**
- **VRAM unknown** — `nvidia-smi` isn't available

**System RAM.** Since 0.95.2 the layers left on the CPU are checked against free system RAM too: if they would need more than about 80% of it, the verdict is **Likely out of memory**. The **Weights** tile shows how much stays in RAM. With [MoE expert offload](#moe-expert-offload) on, the experts kept in system RAM are left out of the GPU total and shown there too. A vision projector or draft model set to the CPU counts as RAM too (0.115.0).

**Hybrid models.** In models such as Qwen4, Qwen3.5 and Qwen3-Next, only some layers (often one in four) keep a KV cache that grows with the context. Since 0.88.3 the estimate counts only those.

**Sliding-window models.** In models such as Gemma 3, most layers keep only a window of the context, one for each parallel request. Since 0.115.0 the estimate counts one window per request; before, it counted one for all of them.

**Several GPUs.** Under the totals, each GPU the model would use gets its own line: its share of the model, the VRAM it needs against the VRAM it has free, and a bar that turns red when that GPU would overflow. **Fits in VRAM** only appears when *every* GPU fits on its own, so a split that overloads a smaller card is flagged even if the cards have enough room in total.

**How exact it is.** The estimate errs on the high side and is a guide, not a guarantee; it never blocks a load. If other programs are using your GPUs, free VRAM is lower than the card's total, and the estimate accounts for that. When loading a model unloads the previous one, the memory that model is using on each GPU counts as free.

</details>

### Tensor overrides in the estimate (0.47.0)

Tensors that your **Tensor overrides** rules keep on the CPU are counted in system RAM, not VRAM.

<details>
<summary>More details</summary>

Tensors that a [Tensor overrides](#advanced) rule keeps in a CPU buffer (`CPU`, or a `*_Host` buffer), such as `per_layer_token_embd=CPU`, are taken off the GPU share and counted in system RAM, as llama.cpp places them:

- The first rule whose pattern is found in a tensor's name decides where it goes, so a rule that sends a tensor to a GPU buffer before a CPU rule keeps it on the GPU.
- Experts that [MoE expert offload](#moe-expert-offload) already moved to the CPU are not counted twice.
- Tensor sizes are read from every shard of a split model, so a table shipped as its own shard (such as the 10+ GiB per-layer token embedding table of some Qwen4 GGUFs) counts too. Models already in the library are read again once to record them.
- llama.cpp keeps a per-layer embedding table (`per_layer_token_embd.weight`, in Qwen4 and Gemma 3n/4) in system RAM by itself. Since 0.95.1 it is counted there without a rule, unless a rule sends it to a GPU buffer.

The **Weights** tile shows how much the rules keep in RAM (with the experts, if MoE offload is on), and the Tensor overrides box shows it under its label. The RAM check, and the fits / likely out of memory verdict, include these tensors.

</details>

### Corrected by benchmarks (0.45.0)

Once you've benchmarked a model, its memory estimate uses what was measured on your PC.

<details>
<summary>More details</summary>

Once you have run the [load-settings benchmark](LLM-Suite-Model-Library#benchmarking-load-settings) for a model, the estimate for that model on this PC uses what the benchmark measured. A note under the figures says which of these applies:

- **Measured.** These exact settings were benchmarked. The GPU figure is the measured peak (the highest, when several runs match), for example "Measured in a benchmark on 28 Nov with a 2K prompt: 13.9 GB (estimate 20.8 GB)".
- **Corrected.** Other settings of the same model get the plain estimate plus the difference the benchmarks found on each GPU (the largest one, so the figure stays cautious), for example "Corrected from 5 benchmark results with a 2K prompt: -6.8 GB (plain estimate 20.8 GB)".

Only benchmarks that put the model on the GPUs the same way count for a correction (same GPU layers, MoE offload, tensor overrides, split, projector, draft settings, LoRA adapters and extra arguments). Context length and KV cache type may differ.

The fits / partly on CPU / likely out of memory verdict follows the measured or corrected figure, whether that is higher or lower than the plain estimate, and so does the benchmark's **Skip combinations the estimate says won't fit**. A few things to know:

- A benchmark prompt is 512 to 8192 tokens. Some buffers, such as the Inkling prompt scratch buffer, can grow on longer prompts, so a measurement may be lower than the real peak in use. The note names the prompt length that was measured.
- Benchmarks where llama.cpp itself chose how much to load are not used for corrections: GPU layers **auto** (unless the server log shows every layer on the GPU), or an empty context length.
- An exact match on such settings, or on **Split across all GPUs** with two or more GPUs, counts only when every GPU has at least as much free memory as it had during the benchmark.
- Older benchmarks are not used for corrections where the estimate of that time was wrong: before 0.88.3 for hybrid models (such as Qwen4) and with **Tensor overrides** set, before 0.95.1 for models with a per-layer embedding table, before 0.115.0 for sliding-window models (such as Gemma 3) loaded with more than one parallel request. A benchmark of exactly the same settings still is.
- Measurements from another llama.cpp build are used only when none exist for the current one, and the note says "from an older llama.cpp build".
- With **Fill GPU *n* first** or the **Automatic GPU cache** the estimate is never corrected: what goes where depends on the memory that is free when you load.
- Removing a benchmark run removes its measurements. Only the newest 100 runs are kept.
- Estimates for models on a vast.ai rental are not changed.

</details>

## MoE expert offload

Mixture-of-experts models can keep their experts in system RAM and the rest on the GPU, so a big model runs on a smaller card.

<details>
<summary>More details</summary>

Mixture-of-experts models (Qwen3 / Qwen3.5 MoE, Gemma 4 26B-A4B, gpt-oss and others) hold many "experts" per layer but use only a few for each token. The model library lists them as "*n* of *m* experts active".

The experts are most of the file (about 85–90% for the models tried), yet each one is read only now and then. Keeping them in system RAM and everything else on the GPU makes a big model run much faster than with fewer GPU layers.

| Choice | What it does | llama-server flag |
| --- | --- | --- |
| **Off** (default) | Leaves the experts to **GPU offload** | none |
| **Automatic GPU cache** (0.69.0+) | Keeps the experts in RAM and the most used ones in the free VRAM. See [below](#automatic-gpu-cache-0690) | `--moe-cache-fit` |
| **All experts on CPU** | Keeps all expert weights in system RAM; attention and the shared weights stay on the GPU | `--cpu-moe` |
| **Experts of first N layers** | Does that for the first N layers only | `--n-cpu-moe N` |

How to choose:

- Start with **All experts on CPU** and set **GPU offload** to **All layers on GPU**, so the freed VRAM is used.
- If VRAM is left over, switch to **Experts of first N layers** and lower N until the estimate says the model no longer fits, then go back up one or two.
- The [memory estimate](#memory-estimate) reads each layer's expert size from the model file, takes it off the GPU total and shows "*x* GB experts in RAM" under **Weights**. If the experts don't fit in free RAM, it says **Likely out of memory**.
- Older model-library entries are read again once after updating to 0.14.0, so the sizes are known.

</details>

### Automatic GPU cache (0.69.0)

For a mixture-of-experts model that is too big for your VRAM: the experts stay in system RAM, and the free VRAM holds the ones used most.

Choose **Automatic GPU cache** under **MoE expert offload**. llama.cpp works out the sizes when the model loads. If the whole model fits in VRAM, it uses no cache.

- **Needs** a llama.cpp build that has the option, such as the speedyrulz/llama.cpp fork at b13411 or newer. With another build the choice is greyed out, and a model that already has it set loads without it.
- **It takes almost all free VRAM.** While a model uses the cache, its chip in the top bar has a **Free VRAM** button. It gives the cache's memory to other programs, such as a game or an image workflow, while the model stays loaded; replies are slower meanwhile. **Take VRAM back** takes the memory again.

**Remember the cached experts (0.88.0).** A new cache is empty, so the first replies after a load are slower while it fills. With this switch on (it is on at first, under **Automatic GPU cache**), the cache starts with the experts it held when the model was last unloaded or the app was closed. Loading takes a little longer, because those experts are read first.

<details>
<summary>More about the cache</summary>

- Set a **context length** instead of **Auto (fit)**, and leave **GPU offload** on **Auto** and the batch sizes empty. Otherwise the cache gets less room.
- [Unloading idle models](#several-models-at-once) counts the cache as memory that unloading the model frees.
- An extra argument that places the experts itself (such as `--cpu-moe` or `--moe-cache-mib`) wins over this setting.
- It is not used on rentals.

In a test with Gemma 4 26B-A4B on an RTX 4060 Ti 16 GB, the cache was 9.1 GB. New text was written at 41 to 59 tokens per second; with the VRAM freed, replies were clearly slower.

After **Take VRAM back**:

- Fork builds from b13413 on load the same experts into the cache again, so the speed is back with the next reply. In the test this took 3 to 4 seconds for 9.1 GB.
- With an older build the cache starts empty and fills as the model writes, and replies are slower until then.
- If another program still uses the VRAM, the model keeps working without the cache and you can try again later.

</details>

<details>
<summary>More about remembering the experts</summary>

- It needs a build of the fork that has `--moe-cache-file`. With a fork build from before that, the text under the switch says so, the load log has a line `[option skipped] Remember the cached experts`, and the cache starts empty as before.
- Which experts the cache held is kept in a small file per model, in the `expert-cache` folder of the app's data folder. It holds no weights, only which experts were in the cache and how often and how recently each was used.
- The app asks the model's server to write the file before it unloads the model and before the app closes. A model that crashes or is ended from Task Manager keeps the file of the time before.
- The server only uses a file that was written for the same model file.
- The same file serves every load of a model, whatever its settings. With a smaller cache than last time, the experts that were used most and most recently are loaded.
- The [benchmark](LLM-Suite-Model-Library#benchmarking-load-settings) never reads or writes the file, so every run starts with an empty cache.

What it gains, measured on an RTX 4000 Ada (20 GB, PCIe 4.0) with Qwen3-30B-A3B at Q8_0, which does not fit on it (the cache got 14.9 GB):

- Reading the remembered experts added 0.6 seconds to a load of 45 to 60 seconds.
- The first reply started about 0.1 seconds sooner, and its first 16 tokens came up to 10% faster. After that the speed was the same.
- The replies were identical with and without the file.
- Over a fast PCIe link the cache fills within the first tokens of a reply, so the gain is small there; it should be larger on a slower link.

With a cache much smaller than the experts, a reply of another kind than the last ones can start a little slower, because the remembered experts are kept over the new ones at first (measured: 8% slower over 128 tokens with a 6 GB cache). Turn the switch off if your prompts change kind often and the cache is small.

</details>

## Splitting a model across GPUs

With several GPUs, choose to split by free memory (the default), use one card, fill one card first, or set each card's share yourself.

<details>
<summary>More details</summary>

With more than one GPU, the **GPUs** setting decides where the model goes:

- **Split across all GPUs (by free memory)** — llama.cpp's default: each GPU takes a share in proportion to its free VRAM.
- **Only GPU *n*** — the whole model on one card.
- **Fill GPU *n* first** — as much as fits on that card, then the others. See [below](#fill-one-gpu-first-0830).
- **Custom split** — one slider per GPU, from 0 to 100%. Moving one slider rescales the others so the total always stays at 100%; with two GPUs they simply trade off. A GPU at 0% isn't used. Next to each slider is that GPU's estimated VRAM against its free VRAM, shown in red when it won't fit.

The custom split is passed to llama.cpp as `--tensor-split` and is saved with the model's settings like everything else. The model weights, KV cache and draft head are divided by the shares; each GPU in use also needs a fixed amount for its own working buffers, and the vision projector (if any) goes on the first GPU.

</details>

### Fill one GPU first (0.83.0)

Use this when one of your cards is faster than the other. Under **GPUs**, pick **Fill GPU *n* first** for the faster card. The app puts as many layers as fit on it, the rest on the other GPUs, and whatever still doesn't fit in system RAM.

**Most VRAM to use on GPU *n* (GB)** limits how much of that card the model may take. Leave it empty (**Auto**) to use what is free, with a 5% margin. The line below it shows the result, for example "30 layers on GPU0, 11 on GPU1".

<details>
<summary>More details</summary>

- The layers are worked out again at every load from the memory that is free at that moment, after idle models were unloaded. The window shows what would happen now.
- Only whole layers are placed, so a card can end up a little under its limit.
- With **Context length** on **Auto (fit)**, the app picks the largest context that keeps the whole model on the GPUs, and never less than 8K (or the model's own maximum, when that is smaller).
- With **GPU offload** set to **All layers on GPU** or a number, that number is kept, and the load can fail when it doesn't fit.
- Layers in system RAM make replies slower. The verdict then says **Partly on CPU**.
- The [automatic GPU cache](#automatic-gpu-cache-0690) takes free VRAM itself, so the limit does not apply to it. When the whole model fits on the GPUs, it loads without the cache.
- Inkling loop models are not put in system RAM by this setting.
- It needs at least two GPUs. With one GPU, on a rental, or when the free memory can't be read, the model loads like **Split across all GPUs**.
- The setting is saved per model. Models you already set up keep the split they have.

Tried on two 16 GB cards with a 19.5 GB model (no GB limit set, nothing left for system RAM).

</details>

### Inkling 2 loop models

Inkling 2 Mini is split across GPUs differently; the app works that out for you.

<details>
<summary>More details</summary>

Inkling 2 Mini (architecture `inkling2_loop`) runs part of its layers several times. llama.cpp gives every pass its own KV cache slot and divides those slots, plus the output layer, over the GPUs, instead of the weights. A plain `--tensor-split 55,45` would therefore put every layer's weights on the first GPU.

Since 0.39.0 LLM Suite converts the split for these models, so the weights land as the percentages say:

- It does this for **Custom split**, and for **Split across all GPUs** on two or more GPUs, where it works out the shares from each GPU's free memory.
- A line under **GPUs** shows the value it passes, for example "llama.cpp gets 13,36 so the weights split 55/45".
- With **Only GPU *n***, or a number of GPU layers smaller than the whole model, nothing is converted.
- Passing a split turns llama.cpp's automatic fitting off, so with the context length left empty the model's full trained context is used, and the estimate counts that.

Inkling models (loop or not) also need a large **prompt scratch buffer** for their relative-position bias:

- It grows with the context length times the **micro-batch** size: about 6.5 GB per GPU at 65,536 tokens and micro-batch 512, about a quarter of that at 128.
- The memory estimate includes it. When it doesn't fit, the estimate says which micro-batch (512, 256, 128, 64 or 32) would.
- LLM Suite never changes the micro-batch for you.

</details>

## Speculative decoding

A small draft model guesses several words ahead and the main model checks them in one go: the same answer, only faster.

<details>
<summary>More details</summary>

Some models ship with a small **draft head** file next to them (`mtp-*.gguf` is the common kind; EAGLE-3, DFlash, DFlash2 and DSpark heads are recognised too). When a model has one, RulZ passes it to llama.cpp, which uses it to guess several tokens ahead and verifies the guesses in one step.

**The output is identical; it is only faster** when the guesses are right often enough.

- It is **on by default** when a draft head is found. Turn it off per model with the switch in the load panel.
- **Draft tokens per step** is **Auto** by default (0.108.0+): 7 for a DFlash or DFlash2 head, 2 for every other kind.
- The 2 comes from testing on a Gemma 4 26B-A4B model with its MTP head: 2 beat llama.cpp's default of 3. Roughly 60 to 70 percent of the drafted tokens were accepted, for around 45 percent more tokens per second on a single GPU.
- The 7 is how DFlash heads are commonly run. It has not been measured with this app, so it may not be the fastest for your model. The [load-settings benchmark](LLM-Suite-Model-Library#benchmarking-load-settings) can compare draft lengths and minimum confidences on your own computer.
- The draft head adds a little VRAM (about 0.2 GB in that case).
- Your results depend on the model, your GPUs and the kind of text. Compare tokens per second in the chat stats with the switch on and off.

</details>

### Built-in MTP layers

Some models carry their draft layers inside the main file; the app finds and uses them.

<details>
<summary>More details</summary>

Many Qwen 3.5 and later GGUFs with "MTP" in the name carry their MTP layers **inside the main model file** instead of a separate one.

- RulZ looks for those layers when it scans the file (in every part of a split model), and uses them by default.
- llama.cpp runs them on the model's own weights, so there is no extra file to load and **Draft head placement** isn't shown.
- **My Models** lists them as **Built-in MTP layers** in the model's details.

A file only counts if the layers are really there. Some conversions keep the MTP setting but strip the layers out, and those are treated as having none.

</details>

### Choosing the draft model

Which draft to use: automatic, the model's built-in layers, or a draft file you pick. The draft must come from the **same base model**: a mismatched one fails to load or only slows things down.

<details>
<summary>More details</summary>

With speculative decoding on, **Draft model** picks which draft to use:

| Choice | What it uses |
| --- | --- |
| **Automatic** | What was found with the model: its built-in MTP layers, or else a draft file in the same folder. The label shows which. |
| **Built-in MTP layers** | The model's own layers (listed only when it has them). |
| *A file name* | Any draft file anywhere in your models folder, with its folder in brackets; since 0.88.2 also one in a folder without a model. |

Picking a file lets several quantizations of one model share a single head, for example a Q6_K using the `mtp-*.gguf` that sits next to the Q5_K_M.

The choice is saved with the model's settings and the memory estimate follows it. To switch drafting off completely, use the switch above.

</details>

### Draft head settings

Fine-tuning for speculative decoding. A box left empty is left to llama.cpp.

<details>
<summary>More details</summary>

With speculative decoding on, a box of settings appears below the switch. A box left empty isn't passed to llama.cpp, so its own default applies. **Auto** does the same, except for **Draft tokens per step**, where the app picks the number. The same settings are under **Settings → Default load settings** for models that have a draft head.

| Setting | What it does | llama-server flag |
| --- | --- | --- |
| **Draft tokens per step** | Most tokens drafted at once. **Auto** (the default, 0.108.0+) is 7 for a DFlash head and 2 for the others; empty uses llama.cpp's 3. A number you typed, or saved before 0.108.0, is kept until you press **Auto**. | `--spec-draft-n-max` |
| **Minimum draft tokens** | Skip drafting when fewer tokens would be proposed. Empty = 0. | `--spec-draft-n-min` |
| **Minimum draft confidence** | Stop a draft early once the draft head's confidence drops below this (0–1). Empty = 0. DFlash2 heads are often run with 0.35 to 0.45. | `--spec-draft-p-min` |
| **Draft sampling** | **Greedy** takes the draft head's top pick; **Probabilistic** samples it and checks it by rejection sampling. **Auto** leaves it to llama.cpp. | `--spec-draft-sampling` |
| **Draft head placement** | **GPU**, **CPU** or **Auto**. CPU frees its VRAM (and removes it from the estimate) but drafts more slowly. | `--spec-draft-ngl` |
| **Draft K cache / V cache** | Numeric type of the draft head's own KV cache. Default `Q8_0`. | `--spec-draft-type-k` / `-v` |

</details>

## LoRA adapters

Load a model with one or more LoRA adapters, small fine-tuned add-ons that change how it answers.

<details>
<summary>More details</summary>

Since **0.18.0**, a model can be loaded with one or more **LoRA adapters**: small add-on files made by fine-tuning, which change how the model answers without a new copy of the whole model.

- **Which adapters are offered.** Every adapter GGUF anywhere in your models folder whose architecture matches the model (see [Model Library](LLM-Suite-Model-Library#adapters)).
- **Base model warning.** When an adapter records the base model it was trained on and that name doesn't match, a warning is shown. The check compares names, so a fine-tune of a fine-tune can show the warning even when the adapter is right.
- **Picking them.** Tick each adapter in the **Adapters** section of the load panel and set its **Strength** (1 is the strength it was trained at; 0 switches it off; the range is -4 to 4). This is the default strength for chats and the API server. A model can load up to 16 adapters.
- **How they are passed.** Each adapter goes to `llama-server` with its own `--lora` flag, and the default strengths are set right after the model is ready. If setting them fails, the app shows strength 1, which is what llama.cpp then uses.
- **Memory.** Adapter sizes count toward the [memory estimate](#memory-estimate).
- **Paths with a comma.** llama.cpp splits the flag on commas, so an adapter whose path contains one is greyed out. Rename the file or folder.
- **Per chat.** Each chat can change the strengths without a reload: see [Chat settings](LLM-Suite-Chat#chat-settings-right-panel).
- **From other apps.** `adapters` and `adapter_choices` in the [load-config API](LLM-Suite-Local-API-Server#load-settings-from-other-apps).
- **On a vast.ai rental** (0.40.0+). Pick them in the remote model's **Settings**, then run **Set up** so they are uploaded: see [LoRA adapters on a rental](LLM-Suite-vast-ai#lora-adapters-on-a-rental).

</details>

## Remember settings

Save the settings you chose as the model's defaults, or reset them.

<details>
<summary>More details</summary>

**Save as this model's default settings** (bottom of the load panel; called **Remember settings for this model** before 0.70.0) saves what you chose as that model's defaults. **Reset** next to it forgets them. With a mode chosen under **Settings for**, the switch reads **Save as this model's … settings** for that mode.

- **Fit verdict.** Since **0.70.0** the verdict (**Fits in VRAM**, **Partly on CPU** and the others) also shows next to **Load model**, so you can see it without scrolling to the estimate.
- **Already loaded.** The panel opens with the settings the model is running with, adds an **Eject** button, and **Load model** becomes **Reload with these settings**.
- **Other apps** can change these saved defaults through the [API server](LLM-Suite-Local-API-Server#load-settings-from-other-apps). RulZ Coding Agent's **Model settings** does this, for example. Changes made there show up here the next time you open the load panel.

</details>

## Settings per mode

Each model can have its own settings for Chat, Reverse engineering, Adventure, Writing and Coding.

<details>
<summary>More details</summary>

Since **0.33.0** each model can have its own settings for **Chat**, **Reverse engineering**, **Adventure** and **Writing**, and since **0.35.0** for **Coding**. Open the model in **My Models** (or the settings of a model on the [vast.ai](LLM-Suite-vast-ai) page) and pick a mode under **Settings for**. Each part is optional:

| Part | What a mode does without it |
| --- | --- |
| **Own load settings** | Uses the model's default load settings. |
| **Own sampling** | Chat: the sampling in **Settings → New chats**. Reverse engineering, Adventure and Writing: their built-in values. Coding: RulZ Coding Agent's own. |
| **System prompt** | Chat: the app's default system prompt. The other modes: nothing is added. |

In Chat your system prompt replaces the app's default for new chats; in the other modes it is added after the built-in prompt.

**When they apply**

- **Chat and Reverse engineering**: new chats and sessions, [practice tasks](LLM-Suite-Reverse-Engineering#practice-tasks) and batch runs included. Existing ones keep their settings. An empty chat you have not changed follows the model you select.
- **Coding** (0.35.0): the tasks of [RulZ Coding Agent](Coding-Agent-Model-Settings#settings-per-mode) 0.23.0 or later. Its reverse-engineering, practice and batch tasks use Reverse engineering. LLM Suite itself has no Coding page.
- **Adventure**: from the next passage. A temperature set on the adventure wins. The choices are always written without stop strings, avoid words, DRY and XTC, so they stay readable.
- **Writing**: new projects start with the sampling; open projects keep theirs (the reset button in the **Project** panel takes over the model's Writing sampling). The prompt is used for every request.
- **Load settings**: when the model is loaded for that mode. A mode's own load settings are a full copy, so later changes to the model's default load settings do not reach it.

**In the load panel**

- **Settings for** (called **Load for** before 0.70.0) opens on the mode of the page you are on when the model has load settings for it, else on **All modes**. The hint next to it says which settings the model loads with.
- The save switch and **Reset** there are about the load settings of the choice shown.
- Since **0.34.1** the load panel also has the mode's **Own sampling**. Changes to it are saved for the model when you load it, whether the save switch is on or not.

Before 0.34.1 a mode's load settings had their own **Sampling defaults**, which chats and practice never used. If you entered values there, a notice offers **Use these for** that mode: it fills them in as the mode's own sampling, and they are saved when you save or load.

**Reloading for a mode**

If the model is already loaded with other settings than the mode wants, a bar on the page offers **Reload with … settings**. Nothing reloads by itself; **Keep as is** hides the bar until the model is loaded again. A model you loaded with settings of your own is left alone in a mode that has no load settings.

**Where they are not used**

- The [API server](LLM-Suite-Local-API-Server), the load benchmark and the writing benchmark use the model's default settings, not a mode's.
- Phones cannot change these settings or see their values. [Writer for Android](Writer-Android-App) shows whether a model has its own Writing or Adventure settings and can ask for a model on this PC to be reloaded with them.

</details>

## A llama.cpp build per model (0.73.0)

**llama.cpp build** under **Advanced** in a model's load settings (on My Models or in the load dialog, also per mode) pins the model to one build:

- **App's engine** (the default): whatever **Settings ▸ Engine** points to.
- A build the [llama.cpp updater](LLM-Suite-Building-the-Engine) made, or the build in use before the last switch.
- **Another folder…** (the folder button next to the list): any folder with a `llama-server.exe`.

What a pinned model does:

- It keeps loading with its build when the app's engine is updated or switched, and **Clean up** never offers a build a model is pinned to.
- If the pinned folder stops working, the load says so and names the folder; it does not fall back to another build.
- At load, the engine options (automatic GPU cache, faster repeated text) are asked of the pinned build.
- vast.ai rentals always use the build that matches the app's engine, and the API server's load settings never show or change the folder.

## Several models at once

By default, loading a model **unloads the previous one**. Turn off **Unload the previous model when loading another** in **Settings → Models** to keep several loaded; each is a separate process with its own memory.

The top bar shows every loaded model with its progress, a log button and an eject button; **Ctrl+E** ejects them all.

The chat sends messages to the model that is **selected** in the top bar. The [API server](LLM-Suite-Local-API-Server) can use any loaded model, or load one on demand.

### Make room for a model

Since 0.64.0, with that setting off, **Load** and **Reload** check whether the model fits in GPU memory, GPU by GPU, using benchmark measurements where there are some.

If it won't fit and unloading idle models on this PC would make room, the app asks **Unload X and Y to load Z?**, offering the models used least recently first:

- **Unload and load** unloads those models, reads free memory again, and loads. If the model still does not fit, it is not loaded, and the message says so.
- **Load anyway** loads as before (the model may load partly on the CPU, or fail for lack of memory).
- **Cancel** does nothing.

<details>
<summary>What is checked, and when it does not ask</summary>

- Models in use by a chat, a batch run, an API request or lease, or a phone job are never offered.
- The choice is checked again just before anything is unloaded. If a model came into use meanwhile, the app asks again or stops with a message, and nothing is unloaded.
- CPU-only loads (0 GPU layers), rentals and OpenRouter models are never asked about. When nvidia-smi cannot be read, the load goes as before.
- If another model is still starting, the check waits for it (up to 3 minutes), so that the memory reading is right.
- Opening a chat or a writing job with a model that is not loaded yet still loads it as before, without asking.

</details>

## Faster repeated text (0.69.0)

Copies longer passages that already appeared in the chat instead of writing them token by token. Turn it on with **Faster repeated text** in the load settings; it is off by default. It needs the same llama.cpp build as the [automatic GPU cache](#automatic-gpu-cache-0690), and is not used on rentals.

<details>
<summary>More details</summary>

- It helps when the model repeats long text or code. In a test with Gemma 4 26B-A4B on an RTX 4060 Ti, repeating a short piece of code ran at 86 to 90 tokens per second instead of 61.
- New writing gains nothing, and short edits can be a little slower: in the same test they ran between the same speed and 41 tokens per second instead of 55.
- The output quality is unchanged: the model checks every copied token.
- It works with or without a draft head for [speculative decoding](#speculative-decoding).
- A `--spec-type` in the extra arguments wins over it.

</details>

## Decensor (0.94.0)

Takes the model's refusal direction out while it runs, so it answers prompts it would otherwise refuse. The model file is
not changed. Choose it with **Decensor** in the load settings (also per mode); it is off by default.

- **On (work out the map on first load)**: the first load of a model works out a small refusal map (200 KiB to 1.3 MiB)
  from the model itself and keeps it; later loads of that file reuse it. Working it out takes a few seconds for a 7B
  model and about 20 seconds for a 27B, on the GPUs the model loads on. Nothing is downloaded.
- **Use a map file**: uses a map you already have (`.gguf`). A map made for one quantization of a model works for the
  other quantizations of the same model.
- **Needs** a llama.cpp build of the fork with `--decensor`; see [Building the engine](LLM-Suite-Building-the-Engine).
- **Strength** (0.1 to 2.0, default 1): how much of the refusal direction is removed.
- **Settings ▸ Engine ▸ Decensor maps** shows the folder the maps are kept in (`%LOCALAPPDATA%\llama-decensor`), with **Open folder**.

<details>
<summary>More details</summary>

- With another build, on rentals, or when the extra arguments contain `--decensor` or `--control-vector`, the load
  goes on without it and the load log says why.
- It costs at most about 20 MiB of VRAM, so the memory estimate does not change, and speed stays the same.
- In tests on several model families, refusals went from 30 of 30 test prompts to 0 to 2, while answers to ordinary
  prompts stayed almost the same (the same next word 95 to 98% of the time).
- [Fast resume](#fast-resume-0680) keeps prompts processed with and without Decensor apart, so turning it on or off,
  or changing the strength, never reuses the wrong one.

</details>

### On a Basalt model (0.114.0)

A [Basalt](LLM-Suite-Basalt) model takes the decensor too, from a **map file** only. A refusal map is a control vector, and
Basalt removes a control vector's direction from the residual stream, which is the same thing. **Strength** is passed on as
the control vector's scale.

- **Make the map with llama.cpp first.** Basalt cannot work one out itself, because it hands out none of the hidden states
  that the map is worked out from. Load the same model's GGUF once with **Decensor ▸ On**, then pick the file that appears
  in `%LOCALAPPDATA%\llama-decensor` as the Basalt model's map file.
- **The model has to be one Basalt applies a control vector to:** Qwen4, Muse Glimmer 1.5, Mistral 5 Nano and DeepSeek 4.1.
  The setting is not shown for the others.
- **Needs a newer Basalt than 0.11.0**, the same version that LoRA adapters need.
- **Not with** the `k8v4` KV cache format, nor while the GPUs share the work as tensors; Muse Glimmer 1.5 takes it on one
  card only. The load goes on without the decensor and the load log says which of these left it out.
- Basalt keeps the chats of an adapted model apart from the plain model's, so turning the decensor on or off reads a chat
  that goes on afterwards from its start again.

## Fast resume (0.68.0)

Long chats are saved to disk when a model is unloaded, so they continue quickly after the next load. It is on by default and needs llama.cpp **b13375 or newer**.

> **The files hold the text of your chats, unencrypted.** Prompts that other programs send through the [API server](LLM-Suite-Local-API-Server) are saved too.

**Settings → Fast resume** has the **Save long chats to disk** switch, the **Size limit (GB)** (50 at first), the space used now and **Clear saved chats**. The files used longest ago are deleted first, and 10 GB of the drive always stay free.

<details>
<summary>More details</summary>

Before it can answer, a model has to process the whole chat. In a long chat that takes a while after every load.

With Fast resume, `llama-server` writes the long prompts it has processed (8,000 tokens or more) to disk when a model on this PC is unloaded or the app closes. After the next load with the same model and settings, the chat or Writing project continues from there.

Time to the first word of the next message in a 30,000-token chat after a reload, measured on an RTX 5060 Ti with 16 GB:

| Model | Without Fast resume | With Fast resume | Saved file |
| --- | --- | --- | --- |
| Gemma 4 12B Q4_K_M | 17.1 s | 1.6 to 1.8 s | 760 MB |
| Qwen 3.5 9B Q8_0 | 9.1 to 9.2 s | 1.2 s | 650 MB |

Good to know:

- **Engine:** with an older build models load as before, and the settings say so. You can [update the engine from the app](LLM-Suite-Building-the-Engine#update-from-the-app-0660).
- **Deleting a chat or a Writing project** also deletes every saved file that may hold its text. Other chats that used the model in the same session can lose their files with it; those chats stay and are only processed again.
- **Chats that start the same:** when you switch to a chat that shares its beginning (for example a long system prompt) with the one now loaded, its file is read only if it saves more than 8,000 tokens. Otherwise that chat is processed once.
- **Space:** each loaded model can add at most 16 GB. A chat that you continue after a reload is saved as a new file next to its old one.
- **Closing takes a little longer:** the model shows **Saving long chats**, for at most about a minute.
- **Nothing is saved** at a Windows logoff, after a crash of the app, or when a model has to be ended by force.
- **LoRA adapters:** a chat is saved only when every adapter runs at strength 1.
- It is off for embedding and reranking models, benchmarks, rentals and OpenRouter models, and when your own extra arguments set a prompt cache.

</details>

## Load progress and errors

The top bar shows a progress bar based on llama-server's output. If a load fails, an error appears with the most relevant log lines; open the full log with the file icon on that model's chip. See [Troubleshooting](LLM-Suite-Troubleshooting) for common failures.
