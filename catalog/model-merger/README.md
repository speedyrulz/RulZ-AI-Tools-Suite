# RulZ Model Merger

A Windows app for merging image models with ComfyUI: checkpoint with checkpoint, LoRA with LoRA, and LoRA into a
checkpoint, with sample grids at different mixes so you can compare the results before you save one. Part of the
RulZ AI Tools family.

| Job | What the app does |
| --- | --- |
| [Merge](#merging) and [bake](#baking-loras) | Merges checkpoints and diffusion models, and bakes LoRAs into them. |
| [LoRAs](#merging-loras) | Merges LoRAs with LoRAs, shrinks one, or [extracts one](#extracting-a-lora) from the difference between two models. |
| [Compare](#comparing-two-models) and [combine](#combining-fine-tunes-ties-and-dare) | Shows block by block where two models differ, and combines several fine-tunes with TIES or DARE. |
| [Quantize](#quantizing) | Makes int8, w6a8, nvfp4 or measured mixes of them, measured on your own GPU, on the CPU or on a [GPU rented on vast.ai](#rented-gpus-vastai), and checks the result against the original. |
| [Sweep](#sweeps) | Renders a merge (or several model files) over one setting or two at once with your own ComfyUI workflow. |
| [Results](#results), [Queue](#queue), [History](#history) | Compares the images, runs jobs one after another, and keeps everything you merged, quantized, verified or rendered. |

**[Download](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases)** (or install it from the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite) launcher, under **ComfyUI**) · **[Wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Model-Merger)**

| Dark (default) | Light |
| --- | --- |
| ![The Server page in dark mode](docs/screenshots/01-server-dark.png) | ![The same in light mode](docs/screenshots/02-server-light.png) |

![The checks before starting the own server](docs/screenshots/03-checks.png)

## What it does

The app starts its own ComfyUI on a GPU you pick (or the CPU), or uses a server you already run. It checks memory, ports and
GPUs first and never touches the queues of your other servers.

<details><summary>Everything the server part does</summary>

- **Its own ComfyUI.** By default the app starts its own ComfyUI on Windows, from your Windows ComfyUI folder with its
  venv Python, on a GPU you pick or on the CPU. It uses your ComfyUI install and its models, but keeps its own output,
  input and user folders, so your other ComfyUI servers and their queues are not touched.

  Closing the app stops this server; if the app is killed (even from Task Manager), its ComfyUI and every script it
  started end with it. The port 8188 is never used, and after the start the app checks that the server reports the card
  you chose.
- **Or a server you already run.** Enter its address instead. Before the first job the app asks once whether it may
  put jobs into that server's queue. It never clears that queue, cancels other jobs or unloads its models.
- **Checks before starting:** free memory, a free port (from 8288 up), which GPUs your other ComfyUI servers
  use, and whether the ComfyUI folder and its Python exist. Anything that needs your OK (for example a GPU another
  server already uses) has to be ticked before **Start server** works.
- **GPU picker** with each card's name, memory and load, refreshed every few seconds.
- **Live log** of the own server, shown the way a terminal shows it.
- **What the server can do:** how many checkpoints, diffusion models, LoRAs, text encoders and VAEs it sees, and
  which merge and save nodes it has, including the per-model block merge nodes.
- **Dark and light theme.** Black and red by default. Switch with the button at the top right or Ctrl+Shift+L.

</details>

## Merging

The **Merge** page merges two diffusion models or full checkpoints: a weighted mix, an added difference, or a different share
per block. It checks the files first and never overwrites a model.

<details><summary>How merging works</summary>

The **Merge** page merges two models through the connected ComfyUI and saves the result. It works with diffusion-model
files (the `diffusion_models` folder, loaded with ComfyUI's UNETLoader) and full checkpoints (the `checkpoints`
folder, with text encoder and VAE).

| Mode | What it computes |
| --- | --- |
| Weighted | `A × r + B × (1 − r)`. The slider is the share of A. |
| Add difference | `A + (B − C) × m`: adds what C changed to make B (for example a fine-tune) onto A. |
| Per block | A different share of A per block, through ComfyUI's block merge node for that model type (for example `ModelMergeFlux1`). The app picks the node that fits model A and shows only the blocks the model has. |

- **Checks before merging.** On the own server the app reads the headers of the files (a few milliseconds, the weights
  are not loaded) and blocks the merge when A and B are different model types or have layers of different shapes. It
  also says when the files are quantized and how much memory the merge needs against what is free.
- **Quantized files** (int8, fp8, w6a8, nvfp4) can be merged: ComfyUI unpacks the weights, merges them and saves the result
  in A's format again. That adds a little loss; merging the bf16 originals is best when you have them.
- **Full checkpoints:** the text encoder can be merged with the same share or taken from A or B. The VAE is taken
  from A or B, never merged.
- **Saving.** The result goes to the server's output folder as `<name>_00001_.safetensors` (`diffusion_models/` or
  `checkpoints/`). The recipe (sources, mode, numbers, app version) is stored in the file's header, and on the own
  server also in a `.recipe.json` file next to it. The app then checks the saved file: that it is this merge's file
  and has the same layers as A.
- **Move into models** (own server) moves the file and its recipe into `models/diffusion_models/merged/` or
  `models/checkpoints/merged/`, so ComfyUI lists it. An existing file is never overwritten; the new one gets `-2`,
  `-3`... instead.
  - When the models folder is on another drive (for example `D:`), the file is first copied to a hidden
    `.<name>.rulz-part` file there, checked, and only then given its name, so a stopped move never leaves a half-written
    model that ComfyUI would list; the original is deleted only after that.
  - A move may take up to an hour.
- **Refresh models** on the Merge page reloads the server's model lists. They also reload by themselves after a merge,
  LoRA merge or quantize run puts a file into the models folder, and are retried a few times when loading fails.
- **Cancel** removes only this merge from the queue or stops it while it runs, also on a server you share.
- **When the server goes away:** the merge ends as failed when the app's own server stops. On a server by URL it ends after
  about five minutes of refused connections, and **Cancel** works before that; the merge may still finish on that server.

![The Merge page with a weighted merge and its checks (made-up files)](docs/screenshots/04-merge-dark.png)
- One merge runs at a time. On the CPU a merge of two 5 GB models takes about three minutes.

</details>

## Baking LoRAs

**Bake LoRAs** applies up to 10 LoRAs to a model, each at its own strength, and saves the result as a new model.

<details><summary>How baking works, and which LoRA files fit</summary>

**Bake LoRAs** applies one or more LoRAs to model A and saves the result as a new model. LoRAs can also be added in the
other modes; they are then applied to the merge result. Up to 10 LoRAs, applied in the order of the list, each with its
own strength (the slider covers −2 to 2, the number box takes −10 to 10). For a full checkpoint each LoRA also has a
text-encoder strength.

- **Fit check before baking.** The app reads each LoRA's header: its format (LoRA, LoKr, LoHa, DoRA, OFT, BOFT), rank
  (an OFT or BOFT file shows its block size instead), and how many of its layers are in model A, also when A stores q, k
  and v as one fused layer.

  A LoRA none of whose layers are in A (made for another model type) blocks the bake; one that fits only partly gives a
  warning. LoRAs with diffusers layer names (`transformer.…`) are mapped by ComfyUI itself, so the app cannot check them
  beforehand and says so.
- **OFT and BOFT files** (ComfyUI loads both) are checked like LoRAs and can be baked.
- **Combined files** from the RulZ AI Trainer (several adapters in one file, layers named `rz_…` or `rz2_…`, shown as
  "Combined (OFT + LoRA + LoKr)") block the bake: ComfyUI's own LoRA loader cannot read them. Load them with the
  RulZ OFT + LoRA + LoKr Loader node from ComfyUI-RulZnodes instead. The app decides by the layer names, not by the
  file's metadata.
- **Check after baking** (own server). ComfyUI logs every LoRA weight it could not place (`lora key not loaded`). The
  app counts these lines for the job and marks the result as failed if any were skipped, with a few of the key names.
  Text-encoder weights in a diffusion-model bake are counted apart, because a diffusion-model file has no text encoder.
  On a server reached by URL this check is not possible, and the app says so.
- The LoRA files and their header hashes are stored in the recipe with the saved file.

![Bake LoRAs with two LoRAs and the fit check (made-up files)](docs/screenshots/05-bake-dark.png)

</details>

## Merging LoRAs

The **LoRA merge** page combines two to ten LoRAs into one, or shrinks a single LoRA to a smaller rank. It runs on the CPU;
ComfyUI does not need to run.

<details><summary>How LoRA merging works</summary>

The **LoRA merge** page combines two to ten LoRAs into one new LoRA, or shrinks a single LoRA to a smaller rank. The app
computes it itself, on the CPU in the background (**Shrink** and the rank table use up to half of the processor's threads, at most 8); ComfyUI does not need to run. It reads the LoRAs from the own server's models folder
(`models/loras`) and saves the result to `models/loras/merged/`, where ComfyUI lists it.

Each LoRA gets a weight (the slider covers −2 to 2, the number box takes −10 to 10; negative weights subtract a LoRA).

| Result | What it computes |
| --- | --- |
| Keep every rank (exact) | Stacks the LoRAs along the rank. The result equals the weighted sum of their changes exactly (up to the saved precision); its rank is the sum of the inputs' ranks, so the file is as large as the inputs together. |
| Shrink to a smaller rank | Reduces each layer of that exact result to the chosen rank (8 to 512) with an SVD of the small factors, never the full weight matrix. The app reports how much of each layer it kept (mean and lowest). One LoRA is enough in this mode. |

- **Shrinking one LoRA.** In **Shrink to a smaller rank** a single LoRA is enough: the result is that LoRA at the chosen
  rank (times its weight; default 1), saved with a name like `<name>_r32`. In **Keep every rank (exact)** one LoRA is
  refused, because the result would be the same file.

  A target rank that is not below the LoRA's rank gets a warning: the file would only change precision. The recipe and
  the History entry ("Shrink <name> to rank 32") show it was a one-LoRA shrink, and Reopen and Re-run work for it.
- **Rank table.** In the shrink mode a **Compute** button fills a table before anything is saved: for the target ranks
  8, 16, 32, 64 and 128 (cut to the LoRA's own rank) and the rank you chose, the share of each layer's change that
  stays, as a mean and as the lowest layer.

  It is the same measure the app reports after a shrink, and one calculation per layer gives all ranks. It runs in the
  background thread with progress and Cancel, works for two or more LoRAs too (the table is for their weighted sum), and
  starting a merge stops it.
- **Check before merging.** The app reads each LoRA's header and blocks the merge when a file cannot be merged (LoKr,
  LoHa, DoRA, LoCon mid weights, full diffs, OFT, BOFT, and the Trainer's combined files: OFT and BOFT are rotations,
  not low-rank changes, and cannot be merged with LoRAs here), when the LoRAs use different layer names (different
  trainers or model types; also two SDXL LoRAs that name the U-Net's layers differently), when they share no layer, or
  when a shared layer has different shapes.

  It warns when they share less than half their layers, name different base models, or add up to more than 8 GiB (the
  app holds them in memory). In the shrink mode (and for the rank table) it also blocks LoRAs whose ranks add up to more
  than 4096 in one layer, and a LoRA that holds a value that is not a finite number stops with the name of the file and
  the layer.
- **Strength per block (0.36.0).** **Block strengths** under each LoRA sets a factor from -10 to 10 for every block that
  LoRA changes, on top of its weight; 0 leaves the block out and 1 changes nothing. It counts in the merge, the shrink
  and the rank table, and the check after saving looks at a layer of every changed block.

  With **Keep every rank** one LoRA is enough when a block strength is set. Choosing another file sets the strengths
  back to 1. An app older than 0.36.0 ignores block strengths without a warning, also in jobs that wait in the queue.
- **Block table (0.36.0).** **Compute** shows how large each LoRA's weight change is in every block, with the weights and block
  strengths above, and how much two LoRAs overlap: 1 is the same direction, 0 unrelated, below 0 against each other. It
  is about the weights, not about how strong the effect looks in an image.
- **Check after saving.** The app reads the saved file back and compares 16 of its layers with the weighted sum of the
  inputs. For an exact merge they must agree within the rounding of the saved precision.
- **Saving.** The result and its `.recipe.json` (inputs, weights, mode, rank, app version, the inputs' header hashes)
  are written in a staging folder under the own server's base folder, then moved into `models/loras/merged/`. An
  existing file is never overwritten; the new one gets `-2`, `-3`... instead.

  **Cancel** stops the merge and removes only its own partial file. If the move into `loras/merged/` fails, the merged
  LoRA stays in the staging folder and the error says where. Quitting the app during a LoRA merge stops it and removes
  its partial file.

  If the app or the PC stops without warning, the next start removes the unfinished files of that job; a finished model
  that was not moved yet is kept, and the job names it.
- **Speed** (CPU, two MOSS LoRAs of rank 32 with 252 layers, measured with 0.4.0): exact merge 11 s, shrink to rank 32
  about 25 s.

  Since 0.18.0 a shrink works from a QR of each layer's factors, which is more exact for badly balanced factors and
  somewhat slower: one SDXL LoRA of rank 64 with 788 layers (394 MB) took 44 s for the rank table and 74 s to shrink to
  rank 32 (197 MB, mean 98.0% kept, lowest layer 81.5%). These times are from before 0.32.1, which cut the shrink and
  the rank table by about 60% in tests.
- **Moving files.** Finished files are moved into models without ever overwriting a file. Moving needs a drive that
  supports hard links (NTFS). If a file or folder cannot be cleaned up, the job message names it.
- **Memory.** The app's CPU scripts (LoRA tools, extract, compare, scores) run with a memory cap, so they fail cleanly
  instead of freezing Windows.

![The LoRA merge page shrinking three LoRAs to rank 32 (made-up files)](docs/screenshots/06-lora-merge-dark.png)

**Try this LoRA (0.35.0):** a finished LoRA merge or extract has this button, also in History. It asks for the base model and
sets up a sweep of the LoRA at strength 0, 0.25, 0.5, 0.75 and 1. This replaces the merge on the Merge page, so the
message afterwards offers **Undo**. Nothing is rendered until you press **Start sweep**. For a full checkpoint, the
text-encoder part of a merged LoRA stays on in every column, also at 0.

</details>

## Extracting a LoRA

**Extract a LoRA** on the **Merge** page saves what model B changed from model A as a LoRA, a much smaller file. It runs on the
CPU and needs no server.

<details><summary>How extracting works</summary>

**Extract a LoRA** (the second mode of the **Merge** page) saves what model B changed from model A as a LoRA. A is the
base, B a fine-tune or a saved merge of it; A plus the LoRA then comes close to B, in a much smaller file.

- **What you choose:** two diffusion models or two full checkpoints, a rank (1 to 512, 32 to start with) and a name. A
  higher rank keeps more of the change and makes a bigger file. The button **Extract a LoRA from this merge** on a
  finished merge or bake fills in A and B, once the file is in the models folder.
- **How it runs:** on the CPU, in the ComfyUI install of the own-server settings. No server has to run and no GPU is
  used. It opens both files with ComfyUI's own loader, also int8, fp8, w6a8 and nvfp4 ones, and works on one layer at a time.
- **What it reports:** how much of the change the LoRA kept, overall and in the lowest layer, and which weights only one
  of the models has. Rounding in quantized files counts as change too, and it does not fit into a LoRA. A low share
  from quantized files can therefore still be a good LoRA; use the bf16 originals when you have them.
- **What is saved:** `models/loras/extracted/<name>.safetensors` with a `.recipe.json` next to it. The file is read back
  and compared before it goes there, and an existing file is never overwritten (the new one gets `-2`, `-3`...).
- **Not included:** a checkpoint's text encoder and VAE. Weights that only one of the models has are left out and named.
- **Bake LoRAs** and ComfyUI read the result. The **LoRA merge** page cannot merge or shrink it when biases or 1-D
  weights changed too, because those are saved as direct differences; extract again at the rank you want instead.
- **Speed** (CPU, rank 32, measured with 0.21.0): two FLUX.3 Klein int8 models of 5.4 GiB took 4 min 47 s and gave a
  145 MiB LoRA that kept 64.8% of the change.
- **From an OFT:** bake it into a model, then extract. This works, but a rotation does not fit well into a LoRA: an OFT
  baked into Krea 2 (int8, 12.6 GiB) gave a rank 32 LoRA with 14.1% of the change, in about 6 minutes. Part of what is
  missing is int8 rounding.
- **Baking it into an int8 model** rounds the weights again. In that same test the baked int8 file held 44.9% of the
  change instead of 64.8%. Load the LoRA in ComfyUI, or bake it into the bf16 original, to keep all of it.

</details>

## Comparing two models

**Compare models** on the **Merge** page shows how much model B differs from model A, block by block. It only reads the files.

<details><summary>How comparing works</summary>

**Compare models** (the third mode of the **Merge** page) shows how much model B differs from model A, block by block. It
only reads the files, runs on the CPU with the ComfyUI install of the own-server settings, and needs no server and no GPU.

- **What it shows:** per block the change (the size of the difference as a share of A) and the cosine similarity, in the
  model's order or most changed first. A row opens to show its layers. Of a full checkpoint only the diffusion model is
  compared.
- **Rounding:** saving a model as int8 or bf16 changes every weight a little. Two separate int8 roundings alone look like a
  change of about 1.25%. Where the rounding can be worked out it is taken off, and a block that holds nothing more reads
  **Within rounding**. **Practically identical** means a change below 0.01%. Between two int8 models on the same scales
  the rounding cannot be told apart from a change, so small changes look larger than they are.
- **Use as per-block ratios** fills in a **Per block** merge of A and B: the most changed block gets the share of B you set
  with the slider, the others in proportion, and blocks that do not differ stay A. It is a starting point, not a measure of
  what looks best.
- **Sweep these blocks** sets up the Sweep page with **Block ratio** on the ticked blocks. By default the most changed blocks
  that together hold half of the change are ticked. Nothing renders until you start it.
- Both buttons need a connected server, because the block names come from its merge node.
- **Kept results:** the newest 20 results are kept in the app's data folder. One is shown again only while both files are
  unchanged and the app has the same version.
- **Speed** (CPU, measured with 0.24.0): two Qwen-Image 2.1 int8 models of 6.8 GiB took 3 min 47 s and 4 min 25 s in two
  runs, two FLUX.2 Klein 9B bf16 models of 16.9 GiB 3 min 6 s.

</details>

## Combining fine-tunes (TIES and DARE)

**Combine fine-tunes** on the **Merge** page merges two to five fine-tunes of the same base model into one full model. It needs
the base model and unquantized files (bf16, fp16 or fp32).

<details><summary>How combining works</summary>

**Combine fine-tunes** (the fourth mode of the **Merge** page) merges two to five fine-tunes of the same base model into one
full model. A normal weighted merge averages everything, so changes that pull in different directions weaken each other.
TIES and DARE look only at what each fine-tune changed from the base model and combine those changes.

- **TIES** keeps the strongest part of each fine-tune's changes in every layer (**Keep**, 20% to start with), finds the
  direction they add up to at every value, and averages the changes that point that way. The others are left out there.
- **DARE** drops a random share of each fine-tune's changes (**Drop**, 50% to start with), scales up the rest to make up for it,
  and adds them all together. The same **Seed** gives the same file. Because it adds, weights that total more than 1 can be
  too strong; the page warns about that.
- **Weight** (up to 2) sets how strong each fine-tune's changes are.
- **What you need:** the base model the fine-tunes were made from, and unquantized files (bf16, fp16 or fp32). Quantized and
  fp8 files are refused. All files must have the same layers; the check says what does not fit before anything runs.
- **Layers that only one fine-tune changed** are taken over whole, at its weight: nothing can disturb them there. Layers nobody
  changed stay the base model's.
- **Checkpoints:** choose whether the text encoder is combined too or kept from the base model. If a fine-tune's text encoder
  lacks a layer, has another shape or stores a layer differently (not bf16, fp16 or fp32), the base model's whole text encoder
  is kept, and the check says why. The VAE is always the base model's.
- **Layers with no numbers:** if every value of a fine-tune's layer is NaN or infinity, that layer counts as no change for
  that fine-tune, so the result has the base model's values there for its share. The job and the `.recipe.json` say which
  file and layers. A layer that is only partly broken in any file, or a broken layer of the base model, stops the run.
- **How it runs:** on the CPU, in its own process (not in ComfyUI), with the ComfyUI Python of the own-server settings. No
  server and no GPU are needed. It works in small pieces, so the memory it needs does not grow with the size of the model;
  the check shows how much memory is needed and how much is free.
- **What is saved:** `models/diffusion_models/merged/<name>.safetensors` or `models/checkpoints/merged/<name>.safetensors`,
  with a `.recipe.json` next to it, in the base model's precision. An existing file is never overwritten: a name that is
  taken gets `-2`, `-3` and so on. After saving, the app reads the result back from the saved file (through Windows' file
  cache) and computes up to 16 layers again with its own code (up to 4 more when a fine-tune had layers with no numbers); every value must match bit for bit, or the file is not kept.
- **No sweep before saving.** ComfyUI has no node for these methods. Save two or three versions and compare them on the Sweep
  page with **Model file**.
- **Why not for LoRAs:** the result of TIES or DARE does not fit into a LoRA of a normal size. We tried it on 16 layers
  each of two real LoRA pairs (Krea 2 and Qwen-Image 2.1). Cut back to a LoRA, TIES pointed 93 to 97% the same way as
  the **Shrink** that the LoRA merge page already has, and was 21 to 35% weaker.

  DARE at 20 to 50% drop was 95 to 99% the same as Shrink, and at 90% mostly noise. This compared the numbers, not
  images.

</details>

## Quantizing

The **Quantize** page makes a smaller copy of a diffusion model that ComfyUI opens as it is. Your original file is never
changed. The page has three sections: **Quick** (this one), **Measure** and **Mixes**.

<details><summary>How quantizing works</summary>

Quantize works on Windows without WSL (0.29.0). The speeds and examples below were measured before 0.27.0, when the
engine still ran in WSL; they have not been measured again on Windows.

The **Quantize** page makes a smaller copy of a diffusion model that ComfyUI's own **Load Diffusion Model** node
(UNETLoader) opens as it is. It uses the Model Quantization Optimizer ("mqo") engine, which comes with the app, and runs
it on this PC with your ComfyUI's Python, in its own process.

A quick quantize and a mix build use the CPU; measuring and verifying use the CPU or a GPU you pick. ComfyUI does not
need to be running, and your original file is never changed. Measuring on a GPU rented on vast.ai works again since
0.30.0 (see "Rented GPUs (vast.ai)" below).

| Format | What you get |
| --- | --- |
| int8 (`int8_convrot`) | Close to the original, about half the size of bf16. Runs on any recent NVIDIA card. |
| w6a8 | Between the two: about 39% of bf16, close to int8 in quality and a little slower (about 9% on an RTX PRO 6000). RTX 20-series and newer. |
| nvfp4 | The smallest, about a quarter of bf16. Runs fast only on RTX 50-series (Blackwell) cards, with more quality loss. |

- **Quick quantize** puts every layer that can be quantized into the chosen format. Layers that ComfyUI's own
  quantizer leaves alone (embeddings, the final layer, very narrow layers) stay as stored; the page lists them with
  the reason.
- **Layers ComfyUI recognises a model by** never go to nvfp4 or w6a8, in a quick quantize and in a mix: nvfp4 stores a
  layer at half its width and w6a8 at three quarters, and ComfyUI reads the width of two SDXL layers (`label_emb.0.0` and the first `attn2.to_k`) to tell
  what the model is, so the file could not be loaded. They go to int8 or stay as stored. MOSS-Image, Krea2 and
  Kandinsky ImageSR models have no such layer.
- **Engine check.** The page checks the Python, torch, safetensors and comfy_kitchen of your ComfyUI environment.
  The app runs its engine from its own folder and checks every file against its checksum first. The engine is the
  Model Quantization Optimizer 0.8.0 (since 0.2.0 it works with ComfyUI's December 2026 workflow runner; the older copy could
  not measure or verify there).
- **Source check before building.** The app reads only the file header and shows the model type, stored precision, size,
  the number of layers that can be quantized and the estimated size after int8, w6a8 and nvfp4, and how many layers do
  not fit a format.

  A file that is already quantized (int8, w6a8, nvfp4, mqo mixes) is blocked: quantize its bf16 or fp16 original
  instead. A file with diffusers layer names that ComfyUI renames while loading (Flux, SD3, AuraFlow, PixArt, Z-Image,
  SD and SDXL UNets) is blocked too: ComfyUI would lose the scales of the quantized layers.

  Use the ComfyUI version of the model. When the free space in the models folder is below the estimate, the page warns.
- **A run** hashes the source, builds the file in its own folder (`quant\<run>\` in the app's base folder), then moves
  it into `models/diffusion_models/quantized/`, where ComfyUI lists it. An existing file is never overwritten; the new
  one gets `-2`, `-3`... instead. Next to it goes a `.recipe.json` with the source, its SHA-256, the format, the app
  and engine versions and the engine's own recipe. **Cancel** stops the run and removes only its own unfinished file.
- **Quantize this** on a finished merge opens this page with the merged file, once it has been moved into the models
  folder. Merges save in model A's format, so only a merge of unquantized models can be quantized afterwards.
- Quantize runs are listed on the **History** page, with **Reopen** and **Re-run**.
- **Speed** (CPU, Qwen-Image 2.1 Turbo bf16, 14.2 GB, 192 layers): int8 in about 2 minutes (7.26 GB), nvfp4
  in about 4 minutes (4.20 GB). The int8 file was byte for byte the same in its tensors as the one mqo's own command
  line builds, and ComfyUI loaded both files; neither has been rendered with yet.

![The Quantize page during an int8 run (made-up files)](docs/screenshots/07-quantize-dark.png)

</details>

### Measuring

**Measure** runs your own ComfyUI workflow and finds out, layer by layer, what int8, w6a8 and nvfp4 cost in quality and gain in
speed. The report is what **Mixes** works with.

**Watch the memory:** the engine stops a run before this PC runs out of memory, but it checks four times a second, so it is a
safety net, not a hard limit.

<details><summary>How measuring works</summary>

**Measure** finds out, layer by layer, what each format costs. It runs your own ComfyUI workflow (saved in API format)
with your prompts and seeds on this PC, records what goes into every layer while the image is made (calibration), then
measures each layer's error in int8, w6a8 and nvfp4 and, with **Measure speed too** on, its speed in each format.

The result is a report the **Mixes** section uses. **Where** sets whether it runs on **This PC** or on a **Rented GPU
(vast.ai)** ([below](#rented-gpus-vastai)); the rest of this section is about This PC.

- **What it runs:** your workflow, reduced to what its image output needs (other outputs, previews and LLM or vision
  prompt nodes are left out, as on the Sweep page). It needs a **Load Diffusion Model** node and a text prompt: a model
  without a text prompt cannot be measured.

  The model files the workflow loads (text encoder, VAE, LoRAs) must be in your models folder; the check lists them with
  found or missing. Images, videos and audio loaded by the workflow are found in ComfyUI's input folder and sent with
  the job (or its output or temp folder when specified). A video workflow works too: its decoded frames are used instead
  of the video.
- **Custom nodes:** a workflow that uses nodes from a node pack needs **Load my custom nodes** on the Server page;
  without it the measure stops and names the missing node. The model-device nodes (Select Model, CLIP and VAE Device)
  are bypassed, because the measure runs on the device you pick here, and so is KJNodes' **Model Preview Override**,
  because it only changes the live preview.

  A node the app does not know that names a model file is listed in the check: that file is neither checked nor sent to
  a rented machine.
- **Device:** pick a GPU or the CPU; no device is chosen for you. GPU numbers are the ones `nvidia-smi` shows. nvfp4
  speed can only be timed on an RTX 50-series card; on other cards its error is still measured. The CPU works but
  takes hours and gives no speed numbers.
- **Which card:** before a GPU run the app asks the ComfyUI server on port 8188 which card it uses and refuses that
  card. It also refuses when that server is there but does not answer in time; then choose another card or the CPU, or
  try again. The engine then checks that it really got the chosen card, by its name and by the card's UUID, before any
  model is loaded.
- **Checks before it starts:** the source and workflow checks, the files, and whether another run is going block the
  start. Some things need your tick first: measuring on the CPU, a GPU the app's own ComfyUI server runs on, or a GPU
  with less than about 4 GiB free.
- **Memory:** the engine stops a run before this PC runs out of memory. It checks four times a second, so it is a
  safety net, not a hard limit. A run without this guard is refused. **Max RAM used** and **Keep this much RAM free**
  are optional fields for its limits. The **Memory cap** only lowers the guard's limit: without Max RAM it counts only
  when it is below 70% of this PC's memory.
- **Its own ComfyUI makes room:** right before a build, measurement or verification on this PC, the app asks its own ComfyUI
  server to unload its models, when nothing runs on it (the log says so). The server loads them again for its next job. A
  server the app did not start is never asked.
- **While it runs:** stage, calibration run and measured layer counts, the log, **Cancel**. The recorded layer inputs
  (the captures) can take several GB; **Delete captures** removes them and keeps the report.
- **Import report** takes a `report.json` from the Model Quantization Optimizer itself, for example from a run on
  another PC.
- **Speed** (RTX 5060 Ti, Qwen-Image 2.1 Turbo bf16, one prompt, 8 steps, 2 recorded timesteps, speed measured):
  about 6 minutes, of which calibration 1.5 minutes and measuring 192 layers 3.7 minutes; the captures took 1.1 GB.
  A mix from that report for a 5.5 GB target (55 nvfp4 and 137 int8 layers) built in 2.5 minutes on the CPU, within
  0.01% of its estimated size, and ComfyUI loaded it.

</details>

### Mixes

**Mixes** picks a format for every layer from a report, to stay under an error budget or reach a file size, and builds the
result.

<details><summary>How mixes work</summary>

**Mixes** picks a format for every layer from a report, to stay under an error budget or reach a file size, and
builds the result. It works like the Model Quantization Optimizer's own dashboard and gives the same results.
Layers the workflow never ran have made-up numbers in the report; they stay at int8 or bf16 unless you pin them, and the
page says how many there are.

A report made before 0.38.0 has no w6a8 numbers: measure again to use w6a8 in a mix. Until then its mixes stay exactly as
they were.

- **Error budget** moves the layers that save the most size for the least error to w6a8 or nvfp4 until the sum of their
  errors reaches the budget; the others stay int8, and layers whose int8 error is above the **int8 protection
  threshold** stay bf16.

  **VRAM target** moves layers to w6a8 or nvfp4 until the file reaches the size (in GB of 10⁹ bytes). **Speed weight**
  lets measured layer speed count too (only with a report that has speed numbers). It favours nvfp4, which is faster
  than w6a8 on the cards that support it: set it to 0 when quality matters most.
- **Estimate:** file size, step time against the original when the report has speed numbers, the sum of the layers'
  errors (a ranking aid; only rendering with the built file shows the real result), and how many layers get each
  format.
- **Layers by block:** one cell per layer, labelled 16, 8, 6 or 4 by its format (the colour is never the only cue).
  **Sensitivity** colours the cells by their nvfp4 error instead. Press a cell to pin that layer to a format; press
  again for the next format, then back to automatic. The **layer table** filters, sorts and pins too.
- **Saved mixes:** save the settings and pins under a name, load, rename, duplicate or delete them, and **Export
  recipe** as an mqo `recipe.json`. Mixes are saved with the report in the app's data folder.
- **Build** turns a mix into a model file the way a quick quantize does (CPU, `models/diffusion_models/quantized/`,
  never overwriting). The source file's SHA-256 must match the report's, so a report can only be built from the file
  it was measured on; for an imported report you pick that file once.
- **Keyboard:** the cell grid is one tab stop; arrow keys move between cells, Home and End go to a row's ends, Enter
  or Space changes the pin.

![The Mixes section with a FLUX.2 Klein 9B report (w6a8 numbers and step time made up): optimizer, estimate and layers by block](docs/screenshots/08-quantize-mixes-dark.png)

</details>

### Verifying

**Verify** renders your workflow with the original and with the quantized file, same prompts and seeds, and scores how close the
images are.

<details><summary>How verifying works</summary>

**Verify** checks a quantized file this app built (quick or mix) against the original it came from. It renders your
workflow with the same prompts and seeds three ways, the original, an optional all-int8 reference and the quantized
file, and compares each image with the original's.

- **SSIM** (1.0 = identical) is always measured. **LPIPS** (0 = identical, closer to how people see differences) needs
  the `lpips` package: **Install lpips** on the Engine card installs it into a folder of this app, never into
  ComfyUI's Python, and only when you click it. It needs the internet once.
- Also shown: file size, step time and the diffusion model's own VRAM while sampling, for every model. A model that
  did not fit on the GPU is marked, because its step time then includes streaming from RAM.
- **Also render an all-int8 reference** (on by default) builds an all-int8 copy in the run folder (about half the original's size)
  so a mix can be compared with plain int8. **Delete reference file** removes it afterwards; the results stay.
- The quantized file is not built again: the run folder links to it under the name in its recipe, with a hard link,
  and the engine sees it is up to date. The app's base folder must therefore be on the same drive as the models folder
  (NTFS, which supports hard links); otherwise the app says so. The quantized file and the original are never
  changed. The original's checksum must still match the one recorded when the file was built.
- Checks before it starts work as for measuring (workflow, files, GPU, memory). **Verify this** on a finished build
  opens this section with that file. Results open on the **Results** page.
- **Example** (RTX 5060 Ti, Qwen-Image 2.1 Turbo, 3 seeds, 8 steps, a 5.5 GB mix of 55 nvfp4 and 137 int8 layers):
  mean SSIM 0.990 for all-int8 and 0.962 for the mix; step time 1586 ms for the original, 700 ms for all-int8 and
  653 ms for the mix; the diffusion model's sampling VRAM 14.7 GB, 7.6 GB and 6.0 GB. The whole run, with the
  reference build, took about 10 minutes.

![Results: a verification with the original, the all-int8 reference and a mix for three seeds (made-up files, drawn sample images)](docs/screenshots/14-verify-results-dark.png)

</details>

### Rented GPUs (vast.ai)

**Where: Rented GPU (vast.ai)** in the Measure section runs the same measurement on a GPU rented on vast.ai, for a
model too large for your own cards. It works on Windows again since 0.30.0. The bundled engine rents the machine,
uploads what it needs, measures, brings the report back and destroys the machine. Workflow input images, videos and
audio are uploaded to the rented machine too.

**Read this first.** The app does everything it can to destroy the machine in every case (see "When the machine is
destroyed" below), but it cannot promise it. If vast.ai does not answer, or the PC is off or has no connection, and
the time limit on the machine fails as well, a machine can keep running and keep costing money. Look at the
[vast.ai console](https://cloud.vast.ai/instances/) after a run that ended badly.

**What you need**

- **The vast.ai API key,** under **Settings, Cloud keys** (see "Cloud keys" below for the other places it can come
  from).
- **The app's own SSH key,** made once with the **Create** button there, then **Add to my vast.ai account** (the app
  asks first; you can remove the key on vast.ai later). The price check and the start refuse until the key is on the
  account of the vast.ai key in use, because a rented machine could not be reached without it.
- **Windows' own OpenSSH Client** (Windows Settings, System, Optional features): `ssh`, `scp` and `ssh-keygen`. A Git
  `ssh` is not used. The check before a rental says what is missing. More under "Requirements".

<details><summary>Setting up a measurement</summary>

- **Example,** measured before 0.27.0 under WSL: Qwen-Image 2.1 Turbo (one
  prompt, 8 steps, speed timed, all three files from Hugging Face) on an RTX 5090 at $0.685 per hour took 10 minutes and
  cost $0.12, about 4 of them for setting up the machine and downloading.
- **Sources:** the model and the other files the workflow loads come either from this PC (uploaded, billed as
  traffic) or from a **remote source**: `hf:owner/repo/file.safetensors` (optionally `@revision`) or a Civitai
  version. The rented machine downloads remote sources itself. The app looks every Hugging Face and Civitai source up
  before renting, so a mistyped path stops the run before any money is spent.
- **What is uploaded:** the engine's own files, the workflow, the job file, the model and other files you chose to
  upload from this PC, the workflow's input images, videos and audio, and the custom node packs you ticked (below).
- **Custom nodes:** before renting, the app finds which custom node packs the workflow uses in your ComfyUI; the check
  lists them (including any files changed since their last commit), and you tick a box to send them. Only each pack's
  own files are sent (its git-tracked files or its registry file list), and any pack with a key, token or password in a
  config file is refused. The rented machine installs those packs and checks the workflow before downloading the model.
- **Rental options:** GPU names (RTX 5090 by default), max $ per hour, **Spend cap** (USD, $3 by default), **Time
  cap** (hours, 2 by default), minimum VRAM and RAM, disk, excluded countries (CN by default).
- **Check price** asks vast.ai for the cheapest matching offer without renting anything and shows the GPU, its hourly
  price and the estimated cost. A price is only shown for exactly the options and files on screen; any change asks for
  a new check. The real run searches again, so the machine it rents can differ from the checked one; the spend cap is
  what limits it.
- **Favorite and ignored machines** (0.16.0): the engine never rents a machine on your ignored list, and picks a
  favorite machine instead of the cheapest offer when the favorite costs at most 15% more per hour. Mark a machine with
  **Favorite** or **Ignore this machine** on the checked offer or on a vast.ai run's details; Settings, **vast.ai
  machines**, lists both with **Remove favorite** and **Un-ignore**.

  The lists mark the machine, not the offer, and are shared with every RulZ app that rents on vast.ai (`%APPDATA%\RulZ
  AI Tools Suite\vast-machines.json`). If the file is there but cannot be read, the price check and the start are
  refused, because an ignored machine could be picked. When every matching offer is on an ignored machine, nothing is
  rented.
- **The tick:** "Rent and spend up to $X, plus traffic." The rental starts only with this tick, given for exactly the
  request being started, and it is used up when the run starts: every rental needs a new tick. The spend cap is what
  stops the run (the spend is the time since the machine was created times its hourly price); traffic is billed on
  top of it. The tick comes with a note about what can still go wrong (see "When the machine is destroyed").
- **Tokens:** **Send Hugging Face and Civitai tokens** is off by default, and then the machine gets no token at all.
  Turn it on only for private or gated remote sources. The tokens that are set (the Hugging Face token, the Civitai
  token) go to the machine as part of its environment at the moment it is rented, and the tick then says so.

  The confirmation names where each token comes from. A build with an upload needs the Hugging Face token, so sending
  stays on while a build is set. The vast.ai key never goes to the machine.
- **Build on the rental** (optional) builds mixes there (all-format or size targets) and uploads them to a Hugging Face
  bucket. The bucket (`hf-bucket:owner/bucket`, optionally with `/prefix`) and the Hugging Face token are required,
  because the built files are not copied back to this PC.
- **While it runs:** the stage (rent, upload, calibrate, measure, build, fetch, destroy), the spend so far and the
  log. The run's details show its label and machine number.

</details>

<details><summary>When the machine is destroyed, and what covers a crash</summary>

The engine destroys the machine in every ordinary ending, then asks vast.ai whether it is gone:

- **The run ends,** with a report or with an error.
- **A cap is reached:** the spend cap, or the time cap. The run stops and the machine is destroyed.
- **The machine dies during the job** (0.33.1): when it stops answering, the engine asks vast.ai about it. If vast.ai says that
  it stopped or is gone, the run ends as failed within minutes and the machine is destroyed. If vast.ai says that it runs, or
  that its host is offline, that happens after about 30 minutes without an answer. A shorter drop, or this PC being
  offline, does not end the run.
- **Cancel** sends one interrupt and the engine destroys the machine. If the request to rent is still waiting for
  vast.ai's answer, Cancel waits for it (up to two minutes), so that a machine whose number nobody learned is not left
  behind. The app never kills the engine, because that would skip the destroy.
- **Closing the app** does the same as Cancel, and the app waits up to ten minutes for the machine to be destroyed. If it
  is not confirmed by then, the app closes anyway, the run says **Not confirmed destroyed**, and the rest goes on
  without the app (below). The app looks again when it starts.

**What covers a crash.** Three things, each independent of the others:

1. **The process that looks after the rental** starts with the run and outlives the app. When the app is closed or
   killed (even from Task Manager), it stops the run once itself, so the engine destroys the machine, and gives it
   up to 15 minutes to do so.
2. **A small hidden program on this PC** (the engine's backup) starts as soon as the machine exists. It watches the
   run's process and destroys the machine when that process is gone, or when the time limit passes. If Windows does not
   let it outlive the run, the engine destroys the machine and the run fails instead of going on without it. In the
   few seconds between the rent request and this program, a stop is handled by the engine, which looks for the
   machine by its label.
3. **A time limit on the machine itself:** it destroys itself after the time cap, or after the time in which the spend
   cap would be used up at its hourly price, whichever comes first.

</details>

**None of this can promise it in every case.** vast.ai may not answer when the machine is to be destroyed, the PC may
be off or without a connection, and the time limit on the machine may fail as well. Look at the vast.ai console after
a run that ended badly. The next section is the app's own help with that.

<details><summary>The Rented machines card</summary>

Before anything is rented, the app writes a record of the run (apart from the run's folder, in the app's data folder; it
holds no key), and it rents nothing when the record cannot be written. The record holds the run's own label (`mqo-rmm-`
and the run's number and random letters), the machine numbers as they become known, and which vast.ai account rented.

After a run, at every app start and when Windows wakes up, the app asks vast.ai about every record that is not closed.
If vast.ai does not answer fully, it looks again with growing pauses, for about eight minutes. When all records are
closed it looks once, in case a machine turned up late; who never rented is never asked about. While a record is open,
the Quantize page shows the card **Rented machines**, on every tab:

- **A machine counts as gone** only when every machine number the run is known to have had is gone (vast.ai says it does
  not exist or is being destroyed) **and** a complete list of the account, asked with a key of the account that rented,
  has no machine with the run's label.

  An error, an odd answer, a partial list, no key, or a key of another account is never "gone". A run that asked for a
  machine and never learned its number stays unknown while the list is empty.
- **Running:** the run is going now. **Still running after its run ended:** vast.ai still lists a machine of it; the card
  says so in red with its number and price. It keeps saying so when vast.ai does not answer a later check, until an
  answer shows that the machine is gone. **Not known if it is gone:** the app could not tell. **Not checked yet:**
  the record is open and no check was made in this session.
- **Check again** asks vast.ai now.
- **Destroy it now** (only for a machine vast.ai still lists, after a confirmation) destroys that machine. The app reads
  the machine first and destroys it only when it has exactly the run's label. It never destroys one by itself at app
  start.
- **I checked the vast.ai console** (only when the state is "not known", after a check, and after a confirmation)
  closes the record when you looked at the console and nothing of the run is there. It is not offered for a machine
  that vast.ai still listed when it last answered. The app looks again right away and after about 5 and 30 minutes, and
  opens the record again when the machine turns up after all.
- **Machines of another copy of the app?** Machines whose label starts with `mqo-rmm-` but that this copy has no record
  of are named, without a destroy button, because another copy of the app may own them.
- **The badge** on **Quantize** in the side bar is red with the number of rentals whose machine still runs after its run
  ended, and yellow for rentals that are not known to be gone or records that cannot be read.
- The run's own entry in History says **Not confirmed destroyed** with a link to the console and **Check again** until
  the machine is known to be gone.

**Windows is kept awake** while a rental runs, and for the checks right after it, so the PC does not sleep while a
machine costs money. It may still be put to sleep by hand or shut off; see above.

</details>

- **Not from the queue:** a queued job that asks for a rental fails with "Measurements on a rented machine are not run
  from the queue. Start them on the Quantize page."
- **Only Measure rents.** Quick quantize, Mixes and Verify run on this PC.
- **Rentals of earlier versions:** rentals started before 0.27.0 (under WSL) are not known to this version. Look at the
  vast.ai console once and destroy any you no longer need. The Quantize page shows a note about this until you dismiss it;
  a new install does not show it.
- **Keys** are stored encrypted with Windows' own data protection, reach the engine only as environment variables (never
  in a command line or a file), and are hidden in every log, error, report and History entry. The app never shows a
  stored key again.

## Sweeps

The **Sweep** page renders a merge at 2 to 8 values of one setting (or two settings at once) as a grid of sample images, with
your own ComfyUI workflow. No model file is saved.

**Older versions:** do not star cells of a two-setting sweep in an app older than 0.22.0, because stars can be lost. A version
before 0.32.0 would run a queued two-card sweep on one card.

<details><summary>How sweeps work</summary>

The **Sweep** page renders the merge set up on the Merge page at 2 to 8 values of one setting (the columns) as a grid
of sample images, so you can compare the values side by side. No model file is saved: each image builds the merge
inside its own ComfyUI job.

The rows are either **prompts** (1 to 4 prompts, the same seed in every image) or **seeds** (one prompt, 1 to 4 seeds,
to see whether a difference holds for other seeds). With a **second setting** they become pages instead (below).

| Setting to vary | Mode on the Merge page |
| --- | --- |
| Ratio (share of A) | Weighted, or Per block for the blocks that have no value of their own |
| Block ratio | Per block: the blocks you choose take the value, the others keep theirs |
| Multiplier | Add difference |
| Strength of one LoRA | Any mode with LoRAs, including Bake LoRAs |
| LoRA file (0.36.0) | Any mode: 2 to 8 LoRA files, one per column |
| Model file | None: 2 to 8 diffusion-model files, one per column, for example a model and its quantized copies |

- **Block ratio** shows what a group of blocks does. Choose the blocks one by one, as a range or a whole group; only the
  blocks your model has are listed. It needs a model that fits one of ComfyUI's block merge nodes, as Per block on the
  Merge page does. On a server whose files the app cannot read, the list holds every block the node knows, and the page
  says so.
- **Second setting (down)** varies two settings at once: the first goes across, the second goes down, and each prompt or
  seed is its own page. Both can be Block ratio, with different blocks. It is off until you choose one, and it does not
  work with Model file.
- **Big sweeps ask first.** Above 64 images the app shows the number of images, and a time estimate from your latest
  finished sweep, before it starts. The most is 8 x 8 values on 4 pages (256 images).
- **Use both cards (0.32.0)** renders a sweep on two graphics cards at the same time. It is off until you turn it on; the
  app remembers your choice.
  - **What it needs:** the own server running on one card, a second NVIDIA card in the PC, and at least 2 prompts or 2
    seeds. A sweep with only one prompt or seed cannot be split: **Start** and **Add to queue** stay off with the reason
    until you turn the option off, and then it runs on one card.
  - **How it is split:** by row, never by column. Each prompt or seed is made whole on one card, so the images of a row
    always come from the same card. Two different cards can give slightly different images for the same settings, and a
    split by column would mix that difference into the values you compare and into the SSIM and LPIPS scores.

    The page names both cards and says in plain words which prompts or seeds go to which. With an odd count, the extra
    one goes to the card with the newer GPU generation (higher compute capability), else to the first card.
  - **The second server:** the app starts a second server of its own on the other card when the sweep starts, with its own
    folder next to the base folder (`<base folder>-2`), and stops it when the sweep ends. While it is still stopping, a
    new sweep cannot start. **Cancel** works while the second server starts. Its log is on the Sweep page and can
    still be read after it stopped.
  - **Memory:** both servers load the models into the memory of the PC. The page shows how much the second server may need
    and how much is free; if it may not fit, you must tick **I understand** under that warning before **Start** or
    **Add to queue** works. Every warning needs its own tick, and a tick is dropped when the warning changes or goes
    away, or when you pick another card.
  - **Model A alone:** a tick, on by default, makes the extra "Model A alone" image for each prompt or seed on the card
    that makes that prompt or seed, so scores compare like with like. It is not offered for Model file sweeps, and it cannot
    be added later to a sweep made on two cards.
  - **Time:** both cards build every merge, so the time you save is less than half. The estimate before a big sweep counts
    the busiest card, not both cards one after the other.
  - **Results:** the Sweep page shows what each card is doing, with its own progress. The grid and the Results page say
    which card made each row, and History says that the sweep ran on two cards and names them. A sweep reopened or
    re-run from History keeps the option on and checks the cards again; the ticks are not carried over.
  - **Older versions:** versions before 0.32.0 do not list sweeps on two cards. A queue that holds a two-card sweep and
    is opened in an older version would run that sweep on one card.

- **Your own workflow renders the images.** Pick a ComfyUI workflow saved in API format (in ComfyUI: Workflow >
  Export (API)). The app replaces its model loader with the merge, writes your prompt into its positive prompt node
  and your seed into its seed inputs, and keeps the rest: sampler, steps, size, text encoder, VAE, model patches. A
  diffusion-model merge needs a workflow with a UNETLoader, a checkpoint merge one with a CheckpointLoaderSimple.
- **Video workflows work too.** When a workflow has no image output, its video output (SaveVideo with CreateVideo,
  SaveWEBM, SaveAnimatedWEBP, SaveAnimatedPNG or VHS_VideoCombine) is used: the app previews the decoded frames as
  images instead of making the video. A grid cell shows the first frame; a sweep can keep the video too, see **Video clips**. This is
  how a MiniMax H3 video model is measured for quantization.
- **Video clips (0.37.0):** with **Keep video clips** on, a sweep of a video workflow also keeps an mp4 (H.264) next to each image.
  It is on by default for video workflows. A cell with a clip has a film mark; the clip plays in the full-size view, and
  the compare view plays two clips in step. Clips start without sound; turn it on when the workflow makes sound.
  - The first frame is still the image of the cell, for the grid, scores, stars and saving.
  - Clips need the app's own server and a ComfyUI with CreateVideo and SaveVideo. A clip can have at most 100 MB, and the
    clips of one sweep 2 GB; what does not fit is left out with a note. A clip that fails never costs the image.
  - An mp4 holds ComfyUI's own metadata, including your prompt. Keep that in mind when you share one.
- **Only what the image needs runs.** The app picks one image output (a SaveImage first) and leaves out every node that
  output does not need: other outputs and previews, comparers, a second pass that only feeds a preview, and prompt
  generators such as LLM or vision-API nodes, because the grid's prompt replaces their text. A model loader on a side
  branch (for example a SAM 3 mask loader) stays as it is.
- **Warnings** say what the app found and changed: where the prompt came from, LoRA loaders of the workflow that are
  applied on top of the merge, a negative prompt that uses the same text field as the positive one, and the outputs
  left out.
- **LoRA file (0.36.0)** puts 2 to 8 LoRA files side by side, for example the epochs of one LoRA. The files go in an
  extra LoRA that exists only for the sweep, with its own strength, or take the place of a LoRA of the merge.

  The second setting can be their strength: 0 shows the image without them. Every file is checked first, and one that
  does not fit stops the start. **Use this value** puts the chosen file on the Merge page. Zoom in is not offered. An
  app older than 0.36.0 does not list these sweeps; they are still there when you update again.
- **Test sets (0.35.0):** the bar at the top of the page saves the workflow with its prompts or seeds under a name (up to 50
  sets). **Load** fills in only those; the setting, its values and the Merge page stay. The set points to the workflow file:
  if the file is gone you are asked to choose one, and if it changed the page says so. **Update** saves what is on the
  page over the chosen set.
- **Finish missing images (0.35.0):** a sweep that was cancelled, failed, or has failed images gets only the missing
  ones, in the same sweep, with the settings and workflow it was started with. Finished images and stars stay. A model,
  LoRA or input file that changed or is gone stops it.

  The app asks first when it cannot check a file, or when the ComfyUI version, the server or an old version of this app
  differs. It does not check the files your workflow loads by itself (such as the VAE), custom nodes, ComfyUI's start
  options or the graphics card. Sweeps made on two cards cannot be finished this way.
- **Input files (0.34.0):** the app's own ComfyUI server has its own input folder. When the workflow loads an image, video
  or audio file that is not there, a sweep takes it from your ComfyUI folder and puts a copy, named `rulz_…`, in the own
  server's input folder; it stays there for the next sweep. A file that is in neither folder stops the start, with its
  name. This knows ComfyUI's own loaders and those of VideoHelperSuite. On a server by URL nothing is copied.
- **The LoRAs are checked first (0.34.0),** with the rules of the Merge page. A LoRA that does not fit model A stops the
  start, because every column would look the same. One that fits partly, or that could not be checked, gives a warning
  on the sweep and on Results. The app also counts the LoRA weights ComfyUI's log says it did not load; no such warning
  does not prove that every weight was applied. This needs the own server; Model file sweeps skip the check.
- **Overnight (0.34.0):** Windows does not go to sleep by itself while a sweep, the queue or scoring runs (the screen may
  turn off). The launcher gets a note when a sweep is done or failed.
- The images run one at a time, column by column, so the models of one column are loaded once. **Cancel** removes only
  this grid's job from the queue or stops it while it runs (on a server you share, a job that is already running
  finishes and its image is dropped).
- Each sweep is kept in the app's data folder with its images, the workflow it used and a `grid.json` with the recipe,
  values and starred cells. **Use this value** sets the Merge page to that column's value, keeping your output name.
  With two settings it is **Use this mix**, under each image, and sets both.
- An app older than 0.22.0 cannot show a sweep of two settings correctly. Do not star cells of one there: stars can be
  lost.
- **Model file** sweeps point the workflow's own Load Diffusion Model node at each file and use no merge; the Merge
  page's settings are not used, and **Use this value** and **Save this mix** are not offered for them.
- A two-column Model file sweep (Qwen-Image 2.1 Turbo bf16 and a 5.5 GB mix, RTX 5060 Ti, own server) took 77 s for
  the first image with model loading and 16.5 s for the second.
- **Speed** (RTX 4060 Ti, Krea 2 int8 at 1 megapixel and 8 steps, three LoRA strengths): 60 s for the first image
  with model loading, about 40 s for each of the others. A per-block merge of two Qwen-Image 2.1 int8 models at
  768 x 768 and 12 steps: 104 s for the first image, 22 to 31 s for each of the others.

![The Sweep page with seed rows and a finished 3 × 2 grid (made-up files, drawn sample images)](docs/screenshots/09-sweep-seeds-dark.png)

</details>

## Queue

**Add to queue** sits next to the start button of most jobs; the **Queue** page runs them one after another. You start the queue
yourself, and by default a failed job stops it.

<details><summary>How the queue works</summary>

**Add to queue** sits next to the start button of a merge, a bake, an extract, a combine, a LoRA merge, a quantize run, a mix build and a
sweep. The **Queue** page runs the added jobs one after another.

- **You start it.** Adding a job does not start the queue, and neither does opening the app. Press **Start queue**; jobs added
  while it runs are taken in turn. **Pause after this job** lets the current job finish first.
- **Order:** move or remove waiting jobs, cancel the one that runs (the queue goes on with the next), and run an ended one
  again. The list holds up to 100 jobs and is kept when the app closes.
- **Checks right before each job:** the same ones as on its page, plus free disk space where it can be read. When the workflow
  file of a sweep or a saved mix changed since you added the job, that job fails and you add it again. Model files are used as
  they are when the job starts.
- **A failed job stops the queue,** with the reason. Turn off **Stop the queue when a job fails** to go on with the next one.
- **The server has to be the same one.** If ComfyUI cannot be reached, or you chose another server or other folders since
  you added the job, the queue pauses and the job keeps waiting. Only when the answer to sending a merge got lost does the
  job end as failed, because the server may have accepted it: check its queue before you run it again.
- **Jobs you start by hand go first:** the queue waits until they are done.
- **Memory:** before each job the app asks its own ComfyUI server to unload its models, when nothing runs on it. It never does
  that on a server it did not start.
- **After closing the app** the job that was running is marked **Interrupted**, and the queue waits for you to start it.
- **Not in the queue:** measuring, verifying and vast.ai rentals, because they can need your OK for that run; scores and
  comparing two models.

</details>

## Results

The **Results** page shows a finished sweep or verification for a close look: full size, two cells side by side, stars, and
SSIM and LPIPS scores against a reference.

<details><summary>How the Results page works</summary>

The **Results** page shows any finished sweep or verification for a close look. A verification shows one row per seed
with the original, the all-int8 reference and the quantized file side by side, SSIM and LPIPS under each, and the size,
speed and VRAM table above.

- **Full size:** click a cell (or press Enter on it). Arrow keys move along the row and the column, Esc closes.
- **Compare two cells:** pick them with their **A/B** button (or Ctrl+click). **Flip** shows one at a time and swaps on
  Space or a click; **Side by side** shows both: Ctrl and the mouse wheel zoom, dragging pans, and both pictures move together.
- **Stars** mark the cells you like; they are saved with the sweep. **Starred only** shows just those.
- **Pages:** a sweep of two settings shows one prompt or seed at a time; switch pages above the grid. Arrow keys in the
  full-size view stay on the page.
- **Compare with** scores every image of a sweep against one reference, so you can see where a change starts. The
  reference is one of the columns, or **Model A alone**. Two numbers appear under each image: **SSIM** (1.0 means
  identical, lower means more different) and **LPIPS** (0 means identical, higher means more different). **Score by
  value** below the grid draws one small chart per row, all on the same scale.
  - Scoring runs on the CPU on Windows, with the own server's Python. It took 45 to 60 s for 9 images of 768 x 768. The scores are
    saved in a `scores.json` beside the sweep, one set per reference.
  - **Model A alone** is model A without the merge and its LoRAs (LoRAs inside your workflow stay on, as in the sweep).
    It is rendered on the connected ComfyUI server, one image per prompt or seed, only when you click, and kept with the
    sweep. Model file sweeps do not have it. With int8 files even a mix of 100% model A scores a little under 1.0
    (SSIM 0.983 in our test), because ComfyUI rounds the weights of a merged model again.
  - LPIPS needs the `lpips` package and its weights. The **Install lpips** button installs the package into the app's own
    folder (never into your ComfyUI venv); it needs internet once. The weights (about 233 MB) download the first time
    LPIPS is used. Without them you get SSIM, and the page says what is missing.
- **Zoom in (0.35.0):** pick one cell and start a new sweep with up to five values between its neighbours, in both settings
  of a two-setting sweep. It uses the workflow, prompts and seeds saved with the old sweep, makes all images anew on one
  card, and leaves the old sweep, the Merge page and the Sweep page's form alone. Model file sweeps do not have it.
- **Likeness (0.37.0):** scores how much each image looks like a person, from 0 to 100, against reference photos you choose.
  8 to 20 clear photos of one person work best, and a body score needs photos from the head to at least mid-thigh. The
  table shows the overall, face and body score per setting, and names a best one only when it leads clearly on the same
  prompts or seeds. A LoRA at 0 in the sweep becomes the zero point and is not ranked.
  - It needs RulZ AI Trainer 4.117.0 or newer, installed by the launcher, and its scoring models; the card has a button to
    download them. It runs on the processor, while no sweep runs, for up to 400 images at a time.
  - The photos stay where they are. The app remembers their paths, and saves their file names with the scores in a
    `likeness.json` beside the sweep.
  - An overcooked LoRA can score high too, so look at the images yourself.
- **Add to this sweep (0.36.0):** add or remove values, LoRA or model files, prompts or seeds of a finished or stopped
  sweep. You get a new sweep: images whose merge, prompt and seed are the same are copied, with their stars, and only
  the rest are made.

  The old sweep does not change. It uses the workflow saved with the old sweep and has the same checks as Finish missing
  images. Scores and votes are not copied. Sweeps made on two cards do not have it, and it cannot be added to the queue.
- **Blind pick (0.35.0)** shows two images of the same prompt or seed without saying which setting made them. Press Left
  or Right for the better one, Down for can't tell, S to skip, Backspace to undo. **Show ranking** then lists 2 to 8
  settings by their share of wins (a tie counts as half), with the number of comparisons; few comparisons say little.

  Votes are saved with the sweep, so you can stop and go on later. A vote no longer counts when one of its images is
  made again.
- **Save this mix** sends the picked cell's value (or both values) to the Merge page. **Save grid image** saves one
  labelled PNG of the whole grid, or of the page shown (scaled down to at most 4096 pixels wide and 24 million pixels); **Save image** in the full-size view saves one cell.

| Dark | Light |
| --- | --- |
| ![Results: a 4 × 2 ratio grid with two cells side by side (made-up files, drawn sample images)](docs/screenshots/10-results-dark.png) | ![The same in light mode](docs/screenshots/13-results-light.png) |

</details>

## History

The **History** page lists everything you merged, quantized, verified or rendered, newest first. **Reopen** or **Re-run** any
of it.

<details><summary>How History works</summary>

The **History** page lists every merge, bake, combine, LoRA merge, extract, quantize run, measurement, verification and
sweep, newest first, and keeps them after the app closes. Sweeps are kept in their own folders, the rest in `history.json`
in the app's data folder (the newest 500). Filter by kind or search by name.

- **Reopen** fills the entry's page with its recipe. For a sweep this also sets the Merge page to the sweep's merge and
  loads its workflow again.
- **Re-run** reopens the entry and starts it, with the same checks as that page's start button; if a check fails it
  stops and says why. A re-run of a merge or sweep queues work on your ComfyUI server.
- **Remove from history** forgets an entry that is not a sweep (the saved file stays). **Delete grid** moves a sweep's folder to the
  Recycle Bin.

When a merge, combine, LoRA merge, extract, quantize, measuring or verify run that took at least a minute ends (done or failed, not
cancelled), the RulZ AI Tools Suite launcher shows a notification.

![The History page (made-up files)](docs/screenshots/12-history-dark.png)

</details>

## Requirements

- Windows 10 or 11 with a Windows ComfyUI install that has its venv. No WSL is needed. The defaults are
  `C:\ai\ComfyUI` with its Python in `venv\Scripts\python.exe`; change them on the Server page.
- An NVIDIA driver on Windows (for `nvidia-smi`) if you want to run the server on a GPU.
- Internet once for the LPIPS score (the **Install lpips** button, then its weights on first use).
- For Quantize: your ComfyUI's Python with working torch, safetensors and psutil (the Engine card checks them). The
  app's base folder must be on the same drive as the models folder for Verify (NTFS). No ComfyUI server has to run.
- For rented GPUs: Windows' own OpenSSH Client (Windows Settings, System, Optional features), which gives `ssh`, `scp`
  and `ssh-keygen` in `C:\Windows\System32\OpenSSH`, and the `requests` package in your ComfyUI Python (and
  `huggingface_hub` for Hugging Face buckets). A vast.ai API key and the app's SSH key on your vast.ai account. The check
  before a rental says what is missing.

## Cloud keys

**Settings, Cloud keys** holds the vast.ai API key, the Hugging Face token and the Civitai token, encrypted by Windows. They are
only needed for rentals, and a stored key is never shown again.

<details><summary>Where keys come from, and the app's SSH key</summary>

**Settings, Cloud keys** holds the vast.ai API key, the Hugging Face token and the Civitai token (the vast.ai key is for
rentals; the other two are sent to a rented machine only when you choose), encrypted with Windows' own data protection
in the app's data folder (`keys.json`).

Paste a key and **Save**, or **Import from a .env file** (for example the Model Quantization Optimizer's own): it reads
`VAST_API_KEY`, `HF_TOKEN` and `CIVITAI_TOKEN`. A stored key is never shown again; the card only says whether it is set,
and **Replace the stored key** or an empty Save changes or clears it. Keys shorter than 16 characters are refused.

**Where a key comes from:** the key saved in this app always wins. Where the app has none, it looks in the environment and
then in the files the suite launcher and the other RulZ apps share:

| Key | Environment | File on this PC |
| --- | --- | --- |
| vast.ai API key | `VAST_API_KEY` | `~/.config/vastai/vast_api_key`, then `~/.vast_api_key` (the first one that has any text decides) |
| Hugging Face token | `HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN` | Hugging Face's `token` file, honouring `HF_TOKEN_PATH`, `HF_HOME` and `XDG_CACHE_HOME` |
| Civitai token | `CIVITAI_TOKEN` | `~/.rulztrainer/civitai_token.json` |

- **Format:** a value there must be one line of 4 to 512 printable characters without spaces, or it counts as not set. When
  an environment value is set but malformed, the files are not tried.
- **The card says** for each key whether it is set in this app, comes from the environment or is saved on this PC. It warns
  when the key saved in the app cannot be read; the app then uses what the environment or the PC gives.
- **A damaged `keys.json`** (0.33.1) no longer blocks the keys: save the key again. The damaged file is kept next to it as
  `keys.damaged-<number>.json`.
- **Save and Clear** change only the app's own key; the others are never written or deleted.
- **Without Windows encryption** a key cannot be saved in the app, but a rental still works with keys from the environment
  or the PC files.
- **Tokens on a rental:** a Hugging Face or Civitai token that comes from the environment or this PC is still sent to a
  rented machine when **Send Hugging Face and Civitai tokens** is on. The confirmation names where each token comes from,
  and it is asked again when a token's source changes (for example after you clear the app's token and the PC's takes over).

**App SSH key:** **Create** makes the app's own key pair (ed25519, no passphrase) with Windows' own `ssh-keygen`, in the
`ssh` folder of the app's data folder. It is used only for rentals, is never made without your click, and an existing
key is never written over.

**Copy** copies the public key; **Add to my vast.ai account** adds it there after you confirm. If Windows' `ssh` would
not accept the key file because other users of this PC can read it, the app narrows its access rights once (this user,
Windows itself and the administrators). A key made under WSL by an earlier version is not used: make a new one.

</details>

## Settings of the own server

Set on the **Server** page. The defaults fit a ComfyUI in `C:\ai\ComfyUI`.

**Watch the memory:** a second ComfyUI that loads large models can use up the memory of your PC. Below the minimum free memory
(24 GiB by default) you have to confirm before it starts.

<details><summary>Every field</summary>

| Field | Meaning |
| --- | --- |
| ComfyUI folder | The Windows folder that holds `main.py`. Default `C:\ai\ComfyUI`. |
| Python | The interpreter that runs `main.py`: relative to the ComfyUI folder, or a full path. Default `venv\Scripts\python.exe`. |
| Base folder | Where the own server keeps its `output`, `input`, `user` and `custom_nodes` folders (`--base-directory`). Default: a `comfy` folder in the app's own data folder. It must be outside the ComfyUI folder. |
| Models folder | The models the server reads (`--models-directory`). Empty means the `models` folder of your ComfyUI. |
| First port | The server uses the first free port at or above it. It listens on `127.0.0.1` only. |
| Load my custom nodes | Also loads the node packs of your ComfyUI folder. Off by default, because `--base-directory` moves the `custom_nodes` folder: without it the own server loads no node packs, so models whose loaders come from a node pack do not load. |
| Extra options | Added to the ComfyUI command line, split on spaces. |
| Minimum free memory | Below this much free memory you have to confirm before starting (default 24 GiB). A second ComfyUI that loads large models can use up the memory of your PC. |
| Stop wait | Seconds between Ctrl+C and forcing the server to stop. |

Sweeps on two cards (0.32.0) start a second server with the same settings, except: its base folder is the base folder with
`-2` added, it uses the first free port found for it, and it runs on the other card. It has no setting of its own and no
minimum free memory check: the Sweep page shows its own memory warning instead, which you tick before the sweep starts.

</details>

## How GPU numbers work

GPUs are numbered the way `nvidia-smi` numbers them (PCI bus order). The app starts its server with
`CUDA_DEVICE_ORDER=PCI_BUS_ID` and `--cuda-device <number>`, so the number means the same card. CUDA's own default
order ("fastest first") can differ, so a number you type by hand elsewhere can mean another card.

## How the own server is run and stopped

The app starts your ComfyUI with its own folders and stops only what it started itself. Closing or killing the app ends its
server too.

<details><summary>How it starts and stops</summary>

- It runs `main.py` of your Windows ComfyUI with its venv Python, with `--base-directory`, `--models-directory`,
  `--port`, `--listen 127.0.0.1` and `--cuda-device` or `--cpu`. The app writes the process number and start time to
  `server.json` in the base folder.
- **Stop** sends Ctrl+C, then ends the server after the stop wait.
- If the app is closed or killed, even from Task Manager, Windows ends its ComfyUI and every script it started.
- Only processes the app started are ever stopped: a stop is only sent to the process whose number and start time
  match the record, so ComfyUI servers you started yourself are never stopped.
- If the app was closed without stopping its server, the next start finds the old server by `server.json` and stops
  it first.
- The first start after an update converts settings from an older version once; the old file is kept as
  `settings.json.wsl.bak`. Waiting queue jobs get the Windows folders and a note; since 0.29.0 a waiting Quantize job runs on this PC like the
  rest.

</details>

## Running from source

You need Windows and [Node.js](https://nodejs.org) 22.12 or newer.

```powershell
.\install.bat
.\run.bat
```

`run.bat dev` starts it with hot reload. Tests and checks:

```powershell
npm run typecheck
npm test
```

`npm run build:win` builds the installer into `dist\`.

## Code layout

Where the parts of the app are, for anyone who works on it.

<details><summary>The folders and files</summary>

| Path | Role |
| --- | --- |
| `src/main/index.ts` | Window, IPC handlers, connection status. |
| `src/main/settings.ts` | Settings file with defaults and checks. |
| `src/main/comfy/` | ComfyUI client: HTTP, websocket events, parsing of `/system_stats` and `/object_info`. |
| `src/main/loras/` | LoRA merges, shrinks, the rank table and the block table: the maths, the worker threads and the service. |
| `src/main/lpips/` | Installing the `lpips` package into the app's own folder. |
| `src/main/merge/` | Merges: file checks, ComfyUI graphs, the job runner, moving files on Windows. |
| `src/main/extract/` | Extracting a LoRA: checks, the Python script that computes it, running and cancelling it. |
| `src/main/diffmap/` | Comparing two models: checks, the Python script that measures them, kept results. |
| `src/main/combine/` | TIES and DARE: checks, the Python script that computes the model, and the app's own check of the result in a worker thread. The exact maths is in `src/shared/combine.ts`; `tests/combine-golden.py` checks the script against it. |
| `src/main/proc/` | Starting and stopping a Python process on Windows, shared by extracting, comparing and combining. |
| `src/main/deadJobs.ts` | Clearing up after jobs the app never finished (a crash or a power cut), at the next start. |
| `src/main/queue/` | The job queue: its file, the loop, and one adapter per kind of job that calls the service above it. |
| `src/main/grid/` | Sweeps: reading and rewriting the workflow template, running the grid, finishing missing images (`finish.ts`), adding to a sweep (`add.ts`), its folder, starred cells, blind votes. |
| `src/main/testSets/` | `test-sets.json`: the saved test sets of the Sweep page. |
| `src/main/history/` | `history.json`: finished merges, bakes, combines, LoRA merges, extracts and quantize runs. |
| `src/main/quant/` | Quantizing: checks, runs the bundled engine (quick builds, measurements, mix builds, verifications), parses its output, moves the result; `reports.ts` keeps reports and mixes. |
| `src/main/quant/winEngine.ts` | How one engine run is started on Windows: ComfyUI's Python in its own process, the memory-guard and GPU rules, and what a failed run means. For a rental it also sets the environment: the three keys (an empty one means none, so the engine reads no other key store), the app's SSH key file, and Windows' own OpenSSH first in `PATH`. |
| `src/main/quant/vast.ts` | Measuring on vast.ai: the checks of a rental request, the rental part of `job.json`, the engine's lines, and the calls to the vast.ai account (its SSH keys and its number). |
| `src/main/quant/rentals.ts` | The records of rented machines (one file per run, written before anything is rented), the reading of what `rental_check.py` answers, and the one rule that says a machine is gone. |
| `src/main/quant/sshKey.ts` | The app's own SSH key: made with Windows' `ssh-keygen` on a click, checked the way `ssh` checks it. |
| `src/main/quant/ignoredMachines.ts` | The shared favorite and ignored machine lists. |
| `src/main/win/` | Windows helpers: paths, free space and memory, the environment of child processes, retries on locked files. |
| `src/main/win/processHost.ts` | Starting Windows processes for the app, including the rental process type (`startRentalProcess`): it can be asked to stop and has no way to be killed. |
| `src/renderer/src/components/quant/RentalsCard.tsx` | The **Rented machines** card; `stores/quantRentals.ts` holds what it shows. |
| `engine/win/winhost.py` | Hosts one Python program in a Windows job object; with `--rental` in two stages, so the program outlives a closed or killed app until it has destroyed the machine. |
| `engine/win/rental_check.py` | Asks vast.ai which machines of the account are still there, and destroys one machine on request. |
| `src/shared/quantOptimizer.ts` | The mix optimizer, ported from the Model Quantization Optimizer's dashboard. `tests/fixtures/quant/` holds golden results made by running the dashboard and `optimize.py` with `tools/quant-golden/`. |
| `engine/` | The bundled Model Quantization Optimizer (Python), an unchanged copy that leaves out `mqo/app` (the engine's own web app, which this app never starts); `MQO_VERSION.json` names its commit and the checksum of every file. Update it with `node tools/sync-mqo.mjs <mqo checkout> <commit>`, never by hand. |
| `engine/win/mqo_run.py` | Runs the engine like `python -m mqo`, and adds the memory-guard marker, the check that the engine got the chosen GPU (name and UUID) and ComfyUI's user folder inside the run folder. Reading a model file (`inspect`) runs without loading torch. |
| `engine/win/verify_reuse.py` | Asks the engine whether Verify can use the linked quantized file as it is, before anything is rendered. |
| `src/main/models/` | Reads the header of a `.safetensors` file. |
| `src/main/server/` | The own server: start and stop, checks before starting, GPUs, ports. |
| `src/shared/` | Types and IPC channels shared by both sides. |
| `src/renderer/` | The window (React and Tailwind). |
| `tests/` | Unit tests (`npm test`). `tests/rental/` holds a fake vast.ai (a local server that costs nothing) and the cases that run the real rental chain against it. |

The WSL code is gone: `src/main/server/wsl.ts`, `src/main/server/scripts.ts` and `src/main/merge/wslFiles.ts` with
their tests no longer exist. A rental on this PC uses Windows' own OpenSSH, the engine's Python and the files above.

</details>

## Limits of this version

Most of the app has been run with only a few real models. Combined models and extracted LoRAs have not been used to make
images yet, and rentals on Windows were tried twice. Look at the vast.ai console after a rental that ended badly.

<details><summary>What was tested, and what was not</summary>

- On a GPU (RTX 4060 Ti) the app has run one weighted merge of two int8 models (FLUX.3 Klein, 62 s), a ratio sweep
  with two seed rows, and a sweep of one LoRA's strength. Baking has been run on the CPU only, and multiplier sweeps
  have not been tried on a GPU yet.
- Block ratio sweeps and sweeps of two settings have run once each on an RTX 4060 Ti (Qwen-Image 2.1, 4 and 9 images).
  Where the two sweeps describe the same mix, their images are identical. Several pages, checkpoints and the question
  before a big sweep have only been tried with made-up images or in automatic tests.
- Scores against a column have run on two real sweeps (4 and 9 images, Qwen-Image 2.1). **Model A alone** has been
  rendered once for one of them, on an RTX 4060 Ti (one image, 82 s with model loading); several pages only in
  automatic tests.
- Sweeps on two cards (0.32.0) have run on an RTX 4060 Ti and an RTX 5060 Ti in one PC, with a merge of two Qwen-Image
  2.1 int8 models at 512x512: one sweep of 4 images (2 ratios, 2 seeds; about 45 s, and about 12 s before it to start
  the second server), and one that was cancelled while both cards rendered.

  Not tried on real cards: **Model A alone** on two cards, sweeps of two settings, Model file sweeps, queued sweeps, and
  a second server that is lost during a sweep.
- Not tried with a real server or model yet (0.34.0): bringing over input files, the LoRA check of a sweep and its count of
  skipped weights, and staying awake during a sweep.
- Not tried with a real server, model or RulZ AI Trainer yet (0.37.0): likeness scores and video clips.
- Not tried with a real server or model yet (0.36.0): LoRA files as columns, Add to this sweep, and block strengths with real
  LoRAs.
- Not tried with a real server or model yet (0.35.0): finishing missing images, Zoom in, Try this LoRA, and Blind pick on a
  real sweep.
- The Sweep page has been tested with 12 real workflows (Krea 2, Qwen-Image 2.1, FLUX.2 Klein); other workflow shapes
  may not be read correctly, and the app then says what it could not find.
- The Results page and reopening a sweep from History have been tried with one real sweep (6 images); larger sweeps
  only with made-up data.
- Shrinking one LoRA and the rank table (0.18.0) have run on a real LoRA outside the window; the page itself and its
  worker thread have not been tried in the running app yet. The OFT check has run on real files: an OFT baked
  through the app into Krea 2 on the CPU applied all 64 layers.
- Extracting a LoRA has run in the app on int8 models (FLUX.3 Klein, Krea 2), and outside the window on bf16, an
  int8 and nvfp4 mix, and an SDXL checkpoint. fp8 files have not been tried, and no images have been made with an
  extracted LoRA yet.
- Comparing models has run in the app on one int8 pair (Qwen-Image 2.1), and outside the window on a bf16 model against its
  own int8 copy and on two bf16 models (FLUX.2 Klein 9B). Full checkpoints, fp8 and nvfp4 files have not been tried; the
  rounding of nvfp4 cannot be taken off, and the page then says so. No images have been made yet with suggested ratios.
- Combining fine-tunes: no images have been made with a combined model yet, so how good the results look is not known. TIES and DARE
  were run on real SDXL checkpoints on the CPU, with the text encoder combined and with it kept from the base. Diffusion
  models have only been combined in automatic tests since the move to Windows.
- The queue has run in the app on the CPU: three merges, a LoRA merge and an extract in a row, with three jobs that failed their
  check, and closing the app during a merge. Queued sweeps, quantize runs, mix builds and bakes, and a queue on a server the
  app did not start, have only been tried in automatic tests.
- Quantize on Windows (0.29.0) has been tried on the CPU with a real SDXL model (quick quantize, measure, a mix build
  through the queue, and verify) and with a 4 GB image model (quick quantize).
- On an RTX 4060 Ti (0.29.0), with another ComfyUI server on the second card: a measurement with speed numbers, and a
  verification of a mix of 442 nvfp4 and 288 int8 layers with an all-int8 reference, both with an SDXL model at
  1024x1024. Not tried on Windows yet: an RTX 50-series card (so no nvfp4 speed numbers), a model larger than the
  card's memory, LPIPS scores in Verify, and models other than SDXL in Measure and Verify.
- Before 0.27.0, in WSL, quantizing was run end to end on the CPU with one model (Qwen-Image 2.1 Turbo), and
  measuring, verifying and a model-file sweep once each on an RTX 5060 Ti with the same model.
- Measuring on a rented vast.ai GPU ran against the real vast.ai service twice before 0.27.0, under WSL, with one model
  (Qwen-Image 2.1 Turbo on an RTX 5090).
- Renting on Windows (0.30.0) was tried twice against the real vast.ai service with one model (FLUX.2 Klein 4B). On an
  RTX 5070 Ti the whole measurement finished: 80 of 80 layers, with int8 and nvfp4 speed numbers, in about 6 minutes
  for $0.02 plus traffic. On a very slow RTX 5060 Ti machine, **Cancel** during an upload destroyed it in 14 seconds.
  Not tried with a real machine: uploading a large model, Verify, and Windows sleep, shutdown or sign-out during a rental.
- Rentals on Windows (0.30.0) were tested with a fake vast.ai that costs nothing, with the real processes (the process
  host, the launcher, the engine and its backup): 34 cases of cancelling, crashing and failing answers, each checking
  that every machine the fake vast.ai rented out was destroyed, by whom and how fast. A fake is not vast.ai: how the
  real service behaves in a case it never showed is not known. Look at the vast.ai console after a run that ended
  badly.

</details>
