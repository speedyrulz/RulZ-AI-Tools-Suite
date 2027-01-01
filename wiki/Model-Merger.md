# RulZ Model Merger

Merges image models with ComfyUI: checkpoint with checkpoint, LoRA with LoRA, and LoRA into a checkpoint, with sample
grids at different mixes so you can compare results before you save one.

It runs everything through ComfyUI on Windows: its own server on a GPU you pick, or one you already run.

<details>
<summary>Everything it does</summary>

It merges checkpoints and diffusion models, bakes LoRAs into them, merges LoRAs with LoRAs, shows where two models differ, combines several fine-tunes with TIES or DARE, quantizes
diffusion models to int8, w6a8, nvfp4 or a measured mix of them (measured on your own GPU or on the CPU) and
checks the result against the original, renders sweeps of a merge or of several model files with your own ComfyUI
workflow, compares them on a Results page, runs jobs one after another from a queue, and keeps a history.

</details>

![The Server page](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/model-merger/screenshots/01-server-dark.png)

## What it does

It starts its own ComfyUI on Windows (or uses one you already run), checks memory, ports and GPUs first, and never touches your other servers' queues.

<details>
<summary>More details</summary>

- **Its own ComfyUI (default):** the app starts ComfyUI on Windows from your Windows ComfyUI folder, with its venv
  Python, on a GPU you pick or on the CPU. It reads your models but keeps its own output, input and user folders,
  listens on `127.0.0.1` only, and uses the first free port from 8288 (the port 8188 is never used).

  Your other ComfyUI servers and their queues are not touched. After the start the app checks that the server reports
  the card you chose. Closing or killing the app, even from Task Manager, ends its ComfyUI and every script it started.
- **Or a server you already run:** enter its address. Before the first job the app asks once whether it may put jobs in
  that server's queue. It never clears that queue, cancels other jobs or unloads its models.
- **Checks before starting:** free memory, a free port, which GPUs your other
  ComfyUI servers use, and whether the folders and Python exist. Anything that needs your OK has to be ticked first.
- **GPU picker** with memory and load, a live server log, and a summary of what the server can do (models found, merge
  and save nodes, per-model block merge nodes).
- **Pages:** Merge, LoRA merge, Quantize, Sweep, Queue, Results and History in the left bar, and Server and Settings below
  them. **Settings** has the dark or light theme (dark is the default; the button at the top right or Ctrl+Shift+L
  switches too), **Cloud keys**, the **vast.ai machines** lists and the version.

</details>

## Getting started

Install it from the launcher, open the **Server** page, pick a GPU or the CPU, click **Check**, then **Start server**.

<details>
<summary>Show the steps</summary>

1. Install it from the launcher, under **ComfyUI**.
2. Open the **Server** page. The defaults expect your Windows ComfyUI in `C:\ai\ComfyUI`, with its Python in
   `venv\Scripts\python.exe`. Change them if yours differ.
3. Pick **CPU** or a GPU, click **Check**, tick anything that needs your OK, then **Start server**. The top bar shows
   **Connected** when it is ready.

To use a server you already run instead, choose **Server URL**, enter its address (for example
`http://127.0.0.1:8188`) and click **Check connection**.

The **Own server** card has these fields (they are locked while the server runs):

| Field | Meaning |
| --- | --- |
| ComfyUI folder | The Windows folder that holds `main.py` (default `C:\ai\ComfyUI`). |
| Python | The interpreter that runs it: relative to the ComfyUI folder, or a full path (default `venv\Scripts\python.exe`). |
| Base folder | Where the own server keeps its `output`, `input`, `user` and `custom_nodes` folders (default: a `comfy` folder in the app's own data folder). It must be outside the ComfyUI folder. |
| Models folder | The models it reads. Empty means the `models` folder inside your ComfyUI folder. |
| First port | The first free port at or above this one is used (default 8288). |
| Load my custom nodes | Also loads the node packs of your ComfyUI folder. Off by default. |
| Extra options | Added to the ComfyUI command line, split on spaces. |
| Minimum free memory (GiB) | Below this much free memory you must confirm before starting (default 24). |
| Stop wait (seconds) | The time between Ctrl+C and forcing the server to stop (default 20). |

The **Device** picker below them chooses the GPU or the CPU (the CPU is the default).

</details>

## Merging

Merges two models into a new one: a weighted mix, an added difference, or a mix per block.

<details>
<summary>More details</summary>

The **Merge** page merges two models through the connected ComfyUI and saves the result. It takes diffusion-model files
(`models/diffusion_models`) or full checkpoints (`models/checkpoints`, with text encoder and VAE).

| Mode | What it computes |
| --- | --- |
| Weighted | `A x r + B x (1 - r)`. The slider is the share of A. |
| Add difference | `A + (B - C) x m`: adds what C changed to make B (for example a fine-tune) onto A. |
| Per block | A different share of A per block, through ComfyUI's block merge node for that model type. The app picks the node that fits model A and shows only the blocks the model has. |

1. Pick the **Type of file** (**Diffusion model** or **Full checkpoint**), the way to mix (**Weighted**, **Add
   difference**, **Per block** or **Bake LoRAs**), then A and B (and C for add difference). The files come from the
   connected server's model folders.
2. The check panel reads the files' headers (the weights are not loaded) and blocks the merge if A and B are different
   model types or have layers of different shapes. It also shows whether the files are quantized and how much memory
   the merge needs against what is free.
3. Set the mix (the multiplier slider of add difference goes up to 2), pick the **Precision** (diffusion models
   only: **Same as the files**, or `fp8_e4m3fn`, `fp8_e4m3fn_fast`, `fp8_e5m2`, which halve the file and lose some
   detail), name the result (**Output name**: letters, digits, spaces and `- _ .` only; ComfyUI saves it as
   `<name>_00001_.safetensors` in the server's output folder) and click **Merge and save**. The jobs list shows progress; **Cancel** removes or stops
   only this merge, also on a server you share.
4. On the own server, **Move into models** puts the file into `models/diffusion_models/merged/` or
   `models/checkpoints/merged/` so ComfyUI lists it. An existing file is never overwritten; the new one is named `-2`,
   `-3`... instead. Moving needs a drive that supports hard links (NTFS). If a file or folder cannot be cleaned up, the
   job message names it.

- **Quantized files** (int8, fp8, w6a8, nvfp4) can be merged: ComfyUI unpacks the weights, merges them and saves the result in
  A's format again, which adds a little loss. Merging the bf16 originals is best when you have them.
- **Full checkpoints:** the text encoder is merged with the same share (**Merge**) or taken from A or B (**From A**,
  **From B**); the VAE is taken from A or B, never merged.
- **Per block:** pick the **Block node** (the app suggests the one that fits A and shows how well each fits; when
  none fits A at 90% or better, Per block is not available and the page says to use Weighted). **Share of A** is used for every block you do not change. **Set all** puts one value
  on every block, **Reset to share of A** undoes your block changes, and each block group and block has its own slider.
- **The recipe** (sources, mode, numbers, app version) is stored in the saved file's header and, on the own server, in a
  `.recipe.json` next to it. The app then checks that the saved file is this merge's and has the same layers as A.
- One merge runs at a time. On the CPU, two 5 GB models take about three minutes.

</details>

## Baking LoRAs

Applies up to 10 LoRAs to a model, each at its own strength, and saves the result as a new model.

<details>
<summary>More details</summary>

**Bake LoRAs** applies up to 10 LoRAs to model A, in list order, each with its own strength (and a text-encoder
strength for full checkpoints), and saves the result as a new model. LoRAs can also be added in the other modes; they
are then applied to the merge result.

- **Before baking** the app reads each LoRA's header: format (LoRA, LoKr, LoHa, DoRA, OFT, BOFT), rank (an OFT or
  BOFT file shows its block size instead), and how many of its layers are in model A. A LoRA made for another model
  type (none of its layers in A) blocks the bake. LoRAs with diffusers layer names (`transformer.…`) are mapped by
  ComfyUI itself, so the app cannot check them beforehand and says so.
- **OFT and BOFT files** load in ComfyUI and can be baked. **Combined files** from the RulZ AI Trainer (OFT + LoRA +
  LoKr in one file, layers named `rz_…` or `rz2_…`) block the bake: ComfyUI's own loader cannot read them. Use the
  RulZ OFT + LoRA + LoKr Loader node from ComfyUI-RulZnodes for those.
- **After baking** (own server) the app counts the LoRA weights ComfyUI could not place (`lora key not loaded` in its
  log). If any were skipped, the result is marked as failed, with a few of the names.
- The LoRA names and their header hashes are stored in the recipe with the saved file.
- **Add LoRA** adds a row; the list is in the order they are applied. The strength slider covers −2 to 2 and the
  number box takes −10 to 10.

</details>

## Merging LoRAs

Combines two to ten LoRAs into one new LoRA, or shrinks one LoRA to a smaller rank. Runs on the CPU; ComfyUI doesn't
need to be running.

<details>
<summary>More details</summary>

The **LoRA merge** page combines two to ten LoRAs into one new LoRA. The app computes it itself, on the CPU in a
background thread; ComfyUI does not need to run. It reads the LoRAs from the own server's models folder
(`models/loras`) and saves the result to `models/loras/merged/`, where ComfyUI lists it.

Each LoRA gets a weight (the slider covers −2 to 2, the number box takes −10 to 10; negative weights subtract a LoRA).

| Result | What it computes |
| --- | --- |
| Keep every rank (exact) | The result equals the weighted sum of the LoRAs' changes exactly (up to the saved precision). Its rank is the sum of the inputs' ranks, so the file is as large as the inputs together. |
| Shrink to a smaller rank | Reduces each layer of that exact result to the **Target rank** (8, 16, 32, 48, 64, 96, 128, 192, 256, 384 or 512). The app reports how much of each layer it kept (mean and lowest). |

**Precision** sets the number format of the saved file: **Same as the first LoRA** (the default), bf16, fp16 or fp32.

- **Shrinking one LoRA** (0.18.0). In **Shrink to a smaller rank** one LoRA is enough: the result is that LoRA at the
  target rank (times its weight), saved as `<name>_r32` and so on. **Keep every rank** refuses one LoRA (it would be
  the same file). A target rank that is not below the LoRA's own rank gets a warning. History shows it as
  "LoRA shrink"; Reopen and Re-run work for it.
- **Rank table** (0.18.0). In the shrink mode, **Compute** shows before anything is saved how much of each layer's
  change stays at ranks 8, 16, 32, 64 and 128 (up to the LoRA's own rank) and at the rank you chose, as a mean and as
  the lowest layer. It runs in the background with progress and **Cancel**, also works for two or more LoRAs (for
  their weighted sum), and starting a merge stops it.
- **Before merging** the app reads each LoRA's header and blocks the merge when a file cannot be merged (LoKr, LoHa,
  DoRA, LoCon mid weights, full diffs, OFT, BOFT, the Trainer's combined files), when the LoRAs use different layer
  names (different trainers or model types), when they share no layer, or when a shared layer has different shapes.

  It warns when they share less than half their layers, name different base models, or add up to more than 8 GiB (the
  app holds them in memory). In the shrink mode it also blocks LoRAs whose ranks add up to more than 4096 in one layer.
- **Strength per block (0.36.0).** **Block strengths** under each LoRA sets a factor from -10 to 10 for every block that
  LoRA changes, on top of its weight; 0 leaves the block out and 1 changes nothing. It counts in the merge, the shrink
  and the rank table, and the check after saving looks at a layer of every changed block.

  With **Keep every rank** one LoRA is enough when a block strength is set. Choosing another file sets the strengths
  back to 1. An app older than 0.36.0 ignores block strengths without a warning, also in jobs that wait in the queue.
- **Block table (0.36.0).** **Compute** shows how large each LoRA's weight change is in every block, with the weights and block
  strengths above, and how much two LoRAs overlap: 1 is the same direction, 0 unrelated, below 0 against each other. It
  is about the weights, not about how strong the effect looks in an image.
- **After saving** the app reads the file back and compares 16 of its layers with the weighted sum of the inputs.
- An existing file is never overwritten; the new one gets `-2`, `-3`… instead. A `.recipe.json` with the inputs,
  weights, mode and rank is saved next to it. **Cancel** removes only the merge's own partial file.
- Speed on the CPU, two rank-32 LoRAs with 252 layers: exact merge 11 s, shrink to rank 32 about 25 s. Shrinking
  many high-rank LoRAs can take minutes. One SDXL LoRA of rank 64 with 788 layers (0.18.0): rank table 44 s, shrink to
  rank 32 in 74 s (394 MB to 197 MB, 98.0% kept on average, lowest layer 81.5%). Version 0.32.1 cut the shrink and
  the rank table by about 60% in tests.
- LoRA files reached through a symbolic link with an absolute target cannot be read from Windows; use a hard link or a
  copy in the models folder.

![The LoRA merge page (made-up files)](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-model-merger/docs/screenshots/06-lora-merge-dark.png)

**Try this LoRA (0.35.0):** a finished LoRA merge or extract has this button, also in History. It asks for the base model and
sets up a sweep of the LoRA at strength 0, 0.25, 0.5, 0.75 and 1. This replaces the merge on the Merge page, so the
message afterwards offers **Undo**. Nothing is rendered until you press **Start sweep**. For a full checkpoint, the
text-encoder part of a merged LoRA stays on in every column, also at 0.

</details>

## Extracting a LoRA

Saves what one model changed from another as a LoRA (0.21.0). It runs on the CPU and needs no server.

<details>
<summary>More details</summary>

Open the **Merge** page and switch to **Extract a LoRA**. A is the base model, B a fine-tune or a saved merge of it. A plus
the LoRA then comes close to B, in a much smaller file.

1. Choose A and B: two diffusion models or two full checkpoints. On a finished merge or bake, **Extract a LoRA from this
   merge** fills both in, once the file is in the models folder.
2. Choose the rank (32 to start with). A higher rank keeps more of the change and makes a bigger file.
3. Read the check, then press **Extract and save**. The LoRA goes to `models/loras/extracted/`; an existing file is never
   overwritten.

- **Kept share:** the result says how much of the change the LoRA kept, overall and in the lowest layer. Rounding in
  quantized files (int8, fp8, w6a8, nvfp4) counts as change too and does not fit into a LoRA, so a low share can still be a good
  LoRA. Use the bf16 originals when you have them.
- **Example** (CPU, rank 32): two FLUX.3 Klein int8 models took 4 min 47 s and gave a 145 MiB LoRA with 64.8% of the change.
- **Baking the LoRA into an int8 model** rounds the weights again: in the same test the baked file held 44.9% of the change.
  Load the LoRA in ComfyUI, or bake it into the bf16 original, to keep all of it.
- **OFT files** can be baked into a model and then extracted, but a rotation does not fit well into a LoRA: one OFT on Krea 2
  (int8) kept 14.1% at rank 32.
- **Left out:** a checkpoint's text encoder and VAE, and weights that only one of the two models has.
- The **LoRA merge** page cannot merge or shrink a result that also holds changed biases or 1-D weights. Extract again at
  another rank instead.
- **Not tested yet:** fp8 files, and images made with an extracted LoRA.

</details>

## Comparing two models

Shows block by block how much one model differs from another (0.24.0). It only reads the files, runs on the CPU and needs
no server.

<details>
<summary>More details</summary>

Open the **Merge** page, switch to **Compare models**, choose A and B and press **Compare**. Each block gets a bar, the change
in percent and the cosine similarity. Click a block to see its layers.

- **Rounding:** saving a model as int8 changes every weight a little; two separate int8 roundings alone look like a change of
  about 1.25%. Where the rounding can be worked out it is taken off, and a block with nothing more reads **Within rounding**.
  **Practically identical** means a change below 0.01%. Between two int8 models, small changes look larger than they are.
- **Use as per-block ratios** fills in a **Per block** merge: the most changed block gets the share of B you set, the others in
  proportion, and blocks that do not differ stay A. It is a starting point, not a measure of what looks best.
- **Sweep these blocks** sets up the Sweep page with the ticked blocks. Nothing renders until you start it.
- Both buttons need a connected server, because the block names come from its merge node.
- The newest 20 results are kept and shown again while both files are unchanged.
- **Example** (CPU): two Qwen-Image 2.1 int8 models took about 4 minutes; 16 of their 32 transformer blocks differ.
- **Left out:** a checkpoint's text encoder and VAE, and weights that only one of the models has.
- **Not tested yet:** full checkpoints, fp8 and nvfp4 files, and images made with the suggested ratios.

</details>

## Combining fine-tunes (TIES and DARE)

Merges two to five fine-tunes of one base model into one full model (0.28.0). It runs on the CPU and needs no server.

<details>
<summary>More details</summary>

Open the **Merge** page and switch to **Combine fine-tunes**. Choose the base model (A) and two to five fine-tunes of it,
choose **TIES** or **DARE**, read the check and press **Combine and save**.

- **TIES** keeps the strongest part of each fine-tune's changes in every layer (**Keep**, 20% to start with), finds the
  direction they add up to at every value, and averages the changes that point that way.
- **DARE** drops a random share of each fine-tune's changes (**Drop**, 50% to start with), scales up the rest and adds them
  all together. The same **Seed** gives the same file. Weights that total more than 1 can be too strong; the page warns.
- **Weight** (up to 2) sets how strong each fine-tune's changes are.
- **What you need:** the base model and unquantized fine-tunes (bf16, fp16 or fp32). Quantized and fp8 files are refused. The
  check says what does not fit before anything runs.
- **Layers that only one fine-tune changed** are taken whole, at its weight. Layers nobody changed stay the base model's.
- **Checkpoints:** the text encoder can be combined too or kept from the base model. If a fine-tune's text encoder lacks a
  layer, has another shape or stores a layer differently, the base model's whole text encoder is kept and the check says
  why. The VAE is always the base model's.
- **Layers with no numbers:** a fine-tune layer whose values are all NaN or infinity counts as no change for that fine-tune
  (the result has the base model's values there for its share). The job and the `.recipe.json` say which file and layers. A
  partly broken layer in any file, or a broken base layer, stops the run.
- **Where it runs and what it needs:** on the CPU, in its own process, not in ComfyUI. The check shows the memory needed.
- **Saving:** `models/diffusion_models/merged/` or `models/checkpoints/merged/`, with a `.recipe.json`. An existing file is
  never overwritten: a taken name gets `-2`, `-3`... The app then reads the result back from the saved file (through
  Windows' file cache), computes up to 16 layers again itself (4 more when a fine-tune had layers with no numbers) and compares them bit for bit; if one differs, the file is not
  kept.
- **No sweep before saving**, because ComfyUI has no node for these methods. Save a few versions and compare them on the
  Sweep page with **Model file**.
- **Not for LoRAs:** the result does not fit into a LoRA of a normal size.
- **Not tested yet:** images made with a combined model.

</details>

## Quantizing

Makes a smaller copy of a model (int8, w6a8, nvfp4 or a mix of them) that ComfyUI loads as it is. Your original is never changed.

Quantize works on Windows without WSL (0.29.0). It runs on this PC with your ComfyUI's Python in its own process. A quick quantize and a mix build use the CPU; measuring and verifying use the CPU or a GPU you pick. ComfyUI does not need to run. Measuring on a rented vast.ai GPU works again since 0.30.0 (see "Rented GPUs (vast.ai)" below).

<details>
<summary>More details</summary>

The **Quantize** page makes a smaller copy of a diffusion model that ComfyUI's own **Load Diffusion Model** node opens as
it is. It uses the Model Quantization Optimizer engine, which comes with the app, and runs it on this PC with your
ComfyUI's Python, in its own process. ComfyUI does not need to be running, and your original file is never changed.

| Format | What you get |
| --- | --- |
| int8 (`int8_convrot`) | Close to the original, about half the size of bf16. Runs on any recent NVIDIA card. |
| w6a8 | Between the two: about 39% of bf16, close to int8 in quality and a little slower (about 9% on an RTX PRO 6000). RTX 20-series and newer. |
| nvfp4 | The smallest, about a quarter of bf16. Runs fast only on RTX 50-series (Blackwell) cards, with more quality loss. |

1. The **Engine** card checks your ComfyUI environment (Python, torch, safetensors, comfy_kitchen). The app
   checks every file of its engine against its checksum before a run.
2. Pick a model in **Source**. The app reads only the file header and shows the model type, stored precision, size, how
   many layers can be quantized, which stay as stored and why, and the estimated size after int8, w6a8 and nvfp4. A file
   that is already quantized is blocked: quantize its bf16 or fp16 original instead.
3. Choose the format and the output name, then click **Quantize**. The run hashes the source, builds the file in its own
   folder and moves it into `models/diffusion_models/quantized/`, where ComfyUI lists it. An existing file is never
   overwritten; the new one gets `-2`, `-3`... instead. A `.recipe.json` next to it records the source, its checksum,
   the format and the versions. **Cancel** stops the run and removes only its own unfinished file.

- **Quantize this** on a finished merge opens the page with the merged file, once it was moved into the models folder.
  Merges save in model A's format, so only a merge of unquantized models can be quantized afterwards.
- Layers that ComfyUI's own quantizer leaves alone (embeddings, the final layer, very narrow layers) stay as stored.
- Speed on the CPU, a 14 GB bf16 model with 192 layers: int8 in about 2 minutes, nvfp4 in about 4 minutes (measured
  before 0.27.0, in WSL).
![The Quantize page during an int8 run (made-up files)](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-model-merger/docs/screenshots/07-quantize-dark.png)

The page has three sections: **Quick** (above), **Measure** and **Mixes**.

- **Its own ComfyUI makes room:** right before a build, measurement or verification on this PC, the app asks its own ComfyUI
  server to unload its models, when nothing runs on it (the log says so). The server loads them again for its next job. A
  server the app did not start is never asked.
- **Memory guard:** the engine stops a run before this PC runs out of memory. It checks four times a second, so it is a
  safety net, not a hard limit. A run without the guard is refused.
- **Layers ComfyUI recognises a model by** never go to nvfp4 or w6a8: both shrink a layer's stored width, and ComfyUI reads
  the width of two SDXL layers to tell what the model is. They go to int8 or stay as stored.
- **Tested on Windows so far:** on the CPU with a real SDXL model (quick quantize, measure, a mix build and verify) and
  with a 4 GB image model (quick quantize); on an RTX 4060 Ti a measurement with speed numbers and a verification of an
  nvfp4 and int8 mix, with an SDXL model.
- **Not tested yet on Windows:** an RTX 50-series card, a model larger than the card's memory, LPIPS scores in Verify,
  and models other than SDXL in Measure and Verify.

</details>

### Measuring

Measures, layer by layer, how much each smaller format costs in quality and speed, with your own workflow and prompts.

<details>
<summary>More details</summary>

**Measure** finds out, layer by layer, what each format costs. It runs your own ComfyUI workflow (saved in API format)
with your prompts and seeds on this PC, records what goes into every layer while the image is made, then measures each
layer's error in int8, w6a8 and nvfp4 and, with **Measure speed too** on, its speed in each format. The result is a report for
the **Mixes** section.

1. Pick the model and a workflow with a **Load Diffusion Model** node and a text prompt (a model without a text
   prompt cannot be measured). The app reduces the workflow to what its image
   output needs, as on the Sweep page, and checks that the text encoder, VAE and LoRAs it loads are in your models
   folder.
2. Enter 1 to 8 prompts and 1 to 8 seeds (a prompt and a seed are paired, so there are as many runs as the longer list),
   the **Steps** (1 to 200, default 8), the **Timestep samples** (how many of the denoise steps are recorded, default
   4), the **Tokens per layer** (16 to 4096, default 512) and whether to **Measure speed too** (on by default).

   Pick a GPU (numbers as `nvidia-smi` shows them) or the CPU. Optional **Max RAM used** and **Keep this much RAM free**
   limits guard the engine's memory. Nothing is picked for you. nvfp4 speed can only be timed on an RTX 50-series card.
3. The check blocks what cannot work and asks you to tick what is risky: measuring on the CPU (hours, no speed numbers),
   a GPU the app's own server uses, or a GPU with little free memory. Before a GPU run the app also asks your ComfyUI
   server on port 8188 which card it uses and refuses that card, or any card when that server does not answer in time.

   The engine then checks that it got the chosen card, by name and by the card's UUID, before any model is loaded. The
   **Memory cap** only lowers the memory guard's limit.
4. **Measure** shows the stage, the calibration runs and measured layers, and the log; **Cancel** stops it. When it is
   done, **Delete captures** removes the recorded layer inputs (often GBs) and keeps the report.

**Import report** takes a `report.json` from the Model Quantization Optimizer itself. On an RTX 5060 Ti, measuring
Qwen-Image 2.1 Turbo (one prompt, 8 steps, speed timed) took about 6 minutes (before 0.27.0, in WSL).

</details>

### Mixes

Picks a format for every layer from a measurement and builds the file, within the quality budget you set.

<details>
<summary>More details</summary>

**Mixes** picks a format for every layer from a report and builds the result. It gives the same results as the Model
Quantization Optimizer's own dashboard.

- **Error budget** moves the layers that save the most size for the least error to w6a8 or nvfp4 until the sum of their errors
  reaches the budget; layers whose int8 error is above the **int8 protection threshold** stay bf16. **VRAM target**
  moves layers to w6a8 or nvfp4 until the file reaches the size (GB of 10⁹ bytes). **Speed weight** lets measured speed
  count too, which favours nvfp4: set it to 0 when quality matters most.
- A report made before 0.38.0 has no w6a8 numbers: measure again to use w6a8 in a mix.
- The **estimate** shows the file size, the step time against the original (with speed numbers), the sum of errors (a
  ranking aid) and the layers per format.
- **Layers by block** shows one cell per layer, labelled 16, 8, 6 or 4 by its format; **Sensitivity** colours cells by
  their nvfp4 error. Press a cell (or use the arrow keys and Enter) to pin a layer to a format. The layer table
  filters, sorts and pins too.
- Save the settings as named **mixes**, load, rename, duplicate or delete them, or **Export recipe** for the
  optimizer's command line.
- **Build** turns a mix into a model file on the CPU, saved in `models/diffusion_models/quantized/` without
  overwriting. The source file must be the one the report was measured on (its checksum is compared). A 5.5 GB mix of
  Qwen-Image 2.1 Turbo built in about 2.5 minutes.

![The Mixes section with a FLUX.2 Klein 9B report (w6a8 numbers and step time made up)](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-model-merger/docs/screenshots/08-quantize-mixes-dark.png)

</details>

### Verifying

Checks a quantized file against the original by rendering the same prompts and seeds and comparing the pictures.

<details>
<summary>More details</summary>

**Verify** checks a quantized file the app built (quick or mix) against the original it came from. It renders your
workflow with the same prompts and seeds for the original, an optional all-int8 reference and the quantized file, and
compares each image with the original's.

- **SSIM** (1.0 = identical) is always measured. **LPIPS** (0 = identical, closer to how people see differences) needs
  the `lpips` package: **Install lpips** on the Engine card installs it into a folder of this app (never into ComfyUI's
  Python), only when you click it.
- Also shown for every model: file size, step time and the diffusion model's own VRAM while sampling.
- **Also render an all-int8 reference** (on by default) builds an all-int8 copy in the run folder to compare a mix with plain int8;
  **Delete reference file** removes it afterwards.
- The quantized file is used as it is, not built again, and the original must still be the file it was made from. The
  run folder holds a hard link to it, so the app's base folder must be on the same drive as the models folder (NTFS);
  otherwise the app says so. The quantized file and the original are never changed.
- **Verify this** on a finished build opens the section with that file. The results open on the **Results** page.

Example on an RTX 5060 Ti (Qwen-Image 2.1 Turbo, 3 seeds, 8 steps, a 5.5 GB mix): mean SSIM 0.990 for all-int8 and
0.962 for the mix; step time 1586 ms (original), 700 ms (int8), 653 ms (mix); sampling VRAM 14.7, 7.6 and 6.0 GB.

![A verification on the Results page (made-up files, drawn sample images)](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-model-merger/docs/screenshots/14-verify-results-dark.png)

</details>

### Rented GPUs (vast.ai)

Runs a measurement on a GPU rented on vast.ai, for a model too large for your own cards. It works on Windows again since 0.30.0. The machine is destroyed when the run is over, but nothing can promise that in every case: look at the [vast.ai console](https://cloud.vast.ai/instances/) after a run that ended badly.

<details>
<summary>More details</summary>

**Where: Rented GPU (vast.ai)** in the Measure section runs the same measurement on a GPU rented on vast.ai. The bundled engine rents the machine, uploads what it needs, measures, brings the report back and destroys the machine. Example, measured before 0.27.0 under WSL: Qwen-Image 2.1 Turbo (one prompt, 8 steps, speed timed, all three files from Hugging Face) on an RTX 5090 at $0.685 per hour took 10 minutes and cost $0.12, about 4 of them for setting up the machine and downloading.

- **What you need:** the vast.ai API key under **Settings, Cloud keys**; the app's own SSH key (**Create**, then **Add to my vast.ai account** once, the app asks first); and Windows' own OpenSSH Client (Windows Settings, System, Optional features). The check before a rental says what is missing.
- **Sources:** files come from this PC (uploaded, billed as traffic) or from a **remote source** (`hf:owner/repo/file.safetensors`, optionally `@revision`, or a Civitai version), which the rented machine downloads itself. Every Hugging Face and Civitai source is looked up before renting, so a mistyped path stops the run before any money is spent.
- **What is uploaded:** the engine's own files, the workflow, the model and other files you chose to upload from this PC, the workflow's input images, videos and audio, and the custom node packs you ticked.
- **Rental options** and their defaults: **GPUs** (RTX 5090), **Max $ per hour** (0.90), **Spend cap (USD)** (3), **Time cap (hours)** (2), **Min VRAM (GB)** (32), **Min RAM (GB)** (48), **Disk (GB)** (100) and **Excluded countries** (CN).
- **Check price** asks vast.ai for the cheapest matching offer without renting and shows the GPU, its hourly price and the estimated cost, for exactly the options on screen. The time to upload files from this PC is not in the estimate (0.38.4).
- **The tick** ("Rent and spend up to $X, plus traffic") is needed for every rental, for exactly the request being started. The spend cap stops the run; traffic is billed on top.
- **Tokens:** **Send Hugging Face and Civitai tokens** is off by default, and then the machine gets no token. Turn it on only for private or gated sources: the tokens that are set go to the machine as part of its environment when it is rented, and the tick says so. A build with an upload needs the Hugging Face token, so it stays on then. The vast.ai key never goes to the machine.
- **Build on the rental** (optional) builds mixes there and uploads them to a Hugging Face bucket (`hf-bucket:owner/bucket`, optionally with `/prefix`). The bucket is required: the built files are not copied back to this PC.
- **Not from the queue:** a queued job that asks for a rental fails. Quick quantize, Mixes and Verify never rent.
- **Rentals of earlier versions** (before 0.27.0, under WSL) are not known to this version. Look at the vast.ai console once and destroy any you no longer need.

**When the machine is destroyed:**

- when the run ends, with a report or an error;
- when the spend cap or the time cap is reached;
- when the machine dies during the job (0.33.1): vast.ai says it stopped or is gone, or it has not answered for about 30 minutes;
- on **Cancel**, and when you close the app (the app waits up to ten minutes for it).

The app never kills the engine, because that would skip the destroy.

**What covers a crash:**

1. The process that looks after the rental outlives the app. If the app is closed or killed, it stops the run once itself, so the engine destroys the machine.
2. A small hidden program on this PC destroys the machine when the run's process is gone, or when the time limit passes.
3. A time limit on the machine itself destroys it after the time cap, or after the time in which the spend cap would be used up, whichever comes first.

**None of this can promise it in every case.** If vast.ai does not answer, the PC is off or has no connection, and the time limit on the machine fails as well, a machine can keep running and keep costing money. Look at the vast.ai console after a run that ended badly.

**Rented machines:** before anything is rented, the app writes a record of the run (it holds no key); if that fails, nothing is rented. After each run, at every app start and when Windows wakes up, the app asks vast.ai about every record that is not closed. While one is open, the Quantize page shows the card **Rented machines**:

- A machine counts as **gone** only when every machine number the run is known to have had is gone, and a complete list of the account has no machine with the run's label. Anything less is not "gone".
- The states are **Running**, **Still running after its run ended** (shown in red until vast.ai answers that the machine is gone), **Not known if it is gone** and **Not checked yet**.
- **Check again** asks vast.ai now. **Destroy it now** destroys a machine vast.ai still lists, after a confirmation. **I checked the vast.ai console** closes a record whose state is not known, when you looked and nothing of the run is there; the app looks again later and opens it again if the machine turns up.
- Machines with the label of this app that this copy has no record of are named under **Machines of another copy of the app?**, without a destroy button.
- A badge on **Quantize** in the side bar is red for machines that still run after their run ended, and yellow for rentals that are not known to be gone.

Windows is kept awake while a rental runs, and for the checks right after it.

- **Tested so far:** before 0.27.0, under WSL, two runs against the real vast.ai service with one model (Qwen-Image 2.1 Turbo on an RTX 5090).
- Renting on Windows (0.30.0) was tried twice against the real vast.ai service with one model (FLUX.2 Klein 4B). On an
  RTX 5070 Ti the whole measurement finished: 80 of 80 layers, with int8 and nvfp4 speed numbers, in about 6 minutes
  for $0.02 plus traffic. On a very slow RTX 5060 Ti machine, **Cancel** during an upload destroyed it in 14 seconds.
  Not tried with a real machine: uploading a large model, Verify, and Windows sleep, shutdown or sign-out during a rental.
- **Tested without money:** with a fake vast.ai and the real processes, 34 cases of cancelling, crashing and failing answers. A fake is not vast.ai.

</details>

### Favorite and ignored machines (0.16.0)

Mark a vast.ai machine as a favorite or ignore it. The lists are shared with every RulZ app that rents on vast.ai.

- **Ignored:** the engine never rents a machine on your ignored list.
- **Favorite:** the engine picks a favorite machine instead of the cheapest offer when the favorite costs at most 15% more per hour.
- **Mark a machine:** use **Favorite** or **Ignore this machine** on the checked offer or on a vast.ai run's details.
- **See and edit the lists:** Settings, **vast.ai machines**, lists both, with **Remove favorite** and **Un-ignore**.
- **What is marked:** the machine (vast.ai's machine id), not the single offer. A machine is on one list only.
- **Shared file:** the lists live in `%APPDATA%\RulZ AI Tools Suite\vast-machines.json`. If the file is there but cannot be read, the price check and the start are refused, because an ignored machine could be picked.

## Sweeps

Renders a merge at 2 to 8 settings side by side as a grid of sample pictures, without saving any model.

<details>
<summary>More details</summary>

The **Sweep** page renders the merge set up on the Merge page at 2 to 8 values of one setting (the columns) as a grid of
sample images. No model file is saved: each image builds the merge inside its own ComfyUI job. The rows are either
**prompts** (1 to 4, the same seed everywhere) or **seeds** (one prompt, 1 to 4 seeds, to see whether a difference holds
for other seeds). With a second setting each prompt or seed is a page of its own.

| Setting to vary | Mode on the Merge page |
| --- | --- |
| Ratio (share of A) | Weighted, or Per block for the blocks that have no value of their own |
| Block ratio (0.22.0) | Per block: the blocks you choose take the value, the others keep theirs |
| Multiplier | Add difference |
| Strength of one LoRA | Any mode with LoRAs, including Bake LoRAs |
| LoRA file (0.36.0) | Any mode: 2 to 8 LoRA files, one per column |
| Model file | None: 2 to 8 diffusion-model files, one per column, for example a model and its quantized copies |

- **Block ratio** shows what a group of blocks does. Choose blocks one by one, as a range or a whole group. It needs a
  model that fits one of ComfyUI's block merge nodes (Qwen-Image 2.1 does, FLUX.3 Klein does not); the page says when
  there is none.
- **Second setting (down)** (0.22.0) varies two settings at once: one across, one down. Both can be Block ratio, with
  different blocks. It does not work with Model file.
- **Big sweeps ask first:** above 64 images you see the number of images and, when an earlier sweep gives one, a time
  estimate. The most is 8 x 8 values on 4 pages (256 images).
- **Use both cards** (0.32.0) renders a sweep on two graphics cards at the same time. It is off until you turn it on;
  the app remembers your choice.
  - **It needs** the own server on one card, a second NVIDIA card and at least 2 prompts or 2 seeds. A sweep with one
    prompt or seed cannot be split: Start and Add to queue stay off with the reason until you turn the option off, and
    then it runs on one card.
  - **Split by row:** each prompt or seed is made whole on one card, so the images of a row always come from the same
    card. Two different cards can give slightly different images for the same settings; a split by column would mix that
    into the values you compare and into the SSIM and LPIPS scores.

    The page names both cards and says which prompts or seeds go to which. With an odd count, the extra one goes to the
    card with the newer GPU generation, else to the first card.
  - **The second server** is started by the app on the other card when the sweep starts, with its own folder
    (`<base folder>-2`), and stopped when the sweep ends. While it is still stopping, a new sweep cannot start.
    **Cancel** works while it starts. Its log is on the Sweep page and can still be read after it stopped.
  - **Memory:** both servers load models into the memory of the PC. The page shows what the second server may need and
    what is free. A warning needs its own tick (**I understand**) before Start or Add to queue works; a tick is dropped
    when the warning changes or goes away, or when you pick another card.
  - **Model A alone:** a tick, on by default, makes the extra image for each prompt or seed on the card that makes it.
    It is not offered for Model file sweeps and cannot be added later.
  - **Time:** both cards build every merge, so the time saved is less than half. The estimate counts the busiest card.
  - **Where you see it:** the Sweep page shows what each card does. The grid and Results say which card made
    each row, and History names the two cards. Reopen and Re-run from History keep the option on and check the cards again; ticks are not carried over.
  - **Older versions** do not list sweeps on two cards. A queue that holds a two-card sweep and is opened in an older
    version would run that sweep on one card.
- **Your own workflow renders the images.** Pick a ComfyUI workflow saved in API format (Workflow > Export (API)). The
  app replaces its model loader with the merge, writes your prompt into its positive prompt node and your seed into its
  seed inputs, and keeps the sampler, steps, size, text encoder, VAE and model patches. A diffusion-model merge needs a
  workflow with a UNETLoader, a checkpoint merge one with a CheckpointLoaderSimple.
- **Video workflows work too.** When a workflow has no image output, its video output (SaveVideo with CreateVideo,
  SaveWEBM, SaveAnimatedWEBP, SaveAnimatedPNG or VHS_VideoCombine) is used: the decoded frames are previewed as images
  instead of making the video. A grid cell shows the first frame; a sweep can keep the video too, see **Video clips**. This is how a
  MiniMax H3 video model is measured for quantization (since 0.11.2).
- **Video clips (0.37.0):** with **Keep video clips** on, a sweep of a video workflow also keeps an mp4 (H.264) next to each image.
  It is on by default for video workflows. A cell with a clip has a film mark; the clip plays in the full-size view, and
  the compare view plays two clips in step. Clips start without sound; turn it on when the workflow makes sound.
  - The first frame is still the image of the cell, for the grid, scores, stars and saving.
  - Clips need the app's own server and a ComfyUI with CreateVideo and SaveVideo. A clip can have at most 100 MB, and the
    clips of one sweep 2 GB; what does not fit is left out with a note. A clip that fails never costs the image.
  - An mp4 holds ComfyUI's own metadata, including your prompt. Keep that in mind when you share one.
- **Only what the image needs runs.** The app picks one image output (a SaveImage first) and leaves out everything that
  output does not need: other outputs and previews, comparers, and prompt generators such as LLM or vision-API nodes,
  because the sweep's prompt replaces their text. A model loader on a side branch (for example a SAM 3 mask loader) is
  left as it is.
- **Warnings** say what the app found and changed, for example where the prompt came from or that the workflow's own
  LoRA loaders are applied on top of the merge.
- Each sweep is kept (images, the workflow it used and its recipe) so you can open it again on the Results page.
  **Use this value** sets the Merge page to that column's value, keeping your output name; it is not offered for Model
  file sweeps. With two settings it is **Use this mix**, under each image, and sets both.
- An app older than 0.22.0 cannot show a sweep of two settings correctly, and stars you set there can be lost.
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
- The images run one at a time, column by column. **Cancel** removes only this sweep's job (on a server you share, a job
  that is already running finishes and its image is dropped).
- Speed on an RTX 4060 Ti, Krea 2 int8 at 1 megapixel and 8 steps: about 60 s for the first image with model loading,
  about 40 s for each of the others.
- Sweeps on two cards (0.32.0) have run on an RTX 4060 Ti and an RTX 5060 Ti in one PC: a merge of two Qwen-Image 2.1 int8
  models, 4 images at 512x512 in about 45 s, and about 12 s before it to start the second server. A second sweep was cancelled
  while both cards rendered. Not tried on real cards: **Model A alone** on two cards, sweeps of two settings, Model file
  sweeps, queued sweeps, and a second server that is lost during a sweep.
- Not tried with a real server or model yet (0.34.0): bringing over input files, the LoRA check of a sweep and its count of
  skipped weights, and staying awake during a sweep.
- Not tried with a real server, model or RulZ AI Trainer yet (0.37.0): likeness scores and video clips.
- Not tried with a real server or model yet (0.36.0): LoRA files as columns, Add to this sweep, and block strengths with real
  LoRAs.
- Not tried with a real server or model yet (0.35.0): finishing missing images, Zoom in, Try this LoRA, and Blind pick on a
  real sweep.

![The Sweep page with seed rows (made-up files, drawn sample images)](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-model-merger/docs/screenshots/09-sweep-seeds-dark.png)

</details>

## Queue

Runs merges, extracts, LoRA merges, quantize runs and sweeps one after another, unattended (0.25.0).

<details>
<summary>More details</summary>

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
  you added the job, the queue pauses and the job keeps waiting.
- **Jobs you start by hand go first:** the queue waits until they are done.
- **Memory:** before each job the app asks its own ComfyUI server to unload its models, when nothing runs on it. It never does
  that on a server it did not start.
- **After closing the app** the job that was running is marked **Interrupted**, and the queue waits for you to start it.
- **Not in the queue:** measuring, verifying and vast.ai rentals, because they can need your OK for that run; scores and
  comparing two models.
- **Not tested yet:** queued sweeps, quantize runs, mix builds and bakes have only been tried in automatic tests.

</details>

## Results

A close look at any finished sweep or verification: full-size pictures, arrow keys to compare, and **Save this mix**.

<details>
<summary>More details</summary>

The **Results** page shows any finished sweep or verification for a close look. A **Model file** sweep points the
workflow's own Load Diffusion Model node at each file, so a model and its quantized copies can be compared image by
image; it uses no merge, so **Save this mix** is not offered for it.

- **Full size:** click a cell. Arrow keys move along the row and the column, Esc closes.
- **Compare two cells:** pick them with their **A/B** button (or Ctrl+click). **Flip** shows one at a time and swaps on
  Space or a click; **Side by side** shows both: Ctrl and the mouse wheel zoom, dragging pans, and both pictures move together.
- **Stars** mark the cells you like and are saved with the sweep; **Starred only** shows just those.
- **Pages:** a sweep of two settings shows one prompt or seed at a time, with a page switch above the grid.
- **Compare with** (0.23.0) scores every image of a sweep against one reference, so you can see where a change starts.
  Pick one of the columns, or **Model A alone**. Under each image you then see **SSIM** (1.0 means identical, lower means
  more different) and **LPIPS** (0 means identical, higher means more different), and **Score by value** below the grid
  draws one small chart per row.
  - Scoring runs on the CPU and takes 45 to 60 seconds for 9 images of 768 x 768. The scores are saved with the sweep.
  - **Model A alone** is model A without the merge and its LoRAs; LoRAs inside your workflow stay on. It is rendered on
    the connected ComfyUI server, one image per prompt or seed, only when you click. Model file sweeps do not have it.
  - With int8 files even a mix of 100% model A scores a little under 1.0, because ComfyUI rounds the weights of a merged
    model again.
  - Without the `lpips` package or its weights you get SSIM only, and the page says what is missing. **Install lpips**
    installs the package into the app's own folder; its weights download the first time it is used.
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
  labelled PNG of the grid, or of the page shown; **Save image** in the full-size view saves one cell.

![Results with two cells side by side (made-up files, drawn sample images)](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-model-merger/docs/screenshots/10-results-dark.png)

</details>

## History

Every merge, bake, combine, LoRA merge, LoRA extract, quantize run, measurement, verification and sweep, newest first. Reopen or re-run them; **Re-run** does not start a rented measurement again.

<details>
<summary>More details</summary>

The **History** page lists every merge, bake, combine, LoRA merge, extract, quantize run, measurement, verification and sweep, newest first, and keeps them after the app closes (besides the sweeps, the newest 500).
Filter by kind or search by name.

- **Reopen** fills the entry's page with its recipe; for a sweep it also sets the Merge page to the sweep's merge and
  loads its workflow again.
- **Re-run** reopens the entry and starts it with the same checks as that page's start button; if a check fails, or you
  change the recipe while it checks, it stops and says why.
- **Remove from history** forgets an entry that is not a sweep (the saved file stays). **Delete grid** moves a sweep's folder to the
  Recycle Bin.

![The History page (made-up files)](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-model-merger/docs/screenshots/12-history-dark.png)

</details>

## Good to know

Notes on the app's own server: GPU numbers, custom node packs, memory, extra options and how it stops.

<details>
<summary>More details</summary>

- **GPU numbers** are the ones `nvidia-smi` shows. The app starts its server with `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so the
  number means the same card. A GPU that another ComfyUI server already uses is marked **In use by :port**; starting a
  second server on it can run out of memory and slow its renders down.
- **Node packs:** the own server loads none by default. Turn on **Load my custom nodes** for models whose loaders come
  from a node pack.
- **Memory:** a second ComfyUI that loads large models can use up the memory of your PC. The
  app asks you to confirm when free memory is below the minimum you set (24 GiB by default). The app's own CPU scripts
  (LoRA tools, extract, compare, scores) run with a memory cap, so they fail cleanly instead of freezing Windows.
- **Extra options** may not repeat the flags the app sets itself (port, listen, base or models folder, GPU, CPU).
- **How it runs:** your ComfyUI's `main.py` is started with `--base-directory`, `--models-directory`, `--port`,
  `--listen 127.0.0.1` and `--cuda-device` or `--cpu`, by the venv Python of your Windows ComfyUI; the app writes the
  process number and start time to `server.json` in the base folder. If the app was closed without stopping its server,
  the next start finds the old server by that file and stops it first.
- **Stopping:** the app sends Ctrl+C, then forces the server to stop after the wait you set. If the app is closed or
  killed, even from Task Manager, Windows ends its ComfyUI and every script it started. It only ever stops processes it
  started itself, recognised by their start time, never one you started yourself.

</details>

## Requirements

- Windows 10 or 11 with a Windows ComfyUI install that has its venv. No WSL is needed. The app does not install ComfyUI.
- The NVIDIA driver on Windows (for `nvidia-smi`) to run the server on a GPU.
- The LPIPS score needs the `lpips` package: the **Install lpips** button puts it into the app's own folder (never into
  your ComfyUI venv) and needs internet once. Its weights (about 233 MB) download the first time LPIPS is used.
- Quantize uses your ComfyUI's Python (torch, safetensors and psutil must work; the Engine card checks them). Verify
  needs the app's base folder on the same drive as the models folder (NTFS). No ComfyUI server has to run.
- For rented GPUs: Windows' own OpenSSH Client (Windows Settings, System, Optional features: `ssh`, `scp` and
  `ssh-keygen`), the `requests` package in your ComfyUI Python, a vast.ai API key and the app's SSH key on your vast.ai
  account. The check before a rental says what is missing.

## Recent versions

- **0.38.5:** **Small fixes to the screens.** The warnings before a merge no longer contradict each other when the two
  models have different formats. The report says which speed numbers it has. The note about the memory guard is no longer
  always yellow, and the note about old rentals started from WSL is not shown on a new install. **Save this mix** no
  longer wraps, and **History** says that it also lists measuring and verifying.
- **0.38.4:** The quantize engine is now Model Quantization Optimizer 0.8.0. On a rented GPU the log says what the
  machine is doing, how far uploads and copies are, and warns when the upload and the run may not fit your caps.

  For workflows that make images, the estimate of **Check price** goes by the size of the model when it is known, which
  is usually lower than before; the time to upload files from this PC is not in it. Measuring and building on this PC
  give the same results as before.
- **0.38.3:** On the Queue page the keyboard focus is no longer lost after **Start queue**, **Keep going**, **Pause after this
  job** or **Clear finished**. Results says on screen why **Render again** is off.
- **0.38.2:** Fixes from an audit of the screens. A running job no longer shows 100% before it is done, and an empty
  form no longer opens with red error text. Results says on screen why a button is off. The keyboard focus stays in the
  list after you move or remove a queue, history or LoRA row, and each page opens at the top.

  Screen readers hear which model is picked and what each list button acts on. Green text in the light theme and red
  buttons under the mouse in the dark theme are easier to read.

<details>
<summary>Versions 0.31.0 to 0.38.1</summary>

- **0.38.1:** The quantize engine is now Model Quantization Optimizer 0.7.2. It accepts a model or file address with spaces,
  a line end or quotes around it, as left by a copy and paste. Measuring and building are unchanged.
- **0.38.0:** Quantize has a third format, **w6a8** (6 bits per weight): about 39% of bf16, close to int8 in quality. Use it
  for a quick quantize, on a rented GPU, or in a mix with int8 and nvfp4. Measure a model again to get its w6a8 numbers.
  w6a8 files are recognised as model A or B. The engine is Model Quantization Optimizer 0.6.0. Tested on an RTX PRO 6000
  with FLUX.2 Klein 4B in the Optimizer; not yet on RTX 20 to 50-series cards.
- **0.37.7:** The quantize engine has the fixes of Model Quantization Optimizer 0.5.1: recipes on vast.ai, and the original model is
  never overwritten.
- **0.37.6:** LPIPS scores work again with torch 2.16. That torch refuses the older format of the LPIPS weights file, so
  the scores of a sweep and Verify in Quantize gave SSIM only. The engine is now Model Quantization Optimizer 0.5.0. Its new
  removal of transformer blocks has no screen in this app.
- **0.37.5:** Quantize measures the layers with nvfp4 in less time, most of all for models with large layers and with many
  prompts: the weights of a layer go to the graphics card once and not again for every model call. The scores are exactly
  the same. The engine is now Model Quantization Optimizer 0.4.8.
- **0.37.4:** Speed fixes from an audit. Scoring a sweep computes the reference picture once and not again for every
  picture: 11.6 s instead of 15.7 s of processor time for 8 pictures (measured on a Linux server's processor), with the
  same scores. Compare models spreads its sums better over the processor's cores.

  A measurement and the next build or verification share the checksum of the model, so a large model is read in full
  once instead of twice. The all-int8 reference of a verification copies the layers the quantized file already has. The
  engine is now Model Quantization Optimizer 0.4.7.
- **0.37.3:** Fixes from an audit of the screens. Closing a window, the full size view or Blind pick puts the keyboard back where
  you were. When you compare two cells, Space also flips them after you clicked the picture. Screen readers name the
  fields of the own server, the seeds, and the number boxes beside the sliders.
- **0.37.1:** Fixes from an audit. When the app or the PC stops during a job, the unfinished files of that job no longer
  stay on the drive: the next start removes them. A finished model that was not moved yet is kept, and the job says where it
  is. The weight and strength fields always show the value that is used.
- **0.37.0:** Likeness scores and video clips.
  - **Likeness** on the Results page scores how much each image of a sweep looks like a person, against photos you choose. It
    uses RulZ AI Trainer 4.117.0 or newer and runs on the processor.
  - **Keep video clips:** a sweep of a video workflow keeps an mp4 next to each image, to play in the full-size and compare
    views. It is on by default for video workflows and needs the app's own server.
- **0.36.0:** Compare LoRA files, add to a sweep, and LoRA strength per block.
  - **LoRA file** is a new setting of a sweep: 2 to 8 files side by side, for example the epochs of one LoRA. Older versions do
    not list these sweeps.
  - **Add to this sweep** makes a new sweep with more values, files, prompts or seeds, and copies the images that exist already.
  - **Block strengths** set how much each block of a LoRA counts in a LoRA merge. Older versions ignore them.
  - **Block table** shows the size of each LoRA per block and how much two LoRAs overlap.
  - **Change:** layers that a LoRA with weight 0 would have added no longer count as fully kept, so the "kept on average" of
    such a shrink can be lower than before. The saved file is the same.
  - **Fix:** the check after an exact merge of rank-1 LoRAs could call a good file wrong.
  - **Fix:** a sweep of a LoRA's strength stays with that LoRA when you reorder the LoRAs on the Merge page.
- **0.35.0:** More to do with a sweep.
  - **Test sets** remember a workflow with its prompts or seeds on the Sweep page.
  - **Try this LoRA** sets up a strength sweep for a LoRA you just merged or extracted.
  - **Blind pick** compares images without showing their settings, and ranks the settings.
  - **Finish missing images** completes a cancelled or failed sweep without making the finished images again.
  - **Zoom in** starts a new sweep with finer values around a cell you like.
  - **Fix:** the saved record of a sweep is better protected against a power cut while it is written.
- **0.34.0:** Safer sweeps, and sweeps that can run overnight.
  - **Input files:** a sweep on the own server brings over the images, videos and audio the workflow loads from your ComfyUI
    folder, so image-edit workflows work. **Model A alone** does the same.
  - **LoRA check:** a sweep refuses a LoRA that does not fit model A, and warns about one that fits partly or that ComfyUI
    did not load completely.
  - **Overnight:** Windows stays awake while a sweep, the queue or scoring runs, and the launcher gets a note when a sweep ends.
  - **Fixes:** a merge of fine-tunes no longer keeps the recipe of an earlier merge from its base model in the file, and
    **Try again** works for a queued job the app could not read after an earlier start. GLoRA files are no longer refused as
    having no layers.
- **0.33.1:** Fixes from an audit.
  - **Rentals:** a rented machine that dies during a measurement is given up and destroyed (within minutes when vast.ai says it
    stopped, after about 30 minutes when it only does not answer), not at the time or spend cap. A model file whose download stopped early is refused before anything is built, uploaded or rented.
  - **Cancel:** cancelling a merge no longer ends it as failed with "Interrupted", which also stopped the queue.
  - **Sweeps:** one lost answer of the server no longer ends the sweep. A sweep whose folder you deleted yourself can be
    removed from the list.
  - **Keys:** a damaged key file no longer blocks the keys. Save the key again; the damaged file is kept.
  - **Messages:** History says when its file cannot be read, **Install LPIPS** shows how it ended after you left the page,
    Add difference refuses the same file as B and C, and starting the app while it is still closing says so.
  - The engine is now Model Quantization Optimizer 0.4.4.
- **0.33.0:** Before a quick quantize, mix build, measurement or verification on this PC, the app asks its own idle ComfyUI
  server to unload its models, as the queue already did. That frees the graphics memory and RAM of its last job.
- **0.32.3:** Uses less memory, with the same results. In tests, an exact LoRA merge needed about 15 % less memory at its
  peak, and about 30 % less when it saves as fp32, because the check after saving no longer loads the whole file.
  Extracting a LoRA from quantized models needs less memory for each layer. **Save grid image** frees its drawing sooner,
  and the pictures of a verification are read a few at a time.
- **0.32.2:** The setup no longer crashes now and then right after its start, before it installed anything. The app itself
  works as before.
- **0.32.1:** Speed fixes from a second audit. Shrinking LoRAs and the rank table took about 60 % less time in tests on
  a 4-thread processor: they use up to half of the processor's threads (at most 8) and need somewhat more memory. fp16
  and bf16 files stay the same; an fp32 result can differ in the last digits.

  Combine fine-tunes is up to a third faster on models with many small layers, and the app's own check after it takes a
  little over half the time. The SSIM step of sweep scores takes about a fifth of the time or less. The Quantize page no
  longer asks ComfyUI's Python again each time it opens (**Check** always does), and reads a model file without loading
  torch.

  An unchanged model keeps its checksum for the next build or verification until the app is closed, so damage on the
  disk that changes no file time in between is not noticed then. **Save grid image** no longer freezes the window, and a
  long History opens faster.
- **0.32.0:** The Sweep page has **Use both cards**: a sweep is split by prompt or seed over two NVIDIA cards, with a second
  server of the app on the other card. The grid and Results say which card made each row, and History names the two cards. See Sweeps.
- **0.31.1:** Speed fixes from an audit. Merging fp16 LoRAs took about a ninth of the time in tests, and reducing the
  rank and the rank table about half, with the same result files. Compare models, Combine fine-tunes and the move of a
  finished model to another drive need less processor time.

  Browsing many large sweeps no longer fills the memory: images are kept up to about 400 MB, or what is on screen when
  that is more. The Measure form reads an unchanged model file once instead of at every edit, and for vast.ai it loads
  your custom nodes at most once a minute; the **Check** button, the price check and the start always read them again.
  Builds and verifications no longer read the whole model a second time before they begin.
- **0.31.0:** Fixes from an audit. A merge ends as failed when its ComfyUI stops, instead of blocking every later merge.
  Anima Base files (`net.` names) and LoRAs with diffusers block names (SD 1.5) can be merged and baked, and so can two
  models that both mix int8 and nvfp4.

  **Reopen** of a per-block merge keeps untouched blocks on the share of A. Sweeps write the prompt into the positive
  node when ControlNet or inpaint nodes sit in between, work with model files in sub-folders, and no longer give up on a
  server that is only busy.

  Measure and Verify load exactly the file you chose when another one has the same name, use your seeds and steps when
  the workflow links them, and work with Flux and SD3 text nodes. Quantize refuses files with diffusers layer names,
  which came out broken before.

  Compare models no longer shows plain bf16 or fp8 rounding as a change. The engine is now Model Quantization Optimizer
  0.4.3.

</details>

<details>
<summary>Older versions</summary>

- **0.30.0:** Measuring on a GPU rented on vast.ai works again, now on Windows (OpenSSH of Windows, the app's own SSH
  key). A record is written before anything is rented, and a new **Rented machines** card on the Quantize page, a badge
  in the side bar and checks after each run, at app start and when Windows wakes up show any machine that is not known
  to be gone, with **Destroy it now**.

  A process that outlives the app and a small hidden program on the PC destroy the machine after a crash, and Windows
  stays awake during a rental. Nothing can promise this in every case: see Rented GPUs.
- **0.29.0:** Quantize works again, now on Windows without WSL. It runs with ComfyUI's Python in its own process: quick
  quantize and mix builds on the CPU, measure and verify on the CPU or a GPU you pick. A memory guard stops a run before
  the PC runs out of memory, and a GPU run refuses the card your ComfyUI server on port 8188 uses.

  Finished files go to `models/diffusion_models/quantized/` and never overwrite one. The engine is now Model
  Quantization Optimizer 0.2.0, which works with ComfyUI's December 2026 workflow runner. vast.ai rentals were off in
  this version and came back in 0.30.0.
- **0.28.0:** **Combine fine-tunes** on the Merge page merges two to five fine-tunes of one base model with TIES or DARE into
  one full model, on the CPU in its own process. The app reads the saved file back and checks some layers again bit for bit.
  Layers that hold no numbers in a fine-tune count as no change for it. Results go into `merged/` and never overwrite a
  file. It works with the queue and History.
- **0.27.0:** The app runs on plain Windows now: WSL is no longer needed. It starts ComfyUI from your Windows ComfyUI
  folder (default `C:\ai\ComfyUI`) with its venv Python, and the **WSL distro** setting is gone. Settings from an older
  version are converted once on the first start (the old file is kept as `settings.json.wsl.bak`); waiting queue jobs
  get the Windows folders and a note, and a waiting Quantize job becomes an error.

  If the app is closed or killed, its ComfyUI and every script it started end with it. Merges, LoRA tools, extract,
  compare, scores and the queue run on Windows. Quantize (also on vast.ai) and its Measure and Verify runs are not in
  this version: they still need WSL and come back later.
- **0.26.0:** Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets
  `RULZ_BACKGROUND=1`, and the window then opens minimized on the taskbar without taking the keyboard focus. Started the
  usual way, nothing changes.
- **0.25.0:** **Add to queue** for merges, bakes, extracts, LoRA merges, quantize runs, mix builds and sweeps, and a Queue
  page that runs the jobs one after another.
- **0.24.0:** **Compare models** on the Merge page shows block by block where two models differ, and can turn that into
  per-block ratios or a sweep.
- **0.23.0:** **Compare with** on the Results page scores every image of a sweep against one column or against model A
  alone (SSIM and LPIPS), with small charts that show where a change starts.
- **0.22.0:** Sweeps of chosen blocks (**Block ratio**) and of two settings at once, one across and one down, with a page
  per prompt or seed. Sweeps above 64 images ask first. The Merge page checks the files again when the server connects
  or changes.
- **0.21.0:** **Extract a LoRA** on the Merge page saves what one model changed from another as a LoRA. The check before a
  bake no longer says a LoRA with Flux norm weights fits only part of the model.
- **0.20.1:** Flux-type models (for example FLUX.3 Klein): a good merge is no longer reported as "86 keys missing, 86
  keys extra", and a file the app merged is no longer refused as a "different model type" when you merge it with an
  original of the same model.
- **0.20.0:** The launcher (1.43.0 or newer) tells you when a merge, LoRA merge, quantize, measuring run or check has
  finished or failed. Cancelled jobs are not reported. See [Job notifications](Settings-and-Launcher-Updates#job-notifications).
- **0.19.0:** Uses the keys saved on this PC (for example in the launcher's Settings, under **Keys**) or set as
  environment variables when the app has none of its own; a key saved in the app still wins, and **Cloud keys** shows
  where each one comes from.

  The confirm before a token goes to a rented machine says when it is the shared one, and asks again if the source
  changes. A key typed into a source path is refused, and renting no longer needs Windows encryption when the keys come
  from the environment or the files.
- **0.18.0:** Shrink a single LoRA to a smaller rank, with a rank table that shows how much each rank keeps before you
  save. OFT and BOFT files are recognised in the bake check and can be baked; the Trainer's combined OFT + LoRA + LoKr
  files get a clear reason why they cannot.

  The shrink math is more exact: the old method could lose parts of LoRAs with badly balanced factors (in the worst case
  writing an empty layer while reporting 100% kept); ordinary LoRAs give the same results as before.
- **0.17.2:** The shared vast.ai machine lists (favorite and ignored machines) are safer when several RulZ apps save
  at once: an app that finds an old, abandoned lock no longer removes a lock another app has just taken, so a
  starred or ignored machine is not lost.
- **0.17.1:** Open items from the audit, and fixes from its reviews. Quantization mix edits not yet saved when you close
  the window, reload it (Ctrl+R) or quit are saved, and quitting waits for a save still being written; a save that fails
  shows an error box.

  Two moves of models with the same name from different folders no longer share a part file, and models with very long
  names move to another drive. Quitting during a LoRA merge can no longer hang. Grid exports fetch at most four images
  at a time.

  A grid cell whose ComfyUI history could not be read says so. Favourites clicked quickly in a grid from an earlier
  session are saved in the order clicked.
- **0.17.0:** Fixes from an audit. A move to another drive copies to a hidden part file and renames it only when
  complete, so a stopped move never leaves a cut-off model file under the real name; the original stays until the copy
  is checked.

  A vast.ai rental check that could not finish counts as "not confirmed gone". Quitting the app stops a running LoRA
  merge cleanly. A model or LoRA added to the server in the last minute is found without a restart, and **Refresh
  models** reloads the lists by hand.

  Grids survive a single failed image fetch, and a cancel marks the running cell as cancelled. Edited quantization mixes
  are no longer lost when a save fails. Keyboard use is better: visible focus rings, arrow keys in option groups, Esc
  closes the model list.
- **0.16.0:** Favorite and ignored vast.ai machines: a rental never uses an ignored machine, and a favorite is picked
  over the cheapest offer when it costs at most 15% more per hour. The lists are shared with the other RulZ apps that
  rent on vast.ai.
- **0.15.0:** Hugging Face and Civitai sources are looked up before renting, so a mistyped path stops the run
  before any money is spent. Download errors on the rental name the file and the reason.
- **0.14.4:** The custom node pack check works when ComfyUI-Manager is installed. Since 0.14.3 its late log
  lines broke the check ("printed no valid JSON").
- **0.14.3:** Node packs that expect ComfyUI's web server (route, preview or progress calls) load and run in a
  measure: some packs failed to load, and a preview call could stop calibration.
- **0.14.2:** Files sent to a rented machine whose names have spaces, quotes or other special characters are
  uploaded safely.
- **0.14.1:** On vast.ai, model files uploaded from this PC keep their names (a LoRA was seen on the rented
  machine under a number, so the workflow could not find it). Measures skip KJNodes' Model Preview Override, which only
  changes the live preview. A failed workflow check names the node and the file that is missing.
- **0.14.0:** For a vast.ai measure, the other model files the workflow loads are listed as soon as the workflow
  is loaded, before the model's remote source is filled in (they used to appear only after it). The node packs to send
  are a tick box now: it lists each pack's files, size and files changed since its last commit, and a changed list needs
  a new tick. The check for keys and passwords also covers Python and text files and example files.
- **0.13.0:** A measure on vast.ai takes the workflow's custom node packs along.
  - Before renting, the app finds the packs the workflow uses in your ComfyUI and lists them with their sizes; only each
    pack's own files are sent (its git-tracked files or its registry file list), a pack with a key, token or password in
    a config file is refused, and the rented machine installs them and checks the workflow before it downloads the
    model.
  - Workflow input files must sit inside their ComfyUI folder (a symlink out of it is not sent).
- **0.12.0:** Images, videos and audio a workflow loads (LoadImage and similar nodes) are found in ComfyUI's input
  folder, checked and sent with a measure or verification, also to a rented vast.ai machine, so reference-image
  workflows can be measured there.
- **0.11.3:** A measure that stops at a node from a node pack now names the node and the **Load my custom nodes**
  switch on the Server page. Select Model, CLIP and VAE Device nodes are bypassed in a measure, which runs on the
  device picked in the app.
- **0.11.2:** Video workflows are accepted for grids and for measuring: a workflow that ends in SaveVideo (for
  example a MiniMax H3 video workflow) was refused with "no SaveImage or PreviewImage node".
- **0.11.1:** Sending the Hugging Face and Civitai tokens to a rented machine is now off by default, as described (0.11.0
  had it on). The first real vast.ai runs are described: an RTX 5090 measured Qwen-Image 2.1 Turbo in 10 minutes for
  $0.12.
- **0.11.0:** Measure on a GPU rented on vast.ai: cloud keys stored encrypted in Settings (or imported from a .env
  file), the app's own SSH key, a price check before renting, a spend cap you tick for each rental, remote model
  sources (Hugging Face, Civitai), optional builds and Hugging Face bucket uploads on the rental, and a check that the
  machine was destroyed, repeated at every app start. Not yet run against the real vast.ai service.
- **0.10.0:** Verify on the Quantize page: render the original, an all-int8 reference and a quantized file with your
  workflow and compare them (SSIM, LPIPS after **Install lpips**, step time, VRAM), with the images on the Results page.
  The Sweep page can put model files in its columns.
- **0.9.0:** Measure and Mixes on the Quantize page: measure each layer's int8 and nvfp4 error and speed with your own
  workflow, pick a mix of formats for an error budget or a file size with a heatmap of every layer, save mixes, export
  recipes and build them into model files. Measurements and mix builds are on the History page.
- **0.8.0:** Quantize page: a quick int8 or nvfp4 copy of a diffusion model, built on the CPU with the bundled Model
  Quantization Optimizer engine, checked before building and moved into `diffusion_models/quantized/` without
  overwriting. **Quantize this** on finished merges, and quantize runs on the History page.
- **0.7.0:** Fixes from an audit. Re-running the same merge on the same server now saves a file again (ComfyUI no longer
  serves it from its cache). Stop or quitting while the server's start checks run now really stops the start. The server
  writes its own `rulz_extra_model_paths.yaml` instead of overwriting `extra_model_paths.yaml` in the base folder.

  Cancel no longer reports success while a merge or sweep is still waiting in the queue. Merging models stored in
  different formats (packed 4-bit against bf16 or int8) is no longer blocked by their scale data. LoRA merges refuse
  files with weights outside an up/down pair instead of dropping them, and an unreadable settings file is no longer
  replaced by defaults.
- **0.6.0:** Sweep, Results and History pages: seed rows, a full-size and A/B viewer with synced zoom, stars,
  and a history of every merge and sweep with Reopen and Re-run.
- **0.5.0:** Sample grids: render a merge at 2 to 8 values of the ratio, multiplier or one LoRA's strength for 1 to 4
  prompts, with your own ComfyUI workflow and no model saved.
- **0.4.0:** Merge LoRAs with LoRAs: two to ten LoRAs into one, exact or shrunk to a smaller rank, computed
  by the app on the CPU, with checks before merging and after saving.
- **0.3.0:** Bake LoRAs: up to 10 LoRAs into a model or on top of a merge, fit check before and skipped-weight
  check after the bake.
- **0.2.0:** the Merge page: weighted, add-difference and per-block merges of diffusion models and checkpoints,
  header checks before merging, recipe saved with the file, move into models without overwriting.
- **0.1.0:** first version: own ComfyUI server in WSL or a running server by URL, checks before starting, GPU picker,
  live log, server capabilities, dark and light theme.

</details>

[README (full reference)](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/rulz-model-merger/README.md#readme)
