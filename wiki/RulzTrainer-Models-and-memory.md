# Models and memory

Where the trainer gets each model, and how to make a big model fit a 12–16 GB card or use two GPUs. Each section starts with the short version; click a box for the rest.

## Where the models come from

Each model is downloaded from Hugging Face on its first run (mostly ComfyUI's single files) and reused after that. A table lists every model's files and sizes.

<details><summary>Which files, which formats, and the size table</summary>

By default (`model_source: files`) the model you pick is downloaded as ComfyUI's **single safetensors files** from
Comfy-Org's Hugging Face repackages on the first run, and reused after that.

- **Gated models:** none of Comfy-Org's repos is gated. These are, so accept the license on the model page once:
  - FLUX 3 Klein (Black Forest Labs' own repo)
  - FLUX.2 Klein 9B's diffusion model; its text encoder and VAE are not
  - Ideogram 4.6's diffusion model
  - LTX-2.5 (a diffusers folder)
- **Formats:** you choose the format of the diffusion model and the text encoder separately. **int8 ConvRot** is the
  default (about half of bf16, trains as fast, under 1% error). Some models start from another file, which the Trainer
  quantizes as it loads:
  - fp8: FLUX.2 Klein 9B and Wan 2.2 A14B
  - bf16: FLUX.2 Klein 4B, Z-Image, Anima, Wan 2.2 TI2V-5B and LTX-2.3

![The Train tab's Model section: single files or a diffusers folder, the download formats and the file fields](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulzTrainer/docs/screenshots/01-train-dark.png)

| Model | Repo | Diffusion model | Text encoder |
|---|---|---|---|
| MOSS-Image Base / SFT | Comfy-Org/MOSS-Image | int8 5.4 GB, bf16 10.2 GB | Qwen3.5-9B int8 9.8 GB, bf16 19.3 GB |
| Krea 2 Raw / Turbo | Comfy-Org/Krea-2 | int8 13.5 GB, fp8 13.1 GB, bf16 26.3 GB | Qwen3-VL-4B int8 4.9 GB, bf16 8.9 GB |
| FIBO 2.0 dev / Edit Turbo | Comfy-Org/Fibo-2.0 | int8 8.4 GB, bf16 16.5 GB | Qwen3-VL-4B (Krea 2's file) |
| Qwen-Image 2.1 / Turbo | Comfy-Org/Qwen-Image-2.1 | int8 7.3 GB, bf16 14.2 GB | Qwen3-VL-8B int8 9.4 GB, bf16 17.5 GB |
| FLUX 3 Klein Base / distilled | black-forest-labs/flux-3-image-klein-comfy (gated) | int8 5.8 GB, nvfp4 5.3 GB, bf16 11.1 GB | Qwen3-VL-4B int8 4.9 GB |
| FLUX.2 Klein 9B Base / distilled | black-forest-labs/FLUX.2-klein-base-9b-fp8, FLUX.2-klein-9b-fp8 (gated); text encoder from Comfy-Org/Flux-2-Klein-9B | fp8 8.9 GB, bf16 16.9 GB (no int8 release; *auto* quantizes on load: nvfp4 below 18 GB, int8 from 18 GB, bf16 from 30 GB) | Qwen3-8B fp8 or bf16 |
| FLUX.2 Klein 4B Base / distilled | Comfy-Org/Flux-2-Klein-4B (not gated) | bf16 7.75 GB (*auto* quantizes on load: nvfp4 below 10 GB, int8 from 10 GB, bf16 from 20 GB; estimates, not measured) | Qwen3-4B bf16 8.0 GB |
| Z-Image Base / Turbo | Comfy-Org/z_image, Comfy-Org/z_image_turbo (not gated) | bf16 12.3 GB, int8_convrot 6.2 GB, nvfp4 (Turbo only); *auto* quantizes on load: nvfp4 below 10 GB, int8 from 10 GB, bf16 from 22 GB (estimates from Fizgig's measured peaks) | Qwen3-4B bf16 8.0 GB, FLUX.1 VAE |
| Ideogram 4 | Comfy-Org/Ideogram-4 | int8 9.6 GB, fp8 9.3 GB, nvfp4 5.5 GB (no bf16 release) | Qwen3-VL-8B (Qwen-Image 2.1's file) |
| Ideogram 4.6 | ideogram-ai/Ideogram-4.6-dev-Comfy (gated) | int8 9.59 GB, bf16 18.56 GB (nvfp4 made by the Trainer) | Qwen3-VL-8B (Qwen-Image 2.1's file) |
| Ostris MGIT (since 4.122.0) | ostris/ostris_mgit_preview (Apache 2.0, not gated) | one bf16 file of 17 GB, quantized as it loads; a 1 MP step peaked at 19.2 GB in bf16, 12.2 GB in int8 and 9.2 GB in nvfp4 | inside the same file, with the image tokenizer |
| MiniMax H3 FL2VA | Comfy-Org/MiniMax-H3 | pruned int8 21.0 GB, pruned bf16 40.2 GB | Qwen3-VL-32B int8 27.1 GB, NVFP4 15.7 GB (the 15.7 GB w4a8 file loads if you set it yourself, at int8's memory) |
| P-H3-Image | PrunaAI/P-H3-Image-Comfy | int8 21.2 GB, bf16 40.5 GB (both pruned; the w4a8 file loads if you set it yourself, untried) | Qwen3-VL-4B with its text connector, int8 5.1 GB, bf16 9.1 GB |
| MiniMax-H3-Image | Comfy-Org/MiniMax-H3-Image | int8 21.0 GB, bf16 40.2 GB, w4a8 12.5 GB (all pruned; the 4-bit w4a8 file is a smaller download that takes int8's memory once loaded) | MiniMax H3's Qwen3-VL-32B files, from Comfy-Org/MiniMax-H3 (the same files: an H3 download is used again) |
| PAN 2 | IFM/PAN2 (the diffusers folder, 81 GB, `model_source: hf`). No single files are published: `scripts/pan2/convert_pan2.py` makes them | nvfp4 16.6 GB, int8 29.4 GB (42.7 GB as the file that keeps the norm layers in fp32; the converter makes both), bf16 58 GB; the folder is quantized as it loads, one shard at a time | Qwen3.5-9B without its last two layers: int8 9.0 GB, nvfp4 4.9 GB, bf16 15 GB in the folder |
| Wan 2.2 TI2V-5B (since 4.25.0) | Comfy-Org/Wan_2.2_ComfyUI_Repackaged (`split_files/`), or the diffusers folder Wan-AI/Wan2.2-TI2V-5B-Diffusers (`model_source: hf`); not gated | fp16 10.0 GB; *auto* quantizes on load: bf16 from 20 GB, int8 from 10 GB, else nvfp4 (about 10, 5 and 3 GB; estimates, not measured) | UMT5-XXL: fp16 11.4 GB, fp8 6.7 GB, int8 5.7 GB (used only while captions are cached); Wan 2.2 VAE 1.4 GB, the same VAE as PAN 2 |
| Wan 2.2 T2V-A14B / I2V-A14B (since 4.27.0) | Comfy-Org/Wan_2.2_ComfyUI_Repackaged (`split_files/`): `wan2.2_{t2v,i2v}_{high,low}_noise_14B_{fp8_scaled,fp16}` (both experts, or neither), or the diffusers folders Wan-AI/Wan2.2-T2V-A14B-Diffusers and Wan2.2-I2V-A14B-Diffusers (`model_source: hf`; fp32 on disk, about 57 GB per expert); not gated | per expert: fp8_scaled 14.3 GB, fp16 28.6 GB; only one expert is on the GPU at a time (the other waits in system RAM, about 15 GB at int8); *auto* quantizes on load: bf16 from 40 GB, int8 from 20 GB, else nvfp4 (about 28.6, 14.3 and 8 GB; estimates, not measured) | UMT5-XXL as Wan 2.2 TI2V-5B (used only while captions are cached); the Wan 2.1 VAE, 254 MB (not the 5B's) |
| Anima (since 4.45.0) | circlestone-labs/Anima (`split_files/`: anima-base-v1.0, anima-turbo-v1.2 for previews); Anima 2.9B from Gazingstars123/Anima-2.9B (40 blocks, uses Anima's text encoder and VAE); not gated; **non-commercial licence** | bf16 about 4.2 GB (2.9B: 5.6 GB); fp8 files are refused; *auto* quantizes on load: bf16 from 12 GB, int8 from 8 GB, else nvfp4. Fizgig's measured peaks for a rank-16 LoRA at 1 MP: 8.9 / 7.3 / 6.6 GB (bf16 / int8 / 4-bit) | Qwen3 0.6B, run in fp32 (used only while captions are cached) with the LLM adapter from the DiT file; the Qwen-Image VAE (the same as Krea 2's, so latent caches are shared) |
| LTX-2.3 (since 4.26.0) | Lightricks/LTX-2.3 `ltx-2.3-22b-dev` all-in-one file (46.1 GB bf16, with the video and audio VAEs and the vocoder) or Lightricks/LTX-2.3-fp8 (29.1 GB); text encoder from Comfy-Org/ltx-2; single files only, not gated; the nvfp4 file is refused; the model path is one of these two repos, anything else is an error (your own file goes in the diffusion model file; with the Hugging Face source the model path may also be a local file or folder) | transformer bf16 38.0 GB, fp8 21.0 GB; *auto* quantizes on load: bf16 from 64 GB, int8 from 32 GB, else nvfp4 (about 38, 19 and 11 GB; estimates, not measured) | Gemma 3 12B: fp8_scaled 13.2 GB (default), bf16 24.4 GB, fp4_mixed 9.4 GB (used only while captions are cached) |
| LTX-2.5 (since 4.26.0) | Lightricks/LTX-2.5-Diffusers (gated; `model_source: hf` only). Only the folders training needs are downloaded; the distilled `transformer/` is never used | `transformer_full` about 38 GB bf16; quantized on load as for LTX-2.3 (estimates, not measured) | Gemma 4, about 24 GB (used only while captions are cached; needs transformers 5.14.1 or later) |
| SDXL | `stabilityai/stable-diffusion-xl-base-1.0`: the diffusers folder (`model_source: hf`; only one precision of each part is fetched), or with single files `sd_xl_base_1.0_0.9vae.safetensors` (all-in-one, 6.9 GB, downloaded when the diffusion model field is empty, since 3.29.0), or your own all-in-one checkpoint in the diffusion model field | bf16, about 5 GB (2.6B UNet); since 3.26.0 `transformer_quant` int8 / int8_convrot stores its transformer blocks in int8 while loading, about 3 GB | CLIP-L + OpenCLIP bigG, from the same folder or file (about 1.6 GB) |

**Already have the files?** Point the optional file fields (`transformer_file`, `text_encoder_file`, `vae_file`) at them;
only the empty ones are downloaded. The original diffusers repos work too (`model_source: hf`).

**FastH3 is refused.** FastVideo's few-step MiniMax H3 models with video sparse attention (FastH3 8-Step V2, Trim, Omni,
the VSA 4-step preview) have an extra layer in every block, which the trainer does not run. A run that names such a file
or folder as the model or the sampling model is stopped at Start with that reason, also when the model type is `auto`.

A repo id is only recognized once it is downloaded: the model before the dataset is read, the sampling model when it is
loaded. Train on MiniMax H3 itself and load the LoRA on FastH3 in ComfyUI: FastH3 8-Step V2 has H3's layer names and
sizes.

How well a LoRA carries over has not been measured. The dense 4-step preview has H3's own layers, so it is not
recognized and not refused; training on it was not tried.

</details>

<details><summary>What `transformer_quant: auto` picks</summary>

When it has to quantize on load, it counts the memory of every GPU the model
is split over and takes bf16 from the first number below, int8 from the second, and nvfp4 under that:

| Model | bf16 from | int8 from |
|---|---|---|
| Krea 2 | 40 GB | 22 GB |
| Qwen-Image 2.1 | 24 GB | 11 GB |
| FLUX 3 Klein | 15 GB | 9.5 GB |
| FLUX.2 Klein 9B / 4B | 30 / 20 GB | 18 / 10 GB |
| Z-Image | 22 GB | 10 GB |
| Ideogram 4 | 30 GB | 15 GB |
| Ideogram 4.6 | 30 GB | 15 GB |
| Ostris MGIT | 22 GB | 14 GB |
| Anima | 12 GB | 8 GB |
| Wan 2.2 TI2V-5B / A14B | 20 / 40 GB | 10 / 20 GB |
| LTX-2.3 / LTX-2.5 | 64 GB | 32 GB |

FIBO 2.0 has only two steps: int8 below 22 GB, bf16 from there. The numbers are estimates, not measurements, except Ostris MGIT's, which come from measured peaks.

</details>

## A base model from a Civitai or Hugging Face link

Since 4.79.0 the diffusion model can come from a link instead of a file on this PC: under *Diffusion model file* on the Train tab (and in the setup Wizard, under Advanced) paste it into *Or a link (Civitai / Hugging Face)* (`transformer_link`). For SDXL that is the all-in-one checkpoint, such as a fine-tune from Civitai. Text encoder and VAE stay as they are.

- **Links:** `civitai.com/models/<id>?modelVersionId=<version>`, `civitai.com/models/<id>` (the newest version), `civitai.com/api/download/models/<version>`, `huggingface.co/<owner>/<repo>/blob/<revision>/<file>.safetensors` (or `resolve/`).
- **Check** shows the file's name, size and source, and pins the link to that Civitai version or Hugging Face commit, so an update by the author does not quietly change your base model.
- **When the run starts** the file is downloaded into `models/linked/` (it resumes after a break, and its size and sha256 are checked). A pinned link whose file is already there starts without the network.
- **On vast.ai** (Send) the rental downloads the file itself, from a short-lived download address this PC asks for. Your tokens stay on this PC.
- **Tokens:** Hugging Face uses your usual sign-in token (`HF_TOKEN` or the saved login).
  - Civitai uses `CIVITAI_TOKEN`, or the token you save in the *Civitai token* box next to the link (needed for models
    that ask you to sign in or are early access).
  - Tokens are never put into configs, logs or a rental.
- **Refused, with a reason:**
  - a link and a file at the same time
  - the Hugging Face folder source
  - no model family picked
  - families that are not read from single files
  - Wan 2.2 A14B (two files)
  - a Civitai version that is not a Checkpoint (a LoRA, say)
  - a base model that clearly does not match the family (an SD 1.5 file for SDXL)
  - a link inside a race row, on Send

**Not yet tried with a real download, a real Send or a training run.**

## Fitting a 16 GB card

From the cheapest change to the most involved:

1. **Quantize.** int8 ConvRot halves the model's memory; **nvfp4** goes further and uses native FP4 on RTX 50-series cards.
   `transformer_quant: auto` keeps a quantized file's format where it fits.
2. **Gradient checkpointing** (on by default) recomputes activations instead of storing them.
3. **Batch size 1** with gradient accumulation for a bigger effective batch.
4. **Block swap** keeps the frozen weights of some blocks in system RAM and streams them to the GPU as they run.
5. **Lower the training resolution** (0.25 to 1 megapixel).

<details><summary>Gradient checkpointing: kept blocks, and three experimental options</summary>

**Gradient checkpointing** (on by default) recomputes activations instead of storing them.

- `checkpoint_keep_blocks: -1` measures your card and keeps as many of the last blocks' activations as fit, which
  makes steps faster (on an RTX 5090 with Krea 2 at 1 MP: 13 of 28 blocks kept, 12% faster than none).
- Since v4.11.0 a count above the three blocks it measures is run for real before the first step and stepped down if
  it does not fit; the log line then ends with, for example, `verified: 20 -> 11`.

**Activation offloading** (`activation_offload`, v2.46.0, experimental) moves each checkpointed block's saved inputs
to system RAM during the forward and streams them back just before the backward needs them, for more kept blocks or
less block swap, at the cost of extra PCIe traffic.

- Measured on an RTX 5090 with Krea 2 at 1 MP: no speed cost and 0.9 GB less with every block checkpointed; with
  automatic kept blocks 16 instead of 13 kept and 3.5% faster for a rank-32 LoRA, but no gain for a rank-64 Keel LoRA.
- Not measured on 16 GB cards: compare the step time and peak memory with a run without it.
- The inputs are packed into slabs of locked RAM, like block swap's weights. Locked one by one they took up to twice
  their size: 12.5 GB for 6.3 GB on MiniMax H3 clips of 12,583 tokens, now 7.25 GB (computed, not measured).
- With less than 4 GB of RAM left free, or when locking fails, further inputs wait in ordinary RAM (slower copies); with
  almost no RAM left they stay on the GPU. The log says so once and the run goes on. Not run on a GPU yet.
- The CPU now stays at most two blocks ahead of the copies to RAM, and the copies back use the same memory pool as the
  blocks. Before, inputs that had been let go stayed on the card until the GPU caught up. Tested in a simulation on the
  CPU; the memory it saves and the step time are not measured on a GPU yet.

**Keep attention outputs** (`checkpoint_save_attention`, v4.8.0, experimental) makes checkpointed blocks keep their
attention results, so the backward's recompute skips attention; the results are unchanged.

- On an RTX 5090 with Krea 2 and every block checkpointed it was 2.5% faster per step at 1 MP (+1.3 GB) and 5.8%
  faster at 2 MP (+2.6 GB).
- With automatic kept blocks at 1 MP it gained nothing, because its memory costs one kept block.
- Turn it on when most blocks are checkpointed (large images, small cards).
- With activation offloading on too, the attention results stay on the GPU and only the blocks' inputs go to RAM.
- Block-swapped blocks use plain checkpointing: they recompute attention.
- Without compile it ended a run at its first step together with activation offloading (PyTorch 2.16) or with two or
  more swapped blocks (PyTorch 2.13 and newer). Both are fixed, tested on the CPU and not run on a GPU.
- Not for SDXL.

**Feed-forward chunk tokens** (`ffn_chunk_rows`, v4.158.0, experimental, MiniMax H3, P-H3-Image and MiniMax-H3-Image
only; 0 = off, 2048 is a start) runs each block's feed-forward that many tokens at a time and recomputes each piece in
the backward.

- The feed-forward's temporaries are the largest of a block (about 1.2 GB at 10k tokens, 4 GB on a long clip), and
  chunked they are never all alive at once.
- The results are the same; it costs one more pass of the feed-forward.
- It does nothing in compiled or block-swapped blocks.
- Not measured on a GPU yet.

</details>

<details><summary>Block swap: what it saves, what it costs, what it needs</summary>

**Block swap** keeps the frozen weights of some blocks in system RAM and streams them to the GPU as they run.

- On Krea 2 int8, swapping 14 of 28 blocks cut the training step's peak from 10.8 to 7.7 GB at about the same speed.

**What it needs.** It needs gradient checkpointing and a single GPU, and not a fine-tune.

- SDXL and Wan 2.2 T2V-A14B / I2V-A14B refuse it (SDXL's 2.6B UNet fits a 12 GB card; for A14B the two experts are the
  swap, one on the GPU at a time).

**Speed.** How much speed it costs depends on how fast the machine copies from system RAM to the card: on four rented
RTX 5090s, 14 swapped blocks made a step from under 1% to 2.7 times slower.

**Memory on the card.** Since v4.128.0 the card holds about what the trainer reports with block swap too.

- Before, copies the blocks had finished with stayed reserved until the GPU caught up, and the copying kept its own
  cache.
- With 14 of 28 blocks swapped on an RTX 5090 the card showed 11,990 MiB instead of about 14,450 MiB.
- Steps were 1.5% slower on a machine where swapping is cheap, and about 5% slower on one where it is slow.

**Locked RAM.** Since v4.158.0 the swapped weights are packed into slabs of pinned RAM.

- PyTorch rounds every pinned allocation up to the next power of two, and pinned one by one, an int8 MiniMax H3 block
  took 57% more locked RAM than its weights (604 MB for 385 MB).
- In slabs it is about 4% more on H3 and 3 to 9% in general (computed, not measured).
- The RAM check counts the slabs, and the block swap line in `train.log` gives the pinned weights and the locked RAM.

</details>

<details><summary>Block swap: how many blocks the Wizard recommends</summary>

The Wizard's Training page (Advanced) recommends a block count when the model plus about 4.5 GB for a step does not
fit your card.

- Since v3.20.0 it also counts the adapter: the 4.5 GB was set for a rank-16 LoRA, and a bigger adapter keeps more on
  the GPU (its weights, their gradients, the optimizer's state and the weight average's copy).
- On Krea 2 a rank-64 LoRA with AdamW counts 3.4 GB more, LoKr factor 8 2.8 GB, rank 32 with adamw8bit 0.5 GB; the
  recommendation swaps more blocks for it and says what it counted.
- A race counts its largest configuration.
- These are counts of what the adapter holds, not measurements on a card.
- Since v3.22.0 the recommendation uses a finished run of your own where one matches
  ([below](#the-block-swap-plan-from-your-own-runs)).

</details>

<details><summary>Block swap with torch.compile</summary>

Block swap turns torch.compile off unless *Compile with block swap* (`block_swap_compile`, v2.46.0, experimental) is
on: then the swapped blocks compile their own work and the swapping runs outside it.

- On an RTX 5090 with Krea 2 at 1 MP and 14 of 28 blocks swapped it was 10% faster than swapping without compile and
  as fast as no swap at all, with 5.7 GB less memory.
- Not yet measured on a 16 GB card, whose narrower PCIe link hides less of the copying: check the compile report for
  recompiles and compare the step time with a run without it.

</details>

## The block swap plan from your own runs

Every finished run records how much graphics memory it really used, and the Wizard uses those records to plan block swap for your card.

**Not yet checked on a GPU.** Compare the first measured pick with the run's own *Checkpointing* log line before relying
on it.

<details><summary>How the plan is made, and what the Wizard says</summary>

New in v3.22.0. The Wizard's block swap count was an estimate: the model's size, about 4.5 GB for a step, and the
adapter's counted size.

Since v4.1.1 the estimate also counts the 2 swapped blocks that sit on the GPU while they stream (swapping N blocks
frees N - 2 blocks' memory), so it plans 2 more blocks than before.

Every finished run now leaves a row in a small local record (`output/_vram_measured.json`): the settings that decide
memory, and what the run measured.

When the settings on the form match a finished run of yours, the Wizard picks the block count from that run, and its
reason says so:

> measured on your run 'portrait_a': a step took 11.8 GB at 8 blocks swapped (its 13.6 GB peak includes the 6 blocks
> it kept in spare memory); adjusted for 4 fewer blocks swapped (...), 4 blocks' frozen weights (1.8 GB) wait in
> system RAM and stream in as each block runs, leaving a step about 2.3 GB of 16 GB free

With a record but no matching run, the reason ends "estimated (no comparable finished run of yours yet)". With no
record at all, the Wizard is exactly what it was.

</details>

<details><summary>Which runs count, what is measured and adjusted</summary>

**What is measured.** Not simply the run's peak.

- With gradient checkpointing and *Kept blocks* on auto (the default) the trainer fills the card's spare memory on
  purpose: at the start it measures one training step on the largest picture and keeps as many blocks' activations as
  fit, so every run's peak ends up near the card's size whatever its settings.
- The plan uses that start-of-run measurement itself (the step with one block kept), plus whatever the run's peak
  later went over what the measurement expected (the identity loss, samples, probes, the optimizer's state).
- A run with a fixed number of kept blocks, or without checkpointing, did not fill the card: its peak is used as it
  is.

**Which runs count.** Runs that finished without an error, trained at least 100 steps, ran at least one likeness probe
if they had probes, and, with resolution step-up, reached their highest resolution.

- Failed runs, killed runs and short test runs are left out.

**Which runs match.** The same model family, model source and file format, quantization, largest training resolution,
batch size, gradient checkpointing, clip length, and whether the identity loss, the alignment losses, LoRA Isolation,
activation offload and reward fine-tuning are on; one GPU, not a fine-tune.

- Sample and probe sizes, the sampling model and the photos' aspect ratios are **not** compared.

**What is adjusted.** A matching run made with another block swap count or adapter is adjusted: by the weights of the
blocks in between (each block's real size where the run kept it, else the estimate's size) and by the difference of
the two adapters' counted sizes.

- A run that would need more than 4 GB of adjusting is not used.
- When several runs match, the newest five are weighed and the one that needs the most is used.

**What it leaves free.** What the trainer itself leaves (1.5 GB or 8% of the card, 1.5 GB more with the identity loss)
plus 0.5 GB.

- The plan is the fewest blocks that fit; blocks kept in spare memory are not planned for.
- The reason warns when the measured run's peak came within 1 GB of its card.

**Still estimated.** The adapter's size used to adjust a run, the per-block size for a run that did not keep its own,
and everything for settings no finished run of yours has.

</details>

<details><summary>Older runs, and rebuilding the record</summary>

**Block swap runs from before v4.128.0** with *Kept blocks* on auto measured up to about 2.5 GB more than block swap
takes now (item 4 of [Fitting a 16 GB card](#fitting-a-16-gb-card)), so plans made from them swap a few more blocks than needed.
That errs on the safe side and ends once five newer matching runs are in the record.

**What has been checked.** The lookup has only been checked against faked and saved run files (status files, logs, job
folders). No training run has been planned from a measurement yet, and the figures a new run saves have not been written
by a real run.

**Runs from before v3.22.0** count once the record is rebuilt from their job folders:

```
python -m rulztrainer.measured --dry-run
python -m rulztrainer.measured
```

The first lists every run with what was measured, or why it is left out, and writes nothing; the second adds them.

- `--fresh` starts from an empty record, `--card-gb 16` gives the card's size for runs that did not save it, and
  another folder of job folders can be named as the first argument.
- For older runs the figures are read from the *Checkpointing* and *Block swap* lines of `train.log`, which are
  rounded, so 0.5 GB is added.
- The record is per install: runs made on a rented instance are in that instance's record.
- Deleting the file returns the Wizard to the estimate.

</details>

## Two GPUs

**Data parallel** trains about twice as fast when each card fits the whole model; **model split** shares a model that is too big for one card.

<details><summary>The two modes, and the models that need them</summary>

| Mode | What it does |
|---|---|
| **Data parallel** | A model copy per GPU, each trains its own images, gradients are averaged. About 1.7 to 2x throughput. Each GPU must fit the whole model. |
| **Model split** | The blocks are divided across GPUs: half the memory each, not faster. SDXL cannot use it (data parallel only), and Wan 2.2 A14B uses neither mode. |

MiniMax H3, P-H3-Image and MiniMax-H3-Image do not fit one 16 GB card whole: use model split on two cards (about 10.5
GB of weights each), or block swap on one card with about 25 of its 50 blocks in system RAM (64 GB of RAM advised).

Both are estimates, not yet measured.

PAN 2 is measured (NVFP4, one RTX 5090, 640 x 928 pictures, batch 1, rank 16):

- with the whole model on the card 17.7 GB after loading, 20.5 GB while training and 27.0 GB while a 768 x 1152 sample
  renders, at 0.62 s per step
- with `block_swap: 24` 9.0 GB after loading and 13.6 GB at most, samples included, at 1.5 s per step, with 8.6 GB of
  the weights in system RAM.
- So a 24 GB card trains it whole (turn samples down or use block swap for them), and a 16 GB card trains it with
  block swap.
- int8 and model split have not been run on it.

Samples and probes are rendered on both GPUs at once (`parallel_jobs`). If the two cards differ in speed, `dp_balance`
gives the faster one more batches per step.

</details>

## Speed

What makes a run faster: torch.compile on longer runs, cached captions, and the attention kernel the trainer picks for your card.

<details><summary>What helps, with the measurements</summary>

- **torch.compile** (`compile_model: auto`) pays off on runs of 100+ steps.
- **Text caching** (since 2.25.0) encodes up to 16 captions per pass of the text encoder instead of one at a time
  (fewer when captions are long), so the first run on a dataset, or a recache, prepares faster. Each caption gets
  exactly the features it would get alone. If a batch runs out of graphics memory it is split and retried by itself,
  after the memory the failed batch held is given back.
- **cuDNN attention** is picked automatically on RTX 40 (Ada) and Blackwell cards (5-9% faster per step on the RTX
  4060 Ti, 15-22% on the RTX 5060 Ti).

  If cuDNN's kernel fails during a step (v3.6.2), the trainer switches it off for the rest of the run and trains that
  step again with PyTorch's own kernel; `attention_backend: torch` turns cuDNN off from the start.
- **Compile cache** (`compile_cache: auto`): compiled kernels are saved to `models/.rulz_compile`, one file per torch,
  triton, GPU model, Python and operating system.
  - Put a file a vast.ai rental made (it ends in `-linux.bin`) in your model bucket's `.rulz_compile` folder and a new
    rental of the same GPU skips most of the first compile (Qwen-Image 2.1 to step 5 on Linux: 52-58 -> 30-37 s; on
    Windows 82 -> 32 s).
  - A file from a Windows PC does not help on Linux.
- **Native FP4 / W8A8 int8** matmuls are used where the card supports them.
  - With `int8_backward: int8` (v4.9.0), the backward's int8 matmul and rescale are one fused kernel with the same
    results: on an RTX 5090 with Krea 2 at 1 MP and every block checkpointed, 1.42 -> 1.34 s per step and 0.23 GB less
    peak memory.
  - The exact `bf16` backward (the default until 4.33.0) is unchanged.
- **int8 backward**: since 4.33.0 `int8_backward` defaults to `int8`.
  - A 9-run Krea 2 character race (two seeds per setting) scored the int8 backward at least as well as the exact one
    (combined likeness 62.3 vs 51.1, higher on both seeds) and the runs took 13% less time; the seed-to-seed spread
    (11 points) was larger than the gap that matters, so this shows no loss rather than a proven gain.
  - Its error stays at about 1% for very small gradients too (long clips with gradient accumulation); before, it grew
    once a token's gradients were under 1e-12. Checked on the CPU, not on a GPU.
  - Set `bf16` for the exact backward.
- **FP4 backward** (`nvfp4_backward: fp4`, RTX 50): since 4.33.0 the transposed weight is re-quantized by one fused
  kernel instead of dequantize, transpose and quantize on every call, with bit-identical results: 204 -> 47 ms per
  Krea 2 step on an RTX 5090, a whole 1 MP step 1.193 -> 1.045 s.
  - `nvfp4_backward_cache` (off) also keeps that FP4 copy per trained layer (about 0.56 bytes per weight).

</details>

<details><summary>Measure your own runs: peak RAM and memory snapshots</summary>

Since v2.46.0 every run logs its peak system RAM at the end, and `status.json` carries it as `peak_ram`, so the RAM
advice for block swap can be checked against your own runs.

`RULZ_MEMORY_SNAPSHOT_STEP=N` records every graphics memory allocation of step N and writes
`memory_snapshot_step_N.pickle` to the job folder, to open on https://pytorch.org/memory_viz.

</details>

Details and measurements for every item are in the README:

- [Model sources and quantization](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulzTrainer/README.md#model-sources-and-quantization)
- [Using two GPUs](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulzTrainer/README.md#using-two-gpus)
- [VRAM guidance](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulzTrainer/README.md#vram-guidance-16-gb-cards)
- [Block swap](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulzTrainer/README.md#block-swap-block_swap)
